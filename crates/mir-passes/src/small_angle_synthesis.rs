// This code is part of Qiskit.
//
// (C) Copyright IBM 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! Small-angle synthesis pass for MIR.

use hashbrown::{HashMap, hash_map::Entry};
use qiskit_circuit::operations::StandardGate;
use qiskit_mir::{
    ops::pbc::{AngleType, Pauli, PauliRotation, PauliString},
    prelude::*,
};
use qiskit_passmanager::{PassContext, StaticPass};
use qiskit_synthesis::ross_selinger::{RossSelingerError, gridsynth_cleanup, gridsynth_rz};

/// Cache of parsed rotations from [`gridsynth_rz`], keyed by bits of `|φ|`.
type RotationCache = HashMap<u64, Vec<(Pauli, AngleType)>>;

/// A pass that synthesizes small-angle Pauli rotations into Clifford+T sequences.
///
/// A [`PauliRotation`] is "small" if its angle is not a multiple of [`AngleType::T_LIKE`].
///
/// ```text
/// R(P, θ)  ≈  R(P, θ - φ) · R(U, -0.5) · G · R(U, 0.5),      |φ| ≤ 0.25
/// ```
///
/// where:
///
/// * `R(P, θ - φ)` is the Clifford component of `R(P, θ)`, where `θ - φ` is the multiple of 0.5
///   nearest to `θ`.
///
/// * `R(U, ±0.5)` is the Clifford that localizes `R(P, φ)` to qubit `k`, where `P_k` is
///   the first non-identity Pauli in `P`. If `P` has weight 1, this Clifford is omitted.
///
/// * `G` is a Clifford+T sequence on qubit `k`, synthesized with [`gridsynth_rz`] for angle `φ`.
///
/// The approximation is to within `epsilon`, up to a global phase.
///
/// # Preconditions
///
/// This pass is expected (but not required) to run after
/// [`SmallAngleToAncilla`](crate::small_angle_to_ancilla::SmallAngleToAncilla), which localizes
/// multi-qubit rotations to a single-qubit ancilla.
///
/// # Postconditions
///
/// * The angle of every [`PauliRotation`] is a multiple of [`AngleType::T_LIKE`], unless its Pauli
///   string is the identity.
///
/// * Operations other than small-angle rotations are unchanged.
pub struct SmallAngleSynthesis {
    // TODO: make optional or give default value, 1e-10(?)
    /// Maximum synthesis error for each rotation.
    epsilon: f64,
}

impl SmallAngleSynthesis {
    pub fn new(epsilon: f64) -> Self {
        Self { epsilon }
    }

    /// Approximate `R(Z, phi)` as a sequence of Clifford+T rotations about Z and X.
    fn synthesize_rz(&self, phi: AngleType) -> Result<Vec<(Pauli, AngleType)>, RossSelingerError> {
        let circuit = gridsynth_rz(phi.as_rad(), self.epsilon)?;

        // H swaps Z and X, so just relabel axes instead of emitting an H
        let (mut z, mut x) = (Pauli::Z, Pauli::X);
        let mut rotations = Vec::new();
        for inst in circuit.iter() {
            match inst.op.standard_gate() {
                StandardGate::H => std::mem::swap(&mut z, &mut x),
                StandardGate::T => rotations.push((z, AngleType::T_LIKE)),
                StandardGate::S => rotations.push((z, AngleType::S_LIKE)),
                StandardGate::X => rotations.push((x, AngleType::PAULI_LIKE)),
                _ => unreachable!("unexpected gate from gridsynth_rz"),
            }
        }
        // an odd number of H gates leaves the labels swapped, so emit one H
        if z != Pauli::Z {
            rotations.extend([z, x, z].map(|pauli| (pauli, AngleType::S_LIKE)));
        }

        // TODO: implement `Sum` for `AngleType`
        // merge neighboring rotations about the same Pauli
        let merged = rotations
            .chunk_by(|(p, _), (q, _)| p == q)
            .map(|same_pauli| {
                let angle = same_pauli.iter().map(|(_, a)| a.get()).sum();
                (same_pauli[0].0, AngleType::new(angle))
            });
        Ok(merged.collect())
    }

    /// Synthesize the Pauli rotation at `idx`.
    ///
    /// Returns whether `ir` was modified.
    ///
    /// **Panics** if the instruction at `idx` is not a Pauli rotation.
    fn synthesize_small_angle(
        &self,
        ir: &mut Mir,
        idx: Index,
        cache: &mut RotationCache,
    ) -> Result<bool, RossSelingerError> {
        // TODO: am I doing something odd with ownership here?
        // we can't modify `ir` while we have a reference to its `qids`, so clone them here
        // then clone the clone to write back each new instruction
        let inst = ir.instructions()[idx].weight();
        let MirOp::PauliRotation(rot) = inst.op() else {
            unreachable!("`run` checks that the instruction is a Pauli rotation");
        };
        let qids = inst.qids().clone();
        let p_paulis = rot.paulis().as_slice();
        let angle = rot.angle();

        // TODO: implement `Rem` for `AngleType`
        // Clifford+T rotations do not need synthesis
        if angle.get() % AngleType::T_LIKE.get() == 0.0 {
            return Ok(false);
        }

        // skip global phase inputs
        let Some(k) = p_paulis.iter().position(|&p| p != Pauli::I) else {
            // TODO: should global phase be removed instead of ignored?
            return Ok(false);
        };

        // shorthand MirInstruction constructor
        let rotation = |paulis, angle| {
            MirInstruction::new(
                MirOp::PauliRotation(PauliRotation::new(paulis, angle)),
                qids.clone(),
                SymbolIdList::default(),
                SymbolIdList::default(),
            )
        };

        // TODO: implement arithmetic for `AngleType`
        // split off the nearest Clifford angle (a multiple of 0.5), so phi is in [-0.25, 0.25]
        let clifford_angle = AngleType::new(
            (angle.get() / AngleType::S_LIKE.get()).round() * AngleType::S_LIKE.get(),
        );
        // TODO: emit the Cliffords using the representation from #17330
        let clifford = (clifford_angle != AngleType::ZERO)
            .then(|| rotation(rot.paulis().clone(), clifford_angle));

        // synthesize |phi|, so that +phi and -phi share a cache entry
        let phi = AngleType::new(angle.get() - clifford_angle.get());
        let abs_phi = AngleType::new(phi.get().abs());

        // construct a change of basis so we can synthesize
        // each instruction as a rotation around a single-qubit axis:
        // R(P, φ)
        // = R(U, -0.5) · R(Q, φ) · R(U, 0.5), where Q is a weight-1 Pauli string
        // = R(U, -0.5) · (V · R(Z_k, φ) · V†) · R(U, 0.5), where V is a Clifford on qubit k
        // ≈ R(U, -0.5) · (V · G_m..G_1 · V†) · R(U, 0.5), where G_m..G_1 are the gridsynth gates
        //
        // there always exists a convenient choice of U:
        // anticommuting with P at index k, and identical to P everywhere else.
        // then Q = R(U, 0.5) · P · R(U, -0.5) = +i P U, so
        // Q_k = +i P_k U_k (e.g. +i XZ = +i(-iY) = +Y)
        // Q_j = P_j U_j = P_j P_j = I for j != k
        let p_k = p_paulis[k];
        let width = p_paulis.len();
        let p_weight = p_paulis.iter().filter(|&&p| p != Pauli::I).count();
        let (u_k, q_k) = match p_k {
            Pauli::X => (Pauli::Z, Pauli::Y),
            Pauli::Y => (Pauli::X, Pauli::Z),
            Pauli::Z => (Pauli::Y, Pauli::X),
            Pauli::I => unreachable!("k is the index of a non-identity Pauli"),
        };
        // if P is already weight-1, then Q = P and U is not needed
        let q_k = if p_weight == 1 { p_k } else { q_k };
        let u_rotation = |angle| {
            (p_weight > 1).then(|| {
                let mut u_paulis = p_paulis.to_vec();
                u_paulis[k] = u_k;
                rotation(PauliString::new(u_paulis), angle)
            })
        };
        // TODO: use `Neg` for `AngleType` from #17760
        let u_front = u_rotation(AngleType::S_LIKE);
        let u_back = u_rotation(AngleType::new(-AngleType::S_LIKE.get()));

        // TODO: implement `Eq` and `Hash` for `AngleType`, to use it as the key directly(?)
        let cached_sequence = match cache.entry(abs_phi.get().to_bits()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(self.synthesize_rz(abs_phi)?),
        };

        let g_sequence = cached_sequence
            .iter()
            // TODO: use `AngleType` arithmetic
            // the cached sequence is for |phi|, so if phi is negative, negate the Z rotations
            .map(|&(pauli, angle)| match pauli {
                Pauli::Z if phi.get() < 0.0 => (pauli, AngleType::new(-angle.get())),
                _ => (pauli, angle),
            })
            // V maps Z to Q_k (or P_k if P is weight-1) and X to U_k
            // U_k anticommutes with both, so this is always a valid choice of V
            // padded with Id, so written with respect to the full qid
            .map(|(pauli, angle)| {
                let mut g_paulis = vec![Pauli::I; width];
                g_paulis[k] = if pauli == Pauli::Z { q_k } else { u_k };
                rotation(PauliString::new(g_paulis), angle)
            });

        // TODO: should [`LineGraph`] have a method to replace a node with a sequence?
        // write back the new instructions
        let full_sequence = u_front
            .into_iter()
            .chain(g_sequence)
            .chain(u_back)
            .chain(clifford);
        for inst in full_sequence {
            ir.instructions_mut().insert_before(idx, inst);
        }
        ir.instructions_mut().remove(idx);

        Ok(true)
    }
}

impl StaticPass<Mir> for SmallAngleSynthesis {
    fn run(&self, mut ir: Box<Mir>, ctx: &mut PassContext) -> anyhow::Result<Box<Mir>> {
        // gridsynth's caches depend on epsilon
        gridsynth_cleanup();

        let mut cache = RotationCache::new();

        let mut modified = false;
        let mut next_index = ir.instructions().head_index();

        // TODO: input validation on epsilon and angle?
        while let Some(cur_index) = next_index {
            let node = &ir.instructions()[cur_index];
            next_index = node.next();
            let inst = node.weight();

            let MirOp::PauliRotation(_) = inst.op() else {
                continue;
            };
            modified |= self.synthesize_small_angle(&mut ir, cur_index, &mut cache)?;
        }

        ctx.ir_modified = modified;
        Ok(ir)
    }
}

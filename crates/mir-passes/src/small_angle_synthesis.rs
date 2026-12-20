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

/// Cache of [`gridsynth_rz`] results by angle.
type GateCache = HashMap<u64, Vec<StandardGate>>;

/// A pass that synthesizes small-angle Pauli rotations into Clifford+T sequences.
///
/// A [`PauliRotation`] is "small" if its angle is not a multiple of [`AngleType::T_LIKE`].
///
/// ```text
/// R(P, θ)  ≈  R(P, θ - φ) · R(U, -0.5) · G · R(U, 0.5),      φ = θ mod 0.5
/// ```
///
/// where:
///
/// * `R(P, θ - φ)` is the Clifford component of `R(P, θ)`.
///
/// * `R(U, ±0.5)` is the Clifford that localizes `R(P, φ)` to qubit `k`, where `P_k` is
///   the first non-identity Pauli in `P`. If `P` has weight 1, the basis change is omitted.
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

    /// Synthesize the Pauli rotation at `idx`.
    ///
    /// Returns whether `ir` was modified.
    ///
    /// **Panics** if the instruction at `idx` is not a Pauli rotation.
    fn synthesize_small_angle(
        &self,
        ir: &mut Mir,
        idx: Index,
        cache: &mut GateCache,
    ) -> Result<bool, RossSelingerError> {
        let inst = ir.instructions()[idx].weight();
        let MirOp::PauliRotation(rot) = inst.op() else {
            panic!("caller must ensure a Pauli rotation");
        };
        // TODO: am I doing something odd with ownership here?
        // we can't modify `ir` while we have a reference to its `qids`, so clone them here
        // then clone the clone to write back each new instruction
        let qids = inst.qids().clone();
        let p_paulis = rot.paulis().as_slice();
        let angle = rot.angle();

        // TODO: implement `Rem` for `AngleType`
        // Clifford and T rotations do not need synthesis.
        if angle.get() % AngleType::T_LIKE.get() == 0.0 {
            return Ok(false);
        }

        let Some(k) = p_paulis.iter().position(|&p| p != Pauli::I) else {
            // TODO: should global phase be removed instead of ignored?
            return Ok(false);
        };

        // shorthand constructor
        let rotation = |paulis, angle| {
            MirInstruction::new(
                MirOp::PauliRotation(PauliRotation::new(paulis, angle)),
                qids.clone(),
                SymbolIdList::default(),
                SymbolIdList::default(),
            )
        };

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
        //
        // if P is already weight-1, then Q = P and U is not needed.
        let p_k = p_paulis[k];
        let width = p_paulis.len();
        let p_weight = p_paulis.iter().filter(|&&p| p != Pauli::I).count();
        let (u_k, q_k) = match p_k {
            Pauli::X => (Pauli::Z, Pauli::Y),
            Pauli::Y => (Pauli::X, Pauli::Z),
            Pauli::Z => (Pauli::Y, Pauli::X),
            Pauli::I => unreachable!("k is the index of a non-identity Pauli"),
        };

        let (axis, u_front, u_back) = if p_weight == 1 {
            (p_k, None, None)
        } else {
            let mut u_paulis = p_paulis.to_vec();
            u_paulis[k] = u_k;
            let u_paulis = PauliString::new(u_paulis);
            // TODO: use `Neg` for `AngleType` from #17760
            (
                q_k,
                Some(rotation(u_paulis.clone(), AngleType::S_LIKE)),
                Some(rotation(u_paulis, AngleType::new(-AngleType::S_LIKE.get()))),
            )
        };

        // TODO: implement `rem_euclid` and `Sub` for `AngleType`
        // split off the Clifford part of the angle, so only phi in [0, 0.5) is synthesized
        let phi = AngleType::new(angle.get().rem_euclid(AngleType::S_LIKE.get()));
        let clifford_angle = AngleType::new(angle.get() - phi.get());
        let clifford = (clifford_angle != AngleType::ZERO)
            .then(|| rotation(rot.paulis().clone(), clifford_angle));

        // cached gridsynth_rz(phi.as_rad(), self.epsilon) lookup
        let gates = match cache.entry(phi.get().to_bits()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(
                gridsynth_rz(phi.as_rad(), self.epsilon)?
                    .iter()
                    .map(|inst| inst.op.standard_gate())
                    .collect(),
            ),
        };

        // TODO: consider cancelling neighboring rotations?
        // - merge neighboring rotations about the same Pauli by adding their angles
        // - emit no instruction for H, but swap Z and X in the following gates
        // - do nothing and wait for a "push clifford frames to end" subsequent cleanup pass

        // V maps Z to Q_k (or P_k if P is weight-1) and X to U_k
        // U_k anticommutes with both, so this is always a valid choice of V
        // padded with Id, so written with respect to the full qid
        let g_sequence = gates
            .iter()
            .flat_map(|&gate| pauli_rotation_from_gate(gate))
            .map(|&(g_pauli, g_angle)| {
                let mut paulis = vec![Pauli::I; width];
                paulis[k] = match g_pauli {
                    Pauli::Z => axis,
                    Pauli::X => u_k,
                    _ => unreachable!("gridsynth gates only use Z and X rotations"),
                };
                rotation(PauliString::new(paulis), g_angle)
            });

        // TODO: should [`LineGraph`] have a method to replace a node with a sequence?
        // write back the new instructions
        let sequence = u_front
            .into_iter()
            .chain(g_sequence)
            .chain(u_back)
            .chain(clifford);
        for inst in sequence {
            ir.instructions_mut().insert_before(idx, inst);
        }
        ir.instructions_mut().remove(idx);

        Ok(true)
    }
}

impl StaticPass<Mir> for SmallAngleSynthesis {
    fn run(&self, mut ir: Box<Mir>, ctx: &mut PassContext) -> anyhow::Result<Box<Mir>> {
        gridsynth_cleanup(); // clears the internal gridsynth cache (fixed epsilon)
        let mut cache = GateCache::new();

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

// TODO: replace this with existing shared code, such as [`STANDARD_GATE_SUBSTITUTIONS`]
/// Pauli rotations equal to `gate` up to a global phase.
fn pauli_rotation_from_gate(gate: StandardGate) -> &'static [(Pauli, AngleType)] {
    match gate {
        StandardGate::T => &[(Pauli::Z, AngleType::T_LIKE)],
        StandardGate::S => &[(Pauli::Z, AngleType::S_LIKE)],
        StandardGate::X => &[(Pauli::X, AngleType::PAULI_LIKE)],
        StandardGate::H => &[
            (Pauli::Z, AngleType::S_LIKE),
            (Pauli::X, AngleType::S_LIKE),
            (Pauli::Z, AngleType::S_LIKE),
        ],
        _ => unreachable!("unexpected gate from gridsynth_rz"),
    }
}

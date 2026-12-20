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

//! Small angle synthesis pass for MIR.
use qiskit_circuit::operations::StandardGate;
use qiskit_mir::{
    ops::pbc::{AngleType, Pauli, PauliRotation, PauliString},
    prelude::*,
};
use qiskit_passmanager::{PassContext, StaticPass};
use qiskit_synthesis::ross_selinger::{RossSelingerError, gridsynth_cleanup, gridsynth_rz};

/// `StaticPass` that synthesizes small-angle Pauli rotations.
///
/// More details here
///
/// gridsynth_rz returns a gate sequence `G_m..G_1 \in \{T,S,X,H\}`
/// so that the matrix product `G_m..G_1 \approx exp(-i \pi \phi Z / 2)`, up to a global phase.
///
/// # Preconditions
///
/// Run ...
///
/// # Postconditions
///
/// Then ...
pub struct SmallAngleSynthesis {
    // todo, make optional/default value
    epsilon: f64,
}

impl SmallAngleSynthesis {
    pub fn new(epsilon: f64) -> Self {
        Self { epsilon }
    }
    // todo, cleaner math and bitwise Paulis?
    // todo, docs/comments/unreachables/
    fn small_angle_synthesis(&self, ir: &mut Mir, idx: Index) -> Result<bool, RossSelingerError> {
        let inst = ir.instructions()[idx].weight();
        let MirOp::PauliRotation(rot) = inst.op() else {
            panic!("small_angle_synthesis called on non-PauliRotation instruction");
        };
        let p_paulis = rot.paulis();
        let angle = rot.angle();

        // todo, am I doing odd with ownership here?
        // I have to clone a clone when writing back the output
        let qids = inst.qids().clone();

        // todo, fix with AngleType % implementation
        // AngleType doesn't support %, so use .get() first
        // Similar to #17760 which added Neg, we could add an % implementation
        if angle.get() % AngleType::T_LIKE.get() == 0.0 {
            return Ok(false);
        }

        // todo, integration tests with SmallAngleToAncilla
        let p_slice = p_paulis.as_slice();
        let Some(k) = p_slice.iter().position(|&p| p != Pauli::I) else {
            // if paulis is all identity, return early
            // but will leave a small-angle global phase rotation
            // should they be removed instead of ignored?
            return Ok(false);
        };

        // construct a change of basis so we can synthesize
        // each instruction as a rotation around a single-qubit axis:
        // PauliRotation(P, \phi)
        // = exp(-i \pi \phi P / 2)
        // = exp(i \pi/4 U) exp(-i \pi \phi Q / 2) exp(-i \pi/4 U), where Q is a weight-1 Pauli string
        // = exp(i \pi/4 U) (V exp(-i \pi \phi Z_k / 2) V^\dagger) exp(-i \pi/4 U)
        // \approx exp(i \pi/4 U) (V G_m..G_1 V^\dagger) exp(-i \pi/4 U)
        //
        // there always exists a convenient choice of U
        // defined to be anticommuting with the first non-identity Pauli in P (index k)
        // and identical to P everywhere else.
        //
        // P = exp(i \pi/4 U) Q exp(-i \pi/4 U)
        // U_k = (choice of) anticommuting Pauli with P_k
        // then Q = exp(-i \pi/4 U) P exp(i \pi/4 U) = +i P U, so
        // Q_k = +i P_k U_k (e.g. +i XZ = +i(-iY) = +Y)
        // Q_j = P_j U_j = P_j P_j = I for j != k
        //
        // if P is already weight-1, then Q = P and U is not needed.
        let p_k = p_slice[k];
        let p_weight = p_slice.iter().filter(|&&p| p != Pauli::I).count();
        let (u_k, q_k) = match p_k {
            Pauli::X => (Pauli::Z, Pauli::Y),
            Pauli::Y => (Pauli::X, Pauli::Z),
            Pauli::Z => (Pauli::Y, Pauli::X),
            Pauli::I => unreachable!(),
        };
        let mut u_paulis = p_slice.to_vec();
        u_paulis[k] = u_k;
        let u_paulis = PauliString::new(u_paulis);

        // todo, fix with AngleType % implementation
        let phi = AngleType::new(angle.get().rem_euclid(AngleType::S_LIKE.get()));
        let circuit_res = gridsynth_rz(phi.as_rad(), self.epsilon)?;

        // shorthand constructor
        let rotation = |paulis, angle| {
            MirInstruction::new(
                MirOp::PauliRotation(PauliRotation::new(paulis, angle)),
                qids.clone(),
                SymbolIdList::default(),
                SymbolIdList::default(),
            )
        };

        // V maps Z to Q_k (or P_k if P is weight-1) and X to U_k
        // U_k anticommutes with both, so this is always a valid choice of V
        // padded with Id, so written with respect to the full qid
        let g_sequence = circuit_res
            .iter()
            .flat_map(|inst| pauli_rotation_from_gate(inst.op.standard_gate()))
            .map(|&(g_pauli, g_angle)| {
                let mut paulis = vec![Pauli::I; u_paulis.len()];
                paulis[k] = match g_pauli {
                    Pauli::Z => {
                        if p_weight == 1 {
                            p_k
                        } else {
                            q_k
                        }
                    }
                    Pauli::X => u_k,
                    _ => unreachable!("gridsynth gates only use Z and X rotations"),
                };
                rotation(PauliString::new(paulis), g_angle)
            });

        // write back the synthesized gate sequence
        {
            if p_weight > 1 {
                ir.instructions_mut()
                    .insert_before(idx, rotation(u_paulis.clone(), AngleType::S_LIKE));
            }
            for gate in g_sequence {
                ir.instructions_mut().insert_before(idx, gate);
            }
            if p_weight > 1 {
                // todo, fix negating S_LIKE
                // AngleType doesnt have Mul or Neg implementations
                ir.instructions_mut().insert_before(
                    idx,
                    rotation(u_paulis, AngleType::new(-AngleType::S_LIKE.get())),
                );
            }
        }

        // todo, edge cases on angle-phi (?)
        // finally, update the original instruction's angle
        let clifford_remainder = AngleType::new(angle.get() - phi.get());
        if clifford_remainder == AngleType::ZERO {
            ir.instructions_mut().remove(idx);
        } else {
            let MirOp::PauliRotation(rot) = ir.instructions_mut()[idx].weight_mut().op_mut() else {
                unreachable!();
            };
            *rot = PauliRotation::new(rot.paulis().clone(), clifford_remainder);
        }

        Ok(true)
    }
}

impl StaticPass<Mir> for SmallAngleSynthesis {
    fn run(&self, mut ir: Box<Mir>, ctx: &mut PassContext) -> anyhow::Result<Box<Mir>> {
        // clears the cache
        // where should this be, outside of run()?
        // the cache is invalidated when epsilon changes, so for now leave this here
        // unless we could guarantee nothing invalidates the cache between calls to run
        gridsynth_cleanup();

        let mut modified = false;
        let mut next_index = ir.instructions().head_index();

        //todo, input validation on epsilon and angle?
        while let Some(cur_index) = next_index {
            let node = &ir.instructions()[cur_index];
            next_index = node.next();
            let inst = node.weight();

            let MirOp::PauliRotation(_) = inst.op() else {
                continue;
            };
            modified |= self.small_angle_synthesis(&mut ir, cur_index)?;
        }

        ctx.ir_modified = modified;
        Ok(ir)
    }
}

// todo, return PauliRotation instead of (Pauli, AngleType)?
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

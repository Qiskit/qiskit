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
use qiskit_circuit::operations::{OperationRef, StandardGate};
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

        // todo, consider an optimization where U is skipped if P is already weight-1?

        // construct a change of basis so we can synthesize
        // our instruction as a rotation around a single-qubit axis:
        // PauliRotation(P, \phi)
        // = exp(-i \pi \phi P / 2)
        // = exp(i \pi/4 U) exp(-i \pi \phi Q / 2) exp(-i \pi/4 U), where Q is a weight-1 Pauli string
        // = exp(i \pi/4 U) (V exp(-i \pi \phi Z_k / 2) V^\dagger) exp(-i \pi/4 U)
        // \approx exp(i \pi/4 U) (V G_m..G_1 V^\dagger) exp(-i \pi/4 U)
        //
        // there always exists a convenient choice of U
        // defined to be anticommuting with the first non-identity Pauli in P (index k)
        // and identical to P everywhere else.
        let Some(k) = p_paulis.as_slice().iter().position(|&p| p != Pauli::I) else {
            // if paulis is all identity, return early
            // but will leave a small-angle global phase rotation
            // should they be removed instead of ignored?
            return Ok(false);
        };
        // P = exp(i \pi/4 U) Q exp(-i \pi/4 U)
        // U_k = (choice of) anticommuting Pauli with P_k
        // then Q = exp(-i \pi/4 U) P exp(i \pi/4 U) = +i P U, so
        // Q_k = +i P_k U_k (e.g. +i XZ = +i(-iY) = +Y)
        // Q_j = P_j U_j = P_j P_j = I for j != k
        let (u_k, q_k) = match p_paulis.as_slice()[k] {
            Pauli::X => (Pauli::Z, Pauli::Y),
            Pauli::Y => (Pauli::X, Pauli::Z),
            Pauli::Z => (Pauli::Y, Pauli::X),
            Pauli::I => unreachable!(),
        };
        let mut u_paulis = p_paulis.as_slice().to_vec();
        u_paulis[k] = u_k;
        let u_paulis = PauliString::new(u_paulis);

        // todo, remove this and fold it into the match cases parsing gridsynth?
        // next, prep the change of basis V
        let _v = match q_k {
            Pauli::X => Pauli::I,
            Pauli::Y => Pauli::I,
            Pauli::Z => Pauli::I,
            Pauli::I => unreachable!(),
        };

        // todo, fix with AngleType % implementation
        let phi = AngleType::new(angle.get().rem_euclid(AngleType::S_LIKE.get()));
        let circuit_res = gridsynth_rz(phi.as_rad(), self.epsilon)?;

        // todo, push directly into ir instead of a temporary Vec?
        // todo, actually perform the change of basis V
        let mut g_sequence = Vec::new();
        for inst in circuit_res.data() {
            let OperationRef::StandardGate(gate) = inst.op.view() else {
                unreachable!()
            };
            match gate {
                StandardGate::T => g_sequence.push((Pauli::Z, AngleType::T_LIKE)),
                StandardGate::S => g_sequence.push((Pauli::Z, AngleType::S_LIKE)),
                StandardGate::X => g_sequence.push((Pauli::X, AngleType::PAULI_LIKE)),
                StandardGate::H => g_sequence.extend([
                    (Pauli::Z, AngleType::S_LIKE),
                    (Pauli::X, AngleType::S_LIKE),
                    (Pauli::Z, AngleType::S_LIKE),
                ]),
                _ => unreachable!("unexpected gate from gridsynth_rz"),
            }
        }

        // write back the synthesized gate sequence
        {
            ir.instructions_mut().insert_before(
                idx,
                MirInstruction::new(
                    MirOp::PauliRotation(PauliRotation::new(u_paulis.clone(), AngleType::S_LIKE)),
                    qids.clone(),
                    SymbolIdList::default(),
                    SymbolIdList::default(),
                ),
            );

            // padded with Id, so written with respect to the full qid
            for (g_pauli, g_angle) in g_sequence {
                let mut padded_g = vec![Pauli::I; u_paulis.len()];
                padded_g[k] = g_pauli;
                let padded_g = PauliString::new(padded_g);
                ir.instructions_mut().insert_before(
                    idx,
                    MirInstruction::new(
                        MirOp::PauliRotation(PauliRotation::new(padded_g, g_angle)),
                        qids.clone(),
                        SymbolIdList::default(),
                        SymbolIdList::default(),
                    ),
                );
            }

            // todo, fix negating S_LIKE
            // AngleType doesnt have Mul or Neg implementations
            ir.instructions_mut().insert_before(
                idx,
                MirInstruction::new(
                    MirOp::PauliRotation(PauliRotation::new(
                        u_paulis,
                        AngleType::new(-AngleType::S_LIKE.get()),
                    )),
                    qids.clone(),
                    SymbolIdList::default(),
                    SymbolIdList::default(),
                ),
            );
        }

        // todo, edge cases on angle-phi (?)
        // finally, update the original instruction's angle
        let clifford_remainder = AngleType::new(angle.get() - phi.get());
        if clifford_remainder.get() == 0.0 {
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

#[cfg(test)]
mod test {
    use super::*;

    use qiskit_mir::ops::pbc;

    /// A Mir with one rotation by 0.1 about X on the first virtual qid and Z on the second.
    fn small_angle_mir() -> Mir {
        let mut mir = Mir::new();
        let q0 = mir.resource_table_mut().add_qid(QidInfo::base(1)).unwrap();
        let q1 = mir.resource_table_mut().add_qid(QidInfo::base(1)).unwrap();
        let rot = pbc::PauliRotation::new(
            pbc::PauliString::new(vec![pbc::Pauli::X, pbc::Pauli::Z]),
            pbc::AngleType::new(0.1),
        );
        mir.instructions_mut().push_back(MirInstruction::new(
            MirOp::PauliRotation(rot),
            QidList::new(vec![q0, q1]),
            SymbolIdList::default(),
            SymbolIdList::default(),
        ));
        mir
    }

    #[test]
    fn test_small_angle_synthesis_pass() {
        let pass = SmallAngleSynthesis::new(1e-10);
        let (_mir, _) = pass
            .into_passmanager()
            .run::<_, Mir>(small_angle_mir())
            .unwrap();
        // TODO, assert correctness
    }
}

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

use qiskit_mir::prelude::*;
use qiskit_passmanager::{PassContext, StaticPass};

pub fn small_angle_synthesis(_mir: &mut Mir) -> anyhow::Result<()> {
    todo!()
}

/// `StaticPass` that synthesizes small-angle Pauli rotations.
pub struct SmallAngleSynthesis;

impl StaticPass<Mir> for SmallAngleSynthesis {
    fn run(&self, mut mir: Box<Mir>, _context: &mut PassContext) -> anyhow::Result<Box<Mir>> {
        small_angle_synthesis(&mut mir)?;
        Ok(mir)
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
    fn test_small_angle_synthesis() {
        let mut mir = small_angle_mir();
        small_angle_synthesis(&mut mir).unwrap();
    }

    #[test]
    fn test_small_angle_synthesis_pass() {
        let mir = small_angle_mir();
        SmallAngleSynthesis
            .into_passmanager()
            .run::<_, Mir>(mir)
            .unwrap();
    }
}

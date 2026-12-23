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

//! Definition of Instruction and InstructionList used in Qiskit Middle IR.

use crate::line_graph;
use crate::ops::{
    MirCustomOp, MirOp,
    MirOp::{BoolNot, PauliMeasure, PauliRotation},
    pbc::PauliString,
};
use crate::qid::{OverlapChecker, Qid, QidList, table::ResourceTable};
use crate::symbol_table::{SymbolId, SymbolIdList, SymbolTable, SymbolType};
use std::fmt;
use thiserror::Error;

/// Instruction in Qiskit Middle IR
///
/// This represents an instruction in MIR. Each instruction consists of an
/// operation, a list of Quantum IDs, a list of SymbolIds of arguments and a
/// list of SymbolIds for returns. Any of these lists may be empty, indicating
/// that the specific field is not required for the given operation. For
/// example, a `PauliRotation` does not "return" any values and thus the
/// `returns` field should be an empty vector. Similarly, a branch operation
/// does not operate on, or effect any QuantumIDs and thus the `qids` list
/// should be empty.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "mem_dbg", derive(mem_dbg::MemSize, mem_dbg::MemDbg))]
pub struct MirInstruction {
    op: MirOp,
    qids: QidList,
    args: SymbolIdList,
    returns: SymbolIdList, // Or just SymbolId
}

impl MirInstruction {
    pub fn new(op: MirOp, qids: QidList, args: SymbolIdList, returns: SymbolIdList) -> Self {
        Self {
            op,
            qids,
            args,
            returns,
        }
    }

    pub fn op(&self) -> &MirOp {
        &self.op
    }
    pub fn op_mut(&mut self) -> &mut MirOp {
        &mut self.op
    }

    pub fn qids(&self) -> &QidList {
        &self.qids
    }

    pub fn qids_mut(&mut self) -> &mut QidList {
        &mut self.qids
    }

    pub fn args(&self) -> &SymbolIdList {
        &self.args
    }
    pub fn returns(&self) -> &SymbolIdList {
        &self.returns
    }

    /// Run verification on an Mir instruction.
    ///
    /// This verification ensures that assumptions for each instruction, and its
    /// containing operation, hold. Currently, the following assumptions must
    /// hold for all `MirInstruction`s:
    ///   - All [`Qid`]s must exist in the [`ResourceTable`]
    ///   - None of the [`Qid`]s can be aliased
    ///
    /// In addition to general verification for every instruction, op-specific
    /// verification is also run. Currently this is encapsulated in
    /// `MirInstruction::verify_pauli_op()` method, but will expand as more
    /// operations are added.
    ///
    /// TODO: The following verifications need to be added:
    ///   - All [SymbolIds](crate::symbol_table::SymbolId) in the `args` and `returns`
    ///     list must exist in the [SymbolTable](crate::symbol_table::SymbolTable).
    pub fn verify(
        &self,
        resource_table: &ResourceTable,
        symbol_table: &SymbolTable,
    ) -> Result<(), InstructionVerificationError> {
        let mut overlap_checker = OverlapChecker::new(resource_table);
        self.verify_with_checker(resource_table, symbol_table, &mut overlap_checker)
    }

    /// Run [`verify`](Self::verify) with a reusable [`OverlapChecker`].
    pub(crate) fn verify_with_checker(
        &self,
        resource_table: &ResourceTable,
        symbol_table: &SymbolTable,
        overlap_checker: &mut OverlapChecker,
    ) -> Result<(), InstructionVerificationError> {
        // Verify all Qids exist in the ResourceTable
        for &q in self.qids().inner().iter() {
            if resource_table.info(q).is_none() {
                return Err(InstructionVerificationError::QidNotFound { qid: q })?;
            }
        }

        // Verify none of the Qids are aliased to each other
        if overlap_checker.overlap(self.qids().inner().iter().copied()) {
            return Err(InstructionVerificationError::AliasedQids);
        }

        // TODO: Verify all SymbolIds exist in the SymbolTable.

        // Perform op-specific verification
        match &self.op {
            PauliRotation(pauli_rotation) => {
                self.verify_pauli_op(pauli_rotation.paulis(), resource_table, 0)?;
            }
            PauliMeasure(pauli_measure) => {
                self.verify_pauli_op(pauli_measure.paulis(), resource_table, 1)?;
            }
            MirOp::CustomOperation(custom_op) => {
                self.verify_custom_op(custom_op.as_ref(), resource_table, symbol_table)?;
            }
            BoolNot => {
                self.verify_bool_not(symbol_table)?;
            }
        }
        Ok(())
    }

    /// Perform verification on the
    /// [PauliMeasure](crate::ops::pbc::PauliMeasure) and
    /// [PauliRotation](crate::ops::pbc::PauliRotation) operations.
    ///
    /// For [PauliMeasure](crate::ops::pbc::PauliMeasure) and
    /// [PauliRotation](crate::ops::pbc::PauliRotation) operations, the width of
    /// the [`Qid`]s on the instruction must match the number of
    /// [Pauli](crate::ops::pbc::Pauli)s in the provided [`PauliString`] on the
    /// operation. This also prevents any [`Qid`] from having an
    /// [`BitLayout::Abstract`] layout (i.e., the [`Qid`] must have a known
    /// width).
    ///
    /// Pauli operations must have no arguments.
    /// [PauliRotation](crate::ops::pbc::PauliRotation) must have no returns, while
    /// [PauliMeasure](crate::ops::pbc::PauliMeasure) must have exactly one return.
    fn verify_pauli_op(
        &self,
        paulis: &PauliString,
        resource_table: &ResourceTable,
        len_returns: u32,
    ) -> Result<(), InstructionVerificationError> {
        // Walk the QidList and check all Qids exist in the ResourceTable, are
        // not Abstract, and collect the total number.
        let mut total_qids = 0;
        for q in self.qids().inner().iter() {
            total_qids += resource_table
                .info(*q)
                .ok_or(InstructionVerificationError::QidNotFound { qid: *q })?
                .width()
                .ok_or(InstructionVerificationError::AbstractQidNotAllowed { qid: *q })?;
        }

        // Ensure total Qids match the number of Paulis
        if total_qids != paulis.len() as u32 {
            return Err(InstructionVerificationError::QidWidthMismatch {
                len1: total_qids,
                len2: paulis.len() as u32,
            });
        }

        // Ensure args is empty and returns is len_returns
        if !self.args().is_empty() || self.returns().len() as u32 != len_returns {
            return Err(InstructionVerificationError::OperandCountMismatch {
                expected_args: 0,
                expected_returns: len_returns,
                found_args: self.args().len() as u32,
                found_returns: self.returns().len() as u32,
            });
        }

        Ok(())
    }

    fn verify_custom_op(
        &self,
        custom_op: &dyn MirCustomOp,
        resource_table: &ResourceTable,
        symbol_table: &SymbolTable,
    ) -> Result<(), InstructionVerificationError> {
        // 1. Verify the total Qid width matches op.qid_width()
        let mut total_width = 0;
        for q in self.qids().inner().iter() {
            total_width += resource_table
                .info(*q)
                .ok_or(InstructionVerificationError::QidNotFound { qid: *q })?
                .width()
                .ok_or(InstructionVerificationError::AbstractQidNotAllowed { qid: *q })?;
        }
        if total_width != custom_op.qid_width() {
            return Err(InstructionVerificationError::QidWidthMismatch {
                len1: total_width,
                len2: custom_op.qid_width(),
            });
        }

        // 2. Verify all classical symbols (args and returns) exist in the SymbolTable
        for &sym_id in self.args.inner().iter().chain(self.returns.inner()) {
            symbol_table
                .get(sym_id)
                .ok_or(InstructionVerificationError::SymbolNotFound { sym_id })?;
        }

        // 3. Delegate to op-specific verification
        custom_op.verify(self, resource_table, symbol_table)?;

        Ok(())
    }

    /// Verify BoolNot instruction. It verify that:
    /// 1. The instruction qids list is empty.
    /// 2. The instruction has one arg, and one returns.
    /// 3. Both `SymbolId`s exist in the `SymbolTable`.
    /// 4. Both symbols type is `SymbolType::Bool`.
    fn verify_bool_not(
        &self,
        symbol_table: &SymbolTable,
    ) -> Result<(), InstructionVerificationError> {
        if !self.qids.is_empty() {
            return Err(InstructionVerificationError::QidWidthMismatch {
                len1: self.qids.len() as u32,
                len2: 0,
            });
        }
        if self.args.len() != 1 || self.returns.len() != 1 {
            return Err(InstructionVerificationError::OperandCountMismatch {
                expected_args: 1,
                expected_returns: 1,
                found_args: self.args.len() as u32,
                found_returns: self.returns.len() as u32,
            });
        }
        for sym_id in [self.args.inner()[0], self.returns.inner()[0]] {
            let symbol = symbol_table
                .get(sym_id)
                .ok_or(InstructionVerificationError::SymbolNotFound { sym_id })?;
            if symbol.symbol_type() != SymbolType::Bool {
                return Err(InstructionVerificationError::SymbolTypeMismatch {
                    sym_id,
                    expected: SymbolType::Bool,
                    found: symbol.symbol_type(),
                });
            }
        }
        Ok(())
    }
}

impl fmt::Display for MirInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} = {}", self.returns, self.op)?;
        if !self.qids.is_empty() {
            write!(f, ", {}", self.qids)?;
        }
        if !self.args.is_empty() {
            write!(f, ", {}", self.args)?;
        }
        Ok(())
    }
}

#[derive(Error, Debug)]
pub enum InstructionVerificationError {
    #[error("Qid width ({}) does not match expected width ({})", len1, len2)]
    QidWidthMismatch { len1: u32, len2: u32 },
    #[error("Qid {} not found in resource table.", qid)]
    QidNotFound { qid: Qid },
    #[error("Abstract Qid {} not allowed (no width specified)", qid)]
    AbstractQidNotAllowed { qid: Qid },
    #[error("Overlapping Qids")]
    AliasedQids,
    #[error(
        "Operand count mismatch: expected {} args and {} returns, found {} args and {} returns",
        expected_args,
        expected_returns,
        found_args,
        found_returns
    )]
    OperandCountMismatch {
        expected_args: u32,
        expected_returns: u32,
        found_args: u32,
        found_returns: u32,
    },
    #[error("Invalid operation parameter: {}", reason)]
    InvalidOpParameter { reason: String },
    #[error("Symbol {} not found in symbol table", sym_id)]
    SymbolNotFound { sym_id: SymbolId },
    #[error("Symbol {} has type {:?}, expected {:?}", sym_id, found, expected)]
    SymbolTypeMismatch {
        sym_id: SymbolId,
        found: SymbolType,
        expected: SymbolType,
    },
}

pub struct MirInstructionIndex(line_graph::Index);

impl MirInstructionIndex {
    pub fn inner(&self) -> line_graph::Index {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::Mir;
    use crate::ops::pbc::{AngleType, Pauli, PauliMeasure, PauliRotation, PauliString};
    use crate::qid::{BitLayout, Qid, QidInfo, QidSpace};
    use crate::symbol_table::{Symbol, SymbolTable, SymbolType};

    fn create_pauli_rotation_op(pauli: Pauli, size: usize, angle: f64) -> MirOp {
        MirOp::PauliRotation(PauliRotation::new(
            PauliString::new(vec![pauli; size]),
            AngleType::new(angle),
        ))
    }

    #[test]
    fn test_create_measurement_instruction_with_bool_symbol() {
        let mut symbol_table = SymbolTable::default();
        let sym_id = symbol_table
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();
        let op = MirOp::PauliMeasure(PauliMeasure::new(PauliString::new(vec![Pauli::I])));
        let instr = MirInstruction {
            op: op.clone(),
            qids: QidList::new(vec![Qid::virt(0)]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::new(vec![sym_id]),
        };

        assert_eq!(*instr.op(), op);
        assert_eq!(instr.returns().len(), 1);
        let ret_id = instr.returns().inner()[0];
        assert_eq!(ret_id, sym_id);
        let symbol = symbol_table.get(ret_id).unwrap();
        assert_eq!(symbol.name(), "c0");
        assert_eq!(symbol.symbol_type(), SymbolType::Bool);
    }

    #[test]
    fn test_create_instruction() {
        let instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::I, 8, 0.5),
            qids: QidList::new(vec![Qid::virt(0); 8]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        assert_eq!(*instr.op(), create_pauli_rotation_op(Pauli::I, 8, 0.5));
        assert_eq!(instr.qids().len(), 8);
        assert_eq!(instr.args().len(), 0);
        assert_eq!(instr.returns().len(), 0);
    }

    #[test]
    fn test_instruction_list() {
        let mut mir = Mir::new();

        let resource_table = mir.resource_table_mut();
        let qids = (0..8)
            .map(|_| resource_table.add_qid(QidInfo::base(1)).unwrap())
            .collect::<Vec<_>>();

        let instr_list = mir.instructions_mut();

        let instr1 = MirInstruction {
            op: create_pauli_rotation_op(Pauli::X, 8, 0.5),
            qids: QidList::new(qids.clone()),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        let instr2 = MirInstruction {
            op: create_pauli_rotation_op(Pauli::Y, 8, 0.5),
            qids: QidList::new(qids.clone()),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        let instr3 = MirInstruction {
            op: create_pauli_rotation_op(Pauli::Z, 8, 0.5),
            qids: QidList::new(qids),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        let check_list = [instr3.clone(), instr1.clone(), instr2.clone()];

        instr_list.push_back(instr1);
        instr_list.push_back(instr2);
        instr_list.push_front(instr3);

        // Iterate through the instruction list.
        // Expect to find instr3, instr1, instr2
        for (index, instr) in instr_list.iter_main().enumerate() {
            assert_eq!(*instr.weight(), check_list[index])
        }

        mir.verify().unwrap();
    }

    #[test]
    fn test_invalid_pauli_instruction() {
        let mut resource_table = ResourceTable::new(QidSpace::Virtual);
        let symbol_table = SymbolTable::default();
        let qid_len = 8;
        let pauli_len = 4;
        let qids = (0..qid_len)
            .map(|_| resource_table.add_qid(QidInfo::base(1)).unwrap())
            .collect::<Vec<_>>();
        let instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::X, pauli_len, 0.5),
            qids: QidList::new(qids),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        let result = instr.verify(&resource_table, &symbol_table);

        assert!(matches!(
            result,
            Err(InstructionVerificationError::QidWidthMismatch {
                len1: _qid_len,
                len2: _pauli_len
            })
        ));
    }
    #[test]
    fn test_missing_qid() {
        let resource_table = ResourceTable::new(QidSpace::Virtual);
        let symbol_table = SymbolTable::default();
        let qid = Qid::virt(0);
        let instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::X, 1, 0.5),
            qids: QidList::new(vec![qid; 1]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        let result = instr.verify(&resource_table, &symbol_table);

        assert!(matches!(
            result,
            Err(InstructionVerificationError::QidNotFound { qid: _ })
        ));
    }

    #[test]
    fn test_abstract_qid() {
        let mut resource_table = ResourceTable::new(QidSpace::Virtual);
        let symbol_table = SymbolTable::default();
        // Qid with Abstract layout cannot be used in instructions because they
        // have no width associated with them
        let qid = resource_table
            .add_qid(QidInfo::new(BitLayout::Abstract))
            .unwrap();

        let bad_instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::X, 1, 0.5),
            qids: QidList::new(vec![qid]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        assert!(
            matches!(
                bad_instr.verify(&resource_table, &symbol_table),
                Err(InstructionVerificationError::AbstractQidNotAllowed { qid: _ })
            ),
            "Missed identifying abstract Qid in instruction"
        );
    }

    #[test]
    fn test_wide_qids() {
        let mut resource_table = ResourceTable::new(QidSpace::Virtual);
        let symbol_table = SymbolTable::default();
        let qid_container = resource_table.add_qid(QidInfo::base(2)).unwrap();

        let qid_member1 = resource_table.add_qid(QidInfo::base(1)).unwrap();
        let qid_member2 = resource_table.add_qid(QidInfo::base(1)).unwrap();

        resource_table
            .mark_contains(qid_container, qid_member1)
            .unwrap();
        resource_table
            .mark_contains(qid_container, qid_member2)
            .unwrap();

        let mut good_instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::X, 2, 0.5),
            qids: QidList::new(vec![qid_container]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        good_instr.verify(&resource_table, &symbol_table).unwrap();

        good_instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::Y, 2, 0.5),
            qids: QidList::new(vec![qid_member1, qid_member2]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        good_instr.verify(&resource_table, &symbol_table).unwrap();

        let mut bad_instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::Z, 3, 0.5),
            qids: QidList::new(vec![qid_member1, qid_member2]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        assert!(
            matches!(
                bad_instr.verify(&resource_table, &symbol_table),
                Err(InstructionVerificationError::QidWidthMismatch { len1: 2, len2: 3 })
            ),
            "Mismatched operand lengths"
        );

        bad_instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::I, 1, 0.5),
            qids: QidList::new(vec![qid_container]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        assert!(
            matches!(
                bad_instr.verify(&resource_table, &symbol_table),
                Err(InstructionVerificationError::QidWidthMismatch { len1: 2, len2: 1 }),
            ),
            "Mismatched operand lengths",
        );
    }

    #[test]
    fn test_aliased_qids() {
        let mut resource_table = ResourceTable::new(QidSpace::Virtual);
        let symbol_table = SymbolTable::default();
        let qid_container = resource_table.add_qid(QidInfo::base(2)).unwrap();
        let qid_member1 = resource_table.add_qid(QidInfo::base(1)).unwrap();
        let qid_member2 = resource_table.add_qid(QidInfo::base(1)).unwrap();

        resource_table
            .mark_contains(qid_container, qid_member1)
            .unwrap();
        resource_table
            .mark_contains(qid_container, qid_member2)
            .unwrap();

        let good_instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::X, 2, 0.5),
            qids: QidList::new(vec![qid_member1, qid_member2]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        // This should pass verification because Qids do not overlap
        good_instr.verify(&resource_table, &symbol_table).unwrap();

        let bad_instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::X, 3, 0.5),
            qids: QidList::new(vec![qid_container, qid_member1]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };

        assert!(
            matches!(
                bad_instr.verify(&resource_table, &symbol_table),
                Err(InstructionVerificationError::AliasedQids)
            ),
            "Missed identifying aliased qids"
        );
    }

    #[test]
    fn test_bool_not() {
        let mut resource_table = ResourceTable::new(QidSpace::Virtual);
        let mut symbol_table = SymbolTable::default();
        let qid = resource_table.add_qid(QidInfo::base(1)).unwrap();
        let src = symbol_table
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();
        let dest = symbol_table
            .add(Symbol::new("c1".to_string(), SymbolType::Bool))
            .unwrap();
        let instr = MirInstruction {
            op: MirOp::BoolNot,
            qids: QidList::new(vec![]),
            args: SymbolIdList::new(vec![src]),
            returns: SymbolIdList::new(vec![dest]),
        };
        instr.verify(&resource_table, &symbol_table).unwrap();

        let instr_wrong_arity = MirInstruction {
            op: MirOp::BoolNot,
            qids: QidList::new(vec![]),
            args: SymbolIdList::new(vec![]),
            returns: SymbolIdList::new(vec![dest]),
        };
        assert!(matches!(
            instr_wrong_arity.verify(&resource_table, &symbol_table),
            Err(InstructionVerificationError::OperandCountMismatch {
                expected_args: 1,
                expected_returns: 1,
                found_args: 0,
                found_returns: 1,
            })
        ));

        let instr_with_qids = MirInstruction {
            op: MirOp::BoolNot,
            qids: QidList::new(vec![qid]),
            args: SymbolIdList::new(vec![]),
            returns: SymbolIdList::new(vec![dest]),
        };
        assert!(matches!(
            instr_with_qids.verify(&resource_table, &symbol_table),
            Err(InstructionVerificationError::QidWidthMismatch { len1: 1, len2: 0 })
        ));
    }

    #[test]
    fn test_pauli_op_operand_counts() {
        // MirInstruction::verify() should enforce PauliRotation and PauliMeasure
        // have no args, and either no returns for PauliRotation or one return for PauliMeasure.
        let mut resource_table = ResourceTable::new(QidSpace::Virtual);
        let mut symbol_table = SymbolTable::default();
        let qid = resource_table.add_qid(QidInfo::base(1)).unwrap();
        let sym = symbol_table
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();
        let rotation = create_pauli_rotation_op(Pauli::X, 1, 0.5);
        let measure = MirOp::PauliMeasure(PauliMeasure::new(PauliString::new(vec![Pauli::Z])));

        for (op, args, returns) in [
            (&rotation, 1, 0),
            (&rotation, 0, 1),
            (&measure, 1, 1),
            (&measure, 0, 2),
            (&measure, 0, 0),
        ] {
            let instr = MirInstruction {
                op: op.clone(),
                qids: QidList::new(vec![qid]),
                args: SymbolIdList::new(vec![sym; args]),
                returns: SymbolIdList::new(vec![sym; returns]),
            };
            assert!(matches!(
                instr.verify(&resource_table, &symbol_table),
                Err(InstructionVerificationError::OperandCountMismatch { .. })
            ));
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_replace_whole_qids_list() {
        let mut instr = MirInstruction {
            op: create_pauli_rotation_op(Pauli::I, 2, 0.5),
            qids: QidList::new(vec![Qid::virt(0), Qid::virt(1)]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        };
        let qids_list2 = QidList::new(vec![Qid::virt(1), Qid::virt(0)]);

        *instr.qids_mut() = qids_list2.clone();
        assert_eq!(*instr.qids(), qids_list2);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn line_graph_of_instructions_round_trips() {
        let mut symbol_table = SymbolTable::default();
        let sym_id = symbol_table
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();
        let mut instructions: line_graph::LineGraph<MirInstruction> = line_graph::LineGraph::new();
        instructions.push_back(MirInstruction {
            op: MirOp::PauliRotation(PauliRotation::new(
                PauliString::new(vec![Pauli::X; 2]),
                AngleType::new(0.5),
            )),
            qids: QidList::new(vec![Qid::virt(0), Qid::virt(1)]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::default(),
        });
        instructions.push_back(MirInstruction {
            op: MirOp::PauliMeasure(PauliMeasure::new(PauliString::new(vec![Pauli::Z; 2]))),
            qids: QidList::new(vec![Qid::virt(1), Qid::virt(3)]),
            args: SymbolIdList::default(),
            returns: SymbolIdList::new(vec![sym_id]),
        });

        let json_dump = serde_json::to_string(&instructions).unwrap();
        let restored: line_graph::LineGraph<MirInstruction> =
            serde_json::from_str(&json_dump).unwrap();

        let orig_instrs: Vec<&MirInstruction> =
            instructions.iter_main().map(|n| n.weight()).collect();
        let restored_instrs: Vec<&MirInstruction> =
            restored.iter_main().map(|n| n.weight()).collect();

        assert_eq!(orig_instrs, restored_instrs);
    }
}

#[cfg(test)]
mod custom_ops_tests {
    use super::*;
    use crate::ops::pbc::{AngleType, Pauli, PauliMeasure, PauliRotation, PauliString};
    use crate::ops::test_custom_operations::{
        CustomBoolNot, CustomPauliMeasure, CustomPauliRotation,
    };
    use crate::qid::{BitLayout, QidInfo, QidList, QidSpace, ResourceTable};
    use crate::symbol_table::{Symbol, SymbolIdList, SymbolTable, SymbolType};

    #[test]
    fn test_verify_custom_pauli_rotation_instruction() {
        let mut resources = ResourceTable::new(QidSpace::Virtual);
        let q0 = resources.add_qid(QidInfo::new(BitLayout::Base(1))).unwrap();
        let q1 = resources.add_qid(QidInfo::new(BitLayout::Base(1))).unwrap();
        let sym_table = SymbolTable::default();

        let pauli_rot = PauliRotation::new(
            PauliString::new(vec![Pauli::X, Pauli::X]),
            AngleType::new(0.25),
        );
        let op = MirOp::CustomOperation(Box::new(CustomPauliRotation(pauli_rot)));

        // 1. Valid 2-qubit Pauli rotation
        let instr = MirInstruction::new(
            op.clone(),
            QidList::new(vec![q0, q1]),
            SymbolIdList::default(),
            SymbolIdList::default(),
        );
        assert!(instr.verify(&resources, &sym_table).is_ok());

        // 2. Qubit mismatch (only 1 qubit passed for a 2-qubit rotation)
        let invalid_instr = MirInstruction::new(
            op,
            QidList::new(vec![q0]),
            SymbolIdList::default(),
            SymbolIdList::default(),
        );
        let err = invalid_instr.verify(&resources, &sym_table).unwrap_err();
        assert!(matches!(
            err,
            InstructionVerificationError::QidWidthMismatch { len1: 1, len2: 2 }
        ));
    }

    #[test]
    fn test_verify_custom_pauli_measure_instruction() {
        let mut resources = ResourceTable::new(QidSpace::Virtual);
        let q0 = resources.add_qid(QidInfo::new(BitLayout::Base(1))).unwrap();
        let q1 = resources.add_qid(QidInfo::new(BitLayout::Base(1))).unwrap();
        let mut sym_table = SymbolTable::default();
        let c0 = sym_table
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();

        let pauli_meas = PauliMeasure::new(PauliString::new(vec![Pauli::Z, Pauli::Z]));
        let op = MirOp::CustomOperation(Box::new(CustomPauliMeasure(pauli_meas)));

        // 1. Valid 2-qubit Pauli measurement with 1 return bit
        let instr = MirInstruction::new(
            op.clone(),
            QidList::new(vec![q0, q1]),
            SymbolIdList::default(),
            SymbolIdList::new(vec![c0]),
        );
        assert!(instr.verify(&resources, &sym_table).is_ok());

        // 2. Missing return symbol (expected 1 clbit return)
        let invalid_instr = MirInstruction::new(
            op,
            QidList::new(vec![q0, q1]),
            SymbolIdList::default(),
            SymbolIdList::default(),
        );
        let err = invalid_instr.verify(&resources, &sym_table).unwrap_err();
        assert!(matches!(
            err,
            InstructionVerificationError::OperandCountMismatch {
                expected_returns: 1,
                found_returns: 0,
                ..
            }
        ));
    }

    #[test]
    fn test_verify_custom_bool_not_instruction() {
        let resources = ResourceTable::new(QidSpace::Virtual);
        let mut sym_table = SymbolTable::default();
        let src = sym_table
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();
        let dest = sym_table
            .add(Symbol::new("c1".to_string(), SymbolType::Bool))
            .unwrap();
        let op = MirOp::CustomOperation(Box::new(CustomBoolNot));

        // 1. Valid: no qids, one Bool arg and one Bool return
        let instr = MirInstruction::new(
            op.clone(),
            QidList::new(vec![]),
            SymbolIdList::new(vec![src]),
            SymbolIdList::new(vec![dest]),
        );
        assert!(instr.verify(&resources, &sym_table).is_ok());

        // A table that only contains the arg symbol (it gets the same id as `src`).
        let mut only_src = SymbolTable::default();
        only_src
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();

        // Return symbol that is not in the symbol table (arg is present)
        let instr_missing_return = MirInstruction::new(
            op,
            QidList::new(vec![]),
            SymbolIdList::new(vec![src]),
            SymbolIdList::new(vec![dest]),
        );
        assert!(matches!(
            instr_missing_return
                .verify(&resources, &only_src)
                .unwrap_err(),
            InstructionVerificationError::SymbolNotFound { sym_id } if sym_id == dest
        ));
    }
}

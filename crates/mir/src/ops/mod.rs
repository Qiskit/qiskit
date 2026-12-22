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

//! Definition of operations in Qiskit MIR.
//!
//! Each file represents a different logical category of operations.

pub mod custom;
pub mod pbc;

use crate::ops::pbc::{PauliMeasure, PauliProjection, PauliRotation};
use crate::symbol_table::SymbolType;
pub use custom::MirCustomOp;
use std::fmt;

/// The operands required by an operation.
pub struct OpSignature {
    /// Total width of the qids.
    pub width: u32,
    /// Types of the classical arguments.
    pub args: &'static [SymbolType],
    /// Types of the classical returns.
    pub returns: &'static [SymbolType],
}
/// Interface for declaring the operands each [`MirOp`] requires of its [`MirInstruction`].
///
/// [`MirInstruction`]: crate::instruction::MirInstruction
pub trait GenericMirOp {
    /// The operands this operation requires, checked by
    /// [`MirInstruction::verify`](crate::instruction::MirInstruction::verify).
    fn signature(&self) -> OpSignature;
}

/// Enum to track the various Operations in MIR.
///
/// This is intended to be grouped by logical category of operations (e.g.,
/// quantum, control flow, classical, etc).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "mem_dbg", derive(mem_dbg::MemSize, mem_dbg::MemDbg))]
pub enum MirOp {
    // Quantum operations
    PauliRotation(PauliRotation),
    PauliMeasure(PauliMeasure),
    PauliProjection(PauliProjection),

    // Classical operations
    /// Logical NOT of a classical bit.
    ///
    /// This instruction has a single arg (a boolean symbol) - the source clbit.
    /// It has a single return with (a boolean symbol) - the destination bit.
    /// Semantics: returns[0] = NOT(args[0]).
    BoolNot,

    // Custom operations
    /// A user-defined operation, implemented through the MirCustomOp trait.    
    CustomOperation(Box<dyn MirCustomOp>),
}

// TODO: give BoolNot its own type, so every op defines its own signature.
impl GenericMirOp for MirOp {
    fn signature(&self) -> OpSignature {
        match self {
            MirOp::PauliRotation(op) => op.signature(),
            MirOp::PauliMeasure(op) => op.signature(),
            MirOp::PauliProjection(op) => op.signature(),
            MirOp::CustomOperation(op) => op.signature(),
            MirOp::BoolNot => OpSignature {
                width: 0,
                args: &[SymbolType::Bool],
                returns: &[SymbolType::Bool],
            },
        }
    }
}

impl fmt::Display for MirOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MirOp::PauliRotation(rotation) => write!(f, "{rotation}"),
            MirOp::PauliMeasure(measurement) => write!(f, "{measurement}"),
            MirOp::PauliProjection(proj) => write!(f, "{proj}"),
            MirOp::BoolNot => write!(f, "BoolNot()"),
            MirOp::CustomOperation(op) => write!(f, "{op}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::pbc::{AngleType, Pauli, PauliMeasure, PauliRotation, PauliString};

    #[test]
    fn test_mir_op() {
        let pauli_rotation_op =
            PauliRotation::new(PauliString::new(vec![Pauli::I; 8]), AngleType::new(0.5));
        let mir_op = MirOp::PauliRotation(pauli_rotation_op);

        let mir_op2 = MirOp::PauliRotation(PauliRotation::new(
            PauliString::new(vec![Pauli::I; 8]),
            AngleType::new(0.5),
        ));

        let mir_op3 = MirOp::PauliMeasure(PauliMeasure::new(PauliString::new(vec![Pauli::I; 8])));

        assert_eq!(mir_op, mir_op2);
        assert_ne!(mir_op2, mir_op3);
    }
}

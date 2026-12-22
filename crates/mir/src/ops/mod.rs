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

pub mod pbc;

use std::any::Any;
use std::fmt::{self, Debug};

use dyn_clone::DynClone;
use qiskit_util::dyn_types::DynEq;

use crate::instruction::{InstructionVerificationError, MirInstruction};
use crate::ops::pbc::{PauliMeasure, PauliProjection, PauliRotation};
use crate::qid::ResourceTable;
use crate::symbol_table::{SymbolTable, SymbolType};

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
pub trait GenericMirOp {
    /// The operands this operation requires.
    fn signature(&self) -> OpSignature;
}

/// Trait that defines the interface for custom operations in Qiskit MIR.
pub trait MirCustomOp: GenericMirOp + Any + Debug + Send + Sync + DynEq + DynClone {
    /// Namespace of the operation (e.g., "bicycle", "surface")
    fn namespace(&self) -> &str;

    /// Operation name within the namespace (e.g., "automorphism", "measure")
    fn name(&self) -> &str;

    // TODO: handle this as a supertrait or an inherent method(?)
    // /// Operands that this operation requires
    // fn signature(&self) -> OpSignature;

    /// Total width of the Qids this operation acts on
    fn qid_width(&self) -> u32;

    /// Op-specific validation of code parameters, layout constraints, etc.
    /// Called by MirInstruction::verify after the generic checks have passed.
    fn verify(
        &self,
        instruction: &MirInstruction,
        resources: &ResourceTable,
        symbols: &SymbolTable,
    ) -> Result<(), InstructionVerificationError>;

    /// Fully qualified name: "namespace.name"
    fn full_name(&self) -> String {
        format!("{}.{}", self.namespace(), self.name())
    }

    /// Formats the op when printing MIR; defaults to the full name, override to add parameters
    fn fmt_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.full_name())
    }

    /// Memory footprint of the op in bytes, used by `mem_dbg`; override if the op owns heap data
    fn mem_size_bytes(&self) -> usize {
        std::mem::size_of_val(self)
    }
}

impl PartialEq for dyn MirCustomOp {
    fn eq(&self, other: &Self) -> bool {
        self.dyn_eq(other)
    }
}

dyn_clone::clone_trait_object!(MirCustomOp);

impl fmt::Display for dyn MirCustomOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_op(f)
    }
}

#[cfg(feature = "mem_dbg")]
impl mem_dbg::MemSize for dyn MirCustomOp {
    fn mem_size_rec(
        &self,
        _flags: mem_dbg::SizeFlags,
        _refs: &mut mem_dbg::HashMap<usize, usize>,
    ) -> usize {
        self.mem_size_bytes()
    }
}

// Op internals are opaque to `mem_dbg`: the tree stops at the op
#[cfg(feature = "mem_dbg")]
impl mem_dbg::MemDbgImpl for dyn MirCustomOp {}

// Currently there is no support for serializing custom operation,
// So serializing such instruction produces an error.
#[cfg(feature = "serde")]
impl serde::Serialize for dyn MirCustomOp {
    fn serialize<S: serde::Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom(format!(
            "Serialization for custom MIR instruction is not supported (operation: {:?})",
            self.full_name()
        )))
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Box<dyn MirCustomOp> {
    fn deserialize<D: serde::Deserializer<'de>>(_deserializer: D) -> Result<Self, D::Error> {
        Err(serde::de::Error::custom(
            "Deserialization for custom MIR instruction is not supported",
        ))
    }
}

impl dyn MirCustomOp + 'static {
    /// Casts a reference to a CustomOperation to its original type if the correct
    /// type is specified.
    pub fn downcast_ref<T: MirCustomOp + 'static>(&self) -> Option<&T> {
        let self_as_any: &dyn Any = self;
        self_as_any.downcast_ref()
    }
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

#[cfg(test)]
pub(crate) mod test_custom_operations {
    use super::*;
    use crate::ops::pbc::{AngleType, Pauli, PauliMeasure, PauliRotation, PauliString};

    #[derive(Debug, Clone, PartialEq)]
    pub struct CustomPauliRotation(pub PauliRotation);

    impl MirCustomOp for CustomPauliRotation {
        fn fmt_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{}({})", self.full_name(), self.0)
        }

        fn namespace(&self) -> &str {
            "mir"
        }

        fn name(&self) -> &str {
            "CustomPauliRotation"
        }

        fn qid_width(&self) -> u32 {
            self.0.paulis().len() as u32
        }

        fn verify(
            &self,
            _instruction: &MirInstruction,
            _resources: &ResourceTable,
            _symbols: &SymbolTable,
        ) -> Result<(), InstructionVerificationError> {
            Ok(())
        }
    }
    impl GenericMirOp for CustomPauliRotation {
        fn signature(&self) -> OpSignature {
            self.0.signature()
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct CustomPauliMeasure(pub PauliMeasure);

    impl MirCustomOp for CustomPauliMeasure {
        fn fmt_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{}({})", self.full_name(), self.0)
        }

        fn namespace(&self) -> &str {
            "mir"
        }

        fn name(&self) -> &str {
            "CustomPauliMeasure"
        }

        fn qid_width(&self) -> u32 {
            self.0.paulis().len() as u32
        }

        fn verify(
            &self,
            instruction: &MirInstruction,
            _resources: &ResourceTable,
            _symbols: &SymbolTable,
        ) -> Result<(), InstructionVerificationError> {
            if !instruction.args().is_empty() || instruction.returns().len() != 1 {
                return Err(InstructionVerificationError::OperandCountMismatch {
                    expected_args: 0,
                    expected_returns: 1,
                    found_args: instruction.args().len() as u32,
                    found_returns: instruction.returns().len() as u32,
                });
            }
            Ok(())
        }
    }
    impl GenericMirOp for CustomPauliMeasure {
        fn signature(&self) -> OpSignature {
            self.0.signature()
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct CustomBoolNot;

    impl MirCustomOp for CustomBoolNot {
        fn namespace(&self) -> &str {
            "mir"
        }

        fn name(&self) -> &str {
            "CustomBoolNot"
        }

        fn qid_width(&self) -> u32 {
            0
        }

        fn verify(
            &self,
            instruction: &MirInstruction,
            _resources: &ResourceTable,
            _symbols: &SymbolTable,
        ) -> Result<(), InstructionVerificationError> {
            if instruction.args().len() != 1 || instruction.returns().len() != 1 {
                return Err(InstructionVerificationError::OperandCountMismatch {
                    expected_args: 1,
                    expected_returns: 1,
                    found_args: instruction.args().len() as u32,
                    found_returns: instruction.returns().len() as u32,
                });
            }
            Ok(())
        }
    }
    impl GenericMirOp for CustomBoolNot {
        fn signature(&self) -> OpSignature {
            MirOp::BoolNot.signature()
        }
    }

    fn rotation(paulis: Vec<Pauli>) -> PauliRotation {
        PauliRotation::new(PauliString::new(paulis), AngleType::new(0.5))
    }

    fn measure(paulis: Vec<Pauli>) -> PauliMeasure {
        PauliMeasure::new(PauliString::new(paulis))
    }

    #[test]
    fn test_custom_op_eq_clone_display() {
        let rot = |p| MirOp::CustomOperation(Box::new(CustomPauliRotation(rotation(p))));
        let meas = |p| MirOp::CustomOperation(Box::new(CustomPauliMeasure(measure(p))));
        let not = MirOp::CustomOperation(Box::new(CustomBoolNot));

        let rot_xz = rot(vec![Pauli::X, Pauli::Z]);
        let meas_zz = meas(vec![Pauli::Z, Pauli::Z]);

        // Equality: same type and data is equal, different data is not
        assert_eq!(rot_xz, rot(vec![Pauli::X, Pauli::Z]));
        assert_ne!(rot_xz, rot(vec![Pauli::Y, Pauli::Z]));
        assert_eq!(meas_zz, meas(vec![Pauli::Z, Pauli::Z]));
        assert_ne!(meas_zz, meas(vec![Pauli::X, Pauli::X]));
        // Different concrete types never compare equal, even with the same Pauli string
        assert_ne!(rot(vec![Pauli::Z, Pauli::Z]), meas_zz);
        // A custom op is not equal to the built-in op it mirrors
        assert_ne!(not, MirOp::BoolNot);

        // Cloning
        assert_eq!(rot_xz.clone(), rot_xz);
        assert_eq!(not.clone(), not);

        // Display: the full name, followed by the wrapped op's own Display if `fmt_op` is overridden
        assert_eq!(
            format!("{rot_xz}"),
            format!(
                "mir.CustomPauliRotation({})",
                rotation(vec![Pauli::X, Pauli::Z])
            )
        );
        assert_eq!(
            format!("{meas_zz}"),
            format!(
                "mir.CustomPauliMeasure({})",
                measure(vec![Pauli::Z, Pauli::Z])
            )
        );
        assert_eq!(format!("{not}"), "mir.CustomBoolNot");
    }

    #[test]
    fn test_downcast_and_clone_boxed_op() {
        let rotation_boxed: Box<dyn MirCustomOp> =
            Box::new(CustomPauliRotation(rotation(vec![Pauli::X])));
        let measure_boxed: Box<dyn MirCustomOp> =
            Box::new(CustomPauliMeasure(measure(vec![Pauli::Z])));

        // Downcasting to the right type works and exposes the fields
        assert_eq!(
            rotation_boxed
                .downcast_ref::<CustomPauliRotation>()
                .map(|op| op.0.angle()),
            Some(AngleType::new(0.5))
        );
        assert!(measure_boxed.downcast_ref::<CustomPauliMeasure>().is_some());

        // Downcasting to the wrong type does not
        assert!(
            rotation_boxed
                .downcast_ref::<CustomPauliMeasure>()
                .is_none()
        );
        assert!(
            measure_boxed
                .downcast_ref::<CustomPauliRotation>()
                .is_none()
        );

        // A cloned box is equal, and still the same concrete type with the same data
        let cloned = rotation_boxed.clone();
        assert_eq!(cloned.as_ref(), rotation_boxed.as_ref());
        assert_eq!(
            cloned.downcast_ref::<CustomPauliRotation>(),
            rotation_boxed.downcast_ref::<CustomPauliRotation>()
        );
    }

    #[test]
    #[cfg(feature = "serde")]
    fn custom_op_serde_returns_clean_error() {
        let rotation = PauliRotation::new(PauliString::new(vec![Pauli::X]), AngleType::new(0.5));
        let custom = CustomPauliRotation(rotation);
        let op = MirOp::CustomOperation(Box::new(custom));

        let ser_err = serde_json::to_string(&op).unwrap_err().to_string();
        assert!(ser_err.contains("not supported"));

        let de_err = serde_json::from_str::<MirOp>(r#"{"CustomOperation":null}"#)
            .unwrap_err()
            .to_string();
        assert!(de_err.contains("not supported"));
    }
}

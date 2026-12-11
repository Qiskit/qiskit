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

use crate::instruction::{InstructionVerificationError, MirInstruction};
use crate::ops::custom_traits::{ClonableOp, ComparableOp};
use crate::ops::pbc::{PauliMeasure, PauliRotation, PauliString};
use crate::qid::ResourceTable;
use crate::symbol_table::SymbolTable;

/// Helper traits that allow for the implementation of non dyn-compatible traits
/// for [`MirCustomOp`]. Namely [`PartialEq`] and [`Clone`].
mod custom_traits {
    use super::MirCustomOp;

    pub trait ComparableOp {
        fn rich_eq(&self, other: &dyn MirCustomOp) -> bool;
    }

    impl<Op: PartialEq + MirCustomOp> ComparableOp for Op {
        fn rich_eq(&self, other: &dyn MirCustomOp) -> bool {
            let Some(other) = other.downcast_ref() else {
                return false;
            };
            self.eq(other)
        }
    }

    pub trait ClonableOp {
        fn clone_dyn(&self) -> Box<dyn MirCustomOp>;
    }

    impl<Op: Clone + MirCustomOp> ClonableOp for Op {
        fn clone_dyn(&self) -> Box<dyn MirCustomOp> {
            Box::new(self.clone())
        }
    }
}

/// Trait that defines the interface for custom operations in Qiskit MIR.
pub trait MirCustomOp: Any + Debug + Send + Sync + ComparableOp + ClonableOp {
    /// Namespace of the operation (e.g., "bicycle", "surface")
    fn namespace(&self) -> &str;

    /// Operation name within the namespace (e.g., "automorphism", "measure")
    fn name(&self) -> &str;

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

    /// Computes the Clifford action on a Pauli string: P |-> U P U^dagger
    fn transform_pauli(&self, _pauli: &PauliString) -> Option<PauliString> {
        None
    }

    /// Checks if this operation commutes with a given Pauli operator
    fn commutes_with_pauli(&self, _pauli: &PauliString) -> Option<bool> {
        None
    }

    /// Decomposes this high-level custom op into native MIR instructions
    /// (e.g., sequences of PauliRotation and PauliMeasure operations)
    fn decompose(
        &self,
        _instruction: &MirInstruction,
        _resources: &mut ResourceTable,
        _symbols: &mut SymbolTable,
    ) -> Option<Vec<MirInstruction>> {
        None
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
        ComparableOp::rich_eq(self, other)
    }
}

impl Clone for Box<dyn MirCustomOp> {
    fn clone(&self) -> Self {
        self.clone_dyn()
    }
}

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

impl fmt::Display for MirOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MirOp::PauliRotation(rotation) => write!(f, "{rotation}"),
            MirOp::PauliMeasure(measurement) => write!(f, "{measurement}"),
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
    use crate::qid::{QidInfo, QidList, QidSpace};
    use crate::symbol_table::{Symbol, SymbolIdList, SymbolType};

    fn check_width(
        instruction: &MirInstruction,
        resources: &ResourceTable,
        expected: usize,
    ) -> Result<(), InstructionVerificationError> {
        let mut found = 0;
        for q in instruction.qids().inner() {
            found += resources
                .info(*q)
                .ok_or(InstructionVerificationError::QidNotFound { qid: *q })?
                .width()
                .ok_or(InstructionVerificationError::AbstractQidNotAllowed { qid: *q })?;
        }
        if found != expected as u32 {
            return Err(InstructionVerificationError::QidWidthMismatch {
                len1: found,
                len2: expected as u32,
            });
        }
        Ok(())
    }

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

        fn verify(
            &self,
            instruction: &MirInstruction,
            resources: &ResourceTable,
            _symbols: &SymbolTable,
        ) -> Result<(), InstructionVerificationError> {
            check_width(instruction, resources, self.0.paulis().len())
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

        fn verify(
            &self,
            instruction: &MirInstruction,
            resources: &ResourceTable,
            _symbols: &SymbolTable,
        ) -> Result<(), InstructionVerificationError> {
            check_width(instruction, resources, self.0.paulis().len())?;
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

        fn decompose(
            &self,
            instruction: &MirInstruction,
            _resources: &mut ResourceTable,
            _symbols: &mut SymbolTable,
        ) -> Option<Vec<MirInstruction>> {
            Some(vec![MirInstruction::new(
                MirOp::PauliMeasure(self.0.clone()),
                instruction.qids().clone(),
                SymbolIdList::default(),
                instruction.returns().clone(),
            )])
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
    fn test_decompose_pauli_measure_keeps_returns() {
        let mut resources = ResourceTable::new(QidSpace::Virtual);
        let mut symbols = SymbolTable::default();
        let qids: Vec<_> = (0..2)
            .map(|_| resources.add_qid(QidInfo::base(1)).unwrap())
            .collect();
        let result = symbols
            .add(Symbol::new("c0".to_string(), SymbolType::Bool))
            .unwrap();

        let pbc_meas = measure(vec![Pauli::Z, Pauli::Z]);
        let custom = CustomPauliMeasure(pbc_meas.clone());
        let instruction = MirInstruction::new(
            MirOp::CustomOperation(Box::new(custom.clone())),
            QidList::new(qids),
            SymbolIdList::default(),
            SymbolIdList::new(vec![result]),
        );

        let lowered = custom
            .decompose(&instruction, &mut resources, &mut symbols)
            .expect("the op should decompose");

        // Lowers to the single native measurement on the same qids, keeping the classical
        // result of the original instruction, and the lowered instruction verifies.
        assert_eq!(lowered.len(), 1);
        assert_eq!(lowered[0].op(), &MirOp::PauliMeasure(pbc_meas));
        assert_eq!(lowered[0].qids(), instruction.qids());
        assert_eq!(lowered[0].returns(), instruction.returns());
        assert!(lowered[0].verify(&resources, &symbols).is_ok());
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

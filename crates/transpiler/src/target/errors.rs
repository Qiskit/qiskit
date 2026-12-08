// This code is part of Qiskit.
//
// (C) Copyright IBM 2024
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

#[cfg(feature = "py")]
use pyo3::exceptions::{PyAttributeError, PyKeyError, PyValueError};
use thiserror::Error;

/// A collection of the Errors possible in the [Target].
#[derive(Debug, Error)]
pub enum TargetError {
    /// An invalid instruction name being queried into the [Target].
    #[error["Provided instruction: '{0}' not in this Target."]]
    InvalidKey(String),
    /// An already existing instruction name being queried into the [Target].
    #[error["Instruction '{0}' is already in the target."]]
    AlreadyExists(String),
    /// An attempt to add collection of qargs to the [Target] that does
    /// not match the source instruction's number of qubits.
    #[error["The number of qubits for {instruction} does not match the number of qubits in the properties dictionary: {arguments}."]]
    QargsMismatch {
        instruction: String,
        arguments: String,
    },
    #[error(
        "The number of parameters for {instruction}: {instruction_num} does not match the provided number of parameters: {argument_num}."
    )]
    ParamsMismatch {
        instruction: String,
        instruction_num: usize,
        argument_num: usize,
    },
    /// An attempt to query collection of qargs to the [Target] that are
    /// not operated on by the specified instruction.
    #[error["Provided qarg {arguments} not in this Target for '{instruction}'."]]
    InvalidQargsKey {
        instruction: String,
        arguments: String,
    },
    /// An attempt to query collection of qargs to the [Target] that are
    /// not operated on by any instruction.
    #[error["{0} not in Target."]]
    QargsWithoutInstruction(String),
    /// The specified bounds for the instruction are not valid.
    #[error["Lower bound {low} is not less than higher bound {high}."]]
    InvalidBounds { low: f64, high: f64 },
    /// An attempt to set the number of qubits or qubit properties
    /// without them matching.
    #[error["The value of num_qubits: {num_qubits} does not match the length of the input qubit_properties list {num_props}"]]
    NumQubitsMismatch { num_qubits: u32, num_props: usize },
    /// The specified instruction does not have defined bounds
    #[error["The specified gate {name} does not have angle bounds defined or is not in the Target"]]
    GateNoBounds { name: String },
    /// Whenever a bound is set on a fixed value
    #[error["Angle bound set on a fixed value"]]
    BoundInFixedValue,
    /// Mismatch in number of bounds
    #[error["The number of bounds {num_bounds} doesn't match the gate's {num_params}"]]
    BoundsMismatch {
        num_bounds: usize,
        num_params: usize,
    },
}

#[cfg(feature = "py")]
impl From<TargetError> for ::pyo3::PyErr {
    fn from(val: TargetError) -> Self {
        match val {
            err @ TargetError::NumQubitsMismatch { .. } => PyValueError::new_err(err.to_string()),
            err @ (TargetError::InvalidKey(..)
            | TargetError::InvalidQargsKey { .. }
            | TargetError::QargsWithoutInstruction(..)) => PyKeyError::new_err(err.to_string()),
            err @ TargetError::AlreadyExists(..) => PyAttributeError::new_err(err.to_string()),
            err @ (TargetError::QargsMismatch { .. }
            | TargetError::ParamsMismatch { .. }
            | TargetError::InvalidBounds { .. }
            | TargetError::GateNoBounds { .. }
            | TargetError::BoundInFixedValue
            | TargetError::BoundsMismatch { .. }) => {
                crate::TranspilerError::new_err(err.to_string())
            }
        }
    }
}

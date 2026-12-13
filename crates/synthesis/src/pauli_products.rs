// This code is part of Qiskit.
//
// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

#[cfg(feature = "py")]
use pyo3::prelude::*;

#[cfg(feature = "py")]
use qiskit_circuit::NoBlocks;
use qiskit_circuit::circuit_data::{CircuitData, CircuitDataError};
#[cfg(feature = "py")]
use qiskit_circuit::circuit_data::{CircuitError, PyCircuitData};
#[cfg(feature = "py")]
use qiskit_circuit::circuit_instruction::OperationFromPython;
use qiskit_circuit::operations::Operation;
#[cfg(feature = "py")]
use qiskit_circuit::operations::OperationRef;
use qiskit_circuit::operations::Param;
use qiskit_circuit::operations::PauliProductMeasurement;
use qiskit_circuit::operations::PauliProductRotation;
use qiskit_circuit::operations::StandardGate;
use qiskit_circuit::operations::StandardInstruction;
use qiskit_circuit::packed_instruction::PackedOperation;
use qiskit_circuit::{Clbit, Qubit};

use thiserror::Error;

use crate::pauli_evolution::{CXStructure, sparse_term_evolution};

#[derive(Debug, Error)]
pub enum PPMSynthError {
    #[error(transparent)]
    CircuitDataError(#[from] CircuitDataError),
    #[error("A pauli measurement gate must have at least one non-'I' bit.")]
    NoNonIdentityTerms,
}

#[cfg(feature = "py")]
impl From<PPMSynthError> for PyErr {
    fn from(err: PPMSynthError) -> PyErr {
        match err {
            PPMSynthError::CircuitDataError(e) => e.into(),
            PPMSynthError::NoNonIdentityTerms => CircuitError::new_err(err.to_string()),
        }
    }
}

/// Synthesizes a PauliProductMeasurement instruction.
/// This function is used in HighLevelSynthesis and is exposed to Python's class definition method.
pub fn synthesize_ppm(ppm: &PauliProductMeasurement) -> Result<CircuitData, PPMSynthError> {
    // The code is somewhat similar to pauli_evolution synthesis, however combining the two branches
    // is tricky.
    let num_qubits = ppm.num_qubits();

    let mut circuit = CircuitData::with_capacity(num_qubits, 1, 0, Param::Float(0.0))?;

    // Filtering 'I's
    let pauli_qubits = ppm
        .z
        .iter()
        .zip(ppm.x.iter())
        .enumerate()
        .filter(|(_i, (z, x))| **z || **x)
        .map(|(i, (z, x))| (i, *z, *x))
        .collect::<Vec<(usize, bool, bool)>>();

    let first_qubit = if !pauli_qubits.is_empty() {
        Qubit(pauli_qubits[0].0 as u32)
    } else {
        return Err(PPMSynthError::NoNonIdentityTerms);
    };

    // Basis change layer
    for (i, z, x) in pauli_qubits.iter() {
        match (z, x) {
            (_, false) => {}
            (false, true) => {
                circuit.push_standard_gate(StandardGate::H, &[], &[Qubit(*i as u32)])?;
            }
            (true, true) => {
                circuit.push_standard_gate(StandardGate::SX, &[], &[Qubit(*i as u32)])?;
            }
        }
    }

    // CX-layer
    for w in pauli_qubits.windows(2).rev() {
        circuit.push_standard_gate(
            StandardGate::CX,
            &[],
            &[Qubit(w[1].0 as u32), Qubit(w[0].0 as u32)],
        )?;
    }

    if ppm.neg {
        circuit.push_standard_gate(StandardGate::X, &[], &[first_qubit])?;
    }

    // Z-measurement on first qubit
    circuit.push_packed_operation(
        PackedOperation::from_standard_instruction(StandardInstruction::Measure),
        None,
        &[first_qubit],
        &[Clbit(0)],
    )?;

    // Flip the sign of the measurement outcome, if specified
    if ppm.neg {
        circuit.push_standard_gate(StandardGate::X, &[], &[first_qubit])?;
    }

    // CX-layer
    for w in pauli_qubits.windows(2) {
        circuit.push_standard_gate(
            StandardGate::CX,
            &[],
            &[Qubit(w[1].0 as u32), Qubit(w[0].0 as u32)],
        )?;
    }

    // Basis change layer
    for (i, z, x) in pauli_qubits.iter() {
        match (z, x) {
            (_, false) => {}
            (false, true) => {
                circuit.push_standard_gate(StandardGate::H, &[], &[Qubit(*i as u32)])?;
            }
            (true, true) => {
                circuit.push_standard_gate(StandardGate::SXdg, &[], &[Qubit(*i as u32)])?;
            }
        }
    }

    Ok(circuit)
}

pub fn synthesize_ppr(ppr: &PauliProductRotation) -> Result<CircuitData, CircuitDataError> {
    let pauli_string: String = ppr
        .x
        .iter()
        .zip(ppr.z.iter())
        .map(|(xi, zi)| match (xi, zi) {
            (true, true) => "Y",
            (true, false) => "X",
            (false, true) => "Z",
            (false, false) => "I",
        })
        .collect();
    let indices = (0..ppr.num_qubits()).collect();
    let time = ppr.angle.clone();
    let instructions = sparse_term_evolution(
        pauli_string.as_str(),
        indices,
        time,
        false,
        CXStructure::default(),
    );
    let global_phase = Param::Float(0.0);
    CircuitData::from_packed_operations(ppr.num_qubits(), 0, instructions.map(Ok), global_phase)
}

#[cfg(feature = "py")]
#[pyfunction]
fn synth_pauli_product_measurement(operation: &Bound<PyAny>) -> PyResult<PyCircuitData> {
    let op_from_python = operation.extract::<OperationFromPython<NoBlocks>>()?;

    if let OperationRef::PauliProductMeasurement(ppm) = op_from_python.operation.view() {
        Ok(synthesize_ppm(ppm).map(Into::into)?)
    } else {
        Err(CircuitError::new_err(
            "Calling pauli product measurement synthesis on a non-pauli-product-measurement.",
        ))
    }
}

#[cfg(feature = "py")]
#[pyfunction]
fn synth_pauli_product_rotation(operation: &Bound<PyAny>) -> PyResult<PyCircuitData> {
    let op_from_python = operation.extract::<OperationFromPython<NoBlocks>>()?;

    if let OperationRef::PauliProductRotation(ppr) = op_from_python.operation.view() {
        match synthesize_ppr(ppr) {
            Ok(circuit) => Ok(circuit.into()),
            Err(error) => Err(error.into()),
        }
    } else {
        Err(CircuitError::new_err(
            "A Pauli product rotation synthesis can only be called on PauliProductRotationGate objects.",
        ))
    }
}

#[cfg(feature = "py")]
#[pymodule(
    submodule,
    module = "qiskit._accelerate.synthesis",
    name = "pauli_products"
)]
pub mod pauli_products_mod {
    #[pymodule_export]
    use super::{synth_pauli_product_measurement, synth_pauli_product_rotation};
}

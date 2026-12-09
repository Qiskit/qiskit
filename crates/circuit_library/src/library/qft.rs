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

use std::error;
use std::f64::consts::PI;

use ndarray::Array2;
use num_complex::Complex64;
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use smallvec::SmallVec;
use thiserror::Error;

use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::operations::{
    CustomOperation, Operation, Param, PyCustomOperation, ToPythonOperation,
};
use qiskit_synthesis::qft::qft_decompose_full::synth_qft_full;
use qiskit_util::py::ImportOnceCell;

/// The Python `QFTGate` class, which wraps a [`PyQftGate`].
static QFT_GATE: ImportOnceCell =
    ImportOnceCell::new("qiskit.circuit.library.basis_change.qft", "QFTGate");

#[derive(Debug, Error)]
pub enum QftError {
    #[error("matrix for a {0}-qubit QFT is too large to construct")]
    MatrixLimitExceeded(u32),
}

/// Quantum Fourier Transform gate.
///
/// On `n` qubits, the QFT is defined by
///
/// ```text
/// |j> -> 1/sqrt(2^n) * sum_k exp(2 pi i j k / 2^n) |k>
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QftGate {
    num_qubits: u32,
}

impl QftGate {
    pub fn new(num_qubits: u32) -> Self {
        Self { num_qubits }
    }
}

impl Operation for QftGate {
    fn name(&self) -> &str {
        "qft"
    }

    fn num_qubits(&self) -> u32 {
        self.num_qubits
    }

    fn num_clbits(&self) -> u32 {
        0
    }

    fn num_params(&self) -> u32 {
        0
    }

    fn directive(&self) -> bool {
        false
    }
}

impl CustomOperation for QftGate {
    fn is_unitary(&self) -> bool {
        true
    }

    fn matrix(
        &self,
        _params: &[Param],
    ) -> Result<Option<Array2<Complex64>>, Box<dyn error::Error>> {
        let size = 1usize
            .checked_shl(self.num_qubits)
            .ok_or(QftError::MatrixLimitExceeded(self.num_qubits))?;
        let norm = (size as f64).sqrt().recip();
        Ok(Some(Array2::from_shape_fn((size, size), |(i, j)| {
            // Reduce `i * j` modulo `size` to keep the phase small (and the product from
            // overflowing); this doesn't change the value of `exp(2 pi i j k / 2^n)`.
            let phase = 2.0 * PI * ((i * j) % size) as f64 / (size as f64);
            Complex64::from_polar(norm, phase)
        })))
    }

    fn definition(&self, _params: &[Param]) -> Option<CircuitData> {
        synth_qft_full(self.num_qubits as usize, true, 0, false)
            .ok()
            .map(CircuitData::from)
    }
}

impl ToPythonOperation for QftGate {
    /// Build a Python `QFTGate` around this operation.
    ///
    /// `QFTGate` has no parameters, so `params` is ignored.
    fn create_py_op<'py>(
        &self,
        py: Python<'py>,
        _params: Option<SmallVec<[Param; 3]>>,
        label: Option<&str>,
    ) -> PyResult<Py<PyAny>>
    where
        Self: CustomOperation,
    {
        let inner = PyQftGate::from_qft_gate(py, self.clone())?;
        Ok(QFT_GATE
            .get_bound(py)
            .call_method1(intern!(py, "_init_with_rust"), (inner, label))?
            .unbind())
    }

    fn py_type<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>>
    where
        Self: CustomOperation,
    {
        Ok(QFT_GATE.get_bound(py).clone().unbind())
    }
}

/// The Rust operation held by the Python `QFTGate` in its `_rust_operation` attribute.
#[pyclass(
    name = "InnerQFTGate",
    extends = PyCustomOperation,
    module = "qiskit.circuit.library.basis_change.qft"
)]
pub struct PyQftGate;

#[pymethods]
impl PyQftGate {
    #[new]
    fn new(num_qubits: u32) -> PyClassInitializer<Self> {
        PyClassInitializer::new(
            Self,
            PyCustomOperation::new(Box::new(QftGate::new(num_qubits))).into(),
        )
    }

    fn __getnewargs__(slf: &Bound<Self>) -> PyResult<(u32,)> {
        match slf.as_super().borrow().op().downcast_ref::<QftGate>() {
            Some(op) => Ok((op.num_qubits,)),
            None => Err(PyTypeError::new_err(format!(
                "'{}' does not hold a QFT gate",
                slf.get_type()
            ))),
        }
    }
}

impl PyQftGate {
    pub fn from_qft_gate(py: Python, qft_gate: QftGate) -> PyResult<Bound<PyQftGate>> {
        Bound::new(
            py,
            PyClassInitializer::new(Self, PyCustomOperation::new(Box::new(qft_gate)).into()),
        )
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use qiskit_circuit::Qubit;
    use qiskit_circuit::operations::OperationRef;
    use qiskit_circuit::packed_instruction::PackedOperation;

    /// Tests basic QFT gate properties.
    #[test]
    fn test_qft() {
        let qft3 = QftGate::new(3);
        assert_eq!(qft3, QftGate::new(3));
        assert_ne!(qft3, QftGate::new(4));
        assert!(matches!(qft3.matrix(&[]), Ok(Some(_))));
    }

    /// Tests that requesting the matrix of an unreasonably large QFT reports an error.
    #[test]
    fn test_qft_matrix_too_large() {
        let err = QftGate::new(64)
            .matrix(&[])
            .expect_err("size should overflow");
        assert!(matches!(
            err.downcast_ref::<QftError>(),
            Some(QftError::MatrixLimitExceeded(64))
        ));
    }

    /// Tests that the gate definition uses the expected QFT synthesis.
    #[test]
    fn test_qft_definition() {
        let definition = QftGate::new(3)
            .definition(&[])
            .expect("QftGate should have a definition");
        let expected =
            CircuitData::from(synth_qft_full(3, true, 0, false).expect("synthesis should succeed"));
        assert_eq!(definition.num_qubits(), expected.num_qubits());
        assert_eq!(definition.data().len(), expected.data().len());
    }

    /// Tests that a QFT gate can be stored in and retrieved from a circuit.
    #[test]
    fn test_qft_roundtrip() {
        let qft = QftGate::new(4);

        let mut qc = CircuitData::with_capacity(4, 0, 1, 0.0.into())
            .expect("Circuit with small capacity should be built.");
        let qft_op = PackedOperation::from_custom_operation(Box::new(qft.clone()));
        qc.push_packed_operation(qft_op, None, &[Qubit(0), Qubit(1), Qubit(2), Qubit(3)], &[])
            .expect("Instruction should be added to the circuit.");

        let OperationRef::CustomOperation(custom) = qc.data()[0].op.view() else {
            panic!("Gate should be a custom operation");
        };
        let Some(retrieved) = custom.downcast_ref::<QftGate>() else {
            panic!("Gate should be a custom gate of type QftGate");
        };
        assert_eq!(retrieved, &qft);
    }
}

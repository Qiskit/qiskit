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

use numpy::{Complex64, PyArray2};
use pyo3::{
    Bound, PyErr, PyResult, Python,
    exceptions::{PyRuntimeError, PyValueError},
    pyclass, pymethods,
};
use qiskit_circuit::operations::Param;
use qiskit_quantum_info::sparse_observable::PySparseObservable;

use super::model::{PauliEvolution, PauliEvolutionError};

#[derive(Debug, Clone, PartialEq)]
#[pyclass(
    name = "PauliEvolution",
    module = "qiskit._accelerate.circuit_library",
    eq
)]
pub struct PyPauliEvolution {
    inner: PauliEvolution,
}

#[pymethods]
impl PyPauliEvolution {
    #[pyo3(signature = (operators, time, /, label = None))]
    #[new]
    pub fn new(
        operators: Vec<Bound<'_, PySparseObservable>>,
        time: Param,
        label: Option<String>,
    ) -> PyResult<Self> {
        let mut builder = PauliEvolution::builder().time(time);

        for operator in operators.iter() {
            let operator = operator.borrow().as_inner()?.clone();
            builder = builder.operator(operator);
        }

        if let Some(label) = label {
            builder = builder.label(label);
        }

        let inner = builder.build()?;
        Ok(PyPauliEvolution { inner })
    }

    #[getter]
    pub fn operator(&self) -> Vec<PySparseObservable> {
        self.inner
            .operators()
            .iter()
            .cloned()
            .map(PySparseObservable::from)
            .collect()
    }

    #[setter]
    pub fn set_operator(&mut self, operator: &Bound<'_, PySparseObservable>) -> PyResult<()> {
        let operator = operator.borrow().as_inner()?.clone();
        self.inner.set_operators([operator])?;
        Ok(())
    }

    #[getter]
    pub fn time(&self) -> Param {
        self.inner.time().clone()
    }

    #[setter]
    pub fn set_time(&mut self, time: Param) -> PyResult<()> {
        self.inner.set_time(time)?;
        Ok(())
    }

    #[getter]
    pub fn label(&self) -> Option<&str> {
        self.inner.label()
    }

    #[setter]
    pub fn set_label(&mut self, label: &str) {
        self.inner.set_label(label);
    }

    pub fn inverse(&mut self) {
        self.inner.inverse();
    }

    pub fn power(&mut self, exponent: f64) {
        self.inner.power(exponent);
    }

    pub fn to_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let matrix = self.inner.to_matrix()?;
        Ok(PyArray2::from_owned_array(py, matrix))
    }
}

impl From<PauliEvolutionError> for PyErr {
    fn from(error: PauliEvolutionError) -> Self {
        let message = compose_error(&error);
        match error {
            PauliEvolutionError::Matrix(_) => PyRuntimeError::new_err(message),
            PauliEvolutionError::OperatorEmpty
            | PauliEvolutionError::OperatorComplex
            | PauliEvolutionError::OperatorMismatch
            | PauliEvolutionError::TimeRequired
            | PauliEvolutionError::TimeInvalid
            // By definition, this should be `RuntimeError`, but Python used `ValueError` instead.
            | PauliEvolutionError::TimeNotEvaluated => PyValueError::new_err(message),
        }
    }
}

fn compose_error(error: &dyn error::Error) -> String {
    use std::fmt::Write;

    let mut message = error.to_string();

    let next = error;
    while let Some(error) = next.source() {
        write!(message, ": {error}").expect("should allocate");
    }

    message
}

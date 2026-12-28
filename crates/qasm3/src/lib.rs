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

mod ast;
mod error;
mod exporter;
mod printer;

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyString, PyTuple, PyType};

use qiskit_circuit::circuit_data::PyCircuitData;

use crate::error::QASM3ImporterError;

/// Information received from Python space about how to construct a Python-space object to
/// represent a given gate that might be declared.
#[pyclass(
    module = "qiskit._accelerate.qasm3",
    frozen,
    name = "CustomGate",
    get_all,
    from_py_object
)]
#[derive(Clone, Debug)]
pub struct PyGate {
    /// A callable Python object that takes ``num_params`` angles as positional arguments, and
    /// returns a :class:`~.circuit.Gate` object representing the gate.
    constructor: Py<PyAny>,
    /// The name of the gate as it appears in the OpenQASM 3 program.  This is not necessarily
    /// identical to the name that Qiskit gives the gate.
    name: String,
    /// The number of angle-like parameters the gate requires.
    num_params: usize,
    /// The number of qubits the gate acts on.
    num_qubits: usize,
}

#[pymethods]
impl PyGate {
    #[new]
    #[pyo3(signature=(/, constructor, name, num_params, num_qubits))]
    fn __new__(constructor: Py<PyAny>, name: String, num_params: usize, num_qubits: usize) -> Self {
        Self {
            constructor,
            name,
            num_params,
            num_qubits,
        }
    }

    fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        PyString::new(py, "CustomGate(name={!r}, num_params={}, num_qubits={})").call_method1(
            "format",
            (
                PyString::new(py, &self.name),
                self.num_params,
                self.num_qubits,
            ),
        )
    }

    fn __reduce__(&self, py: Python) -> PyResult<Py<PyTuple>> {
        (
            PyType::new::<PyGate>(py),
            (
                self.constructor.clone_ref(py),
                &self.name,
                self.num_params,
                self.num_qubits,
            ),
        )
            .into_pyobject(py)
            .map(|x| x.unbind())
    }
}

#[derive(Debug, Clone)]
struct DumpOptions {
    includes: Vec<String>,
    basis_gates: Vec<String>,
    disable_constants: bool,
    allow_aliasing: bool,
    indent: String,
}

impl Default for DumpOptions {
    fn default() -> Self {
        Self {
            includes: vec!["stdgates.inc".to_string()],
            basis_gates: vec![],
            disable_constants: true,
            allow_aliasing: false,
            indent: "  ".to_string(),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (circuit, /, kwargs=None))]
pub fn dumps(
    _py: Python,
    circuit: &Bound<PyAny>,
    kwargs: Option<&Bound<PyDict>>,
) -> PyResult<String> {
    let mut options = DumpOptions::default();

    if let Some(kw) = kwargs {
        if let Some(val) = kw.get_item("includes")? {
            options.includes = val.extract::<Vec<String>>()?;
        }
        if let Some(val) = kw.get_item("basis_gates")? {
            options.basis_gates = val.extract::<Vec<String>>()?;
        }
        if let Some(val) = kw.get_item("disable_constants")? {
            options.disable_constants = val.extract::<bool>()?;
        }
        if let Some(val) = kw.get_item("allow_aliasing")? {
            options.allow_aliasing = val.extract::<bool>()?;
        }
        if let Some(val) = kw.get_item("indent")? {
            options.indent = val.extract::<String>()?;
        }
    }
    let circuit_data = circuit.getattr("_data")?.cast::<PyCircuitData>()?.borrow();

    let islayout = !circuit.getattr("layout")?.is_none();

    let exporter = exporter::Exporter::new(
        options.includes,
        options.basis_gates,
        options.disable_constants,
        options.allow_aliasing,
        options.indent,
    );

    let stream = exporter.dumps(&circuit_data, islayout).map_err(|err| {
        QASM3ImporterError::new_err(format!(
            "failed to export circuit using qasm3.dumps_experimental: {err:?}"
        ))
    })?;

    Ok(stream)
}

#[pyfunction]
#[pyo3(signature = (circuit,stream, /, kwargs=None))]
pub fn dump(
    _py: Python,
    circuit: &Bound<PyAny>,
    stream: &Bound<PyAny>,
    kwargs: Option<&Bound<PyDict>>,
) -> PyResult<()> {
    let mut options = DumpOptions::default();

    if let Some(kw) = kwargs {
        if let Some(val) = kw.get_item("includes")? {
            options.includes = val.extract::<Vec<String>>()?;
        }
        if let Some(val) = kw.get_item("basis_gates")? {
            options.basis_gates = val.extract::<Vec<String>>()?;
        }
        if let Some(val) = kw.get_item("disable_constants")? {
            options.disable_constants = val.extract::<bool>()?;
        }
        if let Some(val) = kw.get_item("allow_aliasing")? {
            options.allow_aliasing = val.extract::<bool>()?;
        }
        if let Some(val) = kw.get_item("indent")? {
            options.indent = val.extract::<String>()?;
        }
    }
    let circuit_data = circuit.getattr("_data")?.cast::<PyCircuitData>()?.borrow();

    let islayout = !circuit.getattr("layout")?.is_none();

    let exporter = exporter::Exporter::new(
        options.includes,
        options.basis_gates,
        options.disable_constants,
        options.allow_aliasing,
        options.indent,
    );

    let mut output = Vec::new();
    exporter
        .dump(&circuit_data, islayout, &mut output)
        .map_err(|err| {
            QASM3ImporterError::new_err(format!(
                "failed to export circuit using qasm3.dump_experimental: {err:?}"
            ))
        })?;

    let output_str = String::from_utf8(output)
        .map_err(|e| QASM3ImporterError::new_err(format!("invalid utf-8 output: {e:?}")))?;

    stream.call_method1("write", (output_str,))?;

    Ok(())
}

/// Internal module supplying the OpenQASM 3 import capabilities.  The entries in it should largely
/// be re-exposed directly to public Python space.
#[pymodule(submodule, module = "qiskit._accelerate")]
pub mod qasm3 {
    #[pymodule_export]
    use super::{PyGate, dump, dumps};
}

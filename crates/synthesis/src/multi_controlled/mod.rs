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
pub use mcx::{
    c3x, c4x, synth_mcp_noaux_sp22, synth_mcp_noaux_v24, synth_mcrx_noaux, synth_mcry_noaux,
    synth_mcx_1_clean_b95, synth_mcx_1_kg24, synth_mcx_1_nzs24, synth_mcx_2_kg24, synth_mcx_explicit,
    synth_mcx_n_clean_m15, synth_mcx_n_dirty_i15, synth_mcx_n_dirty_m15, synth_mcx_noaux_hp24,
    synth_mcx_noaux_sp22,
};
pub use mcx::{synth_mcp_noaux_default, synth_mcrz_noaux};
#[cfg(feature = "py")]
use pyo3::exceptions::PyTypeError;
#[cfg(feature = "py")]
use pyo3::prelude::*;
#[cfg(feature = "py")]
use qiskit_circuit::circuit_data::PyCircuitData;
#[cfg(feature = "py")]
use qiskit_circuit::operations::Param;

#[cfg(feature = "py")]
mod mcmt;
mod mcx;

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_n_dirty_i15", signature = (num_controls, relative_phase=false, action_only=false))]
fn py_synth_mcx_n_dirty_i15(
    num_controls: usize,
    relative_phase: bool,
    action_only: bool,
) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_n_dirty_i15(num_controls, relative_phase, action_only)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_n_dirty_m15", signature = (num_controls))]
fn py_synth_mcx_n_dirty_m15(num_controls: usize) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_n_dirty_m15(num_controls)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_1_kg24", signature = (num_controls, clean))]
fn py_synth_mcx_1_kg24(num_controls: usize, clean: bool) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_1_kg24(num_controls, clean)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_2_kg24", signature = (num_controls, clean))]
fn py_synth_mcx_2_kg24(num_controls: usize, clean: bool) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_2_kg24(num_controls, clean)?.into())
}

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_1_nzs24", signature = (num_controls, clean))]
fn py_synth_mcx_1_nzs24(num_controls: usize, clean: bool) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_1_nzs24(num_controls, clean)?.into())
}

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_n_clean_m15", signature = (num_controls))]
fn py_synth_mcx_n_clean_m15(num_controls: usize) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_n_clean_m15(num_controls)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_noaux_hp24", signature = (num_controls))]
fn py_synth_mcx_noaux_hp24(num_controls: usize) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_noaux_hp24(num_controls).map(Into::into)?)
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name="synth_mcx_1_clean_b95", signature = (num_controls))]
fn py_synth_mcx_1_clean_b95(num_controls: usize) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_1_clean_b95(num_controls)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcp_noaux_sp22")]
fn py_synth_mcp_noaux_sp22(num_controls: usize, phase: Param) -> PyResult<PyCircuitData> {
    // Reject unsupported types early: PyO3 silently maps unrecognised Python objects to
    // ``Param::Obj``, which would later panic.
    if matches!(phase, Param::Obj(_)) {
        return Err(PyTypeError::new_err(
            "synth_mcp_noaux_sp22 requires phase to be a float or a ParameterExpression.",
        ));
    }
    Ok(synth_mcp_noaux_sp22(num_controls, phase)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcx_noaux_sp22")]
fn py_synth_mcx_noaux_sp22(num_controls: usize) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_noaux_sp22(num_controls)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcp_noaux_v24")]
fn py_synth_mcp_noaux_v24(num_controls: usize, phase: Param) -> PyResult<PyCircuitData> {
    if matches!(phase, Param::Obj(_)) {
        return Err(PyTypeError::new_err(
            "synth_mcp_noaux_v24 requires phase to be a float or a ParameterExpression.",
        ));
    }
    Ok(synth_mcp_noaux_v24(num_controls, phase)?.into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcp_noaux_default")]
fn py_synth_mcp_noaux_default(num_controls: usize, phase: Param) -> PyResult<PyCircuitData> {
    if matches!(phase, Param::Obj(_)) {
        return Err(PyTypeError::new_err(
            "synth_mcp_noaux_default requires phase to be a float or a ParameterExpression.",
        ));
    }
    Ok(synth_mcp_noaux_default(num_controls, phase)?.into())
}

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcrx_noaux")]
fn py_synth_mcrx_noaux(num_controls: usize, phase: Param) -> PyResult<PyCircuitData> {
    if matches!(phase, Param::Obj(_)) {
        return Err(PyTypeError::new_err(
            "synth_mcrx_noaux requires phase to be a float or a ParameterExpression.",
        ));
    }
    Ok(synth_mcrx_noaux(num_controls, phase)?.into())
}

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcry_noaux")]
fn py_synth_mcry_noaux(num_controls: usize, phase: Param) -> PyResult<PyCircuitData> {
    if matches!(phase, Param::Obj(_)) {
        return Err(PyTypeError::new_err(
            "synth_mcry_noaux requires phase to be a float or a ParameterExpression.",
        ));
    }
    Ok(synth_mcry_noaux(num_controls, phase)?.into())
}

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcrz_noaux")]
fn py_synth_mcrz_noaux(num_controls: usize, phase: Param) -> PyResult<PyCircuitData> {
    if matches!(phase, Param::Obj(_)) {
        return Err(PyTypeError::new_err(
            "synth_mcrz_noaux requires phase to be a float or a ParameterExpression.",
        ));
    }
    Ok(synth_mcrz_noaux(num_controls, phase)?.into())
}

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "c3x")]
fn py_c3x() -> PyResult<PyCircuitData> {
    Ok(c3x().into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "c4x")]
fn py_c4x() -> PyResult<PyCircuitData> {
    Ok(c4x().into())
}
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "synth_mcx_explicit")]
fn py_synth_mcx_explicit(num_controls: usize) -> PyResult<PyCircuitData> {
    Ok(synth_mcx_explicit(num_controls)?.into())
}

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate.synthesis")]
pub mod multi_controlled {
    #[pymodule_export]
    use super::{
        mcmt::mcmt_v_chain, py_c3x, py_c4x, py_synth_mcp_noaux_default, py_synth_mcp_noaux_sp22,
        py_synth_mcp_noaux_v24, py_synth_mcrx_noaux, py_synth_mcry_noaux, py_synth_mcrz_noaux,
        py_synth_mcx_1_clean_b95, py_synth_mcx_1_kg24, py_synth_mcx_1_nzs24, py_synth_mcx_2_kg24,
        py_synth_mcx_explicit, py_synth_mcx_n_clean_m15, py_synth_mcx_n_dirty_i15,
        py_synth_mcx_n_dirty_m15, py_synth_mcx_noaux_hp24, py_synth_mcx_noaux_sp22,
    };
}

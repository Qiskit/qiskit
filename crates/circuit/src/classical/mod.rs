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

pub mod expr;
pub mod types;

#[cfg(feature = "py")]
use pyo3::prelude::*;

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate.circuit", name = "classical")]
pub(crate) mod classical_mod {
    use super::*;

    #[pymodule]
    mod expr {
        #[pymodule_export]
        use crate::classical::expr::{
            PyBinary, PyCast, PyExpr, PyIndex, PyStretch, PyUnary, PyValue, PyVar,
        };
    }

    #[pymodule]
    mod types {
        use pyo3::prelude::*;

        #[pymodule_export]
        use crate::classical::types::{PyBool, PyDuration, PyFloat, PyType, PyUint};

        #[pymodule_init]
        fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
            crate::classical::types::register_python(m)
        }
    }
}

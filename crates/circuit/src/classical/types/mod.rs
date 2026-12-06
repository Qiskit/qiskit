// This code is part of Qiskit.
//
// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

mod ordering;
#[allow(clippy::module_inception)]
mod types;

#[cfg(feature = "py")]
pub use ordering::greater;
pub use ordering::{CastKind, Ordering, cast_kind, is_subtype, is_supertype, order};
pub use types::Type;

#[cfg(feature = "py")]
pub(super) use types::{PyBool, PyDuration, PyFloat, PyType, PyUint};

#[cfg(feature = "py")]
use pyo3::prelude::*;

#[cfg(feature = "py")]
pub(crate) fn register_python(m: &Bound<PyModule>) -> PyResult<()> {
    let ordering_mod = PyModule::new(m.py(), "ordering")?;
    ordering::register_python(&ordering_mod)?;
    m.add_submodule(&ordering_mod)?;

    Ok(())
}

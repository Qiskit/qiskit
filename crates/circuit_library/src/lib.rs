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
use pyo3::import_exception;
#[cfg(feature = "py")]
use pyo3::prelude::*;

pub mod blocks;
pub mod entanglement;
pub mod iqp;
pub mod multi_local;
pub mod parameter_ledger;
pub mod quantum_volume;
pub mod suzuki_trotter;
// TODO: Rewrite as Rust native After PauliEvolution Gate ported to Rust
#[cfg(feature = "py")]
#[allow(clippy::self_named_module_files)]
pub mod pauli_evolution;
#[cfg(feature = "py")]
mod pauli_feature_map;

pub mod custom_operation;

#[cfg(feature = "py")]
import_exception!(qiskit.exceptions, QiskitError);
#[cfg(feature = "py")]
import_exception!(qiskit.circuit.exceptions, CircuitError);

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate")]
pub mod circuit_library {
    #[pymodule_export]
    use super::{
        blocks::Block,
        custom_operation::pauli_evolution::py::PyPauliEvolution,
        entanglement::get_entangler_map,
        iqp::{py_iqp, py_random_iqp},
        multi_local::py_n_local,
        pauli_evolution::py_pauli_evolution,
        pauli_feature_map::pauli_feature_map,
        quantum_volume::py_quantum_volume,
    };
}

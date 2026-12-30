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
pub mod clifford;
pub mod cnotdihedral;
mod diagonal;
pub mod discrete_basis;
pub mod euler_one_qubit_decomposer;
pub mod evolution;
pub mod isometry;
pub mod linalg;
pub mod linear;
#[cfg(feature = "py")]
pub mod linear_phase;
pub mod matrix;
mod mcg_up_to_diagonal;
mod multi_controlled;
pub mod pauli_evolution;
pub mod pauli_products;
#[cfg(feature = "py")]
mod permutation;
#[cfg(feature = "py")]
mod qft;
pub mod qsd;
pub mod ross_selinger;
#[cfg(feature = "py")]
pub mod stabilizer;
pub mod two_qubit_decompose;
mod uc_gate;
mod ucrz;
mod utils;

#[cfg(feature = "py")]
use pyo3::import_exception;
#[cfg(feature = "py")]
use pyo3::prelude::*;
#[cfg(feature = "py")]
import_exception!(qiskit.exceptions, QiskitError);

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate")]
pub mod synthesis {
    #[pymodule_export]
    use super::{
        clifford::clifford, cnotdihedral::cnotdihedral, diagonal::diagonal,
        discrete_basis::discrete_basis, evolution::evolution, linear::linear,
        linear_phase::linear_phase, mcg_up_to_diagonal::mcg_up_to_diagonal,
        multi_controlled::multi_controlled, pauli_products::pauli_products_mod,
        permutation::permutation, qft::qft, stabilizer::stabilizer, uc_gate::uc_gate,
    };
}

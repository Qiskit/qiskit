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

pub mod dihedral;

#[cfg(feature = "py")]
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "py")]
use pyo3::prelude::*;
#[cfg(feature = "py")]
use qiskit_circuit::circuit_data::PyCircuitData;

#[cfg(feature = "py")]
use crate::QiskitError;
#[cfg(feature = "py")]
use dihedral::{CNOTDihedralSynthesisError, CNOTDihedralView};

#[cfg(feature = "py")]
impl From<CNOTDihedralSynthesisError> for PyErr {
    fn from(err: CNOTDihedralSynthesisError) -> Self {
        match err {
            CNOTDihedralSynthesisError::CircuitData(e) => e.into(),
            other => QiskitError::new_err(other.to_string()),
        }
    }
}

#[cfg(feature = "py")]
macro_rules! synth_pyfunction {
    ($name:ident, $inner:path, $doc:literal) => {
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (linear, shift, weight0, weight1, weight2, weight3))]
        #[allow(clippy::too_many_arguments)]
        fn $name(
            linear: PyReadonlyArray2<bool>,
            shift: PyReadonlyArray1<bool>,
            weight0: u8,
            weight1: PyReadonlyArray1<u8>,
            weight2: PyReadonlyArray1<u8>,
            weight3: PyReadonlyArray1<u8>,
        ) -> PyResult<PyCircuitData> {
            let elem = CNOTDihedralView::from_parts(
                linear.as_array(),
                shift.as_array(),
                weight0,
                weight1.as_array(),
                weight2.as_array(),
                weight3.as_array(),
            )?;
            let circuit = $inner(&elem)?;
            Ok(circuit.into())
        }
    };
}

#[cfg(feature = "py")]
synth_pyfunction!(
    synth_cnotdihedral_two_qubits,
    dihedral::synth_cnotdihedral_two_qubits_inner,
    "Decompose a 1-qubit or 2-qubit CNOTDihedral element with optimal CX count, based on the \
     structure of the CNOT-Dihedral group described in Garion & Cross, \
     `arXiv:2006.12042 <https://arxiv.org/abs/2006.12042>`__."
);
#[cfg(feature = "py")]
synth_pyfunction!(
    synth_cnotdihedral_general,
    dihedral::synth_cnotdihedral_general_inner,
    "Decompose a general CNOTDihedral element, based on the scalable randomized \
     benchmarking construction of Cross, Magesan, Bishop, Smolin & Gambetta, \
     npj Quantum Inf 2, 16012 (2016). The CX count is not necessarily optimal."
);
#[cfg(feature = "py")]
synth_pyfunction!(
    synth_cnotdihedral_full,
    dihedral::synth_cnotdihedral_full_inner,
    "Decompose a CNOTDihedral element, using the optimal decomposition for up to 2 qubits \
     and the general decomposition otherwise."
);

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate.synthesis")]
pub mod cnotdihedral {
    #[pymodule_export]
    use super::{
        synth_cnotdihedral_full, synth_cnotdihedral_general, synth_cnotdihedral_two_qubits,
    };
}

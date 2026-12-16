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

use std::ops::Div;
#[cfg(feature = "py")]
use std::str::FromStr;

use ndarray::{Array1, array};
use num_complex::Complex64;
#[cfg(feature = "py")]
use pyo3::exceptions::PyTypeError;
#[cfg(feature = "py")]
use pyo3::intern;
#[cfg(feature = "py")]
use pyo3::{prelude::*, types::PyDict};
use qiskit_circuit::circuit_data::CircuitData;
#[cfg(feature = "py")]
use qiskit_circuit::operations::PyCustomOperation;
use qiskit_circuit::operations::multiply_param;
use qiskit_circuit::{
    operations::{CustomOperation, Operation, Param},
    packed_instruction::PackedOperation,
};

#[cfg(feature = "py")]
use qiskit_quantum_info::QiskitError;
use qiskit_synthesis::euler_one_qubit_decomposer::{EulerBasis, EulerBasisSet, unitary_to_circuit};
use qiskit_util::complex::c64;
#[cfg(feature = "py")]
use qiskit_util::py::ImportOnceCell;
#[cfg(feature = "py")]
use smallvec::SmallVec;
use smallvec::smallvec;

#[cfg(feature = "py")]
static RVGATE: ImportOnceCell =
    ImportOnceCell::new("qiskit.circuit.library.generalized_gates.rv", "RVGate");

#[derive(Debug, Clone, PartialEq)]
pub struct RVGate {
    basis_set: EulerBasisSet,
}

impl RVGate {
    pub fn new(euler_basis: EulerBasis) -> Self {
        let mut basis_set = EulerBasisSet::new();
        basis_set.add_basis(euler_basis);
        Self { basis_set }
    }

    pub fn basis(&self) -> EulerBasis {
        self.basis_set
            .get_bases()
            .next()
            .expect("The basis set within is always of length 1")
    }
}

impl Default for RVGate {
    fn default() -> Self {
        let mut basis_set = EulerBasisSet::new();
        basis_set.add_basis(EulerBasis::U);
        Self { basis_set }
    }
}

impl Operation for RVGate {
    fn name(&self) -> &str {
        "rv"
    }

    fn num_qubits(&self) -> u32 {
        1
    }

    fn num_clbits(&self) -> u32 {
        0
    }

    fn num_params(&self) -> u32 {
        3
    }

    fn directive(&self) -> bool {
        false
    }
}

impl CustomOperation for RVGate {
    fn is_unitary(&self) -> bool {
        true
    }

    fn inverse(
        &self,
        params: &[qiskit_circuit::operations::Param],
    ) -> Result<
        Option<(PackedOperation, SmallVec<[Param; 3]>)>,
        std::boxed::Box<dyn std::error::Error + 'static>,
    > {
        let [vx, vy, vz] = params else {
            return Ok(None);
        };
        Ok(Some((
            PackedOperation::from_custom_operation(Box::new(self.clone())),
            smallvec![
                multiply_param(vx, -1.0),
                multiply_param(vy, -1.0),
                multiply_param(vz, -1.0)
            ],
        )))
    }

    fn matrix(
        &self,
        params: &[Param],
    ) -> Result<Option<ndarray::prelude::Array2<Complex64>>, Box<dyn std::error::Error>> {
        let [Param::Float(vx), Param::Float(vy), Param::Float(vz)] = params else {
            return Ok(None);
        };

        let array: Array1<Complex64> = array![
            Complex64::from(*vx),
            Complex64::from(*vy),
            Complex64::from(*vz)
        ];
        let angle = array.dot(&array).sqrt();
        if angle == Complex64::ZERO {
            return Ok(Some(array![
                [Complex64::ONE, Complex64::ZERO],
                [Complex64::ZERO, Complex64::ONE]
            ]));
        }
        let div = array.div(angle);

        let nx = div[0];
        let ny = div[1];
        let nz = div[2];

        let sin = (angle / Complex64::from(2.0)).sin();
        let cos = (angle / Complex64::from(2.0)).cos();

        Ok(Some(array![
            [
                cos - c64(0.0, 1.0) * nz * sin,
                (-ny - c64(0.0, 1.0) * nx) * sin
            ],
            [
                (ny - c64(0.0, 1.0) * nx) * sin,
                cos + c64(0.0, 1.0) * nz * sin
            ]
        ]))
    }

    fn definition(
        &self,
        params: &[Param],
    ) -> Result<Option<CircuitData>, std::boxed::Box<dyn std::error::Error + 'static>> {
        let Ok(Some(matrix)) = self.matrix(params) else {
            return Ok(None);
        };

        Ok(unitary_to_circuit(
            matrix.view(),
            &self.basis_set,
            0,
            None,
            true,
            None,
        )?)
    }

    #[cfg(feature = "py")]
    fn create_py_op<'py>(
        &self,
        py: Python<'py>,
        params: Option<SmallVec<[Param; 3]>>,
        label: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let Some([vx, vy, vz]) = params.as_deref() else {
            return Err(PyTypeError::new_err(format!(
                "'{}' expects exactly 3 parameters",
                self.name()
            )));
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "basis"), self.basis().as_str())?;
        kwargs.set_item(intern!(py, "label"), label)?;
        Ok(RVGATE
            .get_bound(py)
            .call((vx, vy, vz), Some(&kwargs))?
            .unbind())
    }

    #[cfg(feature = "py")]
    fn py_type<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        Ok(RVGATE.get_bound(py).clone().unbind())
    }
}

/// Build the native Rust representation of an ``RVGate`` with the given Euler ``basis``.
///
/// The parameters aren't part of the native operation: they're owned by the Python gate and
/// passed separately.
#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "rv_gate", signature = (basis = "U"))]
pub fn py_rv_gate(basis: &str) -> PyResult<PyCustomOperation> {
    let Ok(euler_basis) = EulerBasis::from_str(basis) else {
        return Err(QiskitError::new_err(format!(
            "OneQubitEulerDecomposer: unsupported basis {basis}"
        )));
    };
    Ok(PyCustomOperation::new(Box::new(RVGate::new(euler_basis))))
}

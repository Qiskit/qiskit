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

#[cfg(feature = "py")]
use numpy::PyReadonlyArray2;
#[cfg(feature = "py")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "py")]
use pyo3::prelude::*;

use crate::uc_gate::dec_ucg_inner;

use nalgebra::Matrix2;
#[cfg(feature = "py")]
use nalgebra::MatrixView2;
use num_complex::Complex64;
#[cfg(feature = "py")]
use qiskit_circuit::circuit_data::PyCircuitData;
use qiskit_circuit::circuit_data::{CircuitData, CircuitDataError};
use thiserror::Error;

/// Errors that can occur while synthesizing a multi-controlled gate up to a diagonal.
#[derive(Error, Debug)]
pub(crate) enum MCGupDiagError {
    #[error("num_ctrls={0} is too large")]
    TooManyControls(u32),
    #[error(transparent)]
    CircuitData(#[from] CircuitDataError),
}

#[cfg(feature = "py")]
impl From<MCGupDiagError> for PyErr {
    fn from(error: MCGupDiagError) -> Self {
        match error {
            MCGupDiagError::CircuitData(err) => err.into(),
            other => PyValueError::new_err(other.to_string()),
        }
    }
}

/// Number of qubits (`num_ctrls + 1`) of the decomposition, or `None`
/// if the `2^(num_ctrls + 1)` diagonal entries cannot be indexed with a `usize`.
fn num_qubits_checked(num_ctrls: u32) -> Option<u32> {
    let num_qubits = num_ctrls.checked_add(1)?;
    1usize.checked_shl(num_qubits)?;
    Some(num_qubits)
}

/// Synthesizes a multi-controlled single-qubit gate up to a diagonal gate.
///
/// Decomposes the multi-controlled unitary `U`, which applies `gate` to the target
/// qubit when all `num_ctrls` control qubits are 1, into a circuit `U'` and a diagonal
/// `D` such that `U = D * U'`.
///
/// This is done by building a multiplexed gate sequence of length `2^num_ctrls`
/// with identities in all positions except the last (all controls set to 1), then delegates
/// to [`dec_ucg_inner`]  with `up_to_diagonal = true` and `mux_simp = true`.
///
/// # Arguments
///
/// * `gate` - The 2x2 unitary matrix acting on the target qubit when all controls are 1.
/// * `num_ctrls` - The number of control qubits.
///
/// # Returns
///
/// A tuple `(circuit, diag)` where `circuit` is the `CircuitData` implementing the gate
/// up to diagonal, and `diag` holds the `2^(num_ctrls + 1)` complex diagonal entries.
///
/// # Errors
///
/// Returns [`MCGupDiagError::TooManyControls`] if `num_ctrls` is so large that the
/// `2^(num_ctrls + 1)` diagonal entries cannot be indexed with a `usize`.
pub(crate) fn mcg_up_to_diagonal_inner(
    gate: Matrix2<Complex64>,
    num_ctrls: u32,
) -> Result<(CircuitData, Vec<Complex64>), MCGupDiagError> {
    let num_qubits =
        num_qubits_checked(num_ctrls).ok_or(MCGupDiagError::TooManyControls(num_ctrls))?;

    let mut gates = vec![Matrix2::identity(); 1usize << num_ctrls];
    let last = gates.len() - 1;
    gates[last] = gate;
    Ok(dec_ucg_inner(gates, num_qubits, true, true)?)
}

/// Python-exposed entry point for decomposing a multi-controlled single-qubit gate up to diagonal.
///
/// See [`mcg_up_to_diagonal_inner`] for the core synthesis logic. This wrapper converts the
/// input 2x2 NumPy matrix to Rust; the caller builds the `QuantumCircuit` from the returned data.
///
/// # Arguments
///
/// * `gate` - A 2x2 complex numpy array representing the target unitary.
/// * `num_ctrls` - The number of control qubits.
///
/// # Returns
///
/// A tuple `(circuit, diag)` containing the circuit data and the list of complex diagonal elements.
#[cfg(feature = "py")]
#[pyfunction]
pub fn mcg_up_to_diagonal_synth(
    gate: PyReadonlyArray2<Complex64>,
    num_ctrls: u32,
) -> PyResult<(PyCircuitData, Vec<Complex64>)> {
    let gate_rs: Matrix2<Complex64> = gate
        .try_as_matrix()
        .map(|m: MatrixView2<Complex64>| m.into_owned())
        .ok_or_else(|| PyValueError::new_err("expected a 2x2 unitary matrix"))?;

    let (circuit, diag) = mcg_up_to_diagonal_inner(gate_rs, num_ctrls)?;
    Ok((circuit.into(), diag))
}

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate.synthesis")]
pub mod mcg_up_to_diagonal {
    #[pymodule_export]
    use super::mcg_up_to_diagonal_synth;
}

#[cfg(test)]
mod tests {
    use super::{MCGupDiagError, mcg_up_to_diagonal_inner, num_qubits_checked};
    use crate::two_qubit_decompose::common::ry_matrix;
    // Miri reports undefined behavior inside `matrixmultiply`, which `sim_unitary_circuit` reaches
    // through `ndarray`, so the tests that simulate circuits do not run under Miri.
    #[cfg(not(miri))]
    use crate::matrix::sim::sim_unitary_circuit;
    #[cfg(not(miri))]
    use approx::abs_diff_eq;
    use nalgebra::Matrix2;
    #[cfg(not(miri))]
    use ndarray::Array2;
    use num_complex::Complex64;

    // A generic (non-real) U(2) gate in the convention of Qiskit's `U(theta, phi, lam)`.
    // Its determinant is `e^{i(phi + lam)} != 1`, so unlike the real `ry_matrix` rotations
    // (which are in SU(2)) it also exercises a non-trivial determinant phase.
    #[cfg(not(miri))]
    fn u2(theta: f64, phi: f64, lam: f64) -> Matrix2<Complex64> {
        let c = Complex64::new((theta / 2.0).cos(), 0.0);
        let s = Complex64::new((theta / 2.0).sin(), 0.0);
        let e_i = |x: f64| Complex64::new(0.0, x).exp();
        Matrix2::new(c, -e_i(lam) * s, e_i(phi) * s, e_i(phi + lam) * c)
    }

    #[cfg(not(miri))]
    fn diag_matrix(diag: &[Complex64]) -> Array2<Complex64> {
        let n = diag.len();
        let mut out = Array2::zeros((n, n));
        for (i, d) in diag.iter().enumerate() {
            out[[i, i]] = *d;
        }
        out
    }

    #[cfg(not(miri))]
    #[test]
    fn test_mcg_up_to_diagonal_inner_no_controls() {
        let gate = ry_matrix(0.5);
        let (circuit, diag) = mcg_up_to_diagonal_inner(gate, 0).unwrap();
        assert_eq!(circuit.num_qubits(), 1);
        // With no controls there is nothing to defer to a trailing diagonal.
        assert_eq!(diag, vec![Complex64::ONE; 2]);

        let unitary = sim_unitary_circuit(&circuit).unwrap();
        assert!(abs_diff_eq!(
            unitary,
            expected_mcg(gate, 0),
            epsilon = 1e-12
        ));
    }

    #[test]
    fn test_mcg_up_to_diagonal_inner_sizes() {
        // For `num_ctrls` controls, the circuit acts on `num_ctrls + 1` qubits
        // and the diagonal has one entry per basis state.
        for num_ctrls in 0..4_u32 {
            let gate = ry_matrix(0.3 + num_ctrls as f64);
            let (circuit, diag) = mcg_up_to_diagonal_inner(gate, num_ctrls).unwrap();
            assert_eq!(circuit.num_qubits(), (num_ctrls + 1) as usize);
            assert_eq!(diag.len(), 1usize << (num_ctrls + 1));
        }
    }

    /// Unitary of the multi-controlled `gate`: identity except for the last 2x2 block.
    #[cfg(not(miri))]
    fn expected_mcg(gate: Matrix2<Complex64>, num_ctrls: u32) -> Array2<Complex64> {
        let dim = 1usize << (num_ctrls + 1);
        let mut expected = Array2::<Complex64>::eye(dim);
        for i in 0..2 {
            for j in 0..2 {
                expected[[dim - 2 + i, dim - 2 + j]] = gate[(i, j)];
            }
        }
        expected
    }

    // The synthesized circuit U' and its diagonal D must satisfy D * U' = U (the MCG unitary).
    #[cfg(not(miri))]
    fn check_matches_mcg(gate: Matrix2<Complex64>, num_ctrls: u32) {
        let (circuit, diag) = mcg_up_to_diagonal_inner(gate, num_ctrls).unwrap();
        let up_to_diag = sim_unitary_circuit(&circuit).unwrap();
        let reconstructed = diag_matrix(&diag).dot(&up_to_diag);
        assert!(abs_diff_eq!(
            reconstructed,
            expected_mcg(gate, num_ctrls),
            epsilon = 1e-10
        ));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_mcg_up_to_diagonal_inner_zero_controls() {
        check_matches_mcg(u2(0.7, 0.2, -0.5), 0);
    }

    #[cfg(not(miri))]
    #[test]
    fn test_mcg_up_to_diagonal_inner_one_control() {
        check_matches_mcg(ry_matrix(0.9), 1);
    }

    #[cfg(not(miri))]
    #[test]
    fn test_mcg_up_to_diagonal_inner_two_controls() {
        check_matches_mcg(ry_matrix(1.3), 2);
    }

    #[cfg(not(miri))]
    #[test]
    fn test_mcg_up_to_diagonal_inner_three_controls() {
        check_matches_mcg(ry_matrix(-0.4), 3);
    }

    #[cfg(not(miri))]
    #[test]
    fn test_mcg_up_to_diagonal_inner_complex_gate() {
        check_matches_mcg(u2(0.7, 0.2, -0.5), 2);
    }

    #[test]
    fn test_num_qubits_checked() {
        assert_eq!(num_qubits_checked(3), Some(4));
        assert_eq!(num_qubits_checked(62), Some(63));
        assert_eq!(num_qubits_checked(63), None); // 1 << 64 overflows
        assert_eq!(num_qubits_checked(u32::MAX), None);
    }

    #[test]
    fn test_mcg_up_to_diagonal_inner_too_many_controls() {
        for num_ctrls in [64, u32::MAX] {
            assert!(matches!(
                mcg_up_to_diagonal_inner(ry_matrix(0.5), num_ctrls),
                Err(MCGupDiagError::TooManyControls(n)) if n == num_ctrls
            ));
        }
    }
}

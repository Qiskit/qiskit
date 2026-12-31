// This code is part of Qiskit.
//
// (C) Copyright IBM 2024, 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::iter;
use std::ops::BitAnd;

use approx::abs_diff_eq;
use hashbrown::HashSet;
use itertools::Itertools;
use nalgebra::Matrix2;
use ndarray::prelude::*;
use num_complex::{Complex64, ComplexFloat};
#[cfg(feature = "py")]
use numpy::PyReadonlyArray2;
#[cfg(feature = "py")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "py")]
use pyo3::prelude::*;
use thiserror::Error;

use qiskit_circuit::Qubit;
#[cfg(feature = "py")]
use qiskit_circuit::circuit_data::PyCircuitData;
use qiskit_circuit::circuit_data::{CircuitData, CircuitDataError};
use qiskit_circuit::gate_matrix::ONE_QUBIT_IDENTITY;
use qiskit_circuit::operations::{Param, multiply_param};
use qiskit_util::complex::C_ZERO;

use crate::diagonal::diagonal_gate_circuit;
use crate::mcg_up_to_diagonal::{MCGupDiagError, mcg_up_to_diagonal_inner};
use crate::uc_gate::dec_ucg_inner;
use crate::utils::append_with_qubit_map;

#[inline(always)]
fn l2_norm(vec: &[Complex64]) -> f64 {
    vec.iter()
        .fold(0., |acc, elem| acc + elem.norm_sqr())
        .sqrt()
}

#[inline(always)]
fn bin_to_int(bin: &[u8]) -> usize {
    bin.iter()
        .fold(0_usize, |acc, digit| (acc << 1) + *digit as usize)
}

#[inline(always)]
fn k_s(k: usize, s: usize) -> usize {
    if k == 0 {
        0
    } else {
        let filter = 1 << s;
        k.bitand(filter) >> s
    }
}

#[inline(always)]
fn a(k: usize, s: usize) -> usize {
    k / 2_usize.pow(s as u32)
}

#[inline(always)]
fn b(k: usize, s: usize) -> usize {
    k - (a(k, s) * 2_usize.pow(s as u32))
}

/// Bit `i` of the `n`-bit binary representation of `k`, counting from the most significant bit.
fn binary_rep_bit(k: usize, n: usize, i: usize) -> u8 {
    ((k >> (n - 1 - i)) & 1) as u8
}

/// Copies a 2x2 `ndarray` matrix into the fixed-size `nalgebra` matrix the synthesis expects.
fn array2_to_matrix2(a: &Array2<Complex64>) -> Matrix2<Complex64> {
    Matrix2::new(a[[0, 0]], a[[0, 1]], a[[1, 0]], a[[1, 1]])
}

/// Finds the single-qubit gates for a `UCGate` that disentangles a qubit. We consider the
/// `n`-qubit state `v[:, 0]` starting with `k` zeros (in the computational basis). The qubit with
/// label `n - s - 1` is disentangled into the basis state `k_s(k, s)`.
fn find_squs_for_disentangling(
    v: ArrayView2<Complex64>,
    k: usize,
    s: usize,
    epsilon: f64,
    n: usize,
) -> Vec<Array2<Complex64>> {
    let k_prime = 0;
    let i_start = if b(k, s + 1) == 0 {
        a(k, s + 1)
    } else {
        a(k, s + 1) + 1
    };
    let mut output: Vec<Array2<Complex64>> = (0..i_start).map(|_| Array2::eye(2)).collect();
    let mut squs: Vec<Array2<Complex64>> = (i_start..2_usize.pow((n - s - 1) as u32))
        .map(|i| {
            reverse_qubit_state(
                &[
                    v[[2 * i * 2_usize.pow(s as u32) + b(k, s), k_prime]],
                    v[[(2 * i + 1) * 2_usize.pow(s as u32) + b(k, s), k_prime]],
                ],
                k_s(k, s),
                epsilon,
            )
        })
        .collect();
    output.append(&mut squs);
    output
}
/// Whether all gates equal the first one up to a common phase (within `epsilon`).
fn ucg_is_identity_up_to_global_phase(
    single_qubit_gates: &[Array2<Complex64>],
    epsilon: f64,
) -> bool {
    let global_phase: Complex64 = if single_qubit_gates[0][[0, 0]].abs() >= epsilon {
        single_qubit_gates[0][[0, 0]].finv()
    } else {
        return false;
    };
    for gate in single_qubit_gates {
        if !abs_diff_eq!(
            gate.mapv(|x| x * global_phase),
            aview2(&ONE_QUBIT_IDENTITY),
            epsilon = 1e-8
        ) {
            return false;
        }
    }
    true
}

/// Appends `sub_circuit`, whose qubit 0 is the target and whose remaining qubits are the
/// controls (in order), to `circuit`.
fn append_on_target_and_controls(
    circuit: &mut CircuitData,
    sub_circuit: CircuitData,
    target_qubit: Qubit,
    control_qubits: &[Qubit],
) -> Result<(), CircuitDataError> {
    let qubit_map: Vec<Qubit> = iter::once(target_qubit)
        .chain(control_qubits.iter().copied())
        .collect();
    append_with_qubit_map(circuit, sub_circuit, &qubit_map)
}

/// Appends a uniformly controlled gate, targeting `target_qubit` and controlled by
/// `control_qubits`, to `circuit`. The appended circuit `U'` implements the requested gate `U` up
/// to a diagonal `D`, i.e. `U = D * U'`. Returns the `2^(k + 1)` diagonal entries of `D`
/// (`k = control_qubits.len()`), for the caller to fold into the remaining isometry.
fn append_ucg_up_to_diagonal(
    circuit: &mut CircuitData,
    single_qubit_gates: &[Array2<Complex64>],
    target_qubit: Qubit,
    control_qubits: &[Qubit],
) -> Result<Vec<Complex64>, CircuitDataError> {
    let gates: Vec<Matrix2<Complex64>> = single_qubit_gates.iter().map(array2_to_matrix2).collect();
    let num_qubits = control_qubits.len() as u32 + 1;
    // `up_to_diagonal`: return the trailing diagonal, which the caller folds into the isometry.
    // `mux_simp`: drop the controls that the gates do not depend on.
    let (up_to_diagonal, mux_simp) = (true, true);
    let (sub_circuit, diag) = dec_ucg_inner(gates, num_qubits, up_to_diagonal, mux_simp)?;
    append_on_target_and_controls(circuit, sub_circuit, target_qubit, control_qubits)?;
    Ok(diag)
}

/// Appends a multi-controlled single-qubit `gate`, targeting `target_qubit` and controlled by
/// `control_qubits`, to `circuit`. The appended circuit `U'` implements the requested gate `U` up
/// to a diagonal `D`, i.e. `U = D * U'`. Returns the `2^(k + 1)` diagonal entries of `D`
/// (`k = control_qubits.len()`), for the caller to fold into the remaining isometry.
///
/// The diagonal acts only on the target and control qubits, never on the ancillas.
// TODO: The diagonal could also act on the dirty ancillas; this possible optimization is not used.
fn append_mcg_up_to_diagonal(
    circuit: &mut CircuitData,
    gate: &Array2<Complex64>,
    target_qubit: Qubit,
    control_qubits: &[Qubit],
) -> Result<Vec<Complex64>, IsometryError> {
    let (sub_circuit, diag) =
        mcg_up_to_diagonal_inner(array2_to_matrix2(gate), control_qubits.len() as u32)?;
    append_on_target_and_controls(circuit, sub_circuit, target_qubit, control_qubits)?;
    Ok(diag)
}

/// Returns `U' = diag * U` for each single-qubit gate `U`, where `diag[2i]`, `diag[2i + 1]` act on gate `i`.
fn merge_ucgate_and_diag(
    single_qubit_gates: &[Array2<Complex64>],
    diag: &[Complex64],
) -> Vec<Array2<Complex64>> {
    single_qubit_gates
        .iter()
        .enumerate()
        .map(|(i, gate)| aview2(&[[diag[2 * i], C_ZERO], [C_ZERO, diag[2 * i + 1]]]).dot(gate))
        .collect()
}

/// Finds the special unitary matrix that maps `[c0, c1]` to `[r, 0]` if `basis_state` is 0, or to
/// `[0, r]` otherwise, where `r` is the norm of the state. Returns the identity if `r < epsilon`.
fn reverse_qubit_state(
    state: &[Complex64; 2],
    basis_state: usize,
    epsilon: f64,
) -> Array2<Complex64> {
    let r = l2_norm(state);
    let r_inv = 1. / r;
    if r < epsilon {
        Array2::eye(2)
    } else if basis_state == 0 {
        array![
            [state[0].conj() * r_inv, state[1].conj() * r_inv],
            [-state[1] * r_inv, state[0] * r_inv],
        ]
    } else {
        array![
            [-state[1] * r_inv, state[0] * r_inv],
            [state[0].conj() * r_inv, state[1].conj() * r_inv],
        ]
    }
}

/// Helper for `apply_multi_controlled_gate`. Constructs the two basis-state indices the gate
/// acts on for a specific state `state_free` of the qubits that are neither controls nor target.
fn construct_basis_states(
    state_free: &[u8],
    control_set: &HashSet<usize>,
    target_label: usize,
) -> [usize; 2] {
    let size = state_free.len() + control_set.len() + 1;
    let mut e1: usize = 0;
    let mut e2: usize = 0;
    let mut j = 0;
    for i in 0..size {
        e1 <<= 1;
        e2 <<= 1;
        if control_set.contains(&i) {
            e1 += 1;
            e2 += 1;
        } else if i == target_label {
            e2 += 1;
        } else {
            e1 += state_free[j] as usize;
            e2 += state_free[j] as usize;
            j += 1
        }
    }
    [e1, e2]
}

/// Applies the uniformly controlled gate `single_qubit_gates` (target label `k`) to the matrix `m`.
fn apply_ucg(
    mut m: Array2<Complex64>,
    k: usize,
    single_qubit_gates: &[Array2<Complex64>],
) -> Array2<Complex64> {
    let shape = m.shape();
    let num_qubits = shape[0].ilog2();
    let num_col = shape[1];
    let spacing: usize = 2_usize.pow(num_qubits - k as u32 - 1);
    for j in 0..2_usize.pow(num_qubits - 1) {
        let i = (j / spacing) * spacing + j;
        let gate_index = i / (2_usize.pow(num_qubits - k as u32));
        for col in 0..num_col {
            let gate = single_qubit_gates[gate_index].view();
            let a = m[[i, col]];
            let b = m[[i + spacing, col]];
            m[[i, col]] = gate[[0, 0]] * a + gate[[0, 1]] * b;
            m[[i + spacing, col]] = gate[[1, 0]] * a + gate[[1, 1]] * b;
        }
    }
    m
}
/// Multiplies the rows of `m` by the diagonal `diag`, acting on the qubits `action_qubit_labels`.
fn apply_diagonal_gate(
    mut m: Array2<Complex64>,
    action_qubit_labels: &[usize],
    diag: &[Complex64],
) -> Array2<Complex64> {
    let shape = m.shape();
    let num_qubits = shape[0].ilog2();
    let num_col = shape[1];
    for state in std::iter::repeat_n([0_u8, 1_u8], num_qubits as usize).multi_cartesian_product() {
        let diag_index = action_qubit_labels
            .iter()
            .fold(0_usize, |acc, i| (acc << 1) + state[*i] as usize);
        let i = bin_to_int(&state);
        for j in 0..num_col {
            m[[i, j]] = diag[diag_index] * m[[i, j]]
        }
    }
    m
}
/// Same as `apply_diagonal_gate` for a matrix stored as its diagonal only.
fn apply_diagonal_gate_to_diag(
    mut m_diagonal: Vec<Complex64>,
    action_qubit_labels: &[usize],
    diag: &[Complex64],
    num_qubits: usize,
) -> Vec<Complex64> {
    if m_diagonal.is_empty() {
        return m_diagonal;
    }
    for state in std::iter::repeat_n([0_u8, 1_u8], num_qubits)
        .multi_cartesian_product()
        .take(m_diagonal.len())
    {
        let diag_index = action_qubit_labels
            .iter()
            .fold(0_usize, |acc, i| (acc << 1) + state[*i] as usize);
        let i = bin_to_int(&state);
        m_diagonal[i] *= diag[diag_index]
    }
    m_diagonal
}

/// Whether all entries equal the first one up to a common phase (within `epsilon`).
fn diag_is_identity_up_to_global_phase(diag: &[Complex64], epsilon: f64) -> bool {
    let global_phase: Complex64 = if diag[0].abs() >= epsilon {
        diag[0].finv()
    } else {
        return false;
    };
    for &d in diag {
        if (global_phase * d - 1.0).abs() >= epsilon {
            return false;
        }
    }
    true
}

/// Applies the single-qubit `gate` on `target_label`, controlled by `control_labels`, to `m`.
fn apply_multi_controlled_gate(
    mut m: Array2<Complex64>,
    control_labels: &[usize],
    target_label: usize,
    gate: ArrayView2<Complex64>,
) -> Array2<Complex64> {
    let shape = m.shape();
    let num_qubits = shape[0].ilog2();
    let num_col = shape[1];
    let free_qubits = num_qubits as usize - control_labels.len() - 1;
    let control_set: HashSet<usize> = control_labels.iter().copied().collect();
    if free_qubits == 0 {
        let [e1, e2] = construct_basis_states(&[], &control_set, target_label);
        for i in 0..num_col {
            let temp: Vec<_> = gate
                .dot(&aview2(&[[m[[e1, i]]], [m[[e2, i]]]]))
                .into_iter()
                .take(2)
                .collect();
            m[[e1, i]] = temp[0];
            m[[e2, i]] = temp[1];
        }
        return m;
    }
    for state_free in std::iter::repeat_n([0_u8, 1_u8], free_qubits).multi_cartesian_product() {
        let [e1, e2] = construct_basis_states(&state_free, &control_set, target_label);
        for i in 0..num_col {
            let temp: Vec<_> = gate
                .dot(&aview2(&[[m[[e1, i]]], [m[[e2, i]]]]))
                .into_iter()
                .take(2)
                .collect();
            m[[e1, i]] = temp[0];
            m[[e2, i]] = temp[1];
        }
    }
    m
}

/// Disentangles qubit `s` of column `k`, i.e. moves it into the basis state given by bit `s` of
/// `k`, appending whatever gates that takes to `circuit`. Returns the updated isometry and the
/// diagonal correction accumulated so far.
///
/// Qubits are labelled by decreasing significance, so label `0` is the most significant qubit and
/// qubit `s` of the circuit has label `n - s - 1`. `k` is the column index, `s` the qubit being
/// disentangled and `n` the total number of qubits of the isometry (without ancillas).
fn disentangle(
    circuit: &mut CircuitData,
    mut v: Array2<Complex64>,
    mut diag: Vec<Complex64>,
    k: usize,
    s: usize,
    n: usize,
    epsilon: f64,
) -> Result<(Array2<Complex64>, Vec<Complex64>), IsometryError> {
    let k_prime = 0;
    let target_label = n - s - 1;
    let pow2s = 1_usize << s;
    let index1 = 2 * a(k, s + 1) * pow2s + b(k, s + 1);
    let index2 = (2 * a(k, s + 1) + 1) * pow2s + b(k, s + 1);
    let target_qubit = Qubit(s as u32);

    if k_s(k, s) == 0 && b(k, s + 1) != 0 && v[[index2, k_prime]].abs() > epsilon {
        let gate = reverse_qubit_state(&[v[[index1, k_prime]], v[[index2, k_prime]]], 0, epsilon);
        let mut control_labels: Vec<usize> = (0..n)
            .filter(|&i| binary_rep_bit(k, n, i) == 1 && i != target_label)
            .collect();
        // The controls are given by increasing qubit index, while the labels count from the most
        // significant qubit, so the labels are reversed.
        let control_qubits: Vec<Qubit> = control_labels
            .iter()
            .rev()
            .map(|&label| Qubit((n - label - 1) as u32))
            .collect();

        let diagonal_mcg =
            append_mcg_up_to_diagonal(circuit, &gate, target_qubit, &control_qubits)?;

        v = apply_multi_controlled_gate(v, &control_labels, target_label, gate.view());
        // The diagonal acts on the controls and on the target.
        control_labels.push(target_label);
        let diag_mcg_inverse: Vec<Complex64> = diagonal_mcg.iter().map(|z| z.conj()).collect();
        v = apply_diagonal_gate(v, &control_labels, &diag_mcg_inverse);
        diag = apply_diagonal_gate_to_diag(diag, &control_labels, &diag_mcg_inverse, n);
    }

    let single_qubit_gates = find_squs_for_disentangling(v.view(), k, s, epsilon, n);
    if !ucg_is_identity_up_to_global_phase(&single_qubit_gates, epsilon) {
        let control_qubits: Vec<Qubit> = ((s + 1)..n).map(|q| Qubit(q as u32)).collect();

        let diagonal_ucg =
            append_ucg_up_to_diagonal(circuit, &single_qubit_gates, target_qubit, &control_qubits)?;
        let diagonal_ucg_inverse: Vec<Complex64> = diagonal_ucg.iter().map(|z| z.conj()).collect();
        let merged_gates = merge_ucgate_and_diag(&single_qubit_gates, &diagonal_ucg_inverse);

        // The controls are the labels `0..target_label`; the diagonal also acts on the target.
        v = apply_ucg(v, target_label, &merged_gates);
        let control_labels_and_target: Vec<usize> = (0..=target_label).collect();
        diag =
            apply_diagonal_gate_to_diag(diag, &control_labels_and_target, &diagonal_ucg_inverse, n);
    }

    Ok((v, diag))
}

/// Disentangles every qubit of column `column_index` in turn; see [`disentangle`].
fn decompose_column(
    circuit: &mut CircuitData,
    mut v: Array2<Complex64>,
    mut diag: Vec<Complex64>,
    column_index: usize,
    n: usize,
    epsilon: f64,
) -> Result<(Array2<Complex64>, Vec<Complex64>), IsometryError> {
    for s in 0..n {
        (v, diag) = disentangle(circuit, v, diag, column_index, s, n, epsilon)?;
    }
    Ok((v, diag))
}

/// Errors that can occur while synthesizing an isometry.
#[derive(Error, Debug)]
pub(crate) enum IsometryError {
    #[error("the number of rows ({0}) is not a power of 2")]
    RowsNotPowerOfTwo(usize),
    #[error("the number of columns ({0}) is not a power of 2")]
    ColumnsNotPowerOfTwo(usize),
    #[error("the isometry has more columns ({columns}) than rows ({rows})")]
    MoreColumnsThanRows { rows: usize, columns: usize },
    #[error("the number of qubits is too large")]
    TooManyQubits,
    #[error(transparent)]
    CircuitData(#[from] CircuitDataError),
    #[error(transparent)]
    MCGupDiag(#[from] MCGupDiagError),
}

#[cfg(feature = "py")]
impl From<IsometryError> for PyErr {
    fn from(error: IsometryError) -> Self {
        match error {
            IsometryError::CircuitData(err) => err.into(),
            IsometryError::MCGupDiag(err) => err.into(),
            other => PyValueError::new_err(other.to_string()),
        }
    }
}

/// Returns the inverse of a circuit built by [`diagonal_gate_circuit`], which contains only `RZ`
/// and `CX` gates.
fn inverse_diagonal_gate_circuit(circuit: &CircuitData) -> Result<CircuitData, CircuitDataError> {
    let mut inverse = CircuitData::with_capacity(
        circuit.num_qubits() as u32,
        0,
        circuit.data().len(),
        multiply_param(circuit.global_phase(), -1.0),
    )?;
    for inst in circuit.data().iter().rev() {
        let (gate, params) = inst
            .op
            .try_standard_gate()
            .and_then(|gate| gate.inverse(inst.params_view()))
            .expect("the diagonal gate circuit contains only RZ and CX gates");
        inverse.push_standard_gate(gate, &params, circuit.get_qargs(inst.qubits))?;
    }
    Ok(inverse)
}

/// Total number of qubits (the `n` qubits of the isometry plus the ancillas), or `None` if it does
/// not fit in a `u32`.
fn num_qubits_checked(
    n: usize,
    num_ancillas_zero: usize,
    num_ancillas_dirty: usize,
) -> Option<u32> {
    let total = n
        .checked_add(num_ancillas_zero)?
        .checked_add(num_ancillas_dirty)?;
    u32::try_from(total).ok()
}

/// Builds the circuit that maps `iso`'s columns onto the first `2^m` basis states, column by
/// column, then widens it with `num_ancillas_zero + num_ancillas_dirty` unused ancilla qubits.
///
/// This is the column-by-column isometry decomposition of Iten et al., "Quantum Circuits for
/// Isometries" (arXiv:1501.06911), Section IV.C, Theorem 2 and Fig. 1-2: it gives the sequence of gates
/// that disentangle (uncompute) the isometry to the first `2^m` columns of the identity.
///
/// `epsilon` is the tolerance below which amplitudes are treated as zero. The ancillas are not
/// used by the decomposition: they only add idle qubits to the returned circuit.
///
/// # Errors
///
/// Returns an [`IsometryError`] if the number of rows or columns of `iso` is not a power of 2, if it
/// has more columns than rows, or if the total number of qubits does not fit in a `u32`.
#[cfg_attr(not(feature = "py"), allow(dead_code))] // To enable testing without the py feature
pub(crate) fn synth_isometry_inner(
    iso: ArrayView2<Complex64>,
    num_ancillas_zero: usize,
    num_ancillas_dirty: usize,
    epsilon: f64,
) -> Result<CircuitData, IsometryError> {
    let (rows, cols) = (iso.nrows(), iso.ncols());
    if !rows.is_power_of_two() {
        return Err(IsometryError::RowsNotPowerOfTwo(rows));
    }
    if !cols.is_power_of_two() {
        return Err(IsometryError::ColumnsNotPowerOfTwo(cols));
    }
    if cols > rows {
        return Err(IsometryError::MoreColumnsThanRows {
            rows,
            columns: cols,
        });
    }
    let n = rows.ilog2() as usize;
    let m = cols.ilog2() as usize;
    let num_qubits = num_qubits_checked(n, num_ancillas_zero, num_ancillas_dirty)
        .ok_or(IsometryError::TooManyQubits)?;

    // The instruction count is not pre-allocated: it depends on the data (an identity needs none, a
    // dense isometry about 2^(n + m + 1)), so any estimate would over-allocate for sparse input.
    let mut circuit = CircuitData::with_capacity(num_qubits, 0, 0, Param::Float(0.0))?;
    let mut remaining_isometry = iso.to_owned();
    let mut diag: Vec<Complex64> = Vec::with_capacity(1 << m);

    for column_index in 0..(1usize << m) {
        let (v, d) = decompose_column(
            &mut circuit,
            remaining_isometry,
            diag,
            column_index,
            n,
            epsilon,
        )?;
        remaining_isometry = v;
        diag = d;
        diag.push(remaining_isometry[[column_index, 0]]);
        remaining_isometry = remaining_isometry.slice_move(s![.., 1..]);
    }

    if diag.len() > 1 && !diag_is_identity_up_to_global_phase(&diag, epsilon) {
        // Inverse of the circuit for `diag`, so the inverted `Isometry` keeps `DiagonalGate`'s gate order.
        let phases: Vec<f64> = diag.iter().map(|z| z.arg()).collect();
        let diag_circuit = inverse_diagonal_gate_circuit(&diagonal_gate_circuit(&phases)?)?;
        let qubit_map: Vec<Qubit> = (0..m as u32).map(Qubit).collect();
        append_with_qubit_map(&mut circuit, diag_circuit, &qubit_map)?;
    }

    Ok(circuit)
}

/// Python entry point for `synth_isometry_inner`; an invalid isometry raises `ValueError`.
///
/// # Arguments
///
/// * `iso` - The isometry, a `2^n x 2^m` complex matrix with orthonormal columns.
/// * `num_ancillas_zero` - Number of ancilla qubits that start in zero.
/// * `num_ancillas_dirty` - Number of ancilla qubits that start in an arbitrary state.
/// * `epsilon` - Tolerance below which amplitudes are treated as zero.
///
/// The ancillas only widen the returned circuit with idle qubits; they are not used.
///
/// # Returns
///
/// The circuit that maps the columns of `iso` onto the first `2^m` basis states.
#[cfg(feature = "py")]
#[pyfunction]
pub fn synth_isometry(
    iso: PyReadonlyArray2<Complex64>,
    num_ancillas_zero: usize,
    num_ancillas_dirty: usize,
    epsilon: f64,
) -> PyResult<PyCircuitData> {
    let iso = iso.as_array();
    let circuit = synth_isometry_inner(iso, num_ancillas_zero, num_ancillas_dirty, epsilon)?;
    Ok(circuit.into())
}

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate")]
pub mod isometry {
    #[pymodule_export]
    use super::synth_isometry;
}

#[cfg(test)]
mod test {
    // Under Miri, complex `ndarray::dot` reaches undefined behavior inside `matrixmultiply`
    // (observed on aarch64 macOS), so the tests that call it, directly or through
    // `sim_unitary_circuit` or `synth_isometry_inner`, are skipped with `#[cfg(not(miri))]`.
    use super::*;
    use qiskit_circuit::gate_matrix::{H_GATE, X_GATE};
    use qiskit_util::complex::c64;

    /// Tolerance for the exact-arithmetic checks below. Looser under Miri, which deliberately
    /// perturbs floating-point results.
    const TOL: f64 = if cfg!(miri) { 1e-10 } else { 1e-12 };
    /// The `epsilon` passed to the functions under test, the same as the default of `Isometry`.
    const EPSILON: f64 = 1e-10;
    #[cfg(not(miri))]
    use crate::matrix::sim::sim_unitary_circuit;
    #[cfg(not(miri))]
    use crate::utils::random_complex;
    #[cfg(not(miri))]
    use qiskit_circuit::operations::Operation;
    #[cfg(not(miri))]
    use rand::prelude::*;
    #[cfg(not(miri))]
    use rand_pcg::Pcg64Mcg;

    /// A `rows x cols` matrix with orthonormal columns, built via Gram-Schmidt on random
    /// complex vectors.
    #[cfg(not(miri))]
    fn random_isometry(rows: usize, cols: usize, rng: &mut Pcg64Mcg) -> Array2<Complex64> {
        let mut m: Array2<Complex64> = Array2::zeros((rows, cols));
        for col in 0..cols {
            loop {
                let mut v: Vec<Complex64> = (0..rows).map(|_| random_complex(rng)).collect();
                for prev in 0..col {
                    let proj: Complex64 = (0..rows).map(|i| m[[i, prev]].conj() * v[i]).sum();
                    for (i, vi) in v.iter_mut().enumerate() {
                        *vi -= proj * m[[i, prev]];
                    }
                }
                let norm = l2_norm(&v);
                if norm > 1e-6 {
                    for (i, vi) in v.into_iter().enumerate() {
                        m[[i, col]] = vi / norm;
                    }
                    break;
                }
            }
        }
        m
    }

    fn id2() -> Array2<Complex64> {
        aview2(&ONE_QUBIT_IDENTITY).to_owned()
    }

    fn x_gate() -> Array2<Complex64> {
        aview2(&X_GATE).to_owned()
    }

    fn hadamard() -> Array2<Complex64> {
        aview2(&H_GATE).to_owned()
    }

    #[test]
    fn test_reverse_qubit_state_degenerate_returns_identity() {
        // r < epsilon: the state is already (numerically) zero, nothing to rotate.
        let gate = reverse_qubit_state(&[c64(0.0, 0.0), c64(0.0, 0.0)], 0, EPSILON);
        assert!(abs_diff_eq!(gate, Array2::eye(2), epsilon = TOL));
    }

    /// `gate * state` for a 2x2 `gate`, written out by hand: `ndarray`'s complex `dot` is not
    /// run under Miri (see the comment at the top of this module).
    fn rotate(gate: &Array2<Complex64>, state: &[Complex64; 2]) -> [Complex64; 2] {
        [
            gate[[0, 0]] * state[0] + gate[[0, 1]] * state[1],
            gate[[1, 0]] * state[0] + gate[[1, 1]] * state[1],
        ]
    }

    #[test]
    fn test_reverse_qubit_state_basis_zero_eliminates_second_component() {
        let state = [c64(0.6, 0.0), c64(0.8, 0.0)];
        let gate = reverse_qubit_state(&state, 0, EPSILON);
        let rotated = rotate(&gate, &state);
        // basis_state == 0: the state is rotated onto |0>, so its second component vanishes.
        assert!(abs_diff_eq!(rotated[1], c64(0.0, 0.0), epsilon = TOL));
        assert!(rotated[0].abs() > 0.99);
    }

    #[test]
    fn test_reverse_qubit_state_basis_one_eliminates_first_component() {
        let state = [c64(0.6, 0.0), c64(0.8, 0.0)];
        let gate = reverse_qubit_state(&state, 1, EPSILON);
        let rotated = rotate(&gate, &state);
        // basis_state == 1: the state is rotated onto |1>, so its first component vanishes.
        assert!(abs_diff_eq!(rotated[0], c64(0.0, 0.0), epsilon = TOL));
        assert!(rotated[1].abs() > 0.99);
    }

    #[test]
    fn test_apply_ucg_single_qubit_no_controls() {
        // num_qubits = 1, k = 0 (no controls): a plain single-qubit gate application.
        let m: Array2<Complex64> = array![[c64(1.0, 0.0)], [c64(0.0, 0.0)]]; // |0>
        let out = apply_ucg(m, 0, &[hadamard()]);
        let h = c64(1.0 / 2.0_f64.sqrt(), 0.0);
        assert!(abs_diff_eq!(out, array![[h], [h]], epsilon = TOL));
    }

    #[test]
    fn test_apply_ucg_one_control() {
        // num_qubits = 2, k = 1: label 0 controls, label 1 is the target. X only fires when
        // the control (label 0) is 1, flipping row "10"=2 into row "11"=3.
        let mut m: Array2<Complex64> = Array2::zeros((4, 1));
        m[[2, 0]] = c64(1.0, 0.0);
        let out = apply_ucg(m, 1, &[id2(), x_gate()]);
        let mut expected: Array2<Complex64> = Array2::zeros((4, 1));
        expected[[3, 0]] = c64(1.0, 0.0);
        assert!(abs_diff_eq!(out, expected, epsilon = TOL));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_apply_multi_controlled_gate_no_free_qubits() {
        // num_qubits = 2, control_labels = [0], target_label = 1: no free qubits remain
        // (2 - 1 - 1 == 0), exercising the dedicated fast path.
        let mut m: Array2<Complex64> = Array2::zeros((4, 1));
        m[[2, 0]] = c64(1.0, 0.0); // row "10": control=1, target=0
        let out = apply_multi_controlled_gate(m, &[0], 1, x_gate().view());
        let mut expected: Array2<Complex64> = Array2::zeros((4, 1));
        expected[[3, 0]] = c64(1.0, 0.0); // row "11"
        assert!(abs_diff_eq!(out, expected, epsilon = TOL));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_apply_multi_controlled_gate_with_free_qubits() {
        // num_qubits = 2, control_labels = [] (free_qubits = 1): the gate is applied to the
        // target unconditionally, for every value of the one free qubit.
        let mut m: Array2<Complex64> = Array2::zeros((4, 1));
        m[[1, 0]] = c64(1.0, 0.0); // row "01": target(label0)=0, free(label1)=1
        let out = apply_multi_controlled_gate(m, &[], 0, x_gate().view());
        let mut expected: Array2<Complex64> = Array2::zeros((4, 1));
        expected[[3, 0]] = c64(1.0, 0.0); // row "11"
        assert!(abs_diff_eq!(out, expected, epsilon = TOL));
    }

    #[test]
    fn test_apply_diagonal_gate() {
        // num_qubits = 2, action_qubit_labels = [0]: rows with label-0 bit 0 ("00","01") get
        // d0, rows with label-0 bit 1 ("10","11") get d1.
        let d0 = c64(2.0, 0.0);
        let d1 = c64(3.0, 0.0);
        let m: Array2<Complex64> = Array2::eye(4);
        let out = apply_diagonal_gate(m, &[0], &[d0, d1]);
        assert!(abs_diff_eq!(out[[0, 0]], d0, epsilon = TOL));
        assert!(abs_diff_eq!(out[[1, 1]], d0, epsilon = TOL));
        assert!(abs_diff_eq!(out[[2, 2]], d1, epsilon = TOL));
        assert!(abs_diff_eq!(out[[3, 3]], d1, epsilon = TOL));
        assert!(abs_diff_eq!(out[[0, 1]], c64(0.0, 0.0), epsilon = TOL));
    }

    #[test]
    fn test_apply_diagonal_gate_to_diag() {
        let d0 = c64(2.0, 0.0);
        let d1 = c64(3.0, 0.0);
        // Only 3 of the 4 basis states are filled in, matching a partial diag mid-loop.
        let m_diagonal = vec![c64(1.0, 0.0), c64(0.0, 1.0), c64(1.0, 1.0)];
        let out = apply_diagonal_gate_to_diag(m_diagonal, &[0], &[d0, d1], 2);
        assert!(abs_diff_eq!(out[0], c64(2.0, 0.0), epsilon = TOL));
        assert!(abs_diff_eq!(out[1], c64(0.0, 2.0), epsilon = TOL));
        assert!(abs_diff_eq!(out[2], c64(3.0, 3.0), epsilon = TOL));
    }

    #[test]
    fn test_diag_is_identity_up_to_global_phase() {
        assert!(diag_is_identity_up_to_global_phase(
            &[c64(1.0, 0.0); 4],
            EPSILON
        ));
        // Same phase on every entry, scaled by a global factor, is still "identity".
        let phase = c64(0.0, 1.0);
        assert!(diag_is_identity_up_to_global_phase(
            &[phase, phase, phase],
            EPSILON
        ));
        // Different phases: not the identity up to a single global phase.
        assert!(!diag_is_identity_up_to_global_phase(
            &[c64(1.0, 0.0), c64(-1.0, 0.0)],
            EPSILON
        ));
        // First entry below epsilon in magnitude: the global phase can't be defined.
        assert!(!diag_is_identity_up_to_global_phase(
            &[c64(0.0, 0.0), c64(1.0, 0.0)],
            EPSILON
        ));
    }

    #[test]
    fn test_ucg_is_identity_up_to_global_phase() {
        assert!(ucg_is_identity_up_to_global_phase(&[id2()], EPSILON));
        assert!(!ucg_is_identity_up_to_global_phase(
            &[id2(), x_gate()],
            EPSILON
        ));
        // gate[0][[0,0]] is below epsilon: the global phase is undefined, so this is never
        // treated as the identity (even though x_gate() alone, up to a basis swap, is unitary).
        assert!(!ucg_is_identity_up_to_global_phase(&[x_gate()], EPSILON));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_merge_ucgate_and_diag() {
        let d0 = c64(2.0, 0.0);
        let d1 = c64(0.0, 1.0);
        let merged = merge_ucgate_and_diag(&[id2()], &[d0, d1]);
        assert!(abs_diff_eq!(
            merged[0],
            array![[d0, c64(0.0, 0.0)], [c64(0.0, 0.0), d1]],
            epsilon = TOL
        ));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_append_ucg_up_to_diagonal_matches_direct_decomposition() {
        // Folding the returned diagonal back on top must reproduce what `dec_ucg_inner`
        // computes directly with `up_to_diagonal = false`, for the same gates.
        let gates = vec![id2(), x_gate(), hadamard(), id2()];
        let mut circuit = CircuitData::with_capacity(3, 0, 0, Param::Float(0.0)).unwrap();
        let control_qubits = [Qubit(1), Qubit(2)];
        let diag =
            append_ucg_up_to_diagonal(&mut circuit, &gates, Qubit(0), &control_qubits).unwrap();

        let unitary = sim_unitary_circuit(&circuit).unwrap();
        // diag spans all 3 sub-circuit qubits (target + 2 controls), i.e. 2^3 = 8 entries,
        // not just the 2^2 = 4 entries of the 2 "logical" control/gate-selector qubits.
        let dim = diag.len();
        let mut diag_mat: Array2<Complex64> = Array2::zeros((dim, dim));
        for (i, d) in diag.iter().enumerate() {
            diag_mat[[i, i]] = *d;
        }
        let reconstructed = diag_mat.dot(&unitary);

        let matrix_gates: Vec<Matrix2<Complex64>> = gates.iter().map(array2_to_matrix2).collect();
        let (full_circuit, _) = dec_ucg_inner(matrix_gates, 3, false, true).unwrap();
        let full_unitary = sim_unitary_circuit(&full_circuit).unwrap();

        assert!(abs_diff_eq!(reconstructed, full_unitary, epsilon = TOL));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_append_mcg_up_to_diagonal_matches_direct_decomposition() {
        // Ground truth: a 2-controlled Hadamard is a UCGate with identity everywhere except
        // the "both controls = 1" slot. Rebuild it directly with `up_to_diagonal = false` to
        // get the exact target unitary.
        let mut circuit = CircuitData::with_capacity(3, 0, 0, Param::Float(0.0)).unwrap();
        let control_qubits = [Qubit(1), Qubit(2)];
        let diag = append_mcg_up_to_diagonal(&mut circuit, &hadamard(), Qubit(0), &control_qubits)
            .unwrap();

        let unitary = sim_unitary_circuit(&circuit).unwrap();
        // diag spans all 3 sub-circuit qubits (target + 2 controls), i.e. 2^3 = 8 entries.
        let dim = diag.len();
        let mut diag_mat: Array2<Complex64> = Array2::zeros((dim, dim));
        for (i, d) in diag.iter().enumerate() {
            diag_mat[[i, i]] = *d;
        }
        let reconstructed = diag_mat.dot(&unitary);

        let matrix_gates = vec![
            Matrix2::identity(),
            Matrix2::identity(),
            Matrix2::identity(),
            array2_to_matrix2(&hadamard()),
        ];
        let (full_circuit, _) = dec_ucg_inner(matrix_gates, 3, false, true).unwrap();
        let full_unitary = sim_unitary_circuit(&full_circuit).unwrap();

        assert!(abs_diff_eq!(reconstructed, full_unitary, epsilon = TOL));
    }

    #[test]
    fn test_num_qubits_checked() {
        assert_eq!(num_qubits_checked(2, 0, 0), Some(2));
        assert_eq!(num_qubits_checked(2, 1, 1), Some(4));
        // The count does not fit in a `u32`, or the sum overflows a `usize`.
        assert_eq!(num_qubits_checked(2, u32::MAX as usize, 0), None);
        assert_eq!(num_qubits_checked(2, 0, u32::MAX as usize), None);
        assert_eq!(num_qubits_checked(1, usize::MAX, 1), None);
    }

    #[test]
    fn test_synth_isometry_inner_rejects_invalid_shapes() {
        let reject = |rows: usize, cols: usize| {
            let iso: Array2<Complex64> = Array2::zeros((rows, cols));
            synth_isometry_inner(iso.view(), 0, 0, EPSILON).unwrap_err()
        };
        assert!(matches!(reject(3, 2), IsometryError::RowsNotPowerOfTwo(3)));
        assert!(matches!(
            reject(4, 3),
            IsometryError::ColumnsNotPowerOfTwo(3)
        ));
        assert!(matches!(
            reject(2, 4),
            IsometryError::MoreColumnsThanRows {
                rows: 2,
                columns: 4
            }
        ));
    }

    #[test]
    fn test_synth_isometry_inner_rejects_too_many_qubits() {
        let iso: Array2<Complex64> = Array2::eye(2);
        for (zero, dirty) in [
            (u32::MAX as usize, 0),
            (0, u32::MAX as usize),
            (usize::MAX, 1),
        ] {
            assert!(matches!(
                synth_isometry_inner(iso.view(), zero, dirty, EPSILON),
                Err(IsometryError::TooManyQubits)
            ));
        }
    }

    #[test]
    fn test_synth_isometry_inner_identity_produces_empty_circuit() {
        // An isometry already equal to (a block of) the identity needs no gates at all.
        // n = 0 is the 1x1 isometry: no qubits and no gates.
        for n in 0..=3_usize {
            let iso: Array2<Complex64> = Array2::eye(1 << n);
            let circuit = synth_isometry_inner(iso.view(), 0, 0, EPSILON).unwrap();
            assert_eq!(circuit.num_qubits(), n);
            assert_eq!(
                circuit.data().len(),
                0,
                "identity isometry for n={n} should need no gates"
            );
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn test_inverse_diagonal_gate_circuit() {
        // The inverse of a diagonal gate circuit implements the conjugate transpose, including
        // the global phase.
        for phases in [
            vec![0.3, -1.2],
            vec![0.1, 0.7, -2.5, 1.9, 3.0, -0.4, 2.2, -1.1],
        ] {
            let circuit = diagonal_gate_circuit(&phases).unwrap();
            let inverse = inverse_diagonal_gate_circuit(&circuit).unwrap();
            let unitary = sim_unitary_circuit(&circuit).unwrap();
            let unitary_inverse = sim_unitary_circuit(&inverse).unwrap();
            assert!(abs_diff_eq!(
                unitary_inverse,
                unitary.t().mapv(|x| x.conj()),
                epsilon = TOL
            ));
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn test_synth_isometry_inner_state_prep_uniform_superposition() {
        // m = 0 (state preparation): a 2-qubit uniform superposition, unlike the identity
        // case, needs real disentangling gates.
        let half = c64(0.5, 0.0);
        let iso: Array2<Complex64> = array![[half], [half], [half], [half]];
        let circuit = synth_isometry_inner(iso.view(), 0, 0, EPSILON).unwrap();
        assert!(!circuit.data().is_empty());
        let unitary = sim_unitary_circuit(&circuit).unwrap();
        let reconstructed = unitary.dot(&iso);
        assert!(abs_diff_eq!(
            reconstructed,
            Array2::<Complex64>::eye(4).slice(s![.., ..1]).to_owned(),
            epsilon = TOL
        ));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_synth_isometry_inner_full_unitary() {
        // m = n = 2 (a full unitary): H tensored onto the more-significant qubit (label 0).
        let h = c64(1.0 / 2.0_f64.sqrt(), 0.0);
        let z = c64(0.0, 0.0);
        let iso: Array2<Complex64> =
            array![[h, z, h, z], [z, h, z, h], [h, z, -h, z], [z, h, z, -h],];
        let circuit = synth_isometry_inner(iso.view(), 0, 0, EPSILON).unwrap();
        let unitary = sim_unitary_circuit(&circuit).unwrap();
        let reconstructed = unitary.dot(&iso);
        assert!(abs_diff_eq!(reconstructed, Array2::eye(4), epsilon = TOL));
    }

    #[cfg(not(miri))]
    #[test]
    fn test_synth_isometry_inner_random_isometries() {
        // Property test: for an arbitrary isometry, the circuit must satisfy
        // `G @ iso == [I_cols; 0]`, across a spread of m-to-n shapes.
        let mut rng = Pcg64Mcg::seed_from_u64(2024);
        let cases: [(usize, usize); 8] = [
            (2, 1),
            (4, 1),
            (4, 2),
            (4, 4),
            (8, 1),
            (8, 2),
            (8, 4),
            (8, 8),
        ];
        for (rows, cols) in cases {
            let iso = random_isometry(rows, cols, &mut rng);
            let n = rows.ilog2() as usize;
            let circuit = synth_isometry_inner(iso.view(), 0, 0, EPSILON).unwrap();
            assert_eq!(circuit.num_qubits(), n);
            let unitary = sim_unitary_circuit(&circuit).unwrap();
            let reconstructed = unitary.dot(&iso);
            assert!(
                abs_diff_eq!(
                    reconstructed,
                    Array2::<Complex64>::eye(rows)
                        .slice(s![.., ..cols])
                        .to_owned(),
                    epsilon = TOL
                ),
                "failed for {rows}->{cols} isometry"
            );
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn test_synth_isometry_inner_ancillas_are_idle() {
        // Ancillas currently only widen `num_qubits`; they must not change the gates
        // themselves or which (sub-n) qubits they act on.
        let mut rng = Pcg64Mcg::seed_from_u64(7);
        let iso = random_isometry(4, 2, &mut rng);
        let n = 2;

        fn signature(circuit: &CircuitData) -> Vec<(String, Vec<u32>)> {
            circuit
                .data()
                .iter()
                .map(|inst| {
                    let qargs = circuit
                        .get_qargs(inst.qubits)
                        .iter()
                        .map(|q| q.index() as u32)
                        .collect();
                    (inst.op.name().to_string(), qargs)
                })
                .collect()
        }

        let baseline = synth_isometry_inner(iso.view(), 0, 0, EPSILON).unwrap();
        let baseline_signature = signature(&baseline);

        for (zero, dirty) in [(2, 0), (0, 1), (1, 1)] {
            let circuit = synth_isometry_inner(iso.view(), zero, dirty, EPSILON).unwrap();
            assert_eq!(circuit.num_qubits(), n + zero + dirty);
            assert_eq!(
                signature(&circuit),
                baseline_signature,
                "ancillas=({zero},{dirty})"
            );
            for inst in circuit.data() {
                for q in circuit.get_qargs(inst.qubits) {
                    assert!(q.index() < n, "gate touched an ancilla qubit");
                }
            }
        }
    }
}

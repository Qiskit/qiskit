// This code is part of Qiskit.
//
// (C) Copyright IBM 2023, 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! Circuit synthesis for stabilizer states into layers, along with shared
//! internal layer-synthesis building blocks (`reverse_clifford`,
//! `create_graph_state`, `decompose_graph_state`, `default_cz_synth`,
//! `calc_pauli_diff_from_phase`, and `calc_pauli_diff_stabilizer`) designed
//! for reuse by layered Clifford synthesis (`synth_clifford_layers` and
//! `synth_clifford_depth_lnn`).
//!
//! Implements Lemma 8 of S. Bravyi and D. Maslov,
//! *Hadamard-free circuits expose the structure of the Clifford group*,
//! <https://arxiv.org/abs/2003.09412>, decomposing an `n`-qubit stabilizer state
//! into five layers: `H2 -> S1 -> CZ -> H1 -> Pauli`.

use ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::{CircuitData, PyCircuitData};
use qiskit_circuit::operations::{Param, StandardGate};
use qiskit_quantum_info::clifford::Clifford;
use smallvec::smallvec;

use crate::QiskitError;
use crate::clifford::utils::CliffordGatesVec;
use crate::linear::utils::BitMatrix;
use crate::linear_phase::cz_depth_lnn::synth_cz_depth_line_mr_inner;

/// Output of [`synth_stabilizer_layers_inner`]: the five gate layers
/// `(H2, S1, CZ, H1, Pauli)` for an `n`-qubit stabilizer state.
pub struct StabilizerLayers {
    pub num_qubits: usize,
    pub h2_gates: CliffordGatesVec,
    pub s1_gates: CliffordGatesVec,
    pub cz_gates: CliffordGatesVec,
    pub h1_gates: CliffordGatesVec,
    pub pauli_gates: CliffordGatesVec,
}

/// Reverse the qubit ordering of a [`Clifford`] tableau (`q -> n - 1 - q`).
///
/// Mirrors Python's `_reverse_clifford(cliff)` in `clifford_decompose_layers.py`.
pub(crate) fn reverse_clifford(cliff: &Clifford) -> Clifford {
    let n = cliff.num_qubits();
    let mut reversed = cliff.clone();
    reversed.tableau.data[0..n].reverse();
    reversed.tableau.data[n..2 * n].reverse();
    reversed
}

/// Reverse the qubit indices of every gate in `gates` (`q -> num_qubits - 1 - q`).
///
/// Mirrors `circ.reverse_bits()` on layer circuits when `cz_func_reverse_qubits` is `true`.
pub(crate) fn reverse_gates_qubits(gates: &mut CliffordGatesVec, num_qubits: usize) {
    for (_gate, _params, qubits) in gates.iter_mut() {
        for q in qubits.iter_mut() {
            *q = Qubit::new(num_qubits - 1 - q.index());
        }
    }
}

/// Construct the default layer of `CZ` gates from a symmetric boolean matrix.
///
/// Mirrors Python's `_default_cz_synth_func(symmetric_mat)` in `clifford_decompose_layers.py`.
pub(crate) fn default_cz_synth(symmetric_mat: ArrayView2<bool>) -> CliffordGatesVec {
    let n = symmetric_mat.nrows();
    let mut gates = Vec::new();
    for j in 0..n {
        for i in 0..j {
            if symmetric_mat[[i, j]] {
                gates.push((
                    StandardGate::CZ,
                    smallvec![],
                    smallvec![Qubit::new(i), Qubit::new(j)],
                ));
            }
        }
    }
    gates
}

/// Given a [`Clifford`] `cliff` (denoted by `U`) that induces a stabilizer state `U |0>`,
/// apply a layer `H1` of Hadamard gates to a subset of qubits so that `H1 U |0>` is a
/// graph state (i.e. `cliffh.stab_x` has full rank `n`).
///
/// Mirrors Python's `_create_graph_state(cliff, validate)` in `clifford_decompose_layers.py`
/// (Lemma 6 of Aaronson & Gottesman, `arXiv:quant-ph/0406196`).
///
/// Returns `(h1_gates, cliffh)` where `cliffh` is the updated [`Clifford`] with full-rank
/// `stab_x` (including updated destabilizers for reuse by `synth_clifford_layers`).
pub(crate) fn create_graph_state(
    cliff: &Clifford,
    validate: bool,
) -> Result<(CliffordGatesVec, Clifford), String> {
    let n = cliff.num_qubits();
    let mut cliffh = cliff.clone();
    let mut h1_gates: CliffordGatesVec = Vec::new();
    if n == 0 {
        return Ok((h1_gates, cliffh));
    }

    // Build bit-packed [S_X | S_Z] of shape (n, 2n) and compute rank of S_X.
    let mut stab = BitMatrix::new(n, 2 * n);
    for i in 0..n {
        for q in 0..n {
            if cliff.tableau.get_pauli_x(n + i, q) {
                stab.set(i, q);
            }
            if cliff.tableau.get_pauli_z(n + i, q) {
                stab.set(i, n + q);
            }
        }
    }

    let (rank, _) = stab.gauss_elimination_with_perm(Some(n), false);

    if rank < n {
        let deficit = n - rank;
        // Cmat = stab[rank..n, n..2n]^T has shape (n, deficit)
        let mut cmat = BitMatrix::new(n, deficit);
        for k in 0..deficit {
            for q in 0..n {
                if stab.get(rank + k, n + q) {
                    cmat.set(q, k);
                }
            }
        }
        let (cmat_rank, perm) = cmat.gauss_elimination_with_perm(None, false);

        if validate {
            if cmat_rank != deficit {
                return Err("The matrix Cmat after Gauss elimination has wrong rank.".to_string());
            }
            for i in rank..n {
                for q in 0..n {
                    if stab.get(i, q) {
                        return Err(
                            "After Gauss elimination, the final num_qubits - rank rows \
                             contain non-zero elements"
                                .to_string(),
                        );
                    }
                }
            }
        }

        h1_gates.reserve(deficit);
        for &qubit in &perm[0..deficit] {
            h1_gates.push((StandardGate::H, smallvec![], smallvec![Qubit::new(qubit)]));
            cliffh.append_h(qubit);
        }

        if validate {
            let mut stabh_x = BitMatrix::new(n, n);
            for i in 0..n {
                for q in 0..n {
                    if cliffh.tableau.get_pauli_x(n + i, q) {
                        stabh_x.set(i, q);
                    }
                }
            }
            let (new_rank, _) = stabh_x.gauss_elimination_with_perm(None, false);
            if new_rank != n {
                return Err("The state is not a graph state.".to_string());
            }
        }
    }

    Ok((h1_gates, cliffh))
}

/// Internal implementation of [`decompose_graph_state`] with an optional flag controlling
/// whether the updated Hadamard-free [`Clifford`] is materialized (needed by
/// `synth_clifford_layers`, skipped by `synth_stabilizer_layers` for speed).
fn decompose_graph_state_inner<F>(
    cliff: &Clifford,
    validate: bool,
    cz_synth_func: F,
    update_clifford: bool,
) -> Result<
    (
        CliffordGatesVec,
        CliffordGatesVec,
        CliffordGatesVec,
        Option<Clifford>,
    ),
    String,
>
where
    F: FnOnce(ArrayView2<bool>) -> Result<CliffordGatesVec, String>,
{
    let n = cliff.num_qubits();
    if n == 0 {
        let cliff_out = if update_clifford {
            Some(cliff.clone())
        } else {
            None
        };
        return Ok((Vec::new(), Vec::new(), Vec::new(), cliff_out));
    }

    // Build augmented [S_X | S_Z] and solve [S_X | S_Z] -> [I | S_X^{-1} S_Z] in one pass.
    let mut aug = BitMatrix::new(n, 2 * n);
    for i in 0..n {
        for q in 0..n {
            if cliff.tableau.get_pauli_x(n + i, q) {
                aug.set(i, q);
            }
            if cliff.tableau.get_pauli_z(n + i, q) {
                aug.set(i, n + q);
            }
        }
    }

    aug.solve_left_inverse_product()
        .map_err(|_| "The stabilizer state is not a graph state.".to_string())?;

    let stabz_update = aug.slice_cols_to_array2(n, n);

    if validate {
        for i in 0..n {
            for j in (i + 1)..n {
                if stabz_update[[i, j]] != stabz_update[[j, i]] {
                    return Err(
                        "The multiplication of stabx_inv and stab_z is not a symmetric matrix."
                            .to_string(),
                    );
                }
            }
        }
    }

    let cz1_gates = cz_synth_func(stabz_update.view())?;

    let mut s1_gates: CliffordGatesVec = Vec::new();
    for i in 0..n {
        if stabz_update[[i, i]] {
            s1_gates.push((StandardGate::S, smallvec![], smallvec![Qubit::new(i)]));
        }
    }

    let mut h2_gates: CliffordGatesVec = Vec::with_capacity(n);
    for q in 0..n {
        h2_gates.push((StandardGate::H, smallvec![], smallvec![Qubit::new(q)]));
    }

    let cliff_out = if update_clifford {
        let mut cliff_cpy = cliff.clone();
        for j in 0..n {
            for i in 0..j {
                if stabz_update[[i, j]] {
                    cliff_cpy.append_cz(i, j);
                }
            }
        }
        for i in 0..n {
            if stabz_update[[i, i]] {
                cliff_cpy.append_s(i);
            }
        }
        for q in 0..n {
            cliff_cpy.append_h(q);
        }
        Some(cliff_cpy)
    } else {
        None
    };

    Ok((h2_gates, cz1_gates, s1_gates, cliff_out))
}

/// Decompose a graph-state [`Clifford`] `cliff` (whose `stab_x` has full rank) into layers
/// `H2`, `CZ1`, `S1` and an updated Hadamard-free [`Clifford`] `cliff2` such that
/// `S1 CZ1 H2 |0> = U |0>`.
///
/// Mirrors Python's `_decompose_graph_state(cliff, validate, cz_synth_func)` in
/// `clifford_decompose_layers.py` for direct reuse by `synth_clifford_layers` and
/// `synth_clifford_depth_lnn`.
#[allow(dead_code)]
pub(crate) fn decompose_graph_state<F>(
    cliff: &Clifford,
    validate: bool,
    cz_synth_func: F,
) -> Result<(CliffordGatesVec, CliffordGatesVec, CliffordGatesVec, Clifford), String>
where
    F: FnOnce(ArrayView2<bool>) -> Result<CliffordGatesVec, String>,
{
    let (h2, cz1, s1, cliff2) = decompose_graph_state_inner(cliff, validate, cz_synth_func, true)?;
    Ok((h2, cz1, s1, cliff2.unwrap()))
}

/// Solve `A * C = phase_diff` over GF(2) in `O(n^2)` time using the symplectic inverse
/// identity `A^{-1} = Omega * A^T * Omega` and return the corresponding Pauli layer.
///
/// Given a `(2n) x (2n + 1)` Clifford tableau `[D_X | D_Z | p_D; S_X | S_Z | p_S]` and
/// a `2n`-bit `phase_diff = [phase_destab; phase_stab]`:
/// - `C[0..n]   = S_Z^T * phase_destab ^ D_Z^T * phase_stab` (Z component)
/// - `C[n..2n]  = S_X^T * phase_destab ^ D_X^T * phase_stab` (X component)
///
/// Works for both stabilizer synthesis (`phase_destab = 0`) and full Clifford synthesis
/// (`_calc_pauli_diff` in `synth_clifford_layers`).
pub(crate) fn calc_pauli_diff_from_phase(
    tableau: ArrayView2<bool>,
    phase_diff: &[bool],
) -> Result<CliffordGatesVec, String> {
    let nrows = tableau.nrows();
    if !nrows.is_multiple_of(2) || tableau.ncols() != nrows + 1 {
        return Err(format!(
            "Invalid Clifford tableau dimensions ({}, {}); expected (2n, 2n + 1).",
            nrows,
            tableau.ncols()
        ));
    }
    let n = nrows / 2;
    if phase_diff.len() != 2 * n {
        return Err(format!(
            "Invalid phase_diff length {}; expected {}.",
            phase_diff.len(),
            2 * n
        ));
    }

    let mut pauli_gates: CliffordGatesVec = Vec::new();
    for k in 0..n {
        let mut destab = false;
        let mut stab_bit = false;
        for i in 0..n {
            if phase_diff[i] {
                destab ^= tableau[[n + i, n + k]];
                stab_bit ^= tableau[[n + i, k]];
            }
            if phase_diff[n + i] {
                destab ^= tableau[[i, n + k]];
                stab_bit ^= tableau[[i, k]];
            }
        }
        if stab_bit && destab {
            pauli_gates.push((StandardGate::Y, smallvec![], smallvec![Qubit::new(k)]));
        } else if stab_bit {
            pauli_gates.push((StandardGate::X, smallvec![], smallvec![Qubit::new(k)]));
        } else if destab {
            pauli_gates.push((StandardGate::Z, smallvec![], smallvec![Qubit::new(k)]));
        }
    }

    Ok(pauli_gates)
}

/// Compute the Pauli layer fixing stabilizer phase signs directly from the four synthesized
/// gate layers `(H2, S1, CZ, H1)` by conjugating `cliff_tableau` with
/// `U^dag = H2 * S1^dag * CZ^dag * H1^dag` using Qiskit's SIMD `Clifford` tableau.
pub(crate) fn calc_pauli_diff_stabilizer_from_layers(
    cliff_tableau: ArrayView2<bool>,
    h2_gates: &CliffordGatesVec,
    s1_gates: &CliffordGatesVec,
    cz_gates: &CliffordGatesVec,
    h1_gates: &CliffordGatesVec,
) -> Result<CliffordGatesVec, String> {
    let nrows = cliff_tableau.nrows();
    if !nrows.is_multiple_of(2) || cliff_tableau.ncols() != nrows + 1 {
        return Err(format!(
            "Invalid Clifford tableau dimensions ({}, {}); expected (2n, 2n + 1).",
            nrows,
            cliff_tableau.ncols()
        ));
    }
    let n = nrows / 2;
    let mut sim = Clifford::from_array(cliff_tableau);

    for (_gate, _params, qubits) in h1_gates.iter().rev() {
        sim.append_h(qubits[0].index());
    }
    for (gate, _params, qubits) in cz_gates.iter().rev() {
        match *gate {
            StandardGate::CZ => sim.append_cz(qubits[0].index(), qubits[1].index()),
            StandardGate::CX => sim.append_cx(qubits[0].index(), qubits[1].index()),
            StandardGate::Z => sim.append_z(qubits[0].index()),
            StandardGate::S => sim.append_sdg(qubits[0].index()),
            StandardGate::Sdg => sim.append_s(qubits[0].index()),
            other => return Err(format!("Unsupported gate {other:?} in CZ layer.")),
        }
    }
    for (_gate, _params, qubits) in s1_gates.iter().rev() {
        sim.append_sdg(qubits[0].index());
    }
    for (_gate, _params, qubits) in h2_gates.iter().rev() {
        sim.append_h(qubits[0].index());
    }

    let mut phase_diff = vec![false; 2 * n];
    for i in 0..n {
        phase_diff[n + i] = sim.tableau.get_pauli_phase(n + i);
    }

    calc_pauli_diff_from_phase(cliff_tableau, &phase_diff)
}

/// Given two Clifford tableaus whose stabilizer states differ only by a Pauli operator,
/// compute the Pauli layer that maps `target_tableau |0>` to `cliff_tableau |0>`.
///
/// Mirrors Python's `_calc_pauli_diff_stabilizer(cliff, cliff_target)` in
/// `stabilizer_decompose.py` (used when a custom `cz_synth_func` callback is supplied).
pub(crate) fn calc_pauli_diff_stabilizer(
    cliff_tableau: ArrayView2<bool>,
    target_tableau: ArrayView2<bool>,
) -> Result<CliffordGatesVec, String> {
    let nrows = cliff_tableau.nrows();
    if !nrows.is_multiple_of(2) || cliff_tableau.ncols() != nrows + 1 {
        return Err(format!(
            "Invalid Clifford tableau dimensions ({}, {}); expected (2n, 2n + 1).",
            nrows,
            cliff_tableau.ncols()
        ));
    }
    if target_tableau.nrows() != nrows || target_tableau.ncols() != nrows + 1 {
        return Err(
            "num_qubits is not the same for the original clifford and the target.".to_string(),
        );
    }
    let n = nrows / 2;
    if n == 0 {
        return Ok(Vec::new());
    }

    // For each stabilizer generator G_i of `cliff`, decompose G_i = (-1)^{delta_i} * prod_{j: c_{ij}=1} S_j^{tgt},
    // where c_{ij} = <G_i, D_j^{tgt}>_symp because destabilizers D_j^{tgt} anticommute uniquely with S_j^{tgt}.
    // Using Qiskit's convention P(x, z) = i^{x . z} X^x Z^z, the product phase modulo 4 is:
    //   2 * sum(p_j) + sum(x_j . z_j) + 2 * sum_{a < b} (z_a . x_b) - (xor x_j) . (xor z_j) (mod 4).
    let mut phase_diff = vec![false; 2 * n];
    let mut acc_x = vec![false; n];
    let mut acc_z = vec![false; n];

    for i in 0..n {
        acc_x.fill(false);
        acc_z.fill(false);
        let mut phase_mod4: u32 = 0;

        for j in 0..n {
            // Symplectic inner product <G_i, D_j^{tgt}>
            let mut anticomm = false;
            for q in 0..n {
                let gx = cliff_tableau[[n + i, q]];
                let gz = cliff_tableau[[n + i, n + q]];
                let dx = target_tableau[[j, q]];
                let dz = target_tableau[[j, n + q]];
                anticomm ^= (gx & dz) ^ (gz & dx);
            }
            if anticomm {
                if target_tableau[[n + j, 2 * n]] {
                    phase_mod4 = (phase_mod4 + 2) & 3;
                }
                for q in 0..n {
                    let sx = target_tableau[[n + j, q]];
                    let sz = target_tableau[[n + j, n + q]];
                    if sx & sz {
                        phase_mod4 = (phase_mod4 + 1) & 3;
                    }
                    if acc_z[q] & sx {
                        phase_mod4 = (phase_mod4 + 2) & 3;
                    }
                    acc_x[q] ^= sx;
                    acc_z[q] ^= sz;
                }
            }
        }

        let mut acc_xz: u32 = 0;
        for q in 0..n {
            if acc_x[q] & acc_z[q] {
                acc_xz += 1;
            }
        }
        phase_mod4 = phase_mod4.wrapping_sub(acc_xz) & 3;
        let prod_neg = (phase_mod4 >> 1) & 1 != 0;
        let orig_neg = cliff_tableau[[n + i, 2 * n]];
        phase_diff[n + i] = orig_neg ^ prod_neg;
    }

    calc_pauli_diff_from_phase(cliff_tableau, &phase_diff)
}

/// Core Rust implementation of `synth_stabilizer_layers` (and `synth_stabilizer_depth_lnn`).
///
/// Given a `(2n) x (2n + 1)` Clifford tableau `[D_X | D_Z | p_D; S_X | S_Z | p_S]`,
/// composes [`reverse_clifford`], [`create_graph_state`], [`decompose_graph_state_inner`],
/// [`reverse_gates_qubits`], and [`calc_pauli_diff_stabilizer_from_layers`] to produce the
/// five gate layers `H2`, `S1`, `CZ`, `H1`, `Pauli`.
pub fn synth_stabilizer_layers_inner(
    tableau: ArrayView2<bool>,
    use_lnn_cz: bool,
    cz_func_reverse_qubits: bool,
    validate: bool,
) -> Result<StabilizerLayers, String> {
    let nrows = tableau.nrows();
    let ncols = tableau.ncols();
    if !nrows.is_multiple_of(2) || ncols != nrows + 1 {
        return Err(format!(
            "Invalid Clifford tableau dimensions ({nrows}, {ncols}); expected (2n, 2n + 1)."
        ));
    }
    let n = nrows / 2;
    if n == 0 {
        return Ok(StabilizerLayers {
            num_qubits: 0,
            h2_gates: Vec::new(),
            s1_gates: Vec::new(),
            cz_gates: Vec::new(),
            h1_gates: Vec::new(),
            pauli_gates: Vec::new(),
        });
    }

    let cliff = Clifford::from_array(tableau);
    let cliff0 = if cz_func_reverse_qubits {
        reverse_clifford(&cliff)
    } else {
        cliff
    };

    let (mut h1_gates, cliff1) = create_graph_state(&cliff0, validate)?;

    let (h2_gates, cz_gates, s1_gates, _) = decompose_graph_state_inner(
        &cliff1,
        validate,
        |sym_mat| {
            if use_lnn_cz {
                let (_, lnn_gates) = synth_cz_depth_line_mr_inner(sym_mat);
                Ok(lnn_gates)
            } else {
                Ok(default_cz_synth(sym_mat))
            }
        },
        false,
    )?;

    if cz_func_reverse_qubits {
        reverse_gates_qubits(&mut h1_gates, n);
    }

    let pauli_gates = calc_pauli_diff_stabilizer_from_layers(
        tableau, &h2_gates, &s1_gates, &cz_gates, &h1_gates,
    )?;

    Ok(StabilizerLayers {
        num_qubits: n,
        h2_gates,
        s1_gates,
        cz_gates,
        h1_gates,
        pauli_gates,
    })
}

/// Synthesize a stabilizer state into its five circuit layers `(H2, S1, CZ, H1, Pauli)`
/// using either the default all-to-all CZ synthesis or the LNN Maslov-Roetteler CZ synthesis.
#[pyfunction]
#[pyo3(signature = (tableau, use_lnn_cz=false, cz_func_reverse_qubits=false, validate=false))]
fn synth_stabilizer_layers(
    tableau: PyReadonlyArray2<bool>,
    use_lnn_cz: bool,
    cz_func_reverse_qubits: bool,
    validate: bool,
) -> PyResult<(
    PyCircuitData,
    PyCircuitData,
    PyCircuitData,
    PyCircuitData,
    PyCircuitData,
)> {
    let layers = synth_stabilizer_layers_inner(
        tableau.as_array(),
        use_lnn_cz,
        cz_func_reverse_qubits,
        validate,
    )
    .map_err(QiskitError::new_err)?;

    let nq = layers.num_qubits as u32;
    let h2 = CircuitData::from_standard_gates(nq, layers.h2_gates, Param::Float(0.0))?.into();
    let s1 = CircuitData::from_standard_gates(nq, layers.s1_gates, Param::Float(0.0))?.into();
    let cz = CircuitData::from_standard_gates(nq, layers.cz_gates, Param::Float(0.0))?.into();
    let h1 = CircuitData::from_standard_gates(nq, layers.h1_gates, Param::Float(0.0))?.into();
    let pauli = CircuitData::from_standard_gates(nq, layers.pauli_gates, Param::Float(0.0))?.into();

    Ok((h2, s1, cz, h1, pauli))
}

/// Synthesize the `(H2, S1, cz_matrix, H1)` layers for a stabilizer state when a custom
/// Python `cz_synth_func` callback is provided.
#[pyfunction]
#[pyo3(signature = (tableau, cz_func_reverse_qubits=false, validate=false))]
fn synth_stabilizer_layers_custom_cz(
    py: Python,
    tableau: PyReadonlyArray2<bool>,
    cz_func_reverse_qubits: bool,
    validate: bool,
) -> PyResult<(
    PyCircuitData,
    PyCircuitData,
    Py<PyArray2<bool>>,
    PyCircuitData,
)> {
    let arr = tableau.as_array();
    let nrows = arr.nrows();
    if !nrows.is_multiple_of(2) || arr.ncols() != nrows + 1 {
        return Err(QiskitError::new_err(format!(
            "Invalid Clifford tableau dimensions ({}, {}); expected (2n, 2n + 1).",
            nrows,
            arr.ncols()
        )));
    }
    let n = nrows / 2;
    if n == 0 {
        let empty = Array2::<bool>::from_elem((0, 0), false);
        let h2 = CircuitData::from_standard_gates(0, Vec::new(), Param::Float(0.0))?.into();
        let s1 = CircuitData::from_standard_gates(0, Vec::new(), Param::Float(0.0))?.into();
        let h1 = CircuitData::from_standard_gates(0, Vec::new(), Param::Float(0.0))?.into();
        return Ok((h2, s1, empty.into_pyarray(py).unbind(), h1));
    }

    let cliff = Clifford::from_array(arr);
    let cliff0 = if cz_func_reverse_qubits {
        reverse_clifford(&cliff)
    } else {
        cliff
    };
    let (mut h1_gates, cliff1) = create_graph_state(&cliff0, validate).map_err(QiskitError::new_err)?;

    let mut captured_mat: Option<Array2<bool>> = None;
    let (h2_gates, _cz_unused, s1_gates, _) = decompose_graph_state_inner(
        &cliff1,
        validate,
        |sym_mat| {
            captured_mat = Some(sym_mat.to_owned());
            Ok(Vec::new())
        },
        false,
    )
    .map_err(QiskitError::new_err)?;

    if cz_func_reverse_qubits {
        reverse_gates_qubits(&mut h1_gates, n);
    }

    let nq = n as u32;
    let h2 = CircuitData::from_standard_gates(nq, h2_gates, Param::Float(0.0))?.into();
    let s1 = CircuitData::from_standard_gates(nq, s1_gates, Param::Float(0.0))?.into();
    let h1 = CircuitData::from_standard_gates(nq, h1_gates, Param::Float(0.0))?.into();

    Ok((h2, s1, captured_mat.unwrap().into_pyarray(py).unbind(), h1))
}

/// Compute the Pauli layer fixing stabilizer phase signs between two Clifford tableaus.
#[pyfunction]
#[pyo3(name = "calc_pauli_diff_stabilizer")]
fn py_calc_pauli_diff_stabilizer(
    cliff_tableau: PyReadonlyArray2<bool>,
    target_tableau: PyReadonlyArray2<bool>,
) -> PyResult<PyCircuitData> {
    let arr = cliff_tableau.as_array();
    let n = arr.nrows() / 2;
    let pauli_gates = calc_pauli_diff_stabilizer(arr, target_tableau.as_array())
        .map_err(QiskitError::new_err)?;
    Ok(CircuitData::from_standard_gates(n as u32, pauli_gates, Param::Float(0.0))?.into())
}

#[pymodule(submodule, module = "qiskit._accelerate.synthesis")]
pub mod stabilizer {
    #[pymodule_export]
    use super::{
        py_calc_pauli_diff_stabilizer, synth_stabilizer_layers, synth_stabilizer_layers_custom_cz,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clifford::random_clifford::random_clifford_tableau_inner;

    fn apply_gates_to_clifford(cliff: &mut Clifford, gates: &CliffordGatesVec) {
        for (gate, _params, qubits) in gates {
            match *gate {
                StandardGate::H => cliff.append_h(qubits[0].index()),
                StandardGate::S => cliff.append_s(qubits[0].index()),
                StandardGate::Sdg => cliff.append_sdg(qubits[0].index()),
                StandardGate::Z => cliff.append_z(qubits[0].index()),
                StandardGate::X => cliff.append_x(qubits[0].index()),
                StandardGate::Y => cliff.append_y(qubits[0].index()),
                StandardGate::CZ => cliff.append_cz(qubits[0].index(), qubits[1].index()),
                StandardGate::CX => cliff.append_cx(qubits[0].index(), qubits[1].index()),
                other => panic!("Unexpected gate {other:?}"),
            }
        }
    }

    fn clifford_to_array(cliff: &Clifford) -> Array2<bool> {
        let n = cliff.num_qubits();
        let mut arr = Array2::from_elem((2 * n, 2 * n + 1), false);
        for row in 0..2 * n {
            for q in 0..n {
                arr[[row, q]] = cliff.tableau.get_pauli_x(row, q);
                arr[[row, n + q]] = cliff.tableau.get_pauli_z(row, q);
            }
            arr[[row, 2 * n]] = cliff.tableau.get_pauli_phase(row);
        }
        arr
    }

    fn verify_stabilizer_equivalence(tableau: ArrayView2<bool>, layers: &StabilizerLayers) {
        let n = layers.num_qubits;
        let mut sim = Clifford::from_array(tableau);
        for (gate, _params, qubits) in layers.pauli_gates.iter().rev() {
            match *gate {
                StandardGate::X => sim.append_x(qubits[0].index()),
                StandardGate::Y => sim.append_y(qubits[0].index()),
                StandardGate::Z => sim.append_z(qubits[0].index()),
                other => panic!("Unexpected Pauli gate {other:?}"),
            }
        }
        for (_gate, _params, qubits) in layers.h1_gates.iter().rev() {
            sim.append_h(qubits[0].index());
        }
        for (gate, _params, qubits) in layers.cz_gates.iter().rev() {
            match *gate {
                StandardGate::CZ => sim.append_cz(qubits[0].index(), qubits[1].index()),
                StandardGate::CX => sim.append_cx(qubits[0].index(), qubits[1].index()),
                StandardGate::Z => sim.append_z(qubits[0].index()),
                StandardGate::S => sim.append_sdg(qubits[0].index()),
                StandardGate::Sdg => sim.append_s(qubits[0].index()),
                other => panic!("Unexpected CZ-layer gate {other:?}"),
            }
        }
        for (_gate, _params, qubits) in layers.s1_gates.iter().rev() {
            sim.append_sdg(qubits[0].index());
        }
        for (_gate, _params, qubits) in layers.h2_gates.iter().rev() {
            sim.append_h(qubits[0].index());
        }
        for i in 0..n {
            for q in 0..n {
                assert!(
                    !sim.tableau.get_pauli_x(n + i, q),
                    "Stabilizer {i} still has X on qubit {q}"
                );
            }
            assert!(
                !sim.tableau.get_pauli_phase(n + i),
                "Stabilizer {i} has -1 phase after U^dag conjugation"
            );
        }
    }

    #[test]
    fn test_synth_stabilizer_layers_default_and_lnn() {
        for n in [0usize, 1, 2, 3, 4, 5, 8, 16, 32, 64, 65] {
            let num_seeds = if n >= 64 { 2 } else { 5 };
            for seed in 0..num_seeds {
                let tableau = random_clifford_tableau_inner(n, Some(seed + 100 * n as u64));
                let layers_default =
                    synth_stabilizer_layers_inner(tableau.view(), false, false, true)
                        .expect("default synthesis failed");
                verify_stabilizer_equivalence(tableau.view(), &layers_default);

                if n <= 32 {
                    let layers_lnn = synth_stabilizer_layers_inner(tableau.view(), true, true, true)
                        .expect("LNN synthesis failed");
                    verify_stabilizer_equivalence(tableau.view(), &layers_lnn);
                }
            }
        }
    }

    #[test]
    fn test_internal_graph_state_and_pauli_diff_building_blocks() {
        for n in [1usize, 2, 4, 8, 16] {
            for seed in 0..3u64 {
                let tableau = random_clifford_tableau_inner(n, Some(900 + seed + 10 * n as u64));
                let cliff = Clifford::from_array(tableau.view());

                // 1. create_graph_state + decompose_graph_state must yield a Hadamard-free Clifford
                let (h1_gates, cliff1) = create_graph_state(&cliff, true).unwrap();
                let (h2_gates, cz_gates, s1_gates, cliff2) =
                    decompose_graph_state(&cliff1, true, |sym| Ok(default_cz_synth(sym))).unwrap();

                // cliff2 must be Hadamard-free (stab_x == 0)
                for i in 0..n {
                    for q in 0..n {
                        assert!(
                            !cliff2.tableau.get_pauli_x(n + i, q),
                            "cliff2 is not Hadamard-free at ({i}, {q})"
                        );
                    }
                }

                // 2. calc_pauli_diff_stabilizer (tableau-based) must match layer-based Pauli diff
                let mut fwd = Clifford::identity(n);
                apply_gates_to_clifford(&mut fwd, &h2_gates);
                apply_gates_to_clifford(&mut fwd, &s1_gates);
                apply_gates_to_clifford(&mut fwd, &cz_gates);
                apply_gates_to_clifford(&mut fwd, &h1_gates);
                let target_arr = clifford_to_array(&fwd);

                let pauli_from_tableaus =
                    calc_pauli_diff_stabilizer(tableau.view(), target_arr.view()).unwrap();
                let pauli_from_layers = calc_pauli_diff_stabilizer_from_layers(
                    tableau.view(),
                    &h2_gates,
                    &s1_gates,
                    &cz_gates,
                    &h1_gates,
                )
                .unwrap();
                let sig = |gates: &CliffordGatesVec| -> Vec<(StandardGate, Vec<usize>)> {
                    gates
                        .iter()
                        .map(|(g, _p, qs)| (*g, qs.iter().map(|q| q.index()).collect()))
                        .collect()
                };
                assert_eq!(sig(&pauli_from_tableaus), sig(&pauli_from_layers));
            }
        }
    }
}

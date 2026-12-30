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

//! Layered synthesis building blocks for Clifford operators and stabilizer states.
//!
//! Stabilizer layered synthesis (`synth_stabilizer_layers` and `synth_stabilizer_depth_lnn`)
//! is a partial Clifford layered synthesis implementing Lemma 8 of S. Bravyi and D. Maslov,
//! *Hadamard-free circuits expose the structure of the Clifford group*,
//! <https://arxiv.org/abs/2003.09412>, decomposing an `n`-qubit stabilizer state into five
//! layers: `H2 -> S1 -> CZ -> H1 -> Pauli`.
//!
//! The internal helpers (`reverse_clifford`, `reverse_gates_qubits`, `default_cz_synth`,
//! `create_graph_state`, `decompose_graph_state`, and `calc_pauli_diff_stabilizer_from_layers`)
//! live under `crates/synthesis/src/clifford` so they can be directly reused when porting
//! `synth_clifford_layers` and `synth_clifford_depth_lnn` to Rust.

use ndarray::{Array2, ArrayView2, s};
use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::{CircuitData, PyCircuitData};
use qiskit_circuit::imports::{CLIFFORD, QUANTUM_CIRCUIT};
use qiskit_circuit::operations::{Param, PyInstruction, PyOpKind, StandardGate};
use qiskit_quantum_info::clifford::Clifford;
use smallvec::{SmallVec, smallvec};

use crate::QiskitError;
use crate::clifford::utils::{CliffordGatesVec, calc_pauli_diff_from_phase};
use crate::linear::utils::{
    compute_rank_after_gauss_elim_inner, compute_rank_inner, gauss_elimination_with_perm_inner,
};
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

    // Build [S_X | S_Z] of shape (n, 2n) and eliminate the S_X block in-place.
    let mut stab = Array2::<bool>::from_elem((n, 2 * n), false);
    for i in 0..n {
        for q in 0..n {
            stab[[i, q]] = cliff.tableau.get_pauli_x(n + i, q);
            stab[[i, n + q]] = cliff.tableau.get_pauli_z(n + i, q);
        }
    }

    gauss_elimination_with_perm_inner(stab.view_mut(), Some(n), Some(false));
    let rank = compute_rank_after_gauss_elim_inner(stab.slice(s![.., 0..n]));

    if rank < n {
        let deficit = n - rank;
        // Cmat = stab[rank..n, n..2n]^T has shape (n, deficit)
        let mut cmat = stab.slice(s![rank..n, n..2 * n]).t().to_owned();
        let perm = gauss_elimination_with_perm_inner(cmat.view_mut(), None, Some(false));

        if validate {
            if compute_rank_after_gauss_elim_inner(cmat.view()) != deficit {
                return Err("The matrix Cmat after Gauss elimination has wrong rank.".to_string());
            }
            if stab.slice(s![rank..n, 0..n]).iter().any(|&v| v) {
                return Err(
                    "After Gauss elimination, the final num_qubits - rank rows \
                     contain non-zero elements"
                        .to_string(),
                );
            }
        }

        h1_gates.reserve(deficit);
        for &qubit in &perm[0..deficit] {
            h1_gates.push((StandardGate::H, smallvec![], smallvec![Qubit::new(qubit)]));
            cliffh.append_h(qubit);
        }

        if validate {
            let mut stabh_x = Array2::<bool>::from_elem((n, n), false);
            for i in 0..n {
                for q in 0..n {
                    stabh_x[[i, q]] = cliffh.tableau.get_pauli_x(n + i, q);
                }
            }
            if compute_rank_inner(stabh_x.view()) != n {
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
    let mut aug = Array2::<bool>::from_elem((n, 2 * n), false);
    for i in 0..n {
        for q in 0..n {
            aug[[i, q]] = cliff.tableau.get_pauli_x(n + i, q);
            aug[[i, n + q]] = cliff.tableau.get_pauli_z(n + i, q);
        }
    }

    gauss_elimination_with_perm_inner(aug.view_mut(), Some(n), Some(true));
    if compute_rank_after_gauss_elim_inner(aug.slice(s![.., 0..n])) < n {
        return Err("The stabilizer state is not a graph state.".to_string());
    }

    let stabz_update = aug.slice(s![.., n..2 * n]).to_owned();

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

/// Apply the inverse of a Clifford gate to a [`Clifford`] tableau.
fn append_inverse_clifford_gate(
    sim: &mut Clifford,
    gate: StandardGate,
    qubits: &[Qubit],
) -> Result<(), String> {
    match gate {
        StandardGate::H => sim.append_h(qubits[0].index()),
        StandardGate::S => sim.append_sdg(qubits[0].index()),
        StandardGate::Sdg => sim.append_s(qubits[0].index()),
        StandardGate::SX => sim.append_sxdg(qubits[0].index()),
        StandardGate::SXdg => sim.append_sx(qubits[0].index()),
        StandardGate::X => sim.append_x(qubits[0].index()),
        StandardGate::Y => sim.append_y(qubits[0].index()),
        StandardGate::Z => sim.append_z(qubits[0].index()),
        StandardGate::CZ => sim.append_cz(qubits[0].index(), qubits[1].index()),
        StandardGate::CX => sim.append_cx(qubits[0].index(), qubits[1].index()),
        StandardGate::Swap => sim.append_swap(qubits[0].index(), qubits[1].index()),
        other => return Err(format!("Unsupported Clifford gate {other:?} in CZ layer.")),
    }
    Ok(())
}

/// Compute the Pauli layer fixing stabilizer phase signs directly from the four synthesized
/// gate layers `(H2, S1, CZ, H1)` by conjugating `cliff_tableau` with
/// `U^dag = H2 * S1^dag * CZ^dag * H1^dag` using Qiskit's SIMD [`Clifford`] tableau, then
/// solving `A * C = phase_diff` via [`calc_pauli_diff_from_phase`].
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
        append_inverse_clifford_gate(&mut sim, *gate, qubits)?;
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

/// Fallback for custom `cz_synth_func` circuits containing non-standard / nested gates:
/// given two Clifford tableaus whose stabilizer states differ only by a Pauli operator,
/// compute the stabilizer phase differences and delegate to [`calc_pauli_diff_from_phase`].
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

    let mut phase_diff = vec![false; 2 * n];
    let mut acc_x = vec![false; n];
    let mut acc_z = vec![false; n];

    for i in 0..n {
        acc_x.fill(false);
        acc_z.fill(false);
        let mut phase_mod4: u32 = 0;

        for j in 0..n {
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

/// Convert a Python `QuantumCircuit` into a `PyInstruction` and append it to `layered`.
fn append_py_subcircuit(
    layered: &mut CircuitData,
    sub_qc: &Bound<PyAny>,
    qubits: &[Qubit],
) -> PyResult<()> {
    let inst_obj = sub_qc.call_method0("to_instruction")?;
    let op_name: String = inst_obj.getattr("name")?.extract()?;
    let inst = PyInstruction {
        qubits: qubits.len() as u32,
        clbits: 0,
        params: 0,
        op_name,
        ob: inst_obj.into(),
        kind: PyOpKind::Instruction,
    };
    layered.push_packed_operation(inst.into(), None, qubits, &[])?;
    Ok(())
}

/// Build a named `QuantumCircuit` layer from `CliffordGatesVec` and append it to `layered`.
fn append_gates_layer(
    py: Python,
    layered: &mut CircuitData,
    nq: u32,
    gates: CliffordGatesVec,
    name: Option<&str>,
    qubits: &[Qubit],
) -> PyResult<()> {
    let layer_data: PyCircuitData =
        CircuitData::from_standard_gates(nq, gates, Param::Float(0.0))?.into();
    let qc_cls = QUANTUM_CIRCUIT.get_bound(py);
    let kwargs = PyDict::new(py);
    kwargs.set_item("legacy_qubits", true)?;
    if let Some(layer_name) = name {
        kwargs.set_item("name", layer_name)?;
    }
    let sub_qc = qc_cls.call_method("_from_circuit_data", (layer_data,), Some(&kwargs))?;
    append_py_subcircuit(layered, &sub_qc, qubits)
}

/// Try to extract a flat `CliffordGatesVec` from a custom `cz_synth_func` Python `QuantumCircuit`.
/// Returns `None` if the circuit contains non-standard or nested instructions.
fn try_extract_clifford_gates(cz_circ: &Bound<PyAny>) -> Option<CliffordGatesVec> {
    let data_obj = cz_circ.getattr("_data").ok()?;
    let py_data: PyRef<PyCircuitData> = data_obj.extract().ok()?;
    let cd = &py_data.inner;
    let mut gates: CliffordGatesVec = Vec::with_capacity(cd.data().len());
    for inst in cd.data() {
        let std_gate = inst.op.try_standard_gate()?;
        match std_gate {
            StandardGate::H
            | StandardGate::S
            | StandardGate::Sdg
            | StandardGate::SX
            | StandardGate::SXdg
            | StandardGate::X
            | StandardGate::Y
            | StandardGate::Z
            | StandardGate::CZ
            | StandardGate::CX
            | StandardGate::Swap => {
                let qargs: SmallVec<[Qubit; 2]> = cd.get_qargs(inst.qubits).iter().copied().collect();
                gates.push((std_gate, smallvec![], qargs));
            }
            _ => return None,
        }
    }
    Some(gates)
}

/// Synthesize a stabilizer state into its assembled 5-layer `PyCircuitData`
/// (`H2 -> S1 -> CZ -> H1 -> Pauli`), supporting default all-to-all CZ synthesis,
/// LNN Maslov-Roetteler CZ synthesis, or a custom Python `cz_synth_func` callback.
#[pyfunction]
#[pyo3(signature = (tableau, use_lnn_cz=false, cz_func_reverse_qubits=false, validate=false, custom_cz_synth_func=None))]
pub(crate) fn synth_stabilizer_layers(
    py: Python,
    tableau: PyReadonlyArray2<bool>,
    use_lnn_cz: bool,
    cz_func_reverse_qubits: bool,
    validate: bool,
    custom_cz_synth_func: Option<&Bound<PyAny>>,
) -> PyResult<PyCircuitData> {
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
    let nq = n as u32;
    let qubits: Vec<Qubit> = (0..nq).map(Qubit).collect();
    let mut layered = CircuitData::with_capacity(nq, 0, 5, Param::Float(0.0))?;

    if let Some(py_cz_fn) = custom_cz_synth_func {
        let (h2_gates, s1_gates, cz_mat, h1_gates) = if n == 0 {
            (
                Vec::new(),
                Vec::new(),
                Array2::<bool>::from_elem((0, 0), false),
                Vec::new(),
            )
        } else {
            let cliff = Clifford::from_array(arr);
            let cliff0 = if cz_func_reverse_qubits {
                reverse_clifford(&cliff)
            } else {
                cliff
            };
            let (mut h1_gates, cliff1) =
                create_graph_state(&cliff0, validate).map_err(QiskitError::new_err)?;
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
            (h2_gates, s1_gates, captured_mat.unwrap(), h1_gates)
        };

        let cz_circ = py_cz_fn.call1((cz_mat.into_pyarray(py),))?;

        let pauli_gates = if let Some(cz_gates) = try_extract_clifford_gates(&cz_circ) {
            append_gates_layer(py, &mut layered, nq, h2_gates.clone(), Some("H2"), &qubits)?;
            append_gates_layer(py, &mut layered, nq, s1_gates.clone(), Some("S1"), &qubits)?;
            append_py_subcircuit(&mut layered, &cz_circ, &qubits)?;
            append_gates_layer(py, &mut layered, nq, h1_gates.clone(), Some("H1"), &qubits)?;
            calc_pauli_diff_stabilizer_from_layers(
                arr, &h2_gates, &s1_gates, &cz_gates, &h1_gates,
            )
            .map_err(QiskitError::new_err)?
        } else {
            append_gates_layer(py, &mut layered, nq, h2_gates, Some("H2"), &qubits)?;
            append_gates_layer(py, &mut layered, nq, s1_gates, Some("S1"), &qubits)?;
            append_py_subcircuit(&mut layered, &cz_circ, &qubits)?;
            append_gates_layer(py, &mut layered, nq, h1_gates, Some("H1"), &qubits)?;

            let qc_cls = QUANTUM_CIRCUIT.get_bound(py);
            let kwargs = PyDict::new(py);
            kwargs.set_item("legacy_qubits", true)?;
            let py_partial: PyCircuitData = layered.clone().into();
            let partial_qc =
                qc_cls.call_method("_from_circuit_data", (py_partial,), Some(&kwargs))?;
            let target_cliff = CLIFFORD.get_bound(py).call1((partial_qc,))?;
            let target_tab_obj = target_cliff
                .getattr("tableau")?
                .call_method1("astype", (py.import("numpy")?.getattr("bool_")?,))?;
            let target_tab: PyReadonlyArray2<bool> = target_tab_obj.extract()?;
            calc_pauli_diff_stabilizer(arr, target_tab.as_array()).map_err(QiskitError::new_err)?
        };

        append_gates_layer(py, &mut layered, nq, pauli_gates, Some("Pauli"), &qubits)?;
    } else {
        let layers =
            synth_stabilizer_layers_inner(arr, use_lnn_cz, cz_func_reverse_qubits, validate)
                .map_err(QiskitError::new_err)?;
        let nq = layers.num_qubits as u32;
        let cz_name = if use_lnn_cz { None } else { Some("CZ") };
        append_gates_layer(py, &mut layered, nq, layers.h2_gates, Some("H2"), &qubits)?;
        append_gates_layer(py, &mut layered, nq, layers.s1_gates, Some("S1"), &qubits)?;
        append_gates_layer(py, &mut layered, nq, layers.cz_gates, cz_name, &qubits)?;
        append_gates_layer(py, &mut layered, nq, layers.h1_gates, Some("H1"), &qubits)?;
        append_gates_layer(
            py,
            &mut layered,
            nq,
            layers.pauli_gates,
            Some("Pauli"),
            &qubits,
        )?;
    }

    Ok(layered.into())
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
            append_inverse_clifford_gate(&mut sim, *gate, qubits).unwrap();
        }
        for (_gate, _params, qubits) in layers.h1_gates.iter().rev() {
            sim.append_h(qubits[0].index());
        }
        for (gate, _params, qubits) in layers.cz_gates.iter().rev() {
            append_inverse_clifford_gate(&mut sim, *gate, qubits).unwrap();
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

                let (h1_gates, cliff1) = create_graph_state(&cliff, true).unwrap();
                let (h2_gates, cz_gates, s1_gates, cliff2) =
                    decompose_graph_state(&cliff1, true, |sym| Ok(default_cz_synth(sym))).unwrap();

                for i in 0..n {
                    for q in 0..n {
                        assert!(
                            !cliff2.tableau.get_pauli_x(n + i, q),
                            "cliff2 is not Hadamard-free at ({i}, {q})"
                        );
                    }
                }

                let mut target_cliff = Clifford::identity(n);
                apply_gates_to_clifford(&mut target_cliff, &h2_gates);
                apply_gates_to_clifford(&mut target_cliff, &s1_gates);
                apply_gates_to_clifford(&mut target_cliff, &cz_gates);
                apply_gates_to_clifford(&mut target_cliff, &h1_gates);
                let target_arr = clifford_to_array(&target_cliff);

                let pauli_from_tab =
                    calc_pauli_diff_stabilizer(tableau.view(), target_arr.view()).unwrap();
                let pauli_from_layers = calc_pauli_diff_stabilizer_from_layers(
                    tableau.view(),
                    &h2_gates,
                    &s1_gates,
                    &cz_gates,
                    &h1_gates,
                )
                .unwrap();
                let sig = |gs: &CliffordGatesVec| -> Vec<_> {
                    gs.iter().map(|(g, _, q)| (*g, q.clone())).collect()
                };
                assert_eq!(sig(&pauli_from_tab), sig(&pauli_from_layers));
            }
        }
    }
}

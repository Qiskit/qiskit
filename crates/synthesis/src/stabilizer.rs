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

//! Circuit synthesis for stabilizer states into layers.
//!
//! Implements Lemma 8 of S. Bravyi and D. Maslov,
//! *Hadamard-free circuits expose the structure of the Clifford group*,
//! <https://arxiv.org/abs/2003.09412>, decomposing an `n`-qubit stabilizer state
//! into five layers: `H2 -> S1 -> CZ -> H1 -> Pauli`.

use ndarray::{Array2, ArrayView2};
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::{CircuitData, PyCircuitData};
use qiskit_circuit::operations::{Param, StandardGate};
use qiskit_quantum_info::clifford::Clifford;
use smallvec::smallvec;

use crate::QiskitError;
use crate::clifford::utils::CliffordGatesVec;
use crate::linear_phase::cz_depth_lnn::synth_cz_depth_line_mr_inner;

/// Compact bit-packed binary matrix over GF(2) with 64-bit word rows.
struct BitMatrix {
    nrows: usize,
    ncols: usize,
    words_per_row: usize,
    data: Vec<u64>,
}

impl BitMatrix {
    fn new(nrows: usize, ncols: usize) -> Self {
        let words_per_row = ncols.div_ceil(64);
        Self {
            nrows,
            ncols,
            words_per_row,
            data: vec![0u64; nrows * words_per_row],
        }
    }

    #[inline]
    fn get(&self, r: usize, c: usize) -> bool {
        (self.data[r * self.words_per_row + (c >> 6)] >> (c & 63)) & 1 != 0
    }

    #[inline]
    fn set(&mut self, r: usize, c: usize) {
        self.data[r * self.words_per_row + (c >> 6)] |= 1u64 << (c & 63);
    }

    #[inline]
    fn swap_rows(&mut self, r1: usize, r2: usize) {
        if r1 == r2 {
            return;
        }
        let w = self.words_per_row;
        let off1 = r1 * w;
        let off2 = r2 * w;
        for k in 0..w {
            self.data.swap(off1 + k, off2 + k);
        }
    }

    #[inline]
    fn xor_row_into(&mut self, src: usize, dst: usize) {
        debug_assert_ne!(src, dst);
        let w = self.words_per_row;
        let src_off = src * w;
        let dst_off = dst * w;
        for k in 0..w {
            self.data[dst_off + k] ^= self.data[src_off + k];
        }
    }

    /// Gaussian elimination over GF(2) matching `gauss_elimination_with_perm_inner`'s
    /// exact pivot selection order. Returns `(rank, row_permutation)`.
    fn gauss_elimination_with_perm(
        &mut self,
        active_cols: usize,
        full_elim: bool,
    ) -> (usize, Vec<usize>) {
        let m = self.nrows;
        let n = usize::min(self.ncols, active_cols);
        let mut perm: Vec<usize> = (0..m).collect();
        let mut r = 0usize;
        let mut start_col = 0usize;

        while r < m && start_col < n {
            let mut pivot = None;
            'outer: for j in start_col..n {
                for i in r..m {
                    if self.get(i, j) {
                        pivot = Some((i, j));
                        break 'outer;
                    }
                }
            }
            let Some((new_r, new_k)) = pivot else {
                break;
            };
            if new_r != r {
                self.swap_rows(r, new_r);
                perm.swap(r, new_r);
            }
            if full_elim {
                for i in 0..r {
                    if self.get(i, new_k) {
                        self.xor_row_into(r, i);
                    }
                }
            }
            for i in (r + 1)..m {
                if self.get(i, new_k) {
                    self.xor_row_into(r, i);
                }
            }
            r += 1;
            start_col = new_k + 1;
        }
        (r, perm)
    }
}

/// Output of `synth_stabilizer_layers_inner`: the five gate layers
/// `(H2, S1, CZ, H1, Pauli)` for an `n`-qubit stabilizer state.
pub struct StabilizerLayers {
    pub num_qubits: usize,
    pub h2_gates: CliffordGatesVec,
    pub s1_gates: CliffordGatesVec,
    pub cz_gates: CliffordGatesVec,
    pub h1_gates: CliffordGatesVec,
    pub pauli_gates: CliffordGatesVec,
}

/// Core Rust implementation of `synth_stabilizer_layers` (and `synth_stabilizer_depth_lnn`).
///
/// Given a `(2n) x (2n + 1)` Clifford tableau `[D_X | D_Z | p_D; S_X | S_Z | p_S]`,
/// computes the five gate layers `H2`, `S1`, `CZ`, `H1`, `Pauli` such that
/// `(Pauli * H1 * CZ * S1 * H2) |0>^n` has the exact same stabilizer group as the input.
pub fn synth_stabilizer_layers_inner(
    tableau: ArrayView2<bool>,
    use_lnn_cz: bool,
    cz_func_reverse_qubits: bool,
    validate: bool,
) -> Result<StabilizerLayers, String> {
    let nrows = tableau.nrows();
    let ncols = tableau.ncols();
    if nrows % 2 != 0 || ncols != nrows + 1 {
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

    // Step 1: Build bit-packed stabilizer matrix [S_X | S_Z] (optionally reversed)
    // and run Gaussian elimination on the first n columns to find H1 qubits
    // that make S_X full rank (graph state).
    let mut stab = BitMatrix::new(n, 2 * n);
    for i in 0..n {
        let row_idx = n + i;
        for q in 0..n {
            let src_q = if cz_func_reverse_qubits { n - 1 - q } else { q };
            if tableau[[row_idx, src_q]] {
                stab.set(i, q);
            }
            if tableau[[row_idx, n + src_q]] {
                stab.set(i, n + q);
            }
        }
    }

    let (rank, _) = stab.gauss_elimination_with_perm(n, false);
    let mut h1_qubits: Vec<usize> = Vec::new();
    let mut is_h1 = vec![false; n];

    if rank < n {
        let deficit = n - rank;
        // Cmat = stab[rank:n, n:2n]^T has shape (n, deficit)
        let mut cmat = BitMatrix::new(n, deficit);
        for k in 0..deficit {
            for q in 0..n {
                if stab.get(rank + k, n + q) {
                    cmat.set(q, k);
                }
            }
        }
        let (cmat_rank, perm) = cmat.gauss_elimination_with_perm(deficit, false);
        if validate && cmat_rank != deficit {
            return Err("The matrix Cmat after Gauss elimination has wrong rank.".to_string());
        }
        h1_qubits.extend_from_slice(&perm[0..deficit]);
        for &q in &h1_qubits {
            is_h1[q] = true;
        }
    }

    // Step 2: Construct [S_X' | S_Z'] after applying H1 to the original stabilizer rows,
    // then run a single-pass Gauss-Jordan elimination to compute
    // stabz_update = (S_X')^{-1} * S_Z' directly.
    let mut aug = BitMatrix::new(n, 2 * n);
    for i in 0..n {
        let row_idx = n + i;
        for q in 0..n {
            let src_q = if cz_func_reverse_qubits { n - 1 - q } else { q };
            let x_val = tableau[[row_idx, src_q]];
            let z_val = tableau[[row_idx, n + src_q]];
            let (new_x, new_z) = if is_h1[q] {
                (z_val, x_val)
            } else {
                (x_val, z_val)
            };
            if new_x {
                aug.set(i, q);
            }
            if new_z {
                aug.set(i, n + q);
            }
        }
    }

    for j in 0..n {
        let pivot = (j..n).find(|&i| aug.get(i, j));
        let Some(p) = pivot else {
            return Err("The stabilizer state is not a graph state.".to_string());
        };
        aug.swap_rows(j, p);
        for i in 0..n {
            if i != j && aug.get(i, j) {
                aug.xor_row_into(j, i);
            }
        }
    }

    if validate {
        for i in 0..n {
            for j in (i + 1)..n {
                if aug.get(i, n + j) != aug.get(j, n + i) {
                    return Err(
                        "The multiplication of stabx_inv and stab_z is not a symmetric matrix."
                            .to_string(),
                    );
                }
            }
        }
    }

    // Build H2, S1, CZ, H1 gate layers.
    let mut h2_gates: CliffordGatesVec = Vec::with_capacity(n);
    for q in 0..n {
        h2_gates.push((StandardGate::H, smallvec![], smallvec![Qubit::new(q)]));
    }

    let mut s1_qubits: Vec<usize> = Vec::new();
    let mut s1_gates: CliffordGatesVec = Vec::new();
    for i in 0..n {
        if aug.get(i, n + i) {
            s1_qubits.push(i);
            s1_gates.push((StandardGate::S, smallvec![], smallvec![Qubit::new(i)]));
        }
    }

    let cz_gates: CliffordGatesVec = if use_lnn_cz {
        let mut sym = Array2::<bool>::from_elem((n, n), false);
        for i in 0..n {
            for j in 0..n {
                if aug.get(i, n + j) {
                    sym[[i, j]] = true;
                }
            }
        }
        let (_, lnn_gates) = synth_cz_depth_line_mr_inner(sym.view());
        lnn_gates
    } else {
        let mut gates = Vec::new();
        for j in 0..n {
            for i in 0..j {
                if aug.get(i, n + j) {
                    gates.push((
                        StandardGate::CZ,
                        smallvec![],
                        smallvec![Qubit::new(i), Qubit::new(j)],
                    ));
                }
            }
        }
        gates
    };

    let mut h1_final_qubits: Vec<usize> = Vec::with_capacity(h1_qubits.len());
    let mut h1_gates: CliffordGatesVec = Vec::with_capacity(h1_qubits.len());
    for &q in &h1_qubits {
        let target_q = if cz_func_reverse_qubits { n - 1 - q } else { q };
        h1_final_qubits.push(target_q);
        h1_gates.push((StandardGate::H, smallvec![], smallvec![Qubit::new(target_q)]));
    }

    // Step 3: Compute exact stabilizer phase mismatch delta_i = 1[<0| U^dag G_i U |0> == -1]
    // by conjugating the original stabilizer generators G_i with U^dag = H2 * S1^dag * CZ^dag * H1^dag
    // using Qiskit's SIMD FixedBitSet Clifford tableau.
    let mut sim = Clifford::from_array(tableau);
    for &q in &h1_final_qubits {
        sim.append_h(q);
    }
    if use_lnn_cz {
        for (gate, _params, qubits) in cz_gates.iter().rev() {
            match *gate {
                StandardGate::CX => sim.append_cx(qubits[0].index(), qubits[1].index()),
                StandardGate::Z => sim.append_z(qubits[0].index()),
                StandardGate::S => sim.append_sdg(qubits[0].index()),
                StandardGate::Sdg => sim.append_s(qubits[0].index()),
                StandardGate::CZ => sim.append_cz(qubits[0].index(), qubits[1].index()),
                other => return Err(format!("Unsupported gate {other:?} in CZ layer.")),
            }
        }
    } else {
        for (_gate, _params, qubits) in &cz_gates {
            sim.append_cz(qubits[0].index(), qubits[1].index());
        }
    }
    for &i in &s1_qubits {
        sim.append_sdg(i);
    }
    for q in 0..n {
        sim.append_h(q);
    }

    // Step 4: Solve A * C = [0; delta] over GF(2) in O(n^2) using the symplectic identity
    // A^{-1} = Omega * A^T * Omega => C = [D_Z^T * delta; D_X^T * delta].
    let mut delta = vec![false; n];
    for (i, d) in delta.iter_mut().enumerate() {
        *d = sim.tableau.get_pauli_phase(n + i);
    }

    let mut pauli_gates: CliffordGatesVec = Vec::new();
    for k in 0..n {
        let mut destab = false;
        let mut stab_bit = false;
        for (i, &d) in delta.iter().enumerate() {
            if d {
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

    Ok(StabilizerLayers {
        num_qubits: n,
        h2_gates,
        s1_gates,
        cz_gates,
        h1_gates,
        pauli_gates,
    })
}

/// Synthesize a stabilizer state into its five circuit layers `(H2, S1, CZ, H1, Pauli)`.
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

#[pymodule(submodule, module = "qiskit._accelerate.synthesis")]
pub mod stabilizer {
    #[pymodule_export]
    use super::synth_stabilizer_layers;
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

    fn verify_stabilizer_equivalence(tableau: ArrayView2<bool>, layers: &StabilizerLayers) {
        let n = layers.num_qubits;
        // Apply U^dag = H2 * S1^dag * CZ^dag * H1^dag * Pauli^dag to the target stabilizers.
        // Every stabilizer G_i must map to +Z^{v_i} (all X bits zero, phase bit false).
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
        // Also verify forward simulation produces a valid Clifford
        let mut fwd = Clifford::identity(n);
        apply_gates_to_clifford(&mut fwd, &layers.h2_gates);
        apply_gates_to_clifford(&mut fwd, &layers.s1_gates);
        apply_gates_to_clifford(&mut fwd, &layers.cz_gates);
        apply_gates_to_clifford(&mut fwd, &layers.h1_gates);
        apply_gates_to_clifford(&mut fwd, &layers.pauli_gates);
    }

    #[test]
    fn test_synth_stabilizer_layers_default_and_lnn() {
        for n in [0usize, 1, 2, 3, 4, 5, 8, 16, 32] {
            for seed in 0..5u64 {
                let tableau = random_clifford_tableau_inner(n, Some(seed + 100 * n as u64));
                let layers_default =
                    synth_stabilizer_layers_inner(tableau.view(), false, false, true)
                        .expect("default synthesis failed");
                verify_stabilizer_equivalence(tableau.view(), &layers_default);

                let layers_lnn = synth_stabilizer_layers_inner(tableau.view(), true, true, true)
                    .expect("LNN synthesis failed");
                verify_stabilizer_equivalence(tableau.view(), &layers_lnn);
            }
        }
    }
}

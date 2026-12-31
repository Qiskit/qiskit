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

use ndarray::{Array2, ArrayView2, azip, s};
use qiskit_circuit::Qubit;
use qiskit_circuit::operations::{Param, StandardGate};
use qiskit_quantum_info::clifford::Clifford;
use smallvec::{SmallVec, smallvec};

/// A symplectic matrix representation.
///
/// Conceptually, a symplectic matrix is represented by a tableau in which the rows
/// recorrespond to destabilizers and stabilizers, and the columns correspond
/// to the X and Z components:
///
/// ```text
/// [ destab_x | destab_z ]
/// [  stab_x  |  stab_z  ]
/// ```
///
/// Currently this class is internal to the synthesis library.
pub struct SymplecticMatrix {
    /// Number of qubits.
    pub num_qubits: usize,
    /// Matrix with dimensions (2 * num_qubits) x (2 * num_qubits).
    pub smat: Array2<bool>,
}

impl SymplecticMatrix {
    /// Modifies the matrix in-place by appending S-gate
    #[allow(dead_code)]
    pub fn append_s(&mut self, qubit: usize) {
        let (x, mut z) = self
            .smat
            .multi_slice_mut((s![.., qubit], s![.., self.num_qubits + qubit]));
        azip!((z in &mut z, &x in &x) *z ^= x);
    }

    /// Modifies the matrix in-place by prepending S-gate
    pub fn prepend_s(&mut self, qubit: usize) {
        let (x, mut z) = self
            .smat
            .multi_slice_mut((s![self.num_qubits + qubit, ..], s![qubit, ..]));
        azip!((z in &mut z, &x in &x) *z ^= x);
    }

    /// Modifies the matrix in-place by appending H-gate
    #[allow(dead_code)]
    pub fn append_h(&mut self, qubit: usize) {
        let (mut x, mut z) = self
            .smat
            .multi_slice_mut((s![.., qubit], s![.., self.num_qubits + qubit]));
        azip!((x in &mut x, z in &mut z)  (*x, *z) = (*z, *x));
    }

    /// Modifies the matrix in-place by prepending H-gate
    pub fn prepend_h(&mut self, qubit: usize) {
        let (mut x, mut z) = self
            .smat
            .multi_slice_mut((s![qubit, ..], s![self.num_qubits + qubit, ..]));
        azip!((x in &mut x, z in &mut z)  (*x, *z) = (*z, *x));
    }

    /// Modifies the matrix in-place by appending SWAP-gate
    #[allow(dead_code)]
    pub fn append_swap(&mut self, qubit0: usize, qubit1: usize) {
        let (mut x0, mut z0, mut x1, mut z1) = self.smat.multi_slice_mut((
            s![.., qubit0],
            s![.., self.num_qubits + qubit0],
            s![.., qubit1],
            s![.., self.num_qubits + qubit1],
        ));
        azip!((x0 in &mut x0, x1 in &mut x1)  (*x0, *x1) = (*x1, *x0));
        azip!((z0 in &mut z0, z1 in &mut z1)  (*z0, *z1) = (*z1, *z0));
    }

    /// Modifies the matrix in-place by prepending SWAP-gate
    pub fn prepend_swap(&mut self, qubit0: usize, qubit1: usize) {
        let (mut x0, mut z0, mut x1, mut z1) = self.smat.multi_slice_mut((
            s![qubit0, ..],
            s![self.num_qubits + qubit0, ..],
            s![qubit1, ..],
            s![self.num_qubits + qubit1, ..],
        ));
        azip!((x0 in &mut x0, x1 in &mut x1)  (*x0, *x1) = (*x1, *x0));
        azip!((z0 in &mut z0, z1 in &mut z1)  (*z0, *z1) = (*z1, *z0));
    }

    /// Modifies the matrix in-place by appending CX-gate
    #[allow(dead_code)]
    pub fn append_cx(&mut self, qubit0: usize, qubit1: usize) {
        let (x0, mut z0, mut x1, z1) = self.smat.multi_slice_mut((
            s![.., qubit0],
            s![.., self.num_qubits + qubit0],
            s![.., qubit1],
            s![.., self.num_qubits + qubit1],
        ));
        azip!((x1 in &mut x1, &x0 in &x0) *x1 ^= x0);
        azip!((z0 in &mut z0, &z1 in &z1) *z0 ^= z1);
    }

    /// Modifies the matrix in-place by prepending CX-gate
    pub fn prepend_cx(&mut self, qubit0: usize, qubit1: usize) {
        let (x0, mut z0, mut x1, z1) = self.smat.multi_slice_mut((
            s![qubit1, ..],
            s![self.num_qubits + qubit1, ..],
            s![qubit0, ..],
            s![self.num_qubits + qubit0, ..],
        ));
        azip!((x1 in &mut x1, &x0 in &x0) *x1 ^= x0);
        azip!((z0 in &mut z0, &z1 in &z1) *z0 ^= z1);
    }
}

/// A sequence of Clifford gates.
/// Represents the return type of Clifford synthesis algorithms.
pub type CliffordGatesVec = Vec<(StandardGate, SmallVec<[Param; 3]>, SmallVec<[Qubit; 2]>)>;

/// Solve `A * C = phase_diff` over GF(2) in `O(n^2)` time using the symplectic inverse
/// identity `A^{-1} = Omega * A^T * Omega` and return the corresponding Pauli layer.
///
/// Given a `(2n) x (2n + 1)` Clifford tableau `[D_X | D_Z | p_D; S_X | S_Z | p_S]` and
/// a `2n`-bit `phase_diff = [phase_destab; phase_stab]`:
/// - `C[0..n]   = S_Z^T * phase_destab ^ D_Z^T * phase_stab` (Z component)
/// - `C[n..2n]  = S_X^T * phase_destab ^ D_X^T * phase_stab` (X component)
///
/// Works for both stabilizer synthesis (`phase_destab = 0`) and full Clifford synthesis.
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

/// Given a sequence of Clifford gates that correctly implements the symplectic matrix
/// of the target clifford tableau, adds the Pauli gates to also match the phase of
/// the tableau.
pub fn adjust_final_pauli_gates(
    gate_seq: &mut CliffordGatesVec,
    target_tableau: ArrayView2<bool>,
    num_qubits: usize,
) -> Result<(), String> {
    // simulate the clifford circuit that we have constructed
    let simulated_clifford = clifford_from_gate_sequence(gate_seq, num_qubits)?;

    // compute the phase difference
    let target_phase = target_tableau.column(2 * num_qubits);
    let sim_phase = simulated_clifford.tableau.get_phase();

    let delta_phase: Vec<bool> = target_phase
        .iter()
        .zip((0..sim_phase.len()).map(|i| sim_phase[i]))
        .map(|(&a, b)| a ^ b)
        .collect();

    let pauli_gates = calc_pauli_diff_from_phase(target_tableau, &delta_phase)?;
    gate_seq.extend(pauli_gates);

    Ok(())
}

/// Creates a Clifford from a given sequence of Clifford gates.
/// In essence, starts from the identity tableau and modifies it
/// based on the gates in the sequence.
pub fn clifford_from_gate_sequence(
    gate_seq: &CliffordGatesVec,
    num_qubits: usize,
) -> Result<Clifford, String> {
    // create the identity
    let mut clifford = Clifford::identity(num_qubits);

    gate_seq
        .iter()
        .try_for_each(|(gate, _params, qubits)| match *gate {
            StandardGate::S => {
                clifford.append_s(qubits[0].index());
                Ok(())
            }
            StandardGate::Sdg => {
                clifford.append_sdg(qubits[0].0 as usize);
                Ok(())
            }
            StandardGate::SX => {
                clifford.append_sx(qubits[0].0 as usize);
                Ok(())
            }
            StandardGate::SXdg => {
                clifford.append_sxdg(qubits[0].0 as usize);
                Ok(())
            }
            StandardGate::H => {
                clifford.append_h(qubits[0].index());
                Ok(())
            }
            StandardGate::CX => {
                clifford.append_cx(qubits[0].index(), qubits[1].index());
                Ok(())
            }
            StandardGate::Swap => {
                clifford.append_swap(qubits[0].index(), qubits[1].index());
                Ok(())
            }
            _ => Err(format!("Unsupported gate {gate:?}")),
        })?;
    Ok(clifford)
}

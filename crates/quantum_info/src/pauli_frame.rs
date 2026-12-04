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

use crate::clifford::Pauli1q;
use fixedbitset::FixedBitSet;

/// A Clifford operator `C`, stored as the images `C† X_q C` and `C† Z_q C` of the Pauli
/// generators.
///
/// This type gives the same results as [`crate::clifford::Clifford`] for the methods that both
/// types have. Use this type when you evolve many Paulis by a Clifford that changes gate by gate.
/// The evolution of a single-qubit Pauli reads one row. The evolution of a Pauli of weight `w`
/// multiplies at most `2 w` rows.
///
/// Row `q` holds the image of `X_q` and row `num_qubits + q` holds the image of `Z_q`. Each row
/// is the Pauli `i^phase X^x Z^z`. On each qubit, the `X` factor is on the left of the `Z` factor.
/// A row keeps its `x` bits and its `z` bits in two [`FixedBitSet`]s.
#[derive(Clone, Debug)]
pub struct PauliFrame {
    num_qubits: usize,
    /// The bits of each row.
    rows: Vec<Row>,
    /// The power of `i` in each row, modulo 4.
    phase: Vec<u8>,
    /// Scratch buffer for the image row in [`Self::append_ppr`], reused between calls.
    scratch: Row,
    /// Scratch buffer for the anticommuting rows in [`Self::append_ppr`], reused between calls.
    scratch_rows: Vec<usize>,
}

impl PauliFrame {
    /// Creates the frame of the identity Clifford on `num_qubits` qubits.
    pub fn identity(num_qubits: usize) -> Self {
        let mut rows: Vec<Row> = (0..2 * num_qubits).map(|_| Row::new(num_qubits)).collect();
        for q in 0..num_qubits {
            rows[q].x.insert(q);
            rows[num_qubits + q].z.insert(q);
        }
        Self {
            num_qubits,
            rows,
            phase: vec![0; 2 * num_qubits],
            scratch: Row::new(num_qubits),
            scratch_rows: Vec::new(),
        }
    }

    /// Sets the row `target` to `i^extra * target * source`.
    fn multiply_rows(&mut self, target: usize, source: usize, extra: u8) {
        let [target_row, source_row] = self
            .rows
            .get_disjoint_mut([target, source])
            .expect("The target row and the source row are different rows of the frame.");
        let sign = target_row.multiply(source_row);
        self.phase[target] = (self.phase[target] + self.phase[source] + sign + extra) & 3;
    }

    fn swap_rows(&mut self, a: usize, b: usize) {
        // This swaps the bit sets, not their bits.
        self.rows.swap(a, b);
        self.phase.swap(a, b);
    }

    /// Changes the sign of a row.
    #[inline]
    fn negate_row(&mut self, row: usize) {
        self.phase[row] = (self.phase[row] + 2) & 3;
    }

    /// Modifies the frame in-place by appending an S-gate.
    pub fn append_s(&mut self, qubit: usize) {
        self.multiply_rows(qubit, self.num_qubits + qubit, 3);
    }

    /// Modifies the frame in-place by appending an Sdg-gate.
    pub fn append_sdg(&mut self, qubit: usize) {
        self.multiply_rows(qubit, self.num_qubits + qubit, 1);
    }

    /// Modifies the frame in-place by appending an SX-gate.
    pub fn append_sx(&mut self, qubit: usize) {
        self.multiply_rows(self.num_qubits + qubit, qubit, 3);
    }

    /// Modifies the frame in-place by appending an SXdg-gate.
    pub fn append_sxdg(&mut self, qubit: usize) {
        self.multiply_rows(self.num_qubits + qubit, qubit, 1);
    }

    /// Modifies the frame in-place by appending an H-gate.
    pub fn append_h(&mut self, qubit: usize) {
        self.swap_rows(qubit, self.num_qubits + qubit);
    }

    /// Modifies the frame in-place by appending a SWAP-gate.
    pub fn append_swap(&mut self, qubit0: usize, qubit1: usize) {
        self.swap_rows(qubit0, qubit1);
        self.swap_rows(self.num_qubits + qubit0, self.num_qubits + qubit1);
    }

    /// Modifies the frame in-place by appending a CX-gate.
    pub fn append_cx(&mut self, qubit0: usize, qubit1: usize) {
        self.multiply_rows(qubit0, qubit1, 0);
        self.multiply_rows(self.num_qubits + qubit1, self.num_qubits + qubit0, 0);
    }

    /// Modifies the frame in-place by appending a CZ-gate.
    pub fn append_cz(&mut self, qubit0: usize, qubit1: usize) {
        self.multiply_rows(qubit0, self.num_qubits + qubit1, 0);
        self.multiply_rows(qubit1, self.num_qubits + qubit0, 0);
    }

    /// Modifies the frame in-place by appending a CY-gate.
    pub fn append_cy(&mut self, qubit0: usize, qubit1: usize) {
        self.append_sdg(qubit1);
        self.append_cx(qubit0, qubit1);
        self.append_s(qubit1);
    }

    /// Modifies the frame in-place by appending an X-gate.
    pub fn append_x(&mut self, qubit: usize) {
        self.negate_row(self.num_qubits + qubit);
    }

    /// Modifies the frame in-place by appending a Z-gate.
    pub fn append_z(&mut self, qubit: usize) {
        self.negate_row(qubit);
    }

    /// Modifies the frame in-place by appending a Y-gate.
    pub fn append_y(&mut self, qubit: usize) {
        self.append_x(qubit);
        self.append_z(qubit);
    }

    /// Modifies the frame in-place by appending an iSWAP-gate.
    pub fn append_iswap(&mut self, qubit0: usize, qubit1: usize) {
        self.append_s(qubit0);
        self.append_s(qubit1);
        self.append_h(qubit0);
        self.append_cx(qubit0, qubit1);
        self.append_cx(qubit1, qubit0);
        self.append_h(qubit1);
    }

    /// Modifies the frame in-place by appending an ECR-gate.
    pub fn append_ecr(&mut self, qubit0: usize, qubit1: usize) {
        self.append_s(qubit0);
        self.append_sx(qubit1);
        self.append_cx(qubit0, qubit1);
        self.append_x(qubit0);
    }

    /// Modifies the frame in-place by appending a DCX-gate.
    pub fn append_dcx(&mut self, qubit0: usize, qubit1: usize) {
        self.append_cx(qubit0, qubit1);
        self.append_cx(qubit1, qubit0);
    }

    /// Modifies the frame in-place by appending an RZ-gate. The angle of the gate is
    /// `multiple * pi/2`.
    pub fn append_rz(&mut self, qubit: usize, multiple: usize) {
        match multiple % 4 {
            0 => {}
            1 => self.append_s(qubit),
            2 => self.append_z(qubit),
            3 => self.append_sdg(qubit),
            _ => unreachable!("The value is smaller than 4."),
        }
    }

    /// Modifies the frame in-place by appending an RX-gate. The angle of the gate is
    /// `multiple * pi/2`.
    pub fn append_rx(&mut self, qubit: usize, multiple: usize) {
        match multiple % 4 {
            0 => {}
            1 => self.append_sx(qubit),
            2 => self.append_x(qubit),
            3 => self.append_sxdg(qubit),
            _ => unreachable!("The value is smaller than 4."),
        }
    }

    /// Modifies the frame in-place by appending an RY-gate. The angle of the gate is
    /// `multiple * pi/2`.
    pub fn append_ry(&mut self, qubit: usize, multiple: usize) {
        match multiple % 4 {
            0 => {}
            1 => {
                self.append_z(qubit);
                self.append_h(qubit);
            }
            2 => self.append_y(qubit),
            3 => {
                self.append_h(qubit);
                self.append_z(qubit);
            }
            _ => unreachable!("The value is smaller than 4."),
        }
    }

    /// Modifies the frame in-place by appending a Pauli product rotation. The angle of the
    /// rotation is `multiple * pi/2`. The Pauli has the bits `pauli_z[j]` and `pauli_x[j]` on the
    /// qubit `indices[j]`.
    pub fn append_ppr(
        &mut self,
        pauli_z: &[bool],
        pauli_x: &[bool],
        indices: &[u32],
        multiple: usize,
    ) {
        let multiple = multiple % 4;
        if multiple == 0 {
            return;
        }
        // The rotation changes only the generators that anticommute with the Pauli.
        // A generator X_q anticommutes with the Pauli if the Pauli has a Z bit on qubit q.
        // A generator Z_q anticommutes with the Pauli if the Pauli has an X bit on qubit q.
        let mut rows = std::mem::take(&mut self.scratch_rows);
        rows.clear();
        rows.extend(
            pauli_z
                .iter()
                .zip(pauli_x)
                .zip(indices)
                .flat_map(|((&z, &x), &qubit)| {
                    let qubit = qubit as usize;
                    [(z, qubit), (x, self.num_qubits + qubit)]
                })
                .filter_map(|(anticommutes, row)| anticommutes.then_some(row)),
        );
        if multiple == 2 {
            for &row in &rows {
                self.negate_row(row);
            }
            self.scratch_rows = rows;
            return;
        }
        let mut image = std::mem::take(&mut self.scratch);
        let image_phase = self.image_into(pauli_z, pauli_x, indices, &mut image);
        let extra = if multiple == 1 { 3 } else { 1 };
        for &row in &rows {
            let sign = self.rows[row].multiply(&image);
            self.phase[row] = (self.phase[row] + image_phase + sign + extra) & 3;
        }
        self.scratch = image;
        self.scratch_rows = rows;
    }

    /// Returns the image `C† P C` of a Pauli `P` as the bits of one row and the power of `i`.
    /// The Pauli has the bits `pauli_z[j]` and `pauli_x[j]` on the qubit `indices[j]`.
    fn image(&self, pauli_z: &[bool], pauli_x: &[bool], indices: &[u32]) -> (Row, u8) {
        let mut image = Row::new(self.num_qubits);
        let phase = self.image_into(pauli_z, pauli_x, indices, &mut image);
        (image, phase)
    }

    /// Like [`Self::image`], but writes the row into `image` (cleared and resized to one row)
    /// and returns only the power of `i`.
    fn image_into(
        &self,
        pauli_z: &[bool],
        pauli_x: &[bool],
        indices: &[u32],
        image: &mut Row,
    ) -> u8 {
        image.reset(self.num_qubits);
        let mut phase = 0;
        for ((&z, &x), &qubit) in pauli_z.iter().zip(pauli_x).zip(indices) {
            let qubit = qubit as usize;
            if x {
                phase += self.phase[qubit] + image.multiply(&self.rows[qubit]);
            }
            if z {
                let row = self.num_qubits + qubit;
                phase += self.phase[row] + image.multiply(&self.rows[row]);
            }
            if x && z {
                // Y = i X Z.
                phase += 1;
            }
            phase &= 3;
        }
        phase
    }

    /// Evolves a Pauli by the Clifford. The Pauli has the bits `in_z[j]` and `in_x[j]` on the
    /// qubit `indices_in[j]`.
    ///
    /// Returns the evolved Pauli in the sparse ZX format `(sign, z, x, indices)`, without identity
    /// terms and with sorted indices, as [`crate::clifford::Clifford::evolve_pauli`] does. An
    /// identity Pauli evolves to empty vectors.
    pub fn evolve_pauli(
        &self,
        in_z: &[bool],
        in_x: &[bool],
        indices_in: &[u32],
    ) -> (bool, Vec<bool>, Vec<bool>, Vec<u32>) {
        if in_z.iter().zip(in_x).all(|(&z, &x)| !z && !x) {
            return (false, vec![], vec![], vec![]);
        }
        let (image, phase) = self.image(in_z, in_x, indices_in);
        image.to_sparse(phase)
    }

    /// Evolves a single-qubit Pauli on the qubit `qbit` by the Clifford.
    ///
    /// Returns the evolved Pauli in the sparse ZX format `(sign, z, x, indices)`, as
    /// [`crate::clifford::Clifford::evolve_single_qubit_pauli`] does.
    pub fn evolve_single_qubit_pauli(
        &self,
        pauli: Pauli1q,
        qbit: usize,
    ) -> (bool, Vec<bool>, Vec<bool>, Vec<u32>) {
        match pauli {
            Pauli1q::X => self.rows[qbit].to_sparse(self.phase[qbit]),
            Pauli1q::Z => {
                let row = self.num_qubits + qbit;
                self.rows[row].to_sparse(self.phase[row])
            }
            Pauli1q::Y => self.evolve_pauli(&[true], &[true], &[qbit as u32]),
        }
    }
}

/// The `x` bits and the `z` bits of one row of a [`PauliFrame`].
#[derive(Clone, Debug, Default)]
struct Row {
    x: FixedBitSet,
    z: FixedBitSet,
}

impl Row {
    /// Creates a row of `num_qubits` bits with no bit set.
    fn new(num_qubits: usize) -> Self {
        Self {
            x: FixedBitSet::with_capacity(num_qubits),
            z: FixedBitSet::with_capacity(num_qubits),
        }
    }

    /// Clears all bits of the row and makes it `num_qubits` bits long.
    fn reset(&mut self, num_qubits: usize) {
        self.x.clear();
        self.x.grow(num_qubits);
        self.z.clear();
        self.z.grow(num_qubits);
    }

    /// Sets the row to the product `self * other`, and returns the power of `i` that the product
    /// adds, modulo 4.
    #[inline]
    fn multiply(&mut self, other: &Row) -> u8 {
        // Each Z bit of `self` must move to the right of an X bit of `other` on the same qubit.
        // Each such move changes the sign.
        let parity = self.z.intersection_count(&other.x) & 1;
        self.x.symmetric_difference_with(&other.x);
        self.z.symmetric_difference_with(&other.z);
        2 * parity as u8
    }

    /// Converts a Hermitian row to the sparse ZX format `(sign, z, x, indices)`. The indices are
    /// in ascending order.
    fn to_sparse(&self, phase: u8) -> (bool, Vec<bool>, Vec<bool>, Vec<u32>) {
        let num_y = self.x.intersection_count(&self.z) as u32;
        // The row is `i^phase X^x Z^z` and each Y is `i X Z`. Thus the sign is `i^(phase - num_y)`.
        let sign = (phase as u32 + 4 - (num_y & 3)) & 3;
        debug_assert!(sign == 0 || sign == 2, "The row is not Hermitian.");
        // `FixedBitSet::union` does not yield the indices in order, so we iterate over the ones of
        // the union instead.
        let mut support = self.x.clone();
        support.union_with(&self.z);
        let num_terms = support.count_ones(..);
        let mut z = Vec::with_capacity(num_terms);
        let mut x = Vec::with_capacity(num_terms);
        let mut indices = Vec::with_capacity(num_terms);
        for qubit in support.ones() {
            z.push(self.z.contains(qubit));
            x.push(self.x.contains(qubit));
            indices.push(qubit as u32);
        }
        (sign == 2, z, x, indices)
    }
}

#[cfg(test)]
mod tests {
    use super::PauliFrame;
    use crate::clifford::{Clifford, Pauli1q};
    use rand::prelude::*;
    use rand_pcg::Pcg64Mcg;

    /// Returns a random Pauli on `weight` different qubits. The Pauli can have identity terms.
    fn random_pauli(
        rng: &mut Pcg64Mcg,
        num_qubits: usize,
        weight: usize,
    ) -> (Vec<bool>, Vec<bool>, Vec<u32>) {
        let mut indices: Vec<u32> = (0..num_qubits as u32).collect();
        indices.shuffle(rng);
        indices.truncate(weight);
        let (z, x) = (0..weight)
            .map(|_| {
                [(false, false), (true, false), (false, true), (true, true)][rng.random_range(0..4)]
            })
            .unzip();
        (z, x, indices)
    }

    /// Appends the same random Clifford gate to the Clifford and to the frame.
    fn append_random_gate(rng: &mut Pcg64Mcg, clifford: &mut Clifford, frame: &mut PauliFrame) {
        let num_qubits = clifford.num_qubits();
        let q0 = rng.random_range(0..num_qubits);
        let q1 = (q0 + rng.random_range(1..num_qubits.max(2))) % num_qubits;
        let multiple = rng.random_range(0..8);
        let num_kinds = if num_qubits == 1 { 12 } else { 19 };
        match rng.random_range(0..num_kinds) {
            0 => {
                clifford.append_x(q0);
                frame.append_x(q0);
            }
            1 => {
                clifford.append_y(q0);
                frame.append_y(q0);
            }
            2 => {
                clifford.append_z(q0);
                frame.append_z(q0);
            }
            3 => {
                clifford.append_h(q0);
                frame.append_h(q0);
            }
            4 => {
                clifford.append_s(q0);
                frame.append_s(q0);
            }
            5 => {
                clifford.append_sdg(q0);
                frame.append_sdg(q0);
            }
            6 => {
                clifford.append_sx(q0);
                frame.append_sx(q0);
            }
            7 => {
                clifford.append_sxdg(q0);
                frame.append_sxdg(q0);
            }
            8 => {
                clifford.append_rz(q0, multiple);
                frame.append_rz(q0, multiple);
            }
            9 => {
                clifford.append_rx(q0, multiple);
                frame.append_rx(q0, multiple);
            }
            10 => {
                clifford.append_ry(q0, multiple);
                frame.append_ry(q0, multiple);
            }
            11 => {
                let weight = rng.random_range(1..=num_qubits.min(6));
                let (z, x, indices) = random_pauli(rng, num_qubits, weight);
                clifford.append_ppr(&z, &x, &indices, multiple);
                frame.append_ppr(&z, &x, &indices, multiple);
            }
            12 => {
                clifford.append_cx(q0, q1);
                frame.append_cx(q0, q1);
            }
            13 => {
                clifford.append_cz(q0, q1);
                frame.append_cz(q0, q1);
            }
            14 => {
                clifford.append_cy(q0, q1);
                frame.append_cy(q0, q1);
            }
            15 => {
                clifford.append_swap(q0, q1);
                frame.append_swap(q0, q1);
            }
            16 => {
                clifford.append_iswap(q0, q1);
                frame.append_iswap(q0, q1);
            }
            17 => {
                clifford.append_ecr(q0, q1);
                frame.append_ecr(q0, q1);
            }
            18 => {
                clifford.append_dcx(q0, q1);
                frame.append_dcx(q0, q1);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn test_evolve_matches_clifford() {
        for num_qubits in [1, 2, 5, 64, 65, 130] {
            let mut rng = Pcg64Mcg::seed_from_u64(num_qubits as u64);
            let mut clifford = Clifford::identity(num_qubits);
            let mut frame = PauliFrame::identity(num_qubits);
            for _ in 0..30 {
                for _ in 0..10 {
                    append_random_gate(&mut rng, &mut clifford, &mut frame);
                }
                for qubit in [0, num_qubits / 2, num_qubits - 1] {
                    for pauli in [Pauli1q::X, Pauli1q::Y, Pauli1q::Z] {
                        assert_eq!(
                            frame.evolve_single_qubit_pauli(pauli, qubit),
                            clifford.evolve_single_qubit_pauli(pauli, qubit)
                        );
                    }
                }
                let weight = rng.random_range(1..=num_qubits.min(6));
                let (z, x, indices) = random_pauli(&mut rng, num_qubits, weight);
                assert_eq!(
                    frame.evolve_pauli(&z, &x, &indices),
                    clifford.evolve_pauli(&z, &x, &indices)
                );
            }
        }
    }

    #[test]
    fn test_evolve_identity_pauli() {
        let mut clifford = Clifford::identity(3);
        let mut frame = PauliFrame::identity(3);
        clifford.append_h(0);
        frame.append_h(0);
        clifford.append_cx(0, 2);
        frame.append_cx(0, 2);
        let expected: (bool, Vec<bool>, Vec<bool>, Vec<u32>) = (false, vec![], vec![], vec![]);
        // An identity Pauli on two qubits, and the empty Pauli.
        for (z, x, indices) in [
            (vec![false, false], vec![false, false], vec![2, 0]),
            (vec![], vec![], vec![]),
        ] {
            assert_eq!(frame.evolve_pauli(&z, &x, &indices), expected);
            assert_eq!(clifford.evolve_pauli(&z, &x, &indices), expected);
        }
    }
}

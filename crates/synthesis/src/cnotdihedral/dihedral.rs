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

use std::f64::consts::PI;

use fixedbitset::FixedBitSet;
use ndarray::{ArrayView1, ArrayView2};
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::{CircuitData, CircuitDataError};
use qiskit_circuit::operations::{Param, StandardGate};

/// Errors returned when validating or synthesizing a CNOT-dihedral element.
#[derive(Debug, thiserror::Error)]
pub enum CNOTDihedralSynthesisError {
    #[error("Invalid CNOTDihedral element.")]
    InvalidElement,
    #[error(
        "Cannot decompose a CNOT-Dihedral element with more than 2 qubits. \
         use synth_cnotdihedral_full function instead."
    )]
    TooManyQubits,
    #[error("1-qubit element is not CNOT-Dihedral.")]
    InvalidOneQubit,
    #[error("2-qubit element is not CNOT-Dihedral.")]
    InvalidTwoQubit,
    #[error("Linear part is not invertible.")]
    LinearNotInvertible,
    #[error("Could not recover phase polynomial.")]
    PhasePolynomialRecovery,
    #[error(transparent)]
    CircuitData(#[from] CircuitDataError),
}

/// Compute `n choose 2` without intermediate overflow.
#[inline]
fn choose2(n: usize) -> Option<usize> {
    let m = n.saturating_sub(1);
    if n.is_multiple_of(2) {
        (n / 2).checked_mul(m)
    } else {
        n.checked_mul(m / 2)
    }
}

/// Compute `n choose 3` without intermediate overflow.
#[inline]
fn choose3(n: usize) -> Option<usize> {
    let nc2 = choose2(n)?;
    let m = n.saturating_sub(2);
    if nc2.is_multiple_of(3) {
        (nc2 / 3).checked_mul(m)
    } else {
        nc2.checked_mul(m / 3)
    }
}

/// A borrowed view of a CNOT-dihedral element, mirroring the data model of the
/// Python ``qiskit.quantum_info.CNOTDihedral`` class: an affine function given
/// by an invertible binary matrix ``linear`` and a binary vector ``shift``,
/// together with a phase polynomial of degree at most 3 over ``num_qubits``
/// Z_2 variables with coefficients in Z_8.
///
/// The phase polynomial coefficients use the same lexicographically packed
/// layout as the Python ``SpecialPolynomial`` class: ``weight1[i]`` is the
/// coefficient of `x_i`, ``weight2`` stores the coefficients of `x_i x_j` for
/// `i < j`, and ``weight3`` stores those of `x_i x_j x_k` for `i < j < k`.
/// Coefficients are interpreted modulo 8.
#[derive(Clone, Copy, Debug)]
pub struct CNOTDihedralView<'a> {
    pub num_qubits: usize,
    linear: ArrayView2<'a, bool>,
    shift: ArrayView1<'a, bool>,
    weight0: u8,
    weight1: ArrayView1<'a, u8>,
    weight2: ArrayView1<'a, u8>,
    weight3: ArrayView1<'a, u8>,
}

impl<'a> CNOTDihedralView<'a> {
    /// Build a borrowed element view from its components, verifying that all
    /// dimensions are mutually consistent.
    pub fn from_parts(
        linear: ArrayView2<'a, bool>,
        shift: ArrayView1<'a, bool>,
        weight0: u8,
        weight1: ArrayView1<'a, u8>,
        weight2: ArrayView1<'a, u8>,
        weight3: ArrayView1<'a, u8>,
    ) -> Result<Self, CNOTDihedralSynthesisError> {
        let num_qubits = shift.len();
        if num_qubits == 0
            || u32::try_from(num_qubits).is_err()
            || linear.shape() != [num_qubits, num_qubits]
            || weight1.len() != num_qubits
        {
            return Err(CNOTDihedralSynthesisError::InvalidElement);
        }
        let Some(nc2) = choose2(num_qubits) else {
            return Err(CNOTDihedralSynthesisError::InvalidElement);
        };
        let Some(nc3) = choose3(num_qubits) else {
            return Err(CNOTDihedralSynthesisError::InvalidElement);
        };
        if weight2.len() != nc2 || weight3.len() != nc3 {
            return Err(CNOTDihedralSynthesisError::InvalidElement);
        }
        Ok(Self {
            num_qubits,
            linear,
            shift,
            weight0: weight0 & 7,
            weight1,
            weight2,
            weight3,
        })
    }
}

/// Push a phase gate `P(tpow * pi / 4)` onto `circuit`.
#[inline]
fn push_phase(circuit: &mut CircuitData, tpow: u8, qubit: Qubit) -> Result<(), CircuitDataError> {
    circuit.push_standard_gate(
        StandardGate::Phase,
        &[Param::Float(tpow as f64 * PI / 4.0)],
        &[qubit],
    )
}

#[inline]
fn push_prefix_2q(
    circuit: &mut CircuitData,
    tpow0: u8,
    xpow0: bool,
    tpow1: u8,
    xpow1: bool,
) -> Result<(), CircuitDataError> {
    if tpow0 > 0 {
        push_phase(circuit, tpow0, Qubit(0))?;
    }
    if xpow0 {
        circuit.push_standard_gate(StandardGate::X, &[], &[Qubit(0)])?;
    }
    if tpow1 > 0 {
        push_phase(circuit, tpow1, Qubit(1))?;
    }
    if xpow1 {
        circuit.push_standard_gate(StandardGate::X, &[], &[Qubit(1)])?;
    }
    Ok(())
}

/// Decompose a 1-qubit or 2-qubit CNOT-dihedral element into a [`CircuitData`]
/// with an optimal number of CX gates, following the structure theorems of
/// Garion & Cross, `arXiv:2006.12042 <https://arxiv.org/abs/2006.12042>`__.
pub fn synth_cnotdihedral_two_qubits_inner(
    elem: &CNOTDihedralView<'_>,
) -> Result<CircuitData, CNOTDihedralSynthesisError> {
    if elem.num_qubits > 2 {
        return Err(CNOTDihedralSynthesisError::TooManyQubits);
    }

    if elem.num_qubits == 1 {
        if elem.weight0 != 0 || !elem.linear[[0, 0]] {
            return Err(CNOTDihedralSynthesisError::InvalidOneQubit);
        }
        let mut circuit = CircuitData::with_capacity(1, 0, 2, Param::Float(0.0))?;
        let tpow0 = elem.weight1[0] & 7;
        let xpow0 = elem.shift[0];
        if tpow0 > 0 {
            push_phase(&mut circuit, tpow0, Qubit(0))?;
        }
        if xpow0 {
            circuit.push_standard_gate(StandardGate::X, &[], &[Qubit(0)])?;
        }
        if tpow0 == 0 && !xpow0 {
            circuit.push_standard_gate(StandardGate::I, &[], &[Qubit(0)])?;
        }
        return Ok(circuit);
    }

    // The two-qubit case.
    let w2 = elem.weight2[0] & 7;
    if elem.weight0 != 0 || !w2.is_multiple_of(2) {
        return Err(CNOTDihedralSynthesisError::InvalidTwoQubit);
    }
    let w1 = [elem.weight1[0] & 7, elem.weight1[1] & 7];
    let linear = [
        [elem.linear[[0, 0]], elem.linear[[0, 1]]],
        [elem.linear[[1, 0]], elem.linear[[1, 1]]],
    ];
    let shift = [elem.shift[0], elem.shift[1]];

    // The phase-power corrections shared by all cosets whose linear part is
    // not the identity.
    let cx_like_powers = |xpow0: bool, xpow1: bool| -> (u8, u8, u8) {
        if xpow0 == xpow1 {
            let m = ((8 - w2) >> 1) & 3;
            (m, w1[0].wrapping_sub(m) & 7, w1[1].wrapping_sub(m) & 7)
        } else {
            let m = (w2 >> 1) & 3;
            (m, w1[0].wrapping_add(m) & 7, w1[1].wrapping_add(m) & 7)
        }
    };

    let mut circuit = CircuitData::with_capacity(2, 0, 9, Param::Float(0.0))?;

    match linear {
        // CS subgroup
        [[true, false], [false, true]] => {
            let [xpow0, xpow1] = shift;
            let (x0, x1) = (u8::from(xpow0), u8::from(xpow1));
            match (w2, xpow0 == xpow1) {
                // Dihedral class
                (0, _) => {
                    let (tpow0, tpow1) = (w1[0], w1[1]);
                    push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
                    if tpow0 == 0 && tpow1 == 0 && !xpow0 && !xpow1 {
                        circuit.push_standard_gate(StandardGate::I, &[], &[Qubit(0)])?;
                        circuit.push_standard_gate(StandardGate::I, &[], &[Qubit(1)])?;
                    }
                }
                // CS-like class
                (2, true) | (6, false) => {
                    let tpow0 = w1[0].wrapping_sub(2 * x1 + 4 * (x0 & x1)) & 7;
                    let tpow1 = w1[1].wrapping_sub(2 * x0 + 4 * (x0 & x1)) & 7;
                    push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
                    // CS gate is implemented using 2 CX gates
                    push_phase(&mut circuit, 1, Qubit(0))?;
                    push_phase(&mut circuit, 1, Qubit(1))?;
                    circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
                    push_phase(&mut circuit, 7, Qubit(1))?;
                    circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
                }
                // CSdg-like class
                (6, true) | (2, false) => {
                    let tpow0 = w1[0].wrapping_sub(6 * x1 + 4 * (x0 & x1)) & 7;
                    let tpow1 = w1[1].wrapping_sub(6 * x0 + 4 * (x0 & x1)) & 7;
                    push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
                    // CSdg gate is implemented using 2 CX gates
                    push_phase(&mut circuit, 7, Qubit(0))?;
                    push_phase(&mut circuit, 7, Qubit(1))?;
                    circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
                    push_phase(&mut circuit, 1, Qubit(1))?;
                    circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
                }
                // CZ-like class
                (4, _) => {
                    let tpow0 = w1[0].wrapping_sub(4 * x1) & 7;
                    let tpow1 = w1[1].wrapping_sub(4 * x0) & 7;
                    push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
                    circuit.push_standard_gate(StandardGate::CZ, &[], &[Qubit(1), Qubit(0)])?;
                }
                _ => unreachable!("w2 is validated to be even and reduced mod 8"),
            }
        }

        // CX01-like class
        [[true, false], [true, true]] => {
            let xpow0 = shift[0];
            let xpow1 = shift[1] != xpow0;
            let (m, tpow0, tpow1) = cx_like_powers(xpow0, xpow1);
            push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
            if m > 0 {
                push_phase(&mut circuit, m, Qubit(1))?;
            }
        }

        // CX10-like class
        [[true, true], [false, true]] => {
            let xpow1 = shift[1];
            let xpow0 = shift[0] != xpow1;
            let (m, tpow0, tpow1) = cx_like_powers(xpow0, xpow1);
            push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(1), Qubit(0)])?;
            if m > 0 {
                push_phase(&mut circuit, m, Qubit(0))?;
            }
        }

        // CX01*CX10-like class
        [[false, true], [true, true]] => {
            let xpow1 = shift[0];
            let xpow0 = shift[1] != xpow1;
            let (m, tpow0, tpow1) = cx_like_powers(xpow0, xpow1);
            push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(1), Qubit(0)])?;
            if m > 0 {
                push_phase(&mut circuit, m, Qubit(1))?;
            }
        }

        // CX10*CX01-like class
        [[true, true], [true, false]] => {
            let xpow0 = shift[1];
            let xpow1 = shift[0] != xpow0;
            let (m, tpow0, tpow1) = cx_like_powers(xpow0, xpow1);
            push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(1), Qubit(0)])?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
            if m > 0 {
                push_phase(&mut circuit, m, Qubit(0))?;
            }
        }

        // CX01*CX10*CX01-like class
        [[false, true], [true, false]] => {
            let xpow0 = shift[1];
            let xpow1 = shift[0];
            let (m, tpow0, tpow1) = cx_like_powers(xpow0, xpow1);
            push_prefix_2q(&mut circuit, tpow0, xpow0, tpow1, xpow1)?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(1), Qubit(0)])?;
            if m > 0 {
                push_phase(&mut circuit, m, Qubit(1))?;
            }
            circuit.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])?;
        }

        // Non-invertible 2x2 binary matrix
        _ => return Err(CNOTDihedralSynthesisError::InvalidTwoQubit),
    }

    Ok(circuit)
}

#[derive(Clone, Copy)]
enum AffineGate {
    X(Qubit),
    Cx(Qubit, Qubit),
}

/// Decompose a general CNOT-dihedral element into a [`CircuitData`].  The
/// number of CX gates is not necessarily optimal.  This follows the
/// randomized-benchmarking construction of Cross, Magesan, Bishop, Smolin &
/// Gambetta, npj Quantum Inf 2, 16012 (2016).
pub fn synth_cnotdihedral_general_inner(
    elem: &CNOTDihedralView<'_>,
) -> Result<CircuitData, CNOTDihedralSynthesisError> {
    let num_qubits = elem.num_qubits;

    // Reduce the affine part `(linear, shift)` to the identity using X and CX
    // gates, recording the reducing gates to be appended in reverse at the end.
    // Because `X` and `CX` only act on the affine part (leaving the phase
    // polynomial unchanged), and `X` zeroes `shift` before any `CX` is applied,
    // we only need to track `linear` during Gaussian elimination.
    let mut rows: Vec<FixedBitSet> = elem
        .linear
        .rows()
        .into_iter()
        .map(|row| {
            let mut bits = FixedBitSet::with_capacity(num_qubits);
            for (c, &val) in row.iter().enumerate() {
                if val {
                    bits.insert(c);
                }
            }
            bits
        })
        .collect();
    let mut affine_gates = Vec::with_capacity(num_qubits * num_qubits);

    // Apply X for each qubit i where shift[i] == 1.
    for (i, &s) in elem.shift.iter().enumerate() {
        if s {
            affine_gates.push(AffineGate::X(Qubit::new(i)));
        }
    }

    // Gauss-Jordan elimination over GF(2).  If no pivot exists in column `i`
    // among rows `i..num_qubits`, the linear part is singular.
    for i in 0..num_qubits {
        let qi = Qubit::new(i);
        if !rows[i][i] {
            let Some(j) = ((i + 1)..num_qubits).find(|&j| rows[j][i]) else {
                return Err(CNOTDihedralSynthesisError::LinearNotInvertible);
            };
            let qj = Qubit::new(j);
            // Swap rows i and j via 3 CX gates.
            affine_gates.push(AffineGate::Cx(qj, qi));
            affine_gates.push(AffineGate::Cx(qi, qj));
            affine_gates.push(AffineGate::Cx(qj, qi));
            rows.swap(i, j);
        }
        // Zero all other entries in column i.
        let (before, rest) = rows.split_at_mut(i);
        let (pivot, after) = rest.split_first_mut().expect("i is within 0..num_qubits");
        for (j, row) in before.iter_mut().enumerate() {
            if row[i] {
                affine_gates.push(AffineGate::Cx(qi, Qubit::new(j)));
                *row ^= &*pivot;
            }
        }
        for (offset, row) in after.iter_mut().enumerate() {
            if row[i] {
                affine_gates.push(AffineGate::Cx(qi, Qubit::new(i + 1 + offset)));
                *row ^= &*pivot;
            }
        }
    }

    // Validate that the phase polynomial lies in the CNOT-dihedral subgroup:
    // constant term must be 0, weight-2 terms even, weight-3 terms in {0, 4}.
    if elem.weight0 != 0 {
        return Err(CNOTDihedralSynthesisError::PhasePolynomialRecovery);
    }
    let mut num_w3_terms = 0usize;
    for &w in elem.weight3 {
        let w = w & 7;
        if w == 4 {
            num_w3_terms += 1;
        } else if w != 0 {
            return Err(CNOTDihedralSynthesisError::PhasePolynomialRecovery);
        }
    }
    for &w in elem.weight2 {
        if !(w & 7).is_multiple_of(2) {
            return Err(CNOTDihedralSynthesisError::PhasePolynomialRecovery);
        }
    }

    let capacity = 5 * num_w3_terms + num_qubits + affine_gates.len();
    let mut circuit =
        CircuitData::with_capacity(num_qubits as u32, 0, capacity, Param::Float(0.0))?;

    // Accumulate the lower-weight side effects of the emitted phase gadgets in
    // O(1) per gadget. Wrapping u8 arithmetic is exact modulo 8 because 8
    // divides 256.
    let mut new_w1 = vec![0u8; num_qubits];
    let mut new_w2 = vec![0u8; elem.weight2.len()];

    // Emit CX and phase gates to construct all monomials of weight 3.
    // On the identity affine map, `CX(i, k); CX(j, k); P(pi/4, k); CX(i, k); CX(j, k)`
    // restores the identity affine map and adds:
    //   +1 to weight1[i], weight1[j], weight1[k]
    //   +6 (≡ -2 mod 8) to weight2[(i, j)], weight2[(i, k)], weight2[(j, k)]
    //   +4 to weight3[(i, j, k)].
    let mut idx3 = 0usize;
    let mut idx2_i = 0usize;
    for i in 0..num_qubits {
        let qi = Qubit::new(i);
        let mut idx2_j = idx2_i + (num_qubits - 1 - i);
        for j in (i + 1)..num_qubits {
            let qj = Qubit::new(j);
            let idx_ij = idx2_i + (j - i - 1);
            for k in (j + 1)..num_qubits {
                if (elem.weight3[idx3] & 7) != 0 {
                    let qk = Qubit::new(k);
                    let idx_ik = idx2_i + (k - i - 1);
                    let idx_jk = idx2_j + (k - j - 1);
                    new_w1[i] = new_w1[i].wrapping_add(1);
                    new_w1[j] = new_w1[j].wrapping_add(1);
                    new_w1[k] = new_w1[k].wrapping_add(1);
                    new_w2[idx_ij] = new_w2[idx_ij].wrapping_add(6);
                    new_w2[idx_ik] = new_w2[idx_ik].wrapping_add(6);
                    new_w2[idx_jk] = new_w2[idx_jk].wrapping_add(6);

                    circuit.push_standard_gate(StandardGate::CX, &[], &[qi, qk])?;
                    circuit.push_standard_gate(StandardGate::CX, &[], &[qj, qk])?;
                    push_phase(&mut circuit, 1, qk)?;
                    circuit.push_standard_gate(StandardGate::CX, &[], &[qi, qk])?;
                    circuit.push_standard_gate(StandardGate::CX, &[], &[qj, qk])?;
                }
                idx3 += 1;
            }
            idx2_j += num_qubits - 1 - j;
        }
        idx2_i += num_qubits - 1 - i;
    }
    debug_assert_eq!(idx3, elem.weight3.len());

    // Emit CX and phase gates to construct all monomials of weight 2.
    // On the identity affine map, `CX(i, j); P(tpow * pi/4, j); CX(i, j)`
    // restores the identity affine map and adds:
    //   +tpow to weight1[i], weight1[j]
    //   -2*tpow (mod 8) to weight2[(i, j)].
    let mut idx2 = 0usize;
    for i in 0..num_qubits {
        let qi = Qubit::new(i);
        for j in (i + 1)..num_qubits {
            let w2 = elem.weight2[idx2] & 7;
            let diff = new_w2[idx2].wrapping_sub(w2) & 7;
            let tpow = (diff >> 1) & 3;
            if tpow != 0 {
                let qj = Qubit::new(j);
                new_w1[i] = new_w1[i].wrapping_add(tpow);
                new_w1[j] = new_w1[j].wrapping_add(tpow);
                circuit.push_standard_gate(StandardGate::CX, &[], &[qi, qj])?;
                push_phase(&mut circuit, tpow, qj)?;
                circuit.push_standard_gate(StandardGate::CX, &[], &[qi, qj])?;
            }
            idx2 += 1;
        }
    }
    debug_assert_eq!(idx2, elem.weight2.len());

    // Emit phase gates to construct all monomials of weight 1.
    for (i, &w1) in elem.weight1.iter().enumerate() {
        let tpow = (w1 & 7).wrapping_sub(new_w1[i]) & 7;
        if tpow != 0 {
            push_phase(&mut circuit, tpow, Qubit::new(i))?;
        }
    }

    // Compose with the inverse of the reducing affine circuit. Because it
    // consists solely of self-inverse X and CX gates, its inverse is the same
    // gate sequence in reverse order.
    for gate in affine_gates.into_iter().rev() {
        match gate {
            AffineGate::X(q) => circuit.push_standard_gate(StandardGate::X, &[], &[q])?,
            AffineGate::Cx(ctrl, tgt) => {
                circuit.push_standard_gate(StandardGate::CX, &[], &[ctrl, tgt])?
            }
        }
    }

    Ok(circuit)
}

/// Decompose a CNOT-dihedral element into a [`CircuitData`], using the optimal
/// two-qubit decomposition for up to 2 qubits and the general decomposition
/// otherwise.
pub fn synth_cnotdihedral_full_inner(
    elem: &CNOTDihedralView<'_>,
) -> Result<CircuitData, CNOTDihedralSynthesisError> {
    if elem.num_qubits < 3 {
        synth_cnotdihedral_two_qubits_inner(elem)
    } else {
        synth_cnotdihedral_general_inner(elem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, azip, s};

    /// Owned CNOT-dihedral simulator used to verify synthesized circuits in
    /// unit tests, mirroring ``qiskit.quantum_info.operators.dihedral``.
    #[derive(Clone, PartialEq, Eq, Debug)]
    struct CNOTDihedral {
        num_qubits: usize,
        linear: Array2<bool>,
        shift: Array1<bool>,
        weight0: u8,
        weight1: Array1<u8>,
        weight2: Array1<u8>,
        weight3: Array1<u8>,
    }

    impl CNOTDihedral {
        fn identity(num_qubits: usize) -> Self {
            Self {
                num_qubits,
                linear: Array2::from_shape_fn((num_qubits, num_qubits), |(i, j)| i == j),
                shift: Array1::from_elem(num_qubits, false),
                weight0: 0,
                weight1: Array1::zeros(num_qubits),
                weight2: Array1::zeros(choose2(num_qubits).unwrap()),
                weight3: Array1::zeros(choose3(num_qubits).unwrap()),
            }
        }

        fn view(&self) -> CNOTDihedralView<'_> {
            CNOTDihedralView::from_parts(
                self.linear.view(),
                self.shift.view(),
                self.weight0,
                self.weight1.view(),
                self.weight2.view(),
                self.weight3.view(),
            )
            .unwrap()
        }

        fn idx2(&self, i: usize, j: usize) -> usize {
            debug_assert!(i < j && j < self.num_qubits);
            i * self.num_qubits - (i + 1) * i / 2 + (j - i - 1)
        }

        fn idx3(&self, i: usize, j: usize, k: usize) -> usize {
            debug_assert!(i < j && j < k && k < self.num_qubits);
            let n = self.num_qubits;
            let (t1, t2) = (n - i, n - j);
            n * (n - 1) * (n - 2) / 6
                - (t1 - 3) * (t1 - 2) * (t1 - 1) / 6
                - (t2 - 2) * (t2 - 1) / 2
                - (n - k)
        }

        fn append_x(&mut self, i: usize) {
            self.shift[i] ^= true;
        }

        fn append_cx(&mut self, ctrl: usize, tgt: usize) {
            let (ctrl_row, mut tgt_row) = self.linear.multi_slice_mut((s![ctrl, ..], s![tgt, ..]));
            azip!((t in &mut tgt_row, &c in &ctrl_row) *t ^= c);
            let ctrl_shift = self.shift[ctrl];
            self.shift[tgt] ^= ctrl_shift;
        }

        fn append_phase(&mut self, k: u8, i: usize) {
            let k = if self.shift[i] {
                (7 * (k & 7)) & 7
            } else {
                k & 7
            };
            let support: Vec<usize> = (0..self.num_qubits)
                .filter(|&col| self.linear[[i, col]])
                .collect();
            for (na, &a) in support.iter().enumerate() {
                self.weight1[a] = (self.weight1[a] + k) & 7;
                for (nb, &b) in support.iter().enumerate().skip(na + 1) {
                    let idx = self.idx2(a, b);
                    self.weight2[idx] = (self.weight2[idx] + 8 - ((2 * k) & 7)) & 7;
                    for &c in support.iter().skip(nb + 1) {
                        let idx = self.idx3(a, b, c);
                        self.weight3[idx] = (self.weight3[idx] + ((4 * k) & 7)) & 7;
                    }
                }
            }
        }
    }

    /// Replay a synthesized `CircuitData` onto an identity element.
    fn replay(circuit: &CircuitData) -> CNOTDihedral {
        let mut elem = CNOTDihedral::identity(circuit.num_qubits());
        for inst in circuit.data() {
            let gate = inst.op.try_standard_gate().expect("expected standard gate");
            let qubits = circuit.get_qargs(inst.qubits);
            match gate {
                StandardGate::I => (),
                StandardGate::X => elem.append_x(qubits[0].index()),
                StandardGate::CX => elem.append_cx(qubits[0].index(), qubits[1].index()),
                StandardGate::CZ => {
                    let (q0, q1) = (qubits[0].index(), qubits[1].index());
                    elem.append_phase(7, q1);
                    elem.append_phase(7, q0);
                    elem.append_cx(q1, q0);
                    elem.append_phase(2, q0);
                    elem.append_cx(q1, q0);
                    elem.append_phase(7, q1);
                    elem.append_phase(7, q0);
                }
                StandardGate::Phase => {
                    let Param::Float(theta) = inst.params_view()[0] else {
                        panic!("unexpected parameter type");
                    };
                    let tpow = ((theta * 4.0 / PI).round() as i64).rem_euclid(8) as u8;
                    elem.append_phase(tpow, qubits[0].index());
                }
                _ => panic!("unexpected gate {gate:?}"),
            }
        }
        elem
    }

    fn pseudo_random_elem(num_qubits: usize, seed: u64) -> CNOTDihedral {
        let mut elem = CNOTDihedral::identity(num_qubits);
        let mut state = seed
            .wrapping_mul(2862933555777941757)
            .wrapping_add(3037000493);
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % bound
        };
        for _ in 0..(8 * num_qubits) {
            match next(3) {
                0 => elem.append_x(next(num_qubits)),
                1 => elem.append_phase(next(8) as u8, next(num_qubits)),
                _ => {
                    if num_qubits > 1 {
                        let ctrl = next(num_qubits);
                        let mut tgt = next(num_qubits);
                        if tgt == ctrl {
                            tgt = (tgt + 1) % num_qubits;
                        }
                        elem.append_cx(ctrl, tgt);
                    }
                }
            }
        }
        elem
    }

    #[test]
    fn test_exhaustive_one_qubit() {
        for s0 in [false, true] {
            for w1 in 0u8..8 {
                let mut elem = CNOTDihedral::identity(1);
                elem.shift[0] = s0;
                elem.weight1[0] = w1;
                let view = elem.view();
                let circ2q = synth_cnotdihedral_two_qubits_inner(&view).unwrap();
                assert_eq!(replay(&circ2q), elem);
                let circ_gen = synth_cnotdihedral_general_inner(&view).unwrap();
                assert_eq!(replay(&circ_gen), elem);
            }
        }
    }

    #[test]
    fn test_exhaustive_two_qubits() {
        // Exhaustively verify all 6 * 4 * 64 * 4 = 6,144 elements of the
        // 2-qubit CNOT-dihedral group and check CX optimality for each coset.
        // Under Miri, sample each linear coset, shift parity, and weight-2
        // class so the test stays fast while exercising every branch.
        let invertible_2x2 = [
            ([[true, false], [false, true]], None),
            ([[true, false], [true, true]], Some(1)),
            ([[true, true], [false, true]], Some(1)),
            ([[false, true], [true, true]], Some(2)),
            ([[true, true], [true, false]], Some(2)),
            ([[false, true], [true, false]], Some(3)),
        ];
        let s1_values: &[bool] = if cfg!(miri) { &[false] } else { &[false, true] };
        let w10_values: &[u8] = if cfg!(miri) {
            &[0]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        };
        let w11_values: &[u8] = if cfg!(miri) {
            &[3]
        } else {
            &[0, 1, 2, 3, 4, 5, 6, 7]
        };
        let mut count = 0usize;
        for (lin, expected_cx) in invertible_2x2 {
            for s0 in [false, true] {
                for &s1 in s1_values {
                    for &w10 in w10_values {
                        for &w11 in w11_values {
                            for w2 in [0u8, 2, 4, 6] {
                                let mut elem = CNOTDihedral::identity(2);
                                elem.linear[[0, 0]] = lin[0][0];
                                elem.linear[[0, 1]] = lin[0][1];
                                elem.linear[[1, 0]] = lin[1][0];
                                elem.linear[[1, 1]] = lin[1][1];
                                elem.shift[0] = s0;
                                elem.shift[1] = s1;
                                elem.weight1[0] = w10;
                                elem.weight1[1] = w11;
                                elem.weight2[0] = w2;
                                let view = elem.view();

                                let circ2q = synth_cnotdihedral_two_qubits_inner(&view).unwrap();
                                assert_eq!(replay(&circ2q), elem);

                                let cx_count = circ2q
                                    .data()
                                    .iter()
                                    .filter(|inst| {
                                        inst.op.try_standard_gate() == Some(StandardGate::CX)
                                    })
                                    .count();
                                let cz_count = circ2q
                                    .data()
                                    .iter()
                                    .filter(|inst| {
                                        inst.op.try_standard_gate() == Some(StandardGate::CZ)
                                    })
                                    .count();
                                match expected_cx {
                                    Some(expected) => {
                                        assert_eq!(cx_count, expected);
                                        assert_eq!(cz_count, 0);
                                    }
                                    None => match w2 {
                                        0 => {
                                            assert_eq!(cx_count, 0);
                                            assert_eq!(cz_count, 0);
                                        }
                                        4 => {
                                            assert_eq!(cx_count, 0);
                                            assert_eq!(cz_count, 1);
                                        }
                                        2 | 6 => {
                                            assert_eq!(cx_count, 2);
                                            assert_eq!(cz_count, 0);
                                        }
                                        _ => unreachable!(),
                                    },
                                }

                                let circ_gen = synth_cnotdihedral_general_inner(&view).unwrap();
                                assert_eq!(replay(&circ_gen), elem);
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        let expected_count = if cfg!(miri) { 48 } else { 6144 };
        assert_eq!(count, expected_count);
    }

    #[test]
    fn test_general_roundtrip() {
        let (max_qubits, seeds) = if cfg!(miri) { (4, 2) } else { (8, 25) };
        for num_qubits in 1..max_qubits {
            for seed in 0..seeds {
                let elem = pseudo_random_elem(num_qubits, seed);
                let circuit = synth_cnotdihedral_general_inner(&elem.view()).unwrap();
                assert_eq!(replay(&circuit), elem, "n={num_qubits}, seed={seed}");
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn test_general_multi_word_rows() {
        // Exercise multi-word FixedBitSet rows across the 64-qubit word boundary (n = 66).
        let num_qubits = 66;
        let mut elem = CNOTDihedral::identity(num_qubits);
        elem.append_x(0);
        elem.append_x(63);
        elem.append_x(64);
        elem.append_x(65);
        elem.append_cx(0, 65);
        elem.append_cx(65, 64);
        elem.append_cx(64, 1);
        elem.append_cx(63, 0);
        elem.append_phase(3, 65);
        elem.append_phase(5, 0);
        elem.append_cx(1, 63);
        let circuit = synth_cnotdihedral_general_inner(&elem.view()).unwrap();
        assert_eq!(replay(&circuit), elem);
    }

    #[test]
    fn test_full_roundtrip() {
        let (max_qubits, seeds) = if cfg!(miri) { (4, 2) } else { (7, 20) };
        for num_qubits in 1..max_qubits {
            for seed in 0..seeds {
                let elem = pseudo_random_elem(num_qubits, seed);
                let circuit = synth_cnotdihedral_full_inner(&elem.view()).unwrap();
                assert_eq!(replay(&circuit), elem, "n={num_qubits}, seed={seed}");
            }
        }
    }

    #[test]
    fn test_error_cases() {
        // Too many qubits for two-qubit synthesis.
        let elem3 = CNOTDihedral::identity(3);
        assert!(matches!(
            synth_cnotdihedral_two_qubits_inner(&elem3.view()),
            Err(CNOTDihedralSynthesisError::TooManyQubits)
        ));

        // 0-qubit element rejected.
        let empty2 = Array2::<bool>::from_elem((0, 0), false);
        let empty1 = Array1::<bool>::from_elem(0, false);
        let empty_u8 = Array1::<u8>::zeros(0);
        assert!(matches!(
            CNOTDihedralView::from_parts(
                empty2.view(),
                empty1.view(),
                0,
                empty_u8.view(),
                empty_u8.view(),
                empty_u8.view(),
            ),
            Err(CNOTDihedralSynthesisError::InvalidElement)
        ));

        // 1-qubit invalid weight0 and singular linear matrix.
        let mut elem1 = CNOTDihedral::identity(1);
        elem1.weight0 = 1;
        assert!(matches!(
            synth_cnotdihedral_two_qubits_inner(&elem1.view()),
            Err(CNOTDihedralSynthesisError::InvalidOneQubit)
        ));
        elem1.weight0 = 0;
        elem1.linear[[0, 0]] = false;
        assert!(matches!(
            synth_cnotdihedral_two_qubits_inner(&elem1.view()),
            Err(CNOTDihedralSynthesisError::InvalidOneQubit)
        ));

        // 2-qubit invalid weight0, odd weight2, and singular linear matrix.
        let mut elem2 = CNOTDihedral::identity(2);
        elem2.weight0 = 2;
        assert!(matches!(
            synth_cnotdihedral_two_qubits_inner(&elem2.view()),
            Err(CNOTDihedralSynthesisError::InvalidTwoQubit)
        ));
        elem2.weight0 = 0;
        elem2.weight2[0] = 3;
        assert!(matches!(
            synth_cnotdihedral_two_qubits_inner(&elem2.view()),
            Err(CNOTDihedralSynthesisError::InvalidTwoQubit)
        ));
        elem2.weight2[0] = 0;
        elem2.linear[[1, 1]] = false;
        assert!(matches!(
            synth_cnotdihedral_two_qubits_inner(&elem2.view()),
            Err(CNOTDihedralSynthesisError::InvalidTwoQubit)
        ));

        // General synthesis: singular linear part, nonzero weight0, odd weight2, invalid weight3.
        let mut elem3_bad = CNOTDihedral::identity(3);
        elem3_bad.linear[[2, 2]] = false;
        assert!(matches!(
            synth_cnotdihedral_general_inner(&elem3_bad.view()),
            Err(CNOTDihedralSynthesisError::LinearNotInvertible)
        ));
        elem3_bad.linear[[2, 2]] = true;
        elem3_bad.weight0 = 1;
        assert!(matches!(
            synth_cnotdihedral_general_inner(&elem3_bad.view()),
            Err(CNOTDihedralSynthesisError::PhasePolynomialRecovery)
        ));
        elem3_bad.weight0 = 0;
        elem3_bad.weight2[0] = 1;
        assert!(matches!(
            synth_cnotdihedral_general_inner(&elem3_bad.view()),
            Err(CNOTDihedralSynthesisError::PhasePolynomialRecovery)
        ));
        elem3_bad.weight2[0] = 0;
        elem3_bad.weight3[0] = 2;
        assert!(matches!(
            synth_cnotdihedral_general_inner(&elem3_bad.view()),
            Err(CNOTDihedralSynthesisError::PhasePolynomialRecovery)
        ));
    }

    #[test]
    fn test_unreduced_weights_mod8() {
        // Direct Rust callers passing unreduced u8 coefficients must still
        // synthesize identically to their mod-8 reduced equivalents.
        let mut elem = CNOTDihedral::identity(3);
        elem.weight1[0] = 9; // 1 mod 8
        elem.weight2[0] = 10; // 2 mod 8
        elem.weight3[0] = 12; // 4 mod 8
        let mut reduced = CNOTDihedral::identity(3);
        reduced.weight1[0] = 1;
        reduced.weight2[0] = 2;
        reduced.weight3[0] = 4;
        let circuit = synth_cnotdihedral_general_inner(&elem.view()).unwrap();
        assert_eq!(replay(&circuit), reduced);
    }
}

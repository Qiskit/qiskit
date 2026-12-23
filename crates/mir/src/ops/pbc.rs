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

//! This module contains operations that are used in Pauli-Based Computations.

use crate::ops::{GenericMirOp, OpSignature};
use crate::symbol_table::SymbolType;
use std::{f64, fmt};

///  Basic Pauli enum
///
/// TODO: Decide whether we want to use existing from Qiskit or define one
/// specifically for MIR. Currently I'm inclined to create a new enum here,
/// specifically for use in MIR, as we can add some helper functions here that
/// will be needed throughout MIR (e.g., determine commuting/anti-commuting
/// properties, and maybe some conversion functions to/from string). That said,
/// I have not yet looked at the existing implementation pwdin Qiskit to know
/// whether the same could be done with them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "mem_dbg",
    derive(mem_dbg::MemSize, mem_dbg::MemDbg),
    mem_size(flat)
)]
pub enum Pauli {
    I = 0,
    X = 1,
    Z = 2,
    Y = 3,
}

impl Pauli {
    /// The Paulis in index order: `I, X, Z, Y`.
    pub const INDEX_ORDER: [Self; 4] = [Self::I, Self::X, Self::Z, Self::Y];

    /// Create a Pauli from bit 0 (X) and bit 1 (Z) of `v`. Higher bits are ignored.
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x3 {
            0 => Self::I,
            1 => Self::X,
            2 => Self::Z,
            3 => Self::Y,
            _ => unreachable!(),
        }
    }

    pub const fn from_xz(x: bool, z: bool) -> Self {
        match (x, z) {
            (false, false) => Pauli::I,
            (true, false) => Pauli::X,
            (false, true) => Pauli::Z,
            (true, true) => Pauli::Y,
        }
    }
}
impl fmt::Display for Pauli {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::I => f.write_str("I"),
            Self::X => f.write_str("X"),
            Self::Y => f.write_str("Y"),
            Self::Z => f.write_str("Z"),
        }
    }
}

/// New type for PauliStrings.
///
/// This is to be used primarily for operations in MIR. The current
/// implementation is meant to be quick and dirty to add the necessary
/// functionality. This will be optimized in future work (see [Issue
/// 17326](https://github.com/Qiskit/qiskit/issues/17326)).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "mem_dbg", derive(mem_dbg::MemSize, mem_dbg::MemDbg))]
pub struct PauliString(Vec<Pauli>);

impl PauliString {
    pub fn new(paulis: Vec<Pauli>) -> Self {
        PauliString(paulis)
    }

    #[inline]
    pub fn as_slice(&self) -> &[Pauli] {
        // TODO: this method will not survive as-is, but while this `Vec`-backed version of
        // `PauliString` still exists, we need a way to get at the Paulis _somehow_.
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Display for PauliString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let items: Vec<String> = self.0.iter().rev().map(|p| p.to_string()).collect();
        write!(f, "{}", items.join(""))
    }
}

/// A rotation angle in units of `rad / pi`.
///
/// # Storage
///
/// These are internally stored in units of `rad / pi`.  Explicitly, in conjunction with the `exp(-i
/// P angle / 2)` conventions of Pauli rotations, this means, for example:
///
/// * a stored value `1.0` is equivalent (up to phase) of an application of the Pauli.
/// * a stored value `4.0` is a _complete_ Pauli rotation (including phase)
/// * a stored value `0.25` is a T-like rotation.
///
/// The internal storage of [`f64`] makes integer multiples of binary fractions exact, and IEEE-754
/// requires the basic arithmetic operations to produce the float nearest to the "true" mathematical
/// answer.  Together, these mean that the Clifford rotations (and T rotations) are stored exactly,
/// and simple arithmetic on them is exact.  This is not the case with raw radians, which incur
/// round-off error due to the irrational `pi`.
#[derive(Debug, Copy, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "mem_dbg",
    derive(mem_dbg::MemSize, mem_dbg::MemDbg),
    mem_size(flat)
)]
pub struct AngleType(f64);

impl AngleType {
    /// With the Pauli convention, the angle corresponding to an absolute identity rotation.
    pub const FULL_TURN: Self = Self(4.0);
    /// With the Pauli convention, the angle corresponding to an identity-and-phase rotation (i.e.
    /// `-I`).
    pub const HALF_TURN: Self = Self(2.0);
    /// With the Pauli convention, the angle corresponding to (up to phase) an application of a
    /// Pauli (like the `Z` gate).
    pub const PAULI_LIKE: Self = Self(1.0);
    /// With the Pauli convention, the angle corresponding to (up to phase) an application of a
    /// square-root Pauli (like the `S` gate with respect to `Z`).
    pub const S_LIKE: Self = Self(0.5);
    /// With the Pauli convention, the angle corresponding to (up to phase) an application of the
    /// primitive non-Clifford rotation (like the `T` gate with respect to `Z`).
    pub const T_LIKE: Self = Self(0.25);
    pub const ZERO: Self = Self(0.0);

    /// Create a new angle from "native" (`rad / pi`) units.
    pub const fn new(angle: f64) -> Self {
        AngleType(angle)
    }

    /// Create a new angle explicitly from radians.
    ///
    /// Note that this conversion incurs potential round-off limitations due to the inexact
    /// representation of `pi`; you should prefer to work with angles in the "native" units (see
    /// [`new`](Self::new)) if possible.
    pub const fn from_rad(rad: f64) -> Self {
        AngleType(rad * f64::consts::FRAC_1_PI)
    }

    /// Get the angle in native units.
    pub const fn get(&self) -> f64 {
        self.0
    }
    /// Get the angle in radians.
    ///
    /// Note that this incurs potential round-off limitations due to the inexact representation of
    /// `pi`.
    pub const fn as_rad(&self) -> f64 {
        self.0 * f64::consts::PI
    }
}

impl fmt::Display for AngleType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let val = self.0;
        if val.fract() == 0.0 {
            write!(f, "{val:.1}")
        } else {
            write!(f, "{val}")
        }
    }
}

/// An arbitrary-qubit Pauli rotation.
///
/// This uses the convention `exp(-i P angle / 2)`, where `P` is the Pauli string and `angle` is the
/// value (in radians) of [`angle`](Self::angle).
///
/// Acts on a variable number of qids.  Each qid must have a defined bitwidth, and the sum of the
/// widths must equal the length of the Pauli string.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "mem_dbg", derive(mem_dbg::MemSize, mem_dbg::MemDbg))]
pub struct PauliRotation {
    paulis: PauliString,
    angle: AngleType,
}

impl PauliRotation {
    pub fn new(paulis: PauliString, angle: AngleType) -> Self {
        Self { paulis, angle }
    }

    pub fn paulis(&self) -> &PauliString {
        &self.paulis
    }

    pub fn angle(&self) -> AngleType {
        self.angle
    }
}

impl GenericMirOp for PauliRotation {
    fn signature(&self) -> OpSignature {
        OpSignature {
            width: self.paulis.len() as u32,
            args: &[],
            returns: &[],
        }
    }
}

impl fmt::Display for PauliRotation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PauliRotation({}, {})", self.paulis, self.angle)
    }
}

/// Multi-qubit Pauli-product measurement.
///
/// Returns a Boolean indicating whether the parity was `+1` (`false`) or `-1` (`true`).
///
/// Acts on a variable number of qids.  Each qid must have a defined bitwidth, and the sum of the
/// widths must equal the length of the Pauli string.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "mem_dbg", derive(mem_dbg::MemSize, mem_dbg::MemDbg))]
pub struct PauliMeasure {
    paulis: PauliString,
}

impl PauliMeasure {
    pub fn new(paulis: PauliString) -> Self {
        Self { paulis }
    }

    pub fn paulis(&self) -> &PauliString {
        &self.paulis
    }
}

impl GenericMirOp for PauliMeasure {
    fn signature(&self) -> OpSignature {
        OpSignature {
            width: self.paulis.len() as u32,
            args: &[],
            returns: &[SymbolType::Bool],
        }
    }
}

impl fmt::Display for PauliMeasure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PauliMeasure({})", self.paulis)
    }
}

/// Projection of the quantum state onto the `+1` eigenspace of a multi-qubit Pauli string.
///
/// If this operation contains a [`PauliString`] of `P`, then the action of this operation is:
///
/// * the identity if quantum state incident to this operation is stabilized by `P`.
/// * the linear map `M := (I + P) / sqrt(2)` that maps a state `ρ` to `M ρ M`, if there exists a
///   Pauli string `Q` that anticommutes with `P` and stabilizes the quantum state incident to this
///   operation.
/// * **undefined** otherwise.
///
/// Importantly, the quantum state after this operation (when well defined) is stabilized by `P`.
///
/// This operation can be decomposed into a product measurement of `P` ([`PauliMeasure`]) followed
/// by an application of `Q` if the `-1` result is observed.  The chosen value of `Q` does not
/// affect the applied map.
///
/// Alternatively, if the incident state is stabilized by `Q`, then this corresponds to the Clifford
/// rotation around `P.Q`.  (If the incident state is stabilized by `P`, it's the identity.)
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "mem_dbg", derive(mem_dbg::MemSize, mem_dbg::MemDbg))]
pub struct PauliProjection {
    paulis: PauliString,
    // TODO: if needed, we can add a flag to determine whether to project to `+P` or `-P`.
}
impl PauliProjection {
    #[inline]
    pub fn new(paulis: PauliString) -> Self {
        Self { paulis }
    }
    #[inline]
    pub fn paulis(&self) -> &PauliString {
        &self.paulis
    }
    #[inline]
    pub fn paulis_mut(&mut self) -> &mut PauliString {
        &mut self.paulis
    }
}

impl GenericMirOp for PauliProjection {
    fn signature(&self) -> OpSignature {
        OpSignature {
            width: self.paulis.len() as u32,
            args: &[],
            returns: &[],
        }
    }
}

impl fmt::Display for PauliProjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PauliProjection({})", self.paulis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_pauli_rotation() {
        let pauli_rotation = PauliRotation {
            paulis: PauliString(vec![Pauli::I; 8]),
            angle: AngleType(0.5),
        };

        assert_eq!(*pauli_rotation.paulis(), PauliString(vec![Pauli::I; 8]));
        assert_eq!(pauli_rotation.angle(), AngleType(0.5));
    }

    #[test]
    fn create_pauli_measure() {
        let pauli_measure = PauliMeasure::new(PauliString::new(vec![Pauli::I; 8]));

        assert_eq!(*pauli_measure.paulis(), PauliString::new(vec![Pauli::I; 8]));
    }
}

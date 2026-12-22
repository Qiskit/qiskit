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

//! Custom MIR operations for bivariate-bicycle code targets.

use std::fmt;

use qiskit_mir::instruction::InstructionVerificationError;
use qiskit_mir::ops::{GenericMirOp, OpSignature};
use qiskit_mir::prelude::*;

/// Number of logical qubits in a single gross-like module.
pub(super) const MODULE_QUBITS: usize = 12;
/// Number of distinct powers of each shift generator.
pub(super) const SHIFT_ORDER: u8 = 6;

/// The shifts `(x, y)`, as powers of `A_x` and `A_y`, that are native operations of the bicycle
/// architecture: the six basic shifts `x`, `y`, `x^3 y^-1`, `x y^3`, `x^3 y^-2`, `x^2 y^3` and
/// their inverses (Appendix A.2 of arXiv:2506.03094, which gives the same set for both codes).
/// Every other shift is a product of two of these.
const NATIVE_SHIFTS: [(u8, u8); 12] = [
    (1, 0),
    (5, 0),
    (0, 1),
    (0, 5),
    (3, 5),
    (3, 1),
    (1, 3),
    (5, 3),
    (3, 4),
    (3, 2),
    (2, 3),
    (4, 3),
];

/// A shift automorphism `A_x^x * A_y^y` of a single gross-like code module.
///
/// `A_x` and `A_y` are the two 6x6 binary matrices that generate the automorphisms of the
/// code config. The product matrix acts on the low six logical qubits of the module, and its
/// transpose acts on the high six.
/// Only twelve of the 36 shifts are native operations (see [`Self::is_native`]). The others are
/// the product of two native shifts, given by [`Self::decompose`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Automorphism {
    x: u8,
    y: u8,
}

impl Automorphism {
    /// Create the automorphism `A_x^x * A_y^y`.
    pub const fn new(x: u8, y: u8) -> Option<Self> {
        if x < SHIFT_ORDER && y < SHIFT_ORDER {
            Some(Self { x, y })
        } else {
            None
        }
    }

    #[inline]
    pub const fn x(&self) -> u8 {
        self.x
    }

    #[inline]
    pub const fn y(&self) -> u8 {
        self.y
    }

    /// True if this is the identity automorphism.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.x == 0 && self.y == 0
    }

    /// True if this shift is one of the twelve native operations of the bicycle architecture.
    pub const fn is_native(&self) -> bool {
        let mut i = 0;
        while i < NATIVE_SHIFTS.len() {
            if NATIVE_SHIFTS[i].0 == self.x && NATIVE_SHIFTS[i].1 == self.y {
                return true;
            }
            i += 1;
        }
        false
    }

    /// The inverse automorphism.
    pub const fn inverse(&self) -> Self {
        Self {
            x: (SHIFT_ORDER - self.x) % SHIFT_ORDER,
            y: (SHIFT_ORDER - self.y) % SHIFT_ORDER,
        }
    }

    /// Write this shift as a product of two native shifts.
    ///
    /// The identity decomposes to no shifts, and native shifts return `None` since there is
    /// nothing further to lower. The shifts commute, so the order of the two parts does not
    /// matter.
    pub fn decompose(&self) -> Option<Vec<Self>> {
        if self.is_identity() {
            return Some(Vec::new());
        }
        let (x1, y1, x2, y2) = SHIFT_DECOMPOSITIONS[self.index()]?;
        Some(vec![Self { x: x1, y: y1 }, Self { x: x2, y: y2 }])
    }

    /// All 36 shifts, ordered by `x` then `y` (the same order as [`Self::index`]).
    pub fn all() -> impl Iterator<Item = Self> {
        (0..SHIFT_ORDER).flat_map(|x| (0..SHIFT_ORDER).map(move |y| Self { x, y }))
    }

    /// Index of this shift in a table over all 36 shifts, ordered by `x` then `y`.
    pub(super) const fn index(&self) -> usize {
        self.x as usize * SHIFT_ORDER as usize + self.y as usize
    }
}

/// For each shift, indexed by [`Automorphism::index`], the two native shifts `(x1, y1, x2, y2)` it
/// is the product of, or `None` for the identity and native shifts.  The first matching pair in
/// `NATIVE_SHIFTS` order is used.
static SHIFT_DECOMPOSITIONS: [Option<(u8, u8, u8, u8)>; 36] = build_decompositions();

const fn build_decompositions() -> [Option<(u8, u8, u8, u8)>; 36] {
    let mut out = [None; 36];
    let mut x = 0;
    while x < SHIFT_ORDER {
        let mut y = 0;
        while y < SHIFT_ORDER {
            let shift = Automorphism { x, y };
            if !(shift.is_native() || shift.is_identity()) {
                let mut i = 0;
                while i < NATIVE_SHIFTS.len() {
                    let (x1, y1) = NATIVE_SHIFTS[i];
                    let x2 = (x + SHIFT_ORDER - x1) % SHIFT_ORDER;
                    let y2 = (y + SHIFT_ORDER - y1) % SHIFT_ORDER;
                    if (Automorphism { x: x2, y: y2 }).is_native() {
                        out[shift.index()] = Some((x1, y1, x2, y2));
                        break;
                    }
                    i += 1;
                }
            }
            y += 1;
        }
        x += 1;
    }
    out
}

impl MirCustomOp for Automorphism {
    fn namespace(&self) -> &str {
        "bicycle"
    }

    fn name(&self) -> &str {
        "automorphism"
    }

    fn qid_width(&self) -> u32 {
        MODULE_QUBITS as u32
    }

    fn verify(
        &self,
        instruction: &MirInstruction,
        _resources: &ResourceTable,
        _symbols: &SymbolTable,
    ) -> Result<(), InstructionVerificationError> {
        if !instruction.args().is_empty() || !instruction.returns().is_empty() {
            return Err(InstructionVerificationError::OperandCountMismatch {
                expected_args: 0,
                expected_returns: 0,
                found_args: instruction.args().len() as u32,
                found_returns: instruction.returns().len() as u32,
            });
        }
        if self.x >= SHIFT_ORDER || self.y >= SHIFT_ORDER {
            return Err(InstructionVerificationError::InvalidOpParameter {
                reason: format!(
                    "automorphism powers must be less than {SHIFT_ORDER}, got x={}, y={}",
                    self.x, self.y
                ),
            });
        }
        Ok(())
    }

    fn fmt_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(x={}, y={})", self.full_name(), self.x, self.y)
    }
}
impl GenericMirOp for Automorphism {
    fn signature(&self) -> OpSignature {
        OpSignature {
            width: MODULE_QUBITS as u32,
            args: &[],
            returns: &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_rejects_out_of_range_powers() {
        assert!(Automorphism::new(5, 5).is_some());
        assert!(Automorphism::new(6, 0).is_none());
        assert!(Automorphism::new(0, 6).is_none());
    }

    #[test]
    fn all_is_ordered_by_index() {
        assert_eq!(Automorphism::all().count(), 36);
        for (i, op) in Automorphism::all().enumerate() {
            assert_eq!(op.index(), i);
        }
    }

    /// Every shift is the identity, native, or the product of exactly two native shifts.
    #[test]
    fn decompose_into_native_shifts() {
        for op in Automorphism::all() {
            let parts = op.decompose();
            if op.is_identity() {
                assert_eq!(parts, Some(Vec::new()));
            } else if op.is_native() {
                assert!(parts.is_none());
            } else {
                let parts = parts.unwrap();
                assert_eq!(parts.len(), 2);
                assert!(parts.iter().all(Automorphism::is_native));
            }
        }
    }
}

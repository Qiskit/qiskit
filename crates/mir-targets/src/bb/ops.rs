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
use qiskit_mir::ops::pbc::PauliString;
use qiskit_mir::prelude::*;

use super::gf2;
use super::pauli::Pauli;
use super::target::GrossModuleConfig;
use super::{SHIFT_AUTOMORPHISMS_2G, SHIFT_AUTOMORPHISMS_G};

/// Number of logical qubits in a single gross-like module.
const MODULE_QUBITS: usize = 12;
/// Number of distinct powers of each shift generator.
const SHIFT_ORDER: u8 = 6;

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
/// `A_x` and `A_y` are the two 6x6 binary matrices that generate the automorphisms of the given
/// code config. The product matrix acts on the low six logical qubits of the module, and its
/// transpose acts on the high six.
/// Only twelve of the 36 shifts are native operations (see [`Self::is_native`]). The others are
/// lowered to two native shifts by [`MirCustomOp::decompose`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Automorphism {
    config: GrossModuleConfig,
    x: u8,
    y: u8,
}

impl Automorphism {
    /// Create the automorphism for the given code configuration.
    pub const fn new(config: GrossModuleConfig, x: u8, y: u8) -> Option<Self> {
        if x < SHIFT_ORDER && y < SHIFT_ORDER {
            Some(Self { config, x, y })
        } else {
            None
        }
    }

    #[inline]
    pub const fn config(&self) -> GrossModuleConfig {
        self.config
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
    pub fn is_native(&self) -> bool {
        NATIVE_SHIFTS.contains(&(self.x, self.y))
    }

    /// The inverse automorphism.
    pub const fn inverse(&self) -> Self {
        Self {
            config: self.config,
            x: (SHIFT_ORDER - self.x) % SHIFT_ORDER,
            y: (SHIFT_ORDER - self.y) % SHIFT_ORDER,
        }
    }

    /// The binary matrix of this automorphism and its inverse.
    fn matrices(&self) -> [gf2::Mat<6>; 2] {
        let table = match self.config {
            GrossModuleConfig::Gross => &SHIFT_AUTOMORPHISMS_G,
            GrossModuleConfig::TwoGross => &SHIFT_AUTOMORPHISMS_2G,
        };
        table[usize::from(self.x) * usize::from(SHIFT_ORDER) + usize::from(self.y)]
    }

    fn config_name(&self) -> &'static str {
        match self.config {
            GrossModuleConfig::Gross => "gross",
            GrossModuleConfig::TwoGross => "two_gross",
        }
    }
}

impl MirCustomOp for Automorphism {
    fn namespace(&self) -> &str {
        "bicycle"
    }

    fn name(&self) -> &str {
        "automorphism"
    }

    fn verify(
        &self,
        instruction: &MirInstruction,
        resources: &ResourceTable,
        _symbols: &SymbolTable,
    ) -> Result<(), InstructionVerificationError> {
        let mut width = 0;
        for q in instruction.qids().inner() {
            width += resources
                .info(*q)
                .ok_or(InstructionVerificationError::QidNotFound { qid: *q })?
                .width()
                .ok_or(InstructionVerificationError::AbstractQidNotAllowed { qid: *q })?;
        }
        if width != MODULE_QUBITS as u32 {
            return Err(InstructionVerificationError::QidWidthMismatch {
                len1: width,
                len2: MODULE_QUBITS as u32,
            });
        }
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

    /// Returns the Pauli string obtained by conjugating the given pauli with this automorphism, up to phase.
    /// Returns None if the given pauli is not a 12-qubit string.
    fn transform_pauli(&self, pauli: &PauliString) -> Option<PauliString> {
        let (low, high) = pauli.as_slice().split_at_checked(MODULE_QUBITS / 2)?;
        let low = Pauli::<6>::from_singles(low)?;
        let high = Pauli::<6>::from_singles(high)?;
        let [a, a_inv] = self.matrices();
        let low = low.evolve_css(a, a_inv);
        let high = high.evolve_css(a.transpose(), a_inv.transpose());
        let mut out = Vec::with_capacity(MODULE_QUBITS);
        out.extend(low.to_singles());
        out.extend(high.to_singles());
        Some(PauliString::new(out))
    }

    /// Returns `true` iff this automorphism leaves the given Pauli unchanged (up to phase).
    fn commutes_with_pauli(&self, pauli: &PauliString) -> Option<bool> {
        Some(self.transform_pauli(pauli)? == *pauli)
    }

    /// Lowers a non-native shift to two native shifts acting on the same qids.
    ///
    /// The identity decomposes to no instructions, and native shifts return `None` since there is
    /// nothing further to lower.  The shifts commute, so the order of the two parts does not
    /// matter; the first matching pair in `NATIVE_SHIFTS` order is used.
    fn decompose(
        &self,
        instruction: &MirInstruction,
        _resources: &mut ResourceTable,
        _symbols: &mut SymbolTable,
    ) -> Option<Vec<MirInstruction>> {
        if self.is_identity() {
            return Some(Vec::new());
        }
        if self.is_native() {
            return None;
        }
        let instruction_for = |(x, y): (u8, u8)| {
            let op = Automorphism {
                config: self.config,
                x,
                y,
            };
            MirInstruction::new(
                MirOp::CustomOperation(Box::new(op)),
                instruction.qids().clone(),
                SymbolIdList::default(),
                SymbolIdList::default(),
            )
        };
        NATIVE_SHIFTS.iter().find_map(|&(x1, y1)| {
            let rest = (
                (self.x + SHIFT_ORDER - x1) % SHIFT_ORDER,
                (self.y + SHIFT_ORDER - y1) % SHIFT_ORDER,
            );
            NATIVE_SHIFTS
                .contains(&rest)
                .then(|| vec![instruction_for((x1, y1)), instruction_for(rest)])
        })
    }

    fn fmt_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}({}, x={}, y={})",
            self.full_name(),
            self.config_name(),
            self.x,
            self.y
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bb::{BUILTIN_MEASURES, native_measures};

    const CONFIGS: [GrossModuleConfig; 2] = [GrossModuleConfig::Gross, GrossModuleConfig::TwoGross];

    fn to_string(low: Pauli<6>, high: Pauli<6>) -> PauliString {
        PauliString::new(
            low.to_singles()
                .into_iter()
                .chain(high.to_singles())
                .collect(),
        )
    }

    #[test]
    fn new_rejects_out_of_range_powers() {
        for config in CONFIGS {
            assert!(Automorphism::new(config, 5, 5).is_some());
            assert!(Automorphism::new(config, 6, 0).is_none());
            assert!(Automorphism::new(config, 0, 6).is_none());
        }
    }

    fn instruction_for(op: Automorphism, qid: Qid) -> MirInstruction {
        MirInstruction::new(
            MirOp::CustomOperation(Box::new(op)),
            QidList::new(vec![qid]),
            SymbolIdList::default(),
            SymbolIdList::default(),
        )
    }

    fn automorphism_of(instruction: &MirInstruction) -> Automorphism {
        let MirOp::CustomOperation(op) = instruction.op() else {
            panic!("expected a custom operation");
        };
        *op.downcast_ref::<Automorphism>()
            .expect("expected an automorphism")
    }

    /// Every shift is the identity, native, or the product of exactly two native shifts.
    #[test]
    fn decompose_into_native_shifts() {
        let qid = Qid::phys(0);
        let mut resources = ResourceTable::new(QidSpace::Virtual);
        let mut symbols = SymbolTable::default();
        for config in CONFIGS {
            for x in 0..SHIFT_ORDER {
                for y in 0..SHIFT_ORDER {
                    let op = Automorphism::new(config, x, y).unwrap();
                    let instruction = instruction_for(op, qid);
                    let parts = op.decompose(&instruction, &mut resources, &mut symbols);
                    if op.is_identity() {
                        assert_eq!(parts.map(|p| p.len()), Some(0));
                    } else if op.is_native() {
                        assert!(parts.is_none());
                    } else {
                        let parts = parts.unwrap();
                        assert_eq!(parts.len(), 2);
                        let [first, second] = [&parts[0], &parts[1]].map(automorphism_of);
                        for (part, auto) in parts.iter().zip([first, second]) {
                            assert!(auto.is_native());
                            assert_eq!(part.qids(), instruction.qids());
                        }
                        // The parts multiply back to the original matrix.
                        assert_eq!(
                            first.matrices()[0].matmul(second.matrices()[0]),
                            op.matrices()[0]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inverse_is_consistent() {
        for config in CONFIGS {
            for x in 0..SHIFT_ORDER {
                for y in 0..SHIFT_ORDER {
                    let op = Automorphism::new(config, x, y).unwrap();
                    let [a, a_inv] = op.matrices();
                    assert_eq!(a.matmul(a_inv), gf2::Mat::ID);
                    assert_eq!(op.inverse().matrices(), [a_inv, a]);
                }
            }
        }
    }

    /// `transform_pauli` must agree with the existing `native_measures` machinery.
    #[test]
    fn matches_native_measures() {
        for (config, table) in [
            (GrossModuleConfig::Gross, &SHIFT_AUTOMORPHISMS_G),
            (GrossModuleConfig::TwoGross, &SHIFT_AUTOMORPHISMS_2G),
        ] {
            // `native_measures` is ordered automorphism-major, then builtin measure.
            let mut expected = native_measures(table);
            for x in 0..SHIFT_ORDER {
                for y in 0..SHIFT_ORDER {
                    let op = Automorphism::new(config, x, y).unwrap();
                    for [low, high] in BUILTIN_MEASURES {
                        let [want_low, want_high] = expected.next().unwrap();
                        assert_eq!(
                            op.transform_pauli(&to_string(low, high)),
                            Some(to_string(want_low, want_high))
                        );
                    }
                }
            }
            assert!(expected.next().is_none());
        }
    }
}

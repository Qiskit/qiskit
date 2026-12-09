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

use qiskit_mir::instruction::{InstructionVerificationError, MirInstruction};
use qiskit_mir::ops::MirCustomOp;
use qiskit_mir::ops::pbc::PauliString;
use qiskit_mir::qid::ResourceTable;
use qiskit_mir::symbol_table::SymbolTable;

use super::gf2;
use super::pauli::Pauli;
use super::target::GrossModuleConfig;
use super::{SHIFT_AUTOMORPHISMS_2G, SHIFT_AUTOMORPHISMS_G};

/// Number of logical qubits in a single gross-like module.
const MODULE_QUBITS: usize = 12;
/// Number of distinct powers of each shift generator.
const SHIFT_ORDER: u8 = 6;

/// A shift automorphism `A_x^x * A_y^y` of a single gross-like code module.
///
/// `A_x` and `A_y` are the two 6x6 binary matrices that generate the automorphisms of the given
/// code config. The product matrix acts on the low six logical qubits of the module, and its
/// transpose acts on the high six.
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

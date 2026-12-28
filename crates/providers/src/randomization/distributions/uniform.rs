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

//! Distributions drawn uniformly.

use crate::ops::Uniform;
use crate::program::{FunctionError, ProgramFunction};
use crate::randomization::partition::Partition;
use crate::randomization::virtual_type::VirtualType;
use crate::tensor::{DType, Dim, PrngKind, TensorType};

use super::Distribution;

/// Uniform over the Pauli group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniformPauli {
    factorization: Partition<u32>,
}

impl UniformPauli {
    /// Uniform Paulis factorizing as `factorization`.
    ///
    /// Every part has to be one qubit index.
    pub fn new(factorization: Partition<u32>) -> Option<Self> {
        if !factorization.is_singletons() {
            return None;
        }
        Some(UniformPauli { factorization })
    }
}

impl Distribution for UniformPauli {
    fn virtual_type(&self) -> VirtualType {
        VirtualType::Pauli
    }

    fn factorization(&self) -> &Partition<u32> {
        &self.factorization
    }

    fn program_function(
        &self,
        kind: PrngKind,
        leading: &[Dim],
    ) -> Result<ProgramFunction, FunctionError> {
        let draw = Uniform::new(DType::Pauli, vec![self.num_factors()])
            .expect("Pauli has a standard uniform");

        let mut shape = leading.to_vec();
        // The new singleton axis is to broadcast over the factors (i.e. the Pauli string length).
        shape.push(Dim::Fixed(1));
        let mut function = ProgramFunction::new();
        let keys = function.add_parameter(TensorType {
            dtype: DType::Key(kind),
            shape,
        })?;
        let paulis = function.add_op(draw, &[keys])?[0];
        function.add_result(paulis)?;
        Ok(function)
    }
}

/// Haar-random single-qubit unitaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HaarU2 {
    factorization: Partition<u32>,
}

impl HaarU2 {
    /// Haar-random unitaries factorizing as `factorization` says, or `None` if it cannot.
    ///
    /// Every part has to be one qubit index.
    pub fn new(factorization: Partition<u32>) -> Option<Self> {
        if !factorization.is_singletons() {
            return None;
        }
        Some(HaarU2 { factorization })
    }
}

impl Distribution for HaarU2 {
    fn virtual_type(&self) -> VirtualType {
        VirtualType::U2
    }

    fn factorization(&self) -> &Partition<u32> {
        &self.factorization
    }

    fn program_function(
        &self,
        _kind: PrngKind,
        _leading: &[Dim],
    ) -> Result<ProgramFunction, FunctionError> {
        todo!("drawing a Haar-random U2 is not implemented yet")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIND: PrngKind = PrngKind::Philox4x32;

    fn uniform_pauli(num_qubits: u32) -> UniformPauli {
        let factorization = Partition::singletons(0..num_qubits).expect("a range has no repeats");
        UniformPauli::new(factorization).expect("uniform Paulis resolve over singletons")
    }

    #[test]
    fn test_uniform_pauli_signature() {
        let leading = [Dim::Fixed(4), Dim::Bounded { max: 8 }];
        let signature = uniform_pauli(3)
            .program_function(KIND, &leading)
            .unwrap()
            .signature();
        assert_eq!(
            signature.inputs,
            [TensorType {
                dtype: DType::Key(KIND),
                shape: [&leading[..], &[Dim::Fixed(1)]].concat(),
            }]
        );
        assert_eq!(
            signature.outputs,
            [TensorType {
                dtype: DType::Pauli,
                shape: [&leading[..], &[Dim::Fixed(3)]].concat(),
            }]
        );
    }
}

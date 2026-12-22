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

//! Packed storage for an array of Pauli operators.

use super::{BitTensor, TensorError};

/// A dense array of single-qubit Pauli operators, without phase.
///
/// Each element is stored in the symplectic representation as a pair of bits `(x, z)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PauliTensor {
    x: BitTensor,
    z: BitTensor,
}

impl PauliTensor {
    /// Return a tensor of logical shape `shape` over the bits `x` and `z`, each taken in row-major
    /// order.
    ///
    /// Returns [`TensorError::BitCount`] if `x` or `z` does not yield one bit per element of
    /// `shape`.
    pub fn from_bools<X, Z>(x: X, z: Z, shape: &[usize]) -> Result<Self, TensorError>
    where
        X: IntoIterator<Item = bool>,
        X::IntoIter: ExactSizeIterator,
        Z: IntoIterator<Item = bool>,
        Z::IntoIter: ExactSizeIterator,
    {
        Ok(Self {
            x: BitTensor::from_bools(x, shape)?,
            z: BitTensor::from_bools(z, shape)?,
        })
    }

    /// Return the logical shape of this tensor.
    pub fn shape(&self) -> &[usize] {
        self.x.shape()
    }

    /// Return the `x` bits of this tensor.
    pub fn x(&self) -> &BitTensor {
        &self.x
    }

    /// Return the `z` bits of this tensor.
    pub fn z(&self) -> &BitTensor {
        &self.z
    }

    /// Broadcast this tensor to `shape`, right aligning the shapes.
    ///
    /// Returns [`TensorError::ShapeMismatch`] if `shape` cannot be reached.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, TensorError> {
        Ok(Self {
            x: self.x.broadcast_to(shape)?,
            z: self.z.broadcast_to(shape)?,
        })
    }

    /// Return a tensor over the bits `x` and `z`.
    ///
    /// # Panics
    ///
    /// Panics if `x` and `z` have different shapes.
    pub(crate) fn new(x: BitTensor, z: BitTensor) -> Self {
        assert_eq!(x.shape(), z.shape(), "the x and z bits have one shape");
        Self { x, z }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_from_bools_rejects_wrong_count() {
        for (x, z) in [
            (vec![true; 3], vec![true; 2]),
            (vec![true; 2], vec![true; 3]),
        ] {
            assert!(matches!(
                PauliTensor::from_bools(x, z, &[2]).unwrap_err(),
                TensorError::BitCount {
                    expected: 2,
                    actual: 3,
                    ..
                }
            ));
        }
    }

    #[test]
    fn test_broadcast_to() {
        let broadcast = PauliTensor::from_bools([true, false], [true, true], &[2])
            .unwrap()
            .broadcast_to(&[3, 2])
            .unwrap();
        assert_eq!(broadcast.shape(), [3, 2]);
        assert_eq!(broadcast.x().to_bool_vec(), [true, false].repeat(3));
        assert_eq!(broadcast.z().to_bool_vec(), [true, true].repeat(3));
    }

    #[test]
    fn test_broadcast_to_an_unreachable_shape_fails() {
        let tensor = PauliTensor::from_bools([true, false], [false, true], &[2]).unwrap();
        assert!(matches!(
            tensor.broadcast_to(&[3]).unwrap_err(),
            TensorError::ShapeMismatch { lhs, rhs } if lhs == [2] && rhs == [3]
        ));
    }
}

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

    /// Return each element as the two-bit code `(x << 1) | z`, in row-major order.
    ///
    /// The codes are `0` for I, `1` for Z, `2` for X and `3` for Y.
    pub fn to_codes(&self) -> Vec<u8> {
        self.x
            .to_bool_vec()
            .into_iter()
            .zip(self.z.to_bool_vec())
            .map(|(x, z)| ((x as u8) << 1) | z as u8)
            .collect()
    }

    /// Return a tensor of logical shape `shape` over two-bit codes `(x << 1) | z`, taken in
    /// row-major order.
    ///
    /// Returns [`TensorError::BitCount`] if `codes` does not yield one code per element of `shape`.
    pub fn from_codes<I>(codes: I, shape: &[usize]) -> Result<Self, TensorError>
    where
        I: IntoIterator<Item = u8>,
        I::IntoIter: ExactSizeIterator + Clone,
    {
        let codes = codes.into_iter();
        Self::from_bools(
            codes.clone().map(|code| code & 2 != 0),
            codes.map(|code| code & 1 != 0),
            shape,
        )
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

    #[test]
    fn test_the_codes_number_the_paulis_i_z_x_y() {
        let tensor =
            PauliTensor::from_bools([false, false, true, true], [false, true, false, true], &[4])
                .unwrap();
        assert_eq!(tensor.to_codes(), [0, 1, 2, 3]);
    }

    #[test]
    fn test_the_codes_round_trip_through_a_tensor() {
        let codes = [0, 3, 1, 2, 2, 0];
        let tensor = PauliTensor::from_codes(codes, &[2, 3]).unwrap();
        assert_eq!(tensor.shape(), [2, 3]);
        assert_eq!(tensor.to_codes(), codes);
    }

    #[test]
    fn test_from_codes_rejects_wrong_count() {
        assert!(matches!(
            PauliTensor::from_codes([0, 1, 2], &[2, 2]).unwrap_err(),
            TensorError::BitCount {
                expected: 4,
                actual: 3,
                ..
            }
        ));
    }
}

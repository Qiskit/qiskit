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
    /// Returns [`TensorError::ShapeMismatch`] if `shape` cannot be reached that way.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, TensorError> {
        Ok(Self {
            x: self.x.broadcast_to(shape)?,
            z: self.z.broadcast_to(shape)?,
        })
    }
}

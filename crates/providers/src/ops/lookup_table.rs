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

//! The op that reads one entry from a table. The program calculates the coordinate.

use ndarray::{ArrayD, IxDyn};
use thiserror::Error;

use super::{ProgramOp, QISKIT};
use crate::tensor::{
    DType, Dim, Tensor, TensorError, TensorType, broadcast_dims, broadcast_shape, require_static,
};

/// Read one entry from a table. The program calculates the coordinate.
///
/// The op holds the dtype and the static shape of its table. An operand must have them. Operand
/// `0` is the table. Operand `k + 1` gives the index for axis `k`.
///
/// The op addresses the first axes of the table. These axes are the grid of entries. The other
/// axes are one entry. A `[4, 4, 2, 2]` table with two indices has a four-by-four grid of
/// two-by-two entries.
///
/// The indices broadcast against each other and make a batch. The op reads one entry for each
/// element of the batch. A result has the shape `batch ++ `[`Self::entry_shape`]. The op does not
/// need a [`BroadcastTo`](super::BroadcastTo) before it.
///
/// The op divides each index by the length of its axis and keeps the remainder. It does not do a
/// range check. Therefore each read is in the correct range, and a uniform index stays uniform.
/// If the length of the axis is a power of two, the op applies a mask. If it is not, the op does a
/// division.
///
/// One entry is a continuous block, because the op addresses the first axes. Therefore one lookup
/// is one `memcpy`.
///
/// The dtype of the table can be any dtype, but it must not be a key dtype. The shape of the
/// table must be fully static. The dtype of an index must be an integer dtype.
#[derive(Clone, Debug)]
pub struct LookupTable {
    /// The dtype that an operand must have to be the table of this op.
    dtype: DType,
    /// The static shape that an operand must have to be the table of this op.
    ///
    /// The op holds sizes and not a [`TensorType`]. A dimension gives a size or a stride only
    /// when it is static.
    shape: Vec<usize>,
    /// The count of first axes that a coordinate addresses. The op takes one index for each axis.
    indices: usize,
    /// The row-major stride of the table in elements along each addressed axis.
    strides: Vec<usize>,
    /// The count of elements in one entry.
    entry_len: usize,
}

impl LookupTable {
    /// Make a lookup on `table`. The op addresses the first `indices` axes.
    ///
    /// The other axes are one entry, and the op reads all of that entry. A `[4, 4, 2, 2]` table
    /// with two indices gives entries with the shape `[2, 2]`.
    ///
    /// If the table dtype has no strided array of elements, this function returns
    /// [`LookupTableError::UnsupportedTable`]. If `indices` is zero, it returns
    /// [`LookupTableError::NoIndices`]. If `indices` is more than the rank of the table, it
    /// returns [`LookupTableError::IndexedRank`]. If an addressed axis has the size zero, it
    /// returns [`LookupTableError::EmptyAxis`]. An axis that the op does not address can have the
    /// size zero. Then the entry is empty.
    pub fn new(table: TensorType, indices: usize) -> Result<Self, LookupTableError> {
        if matches!(table.dtype, DType::Key(_) | DType::Pauli) {
            return Err(LookupTableError::UnsupportedTable { dtype: table.dtype });
        }
        let shape = require_static(&table.shape)?;
        if indices == 0 {
            return Err(LookupTableError::NoIndices);
        }
        if indices > shape.len() {
            return Err(LookupTableError::IndexedRank {
                indices,
                rank: shape.len(),
            });
        }
        if let Some(axis) = (0..indices).find(|&axis| shape[axis] == 0) {
            return Err(LookupTableError::EmptyAxis { axis });
        }
        // The stride of the last addressed axis is one entry. For each earlier axis, multiply
        // that stride by the lengths of the addressed axes between the two.
        let entry_len: usize = shape[indices..].iter().product();
        let mut strides = vec![entry_len; indices];
        for axis in (0..indices - 1).rev() {
            strides[axis] = strides[axis + 1] * shape[axis + 1];
        }
        Ok(Self {
            dtype: table.dtype,
            shape,
            indices,
            strides,
            entry_len,
        })
    }

    /// Return the dtype that an operand must have to be the table of this op.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Return the static shape that an operand must have to be the table of this op.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the type of the table. It has [`Self::dtype`] and [`Self::shape`], and each axis is
    /// a [`Dim::Fixed`].
    pub fn table_type(&self) -> TensorType {
        TensorType {
            dtype: self.dtype,
            shape: self.shape.iter().copied().map(Dim::Fixed).collect(),
        }
    }

    /// Return the count of indices that this op takes as operands.
    pub fn num_indices(&self) -> usize {
        self.indices
    }

    /// Return the grid of entries. The grid is the addressed first axes.
    ///
    /// The op divides index `k + 1` by `grid_shape()[k]` and keeps the remainder.
    pub fn grid_shape(&self) -> &[usize] {
        &self.shape[..self.indices]
    }

    /// Return the count of entries in the table. It is the product of [`Self::grid_shape`].
    pub fn entries(&self) -> usize {
        self.grid_shape().iter().product()
    }

    /// Return the shape of one entry. It is each axis that the op does not address.
    pub fn entry_shape(&self) -> &[usize] {
        &self.shape[self.indices..]
    }

    /// Copy one entry of `table` for each batch element of `indices`. Put the entries into a
    /// tensor that has the shape `shape`.
    fn gather(
        &self,
        table: &Tensor,
        indices: &[Tensor],
        batch_len: usize,
        shape: &[usize],
    ) -> Tensor {
        macro_rules! gather {
            ($variant:ident, $array:expr) => {{
                // A tensor has the standard layout. Therefore this borrows and does not copy.
                let table = $array.as_standard_layout();
                let flat = table
                    .as_slice()
                    .expect("an array with the standard layout is continuous");
                Tensor::$variant(
                    ArrayD::from_shape_vec(IxDyn(shape), self.collect(flat, indices, batch_len))
                        .expect("the gather gives one entry for each batch element")
                        .into_shared(),
                )
            }};
        }
        debug_assert_eq!(
            batch_len * self.entry_len,
            shape.iter().product::<usize>(),
            "the result has one entry for each batch element"
        );
        match table {
            Tensor::C128(a) => gather!(C128, a),
            Tensor::C64(a) => gather!(C64, a),
            Tensor::F64(a) => gather!(F64, a),
            Tensor::F32(a) => gather!(F32, a),
            Tensor::I64(a) => gather!(I64, a),
            Tensor::I32(a) => gather!(I32, a),
            Tensor::I16(a) => gather!(I16, a),
            Tensor::I8(a) => gather!(I8, a),
            Tensor::U64(a) => gather!(U64, a),
            Tensor::U32(a) => gather!(U32, a),
            Tensor::U16(a) => gather!(U16, a),
            Tensor::U8(a) => gather!(U8, a),
            Tensor::Bit(a) => gather!(Bit, a),
            Tensor::Key(_) | Tensor::Pauli(_) => {
                unreachable!("LookupTable::new refuses a table of this dtype")
            }
        }
    }

    /// Collect one entry of `flat` for each batch element of `indices`. Keep the row-major order
    /// of the result.
    ///
    /// The op divides each index by the length of its axis. Therefore each copy is in the correct
    /// range, and each copy is a `memcpy`.
    fn collect<T: Copy>(&self, flat: &[T], indices: &[Tensor], batch_len: usize) -> Vec<T> {
        let mut data = Vec::with_capacity(batch_len * self.entry_len);
        let mut bases = vec![0_usize; TILE.min(batch_len)];
        for tile in (0..batch_len).step_by(TILE) {
            let bases = &mut bases[..TILE.min(batch_len - tile)];
            if let [index] = indices {
                // One index gives the full offset. Therefore write it directly into the tile.
                write_offsets(bases, index, tile, self.strides[0], self.shape[0]);
            } else {
                bases.fill(0);
                for ((&stride, &size), index) in
                    self.strides.iter().zip(self.grid_shape()).zip(indices)
                {
                    add_offsets(bases, index, tile, stride, size);
                }
            }
            for &base in bases.iter() {
                data.extend_from_slice(&flat[base..base + self.entry_len]);
            }
        }
        data
    }

    /// Divide the operands into the table and the indices.
    ///
    /// # Panics
    ///
    /// This function panics if the count of operands is not the [`ProgramOp::arity`] of this op.
    /// A [`ProgramFunction`](crate::ProgramFunction) prevents this when it adds the op.
    fn split_operands<'a, T>(&self, operands: &'a [T]) -> (&'a T, &'a [T]) {
        operands
            .split_first()
            .filter(|(_, indices)| indices.len() == self.indices)
            .unwrap_or_else(|| {
                panic!(
                    "{} expects {} operand(s), got {}",
                    self.full_name(),
                    self.arity(),
                    operands.len()
                )
            })
    }
}

impl ProgramOp for LookupTable {
    type Error = LookupTableError;

    fn name(&self) -> &str {
        "lookup_table"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn arity(&self) -> usize {
        1 + self.indices
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }

    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        let (table, indices) = self.split_operands(inputs);
        let expected = self.table_type();
        if *table != expected {
            return Err(LookupTableError::WrongTable {
                expected,
                actual: table.clone(),
            });
        }
        let mut shape: Vec<Dim> = Vec::new();
        for (operand, index) in indices.iter().enumerate() {
            check_index_dtype(operand + 1, index.dtype)?;
            shape = broadcast_dims(&shape, &index.shape)?;
        }
        shape.extend(self.entry_shape().iter().copied().map(Dim::Fixed));
        Ok(vec![TensorType {
            dtype: self.dtype,
            shape,
        }])
    }

    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        let (table, indices) = self.split_operands(args);
        // Inference accepted the table when the program added the op. Therefore eval reads the
        // table and does not check it again. The offsets come from the declared strides. Thus a
        // table with a different shape gives reads at the wrong positions. A bound does not
        // refuse it.
        debug_assert_eq!(
            table.tensor_type(),
            self.table_type(),
            "the table operand is not the type inference accepted"
        );

        // The indices broadcast into the batch. Then put each index into the standard layout.
        // Then the gather can read a tile of its elements as a slice.
        let mut batch: Vec<usize> = Vec::new();
        for index in indices {
            batch = broadcast_shape(&batch, index.shape())?;
        }
        let indices = indices
            .iter()
            .map(|index| index.broadcast_to(&batch).map(standard_layout))
            .collect::<Result<Vec<_>, _>>()?;

        let batch_len = batch.iter().product();
        let mut shape = batch;
        shape.extend(self.entry_shape());
        Ok(vec![self.gather(table, &indices, batch_len, &shape)])
    }
}

/// Make sure that the op can read the dtype of an index operand as an offset.
///
/// Only inference calls this function. Eval reads an index and does not check it again. If a
/// wrong dtype comes to [`offsets`], that function panics.
fn check_index_dtype(operand: usize, dtype: DType) -> Result<(), LookupTableError> {
    // This condition gives the names of the integer dtypes. It does not exclude the other
    // dtypes. Therefore it refuses a new dtype here, and that dtype does not come to `offsets`.
    if !matches!(
        dtype,
        DType::Bit
            | DType::U8
            | DType::U16
            | DType::U32
            | DType::U64
            | DType::I8
            | DType::I16
            | DType::I32
            | DType::I64
    ) {
        return Err(LookupTableError::IndexDType { operand, dtype });
    }
    Ok(())
}

/// Return `index` in the standard layout. Then a tile of its elements is a slice.
///
/// Usually a tensor is already in the standard layout. Then this function shares it and does not
/// copy it.
fn standard_layout(index: Tensor) -> Tensor {
    macro_rules! standard {
        ($variant:ident, $array:expr) => {
            (!$array.is_standard_layout())
                .then(|| Tensor::$variant($array.as_standard_layout().into_owned().into_shared()))
        };
    }
    let copy = match &index {
        Tensor::C128(a) => standard!(C128, a),
        Tensor::C64(a) => standard!(C64, a),
        Tensor::F64(a) => standard!(F64, a),
        Tensor::F32(a) => standard!(F32, a),
        Tensor::I64(a) => standard!(I64, a),
        Tensor::I32(a) => standard!(I32, a),
        Tensor::I16(a) => standard!(I16, a),
        Tensor::I8(a) => standard!(I8, a),
        Tensor::U64(a) => standard!(U64, a),
        Tensor::U32(a) => standard!(U32, a),
        Tensor::U16(a) => standard!(U16, a),
        Tensor::U8(a) => standard!(U8, a),
        Tensor::Bit(a) => standard!(Bit, a),
        // Neither dtype has a strided array. Also, inference refuses both as an index.
        Tensor::Key(_) | Tensor::Pauli(_) => None,
    };
    copy.unwrap_or(index)
}

/// The count of offsets that the op calculates before it reads them again.
///
/// This count is small. Therefore a tile stays in the cache. Thus a large batch does not use more
/// memory traffic than its entries.
const TILE: usize = 1024;

/// Write `index.rem_euclid(size) * stride` into each slot of `slots`. Read `index` from `tile`.
///
/// If one index addresses the table alone, that index gives the full offset.
fn write_offsets(slots: &mut [usize], index: &Tensor, tile: usize, stride: usize, size: usize) {
    offsets::<false>(slots, index, tile, stride, size)
}

/// Add `index.rem_euclid(size) * stride` to each slot of `slots`. Read `index` from `tile`.
///
/// If there are more indices, each index gives one part of the offset. Then `slots` holds the
/// parts from the other indices.
fn add_offsets(slots: &mut [usize], index: &Tensor, tile: usize, stride: usize, size: usize) {
    offsets::<true>(slots, index, tile, stride, size)
}

/// Put this tile of `index` into `slots`. If `ADD` is true, add to the value in the slot. If it
/// is false, replace that value.
///
/// `size` is the length of the axis that `index` addresses. Therefore a divided index is always a
/// position on that axis. `stride` is the stride of that axis in table elements. `ADD` is a
/// constant. Therefore the loop in the compiled function has no test of it.
///
/// # Panics
///
/// This function panics if the dtype of `index` is not an integer dtype.
/// [`check_index_dtype`] prevents this when the program adds the op. This panic is the last
/// guard during eval.
fn offsets<const ADD: bool>(
    slots: &mut [usize],
    index: &Tensor,
    tile: usize,
    stride: usize,
    size: usize,
) {
    /// Put the indices of this tile into `slots`. Apply `wrap` to each index.
    macro_rules! fold {
        ($array:expr, $wrap:expr) => {{
            let flat = $array
                .as_slice()
                .expect("an index is laid out in standard layout before it is read");
            let wrap = $wrap;
            for (slot, &value) in slots.iter_mut().zip(&flat[tile..]) {
                let offset = wrap(value) * stride;
                *slot = if ADD { *slot + offset } else { offset };
            }
        }};
    }
    /// Divide an unsigned index. An unsigned index is never less than zero. Therefore `%` gives
    /// the Euclidean remainder.
    ///
    /// Both values become `u64`. Therefore a size that is larger than the dtype of the index
    /// keeps its value. A smaller type would remove a position that the axis has.
    macro_rules! unsigned {
        ($array:expr, $t:ty) => {{
            // Usually the size is a power of two. Then a mask does the work of a division.
            if let Some(mask) = power_of_two_mask(size) {
                let mask = mask as u64;
                fold!($array, |value: $t| (u64::from(value) & mask) as usize)
            } else {
                let size = size as u64;
                fold!($array, |value: $t| (u64::from(value) % size) as usize)
            }
        }};
    }
    /// Divide a signed index. Here `%` keeps the sign of a negative index.
    ///
    /// A mask on a two's complement value gives the Euclidean remainder. Therefore the
    /// power-of-two condition does not need more work for the sign.
    macro_rules! signed {
        ($array:expr, $t:ty) => {{
            if let Some(mask) = power_of_two_mask(size) {
                let mask = mask as i64;
                fold!($array, |value: $t| (i64::from(value) & mask) as usize)
            } else {
                let size = size as i64;
                fold!($array, |value: $t| i64::from(value).rem_euclid(size)
                    as usize)
            }
        }};
    }
    match index {
        Tensor::Bit(a) | Tensor::U8(a) => unsigned!(a, u8),
        Tensor::U16(a) => unsigned!(a, u16),
        Tensor::U32(a) => unsigned!(a, u32),
        Tensor::U64(a) => unsigned!(a, u64),
        Tensor::I8(a) => signed!(a, i8),
        Tensor::I16(a) => signed!(a, i16),
        Tensor::I32(a) => signed!(a, i32),
        Tensor::I64(a) => signed!(a, i64),
        Tensor::F32(_)
        | Tensor::F64(_)
        | Tensor::C64(_)
        | Tensor::C128(_)
        | Tensor::Key(_)
        | Tensor::Pauli(_) => {
            panic!("type inference refuses an index that is not an integer, thus none comes here")
        }
    }
}

/// Return the mask that replaces a division by `divisor`, if `divisor` is a power of two.
fn power_of_two_mask(divisor: usize) -> Option<usize> {
    divisor.is_power_of_two().then(|| divisor - 1)
}

/// The errors that [`LookupTable`] returns.
#[derive(Debug, Error)]
pub enum LookupTableError {
    /// The lookup addresses no axis. Therefore it reads nothing.
    #[error("a lookup with no index has no entry to address")]
    NoIndices,

    /// The lookup addresses more axes than the table has.
    #[error("{indices} indices address more axes than a table of rank {rank} has")]
    IndexedRank { indices: usize, rank: usize },

    /// An addressed axis is empty. Therefore it has no entry to read.
    #[error("table axis {axis} is empty so it holds no entry to address")]
    EmptyAxis { axis: usize },

    /// The table dtype has no strided array of elements, thus the op cannot copy an entry from it.
    #[error("a table of dtype {dtype} cannot be read; it holds no entry to copy")]
    UnsupportedTable { dtype: DType },

    /// The table operand does not have the type that this op declares.
    ///
    /// Inference reports this error. Eval does not check it, because the program infers the types
    /// when it adds the op.
    #[error("table operand: expected {expected}, got {actual}")]
    WrongTable {
        expected: TensorType,
        actual: TensorType,
    },

    /// An index operand does not have an integer dtype.
    #[error("operand {operand}: an index of dtype {dtype} cannot address a table; cast it first")]
    IndexDType { operand: usize, dtype: DType },

    /// A tensor operation failed, or the indices do not broadcast, or the shape is not static.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::tensor::PrngKind;
    use ndarray::arr2;

    fn ty(dtype: DType, shape: &[usize]) -> TensorType {
        TensorType {
            dtype,
            shape: shape.iter().copied().map(Dim::Fixed).collect(),
        }
    }

    fn tensor(shape: &[usize], data: Vec<i64>) -> Tensor {
        Tensor::I64(
            ArrayD::from_shape_vec(IxDyn(shape), data)
                .unwrap()
                .into_shared(),
        )
    }

    fn u8_tensor(shape: &[usize], data: Vec<u8>) -> Tensor {
        Tensor::U8(
            ArrayD::from_shape_vec(IxDyn(shape), data)
                .unwrap()
                .into_shared(),
        )
    }

    fn offsets(shape: &[usize]) -> Tensor {
        let len: usize = shape.iter().product();
        tensor(shape, (0..len as i64).collect())
    }

    fn scalar(index: i64) -> Tensor {
        tensor(&[], vec![index])
    }

    fn elements(tensor: &Tensor) -> Vec<i64> {
        let Tensor::I64(array) = tensor else {
            panic!("expected an I64 tensor, got {}", tensor.dtype())
        };
        array.iter().copied().collect()
    }

    #[test]
    fn test_name_and_arity() {
        let op = LookupTable::new(ty(DType::F64, &[16, 4]), 1).unwrap();
        assert_eq!(op.full_name(), "qiskit.lookup_table");
        assert!(op.has_builtin_eval());
        assert_eq!(op.arity(), 2);
        assert_eq!(
            LookupTable::new(ty(DType::F64, &[4, 4, 2, 2]), 2)
                .unwrap()
                .arity(),
            3
        );
    }

    #[test]
    fn test_new_describes_the_grid_and_the_entries() {
        let op = LookupTable::new(ty(DType::F64, &[16, 2, 2]), 1).unwrap();
        assert_eq!(op.dtype(), DType::F64);
        assert_eq!(op.shape(), [16, 2, 2]);
        assert_eq!(op.table_type(), ty(DType::F64, &[16, 2, 2]));
        assert_eq!(op.num_indices(), 1);
        assert_eq!(op.grid_shape(), [16]);
        assert_eq!(op.entries(), 16);
        assert_eq!(op.entry_shape(), [2, 2]);

        let op = LookupTable::new(ty(DType::F64, &[16, 2, 2]), 2).unwrap();
        assert_eq!(op.num_indices(), 2);
        assert_eq!(op.grid_shape(), [16, 2]);
        assert_eq!(op.entries(), 32);
        assert_eq!(op.entry_shape(), [2]);

        let op = LookupTable::new(ty(DType::F64, &[16, 2, 2]), 3).unwrap();
        assert_eq!(op.entries(), 64);
        assert!(op.entry_shape().is_empty());
    }

    #[test]
    fn test_new_rejects_what_it_cannot_plan() {
        let dynamic = vec![Dim::Bounded { max: 16 }, Dim::Fixed(4)];
        assert!(matches!(
            LookupTable::new(
                TensorType {
                    dtype: DType::F64,
                    shape: dynamic.clone(),
                },
                1
            )
            .unwrap_err(),
            LookupTableError::Tensor(TensorError::DynamicDim { shape }) if shape == dynamic
        ));

        assert!(matches!(
            LookupTable::new(ty(DType::F64, &[4, 2]), 0).unwrap_err(),
            LookupTableError::NoIndices
        ));

        assert!(matches!(
            LookupTable::new(ty(DType::F64, &[4, 2]), 3).unwrap_err(),
            LookupTableError::IndexedRank {
                indices: 3,
                rank: 2
            }
        ));
        assert!(matches!(
            LookupTable::new(ty(DType::F64, &[]), 1).unwrap_err(),
            LookupTableError::IndexedRank {
                indices: 1,
                rank: 0
            }
        ));

        assert!(matches!(
            LookupTable::new(ty(DType::F64, &[4, 0]), 2).unwrap_err(),
            LookupTableError::EmptyAxis { axis: 1 }
        ));

        for dtype in [DType::Key(PrngKind::Philox4x32), DType::Pauli] {
            assert!(
                matches!(
                    LookupTable::new(ty(dtype, &[4, 2]), 1).unwrap_err(),
                    LookupTableError::UnsupportedTable { dtype: reported } if reported == dtype
                ),
                "a table of {dtype} has no strided entry for the op to copy"
            );
        }

        let op = LookupTable::new(ty(DType::I64, &[4, 0]), 1).unwrap();
        assert_eq!(op.entries(), 4);
        assert_eq!(op.entry_shape(), [0]);
        let result = op
            .eval(&[tensor(&[4, 0], vec![]), tensor(&[3], vec![0, 1, 2])])
            .unwrap();
        assert_eq!(result[0].shape(), [3, 0]);
    }

    #[test]
    fn test_infer_output_types_is_the_batch_then_the_entry() {
        let op = LookupTable::new(ty(DType::F64, &[16, 4]), 1).unwrap();
        let table = ty(DType::F64, &[16, 4]);
        assert_eq!(
            op.infer_output_types(&[table.clone(), ty(DType::U8, &[32])])
                .unwrap(),
            vec![ty(DType::F64, &[32, 4])],
            "the result takes the table's dtype and the index's shape"
        );
        assert_eq!(
            op.infer_output_types(&[table.clone(), ty(DType::U8, &[])])
                .unwrap(),
            vec![ty(DType::F64, &[4])],
            "a scalar index leaves no batch axes"
        );

        let shots = Dim::Bounded { max: 4000 };
        assert_eq!(
            op.infer_output_types(&[
                table,
                TensorType {
                    dtype: DType::U8,
                    shape: vec![shots],
                },
            ])
            .unwrap(),
            vec![TensorType {
                dtype: DType::F64,
                shape: vec![shots, Dim::Fixed(4)],
            }]
        );
    }

    #[test]
    fn test_infer_output_types_broadcasts_the_indices_against_one_another() {
        let op = LookupTable::new(ty(DType::I64, &[4, 4, 2]), 2).unwrap();
        let table = ty(DType::I64, &[4, 4, 2]);
        assert_eq!(op.entry_shape(), [2]);

        assert_eq!(
            op.infer_output_types(&[table.clone(), ty(DType::I64, &[5]), ty(DType::I64, &[5])])
                .unwrap(),
            vec![ty(DType::I64, &[5, 2])]
        );
        assert_eq!(
            op.infer_output_types(&[
                table.clone(),
                ty(DType::I64, &[5, 1]),
                ty(DType::I64, &[1, 3]),
            ])
            .unwrap(),
            vec![ty(DType::I64, &[5, 3, 2])]
        );
        assert_eq!(
            op.infer_output_types(&[table.clone(), ty(DType::I64, &[]), ty(DType::I64, &[5])])
                .unwrap(),
            vec![ty(DType::I64, &[5, 2])]
        );
        assert_eq!(
            op.infer_output_types(&[table, ty(DType::I64, &[]), ty(DType::I64, &[])])
                .unwrap(),
            vec![ty(DType::I64, &[2])],
            "every index scalar reads one entry, so the entry is the whole result"
        );
    }

    #[test]
    fn test_infer_output_types_reports_indices_that_do_not_broadcast() {
        let op = LookupTable::new(ty(DType::I64, &[4, 4]), 2).unwrap();
        assert!(matches!(
            op.infer_output_types(&[
                ty(DType::I64, &[4, 4]),
                ty(DType::I64, &[3]),
                ty(DType::I64, &[5]),
            ])
            .unwrap_err(),
            LookupTableError::Tensor(TensorError::DimShapeMismatch { lhs, rhs })
                if lhs == [Dim::Fixed(3)] && rhs == [Dim::Fixed(5)]
        ));

        let shots = Dim::Bounded { max: 4000 };
        assert!(matches!(
            op.infer_output_types(&[
                ty(DType::I64, &[4, 4]),
                TensorType {
                    dtype: DType::I64,
                    shape: vec![shots],
                },
                ty(DType::I64, &[5]),
            ])
            .unwrap_err(),
            LookupTableError::Tensor(TensorError::DynamicDim { .. })
        ));
    }

    #[test]
    fn test_infer_output_types_rejects_a_table_of_another_type() {
        let op = LookupTable::new(ty(DType::I64, &[4, 2]), 1).unwrap();
        for table in [ty(DType::F64, &[4, 2]), ty(DType::I64, &[2, 2])] {
            assert!(matches!(
                op.infer_output_types(&[table.clone(), ty(DType::U8, &[3])])
                    .unwrap_err(),
                LookupTableError::WrongTable { expected, actual }
                    if expected == ty(DType::I64, &[4, 2]) && actual == table
            ));
        }
    }

    #[test]
    fn test_infer_output_types_rejects_an_index_that_is_not_an_integer() {
        let op = LookupTable::new(ty(DType::I64, &[4, 2]), 2).unwrap();
        let table = ty(DType::I64, &[4, 2]);
        for dtype in [
            DType::F32,
            DType::F64,
            DType::C64,
            DType::C128,
            DType::Key(PrngKind::Philox4x32),
            DType::Pauli,
        ] {
            assert!(matches!(
                op.infer_output_types(&[table.clone(), ty(dtype, &[3]), ty(DType::U8, &[3])])
                    .unwrap_err(),
                LookupTableError::IndexDType { operand: 1, dtype: reported } if reported == dtype
            ));
            assert!(
                matches!(
                    op.infer_output_types(&[table.clone(), ty(DType::U8, &[3]), ty(dtype, &[3])])
                        .unwrap_err(),
                    LookupTableError::IndexDType { operand: 2, dtype: reported }
                        if reported == dtype
                ),
                "the operand reported is the one that is wrong, not always the first"
            );
        }
        for dtype in [DType::Bit, DType::U8, DType::U64, DType::I8, DType::I64] {
            assert!(
                op.infer_output_types(&[table.clone(), ty(dtype, &[3]), ty(dtype, &[3])])
                    .is_ok(),
                "an index of dtype {dtype} addresses a table"
            );
        }
    }

    #[test]
    fn test_eval_reads_the_entry_one_index_names() {
        let op = LookupTable::new(ty(DType::I64, &[4, 2]), 1).unwrap();
        let result = op
            .eval(&[offsets(&[4, 2]), Tensor::from([2_i64, 0, 3])])
            .unwrap();
        assert_eq!(result[0].shape(), [3, 2]);
        assert_eq!(elements(&result[0]), [4, 5, 0, 1, 6, 7]);

        let result = op.eval(&[offsets(&[4, 2]), scalar(1)]).unwrap();
        assert_eq!(result[0].shape(), [2]);
        assert_eq!(elements(&result[0]), [2, 3]);

        let op = LookupTable::new(ty(DType::I64, &[4, 2, 2]), 1).unwrap();
        let result = op
            .eval(&[offsets(&[4, 2, 2]), Tensor::from([2_i64, 0])])
            .unwrap();
        assert_eq!(result[0].shape(), [2, 2, 2]);
        assert_eq!(elements(&result[0]), [8, 9, 10, 11, 0, 1, 2, 3]);
    }

    #[test]
    fn test_eval_reads_the_entry_a_coordinate_names() {
        let op = LookupTable::new(ty(DType::I64, &[4, 4, 2]), 2).unwrap();
        let result = op
            .eval(&[
                offsets(&[4, 4, 2]),
                Tensor::from([1_i64, 3]),
                Tensor::from([2_i64, 0]),
            ])
            .unwrap();
        assert_eq!(result[0].shape(), [2, 2]);
        assert_eq!(
            elements(&result[0]),
            [12, 13, 24, 25],
            "a coordinate names the entry at flat offset 8i + 2j"
        );

        let result = op
            .eval(&[offsets(&[4, 4, 2]), scalar(3), Tensor::from([2_i64, 0])])
            .unwrap();
        assert_eq!(result[0].shape(), [2, 2]);
        assert_eq!(
            elements(&result[0]),
            [28, 29, 24, 25],
            "a scalar index pairs with every element of the other"
        );

        let result = op
            .eval(&[offsets(&[4, 4, 2]), scalar(1), scalar(2)])
            .unwrap();
        assert_eq!(result[0].shape(), [2]);
        assert_eq!(
            elements(&result[0]),
            [12, 13],
            "every index scalar reads one entry"
        );
    }

    #[test]
    fn test_eval_broadcasts_the_indices_against_one_another() {
        let op = LookupTable::new(ty(DType::I64, &[4, 4, 2]), 2).unwrap();
        let first = [0_i64, 1, 3];
        let second = [0_i64, 1, 2, 3, 2];
        let result = op
            .eval(&[
                offsets(&[4, 4, 2]),
                tensor(&[1, 3], first.to_vec()),
                tensor(&[5, 1], second.to_vec()),
            ])
            .unwrap();

        assert_eq!(result[0].shape(), [5, 3, 2]);
        let expected: Vec<i64> = second
            .iter()
            .flat_map(|&j| {
                first
                    .iter()
                    .flat_map(move |&i| [8 * i + 2 * j, 8 * i + 2 * j + 1])
            })
            .collect();
        assert_eq!(elements(&result[0]), expected);
    }

    #[test]
    fn test_eval_wraps_an_index_onto_an_entry() {
        let op = LookupTable::new(ty(DType::I64, &[3, 2]), 1).unwrap();
        let result = op
            .eval(&[offsets(&[3, 2]), Tensor::from([-1_i64, 3, 7, 2])])
            .unwrap();
        assert_eq!(
            elements(&result[0]),
            [4, 5, 0, 1, 2, 3, 4, 5],
            "three entries is no power of two so the reduction divides and -1, 3, 7 and 2 reach \
             entries 2, 0, 1 and 2"
        );

        let op = LookupTable::new(ty(DType::I64, &[4, 2]), 1).unwrap();
        let result = op
            .eval(&[offsets(&[4, 2]), Tensor::from([-1_i64, 3, 7, 2])])
            .unwrap();
        assert_eq!(
            elements(&result[0]),
            [6, 7, 6, 7, 6, 7, 4, 5],
            "four entries is a power of two so masking runs and the same indices reach entries \
             3, 3, 3 and 2"
        );

        let table = Tensor::Bit(arr2(&[[0_u8, 1], [1, 0], [1, 1]]).into_dyn().into_shared());
        let op = LookupTable::new(ty(DType::Bit, &[3, 2]), 1).unwrap();
        let entries_one_and_zero = Tensor::Bit(arr2(&[[1_u8, 0], [0, 1]]).into_dyn().into_shared());
        for index in [
            Tensor::from([7_u8, 3]),
            Tensor::from([7_u16, 3]),
            Tensor::from([7_u32, 3]),
            Tensor::from([7_u64, 3]),
            Tensor::from([7_i8, 3]),
            Tensor::from([7_i16, 3]),
            Tensor::from([7_i32, 3]),
            Tensor::from([7_i64, 3]),
            Tensor::Bit(ndarray::arr1(&[1_u8, 0]).into_dyn().into_shared()),
        ] {
            let dtype = index.dtype();
            let result = op.eval(&[table.clone(), index]).unwrap();
            assert_eq!(
                result[0], entries_one_and_zero,
                "the indices reach entries 1 and 0 for an index of {dtype}"
            );
        }
    }

    #[test]
    fn test_eval_wraps_each_index_onto_its_own_axis() {
        let op = LookupTable::new(ty(DType::I64, &[3, 4, 2]), 2).unwrap();
        let result = op
            .eval(&[
                offsets(&[3, 4, 2]),
                Tensor::from([-1_i64, 3, 7]),
                Tensor::from([-1_i64, 5, 2]),
            ])
            .unwrap();
        assert_eq!(result[0].shape(), [3, 2]);
        assert_eq!(
            elements(&result[0]),
            [22, 23, 2, 3, 12, 13],
            "axis 0 of three divides and axis 1 of four masks so the indices reach 2, 0, 1 and \
             3, 1, 2 giving 8i + 2j"
        );
    }

    #[test]
    fn test_eval_reads_a_batch_that_spans_several_tiles() {
        let count = 2 * TILE + 37;
        let one = |n: i64| n % 6 - 1;
        let two = |n: i64| n % 7 - 2;

        let op = LookupTable::new(ty(DType::I64, &[4, 2]), 1).unwrap();
        let index: Vec<i64> = (0..count as i64).map(one).collect();
        let result = op
            .eval(&[offsets(&[4, 2]), tensor(&[count], index.clone())])
            .unwrap();
        assert_eq!(result[0].shape(), [count, 2]);
        let expected: Vec<i64> = index
            .iter()
            .flat_map(|&i| {
                let base = i.rem_euclid(4) * 2;
                [base, base + 1]
            })
            .collect();
        assert_eq!(elements(&result[0]), expected);

        let op = LookupTable::new(ty(DType::I64, &[4, 4, 2]), 2).unwrap();
        let first: Vec<i64> = (0..count as i64).map(one).collect();
        let second: Vec<i64> = (0..count as i64).map(two).collect();
        let result = op
            .eval(&[
                offsets(&[4, 4, 2]),
                tensor(&[count], first.clone()),
                tensor(&[count], second.clone()),
            ])
            .unwrap();
        assert_eq!(result[0].shape(), [count, 2]);
        let expected: Vec<i64> = first
            .iter()
            .zip(&second)
            .flat_map(|(&i, &j)| {
                let base = i.rem_euclid(4) * 8 + j.rem_euclid(4) * 2;
                [base, base + 1]
            })
            .collect();
        assert_eq!(elements(&result[0]), expected);
    }

    #[test]
    fn test_eval_reads_operands_that_are_not_in_standard_layout() {
        let table = Tensor::I64(
            arr2(&[[0_i64, 1], [2, 3], [4, 5], [6, 7]])
                .reversed_axes()
                .into_dyn()
                .into_shared(),
        );
        let index = Tensor::I64(
            arr2(&[[0_i64, 0], [1, 1]])
                .reversed_axes()
                .into_dyn()
                .into_shared(),
        );
        assert_eq!(table.shape(), [2, 4]);

        let op = LookupTable::new(ty(DType::I64, &[2, 4]), 1).unwrap();
        let result = op.eval(&[table.clone(), index.clone()]).unwrap();
        assert_eq!(result[0].shape(), [2, 2, 4]);
        assert_eq!(
            elements(&result[0]),
            [0, 2, 4, 6, 1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7],
            "the table reads as [[0, 2, 4, 6], [1, 3, 5, 7]] and the index as [[0, 1], [0, 1]]"
        );

        let op = LookupTable::new(ty(DType::I64, &[2, 4]), 2).unwrap();
        let other = Tensor::I64(
            arr2(&[[3_i64, 1], [2, 0]])
                .reversed_axes()
                .into_dyn()
                .into_shared(),
        );
        let result = op.eval(&[table, index, other]).unwrap();
        assert_eq!(result[0].shape(), [2, 2]);
        assert_eq!(
            elements(&result[0]),
            [6, 5, 2, 1],
            "the indices read as [[0, 1], [0, 1]] and [[3, 2], [1, 0]] so 4i + j gives offsets \
             3, 6, 1 and 4"
        );
    }

    #[test]
    #[should_panic(expected = "type inference refuses an index that is not an integer")]
    fn test_eval_panics_on_an_index_inference_would_have_rejected() {
        let op = LookupTable::new(ty(DType::I64, &[4, 2]), 1).unwrap();
        let _ = op.eval(&[offsets(&[4, 2]), Tensor::from([1.0_f64])]);
    }

    #[test]
    #[should_panic(expected = "qiskit.lookup_table expects 3 operand(s), got 2")]
    fn test_eval_panics_on_the_wrong_operand_count() {
        let op = LookupTable::new(ty(DType::I64, &[4, 4]), 2).unwrap();
        let _ = op.eval(&[offsets(&[4, 4]), Tensor::from([1_i64])]);
    }

    #[test]
    fn test_a_function_broadcasts_a_per_shot_and_a_per_qubit_index() {
        use crate::ops::Constant;
        use crate::program::ProgramFunction;

        let data: Vec<i64> = (0..4)
            .flat_map(|i| (0..4).flat_map(move |j| [i, j]))
            .collect();
        let mut function = ProgramFunction::new();
        let table = function
            .add_op(Constant::new(tensor(&[4, 4, 2], data)), &[])
            .unwrap()[0];
        let per_shot = function.add_parameter(ty(DType::U8, &[2, 1]));
        let per_qubit = function.add_parameter(ty(DType::U8, &[1, 3]));
        let entry = function
            .add_op(
                LookupTable::new(ty(DType::I64, &[4, 4, 2]), 2).unwrap(),
                &[table, per_shot, per_qubit],
            )
            .unwrap()[0];
        function.add_result(entry).unwrap();

        assert_eq!(function.type_of(entry), Some(&ty(DType::I64, &[2, 3, 2])));
        let result = function
            .eval(&[
                u8_tensor(&[2, 1], vec![1, 3]),
                u8_tensor(&[1, 3], vec![0, 2, 1]),
            ])
            .unwrap();
        assert_eq!(result[0].shape(), [2, 3, 2]);
        assert_eq!(
            elements(&result[0]),
            [1, 0, 1, 2, 1, 1, 3, 0, 3, 2, 3, 1],
            "shot 0 reads row 1 and shot 1 row 3, each against qubits 0, 2 and 1"
        );
    }
}

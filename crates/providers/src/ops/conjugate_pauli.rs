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

//! The op that conjugates a Pauli by a Clifford. A table holds the map.

use thiserror::Error;

use super::{ProgramOp, QISKIT};
use crate::tensor::{DType, Dim, Tensor, TensorError, TensorType};

/// The widest Clifford this op reads, in qubits. One key of a block fits in a `u64`.
const MAX_WIDTH: usize = 64;

/// The longest key this op reads, in bits. One sub-table holds two to this power of entries.
const MAX_CHUNK_BITS: usize = 24;

/// Conjugate each block of qubits of a Pauli by a Clifford, reading the map from a table.
///
/// The last axis of operand `0` is the qubit axis. It divides into blocks of `width` qubits, and
/// each block gets its own map. Conjugation by a Clifford is linear over GF(2) in the symplectic
/// bits, so the image of a block is the `xor` of the images of the parts of its key, and operand
/// `1` holds one sub-table per part. `chunk_bits` sets how many bits one part has, and therefore
/// trades the size of the table against the number of parts that combine.
///
/// This op drops the sign, because a [`DType::Pauli`] carries none. It reads projective Paulis
/// alone.
///
/// Operand `0` is the Pauli to conjugate and operand `1` is the table. The result has the type of
/// operand `0`. [`PauliTensor::conjugate`](crate::tensor::PauliTensor::conjugate) gives the layout
/// of the table and the contract that orders its sub-tables.
#[derive(Clone, Debug)]
pub struct ConjugatePauli {
    width: usize,
    chunk_bits: usize,
}

impl ConjugatePauli {
    /// Make an op that conjugates blocks of `width` qubits, reading `chunk_bits` of a key at once.
    ///
    /// Returns [`ConjugatePauliError::Width`] unless `width` is from one to 64, and
    /// [`ConjugatePauliError::ChunkBits`] unless `chunk_bits` is from one to `width` and is at
    /// most 24.
    pub fn new(width: usize, chunk_bits: usize) -> Result<Self, ConjugatePauliError> {
        if width == 0 || width > MAX_WIDTH {
            return Err(ConjugatePauliError::Width { width });
        }
        if chunk_bits == 0 || chunk_bits > width || chunk_bits > MAX_CHUNK_BITS {
            return Err(ConjugatePauliError::ChunkBits { chunk_bits, width });
        }
        Ok(Self { width, chunk_bits })
    }

    /// Return the number of qubits one Clifford acts on.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Return the number of bits of a key that one sub-table reads.
    pub fn chunk_bits(&self) -> usize {
        self.chunk_bits
    }

    /// Return the number of parts one plane of a key divides into.
    pub fn chunks(&self) -> usize {
        self.width.div_ceil(self.chunk_bits)
    }

    /// Return the number of entries one sub-table holds.
    pub fn entries(&self) -> usize {
        1 << self.chunk_bits
    }

    /// Return the axes a table has after its batch axes, for a register of `blocks` blocks.
    fn table_tail(&self, blocks: usize) -> Vec<Dim> {
        vec![
            Dim::Fixed(blocks),
            Dim::Fixed(2 * self.chunks()),
            Dim::Fixed(self.entries()),
            Dim::Fixed(self.width),
        ]
    }
}

impl ProgramOp for ConjugatePauli {
    type Error = ConjugatePauliError;

    fn name(&self) -> &str {
        "conjugate_pauli"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn arity(&self) -> usize {
        2
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }

    fn describe(&self) -> Option<String> {
        Some(format!(
            "width={} chunk_bits={}",
            self.width, self.chunk_bits
        ))
    }

    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        crate::unpack_operands!(self, inputs, [pauli, table]);
        check_pauli(0, pauli.dtype)?;
        check_pauli(1, table.dtype)?;
        let Some((last, batch)) = pauli.shape.split_last() else {
            return Err(ConjugatePauliError::NoQubitAxis);
        };
        let Dim::Fixed(qubits) = *last else {
            return Err(TensorError::DynamicDim {
                shape: pauli.shape.clone(),
            }
            .into());
        };
        if qubits % self.width != 0 {
            return Err(ConjugatePauliError::Blocks {
                qubits,
                width: self.width,
            });
        }
        // A table either carries the batch axes of the operand, which gives one layer of maps per
        // batch element, or carries none, which shares one layer over the whole batch.
        let tail = self.table_tail(qubits / self.width);
        let mut batched = batch.to_vec();
        batched.extend_from_slice(&tail);
        if table.shape != tail && table.shape != batched {
            return Err(ConjugatePauliError::WrongTable {
                expected: TensorType {
                    dtype: DType::Pauli,
                    shape: batched,
                },
                actual: table.clone(),
            });
        }
        Ok(vec![pauli.clone()])
    }

    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        crate::unpack_operands!(self, args, [pauli, table]);
        check_pauli(0, pauli.dtype())?;
        check_pauli(1, table.dtype())?;
        let (Tensor::Pauli(pauli), Tensor::Pauli(table)) = (pauli, table) else {
            unreachable!("both dtypes are checked above")
        };
        // Inference accepted the shapes when the program added the op. Therefore the kernel reads
        // them and does not check the block count again.
        Ok(vec![Tensor::Pauli(pauli.conjugate(
            table,
            self.width,
            self.chunk_bits,
        )?)])
    }
}

/// Make sure that an operand is a Pauli.
///
/// Only inference and the start of eval call this function. The kernel reads the symplectic bits
/// and does not check the dtype again.
fn check_pauli(operand: usize, dtype: DType) -> Result<(), ConjugatePauliError> {
    // This names the dtype that the op admits. It does not exclude the other dtypes. Therefore it
    // refuses a dtype added later, and that dtype does not reach the kernel.
    if !matches!(dtype, DType::Pauli) {
        return Err(ConjugatePauliError::NotPauli { operand, dtype });
    }
    Ok(())
}

/// The errors that [`ConjugatePauli`] returns.
#[derive(Debug, Error)]
pub enum ConjugatePauliError {
    /// The Clifford is wider than the op reads.
    #[error("a Clifford on {width} qubits cannot be read; expected one to 64 qubits")]
    Width { width: usize },

    /// The key is longer than the block holds, or longer than the op reads.
    #[error(
        "a key of {chunk_bits} bits cannot address a block of {width} qubits; expected one to \
         {width} bits, and at most 24"
    )]
    ChunkBits { chunk_bits: usize, width: usize },

    /// An operand is not a Pauli. The op reads symplectic bits, which no other dtype holds.
    #[error("operand {operand}: a tensor of dtype {dtype} is not a Pauli; cast it first")]
    NotPauli { operand: usize, dtype: DType },

    /// Whole blocks do not fill the register.
    #[error("a register of {qubits} qubits does not divide into blocks of {width}")]
    Blocks { qubits: usize, width: usize },

    /// The Pauli operand has no axis to read qubits along.
    #[error("the Pauli operand has no qubit axis, so it holds no block to conjugate")]
    NoQubitAxis,

    /// The table operand does not have the type that this op reads.
    ///
    /// Inference reports this error. Eval does not check it, because the program infers the types
    /// when it adds the op.
    #[error(
        "table operand: expected {expected}, or that type without its batch axes, got {actual}"
    )]
    WrongTable {
        expected: TensorType,
        actual: TensorType,
    },

    /// A tensor operation failed, or a shape is not static.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::tensor::{PauliTensor, PrngKind};

    fn ty(dtype: DType, shape: &[usize]) -> TensorType {
        TensorType {
            dtype,
            shape: shape.iter().copied().map(Dim::Fixed).collect(),
        }
    }

    fn paulis(x: &[bool], z: &[bool], shape: &[usize]) -> Tensor {
        Tensor::Pauli(PauliTensor::from_bools(x.to_vec(), z.to_vec(), shape).unwrap())
    }

    fn hadamard(blocks: usize) -> Tensor {
        paulis(
            &[false, false, false, true].repeat(blocks),
            &[false, true, false, false].repeat(blocks),
            &[blocks, 2, 2, 1],
        )
    }

    fn hadamard_type(blocks: usize) -> TensorType {
        ty(DType::Pauli, &[blocks, 2, 2, 1])
    }

    #[test]
    fn test_metadata() {
        let op = ConjugatePauli::new(2, 1).unwrap();
        assert_eq!(op.full_name(), "qiskit.conjugate_pauli");
        assert_eq!(op.arity(), 2);
        assert!(op.has_builtin_eval());
        assert_eq!(op.describe().unwrap(), "width=2 chunk_bits=1");
        assert_eq!((op.width(), op.chunk_bits()), (2, 1));
        assert_eq!((op.chunks(), op.entries()), (2, 2));
    }

    #[test]
    fn test_new_rejects_widths_it_cannot_read() {
        for width in [0, 65, 1000] {
            assert!(
                matches!(
                    ConjugatePauli::new(width, 1).unwrap_err(),
                    ConjugatePauliError::Width { width: reported } if reported == width
                ),
                "a Clifford on {width} qubits has no key that fits a u64"
            );
        }
        for (width, chunk_bits) in [(4, 0), (4, 5), (64, 25)] {
            assert!(
                matches!(
                    ConjugatePauli::new(width, chunk_bits).unwrap_err(),
                    ConjugatePauliError::ChunkBits { chunk_bits: bits, width: qubits }
                        if (bits, qubits) == (chunk_bits, width)
                ),
                "a key of {chunk_bits} bits cannot address a block of {width}"
            );
        }
        assert!(ConjugatePauli::new(64, 24).is_ok());
    }

    #[test]
    fn test_infer_output_types_gives_the_type_of_the_pauli_operand() {
        let op = ConjugatePauli::new(1, 1).unwrap();
        let pauli = ty(DType::Pauli, &[5, 3, 4]);
        assert_eq!(
            op.infer_output_types(&[pauli.clone(), hadamard_type(4)])
                .unwrap(),
            vec![pauli],
            "conjugation maps a Pauli to a Pauli of the same shape"
        );
    }

    #[test]
    fn test_infer_output_types_takes_a_shared_table_or_one_layer_per_batch_element() {
        let op = ConjugatePauli::new(1, 1).unwrap();
        let pauli = ty(DType::Pauli, &[5, 4]);
        assert!(
            op.infer_output_types(&[pauli.clone(), hadamard_type(4)])
                .is_ok(),
            "a table with no batch axis shares one layer of maps"
        );
        assert!(
            op.infer_output_types(&[pauli.clone(), ty(DType::Pauli, &[5, 4, 2, 2, 1])])
                .is_ok(),
            "a table with the batch axes of the operand gives one layer each"
        );
        assert!(
            matches!(
                op.infer_output_types(&[pauli, ty(DType::Pauli, &[6, 4, 2, 2, 1])]),
                Err(ConjugatePauliError::WrongTable { .. })
            ),
            "a batch axis of six cannot serve five batch elements"
        );
    }

    #[test]
    fn test_infer_output_types_rejects_a_register_that_blocks_do_not_fill() {
        let op = ConjugatePauli::new(2, 2).unwrap();
        assert!(
            matches!(
                op.infer_output_types(&[
                    ty(DType::Pauli, &[5, 3]),
                    ty(DType::Pauli, &[1, 2, 4, 2])
                ]),
                Err(ConjugatePauliError::Blocks {
                    qubits: 3,
                    width: 2
                })
            ),
            "three qubits hold one pair and a spare"
        );
    }

    #[test]
    fn test_infer_output_types_rejects_a_table_that_is_not_shaped_for_the_op() {
        let op = ConjugatePauli::new(1, 1).unwrap();
        let pauli = ty(DType::Pauli, &[4]);
        for (shape, why) in [
            (
                vec![2, 2, 2, 1],
                "a table for two blocks cannot address four",
            ),
            (
                vec![4, 1, 2, 1],
                "one sub-table per block cannot read both planes",
            ),
            (
                vec![4, 2, 1, 1],
                "a sub-table of one entry cannot read a bit",
            ),
            (
                vec![4, 2, 2, 2],
                "an entry of two qubits is not one qubit wide",
            ),
            (
                vec![4, 2, 2],
                "a table needs four axes after its batch axes",
            ),
        ] {
            assert!(
                matches!(
                    op.infer_output_types(&[pauli.clone(), ty(DType::Pauli, &shape)]),
                    Err(ConjugatePauliError::WrongTable { .. })
                ),
                "{why}"
            );
        }
    }

    #[test]
    fn test_infer_output_types_rejects_every_dtype_but_pauli() {
        let op = ConjugatePauli::new(1, 1).unwrap();
        for dtype in [
            DType::Bit,
            DType::U8,
            DType::U16,
            DType::U32,
            DType::U64,
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::F32,
            DType::F64,
            DType::C64,
            DType::C128,
            DType::Key(PrngKind::Philox4x32),
            DType::Pauli,
        ] {
            let as_pauli = op.infer_output_types(&[ty(dtype, &[2]), hadamard_type(2)]);
            let as_table =
                op.infer_output_types(&[ty(DType::Pauli, &[2]), ty(dtype, &[2, 2, 2, 1])]);
            if dtype == DType::Pauli {
                assert!(
                    as_pauli.is_ok() && as_table.is_ok(),
                    "{dtype} is the dtype this op reads"
                );
                continue;
            }
            assert!(
                matches!(
                    as_pauli,
                    Err(ConjugatePauliError::NotPauli { operand: 0, dtype: got }) if got == dtype
                ),
                "{dtype} as the Pauli operand"
            );
            assert!(
                matches!(
                    as_table,
                    Err(ConjugatePauliError::NotPauli { operand: 1, dtype: got }) if got == dtype
                ),
                "{dtype} as the table operand"
            );
        }
    }

    #[test]
    fn test_infer_output_types_rejects_a_qubit_axis_it_cannot_read() {
        let op = ConjugatePauli::new(1, 1).unwrap();
        assert!(
            matches!(
                op.infer_output_types(&[ty(DType::Pauli, &[]), hadamard_type(1)]),
                Err(ConjugatePauliError::NoQubitAxis)
            ),
            "a tensor with no axis holds no register"
        );
        let bounded = TensorType {
            dtype: DType::Pauli,
            shape: vec![Dim::Bounded { max: 8 }],
        };
        assert!(
            matches!(
                op.infer_output_types(&[bounded, hadamard_type(1)]),
                Err(ConjugatePauliError::Tensor(TensorError::DynamicDim { .. }))
            ),
            "the block count cannot be planned against a size known only at run time"
        );
    }

    #[test]
    fn test_eval_conjugates_every_qubit_of_a_register_by_hadamard() {
        let op = ConjugatePauli::new(1, 1).unwrap();
        let x = [true, false, true, false];
        let z = [false, true, true, false];
        let result = op
            .eval(&[paulis(&x, &z, &[4]), hadamard(4)])
            .unwrap()
            .remove(0);
        let Tensor::Pauli(got) = result else {
            panic!("conjugating a Pauli gives a Pauli")
        };
        assert_eq!(
            (got.x().to_bool_vec(), got.z().to_bool_vec()),
            (
                vec![false, true, true, false],
                vec![true, false, true, false]
            ),
            "H sends X to Z, Z to X, and fixes Y and I"
        );
    }

    #[test]
    #[should_panic(expected = "whole blocks fill the register")]
    fn test_eval_panics_on_a_register_inference_would_have_rejected() {
        let op = ConjugatePauli::new(2, 2).unwrap();
        let table = paulis(&[false; 16], &[false; 16], &[1, 2, 4, 2]);
        let _ = op.eval(&[paulis(&[false; 3], &[false; 3], &[3]), table]);
    }

    #[test]
    #[should_panic(expected = "qiskit.conjugate_pauli expects 2 operand(s), got 1")]
    fn test_eval_panics_on_the_wrong_operand_count() {
        let op = ConjugatePauli::new(1, 1).unwrap();
        let _ = op.eval(&[hadamard(1)]);
    }

    #[test]
    fn test_a_function_checks_and_evaluates_the_op() {
        use crate::ops::Constant;
        use crate::program::ProgramFunction;

        let mut function = ProgramFunction::new();
        let table = function.add_op(Constant::new(hadamard(2)), &[]).unwrap()[0];
        let input = function.add_parameter(ty(DType::Pauli, &[3, 2]));
        let image = function
            .add_op(ConjugatePauli::new(1, 1).unwrap(), &[input, table])
            .unwrap()[0];
        function.add_result(image).unwrap();

        assert_eq!(function.type_of(image), Some(&ty(DType::Pauli, &[3, 2])));
        let x = [true, false, true, false, false, true];
        let z = [false, true, true, false, false, true];
        let result = function.eval(&[paulis(&x, &z, &[3, 2])]).unwrap();
        let Tensor::Pauli(got) = &result[0] else {
            panic!("conjugating a Pauli gives a Pauli")
        };
        assert_eq!(got.shape(), [3, 2]);
        assert_eq!(
            (got.x().to_bool_vec(), got.z().to_bool_vec()),
            (
                vec![false, true, true, false, false, true],
                vec![true, false, true, false, false, true]
            ),
            "the shared table conjugates X Z, Y I and I Y into Z X, Y I and I Y"
        );
    }
}

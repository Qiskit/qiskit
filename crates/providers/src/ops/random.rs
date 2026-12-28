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

//! Ops that produce rng keys and pseudo-random values.
//!
//! Every [`ProgramOp`] in this module (except [`Entropy`] which has no arguments) uses the same
//! broadcast semantics. For a key operand of shape `B` and an op holding a payload shape `S`:
//!
//!  1. The output shape is `broadcast(B, S)`.
//!  2. The value at output index `p` is a function of two indices: the key index, which is `p`
//!     projected onto `B`'s axes, and the payload index, which is `p` projected onto `S`'s axes.
//!     An axis of extent one projects to zero, so the key is shared along it.
//!  3. The key index selects the key. The payload index selects the counter position, and the
//!     key index never enters the counter.
//!
//! A key operand is typically single use, where [`Split`] should be used to fork keys that are
//! used by subsequent operations. Otherwise, there will generally be correlations between those
//! operations' outputs.

use std::num::TryFromIntError;

use ndarray::{ArcArrayD, IxDyn};
use rand::distr::Distribution;
use rand::distr::uniform::SampleUniform;
use rand_philox::Philox;
use thiserror::Error;

use super::{ProgramOp, QISKIT};
use crate::tensor::{
    BitTensor, DType, Dim, KeyTensor, PauliTensor, PrngKind, Tensor, TensorError, TensorType,
    broadcast_dims, broadcast_shape, dim_shape,
};

/// An open stream of one [`PrngKind`], positioned at a block.
enum Stream {
    Philox4x32(Philox),
}

impl Stream {
    /// Open the stream of `kind` for `key_words` at `block`.
    ///
    /// # Panics
    ///
    /// Panics unless `key_words` is [`PrngKind::key_words`] long, which under normal usage of a
    /// stream is guaranteed by [`KeyTensor`].
    fn at_block(kind: PrngKind, key_words: &[u32], block: u128) -> Self {
        match kind {
            PrngKind::Philox4x32 => {
                let [lo, hi] = key_words else {
                    panic!("a philox4x32 key is two words")
                };
                Stream::Philox4x32(Philox::new([*lo, *hi], block))
            }
        }
    }

    /// Open the stream of `kind` for `key_words` at the start of `output`'s substream.
    ///
    /// A *substream* is a run of `stride` consecutive blocks, and substream `output` begins at
    /// block `output * stride`.
    ///
    /// A common use for substreams is rejection sampling, where a draw consumes words in
    /// geometrically distributed runs. An attempt takes a fixed number of words and is rejected
    /// with some probability `p < 1`, so a draw exceeds `a` attempts with probability `p^a`.
    /// [`rand::distr::Uniform`] samples integers by Lemire's method. An attempt is rejected only
    /// when the size of the range is not a power of two, and then with probability `p < 1/2`. An
    /// attempt takes one word for integer types of up to 32 bits and two words for 64-bit types.
    /// At 64 bits, a stride of `s` blocks therefore holds `s * w / 2` attempts, for `w` words per
    /// block from [`PrngKind::block_words`], and is overrun with probability under
    /// `2^(-s * w / 2)`. A draw that does overrun continues into the next output's substream, and
    /// the two variates are then correlated. This is a risk we accept.
    ///
    /// # Panics
    ///
    /// Panics unless `key_words` is [`PrngKind::key_words`] long.
    fn at_substream(kind: PrngKind, key_words: &[u32], output: usize, stride: usize) -> Self {
        Self::at_block(kind, key_words, output.wrapping_mul(stride) as u128)
    }

    /// Fill `dest` with the words at the stream's position.
    fn fill(&mut self, dest: &mut [u32]) {
        match self {
            Stream::Philox4x32(philox) => philox.fill_u32(dest),
        }
    }

    /// Return the stream as an [`rand::Rng`], so that a distribution can sample from it.
    fn as_rng(&mut self) -> &mut dyn rand::Rng {
        match self {
            Stream::Philox4x32(philox) => philox,
        }
    }
}

/// Return how many substreams of `stride` blocks a key affords, or `None` if more than
/// `usize::MAX`.
fn substreams(kind: PrngKind, stride: usize) -> Option<usize> {
    Some(kind.blocks()? / stride)
}

/// Check that we will not run out of substreams given a `stride` size and sample shape.
fn check_substreams(kind: PrngKind, shape: &[usize], stride: usize) -> Result<(), RandomOpError> {
    let needed = positions(shape);
    match substreams(kind, stride) {
        Some(afforded) if needed > afforded as u128 => Err(RandomOpError::CounterExhausted {
            kind,
            unit: CounterUnit::Substreams,
            needed,
            afforded: afforded as u128,
        }),
        _ => Ok(()),
    }
}

/// Return how many blocks a payload of `shape` requires at `bits_per_position` bits each.
///
/// This is exact unless `shape` holds more than `u128::MAX` positions, in which case it is a                                                                                                                                  
/// lower bound.  
fn blocks_needed(kind: PrngKind, shape: &[usize], bits_per_position: usize) -> u128 {
    let bits_per_position = bits_per_position as u128;
    let bits_per_block = (32 * kind.block_words()) as u128;
    let num_positions = positions(shape);
    // Be a bit careful about order of operations to avoid needlessly saturating u128::MAX
    (num_positions / bits_per_block)
        .saturating_mul(bits_per_position)
        .saturating_add(
            ((num_positions % bits_per_block) * bits_per_position).div_ceil(bits_per_block),
        )
}

/// Check that we will not run out of words when requiring `bits_per_position` bits for every payload position.
fn check_blocks(
    kind: PrngKind,
    shape: &[usize],
    bits_per_position: usize,
) -> Result<(), RandomOpError> {
    let needed = blocks_needed(kind, shape, bits_per_position);

    match kind.blocks() {
        Some(afforded) if needed > afforded as u128 => Err(RandomOpError::CounterExhausted {
            kind,
            unit: CounterUnit::Blocks,
            needed,
            afforded: afforded as u128,
        }),
        _ => Ok(()),
    }
}

/// Return how many positions `shape` holds, saturating at `u128::MAX`.
fn positions(shape: &[usize]) -> u128 {
    shape
        .iter()
        .try_fold(1u128, |total, &size| total.checked_mul(size as u128))
        .unwrap_or(u128::MAX)
}

/// Return a key operand's generator and its batch axes.
///
/// Returns [`RandomOpError::KeyType`] if the operand is not a key.
fn key_type(operand: &TensorType) -> Result<(PrngKind, &[Dim]), RandomOpError> {
    match operand.dtype.prng_kind() {
        Some(kind) => Ok((kind, operand.shape.as_slice())),
        None => Err(RandomOpError::KeyType {
            actual: operand.clone(),
        }),
    }
}

/// Return the keys a key operand holds.
///
/// Returns [`RandomOpError::KeyType`] if the operand is not a key.
fn key_operand(operand: &Tensor) -> Result<&KeyTensor, RandomOpError> {
    operand.keys().ok_or_else(|| RandomOpError::KeyType {
        actual: operand.tensor_type(),
    })
}

/// Return every key's words, as one flat vector in row-major order.
fn flat_key_words(keys: &KeyTensor) -> std::borrow::Cow<'_, [u32]> {
    match keys.words().as_slice() {
        Some(slice) => std::borrow::Cow::Borrowed(slice),
        None => std::borrow::Cow::Owned(keys.words().iter().copied().collect()),
    }
}

/// Assemble key words into an array whose trailing axis holds them.
fn key_words_array(batch: &[usize], kind: PrngKind, key_words: Vec<u32>) -> ArcArrayD<u32> {
    let mut shape = batch.to_vec();
    shape.push(kind.key_words());
    ndarray::ArrayD::from_shape_vec(IxDyn(&shape), key_words)
        .expect("one key of the right width per batch position")
        .into_shared()
}

/// How a key tensor and a payload shape pair up, position by position, once broadcast.
///
/// Operations in this file generally use broadcast semantics. For example, a key of shape [6, 1]
/// given to a random integer sampler that internally holds dimension [1, 20] will result in
/// an integer array of shape [6, 20], but all values in the second axis will use the same key.
/// This struct helps keep track of this relationship.
struct Layout {
    /// The shape of the output.
    shape: Vec<usize>,
    /// The output strides of the key batch's axes, zero where an axis is shared.
    key_strides: Vec<usize>,
    /// The output strides of the payload shape's axes, zero where an axis is shared.
    payload_strides: Vec<usize>,
}

impl Layout {
    /// Pair up `keys` with `shape`, or return [`TensorError::ShapeMismatch`] if they do not
    /// broadcast.
    fn new(keys: &KeyTensor, shape: &[usize]) -> Result<Self, TensorError> {
        let batch = keys.shape();
        let out = broadcast_shape(batch, shape)?;
        let rank = out.len();

        // Right-align a shape against the output and give each of its axes a stride. An axis of
        // extent one is shared along, so it contributes nothing to the position.
        let strides = |from: &[usize]| {
            let offset = rank - from.len();
            let mut strides = vec![0usize; rank];
            let mut stride = 1;
            for axis in (0..from.len()).rev() {
                strides[offset + axis] = if from[axis] == 1 { 0 } else { stride };
                stride *= from[axis];
            }
            strides
        };

        Ok(Self {
            key_strides: strides(batch),
            payload_strides: strides(shape),
            shape: out,
        })
    }

    /// Return how many values are in the output.
    fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Return where each row starts if every row is a run of consecutive values from one key.
    ///
    /// A row is the whole last axis at one index of the leading axes. This returns `None` if the
    /// key changes along the last axis, if the last axis has length one, or if there is no last
    /// axis.
    ///
    /// The returned layout is this one with the last axis removed and the same strides. Its
    /// [`sources`](Self::sources) yields the key and payload index of the first output of each
    /// row. The row that starts at `(key, start)` holds values `start..start + n` of that key,
    /// where `n` is the length of the last axis. For one key and a payload of shape `[3, 20]`, it
    /// yields `(0, 0)`, `(0, 20)` and `(0, 40)`.
    fn row_starts(&self) -> Option<Layout> {
        let (&key_stride, key_strides) = self.key_strides.split_last()?;
        let (&payload_stride, payload_strides) = self.payload_strides.split_last()?;
        (key_stride == 0 && payload_stride == 1).then(|| Layout {
            shape: self.shape[..self.shape.len() - 1].to_vec(),
            key_strides: key_strides.to_vec(),
            payload_strides: payload_strides.to_vec(),
        })
    }

    /// Return which key and corresponding value each output reads in row-major order.
    ///
    /// The indices are carried along rather than recovered from each position, so that stepping to the
    /// next output is an increment.
    fn sources(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        let rank = self.shape.len();
        let mut index = vec![0usize; rank];
        let mut key = 0usize;
        let mut counter = 0usize;
        (0..self.len()).map(move |_| {
            let current = (key, counter);
            for axis in (0..rank).rev() {
                index[axis] += 1;
                key += self.key_strides[axis];
                counter += self.payload_strides[axis];
                if index[axis] < self.shape[axis] {
                    break;
                }
                key -= self.key_strides[axis] * index[axis];
                counter -= self.payload_strides[axis] * index[axis];
                index[axis] = 0;
            }
            current
        })
    }
}

/// Keys drawn from the operating system's entropy.
#[derive(Debug, Clone)]
pub struct Entropy {
    kind: PrngKind,
    shape: Vec<usize>,
}

impl Entropy {
    /// Construct an `Entropy` op producing a tensor of `shape` keys for `kind`.
    pub fn new(kind: PrngKind, shape: Vec<usize>) -> Self {
        Self { kind, shape }
    }

    /// Return the generator the keys are for.
    pub fn kind(&self) -> PrngKind {
        self.kind
    }

    /// Return the shape of the keys produced.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

impl ProgramOp for Entropy {
    type Error = RandomOpError;

    fn name(&self) -> &str {
        "entropy"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn arity(&self) -> usize {
        0
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }
    fn infer_output_types(&self, _inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        Ok(vec![TensorType {
            dtype: DType::Key(self.kind),
            shape: dim_shape(&self.shape),
        }])
    }
    fn eval(&self, _args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        let count = self.shape.iter().product::<usize>() * self.kind.key_words();
        // `fill` takes the bulk path, where a word-at-a-time loop would not.
        let mut key_words = vec![0u32; count];
        rand::RngExt::fill(&mut rand::rng(), key_words.as_mut_slice());
        Ok(vec![Tensor::Key(KeyTensor::new(
            self.kind,
            key_words_array(&self.shape, self.kind, key_words),
        )?)])
    }
}

/// Derive independent keys from a key.
#[derive(Debug, Clone)]
pub struct Split {
    shape: Vec<usize>,
}

impl Split {
    /// Construct a `Split` op producing `shape` keys per input key.
    pub fn new(shape: Vec<usize>) -> Self {
        Self { shape }
    }

    /// Return the shape of the keys derived per input key.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

impl ProgramOp for Split {
    type Error = RandomOpError;

    fn name(&self) -> &str {
        "split"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn arity(&self) -> usize {
        1
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }
    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        crate::unpack_operands!(self, inputs, [x]);
        let (kind, batch) = key_type(x)?;
        check_blocks(kind, &self.shape, 32 * kind.key_words())?;
        Ok(vec![TensorType {
            dtype: DType::Key(kind),
            shape: broadcast_dims(batch, &dim_shape(&self.shape))?,
        }])
    }
    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        crate::unpack_operands!(self, args, [x]);
        let keys = key_operand(x)?;
        let kind = keys.kind();
        let layout = Layout::new(keys, &self.shape)?;
        let width = kind.key_words();
        let source = flat_key_words(keys);

        // One draw per input key, reused by every output position that reads that key.
        let mut key_words = vec![0u32; layout.len() * width];
        // A derived key spans at most one block boundary, so reading from its first word's block
        // takes this much room at the most. The buffer is reused across outputs.
        let mut block = vec![0u32; kind.block_words() + width];
        // (key, block) location of the current buffer, and how many of its words are filled.
        let mut held: Option<(usize, usize)> = None;
        let mut filled = 0usize;
        for ((key, payload), into) in layout.sources().zip(key_words.chunks_mut(width)) {
            // A derived key takes `width` words starting at word `payload * width` of the stream.
            let (block_index, offset) = kind.word_block(payload * width);
            // Several keys share a block, so a whole block is drawn and held until another one is needed.
            let wanted = offset + width;
            if held != Some((key, block_index)) || filled < wanted {
                let words = &source[key * width..][..width];
                filled = wanted.max(kind.block_words());
                Stream::at_block(kind, words, block_index as u128).fill(&mut block[..filled]);
                held = Some((key, block_index));
            }
            into.copy_from_slice(&block[offset..wanted]);
        }
        Ok(vec![Tensor::Key(KeyTensor::new(
            kind,
            key_words_array(&layout.shape, kind, key_words),
        )?)])
    }
}

/// Draw values from the standard uniform distribution of a dtype.
///
/// Floating point types draw uniformly from the half-open interval `[0, 1)`.
/// Other types draw uniformly from their entire supported range.
#[derive(Debug, Clone)]
pub struct Uniform {
    dtype: DType,
    shape: Vec<usize>,
}

impl Uniform {
    /// Construct a `Uniform` op producing `shape` values of `dtype` per key.
    ///
    /// Returns [`RandomOpError::NoStandardUniform`] if `dtype` has no standard uniform
    /// distribution.
    pub fn new(dtype: DType, shape: Vec<usize>) -> Result<Self, RandomOpError> {
        if bits_per_value(dtype).is_none() {
            return Err(RandomOpError::NoStandardUniform { dtype });
        }
        Ok(Self { dtype, shape })
    }

    /// Return the dtype of the values drawn.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Return the shape of the values drawn per key.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// Return how many bits of the stream one value of `dtype` takes, or `None` if `dtype` has no
/// standard uniform distribution.
fn bits_per_value(dtype: DType) -> Option<usize> {
    match dtype {
        DType::Bit => Some(1),
        DType::Pauli => Some(2),
        DType::U8 | DType::I8 => Some(8),
        DType::U16 | DType::I16 => Some(16),
        DType::U32 | DType::I32 | DType::F32 => Some(32),
        DType::U64 | DType::I64 | DType::F64 => Some(64),
        DType::C64 | DType::C128 | DType::Key(_) => None,
    }
}

/// When sampling Paulis, where in the stream to stop generating x and start generating z.
fn pauli_z_origin(kind: PrngKind) -> u128 {
    1 << (kind.counter_bits() - 1)
}

/// Return the `i`th 8-bit value of `block`.
fn u8_at(block: &[u32], i: usize) -> u8 {
    (block[i / 4] >> (8 * (i % 4))) as u8
}

/// Return the `i`th 16-bit value of `block`.
fn u16_at(block: &[u32], i: usize) -> u16 {
    (block[i / 2] >> (16 * (i % 2))) as u16
}

/// Return the `i`th 32-bit value of `block`.
fn u32_at(block: &[u32], i: usize) -> u32 {
    block[i]
}

/// Return the `i`th 64-bit value of `block`, whose low word comes first.
fn u64_at(block: &[u32], i: usize) -> u64 {
    u64::from(block[2 * i]) | (u64::from(block[2 * i + 1]) << 32)
}

impl ProgramOp for Uniform {
    type Error = RandomOpError;

    fn name(&self) -> &str {
        "uniform"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn arity(&self) -> usize {
        1
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }
    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        crate::unpack_operands!(self, inputs, [x]);
        let (kind, batch) = key_type(x)?;
        let bits = bits_per_value(self.dtype).expect("the constructor checked the dtype");
        check_blocks(kind, &self.shape, bits)?;
        Ok(vec![TensorType {
            dtype: self.dtype,
            shape: broadcast_dims(batch, &dim_shape(&self.shape))?,
        }])
    }
    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        crate::unpack_operands!(self, args, [x]);
        let keys = key_operand(x)?;
        let layout = Layout::new(keys, &self.shape)?;
        let bits = bits_per_value(self.dtype).expect("the constructor checked the dtype");

        Ok(vec![match self.dtype {
            DType::Bit => Tensor::Bit(draw_bits(keys, &layout, 0)),
            DType::Pauli => Tensor::Pauli(PauliTensor::new(
                draw_bits(keys, &layout, 0),
                draw_bits(keys, &layout, pauli_z_origin(keys.kind())),
            )),
            DType::U8 => Tensor::U8(draw_values(keys, &layout, bits, u8_at)),
            DType::U16 => Tensor::U16(draw_values(keys, &layout, bits, u16_at)),
            DType::U32 => Tensor::U32(draw_values(keys, &layout, bits, u32_at)),
            DType::U64 => Tensor::U64(draw_values(keys, &layout, bits, u64_at)),
            DType::I8 => Tensor::I8(draw_values(keys, &layout, bits, |b, i| u8_at(b, i) as i8)),
            DType::I16 => Tensor::I16(draw_values(keys, &layout, bits, |b, i| u16_at(b, i) as i16)),
            DType::I32 => Tensor::I32(draw_values(keys, &layout, bits, |b, i| u32_at(b, i) as i32)),
            DType::I64 => Tensor::I64(draw_values(keys, &layout, bits, |b, i| u64_at(b, i) as i64)),
            DType::F32 => Tensor::F32(draw_values(keys, &layout, bits, |b, i| {
                (u32_at(b, i) >> 8) as f32 / (1u32 << 24) as f32
            })),
            DType::F64 => Tensor::F64(draw_values(keys, &layout, bits, |b, i| {
                (u64_at(b, i) >> 11) as f64 / (1u64 << 53) as f64
            })),
            dtype => unreachable!("the constructor refuses {dtype}"),
        }])
    }
}

/// Draw each key's values and gather them in output order.
///
/// A block of the key's stream holds several values side by side (two 64-bit values or four
/// 32-bit ones), and a value never spills into the next block. A key's values are numbered from
/// zero, so with two per block, values 0 and 1 are in the first block and 2 and 3 in the second.
/// `value` is given a block and which of its values to read, and returns that one.
fn draw_values<T: Clone>(
    keys: &KeyTensor,
    layout: &Layout,
    bits: usize,
    value: impl Fn(&[u32], usize) -> T,
) -> ArcArrayD<T> {
    let values: Vec<T> = values_in_order(keys, layout, bits, 0, value).collect();
    ndarray::ArrayD::from_shape_vec(IxDyn(&layout.shape), values)
        .expect("one value per output position")
        .into_shared()
}

/// Return each key's values in output order, reading each key's stream from block `origin`.
fn values_in_order<'a, T>(
    keys: &'a KeyTensor,
    layout: &'a Layout,
    bits: usize,
    origin: u128,
    value: impl Fn(&[u32], usize) -> T + 'a,
) -> impl ExactSizeIterator<Item = T> + 'a {
    let kind = keys.kind();
    let width = kind.key_words();
    let source = flat_key_words(keys);
    let per_block = (32 * kind.block_words()) / bits;
    let mut block = vec![0u32; kind.block_words()];
    let mut cached: Option<(usize, usize)> = None;
    layout.sources().map(move |(key, payload)| {
        let wanted = (key, payload / per_block);
        if cached != Some(wanted) {
            let words = &source[key * width..][..width];
            Stream::at_block(kind, words, origin + wanted.1 as u128).fill(&mut block);
            cached = Some(wanted);
        }
        value(&block, payload % per_block)
    })
}

/// Draw one bit per output position, packed into a [`BitTensor`].
///
/// Each key's stream is read from block `origin`. Bit `i` of a key's stream is bit `i % 8` of byte
/// `i / 8` of its words read little-endian. This is the byte format of a [`BitTensor`] row. When
/// every row reads consecutive values of one key, each row is copied from the stream a byte at a
/// time. Otherwise, each bit is drawn separately.
fn draw_bits(keys: &KeyTensor, layout: &Layout, origin: u128) -> BitTensor {
    let Some(row_starts) = layout.row_starts() else {
        let bits = values_in_order(keys, layout, 1, origin, |b, i| {
            (b[i / 32] >> (i % 32)) & 1 == 1
        });
        return BitTensor::from_bools(bits, &layout.shape).expect("one bit per output position");
    };
    let kind = keys.kind();
    let width = kind.key_words();
    let source = flat_key_words(keys);
    let block_bits = 32 * kind.block_words();
    let num_bits = *layout
        .shape
        .last()
        .expect("a layout with rows has a last axis");
    let bytes_per_row = num_bits.div_ceil(8);
    let mut packed = vec![0u8; row_starts.len() * bytes_per_row];
    if bytes_per_row == 0 {
        return BitTensor::new(packed, layout.shape.clone());
    }

    // A row may start anywhere in a block, so this many whole blocks is sufficient.
    let capacity = (block_bits - 1 + num_bits)
        .div_ceil(32)
        .next_multiple_of(kind.block_words());
    let mut words = vec![0u32; capacity];
    // The words as little-endian bytes, plus a spare byte so that every output byte reads a pair.
    let mut stream_bytes = vec![0u8; 4 * capacity + 1];
    // The (key, block) the buffers start at, and how many words they hold.
    let mut held: Option<(usize, usize)> = None;
    let mut filled = 0;
    // The bits of a row's final byte past the end of the row are padding, and are zero.
    let final_byte_mask = match num_bits % 8 {
        0 => u8::MAX,
        used => (1u8 << used) - 1,
    };
    for ((key, start), row) in row_starts
        .sources()
        .zip(packed.chunks_exact_mut(bytes_per_row))
    {
        let (block, offset) = (start / block_bits, start % block_bits);
        let wanted = (offset + num_bits).div_ceil(32);
        if held != Some((key, block)) || filled < wanted {
            filled = wanted.next_multiple_of(kind.block_words());
            let key_words = &source[key * width..][..width];
            Stream::at_block(kind, key_words, origin + block as u128).fill(&mut words[..filled]);
            for (chunk, word) in stream_bytes.chunks_exact_mut(4).zip(&words[..filled]) {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            held = Some((key, block));
        }
        // Output byte `j` is the eight stream bits from `offset + 8 * j`.
        let (first, shift) = (offset / 8, offset % 8);
        let pairs = stream_bytes[first..=first + bytes_per_row].windows(2);
        for (byte, pair) in row.iter_mut().zip(pairs) {
            *byte = (u16::from_le_bytes([pair[0], pair[1]]) >> shift) as u8;
        }
        row[bytes_per_row - 1] &= final_byte_mask;
    }
    BitTensor::new(packed, layout.shape.clone())
}

/// Draw one value per output position by sampling `distribution` from a stretch of the key's
/// stream reserved for that position.
///
/// Each position gets its own stretch, `stride` blocks long, so two positions never share words.
/// The one exception is a draw that needs more than its whole stretch: it would spill into the
/// next position's, so `stride` is chosen large enough to make that very unlikely
fn sample_substreams<T: Clone, D: Distribution<T>>(
    keys: &KeyTensor,
    layout: &Layout,
    stride: usize,
    distribution: &D,
) -> ArcArrayD<T> {
    let kind = keys.kind();
    let width = kind.key_words();
    let source = flat_key_words(keys);
    let values: Vec<T> = layout
        .sources()
        .map(|(which, position)| {
            let key = &source[which * width..][..width];
            let mut stream = Stream::at_substream(kind, key, position, stride);
            distribution.sample(stream.as_rng())
        })
        .collect();
    ndarray::ArrayD::from_shape_vec(IxDyn(&layout.shape), values)
        .expect("one value per output position")
        .into_shared()
}

/// How many blocks [`UniformInt`] reserves for each value it draws.
///
/// See [`Stream::at_substream`] for how a stride is chosen. An attempt of `Uniform<i64>` takes
/// two words, so at four words per block this holds 512 attempts. Each attempt is rejected with
/// probability under 1/2, so a draw overruns its substream with probability under `2^-512`.
const UNIFORM_INT_STRIDE: usize = 1 << 8;

/// Draw integers uniformly from an inclusive range.
#[derive(Debug, Clone)]
pub struct UniformInt {
    dtype: DType,
    shape: Vec<usize>,
    low: i128,
    high: i128,
}

impl UniformInt {
    /// Construct a `UniformInt` op drawing `shape` values of `dtype` from `low..=high` per key.
    ///
    /// Returns [`RandomOpError::NotInteger`] unless `dtype` is an integer dtype,
    /// [`RandomOpError::BoundOutOfRange`] if a bound is not a value of `dtype`, and
    /// [`RandomOpError::EmptyRange`] if `low` exceeds `high`.
    pub fn new(
        dtype: DType,
        shape: Vec<usize>,
        low: i128,
        high: i128,
    ) -> Result<Self, RandomOpError> {
        let Some((min, max)) = int_range(dtype) else {
            return Err(RandomOpError::NotInteger { dtype });
        };
        for bound in [low, high] {
            if !(min..=max).contains(&bound) {
                return Err(RandomOpError::BoundOutOfRange { dtype, bound });
            }
        }
        if low > high {
            return Err(RandomOpError::EmptyRange { low, high });
        }
        Ok(Self {
            dtype,
            shape,
            low,
            high,
        })
    }

    /// Return the dtype of the values drawn.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Return the shape of the values drawn per key.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the inclusive bounds values are drawn from.
    pub fn range(&self) -> (i128, i128) {
        (self.low, self.high)
    }

    /// Draw one value of `T` from `low..=high` at each output position.
    fn sample<T>(&self, keys: &KeyTensor, layout: &Layout) -> ArcArrayD<T>
    where
        T: SampleUniform + Clone + TryFrom<i128, Error = TryFromIntError>,
    {
        let bound = |b: i128| T::try_from(b).expect("the constructor checked the bounds");
        let range = rand::distr::Uniform::new_inclusive(bound(self.low), bound(self.high))
            .expect("low <= high is checked in the constructor");
        sample_substreams(keys, layout, UNIFORM_INT_STRIDE, &range)
    }
}

/// Return the smallest and largest values of `dtype`, or `None` unless `dtype` is an integer dtype.
fn int_range(dtype: DType) -> Option<(i128, i128)> {
    match dtype {
        DType::U8 => Some((0, u8::MAX.into())),
        DType::U16 => Some((0, u16::MAX.into())),
        DType::U32 => Some((0, u32::MAX.into())),
        DType::U64 => Some((0, u64::MAX.into())),
        DType::I8 => Some((i8::MIN.into(), i8::MAX.into())),
        DType::I16 => Some((i16::MIN.into(), i16::MAX.into())),
        DType::I32 => Some((i32::MIN.into(), i32::MAX.into())),
        DType::I64 => Some((i64::MIN.into(), i64::MAX.into())),
        DType::Bit
        | DType::F32
        | DType::F64
        | DType::C64
        | DType::C128
        | DType::Key(_)
        | DType::Pauli => None,
    }
}

impl ProgramOp for UniformInt {
    type Error = RandomOpError;

    fn name(&self) -> &str {
        "uniform_int"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn arity(&self) -> usize {
        1
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }
    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        crate::unpack_operands!(self, inputs, [x]);
        let (kind, batch) = key_type(x)?;
        check_substreams(kind, &self.shape, UNIFORM_INT_STRIDE)?;
        Ok(vec![TensorType {
            dtype: self.dtype,
            shape: broadcast_dims(batch, &dim_shape(&self.shape))?,
        }])
    }
    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        crate::unpack_operands!(self, args, [x]);
        let keys = key_operand(x)?;
        let layout = Layout::new(keys, &self.shape)?;
        Ok(vec![match self.dtype {
            DType::U8 => Tensor::U8(self.sample(keys, &layout)),
            DType::U16 => Tensor::U16(self.sample(keys, &layout)),
            DType::U32 => Tensor::U32(self.sample(keys, &layout)),
            DType::U64 => Tensor::U64(self.sample(keys, &layout)),
            DType::I8 => Tensor::I8(self.sample(keys, &layout)),
            DType::I16 => Tensor::I16(self.sample(keys, &layout)),
            DType::I32 => Tensor::I32(self.sample(keys, &layout)),
            DType::I64 => Tensor::I64(self.sample(keys, &layout)),
            dtype => unreachable!("the constructor rejects {dtype}"),
        }])
    }
}

/// What a [`RandomOpError::CounterExhausted`] count is measured in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CounterUnit {
    Blocks,
    Substreams,
}

impl std::fmt::Display for CounterUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CounterUnit::Blocks => write!(f, "blocks"),
            CounterUnit::Substreams => write!(f, "substreams"),
        }
    }
}

/// Errors returned by the random ops.
#[derive(Debug, Error)]
pub enum RandomOpError {
    /// The operand is not a key.
    #[error("expected a key operand, got {actual}")]
    KeyType { actual: TensorType },
    /// The dtype has no standard uniform distribution.
    #[error(
        "{dtype} has no standard uniform distribution: expected Bit, Pauli, an integer, F32 or F64"
    )]
    NoStandardUniform { dtype: DType },
    /// The dtype is not an integer dtype.
    #[error("{dtype} is not an integer dtype")]
    NotInteger { dtype: DType },
    /// A bound is not a value of the dtype.
    #[error("the bound {bound} is out of range for {dtype}")]
    BoundOutOfRange { dtype: DType, bound: i128 },
    /// The range holds no values.
    #[error("the range {low}..={high} is empty")]
    EmptyRange { low: i128, high: i128 },
    /// The payload needs more blocks than the counter can address.
    #[error("{kind} has {afforded} {unit} but this payload needs {needed}")]
    CounterExhausted {
        kind: PrngKind,
        unit: CounterUnit,
        needed: u128,
        afforded: u128,
    },
    /// A tensor operation failed.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

#[cfg(test)]
mod test {
    use super::*;
    use rand::distr::StandardUniform;

    /// Return a tensor of `shape` keys laid out row-major.
    fn keys_of(shape: &[usize], key_words: Vec<u32>) -> Tensor {
        let kind = PrngKind::Philox4x32;
        Tensor::Key(KeyTensor::new(kind, key_words_array(shape, kind, key_words)).unwrap())
    }

    /// Return a tensor of `shape` distinct keys, numbered from `first`.
    fn numbered_keys(shape: &[usize], first: u32) -> Tensor {
        let count: usize = shape.iter().product();
        let key_words = (0..count as u32)
            .flat_map(|i| [first + 2 * i, first + 2 * i + 1])
            .collect();
        keys_of(shape, key_words)
    }

    /// Return a single key, distinct for each `label`.
    fn key_from(label: u32) -> Tensor {
        keys_of(&[], vec![label, label.wrapping_mul(2_654_435_761)])
    }

    /// Return the `U32` words a tensor holds.
    fn words_of(tensor: &Tensor) -> Vec<u32> {
        let Tensor::U32(array) = tensor else {
            panic!("expected U32, got {}", tensor.dtype())
        };
        array.iter().copied().collect()
    }

    /// Return the `I64` values a tensor holds.
    fn ints_of(tensor: &Tensor) -> Vec<i64> {
        let Tensor::I64(array) = tensor else {
            panic!("expected I64, got {}", tensor.dtype())
        };
        array.iter().copied().collect()
    }

    #[test]
    fn test_names_arities_and_builtin_eval() {
        for (op, name, arity) in [
            (
                &Entropy::new(PrngKind::Philox4x32, vec![])
                    as &dyn ProgramOp<Error = RandomOpError>,
                "qiskit.entropy",
                0,
            ),
            (&Split::new(vec![]), "qiskit.split", 1),
            (
                &Uniform::new(DType::U32, vec![]).unwrap(),
                "qiskit.uniform",
                1,
            ),
            (
                &UniformInt::new(DType::I64, vec![], 0, 9).unwrap(),
                "qiskit.uniform_int",
                1,
            ),
        ] {
            assert_eq!(op.full_name(), name);
            assert_eq!(op.arity(), arity, "for {name}");
            assert!(op.has_builtin_eval(), "for {name}");
        }
    }

    #[test]
    fn test_infer_broadcasts_the_batch_against_the_payload_shape() {
        let key_type = |shape: Vec<Dim>| TensorType {
            dtype: DType::Key(PrngKind::Philox4x32),
            shape,
        };

        // A batch of keys and a payload shape broadcast, right-aligned.
        assert_eq!(
            Uniform::new(DType::U32, vec![4])
                .unwrap()
                .infer_output_types(&[key_type(dim_shape([3, 1]))])
                .unwrap(),
            vec![TensorType {
                dtype: DType::U32,
                shape: dim_shape([3, 4]),
            }]
        );
        // A split keeps the key dtype, and a uniform_int draw has the op's dtype.
        assert_eq!(
            Split::new(vec![3])
                .infer_output_types(&[key_type(vec![])])
                .unwrap(),
            vec![key_type(dim_shape([3]))]
        );
        assert_eq!(
            UniformInt::new(DType::U16, vec![2], 0, 5)
                .unwrap()
                .infer_output_types(&[key_type(vec![])])
                .unwrap(),
            vec![TensorType {
                dtype: DType::U16,
                shape: dim_shape([2]),
            }]
        );
    }

    #[test]
    fn test_a_word_is_addressed_by_its_flat_position() {
        // The word at flat index i is lane i % 4 of block i / 4, whatever shape it sits in. This
        // is checked against the library's own block function rather than against our output.
        let key = key_from(11);
        let flat = words_of(
            &Uniform::new(DType::U32, vec![8])
                .unwrap()
                .eval(std::slice::from_ref(&key))
                .unwrap()[0],
        );
        let nested = words_of(
            &Uniform::new(DType::U32, vec![2, 4])
                .unwrap()
                .eval(std::slice::from_ref(&key))
                .unwrap()[0],
        );
        assert_eq!(flat, nested, "the shape does not move a word");

        let key_words: Vec<u32> = key.keys().unwrap().words().iter().copied().collect();
        let key_pair = [key_words[0], key_words[1]];
        for (index, &word) in flat.iter().enumerate() {
            // A draw starts at block zero, and the block counter maps to Philox's four counter
            // words little-endian.
            let block = rand_philox::philox4x32_10([(index / 4) as u32, 0, 0, 0], key_pair);
            assert_eq!(word, block[index % 4], "at flat index {index}");
        }
    }

    #[test]
    fn test_distinct_keys_give_distinct_words_and_equal_keys_agree() {
        // A [3, 1] batch of keys against a [4] payload gives each key its own row of four words.
        let op = Uniform::new(DType::U32, vec![4]).unwrap();
        let rows_of = |keys: Tensor| words_of(&op.eval(&[keys]).unwrap()[0]);

        let distinct = rows_of(numbered_keys(&[3, 1], 100));
        let rows: Vec<&[u32]> = distinct.chunks(4).collect();
        assert_ne!(rows[0], rows[1]);
        assert_ne!(rows[1], rows[2]);

        // Equal keys produce identical rows, which is what makes an extent-1 axis mean "shared".
        let equal = rows_of(keys_of(&[3, 1], vec![5, 6, 5, 6, 5, 6]));
        let rows: Vec<&[u32]> = equal.chunks(4).collect();
        assert_eq!(rows[0], rows[1]);
        assert_eq!(rows[1], rows[2]);
    }

    /// Known-answer vectors for philox4x32-10, from Random123's `tests/kat_vectors`.
    ///
    /// Each row is a counter, a key, and the four words the block function yields. These pin the
    /// protocol itself, so a change of generator crate or of our counter convention is caught here
    /// rather than by a downstream test asserting against whatever we happen to produce.
    const PHILOX4X32_10_KAT: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
        (
            [0, 0, 0, 0],
            [0, 0],
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
        ),
        (
            [0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
            [0xffffffff, 0xffffffff],
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
        ),
        (
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0],
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
        ),
    ];

    #[test]
    fn test_the_block_function_matches_the_published_vectors() {
        for (counter, key, expected) in PHILOX4X32_10_KAT {
            assert_eq!(
                rand_philox::philox4x32_10(counter, key),
                expected,
                "for counter {counter:08x?} and key {key:08x?}"
            );
        }
    }

    #[test]
    fn test_every_dtype_reads_the_same_bits() {
        // One stream, read by every dtype. A U64 is two words low-first, a U16 or U8 is a slice of
        // one word from its low end, and a Bit is one bit, so every narrower dtype has to agree
        // with U32 on the bits they share. A signed integer has the bits of the unsigned integer
        // of its width, and a float is `StandardUniform`'s mapping of them.
        let key = key_from(55);
        let draw = |dtype: DType, count: usize| {
            Uniform::new(dtype, vec![count])
                .unwrap()
                .eval(std::slice::from_ref(&key))
                .unwrap()
                .remove(0)
        };

        let words = words_of(&draw(DType::U32, 4));

        let Tensor::U64(wide) = draw(DType::U64, 2) else {
            panic!("expected U64")
        };
        for (i, &value) in wide.iter().enumerate() {
            let expected = (words[2 * i] as u64) | ((words[2 * i + 1] as u64) << 32);
            assert_eq!(value, expected, "U64 {i} is two words, low word first");
        }

        let Tensor::U16(narrow) = draw(DType::U16, 4) else {
            panic!("expected U16")
        };
        for (i, &value) in narrow.iter().enumerate() {
            let expected = (words[i / 2] >> (16 * (i % 2))) as u16;
            assert_eq!(value, expected, "U16 {i} is half a word");
        }

        let Tensor::U8(bytes) = draw(DType::U8, 8) else {
            panic!("expected U8")
        };
        for (i, &value) in bytes.iter().enumerate() {
            let expected = (words[i / 4] >> (8 * (i % 4))) as u8;
            assert_eq!(value, expected, "U8 {i} is a byte, low byte first");
        }

        let Tensor::Bit(bits) = draw(DType::Bit, 64) else {
            panic!("expected Bit")
        };
        for (i, value) in bits.to_bool_vec().into_iter().enumerate() {
            let expected = (words[i / 32] >> (i % 32)) & 1 == 1;
            assert_eq!(value, expected, "bit {i} is LSB-first within a word");
        }

        let Tensor::I64(signed) = draw(DType::I64, 2) else {
            panic!("expected I64")
        };
        assert!(signed.iter().zip(&wide).all(|(&s, &u)| s == u as i64));
        let Tensor::I32(signed) = draw(DType::I32, 4) else {
            panic!("expected I32")
        };
        assert!(signed.iter().zip(&words).all(|(&s, &u)| s == u as i32));
        let Tensor::I16(signed) = draw(DType::I16, 4) else {
            panic!("expected I16")
        };
        assert!(signed.iter().zip(&narrow).all(|(&s, &u)| s == u as i16));
        let Tensor::I8(signed) = draw(DType::I8, 8) else {
            panic!("expected I8")
        };
        assert!(signed.iter().zip(&bytes).all(|(&s, &u)| s == u as i8));

        let Tensor::F64(reals) = draw(DType::F64, 2) else {
            panic!("expected F64")
        };
        for (i, (&value, &bits)) in reals.iter().zip(&wide).enumerate() {
            let expected: f64 = StandardUniform.sample(&mut Fixed(bits));
            assert_eq!(value, expected, "F64 {i}");
        }
        let Tensor::F32(reals) = draw(DType::F32, 4) else {
            panic!("expected F32")
        };
        for (i, (&value, &word)) in reals.iter().zip(&words).enumerate() {
            let expected: f32 = StandardUniform.sample(&mut Fixed(word.into()));
            assert_eq!(value, expected, "F32 {i}");
        }
    }

    #[test]
    fn test_uniform_refuses_a_dtype_with_no_standard_uniform() {
        for dtype in [DType::C64, DType::C128, DType::Key(PrngKind::Philox4x32)] {
            let Err(error) = Uniform::new(dtype, vec![2]) else {
                panic!("{dtype} has no standard uniform distribution")
            };
            assert!(matches!(
                error,
                RandomOpError::NoStandardUniform { dtype: reported } if reported == dtype
            ));
        }
    }

    #[test]
    fn test_the_dtype_reaches_the_output_type() {
        let key_type = TensorType {
            dtype: DType::Key(PrngKind::Philox4x32),
            shape: vec![],
        };
        for dtype in [
            DType::Bit,
            DType::Pauli,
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
        ] {
            assert_eq!(
                Uniform::new(dtype, vec![3])
                    .unwrap()
                    .infer_output_types(std::slice::from_ref(&key_type))
                    .unwrap(),
                vec![TensorType {
                    dtype,
                    shape: dim_shape([3]),
                }]
            );
        }
    }

    #[test]
    fn test_the_batch_and_the_payload_shape_broadcast() {
        // The key batch and the payload shape broadcast against each other, so the two may share
        // axes. A [2] batch against a payload of [2] gives two outputs, not four.
        let keys = keys_of(&[2], vec![10, 11, 20, 21]);
        let draw = Uniform::new(DType::U32, vec![2]).unwrap();
        assert_eq!(
            draw.infer_output_types(&[keys.tensor_type()]).unwrap()[0].shape,
            dim_shape([2])
        );
        let drawn = draw.eval(std::slice::from_ref(&keys)).unwrap();
        assert_eq!(drawn[0].shape(), &[2], "eval agrees with inference");

        // On the diagonal, output i reads key i at payload index i, so it is not key i's first
        // value. `test_a_draw_follows_the_documented_semantics` pins the rule itself; this only
        // records that the two indices move together here.
        let first_values = words_of(
            &Uniform::new(DType::U32, vec![1])
                .unwrap()
                .eval(&[keys_of(&[2], vec![10, 11, 20, 21])])
                .unwrap()[0],
        );
        let diagonal = words_of(&drawn[0].clone());
        assert_eq!(diagonal[0], first_values[0], "output 0 is payload index 0");
        assert_ne!(diagonal[1], first_values[1], "output 1 is payload index 1");

        // Every op agrees on the layout.
        for op in [
            &Split::new(vec![2]) as &dyn ProgramOp<Error = RandomOpError>,
            &Uniform::new(DType::Bit, vec![2]).unwrap(),
            &Uniform::new(DType::Pauli, vec![2]).unwrap(),
            &UniformInt::new(DType::I64, vec![2], 0, 7).unwrap(),
        ] {
            let inferred = op
                .infer_output_types(&[keys.tensor_type()])
                .unwrap()
                .remove(0);
            let evaluated = op.eval(std::slice::from_ref(&keys)).unwrap().remove(0);
            assert!(
                evaluated.matches(&inferred),
                "{} inferred {inferred} and produced {}",
                op.full_name(),
                evaluated.tensor_type()
            );
        }
    }

    #[test]
    fn test_a_shared_key_axis_gives_every_output_the_same_value() {
        // An extent-one batch axis means the key is shared along it, so a [1] key against a [4]
        // payload draws four values from one stream, and a [4] batch against a [1] payload draws
        // one value from each of four streams.
        let shared = words_of(
            &Uniform::new(DType::U32, vec![4])
                .unwrap()
                .eval(&[keys_of(&[1], vec![3, 4])])
                .unwrap()[0],
        );
        assert_eq!(shared.len(), 4);
        assert_eq!(
            shared,
            words_of(
                &Uniform::new(DType::U32, vec![4])
                    .unwrap()
                    .eval(&[keys_of(&[], vec![3, 4])])
                    .unwrap()[0]
            ),
            "a batch of one is the same as no batch"
        );

        let per_key = words_of(
            &Uniform::new(DType::U32, vec![1])
                .unwrap()
                .eval(&[numbered_keys(&[4], 50)])
                .unwrap()[0],
        );
        assert_eq!(per_key.len(), 4);
        assert_eq!(
            per_key.iter().collect::<hashbrown::HashSet<_>>().len(),
            4,
            "four distinct keys give four distinct values"
        );
    }

    /// Project a flat output index onto `shape`'s axes, as the module documentation defines it.
    ///
    /// Written out independently of [`Layout`], so that the two agreeing is evidence rather than a
    /// restatement.
    fn project(out: &[usize], position: usize, shape: &[usize]) -> usize {
        let offset = out.len() - shape.len();
        let mut strides = vec![0usize; out.len()];
        let mut stride = 1;
        for axis in (0..shape.len()).rev() {
            strides[offset + axis] = if shape[axis] == 1 { 0 } else { stride };
            stride *= shape[axis];
        }
        let mut remaining = position;
        let mut index = 0;
        for axis in (0..out.len()).rev() {
            index += (remaining % out[axis]) * strides[axis];
            remaining /= out[axis];
        }
        index
    }

    #[test]
    fn test_a_draw_follows_the_documented_semantics() {
        // The module documents three properties, and this checks all of them against a reference
        // written from the prose: the output shape, the two projections, and where the payload
        // index sits in the counter. The diagonal cases are the ones a per-key draw gets wrong.
        let kind = PrngKind::Philox4x32;
        for (batch, payload) in [
            (vec![], vec![8]),
            (vec![1], vec![4]),
            (vec![3, 1], vec![4]),
            (vec![2, 1], vec![2]),
            (vec![4], vec![4]),
            (vec![6], vec![6]),
        ] {
            let count = batch.iter().product::<usize>().max(1);
            let words: Vec<u32> = (0..(2 * count) as u32).map(|w| w + 100).collect();
            let keys = Tensor::Key(
                KeyTensor::new(kind, key_words_array(&batch, kind, words.clone())).unwrap(),
            );
            let op = Uniform::new(DType::U32, payload.clone()).unwrap();

            // Property 1: the output shape is the broadcast of the two.
            let out = broadcast_shape(&batch, &payload).unwrap();
            let drawn = words_of(&op.eval(std::slice::from_ref(&keys)).unwrap()[0]);
            assert_eq!(drawn.len(), out.iter().product::<usize>());

            for (position, &word) in drawn.iter().enumerate() {
                // Property 2: the value depends on exactly these two indices.
                let key_index = project(&out, position, &batch);
                let payload_index = project(&out, position, &payload);
                // Property 3: the key index picks the key, and the payload index picks the
                // counter position.
                let key = [words[key_index * 2], words[key_index * 2 + 1]];
                let counter = [(payload_index / 4) as u32, 0, 0, 0];
                assert_eq!(
                    word,
                    rand_philox::philox4x32_10(counter, key)[payload_index % 4],
                    "B={batch:?} S={payload:?} at output {position}"
                );
            }
        }
    }

    /// Return pairs of a key batch shape and a payload shape, each with whether every row reads
    /// consecutive values of one key.
    ///
    /// The rows start mid-byte, span several blocks, share a block, cross a block boundary and
    /// switch keys. A layout whose rows read consecutive values of one key is copied from the
    /// stream a byte at a time rather than a value at a time.
    fn row_configurations() -> [(Vec<usize>, Vec<usize>, bool); 12] {
        [
            (vec![], vec![], false),
            (vec![], vec![64], true),
            (vec![], vec![5, 11], true),
            (vec![], vec![3, 300], true),
            (vec![], vec![4, 100], true),
            (vec![], vec![200, 3], true),
            (vec![4, 1], vec![6], true),
            (vec![2, 1], vec![3, 1, 20], true),
            (vec![3], vec![3], false),
            (vec![4], vec![1], false),
            (vec![], vec![0, 5], true),
            (vec![], vec![5, 0], true),
        ]
    }

    #[test]
    fn test_bit_draw_configurations() {
        // Bit `p` of a key's stream is bit `p % 32` of word `p / 32`.
        let kind = PrngKind::Philox4x32;
        for (batch, payload, consecutive) in row_configurations() {
            let count = batch.iter().product::<usize>();
            let words: Vec<u32> = (0..(2 * count) as u32).map(|w| w + 100).collect();
            let keys = KeyTensor::new(kind, key_words_array(&batch, kind, words.clone())).unwrap();
            assert_eq!(
                Layout::new(&keys, &payload).unwrap().row_starts().is_some(),
                consecutive,
                "B={batch:?} S={payload:?}"
            );

            let Tensor::Bit(drawn) = Uniform::new(DType::Bit, payload.clone())
                .unwrap()
                .eval(&[Tensor::Key(keys)])
                .unwrap()
                .remove(0)
            else {
                panic!("expected Bit")
            };
            let out = broadcast_shape(&batch, &payload).unwrap();
            assert_eq!(drawn.shape(), out);
            for (position, bit) in drawn.to_bool_vec().into_iter().enumerate() {
                let key_index = project(&out, position, &batch);
                let payload_index = project(&out, position, &payload);
                let key = [words[key_index * 2], words[key_index * 2 + 1]];
                let counter = [(payload_index / 128) as u32, 0, 0, 0];
                let word = rand_philox::philox4x32_10(counter, key)[payload_index % 128 / 32];
                assert_eq!(
                    bit,
                    (word >> (payload_index % 32)) & 1 == 1,
                    "B={batch:?} S={payload:?} at output {position}"
                );
            }
        }
    }

    #[test]
    fn test_pauli_draw_configurations() {
        // The `x` bit of Pauli `p` is bit `p` of a key's stream, and its `z` bit is bit `p` from
        // block `2^127` on, halfway through philox's counter. The origin is written out, rather
        // than read from `pauli_z_origin`, to pin the stream format.
        let kind = PrngKind::Philox4x32;
        for (batch, payload, _) in row_configurations() {
            let count = batch.iter().product::<usize>();
            let words: Vec<u32> = (0..(2 * count) as u32).map(|w| w + 100).collect();
            let keys = KeyTensor::new(kind, key_words_array(&batch, kind, words.clone())).unwrap();
            let stream_bit = |key_index: usize, origin: u128, bit: usize| {
                let key = [words[key_index * 2], words[key_index * 2 + 1]];
                let block = origin + (bit / 128) as u128;
                let counter = [0, 32, 64, 96].map(|shift| (block >> shift) as u32);
                let word = rand_philox::philox4x32_10(counter, key)[bit % 128 / 32];
                (word >> (bit % 32)) & 1 == 1
            };

            let Tensor::Pauli(drawn) = Uniform::new(DType::Pauli, payload.clone())
                .unwrap()
                .eval(&[Tensor::Key(keys)])
                .unwrap()
                .remove(0)
            else {
                panic!("expected Pauli")
            };
            let out = broadcast_shape(&batch, &payload).unwrap();
            assert_eq!(drawn.shape(), out);
            let (x, z) = (drawn.x().to_bool_vec(), drawn.z().to_bool_vec());
            for position in 0..out.iter().product() {
                let key_index = project(&out, position, &batch);
                let payload_index = project(&out, position, &payload);
                assert_eq!(
                    (x[position], z[position]),
                    (
                        stream_bit(key_index, 0, payload_index),
                        stream_bit(key_index, 1 << 127, payload_index)
                    ),
                    "B={batch:?} S={payload:?} at output {position}"
                );
            }
        }
    }

    #[test]
    fn test_a_bounded_key_batch_flows_through() {
        // A key operand's axis may be bounded, since its true size arrives with the operand. The
        // result carries the bound, and evaluation reads the size the keys actually have. A
        // payload axis is never bounded, because an op holds its payload shape as sizes.
        let shots = Dim::Bounded { max: 8 };
        let op = Uniform::new(DType::U32, vec![4]).unwrap();
        let operand = TensorType {
            dtype: DType::Key(PrngKind::Philox4x32),
            shape: vec![shots, Dim::Fixed(1)],
        };
        assert_eq!(
            op.infer_output_types(std::slice::from_ref(&operand))
                .unwrap(),
            vec![TensorType {
                dtype: DType::U32,
                shape: vec![shots, Dim::Fixed(4)],
            }]
        );

        let drawn = op.eval(&[numbered_keys(&[3, 1], 0)]).unwrap();
        assert_eq!(
            drawn[0].shape(),
            &[3, 4],
            "three keys within a bound of eight"
        );
        assert!(drawn[0].matches(&op.infer_output_types(&[operand]).unwrap()[0]));
    }

    #[test]
    fn test_a_key_is_single_use() {
        // A value is a function of its key and its position, so two ops drawing from one key
        // read the same blocks.
        let key = key_from(7);
        let children: Vec<u32> = Split::new(vec![3])
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
            .keys()
            .unwrap()
            .words()
            .iter()
            .copied()
            .collect();
        let drawn = words_of(
            &Uniform::new(DType::U32, vec![6])
                .unwrap()
                .eval(std::slice::from_ref(&key))
                .unwrap()[0],
        );
        assert_eq!(
            children, drawn,
            "a split and a draw from one key read the same words"
        );

        // Each op addresses from block zero.
        let key_pair = {
            let words: Vec<u32> = key.keys().unwrap().words().iter().copied().collect();
            [words[0], words[1]]
        };
        let mut stream = Philox::new(key_pair, 0);
        let mut first = [0u32; 4];
        stream.fill_u32(&mut first);
        assert_eq!(&drawn[..4], &first, "a draw starts at block zero");

        // A derived key drives a stream independent of the parent's and of its siblings'.
        let derived = Split::new(vec![2])
            .eval(std::slice::from_ref(&key))
            .unwrap();
        let from_child = |index: usize| {
            let kind = PrngKind::Philox4x32;
            let words: Vec<u32> = derived[0].keys().unwrap().words().iter().copied().collect();
            let one = Tensor::Key(
                KeyTensor::new(
                    kind,
                    key_words_array(&[], kind, words[index * 2..index * 2 + 2].to_vec()),
                )
                .unwrap(),
            );
            words_of(
                &Uniform::new(DType::U32, vec![4])
                    .unwrap()
                    .eval(&[one])
                    .unwrap()[0],
            )
        };
        assert_ne!(from_child(0), from_child(1));
        assert_ne!(from_child(0), drawn[..4].to_vec());
    }

    #[test]
    fn test_a_counter_too_narrow_for_the_payload_is_refused_at_inference() {
        // A payload shape is fixed when the program is built, and the key's batch shape never
        // enters the counter, so a payload a key cannot afford is refused during inference.
        let kind = PrngKind::Philox4x32;

        // Philox's counter affords more positions than `usize` holds, so no payload exhausts it.
        assert_eq!(
            substreams(kind, UNIFORM_INT_STRIDE),
            None,
            "2^128 / 2^8 exceeds usize"
        );
        assert_eq!(kind.blocks(), None, "2^128 blocks exceeds usize");

        // So the largest payload a shape can express is admitted.
        let operand = TensorType {
            dtype: DType::Key(kind),
            shape: vec![],
        };
        let huge = vec![usize::MAX];
        for op in [
            &UniformInt::new(DType::I64, huge.clone(), 0, 5).unwrap()
                as &dyn ProgramOp<Error = RandomOpError>,
            &Uniform::new(DType::U64, huge.clone()).unwrap(),
            &Split::new(huge),
        ] {
            assert!(
                op.infer_output_types(std::slice::from_ref(&operand))
                    .is_ok(),
                "{} refused a payload Philox affords",
                op.full_name()
            );
        }
    }

    #[test]
    fn test_a_block_holds_every_value_that_fits_in_it() {
        // The capacity count is what a draw actually consumes, so it has to agree with the
        // packing `eval` uses. Counting a word per value instead would charge a Bit payload 32
        // blocks where it takes one, which no Philox payload is large enough to expose.
        let kind = PrngKind::Philox4x32;
        let block_bits = 32 * kind.block_words();
        for dtype in [DType::Bit, DType::U8, DType::U16, DType::U32, DType::U64] {
            let bits = bits_per_value(dtype).unwrap();
            let per_block = block_bits / bits;

            // A payload filling one block exactly takes one, and one value more takes two.
            assert_eq!(
                blocks_needed(kind, &[per_block], bits),
                1,
                "{per_block} {dtype} values are one block"
            );
            assert_eq!(
                blocks_needed(kind, &[per_block + 1], bits),
                2,
                "{dtype} past a block boundary"
            );
        }

        // A derived key is whole words, so a Philox key is two of the four in a block.
        assert_eq!(blocks_needed(kind, &[2], 32 * kind.key_words()), 1);
        assert_eq!(blocks_needed(kind, &[3], 32 * kind.key_words()), 2);

        // The product saturates rather than wrapping, so a huge payload stays huge. Two
        // `usize::MAX` axes still fit in a `u128`, so it takes three to reach the ceiling.
        assert_eq!(
            blocks_needed(kind, &[usize::MAX; 3], 1),
            u128::MAX.div_ceil(block_bits as u128)
        );

        // A payload whose bit total overflows `u128` still reports its true block count, which a
        // wide enough counter affords. Saturating the bit total first would divide `u128::MAX`
        // back down to a count well inside the counter.
        assert_eq!(
            blocks_needed(kind, &[1usize << 63, 1 << 63], 64),
            1u128 << 125,
            "2^126 values of 64 bits are 2^125 blocks of 128 bits"
        );
    }

    #[test]
    fn test_a_stream_is_addressed_by_block_and_by_substream() {
        // A block index and a substream index are the only two ways a stream is opened, and each
        // protocol widens them to its own counter. Both are checked against the block function,
        // so neither depends on how a counter is represented.
        let kind = PrngKind::Philox4x32;
        let key = [0x1234_5678u32, 0x9abc_def0];
        let block_of = |stream: &mut Stream| {
            let mut words = vec![0u32; kind.block_words()];
            stream.fill(&mut words);
            words
        };

        for block in [0usize, 1, 2, 4095, 4096] {
            assert_eq!(
                block_of(&mut Stream::at_block(kind, &key, block as u128)),
                rand_philox::philox4x32_10([block as u32, 0, 0, 0], key),
                "at block {block}"
            );
        }

        // An output's substream starts a stride of blocks past the previous one's, for whatever
        // stride its sampler chose.
        for stride in [1usize, 8, UNIFORM_INT_STRIDE] {
            for output in [0usize, 1, 2] {
                assert_eq!(
                    block_of(&mut Stream::at_substream(kind, &key, output, stride)),
                    block_of(&mut Stream::at_block(kind, &key, (output * stride) as u128)),
                    "substream {output} of stride {stride}"
                );
            }
        }
    }

    #[test]
    fn test_a_split_key_drives_an_independent_stream() {
        let split = Split::new(vec![3]).eval(&[key_from(99)]).unwrap();
        let keys = split[0].keys().unwrap();
        assert_eq!(keys.shape(), &[3]);

        // Each derived key is usable as a key, and the three streams differ.
        let source = flat_key_words(keys);
        let draws: Vec<Vec<u32>> = source
            .chunks(keys.kind().key_words())
            .map(|key_words| {
                let one = Tensor::Key(
                    KeyTensor::new(
                        keys.kind(),
                        key_words_array(&[], keys.kind(), key_words.to_vec()),
                    )
                    .unwrap(),
                );
                words_of(
                    &Uniform::new(DType::U32, vec![4])
                        .unwrap()
                        .eval(&[one])
                        .unwrap()[0],
                )
            })
            .collect();
        assert_ne!(draws[0], draws[1]);
        assert_ne!(draws[1], draws[2]);
        assert_ne!(draws[0], draws[2]);
    }

    #[test]
    fn test_uniform_int_honours_its_range() {
        // The bounds are inclusive, and a single-value range is constant.
        let key = key_from(3);
        let drawn = |low, high| {
            ints_of(
                &UniformInt::new(DType::I64, vec![64], low, high)
                    .unwrap()
                    .eval(std::slice::from_ref(&key))
                    .unwrap()[0],
            )
        };
        let samples = drawn(-5, 5);
        assert!(samples.iter().all(|&v| (-5..=5).contains(&v)));
        assert!(
            samples.contains(&-5) || samples.contains(&5),
            "the bounds are reachable"
        );
        assert_eq!(drawn(7, 7), vec![7; 64]);

        // An empty range is refused.
        let error = UniformInt::new(DType::I64, vec![2], 5, 4).unwrap_err();
        assert!(matches!(
            error,
            RandomOpError::EmptyRange { low: 5, high: 4 }
        ));
    }

    #[test]
    fn test_uniform_int_draws_every_integer_dtype() {
        // Each dtype is drawn over its full range, so every dtype accepts its own extremes.
        let key = key_from(17);
        for (dtype, low, high) in [
            (DType::U8, 0, u8::MAX.into()),
            (DType::U16, 0, u16::MAX.into()),
            (DType::U32, 0, u32::MAX.into()),
            (DType::U64, 0, u64::MAX.into()),
            (DType::I8, i8::MIN.into(), i8::MAX.into()),
            (DType::I16, i16::MIN.into(), i16::MAX.into()),
            (DType::I32, i32::MIN.into(), i32::MAX.into()),
            (DType::I64, i64::MIN.into(), i64::MAX.into()),
        ] {
            let op = UniformInt::new(dtype, vec![3], low, high).unwrap();
            let inferred = op
                .infer_output_types(&[key.tensor_type()])
                .unwrap()
                .remove(0);
            assert_eq!(
                inferred,
                TensorType {
                    dtype,
                    shape: dim_shape([3]),
                }
            );
            let drawn = op.eval(std::slice::from_ref(&key)).unwrap().remove(0);
            assert!(drawn.matches(&inferred), "{dtype}");
        }
    }

    #[test]
    fn test_uniform_int_samples_with_the_sampler_of_its_dtype() {
        // A value of `T` is `rand`'s `Uniform<T>` sampled from the value's own substream. The U64
        // range lies above `i64::MAX`.
        let key = key_from(23);
        let key_words: Vec<u32> = key.keys().unwrap().words().iter().copied().collect();
        let substream = |position: usize| {
            Philox::new([key_words[0], key_words[1]], (position as u128) * (1 << 8))
        };

        let Tensor::U8(samples) = &UniformInt::new(DType::U8, vec![6], 3, 200)
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
        else {
            panic!("expected U8")
        };
        let range = rand::distr::Uniform::new_inclusive(3u8, 200).unwrap();
        for (position, &sample) in samples.iter().enumerate() {
            assert_eq!(
                sample,
                range.sample(&mut substream(position)),
                "U8 {position}"
            );
        }

        let low = u64::MAX - 9;
        let Tensor::U64(samples) =
            &UniformInt::new(DType::U64, vec![6], low.into(), u64::MAX.into())
                .unwrap()
                .eval(std::slice::from_ref(&key))
                .unwrap()[0]
        else {
            panic!("expected U64")
        };
        let range = rand::distr::Uniform::new_inclusive(low, u64::MAX).unwrap();
        for (position, &sample) in samples.iter().enumerate() {
            assert_eq!(
                sample,
                range.sample(&mut substream(position)),
                "U64 {position}"
            );
        }
    }

    #[test]
    fn test_uniform_int_rejects_a_dtype_that_is_not_an_integer() {
        for dtype in [
            DType::Bit,
            DType::F32,
            DType::F64,
            DType::C64,
            DType::C128,
            DType::Key(PrngKind::Philox4x32),
            DType::Pauli,
        ] {
            let Err(error) = UniformInt::new(dtype, vec![2], 0, 1) else {
                panic!("{dtype} is not an integer dtype")
            };
            assert!(matches!(
                error,
                RandomOpError::NotInteger { dtype: reported } if reported == dtype
            ));
        }
    }

    #[test]
    fn test_uniform_int_rejects_a_bound_outside_its_dtype() {
        let above_u64 = i128::from(u64::MAX) + 1;
        let below_i64 = i128::from(i64::MIN) - 1;
        for (dtype, low, high, bound) in [
            (DType::U8, 0, 256, 256),
            (DType::U8, -1, 9, -1),
            (DType::I8, -129, 0, -129),
            (DType::I8, 0, 128, 128),
            (DType::U64, 0, above_u64, above_u64),
            (DType::I64, below_i64, 0, below_i64),
        ] {
            let Err(error) = UniformInt::new(dtype, vec![2], low, high) else {
                panic!("{low}..={high} does not fit {dtype}")
            };
            assert!(
                matches!(
                    error,
                    RandomOpError::BoundOutOfRange { dtype: d, bound: b }
                        if d == dtype && b == bound
                ),
                "{dtype} {low}..={high}: got {error:?}"
            );
        }
    }

    #[test]
    fn test_uniform_real_matches_the_block_function() {
        // Each value is `StandardUniform`'s mapping of the bits at its position of the stream. The
        // output is compared with values read from the block function directly, without the op.
        let key = key_from(9);

        let Tensor::F64(reals) = &Uniform::new(DType::F64, vec![7])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
        else {
            panic!("expected F64")
        };
        for (position, &value) in reals.iter().enumerate() {
            assert_eq!(
                value,
                reference_real::<f64>(&key, position),
                "F64 at {position}"
            );
        }

        let Tensor::F32(reals) = &Uniform::new(DType::F32, vec![7])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
        else {
            panic!("expected F32")
        };
        for (position, &value) in reals.iter().enumerate() {
            assert_eq!(
                value,
                reference_real::<f32>(&key, position),
                "F32 at {position}"
            );
        }
    }

    #[test]
    fn test_a_uniform_int_sample_reads_its_own_substream() {
        // Each sample comes from the substream its own position opens. Were positions adjacent
        // blocks instead, a sample would read words belonging to its neighbour, so this compares
        // the op's output against substreams opened independently of it.
        let key = key_from(41);
        let key_words: Vec<u32> = key.keys().unwrap().words().iter().copied().collect();
        let key_pair = [key_words[0], key_words[1]];

        let samples = ints_of(
            &UniformInt::new(DType::I64, vec![6], 0, 2)
                .unwrap()
                .eval(std::slice::from_ref(&key))
                .unwrap()[0],
        );
        let range = rand::distr::Uniform::new_inclusive(0i64, 2).unwrap();
        for (position, &sample) in samples.iter().enumerate() {
            // Spelled out rather than taken from `UNIFORM_INT_STRIDE`, so that a change to the
            // stride has to be made here too rather than passing silently.
            let counter = (position as u128) * (1 << 8);
            assert_eq!(UNIFORM_INT_STRIDE, 1 << 8, "the stride this test assumes");
            let mut substream = Philox::new(key_pair, counter);
            assert_eq!(
                sample,
                range.sample(&mut substream),
                "at position {position}"
            );
        }
        assert!(
            samples.windows(2).any(|w| w[0] != w[1]),
            "every position reading one substream would give one repeated value"
        );
    }

    #[test]
    fn test_entropy_gives_fresh_keys_of_the_payload_shape() {
        let op = Entropy::new(PrngKind::Philox4x32, vec![2, 3]);
        assert_eq!(
            op.infer_output_types(&[]).unwrap(),
            vec![TensorType {
                dtype: DType::Key(PrngKind::Philox4x32),
                shape: dim_shape([2, 3]),
            }]
        );

        let first = op.eval(&[]).unwrap().remove(0);
        assert_eq!(first.shape(), &[2, 3]);
        assert_eq!(first.dtype(), DType::Key(PrngKind::Philox4x32));
        // Two evaluations differ, so no particular value is asserted.
        assert_ne!(first, op.eval(&[]).unwrap().remove(0));

        // The keys need no conversion to be drawn from, and each opens its own stream.
        let draws = words_of(
            &Uniform::new(DType::U32, vec![1])
                .unwrap()
                .eval(&[first])
                .unwrap()[0],
        );
        let distinct: hashbrown::HashSet<u32> = draws.iter().copied().collect();
        assert_eq!(distinct.len(), 6, "each of the six keys differs");
    }

    /// A key whose words are arbitrary, used by the golden-value tests below.
    fn golden_key() -> Tensor {
        keys_of(&[], vec![0xdead_beef, 0x1234_5678])
    }

    /// Three keys in a `[3, 1]` batch, used by the golden-value tests below.
    fn golden_batch() -> Tensor {
        keys_of(&[3, 1], vec![1, 2, 3, 4, 5, 6])
    }

    #[test]
    fn test_uniform_matches_its_recorded_output() {
        // Every value an op produces is recorded here, so a change to the composition of key,
        // counter and dtype is caught even where it keeps the documented semantics self
        // consistent. The all-zero key anchors the numbers to the published vectors: the first
        // four words below are `PHILOX4X32_10_KAT[0]`, which is what makes these more than a
        // record of whatever the code did when they were written.
        assert_eq!(
            words_of(
                &Uniform::new(DType::U32, vec![8])
                    .unwrap()
                    .eval(&[keys_of(&[], vec![0, 0])])
                    .unwrap()[0]
            ),
            [
                0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8, 0xf8e4cca4, 0x5cb200db, 0xb1a574eb,
                0x097eff67,
            ]
        );
        assert_eq!(
            &words_of(
                &Uniform::new(DType::U32, vec![8])
                    .unwrap()
                    .eval(&[keys_of(&[], vec![0, 0])])
                    .unwrap()[0]
            )[..4],
            PHILOX4X32_10_KAT[0].2,
            "the first block of the zero key is the published vector"
        );

        let key = golden_key();
        assert_eq!(
            words_of(
                &Uniform::new(DType::U32, vec![8])
                    .unwrap()
                    .eval(std::slice::from_ref(&key))
                    .unwrap()[0]
            ),
            [
                0xd8830217, 0xd18bb386, 0x0cb1c71d, 0xbdd96e0b, 0xeb24d1e9, 0x57890589, 0x4c52e006,
                0x94d7f26b,
            ]
        );

        // The narrower dtypes read those same words, so each recorded value is also a check on
        // the packing: a U64 is two words low first, a U8 is a byte of one word from its low end,
        // and a Bit is one bit.
        let Tensor::U64(wide) = &Uniform::new(DType::U64, vec![4])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
        else {
            panic!("expected U64")
        };
        assert_eq!(
            wide.iter().copied().collect::<Vec<u64>>(),
            [
                0xd18bb386_d8830217,
                0xbdd96e0b_0cb1c71d,
                0x57890589_eb24d1e9,
                0x94d7f26b_4c52e006,
            ]
        );

        let Tensor::U8(bytes) = &Uniform::new(DType::U8, vec![8])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
        else {
            panic!("expected U8")
        };
        assert_eq!(
            bytes.iter().copied().collect::<Vec<u8>>(),
            [0x17, 0x02, 0x83, 0xd8, 0x86, 0xb3, 0x8b, 0xd1]
        );

        let Tensor::Bit(bits) = &Uniform::new(DType::Bit, vec![16])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
        else {
            panic!("expected Bit")
        };
        assert_eq!(
            bits.to_bool_vec()
                .into_iter()
                .map(u8::from)
                .collect::<Vec<u8>>(),
            [1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            "the low 16 bits of 0xd8830217, least significant first"
        );

        let Tensor::Pauli(paulis) = &Uniform::new(DType::Pauli, vec![8])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
        else {
            panic!("expected Pauli")
        };
        let labels: String = paulis
            .x()
            .to_bool_vec()
            .into_iter()
            .zip(paulis.z().to_bool_vec())
            .map(|xz| match xz {
                (false, false) => 'I',
                (true, false) => 'X',
                (false, true) => 'Z',
                (true, true) => 'Y',
            })
            .collect();
        assert_eq!(
            labels, "YXXZYZZZ",
            "x is the low byte of 0xd8830217, and z is the low byte of 0xcdc694f9 at block 2^127"
        );

        // A batch of keys against a payload, where each output reads its own key.
        assert_eq!(
            words_of(
                &Uniform::new(DType::U32, vec![2])
                    .unwrap()
                    .eval(&[golden_batch()])
                    .unwrap()[0]
            ),
            [
                0x0598de3a, 0x98d2802e, 0x1955b60c, 0x46814a70, 0xa82aad38, 0xf48e6bfb,
            ],
            "output (i, j) is word j of key i's stream"
        );
    }

    #[test]
    fn test_split_matches_its_recorded_output() {
        let derived = Split::new(vec![3]).eval(&[golden_key()]).unwrap().remove(0);
        assert_eq!(
            derived
                .keys()
                .unwrap()
                .words()
                .iter()
                .copied()
                .collect::<Vec<u32>>(),
            [
                0xd8830217, 0xd18bb386, 0x0cb1c71d, 0xbdd96e0b, 0xeb24d1e9, 0x57890589,
            ],
            "three keys of two words each, taken from the key's stream in order"
        );

        let derived = Split::new(vec![2])
            .eval(&[golden_batch()])
            .unwrap()
            .remove(0);
        assert_eq!(
            derived
                .keys()
                .unwrap()
                .words()
                .iter()
                .copied()
                .collect::<Vec<u32>>(),
            [
                0x0598de3a, 0x98d2802e, 0x270f8f9e, 0xeab709d3, 0x1955b60c, 0x46814a70, 0x682e0b3d,
                0x30193e3c, 0xa82aad38, 0xf48e6bfb, 0xab96c3d4, 0xc9bd190e,
            ]
        );
    }

    #[test]
    fn test_split_reads_each_block_once() {
        // Several derived keys share a block, so `eval` holds a block while consecutive keys read
        // it. Drawing per key would give the same words, so the output is compared against the
        // block function directly rather than against another run of `eval`.
        let kind = PrngKind::Philox4x32;
        let per_block = kind.block_words() / kind.key_words();
        assert!(per_block > 1, "philox fits two keys in a block");

        let key = key_from(31);
        let key_pair = {
            let words: Vec<u32> = key.keys().unwrap().words().iter().copied().collect();
            [words[0], words[1]]
        };
        // Enough keys to cross several blocks, and an odd count so the last block is partly read.
        let derived: Vec<u32> = Split::new(vec![7])
            .eval(std::slice::from_ref(&key))
            .unwrap()[0]
            .keys()
            .unwrap()
            .words()
            .iter()
            .copied()
            .collect();

        for (index, words) in derived.chunks(kind.key_words()).enumerate() {
            let (block, offset) = kind.word_block(index * kind.key_words());
            let expected = rand_philox::philox4x32_10([block as u32, 0, 0, 0], key_pair);
            assert_eq!(
                words,
                &expected[offset..offset + kind.key_words()],
                "derived key {index} is block {block} at offset {offset}"
            );
        }
    }

    #[test]
    fn test_entropy_reports_its_kind_and_shape() {
        let op = Entropy::new(PrngKind::Philox4x32, vec![2, 3]);
        assert_eq!(op.kind(), PrngKind::Philox4x32);
        assert_eq!(op.shape(), &[2, 3]);
        assert_eq!(op.full_name(), "qiskit.entropy");
        assert_eq!(op.arity(), 0);
        assert!(op.has_builtin_eval());
    }

    #[test]
    fn test_entropy_of_no_axes_is_one_key() {
        let op = Entropy::new(PrngKind::Philox4x32, vec![]);
        let minted = op.eval(&[]).unwrap().remove(0);
        assert_eq!(minted.shape(), &[] as &[usize]);
        assert_eq!(minted.keys().unwrap().words().len(), 2);
        assert!(minted.matches(&op.infer_output_types(&[]).unwrap()[0]));
    }

    #[test]
    fn test_split_reports_its_shape() {
        let op = Split::new(vec![4, 5]);
        assert_eq!(op.shape(), &[4, 5]);
        assert_eq!(op.full_name(), "qiskit.split");
        assert_eq!(op.arity(), 1);
        assert!(op.has_builtin_eval());
    }

    #[test]
    fn test_the_random_ops_refuse_an_operand_that_is_not_a_key() {
        let not_a_key = TensorType {
            dtype: DType::U32,
            shape: dim_shape([2]),
        };
        let operand = Tensor::U32(
            ndarray::ArrayD::from_shape_vec(IxDyn(&[2]), vec![7u32, 8])
                .unwrap()
                .into_shared(),
        );

        let assert_key_type = |error: RandomOpError, what: &str| {
            assert!(
                matches!(&error, RandomOpError::KeyType { actual } if actual.dtype == DType::U32),
                "{what}: got {error:?}"
            );
        };

        let split = Split::new(vec![2]);
        assert_key_type(
            split
                .infer_output_types(std::slice::from_ref(&not_a_key))
                .unwrap_err(),
            "split inference",
        );
        assert_key_type(
            split.eval(std::slice::from_ref(&operand)).unwrap_err(),
            "split eval",
        );

        let uniform = UniformInt::new(DType::I64, vec![2], 0, 5).unwrap();
        assert_key_type(
            uniform
                .infer_output_types(std::slice::from_ref(&not_a_key))
                .unwrap_err(),
            "uniform_int inference",
        );
        assert_key_type(
            uniform.eval(std::slice::from_ref(&operand)).unwrap_err(),
            "uniform_int eval",
        );

        let draw = Uniform::new(DType::U32, vec![2]).unwrap();
        assert_key_type(
            draw.infer_output_types(&[not_a_key]).unwrap_err(),
            "uniform inference",
        );
        assert_key_type(draw.eval(&[operand]).unwrap_err(), "uniform eval");
    }

    #[test]
    fn test_the_random_ops_refuse_a_payload_the_keys_do_not_broadcast_to() {
        let key_type = TensorType {
            dtype: DType::Key(PrngKind::Philox4x32),
            shape: dim_shape([3]),
        };
        let keys = numbered_keys(&[3], 0);

        // Inference compares `Dim` shapes and evaluation compares sizes, so the two report the
        // mismatch through their own variant.
        let assert_inference = |error: RandomOpError, what: &str| {
            assert!(
                matches!(
                    &error,
                    RandomOpError::Tensor(TensorError::DimShapeMismatch { lhs, rhs })
                        if lhs == &dim_shape([3]) && rhs == &dim_shape([4])
                ),
                "{what}: got {error:?}"
            );
        };
        let assert_eval = |error: RandomOpError, what: &str| {
            assert!(
                matches!(
                    &error,
                    RandomOpError::Tensor(TensorError::ShapeMismatch { lhs, rhs })
                        if lhs == &[3] && rhs == &[4]
                ),
                "{what}: got {error:?}"
            );
        };

        let split = Split::new(vec![4]);
        assert_inference(
            split
                .infer_output_types(std::slice::from_ref(&key_type))
                .unwrap_err(),
            "split inference",
        );
        assert_eval(
            split.eval(std::slice::from_ref(&keys)).unwrap_err(),
            "split eval",
        );

        let uniform = UniformInt::new(DType::I64, vec![4], 0, 5).unwrap();
        assert_inference(
            uniform
                .infer_output_types(std::slice::from_ref(&key_type))
                .unwrap_err(),
            "uniform_int inference",
        );
        assert_eval(
            uniform.eval(std::slice::from_ref(&keys)).unwrap_err(),
            "uniform_int eval",
        );

        let draw = Uniform::new(DType::U32, vec![4]).unwrap();
        assert_inference(
            draw.infer_output_types(&[key_type]).unwrap_err(),
            "uniform inference",
        );
        assert_eval(draw.eval(&[keys]).unwrap_err(), "uniform eval");
    }

    #[test]
    fn test_uniform_int_matches_its_recorded_output() {
        // These pin the substream addressing and the distribution together, so a change to the
        // stride, to the counter layout, or to how `rand::distr::Uniform` is driven shows up here.
        let key = golden_key();
        assert_eq!(
            ints_of(
                &UniformInt::new(DType::I64, vec![8], 0, 99)
                    .unwrap()
                    .eval(std::slice::from_ref(&key))
                    .unwrap()[0]
            ),
            [81, 6, 66, 28, 83, 21, 51, 59]
        );
        assert_eq!(
            ints_of(
                &UniformInt::new(DType::I64, vec![8], -1000, 1000)
                    .unwrap()
                    .eval(std::slice::from_ref(&key))
                    .unwrap()[0]
            ),
            [637, -873, 336, -438, 662, -565, 28, 195]
        );
        assert_eq!(
            ints_of(
                &UniformInt::new(DType::I64, vec![2], 0, 7)
                    .unwrap()
                    .eval(&[golden_batch()])
                    .unwrap()[0]
            ),
            [4, 6, 2, 0, 7, 0]
        );
    }

    #[test]
    fn test_a_key_reaches_an_op_from_every_origin() {
        // A key needs no op of its own to construct: a parameter declares one, a constant holds
        // one, and entropy mints one. All three feed the drawing ops directly.
        use crate::ops::Constant;
        use crate::program::ProgramFunction;

        let kind = PrngKind::Philox4x32;
        let key = key_from(1234);
        let draw = Uniform::new(DType::U32, vec![4]).unwrap();

        // A caller supplies the key as an argument.
        let mut function = ProgramFunction::default();
        let parameter = function
            .add_parameter(TensorType {
                dtype: DType::Key(kind),
                shape: vec![],
            })
            .unwrap();
        let drawn = function.add_op(draw.clone(), &[parameter]).unwrap();
        function.add_result(drawn[0]).unwrap();
        let from_parameter = function.eval(std::slice::from_ref(&key)).unwrap();

        // The program holds the key itself.
        let mut function = ProgramFunction::default();
        let constant = function.add_op(Constant::new(key.clone()), &[]).unwrap();
        let drawn = function.add_op(draw.clone(), &[constant[0]]).unwrap();
        function.add_result(drawn[0]).unwrap();
        let from_constant = function.eval(&[]).unwrap();

        // The same key by either route gives the same variates.
        assert_eq!(from_parameter, from_constant);
        assert_eq!(from_parameter[0].dtype(), DType::U32);

        // Entropy mints its own, so it differs and is not asserted against a value.
        let mut function = ProgramFunction::default();
        let entropy = function.add_op(Entropy::new(kind, vec![]), &[]).unwrap();
        let drawn = function.add_op(draw, &[entropy[0]]).unwrap();
        function.add_result(drawn[0]).unwrap();
        assert_eq!(function.eval(&[]).unwrap()[0].dtype(), DType::U32);
    }

    /// A generator that yields the same 64 bits on every call, or their low 32 bits.
    struct Fixed(u64);

    impl rand::TryRng for Fixed {
        type Error = std::convert::Infallible;

        fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
            Ok(self.0 as u32)
        }
        fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
            Ok(self.0)
        }
        fn try_fill_bytes(&mut self, _dst: &mut [u8]) -> Result<(), Self::Error> {
            unreachable!("a float is drawn from one word or one pair of words")
        }
    }

    /// Return the `F64` or `F32` value that `StandardUniform` maps the bits at `position` of
    /// `key`'s stream to, read from the block function independently of the op under test.
    fn reference_real<T>(key: &Tensor, position: usize) -> T
    where
        StandardUniform: Distribution<T>,
    {
        let key_words: Vec<u32> = key.keys().unwrap().words().iter().copied().collect();
        let width = size_of::<T>() / 4;
        let word = position * width;
        let block =
            rand_philox::philox4x32_10([(word / 4) as u32, 0, 0, 0], [key_words[0], key_words[1]]);
        let bits = (0..width).fold(0u64, |bits, i| {
            bits | u64::from(block[word % 4 + i]) << (32 * i)
        });
        StandardUniform.sample(&mut Fixed(bits))
    }

    /// Copy and return the flattened values of an F64 tensor.
    fn reals_of(tensor: &Tensor) -> Vec<f64> {
        let Tensor::F64(array) = tensor else {
            panic!("expected F64, got {}", tensor.dtype())
        };
        array.iter().copied().collect()
    }

    #[test]
    fn test_uniform_real_infers_dtype_and_broadcast_shape() {
        let key = TensorType {
            dtype: DType::Key(PrngKind::Philox4x32),
            shape: dim_shape([3, 1]),
        };
        for dtype in [DType::F64, DType::F32] {
            let op = Uniform::new(dtype, vec![1, 5]).unwrap();
            assert_eq!(
                op.infer_output_types(std::slice::from_ref(&key)).unwrap(),
                vec![TensorType {
                    dtype,
                    shape: dim_shape([3, 5])
                }]
            );
        }
        let not_a_key = TensorType {
            dtype: DType::U32,
            shape: dim_shape([3]),
        };
        assert!(matches!(
            Uniform::new(DType::F64, vec![2])
                .unwrap()
                .infer_output_types(&[not_a_key]),
            Err(RandomOpError::KeyType { .. })
        ));
    }

    #[test]
    fn test_uniform_real_is_in_the_half_open_unit_interval() {
        let key = key_from(1);
        let out = Uniform::new(DType::F64, vec![20_000])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap();
        let values = reals_of(&out[0]);
        assert!(values.iter().all(|v| (0.0..1.0).contains(v)));
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        assert!((mean - 0.5).abs() < 0.01, "mean {mean}");

        let out = Uniform::new(DType::F32, vec![20_000])
            .unwrap()
            .eval(&[key])
            .unwrap();
        let Tensor::F32(array) = &out[0] else {
            panic!("expected F32")
        };
        assert!(array.iter().all(|v| (0.0..1.0).contains(v)));
    }

    #[test]
    fn test_uniform_real_broadcasts_a_key_batch_against_the_payload() {
        // Key batch `[3, 1]` against payload `[1, 4]` gives `[3, 4]`. Each `row` comes from its
        // own key, and the key never enters the counter, so every row reads the same four
        // positions of its key's stream, one per `column`.
        let keys = numbered_keys(&[3, 1], 10);
        let reals = Uniform::new(DType::F64, vec![1, 4])
            .unwrap()
            .eval(std::slice::from_ref(&keys))
            .unwrap();
        assert_eq!(reals[0].shape(), &[3, 4]);
        let words: Vec<u32> = keys.keys().unwrap().words().iter().copied().collect();
        let got = reals_of(&reals[0]);
        for row in 0..3 {
            let one_key = keys_of(&[], vec![words[2 * row], words[2 * row + 1]]);
            for column in 0..4 {
                assert_eq!(
                    got[4 * row + column],
                    reference_real::<f64>(&one_key, column),
                    "row {row}, column {column}"
                );
            }
        }

        // One shared key and payload `[3, 4]`: twelve consecutive positions of that key.
        let key = key_from(2);
        let reals = Uniform::new(DType::F64, vec![3, 4])
            .unwrap()
            .eval(std::slice::from_ref(&key))
            .unwrap();
        for (position, &value) in reals_of(&reals[0]).iter().enumerate() {
            assert_eq!(
                value,
                reference_real::<f64>(&key, position),
                "at {position}"
            );
        }
    }

    #[test]
    fn test_uniform_real_changes_stream_when_only_the_key_changes() {
        // Payload `[1, 2]` reads positions 0 and 1 of every key, so consecutive rows read the same
        // positions of different keys. A draw that remembered only the position would reuse the
        // previous row.
        let keys = numbered_keys(&[3, 1], 10);
        let reals = Uniform::new(DType::F64, vec![1, 2])
            .unwrap()
            .eval(std::slice::from_ref(&keys))
            .unwrap();
        let words: Vec<u32> = keys.keys().unwrap().words().iter().copied().collect();
        let got = reals_of(&reals[0]);
        for row in 0..3 {
            let one_key = keys_of(&[], vec![words[2 * row], words[2 * row + 1]]);
            for column in 0..2 {
                assert_eq!(
                    got[2 * row + column],
                    reference_real::<f64>(&one_key, column)
                );
            }
        }
        assert_ne!(got[0..2], got[2..4], "rows come from different keys");
    }
    #[test]
    fn test_uniform_real_is_deterministic_and_single_use() {
        let op = Uniform::new(DType::F64, vec![5]).unwrap();
        let a = op.eval(&[key_from(3)]).unwrap();
        let b = op.eval(&[key_from(3)]).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, op.eval(&[key_from(4)]).unwrap());
    }

    #[test]
    fn test_uniform_real_runs_inside_a_program() {
        // A seeded key enters as a program input; Uniform feeds the arithmetic ops like any value.
        use crate::DataTree;
        use crate::ops::{Add, Constant, Mean, Multiply};
        use crate::program::{ProgramFunction, QuantumProgram};

        let mut function = ProgramFunction::new();
        let key = function
            .add_parameter(TensorType {
                dtype: DType::Key(PrngKind::Philox4x32),
                shape: vec![],
            })
            .unwrap();
        let u = function
            .add_op(Uniform::new(DType::F64, vec![1000]).unwrap(), &[key])
            .unwrap()[0];
        let two = function
            .add_op(Constant::new(Tensor::from([2.0_f64])), &[])
            .unwrap()[0];
        let minus_one = function
            .add_op(Constant::new(Tensor::from([-1.0_f64])), &[])
            .unwrap()[0];
        let scaled = function.add_op(Multiply, &[u, two]).unwrap()[0];
        let centred = function.add_op(Add, &[scaled, minus_one]).unwrap()[0];
        let mean = function.add_op(Mean::new(0), &[centred]).unwrap()[0];
        function.add_result(centred).unwrap();
        function.add_result(mean).unwrap();
        assert_eq!(
            function.type_of(centred),
            Some(&TensorType {
                dtype: DType::F64,
                shape: dim_shape([1000]),
            })
        );

        let program = QuantumProgram::new(
            vec![function],
            DataTree::mapping([("key", DataTree::Leaf(()))]).unwrap(),
            DataTree::mapping([("values", DataTree::Leaf(())), ("mean", DataTree::Leaf(()))])
                .unwrap(),
        )
        .unwrap();
        assert!(program.has_builtin_eval(), "every op here runs in process");

        let run = |label| {
            program
                .eval(DataTree::mapping([("key", DataTree::Leaf(key_from(label)))]).unwrap())
                .unwrap()
        };
        let outputs = run(5);
        assert_eq!(outputs, run(5), "the same key reproduces the run");
        assert_ne!(outputs, run(6));

        let Some(DataTree::Leaf(values)) = outputs.get_by_str_key("values") else {
            panic!("values is a leaf")
        };
        assert!(reals_of(values).iter().all(|v| (-1.0..1.0).contains(v)));
        let Some(DataTree::Leaf(Tensor::F64(mean))) = outputs.get_by_str_key("mean") else {
            panic!("mean is an F64 leaf")
        };
        assert!(
            mean.iter().all(|m| m.abs() < 0.1),
            "mean of 2u - 1 is near zero"
        );
    }
}

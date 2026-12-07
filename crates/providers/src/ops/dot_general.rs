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

//! General tensor contraction, following StableHLO `dot_general`.

use ndarray::{ArcArrayD, Array3, ArrayView3, ArrayViewD, Axis, IxDyn, LinalgScalar};
use num_complex::{Complex32, Complex64};

use super::error::{MathOpError, check_axis};
use super::inference::promoted_dtype;
use super::{ProgramOp, QISKIT};
use crate::tensor::{DType, Dim, Tensor, TensorError, TensorType, dim_shape, require_static};

/// Which axes of each operand play which role in a contraction.
///
/// The lists are matched by position: `lhs_batch[i]` pairs with `rhs_batch[i]`, and `lhs_contract[i]`
/// pairs with `rhs_contract[i]`. Every axis that is not listed is a *free* axis.
///
/// | role     | in the result | effect                                                              |
/// |----------|---------------|---------------------------------------------------------------------|
/// | batch    | kept, once    | the pair is the same index. Sizes must be equal, or one of them `1` |
/// | contract | removed       | multiplied and summed over. Sizes must be equal                     |
/// | free     | kept          | passes through                                                      |
///
/// A batch pair is broadcast: a size of `1` stretches to the size of the other axis. A contracted
/// pair is not. Broadcasting does not add axes: an operand with fewer axes is not padded with
/// leading axes of size `1`, as NumPy's `matmul` does. To pair the leading axes of operands of
/// different rank, add axes of size `1` to the shorter one before the op.
///
/// A paired axis must have a fixed size, except that a bounded batch axis may meet a size of `1`:
/// a size that is only known at run time cannot be compared when the op is added.
///
/// The result has the batch axes (in the order of `lhs_batch`), then the free axes of the left
/// operand, then the free axes of the right operand:
///
/// ```text
/// lhs (4, 6, 2)    lhs_batch [1]    lhs_contract [2]     free: axis 0 (size 4)
/// rhs (6, 2, 5)    rhs_batch [0]    rhs_contract [1]     free: axis 2 (size 5)
/// result (6, 4, 5)                  batch 6, then lhs free 4, then rhs free 5
/// ```
#[derive(Clone, Debug)]
pub struct DotDims {
    /// Batch axes of the left operand.
    pub lhs_batch: Vec<usize>,
    /// Batch axes of the right operand.
    pub rhs_batch: Vec<usize>,
    /// Contracted axes of the left operand.
    pub lhs_contract: Vec<usize>,
    /// Contracted axes of the right operand.
    pub rhs_contract: Vec<usize>,
}

impl DotDims {
    /// Return the shape of the result for operands of shapes `lhs` and `rhs`, or an error if the axis
    /// lists do not fit them. Paired batch axes are broadcast, and paired contracted axes must be
    /// equal.
    pub(crate) fn output_shape(&self, lhs: &[Dim], rhs: &[Dim]) -> Result<Vec<Dim>, MathOpError> {
        // 1. Each pair of lists must have the same length.
        if self.lhs_contract.len() != self.rhs_contract.len() {
            return Err(MathOpError::AxisCountMismatch {
                kind: "contracting",
                lhs: self.lhs_contract.len(),
                rhs: self.rhs_contract.len(),
            });
        }
        if self.lhs_batch.len() != self.rhs_batch.len() {
            return Err(MathOpError::AxisCountMismatch {
                kind: "batch",
                lhs: self.lhs_batch.len(),
                rhs: self.rhs_batch.len(),
            });
        }

        // 2. Every listed axis must exist, and be listed only once for its operand.
        check_axes(0, &self.lhs_contract, &self.lhs_batch, lhs.len())?;
        check_axes(1, &self.rhs_contract, &self.rhs_batch, rhs.len())?;

        // 3. Contracted pairs must be equal. Batch pairs are broadcast, and start the result.
        check_contracted_pairs(&self.lhs_contract, &self.rhs_contract, lhs, rhs)?;
        let mut shape = broadcast_batch_pairs(&self.lhs_batch, &self.rhs_batch, lhs, rhs)?;

        // 4. Then come the free axes of the left operand, and those of the right operand.
        for axis in free_axes(lhs.len(), &self.lhs_contract, &self.lhs_batch) {
            shape.push(lhs[axis]);
        }
        for axis in free_axes(rhs.len(), &self.rhs_contract, &self.rhs_batch) {
            shape.push(rhs[axis]);
        }
        Ok(shape)
    }

    /// Contract `lhs` with `rhs`, returning the result of shape `out_shape`.
    ///
    /// Each operand is read as a stack of matrices: its axes are put in the order batch, free,
    /// contract, its batch axes are stretched to the batch sizes of the result, and each group of axes
    /// is merged into one. That gives `(B, M, K)` for the left operand and `(B, N, K)` for the right
    /// one. Each matrix of the result is `lhs[t]` times the transpose of `rhs[t]`, computed by
    /// [`Element::products`].
    ///
    /// `out_shape` must be what [`DotDims::output_shape`] gives for the two operands, so its first axes
    /// are the batch axes.
    fn contract<T: Element>(
        &self,
        lhs: &ArcArrayD<T>,
        rhs: &ArcArrayD<T>,
        out_shape: &[usize],
    ) -> ArcArrayD<T> {
        let batch_sizes = &out_shape[..self.lhs_batch.len()];
        let b: usize = batch_sizes.iter().product();
        let l = StackLayout::new(
            lhs.shape(),
            &self.lhs_batch,
            &self.lhs_contract,
            batch_sizes,
        );
        let r = StackLayout::new(
            rhs.shape(),
            &self.rhs_batch,
            &self.rhs_contract,
            batch_sizes,
        );

        // Reordering and stretching give views. Merging the groups of axes keeps them views when
        // the strides allow it.
        let lhs_view = lhs.view().permuted_axes(l.order.clone());
        let rhs_view = rhs.view().permuted_axes(r.order.clone());
        let lhs_stretched = lhs_view
            .broadcast(IxDyn(&l.stretched))
            .expect("the batch axes were checked to broadcast");
        let rhs_stretched = rhs_view
            .broadcast(IxDyn(&r.stretched))
            .expect("the batch axes were checked to broadcast");
        let nb = batch_sizes.len();
        let out = if batch_axes_merge(&lhs_stretched, nb) && batch_axes_merge(&rhs_stretched, nb) {
            let lhs_stack = lhs_stretched
                .to_shape((b, l.rows, l.columns))
                .expect("the group sizes multiply to the element count");
            let rhs_stack = rhs_stretched
                .to_shape((b, r.rows, r.columns))
                .expect("the group sizes multiply to the element count");
            products(lhs_stack.view(), None, rhs_stack.view(), None, b)
        } else {
            // The stretched axes cannot be merged as views, for example two batch axes that each
            // operand stretches, and merging them would copy each operand at the size of the
            // result. Instead each operand is read as its own stack, without stretching, and each
            // batch entry of the result is mapped to the matrices that it uses.
            let lmap = batch_map(&lhs_view.shape()[..nb], batch_sizes);
            let rmap = batch_map(&rhs_view.shape()[..nb], batch_sizes);
            let lhs_own = lhs_view
                .to_shape((lhs_view.shape()[..nb].iter().product(), l.rows, l.columns))
                .expect("the group sizes multiply to the element count");
            let rhs_own = rhs_view
                .to_shape((rhs_view.shape()[..nb].iter().product(), r.rows, r.columns))
                .expect("the group sizes multiply to the element count");
            products(lhs_own.view(), Some(&lmap), rhs_own.view(), Some(&rmap), b)
        };
        out.into_shape_with_order(IxDyn(out_shape))
            .expect("the result has B * M * N elements")
            .into_shared()
    }
}

/// Whether the first `nb` axes of `view` (the batch axes) can be merged into one without a copy.
fn batch_axes_merge<T>(view: &ArrayViewD<'_, T>, nb: usize) -> bool {
    let axes: Vec<(usize, isize)> = (0..nb)
        .map(|i| (view.shape()[i], view.strides()[i]))
        .filter(|&(size, _)| size != 1)
        .collect();
    // A size fits in `isize`: it is the size of an axis of an array that exists.
    axes.windows(2).all(|w| w[0].1 == w[1].1 * w[1].0 as isize)
}

/// For each batch entry of the result, the index of the matrix of an operand whose own batch sizes
/// are `own`, in row-major order. On a batch axis of size 1 that the result stretches, the index is
/// always 0.
fn batch_map(own: &[usize], batch_sizes: &[usize]) -> Vec<usize> {
    // The step of the matrix index along each batch axis: 0 on an axis that the result stretches,
    // otherwise the row-major stride of the operand's own batch axes.
    let mut steps = vec![0; own.len()];
    let mut stride = 1;
    for axis in (0..own.len()).rev() {
        if own[axis] != 1 {
            steps[axis] = stride;
        }
        stride *= own[axis];
    }
    // One index for each batch entry of the result.
    let mut map = Vec::with_capacity(batch_sizes.iter().product());
    push_indices(&mut map, batch_sizes, &steps, 0);
    map
}

/// Push onto `map`, in row-major order, `start + v[0] * steps[0] + v[1] * steps[1] + ...` for every
/// index `v` with `v[i] < sizes[i]`.
fn push_indices(map: &mut Vec<usize>, sizes: &[usize], steps: &[usize], start: usize) {
    match sizes {
        [] => map.push(start),
        [size] => map.extend((0..*size).map(|v| start + v * steps[0])),
        [size, rest @ ..] => {
            for v in 0..*size {
                push_indices(map, rest, &steps[1..], start + v * steps[0]);
            }
        }
    }
}

/// How [`DotDims::contract`] reads one operand as a stack of matrices.
struct StackLayout {
    /// The axes of the operand in the order batch, free, contract.
    order: Vec<usize>,
    /// The shape after reordering, with the batch axes at the batch sizes of the result.
    stretched: Vec<usize>,
    /// The number of rows of each matrix: the product of the sizes of the free axes.
    rows: usize,
    /// The number of columns of each matrix: the product of the sizes of the contracted axes.
    columns: usize,
}

impl StackLayout {
    /// The layout of an operand of shape `shape`, with the given batch and contracted axes, whose batch
    /// axes are stretched to `batch_sizes`.
    fn new(shape: &[usize], batch: &[usize], contract: &[usize], batch_sizes: &[usize]) -> Self {
        let free = free_axes(shape.len(), contract, batch);
        let mut stretched = batch_sizes.to_vec();
        for &axis in free.iter().chain(contract) {
            stretched.push(shape[axis]);
        }
        Self {
            order: [batch, &free, contract].concat(),
            stretched,
            rows: free.iter().map(|&axis| shape[axis]).product(),
            columns: contract.iter().map(|&axis| shape[axis]).product(),
        }
    }
}

/// Return the axes of an operand with `ndim` axes that are neither contracted nor batch axes.
fn free_axes(ndim: usize, contract: &[usize], batch: &[usize]) -> Vec<usize> {
    let mut free = Vec::new();
    for axis in 0..ndim {
        if !contract.contains(&axis) && !batch.contains(&axis) {
            free.push(axis);
        }
    }
    free
}

/// Check the axes listed for one operand: each must exist, and none may be listed twice.
fn check_axes(
    operand: usize,
    contract: &[usize],
    batch: &[usize],
    ndim: usize,
) -> Result<(), MathOpError> {
    let all_listed = [contract, batch].concat();
    let mut seen: Vec<usize> = Vec::new();
    for &axis in &all_listed {
        check_axis(axis, ndim)?;
        if seen.contains(&axis) {
            return Err(MathOpError::RepeatedAxis { operand, axis });
        }
        seen.push(axis);
    }
    Ok(())
}

/// Check that each contracted pair (`lhs_axes[i]` with `rhs_axes[i]`) is fixed and equal in size.
fn check_contracted_pairs(
    lhs_axes: &[usize],
    rhs_axes: &[usize],
    lhs: &[Dim],
    rhs: &[Dim],
) -> Result<(), MathOpError> {
    for i in 0..lhs_axes.len() {
        let lhs_axis = lhs_axes[i];
        let rhs_axis = rhs_axes[i];
        match (lhs[lhs_axis], rhs[rhs_axis]) {
            (Dim::Fixed(m), Dim::Fixed(n)) => {
                if m != n {
                    return Err(MathOpError::PairedDimMismatch {
                        kind: "contracting",
                        lhs_axis,
                        rhs_axis,
                        lhs: Dim::Fixed(m),
                        rhs: Dim::Fixed(n),
                    });
                }
            }
            // A size that is only bounded cannot be compared with another one.
            (Dim::Bounded { .. }, _) => {
                return Err(TensorError::DynamicDim {
                    shape: lhs.to_vec(),
                }
                .into());
            }
            (_, Dim::Bounded { .. }) => {
                return Err(TensorError::DynamicDim {
                    shape: rhs.to_vec(),
                }
                .into());
            }
        }
    }
    Ok(())
}

/// Return the size of each batch pair (`lhs_axes[i]` with `rhs_axes[i]`) after broadcasting.
///
/// The two sizes must be equal, or one of them `1`. A bounded size can only meet a size of `1`,
/// because it cannot be compared with another one when the op is added.
///
/// Only the sizes of paired axes are broadcast. No axis is added: padding an operand with leading
/// axes of size `1`, so that more of its axes pair up, is not part of the broadcasting.
fn broadcast_batch_pairs(
    lhs_axes: &[usize],
    rhs_axes: &[usize],
    lhs: &[Dim],
    rhs: &[Dim],
) -> Result<Vec<Dim>, MathOpError> {
    let mut sizes = Vec::new();
    for i in 0..lhs_axes.len() {
        let lhs_axis = lhs_axes[i];
        let rhs_axis = rhs_axes[i];
        let size = match (lhs[lhs_axis], rhs[rhs_axis]) {
            (Dim::Fixed(m), Dim::Fixed(n)) => {
                if m == n || n == 1 {
                    Dim::Fixed(m)
                } else if m == 1 {
                    Dim::Fixed(n)
                } else {
                    return Err(MathOpError::PairedDimMismatch {
                        kind: "batch",
                        lhs_axis,
                        rhs_axis,
                        lhs: Dim::Fixed(m),
                        rhs: Dim::Fixed(n),
                    });
                }
            }
            (Dim::Bounded { max }, Dim::Fixed(1)) => Dim::Bounded { max },
            (Dim::Fixed(1), Dim::Bounded { max }) => Dim::Bounded { max },
            (Dim::Bounded { .. }, _) => {
                return Err(TensorError::DynamicDim {
                    shape: lhs.to_vec(),
                }
                .into());
            }
            (_, Dim::Bounded { .. }) => {
                return Err(TensorError::DynamicDim {
                    shape: rhs.to_vec(),
                }
                .into());
            }
        };
        sizes.push(size);
    }
    Ok(sizes)
}

/// Admit the dtypes this op computes in: floating point, complex, and signed and unsigned integers.
///
/// This lists the dtypes rather than excluding `Bit`, so that a dtype added later is not accepted by
/// default.
fn numeric(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32
            | DType::F64
            | DType::C64
            | DType::C128
            | DType::I8
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::U8
            | DType::U16
            | DType::U32
            | DType::U64
    )
}

/// The index maps of [`products`]: for each batch entry of the result, the matrix of each operand
/// that it uses. `None` means the matrix of the same index.
type Maps<'a> = Option<&'a [usize]>;

/// An element type that the op computes in, with the arithmetic and the product of large matrices
/// that it uses.
trait Element: LinalgScalar {
    /// `self + other`. Integers wrap around on overflow, as in the elementwise integer ops.
    fn plus(self, other: Self) -> Self;

    /// `self * other`. Integers wrap around on overflow, as in the elementwise integer ops.
    fn times(self, other: Self) -> Self;

    /// Write into `out` the products of matrices that are larger than the ones the other kernels
    /// handle. By default this is the plain loop of [`products_loop`].
    fn products_large(
        lhs: ArrayView3<'_, Self>,
        li: impl Fn(usize) -> usize,
        rhs: ArrayView3<'_, Self>,
        ri: impl Fn(usize) -> usize,
        out: &mut Array3<Self>,
    ) {
        products_loop(lhs, li, rhs, ri, out);
    }
}

/// Matrices with at most this many rows, columns and contracted entries are multiplied with
/// [`products_loop`], without making an array for each product. Measured on an Apple M1 Max: faster
/// than `ndarray`'s product up to 8, slower at 16.
const SMALL: usize = 8;

/// Return the products of two stacks of matrices: for each batch entry `t` of the result, matrix
/// `s` of `lhs` times the transpose of matrix `r` of `rhs`, with `s` and `r` given by the maps. The
/// matrices of `lhs` are `(M, K)`, those of `rhs` are `(N, K)`, and the result is `(B, M, N)`.
fn products<T: Element>(
    lhs: ArrayView3<'_, T>,
    lmap: Maps,
    rhs: ArrayView3<'_, T>,
    rmap: Maps,
    b: usize,
) -> Array3<T> {
    let mut out = Array3::<T>::zeros((b, lhs.dim().1, rhs.dim().1));
    // Each case is compiled on its own, so the case without maps reads the index directly.
    match (lmap, rmap) {
        (None, None) => fill(lhs, |t| t, rhs, |t| t, &mut out),
        (l, r) => fill(
            lhs,
            |t| l.map_or(t, |m| m[t]),
            rhs,
            |t| r.map_or(t, |m| m[t]),
            &mut out,
        ),
    }
    out
}

/// Write into `out` the products that [`products`] returns, with the kernel for the matrix sizes.
// Forced inline: without it, the 2x2 integer products are about 1 ns slower each (measured: 3.0 ns
// instead of 1.9 ns for `I64` on an Apple M1 Max).
#[inline(always)]
fn fill<T: Element>(
    lhs: ArrayView3<'_, T>,
    li: impl Fn(usize) -> usize,
    rhs: ArrayView3<'_, T>,
    ri: impl Fn(usize) -> usize,
    out: &mut Array3<T>,
) {
    let (m, k, n) = (lhs.dim().1, lhs.dim().2, rhs.dim().1);
    if (m, k, n) == (2, 2, 2) {
        products_2x2(lhs, li, rhs, ri, out);
    } else if m <= SMALL && n <= SMALL && k <= SMALL {
        products_loop(lhs, li, rhs, ri, out);
    } else {
        T::products_large(lhs, li, rhs, ri, out);
    }
}

/// Write the products of two stacks of 2x2 matrices into `out`.
///
/// The matrices of `rhs` are transposed: `rhs[[t, j, l]]` is the entry `(l, j)` of the matrix `t`
/// that is multiplied. The operands are read through the views, so they need not be contiguous. The
/// caller checks that every product is 2x2. Entry `t` of `out` is matrix `li(t)` of `lhs` times
/// matrix `ri(t)` of `rhs`.
#[inline(always)]
fn products_2x2<T: Element>(
    lhs: ArrayView3<'_, T>,
    li: impl Fn(usize) -> usize,
    rhs: ArrayView3<'_, T>,
    ri: impl Fn(usize) -> usize,
    out: &mut Array3<T>,
) {
    for t in 0..out.dim().0 {
        let (s, r) = (li(t), ri(t));
        let (a00, a01, a10, a11) = (
            lhs[[s, 0, 0]],
            lhs[[s, 0, 1]],
            lhs[[s, 1, 0]],
            lhs[[s, 1, 1]],
        );
        let (b00, b01, b10, b11) = (
            rhs[[r, 0, 0]],
            rhs[[r, 0, 1]],
            rhs[[r, 1, 0]],
            rhs[[r, 1, 1]],
        );
        out[[t, 0, 0]] = a00.times(b00).plus(a01.times(b01));
        out[[t, 0, 1]] = a00.times(b10).plus(a01.times(b11));
        out[[t, 1, 0]] = a10.times(b00).plus(a11.times(b01));
        out[[t, 1, 1]] = a10.times(b10).plus(a11.times(b11));
    }
}

/// Write the products of two stacks of matrices into `out` with a plain loop, entry by entry,
/// without making an array for each product. A product over `K = 0` entries stays 0, as `out`
/// starts with zeros.
fn products_loop<T: Element>(
    lhs: ArrayView3<'_, T>,
    li: impl Fn(usize) -> usize,
    rhs: ArrayView3<'_, T>,
    ri: impl Fn(usize) -> usize,
    out: &mut Array3<T>,
) {
    let (b, m, n) = out.dim();
    let k = lhs.dim().2;
    if k == 0 {
        return;
    }
    for t in 0..b {
        let (s, r) = (li(t), ri(t));
        for i in 0..m {
            for j in 0..n {
                let term = |l: usize| lhs[[s, i, l]].times(rhs[[r, j, l]]);
                out[[t, i, j]] = (1..k).fold(term(0), |sum, l| sum.plus(term(l)));
            }
        }
    }
}

/// Macro for implementing dot.
///
/// Floating point and complex numbers use `ndarray`'s matrix product for large matrices.
macro_rules! impl_element_with_dot {
    ($($t:ty),*) => {
        $(
            impl Element for $t {
                fn plus(self, other: Self) -> Self {
                    self + other
                }

                fn times(self, other: Self) -> Self {
                    self * other
                }

                fn products_large(
                    lhs: ArrayView3<'_, Self>,
                    li: impl Fn(usize) -> usize,
                    rhs: ArrayView3<'_, Self>,
                    ri: impl Fn(usize) -> usize,
                    out: &mut Array3<Self>,
                ) {
                    for t in 0..out.dim().0 {
                        let lhs = lhs.index_axis(Axis(0), li(t));
                        let rhs = rhs.index_axis(Axis(0), ri(t));
                        out.index_axis_mut(Axis(0), t).assign(&lhs.dot(&rhs.t()));
                    }
                }
            }
        )*
    };
}
impl_element_with_dot!(f32, f64, Complex32, Complex64);

/// Integers add up the products with wrapping arithmetic, so that a result that does not fit wraps around,
/// as in the elementwise integer ops. The matrix product of `ndarray` would panic on overflow in a debug
/// build, so integers use the plain loop for every size.
macro_rules! impl_element_wrapping {
    ($($t:ty),*) => {
        $(
            impl Element for $t {
                fn plus(self, other: Self) -> Self {
                    self.wrapping_add(other)
                }

                fn times(self, other: Self) -> Self {
                    self.wrapping_mul(other)
                }
            }
        )*
    };
}
impl_element_wrapping!(i8, i16, i32, i64, u8, u16, u32, u64);

/// Contract two tensors over chosen axes, keeping chosen batch axes.
///
/// This follows the semantics of StableHLO and JAX's `dot_general`, except that a batch pair is
/// broadcast: a size of `1` stretches to the size of the other axis. No axes are added, so operands of
/// different rank are not padded. See [`DotDims`] for the axis lists. The operand dtypes are promoted
/// to a common dtype,  which is the dtype of the result. Floating point, complex and integer dtypes are
/// accepted. Complex values are multiplied, not conjugated, and integer results wrap on overflow.
#[derive(Clone, Debug)]
pub struct DotGeneral(pub DotDims);

impl ProgramOp for DotGeneral {
    type Error = MathOpError;

    fn name(&self) -> &str {
        "dot_general"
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
    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        crate::unpack_operands!(self, inputs, [x, y]);
        let dtype = promoted_dtype(x.dtype, y.dtype, numeric)?;
        let shape = self.0.output_shape(&x.shape, &y.shape)?;
        Ok(vec![TensorType { dtype, shape }])
    }
    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        crate::unpack_operands!(self, args, [x, y]);
        let dtype = promoted_dtype(x.dtype(), y.dtype(), numeric)?;

        // A tensor value has fixed sizes, so the result shape has fixed sizes too.
        let x_shape = dim_shape(x.shape().iter().copied());
        let y_shape = dim_shape(y.shape().iter().copied());
        let out_shape = require_static(&self.0.output_shape(&x_shape, &y_shape)?)?;

        // Bring both operands to the common dtype, then compute in it.
        let (x, y) = (x.clone().cast(dtype), y.clone().cast(dtype));
        let dims = &self.0;
        let result = match (&x, &y) {
            (Tensor::F32(a), Tensor::F32(b)) => Tensor::F32(dims.contract(a, b, &out_shape)),
            (Tensor::F64(a), Tensor::F64(b)) => Tensor::F64(dims.contract(a, b, &out_shape)),
            (Tensor::C64(a), Tensor::C64(b)) => Tensor::C64(dims.contract(a, b, &out_shape)),
            (Tensor::C128(a), Tensor::C128(b)) => Tensor::C128(dims.contract(a, b, &out_shape)),
            (Tensor::I8(a), Tensor::I8(b)) => Tensor::I8(dims.contract(a, b, &out_shape)),
            (Tensor::I16(a), Tensor::I16(b)) => Tensor::I16(dims.contract(a, b, &out_shape)),
            (Tensor::I32(a), Tensor::I32(b)) => Tensor::I32(dims.contract(a, b, &out_shape)),
            (Tensor::I64(a), Tensor::I64(b)) => Tensor::I64(dims.contract(a, b, &out_shape)),
            (Tensor::U8(a), Tensor::U8(b)) => Tensor::U8(dims.contract(a, b, &out_shape)),
            (Tensor::U16(a), Tensor::U16(b)) => Tensor::U16(dims.contract(a, b, &out_shape)),
            (Tensor::U32(a), Tensor::U32(b)) => Tensor::U32(dims.contract(a, b, &out_shape)),
            (Tensor::U64(a), Tensor::U64(b)) => Tensor::U64(dims.contract(a, b, &out_shape)),
            _ => unreachable!("both operands were cast to {dtype}"),
        };
        Ok(vec![result])
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{FunctionError, ProgramFunction};
    use ndarray::ArrayD;

    /// An array of the given shape, filled from `data` in row-major order.
    fn array<T: Clone>(sizes: &[usize], data: &[T]) -> ArcArrayD<T> {
        ArrayD::from_shape_vec(IxDyn(sizes), data.to_vec())
            .unwrap()
            .into_shared()
    }

    /// An `F64` tensor.
    fn f64s(sizes: &[usize], data: &[f64]) -> Tensor {
        Tensor::F64(array(sizes, data))
    }

    /// An `F64` tensor holding 1, 2, 3, ... in row-major order.
    fn counting(sizes: &[usize]) -> Tensor {
        let count: usize = sizes.iter().product();
        let data: Vec<f64> = (1..=count).map(|n| n as f64).collect();
        f64s(sizes, &data)
    }

    /// A tensor type with fixed sizes.
    fn ty(dtype: DType, sizes: &[usize]) -> TensorType {
        TensorType {
            dtype,
            shape: dim_shape(sizes.iter().copied()),
        }
    }

    /// `DotDims` from the four lists, in the order (lhs_contract, rhs_contract, lhs_batch, rhs_batch).
    fn dims(lc: &[usize], rc: &[usize], lb: &[usize], rb: &[usize]) -> DotDims {
        DotDims {
            lhs_contract: lc.to_vec(),
            rhs_contract: rc.to_vec(),
            lhs_batch: lb.to_vec(),
            rhs_batch: rb.to_vec(),
        }
    }

    /// The result type of the op on two `C128` tensors with the given fixed sizes.
    fn infer(d: DotDims, lhs: &[usize], rhs: &[usize]) -> Result<Vec<TensorType>, MathOpError> {
        DotGeneral(d).infer_output_types(&[ty(DType::C128, lhs), ty(DType::C128, rhs)])
    }

    /// Check the result shape for fixed operand sizes.
    fn assert_shape(d: DotDims, lhs: &[usize], rhs: &[usize], expected: &[usize]) {
        let result = infer(d.clone(), lhs, rhs).unwrap();
        assert_eq!(
            result,
            vec![ty(DType::C128, expected)],
            "{d:?} on {lhs:?} and {rhs:?}"
        );
    }

    /// The result type of the op on two `C128` tensors with arbitrary shapes (bounded sizes allowed).
    fn infer_dims(
        d: DotDims,
        lhs: Vec<Dim>,
        rhs: Vec<Dim>,
    ) -> Result<Vec<TensorType>, MathOpError> {
        let lhs_type = TensorType {
            dtype: DType::C128,
            shape: lhs,
        };
        let rhs_type = TensorType {
            dtype: DType::C128,
            shape: rhs,
        };
        DotGeneral(d).infer_output_types(&[lhs_type, rhs_type])
    }

    // ---------- the interface ----------

    #[test]
    fn test_metadata() {
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));
        assert_eq!(op.full_name(), "qiskit.dot_general");
        assert_eq!(op.arity(), 2);
        assert!(op.has_builtin_eval());
    }

    // ---------- result shapes ----------

    #[test]
    fn test_result_shapes() {
        // A matrix product.
        assert_shape(dims(&[1], &[0], &[], &[]), &[2, 3], &[3, 4], &[2, 4]);
        // The pairwise product of many matrices: one batch axis.
        assert_shape(
            dims(&[2], &[1], &[0], &[0]),
            &[1000, 2, 2],
            &[1000, 2, 2],
            &[1000, 2, 2],
        );
        // One fixed matrix for many: no batch axis, so the left leading axis is a free axis.
        assert_shape(
            dims(&[2], &[0], &[], &[]),
            &[1000, 2, 2],
            &[2, 2],
            &[1000, 2, 2],
        );
        // Two batch axes, which both stretch: every left matrix with every right matrix.
        assert_shape(
            dims(&[3], &[2], &[0, 1], &[0, 1]),
            &[5, 1, 2, 2],
            &[1, 7, 2, 2],
            &[5, 7, 2, 2],
        );
        // The batch axis of the left operand is axis 1, so the result starts with its size.
        assert_shape(
            dims(&[2], &[1], &[1], &[0]),
            &[4, 6, 2],
            &[6, 2, 5],
            &[6, 4, 5],
        );
        // The dot product of two vectors has no axes left.
        assert_shape(dims(&[0], &[0], &[], &[]), &[3], &[3], &[]);
        // Nothing contracted: the outer product.
        assert_shape(dims(&[], &[], &[], &[]), &[3], &[4], &[3, 4]);
        // A batch of matrices times a batch of vectors.
        assert_shape(dims(&[2], &[1], &[0], &[0]), &[2, 3, 2], &[2, 2], &[2, 3]);
        // Two contracted axes.
        assert_shape(
            dims(&[1, 2], &[0, 1], &[], &[]),
            &[5, 2, 3],
            &[2, 3, 7],
            &[5, 7],
        );
    }

    #[test]
    fn test_axes_are_never_added_to_an_operand_with_fewer_axes() {
        // (5, 1, 2, 2) with (7, 2, 2): the extra leading axis of the left operand has no partner, so it
        // is a free axis, and the batch axis comes first. The result is not (5, 7, 2, 2), as it is for
        // the matmul of NumPy.
        assert_shape(
            dims(&[3], &[1], &[1], &[0]),
            &[5, 1, 2, 2],
            &[7, 2, 2],
            &[7, 5, 2, 2],
        );

        // To pair both leading axes, the right operand would need a batch axis for each of them. It is
        // not padded to get one.
        let result = infer(dims(&[3], &[1], &[0, 1], &[0]), &[5, 1, 2, 2], &[7, 2, 2]);
        assert!(matches!(
            result.unwrap_err(),
            MathOpError::AxisCountMismatch {
                kind: "batch",
                lhs: 2,
                rhs: 1
            }
        ));
    }

    #[test]
    fn test_axis_list_errors() {
        let (lhs, rhs) = (&[2, 3][..], &[3, 4][..]);
        let error = |d: DotDims| infer(d, lhs, rhs).unwrap_err();

        // The two lists of a pair have different lengths.
        assert!(matches!(
            error(dims(&[1], &[], &[], &[])),
            MathOpError::AxisCountMismatch {
                kind: "contracting",
                lhs: 1,
                rhs: 0
            }
        ));
        assert!(matches!(
            error(dims(&[], &[], &[0], &[])),
            MathOpError::AxisCountMismatch {
                kind: "batch",
                lhs: 1,
                rhs: 0
            }
        ));
        // An axis is listed twice for one operand: in two lists, or twice in one list.
        assert!(matches!(
            error(dims(&[0], &[0], &[0], &[1])),
            MathOpError::RepeatedAxis {
                operand: 0,
                axis: 0
            }
        ));
        assert!(matches!(
            error(dims(&[1, 1], &[0, 1], &[], &[])),
            MathOpError::RepeatedAxis {
                operand: 0,
                axis: 1
            }
        ));
        // An axis does not exist, in the left or in the right operand.
        assert!(matches!(
            error(dims(&[2], &[0], &[], &[])),
            MathOpError::InvalidAxis { axis: 2, ndim: 2 }
        ));
        assert!(matches!(
            error(dims(&[1], &[2], &[], &[])),
            MathOpError::InvalidAxis { axis: 2, ndim: 2 }
        ));
    }

    #[test]
    fn test_sizes_that_cannot_be_paired() {
        // Contracted axes must be equal. A size of 1 does not stretch there.
        assert!(matches!(
            infer(dims(&[1], &[0], &[], &[]), &[2, 3], &[4, 5]).unwrap_err(),
            MathOpError::PairedDimMismatch {
                kind: "contracting",
                ..
            }
        ));
        assert!(matches!(
            infer(dims(&[1], &[0], &[], &[]), &[2, 1], &[3, 5]).unwrap_err(),
            MathOpError::PairedDimMismatch {
                kind: "contracting",
                ..
            }
        ));
        // Batch axes must be equal or one of them 1.
        assert!(matches!(
            infer(dims(&[2], &[1], &[0], &[0]), &[3, 2, 2], &[4, 2, 2]).unwrap_err(),
            MathOpError::PairedDimMismatch { kind: "batch", .. }
        ));
    }

    #[test]
    fn test_bounded_axes() {
        // Which bounded batch pairs broadcast is checked against the elementwise rule in
        // `test_a_batch_pair_broadcasts_like_an_axis_of_an_elementwise_op`.
        let bounded = Dim::Bounded { max: 4000 };
        let two = Dim::Fixed(2);

        // A bounded free axis passes through: one fixed matrix for an unknown number of matrices.
        let result = infer_dims(
            dims(&[2], &[0], &[], &[]),
            vec![bounded, two, two],
            vec![two, two],
        );
        assert_eq!(result.unwrap()[0].shape, vec![bounded, two, two]);

        // A bounded batch axis cannot be compared with a size other than 1.
        let result = infer_dims(
            dims(&[2], &[1], &[0], &[0]),
            vec![bounded, two, two],
            vec![Dim::Fixed(5), two, two],
        );
        assert!(matches!(
            result.unwrap_err(),
            MathOpError::Tensor(TensorError::DynamicDim { .. })
        ));

        // A bounded contracted axis cannot be compared at all.
        let result = infer_dims(
            dims(&[1], &[0], &[], &[]),
            vec![two, bounded],
            vec![bounded, two],
        );
        assert!(matches!(
            result.unwrap_err(),
            MathOpError::Tensor(TensorError::DynamicDim { .. })
        ));
    }

    #[test]
    fn test_a_batch_pair_broadcasts_like_an_axis_of_an_elementwise_op() {
        use crate::tensor::broadcast_dims;
        let sizes = [
            Dim::Fixed(0),
            Dim::Fixed(1),
            Dim::Fixed(2),
            Dim::Fixed(3),
            Dim::Bounded { max: 4 },
            Dim::Bounded { max: 5 },
        ];
        // One batch axis and nothing else: a pair of sizes in, a size out.
        let op = dims(&[], &[], &[0], &[0]);
        for lhs in sizes {
            for rhs in sizes {
                let ours = op.output_shape(&[lhs], &[rhs]);
                let elementwise = broadcast_dims(&[lhs], &[rhs]);
                match (ours, elementwise) {
                    (Ok(ours), Ok(elementwise)) => {
                        assert_eq!(ours, elementwise, "{lhs} with {rhs}")
                    }
                    (Err(_), Err(_)) => {}
                    (ours, elementwise) => {
                        panic!("{lhs} with {rhs}: {ours:?} here, {elementwise:?} elementwise")
                    }
                }
            }
        }
    }

    // ---------- dtypes ----------

    #[test]
    fn test_dtypes_promote_and_the_result_keeps_the_promoted_dtype() {
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));
        let cases = [
            (DType::F32, DType::C64, DType::C64),
            (DType::F64, DType::C64, DType::C128),
            (DType::I32, DType::F32, DType::F64),
            // Integers keep their promoted dtype: there is no widening.
            (DType::I16, DType::I16, DType::I16),
            // An integer pair that the promotion table sends to a float.
            (DType::U64, DType::I64, DType::F64),
        ];
        for (lhs, rhs, expected) in cases {
            let result = op.infer_output_types(&[ty(lhs, &[2, 2]), ty(rhs, &[2, 2])]);
            assert_eq!(
                result.unwrap(),
                vec![ty(expected, &[2, 2])],
                "{lhs} with {rhs}"
            );
        }
    }

    #[test]
    fn test_every_dtype_pair_is_accepted_or_rejected_cleanly() {
        use crate::tensor::PrngKind;
        use DType::*;
        let all = [
            Bit, U8, U16, U32, U64, I8, I16, I32, I64, F32, F64, C64, C128,
        ];
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));
        for lhs in all {
            for rhs in all {
                let result = op.infer_output_types(&[ty(lhs, &[2, 2]), ty(rhs, &[2, 2])]);
                match result {
                    // Accepted: the result must be a dtype the op computes in.
                    Ok(out) => assert!(numeric(out[0].dtype), "{lhs} with {rhs}"),
                    // Rejected: only two `Bit` operands promote to `Bit`.
                    Err(MathOpError::UnsupportedPromotion { dtype: Bit, .. }) => {
                        assert_eq!((lhs, rhs), (Bit, Bit));
                    }
                    Err(other) => panic!("{lhs} with {rhs}: unexpected error {other}"),
                }
            }
        }
        // A PRNG key has no common dtype with anything, so it is rejected before the dtype filter.
        let key = Key(PrngKind::Philox4x32);
        for other in all.into_iter().chain([key]) {
            for (lhs, rhs) in [(key, other), (other, key)] {
                let result = op.infer_output_types(&[ty(lhs, &[2, 2]), ty(rhs, &[2, 2])]);
                assert!(
                    matches!(result.unwrap_err(), MathOpError::NoPromotion { .. }),
                    "{lhs} with {rhs}"
                );
            }
        }
    }

    // ---------- values ----------

    #[test]
    fn test_matrix_product() {
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));
        let a = f64s(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = f64s(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(
            op.eval(&[a, b]).unwrap(),
            vec![f64s(&[2, 2], &[19.0, 22.0, 43.0, 50.0])]
        );

        // Not square: (2x3) times (3x1).
        let a = f64s(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = f64s(&[3, 1], &[1.0, 0.0, -1.0]);
        assert_eq!(
            op.eval(&[a, b]).unwrap(),
            vec![f64s(&[2, 1], &[-2.0, -2.0])]
        );
    }

    #[test]
    fn test_one_matrix_for_many_with_or_without_a_batch_axis() {
        // Three matrices times one matrix. The one matrix is given without a batch axis, and again with
        // a batch axis of size 1 that stretches to 3. Both give the same values. Values from NumPy.
        let m = [1.0, 2.0, 3.0, 4.0];
        let expected = f64s(
            &[3, 2, 2],
            &[
                7.0, 10.0, 15.0, 22.0, 23.0, 34.0, 31.0, 46.0, 39.0, 58.0, 47.0, 70.0,
            ],
        );
        let no_batch = DotGeneral(dims(&[2], &[0], &[], &[]));
        let result = no_batch.eval(&[counting(&[3, 2, 2]), f64s(&[2, 2], &m)]);
        assert_eq!(result.unwrap(), vec![expected.clone()]);
        let stretched = DotGeneral(dims(&[2], &[1], &[0], &[0]));
        let result = stretched.eval(&[counting(&[3, 2, 2]), f64s(&[1, 2, 2], &m)]);
        assert_eq!(result.unwrap(), vec![expected]);
    }

    #[test]
    fn test_batch_axes_that_stretch_on_both_operands() {
        // (5, 1, 2, 2) with (1, 7, 2, 2). Values from NumPy.
        let op = DotGeneral(dims(&[3], &[2], &[0, 1], &[0, 1]));
        let out = op
            .eval(&[counting(&[5, 1, 2, 2]), counting(&[1, 7, 2, 2])])
            .unwrap();
        assert_eq!(out[0].shape(), &[5, 7, 2, 2]);
        let Tensor::F64(c) = &out[0] else {
            panic!("expected F64")
        };
        assert_eq!(c.sum(), 42770.0);
        let at = |i: usize, j: usize| -> Vec<f64> {
            c.index_axis(Axis(0), i)
                .index_axis(Axis(0), j)
                .iter()
                .copied()
                .collect()
        };
        assert_eq!(at(0, 0), [7.0, 10.0, 15.0, 22.0]);
        assert_eq!(at(2, 3), [267.0, 286.0, 323.0, 346.0]);
        assert_eq!(at(4, 6), [911.0, 946.0, 1015.0, 1054.0]);
    }

    #[test]
    fn test_a_batch_axis_in_the_middle_that_stretches() {
        // lhs (4, 1, 2): free 4, batch 1, contract 2. rhs (3, 2, 5): batch 3, contract 2, free 5.
        // The batch pair stretches from 1 to 3. Values from NumPy.
        let op = DotGeneral(dims(&[2], &[1], &[1], &[0]));
        let out = op
            .eval(&[counting(&[4, 1, 2]), counting(&[3, 2, 5])])
            .unwrap();
        assert_eq!(out[0].shape(), &[3, 4, 5]);
        let Tensor::F64(c) = &out[0] else {
            panic!("expected F64")
        };
        assert_eq!(c.sum(), 8520.0);
        assert_eq!(c[IxDyn(&[0, 0, 4])], 25.0);
        assert_eq!(c[IxDyn(&[2, 3, 0])], 355.0);
    }

    #[test]
    fn test_batch_pairs_listed_in_a_different_order() {
        // lhs batch axes (0, 1) pair with rhs batch axes (1, 0). Values from NumPy.
        let op = DotGeneral(dims(&[3], &[2], &[0, 1], &[1, 0]));
        let lhs = counting(&[2, 3, 2, 2]);
        let out = op.eval(&[lhs.clone(), counting(&[3, 2, 2, 2])]).unwrap();
        assert_eq!(out[0].shape(), &[2, 3, 2, 2]);
        let Tensor::F64(c) = &out[0] else {
            panic!("expected F64")
        };
        assert_eq!(c.sum(), 9124.0);
        assert_eq!(c[IxDyn(&[0, 0, 0, 0])], 7.0);
        assert_eq!(c[IxDyn(&[1, 2, 0, 0])], 947.0);

        // The same with the right operand stretching along its axis 1.
        let out = op.eval(&[lhs, counting(&[3, 1, 2, 2])]).unwrap();
        assert_eq!(out[0].shape(), &[2, 3, 2, 2]);
        let Tensor::F64(c) = &out[0] else {
            panic!("expected F64")
        };
        assert_eq!(c.sum(), 4436.0);
        assert_eq!(c[IxDyn(&[1, 2, 0, 0])], 431.0);
    }

    #[test]
    fn test_two_batch_axes_and_a_contracted_last_axis() {
        // 'bhqd,bhkd->bhqk': the last axis of both operands is contracted. Values from NumPy.
        let op = DotGeneral(dims(&[3], &[3], &[0, 1], &[0, 1]));
        let q = f64s(&[2, 2, 3, 2], &(0..24).map(f64::from).collect::<Vec<_>>());
        let k = f64s(&[2, 2, 4, 2], &(0..32).map(f64::from).collect::<Vec<_>>());
        let out = op.eval(&[q, k]).unwrap();
        assert_eq!(out[0].shape(), &[2, 2, 3, 4]);
        let Tensor::F64(scores) = &out[0] else {
            panic!("expected F64")
        };
        assert_eq!(scores.sum(), 22896.0);
        assert_eq!(scores[IxDyn(&[1, 1, 2, 3])], 1373.0);
        assert_eq!(scores[IxDyn(&[0, 1, 0, 2])], 163.0);
    }

    #[test]
    fn test_vectors() {
        let v = f64s(&[3], &[1.0, 2.0, 3.0]);
        let w = f64s(&[3], &[4.0, 5.0, 6.0]);
        let dot = DotGeneral(dims(&[0], &[0], &[], &[]));
        assert_eq!(
            dot.eval(&[v.clone(), w.clone()]).unwrap(),
            vec![f64s(&[], &[32.0])]
        );
        let outer = DotGeneral(dims(&[], &[], &[], &[]));
        assert_eq!(
            outer.eval(&[v, w]).unwrap(),
            vec![f64s(
                &[3, 3],
                &[4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 12.0, 15.0, 18.0]
            )]
        );
    }

    #[test]
    fn test_axes_of_size_zero() {
        // An empty batch gives an empty result.
        let empty = f64s(&[0, 2, 2], &[]);
        let out = DotGeneral(dims(&[2], &[1], &[0], &[0]))
            .eval(&[empty.clone(), empty])
            .unwrap();
        assert_eq!(out[0].shape(), &[0, 2, 2]);

        // A sum over an empty axis is zero.
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));
        let out = op.eval(&[f64s(&[2, 0], &[]), f64s(&[0, 3], &[])]).unwrap();
        assert_eq!(out, vec![f64s(&[2, 3], &[0.0; 6])]);
    }

    #[test]
    fn test_complex_values_are_not_conjugated() {
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));
        let i = Tensor::C128(array(&[1, 1], &[Complex64::new(0.0, 1.0)]));
        let result = op.eval(&[i.clone(), i]).unwrap();
        assert_eq!(
            result,
            vec![Tensor::C128(array(&[1, 1], &[Complex64::new(-1.0, 0.0)]))]
        );
    }

    #[test]
    fn test_operands_of_different_dtypes_are_promoted() {
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));
        let a = Tensor::F32(array(&[1, 1], &[2.0_f32]));
        let b = Tensor::C64(array(&[1, 1], &[Complex32::new(1.0, 1.0)]));
        let result = op.eval(&[a, b]).unwrap();
        assert_eq!(
            result,
            vec![Tensor::C64(array(&[1, 1], &[Complex32::new(2.0, 2.0)]))]
        );
    }

    #[test]
    fn test_integer_products() {
        let op = DotGeneral(dims(&[1], &[0], &[], &[]));

        // Without overflow.
        let a = Tensor::I16(array(&[2, 2], &[1, 2, 3, 4]));
        let b = Tensor::I16(array(&[2, 2], &[5, 6, 7, 8]));
        assert_eq!(
            op.eval(&[a, b]).unwrap(),
            vec![Tensor::I16(array(&[2, 2], &[19, 22, 43, 50]))]
        );

        // Mixed integer widths promote: I8 with U8 is computed in I16.
        let a = Tensor::I8(array(&[1, 2], &[-100, 100]));
        let b = Tensor::U8(array(&[2, 1], &[3, 2]));
        assert_eq!(
            op.eval(&[a, b]).unwrap(),
            vec![Tensor::I16(array(&[1, 1], &[-100]))]
        );

        // U8: 200 * 200 + 100 * 1 does not fit, and wraps. Values from NumPy.
        let u = Tensor::U8(array(&[2, 2], &[200, 100, 1, 1]));
        let result = op.eval(&[u.clone(), u]).unwrap();
        assert_eq!(
            result,
            vec![Tensor::U8(array(&[2, 2], &[164, 132, 201, 101]))]
        );

        // I32: 50000 * 50000 + 50000 wraps to a negative number.
        let i = Tensor::I32(array(&[2, 2], &[50000, 50000, 1, 1]));
        let result = op.eval(&[i.clone(), i]).unwrap();
        assert_eq!(
            result,
            vec![Tensor::I32(array(
                &[2, 2],
                &[-1_794_917_296, -1_794_917_296, 50001, 50001]
            ))]
        );
    }

    #[test]
    fn test_evaluation_agrees_with_inference() {
        let op = DotGeneral(dims(&[3], &[2], &[0, 1], &[0, 1]));
        let (a, b) = (counting(&[5, 1, 2, 3]), counting(&[1, 7, 3, 4]));
        let inferred = op
            .infer_output_types(&[a.tensor_type(), b.tensor_type()])
            .unwrap();
        let result = op.eval(&[a, b]).unwrap();
        assert!(result[0].matches(&inferred[0]));
    }

    #[test]
    fn test_a_function_checks_and_evaluates_the_op() {
        let mut f = ProgramFunction::new();
        let a = f.add_parameter(ty(DType::F64, &[5, 1, 2, 2]));
        let b = f.add_parameter(ty(DType::F64, &[1, 7, 2, 2]));
        let c = f.add_parameter(ty(DType::F64, &[4, 7, 2, 2]));
        let pairwise = dims(&[3], &[2], &[0, 1], &[0, 1]);

        // Broadcasting batch axes: accepted, with the inferred type.
        let out = f.add_op(DotGeneral(pairwise.clone()), &[a, b]).unwrap()[0];
        assert_eq!(f.type_of(out).unwrap(), &ty(DType::F64, &[5, 7, 2, 2]));

        // Batch sizes that cannot be paired: rejected, and nothing is added.
        let count_before = f.instruction_count();
        let result = f.add_op(DotGeneral(pairwise), &[a, c]);
        assert!(matches!(result, Err(FunctionError::TypeError { .. })));
        assert_eq!(f.instruction_count(), count_before);

        // The function evaluates.
        f.add_result(out).unwrap();
        assert!(f.has_builtin_eval());
        let result = f.eval(&[
            counting(&[5, 1, 2, 2]),
            counting(&[1, 7, 2, 2]),
            counting(&[4, 7, 2, 2]),
        ]);
        assert_eq!(result.unwrap()[0].shape(), &[5, 7, 2, 2]);
    }

    #[test]
    fn test_a_bounded_batch_axis_meets_a_size_of_one_when_evaluated() {
        let bounded = Dim::Bounded { max: 8 };
        let two = Dim::Fixed(2);
        let pairwise = dims(&[2], &[1], &[0], &[0]);

        // The number of matrices on the left is only bounded, and there is one matrix on the right,
        // with a batch axis of size 1. The op is accepted, and the result is bounded too.
        let mut f = ProgramFunction::new();
        let a = f.add_parameter(TensorType {
            dtype: DType::F64,
            shape: vec![bounded, two, two],
        });
        let b = f.add_parameter(ty(DType::F64, &[1, 2, 2]));
        let out = f.add_op(DotGeneral(pairwise.clone()), &[a, b]).unwrap()[0];
        assert_eq!(f.type_of(out).unwrap().shape, vec![bounded, two, two]);

        // The size of 1 stretches to the size that the left operand has when the function runs.
        f.add_result(out).unwrap();
        for n in [1, 3, 8] {
            let result = f
                .eval(&[counting(&[n, 2, 2]), counting(&[1, 2, 2])])
                .unwrap();
            assert_eq!(result[0].shape(), &[n, 2, 2], "n = {n}");
        }
        // More than the bound is refused by the function.
        assert!(
            f.eval(&[counting(&[9, 2, 2]), counting(&[1, 2, 2])])
                .is_err()
        );

        // A bounded axis against a fixed size other than 1 is refused when the op is added.
        let mut g = ProgramFunction::new();
        let a = g.add_parameter(TensorType {
            dtype: DType::F64,
            shape: vec![bounded, two, two],
        });
        let b = g.add_parameter(ty(DType::F64, &[5, 2, 2]));
        assert!(g.add_op(DotGeneral(pairwise), &[a, b]).is_err());
    }

    #[test]
    fn test_stacks_of_2x2_matrices() {
        let pairwise = DotGeneral(dims(&[2], &[1], &[0], &[0]));
        let values = |count: usize, seed: usize| -> Vec<f64> {
            (0..count)
                .map(|i| ((i * 7 + seed * 5) % 11) as f64 - 5.0)
                .collect()
        };
        // `left` and `right` are the numbers of matrices; each is equal, or one of them is 1.
        for (left, right) in [(0, 0), (1, 1), (5, 5), (5, 1), (1, 5)] {
            let (a, b) = (values(left * 4, 1), values(right * 4, 2));
            let mut expected = Vec::new();
            for t in 0..left.max(right) {
                let (t_left, t_right) = (
                    if left == 1 { 0 } else { t },
                    if right == 1 { 0 } else { t },
                );
                for i in 0..2 {
                    for j in 0..2 {
                        let sum: f64 = (0..2)
                            .map(|k| a[t_left * 4 + i * 2 + k] * b[t_right * 4 + k * 2 + j])
                            .sum();
                        expected.push(sum);
                    }
                }
            }
            let result = pairwise
                .eval(&[f64s(&[left, 2, 2], &a), f64s(&[right, 2, 2], &b)])
                .unwrap();
            assert_eq!(
                result,
                vec![f64s(&[left.max(right), 2, 2], &expected)],
                "{left} and {right} matrices"
            );
        }

        // Two batch axes, one stretched on each side: `(2, 1)` with `(1, 3)` pairs every left
        // matrix with every right one.
        let two_batch_axes = DotGeneral(dims(&[3], &[2], &[0, 1], &[0, 1]));
        let (a, b) = (values(2 * 4, 3), values(3 * 4, 4));
        let mut expected = Vec::new();
        for s in 0..2 {
            for t in 0..3 {
                for i in 0..2 {
                    for j in 0..2 {
                        let sum: f64 = (0..2)
                            .map(|k| a[s * 4 + i * 2 + k] * b[t * 4 + k * 2 + j])
                            .sum();
                        expected.push(sum);
                    }
                }
            }
        }
        let result = two_batch_axes
            .eval(&[f64s(&[2, 1, 2, 2], &a), f64s(&[1, 3, 2, 2], &b)])
            .unwrap();
        assert_eq!(result, vec![f64s(&[2, 3, 2, 2], &expected)]);
    }

    /// The same for complex numbers, whose products are not conjugated: the 2x2 path serves them
    /// too.
    #[test]
    fn test_stacks_of_2x2_complex_matrices() {
        let pairwise = DotGeneral(dims(&[2], &[1], &[0], &[0]));
        let count = 3;
        let values = |seed: usize| -> Vec<Complex64> {
            (0..count * 4)
                .map(|i| {
                    let re = ((i * 7 + seed * 5) % 11) as f64 - 5.0;
                    let im = ((i * 5 + seed * 3) % 7) as f64 - 3.0;
                    Complex64::new(re, im)
                })
                .collect()
        };
        let (a, b) = (values(1), values(2));
        let mut expected = Vec::new();
        for t in 0..count {
            for i in 0..2 {
                for j in 0..2 {
                    expected.push(
                        (0..2)
                            .map(|k| a[t * 4 + i * 2 + k] * b[t * 4 + k * 2 + j])
                            .sum::<Complex64>(),
                    );
                }
            }
        }
        let result = pairwise
            .eval(&[
                Tensor::C128(array(&[count, 2, 2], &a)),
                Tensor::C128(array(&[count, 2, 2], &b)),
            ])
            .unwrap();
        assert_eq!(result, vec![Tensor::C128(array(&[count, 2, 2], &expected))]);
    }

    /// Stacks of 2x2 matrices whose axes are in another order, so the operands are not row-major
    /// stacks, give the same products as the hand-written ones.
    #[test]
    fn test_stacks_of_2x2_matrices_in_another_axis_order() {
        let count = 5;
        let a: Vec<f64> = (0..count * 4)
            .map(|i| ((i * 7 + 5) % 11) as f64 - 5.0)
            .collect();
        let b: Vec<f64> = (0..count * 4)
            .map(|i| ((i * 7 + 10) % 11) as f64 - 5.0)
            .collect();
        // `lhs[i][k][t]` is entry (i, k) of matrix t of `a`, and `rhs[k][t][j]` is entry (k, j) of
        // matrix t of `b`.
        let mut lhs = vec![0.0; count * 4];
        let mut rhs = vec![0.0; count * 4];
        for t in 0..count {
            for x in 0..2 {
                for y in 0..2 {
                    lhs[x * 2 * count + y * count + t] = a[t * 4 + x * 2 + y];
                    rhs[x * 2 * count + t * 2 + y] = b[t * 4 + x * 2 + y];
                }
            }
        }
        let op = DotGeneral(dims(&[1], &[0], &[2], &[1]));
        let result = op
            .eval(&[f64s(&[2, 2, count], &lhs), f64s(&[2, count, 2], &rhs)])
            .unwrap();
        let mut expected = Vec::new();
        for t in 0..count {
            for i in 0..2 {
                for j in 0..2 {
                    expected.push(
                        (0..2)
                            .map(|k| a[t * 4 + i * 2 + k] * b[t * 4 + k * 2 + j])
                            .sum::<f64>(),
                    );
                }
            }
        }
        assert_eq!(result, vec![f64s(&[count, 2, 2], &expected)]);
    }
    /// The 2x2 kernel for integers wraps around on overflow, as the general integer loop does.
    #[test]
    fn test_stacks_of_2x2_integer_matrices_wrap() {
        let pairwise = DotGeneral(dims(&[2], &[1], &[0], &[0]));
        for count in [0, 1, 5] {
            let a: Vec<i8> = (0..count * 4)
                .map(|i| ((i * 37 + 11) % 251) as i8)
                .collect();
            let b: Vec<i8> = (0..count * 4).map(|i| ((i * 53 + 7) % 241) as i8).collect();
            let mut expected = Vec::new();
            for t in 0..count {
                for i in 0..2 {
                    for j in 0..2 {
                        let mut sum = 0i8;
                        for l in 0..2 {
                            let term = a[t * 4 + i * 2 + l].wrapping_mul(b[t * 4 + l * 2 + j]);
                            sum = sum.wrapping_add(term);
                        }
                        expected.push(sum);
                    }
                }
            }
            let result = pairwise
                .eval(&[
                    Tensor::I8(array(&[count, 2, 2], &a)),
                    Tensor::I8(array(&[count, 2, 2], &b)),
                ])
                .unwrap();
            assert_eq!(
                result,
                vec![Tensor::I8(array(&[count, 2, 2], &expected))],
                "{count} matrices"
            );
        }
    }
    /// The products `a[s]` times `b[t]` for the pairs `(s, t)`, written out by hand, where `a`
    /// holds `m x k` matrices and `b` holds `k x n` matrices, in row-major order. `k` must not be
    /// 0.
    fn naive_products<T>(
        a: &[T],
        b: &[T],
        (m, k, n): (usize, usize, usize),
        pairs: &[(usize, usize)],
    ) -> Vec<T>
    where
        T: Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
    {
        let mut out = Vec::new();
        for &(s, t) in pairs {
            for i in 0..m {
                for j in 0..n {
                    let entry = |l: usize| a[s * m * k + i * k + l] * b[t * k * n + l * n + j];
                    out.push((1..k).fold(entry(0), |sum, l| sum + entry(l)));
                }
            }
        }
        out
    }

    /// Two batch axes that are each stretched, `(L, 1)` with `(1, R)`, pair every left matrix with
    /// every right one. Each operand is then read as its own stack, not stretched to the size of
    /// the result. This test covers that path, for the 2x2 kernel and for larger matrices, an empty
    /// batch, and integers.
    #[test]
    fn test_two_stretched_batch_axes() {
        let op = DotGeneral(dims(&[3], &[2], &[0, 1], &[0, 1]));
        for (left, right, size) in [(2, 3, 2), (2, 3, 3), (4, 2, 12), (0, 3, 2), (2, 3, 0)] {
            let a: Vec<f64> = (0..left * size * size)
                .map(|i| ((i * 7 + 3) % 11) as f64 - 5.0)
                .collect();
            let b: Vec<f64> = (0..right * size * size)
                .map(|i| ((i * 5 + 1) % 13) as f64 - 6.0)
                .collect();
            let pairs: Vec<(usize, usize)> = (0..left)
                .flat_map(|s| (0..right).map(move |t| (s, t)))
                .collect();
            let expected = naive_products(&a, &b, (size, size, size), &pairs);
            let result = op
                .eval(&[
                    f64s(&[left, 1, size, size], &a),
                    f64s(&[1, right, size, size], &b),
                ])
                .unwrap();
            assert_eq!(
                result,
                vec![f64s(&[left, right, size, size], &expected)],
                "{left} and {right} matrices of size {size}"
            );
        }

        let a: Vec<i64> = (0..2 * 4).map(|i| (i * 7 % 11) as i64 - 5).collect();
        let b: Vec<i64> = (0..3 * 4).map(|i| (i * 5 % 13) as i64 - 6).collect();
        let pairs: Vec<(usize, usize)> = (0..2).flat_map(|s| (0..3).map(move |t| (s, t))).collect();
        let result = op
            .eval(&[
                Tensor::I64(array(&[2, 1, 2, 2], &a)),
                Tensor::I64(array(&[1, 3, 2, 2], &b)),
            ])
            .unwrap();
        let expected = naive_products(&a, &b, (2, 2, 2), &pairs);
        assert_eq!(result, vec![Tensor::I64(array(&[2, 3, 2, 2], &expected))]);
    }

    /// Small matrices, up to 8x8, are multiplied with a plain loop, and larger ones with the matrix
    /// product of `ndarray`. Both give the products written out by hand, also for matrices that are
    /// not square, and for complex numbers.
    #[test]
    fn test_small_and_larger_matrices() {
        let pairwise = DotGeneral(dims(&[2], &[1], &[0], &[0]));
        let count = 4;
        for (m, k, n) in [(3, 3, 3), (8, 8, 8), (9, 9, 9), (3, 5, 2), (1, 4, 6)] {
            let a: Vec<f64> = (0..count * m * k)
                .map(|i| ((i * 7 + 3) % 11) as f64 - 5.0)
                .collect();
            let b: Vec<f64> = (0..count * k * n)
                .map(|i| ((i * 5 + 1) % 13) as f64 - 6.0)
                .collect();
            let pairs: Vec<(usize, usize)> = (0..count).map(|t| (t, t)).collect();
            let result = pairwise
                .eval(&[f64s(&[count, m, k], &a), f64s(&[count, k, n], &b)])
                .unwrap();
            let expected = naive_products(&a, &b, (m, k, n), &pairs);
            assert_eq!(
                result,
                vec![f64s(&[count, m, n], &expected)],
                "{m}x{k} times {k}x{n}"
            );
        }

        let values = |len: usize, seed: usize| -> Vec<Complex64> {
            (0..len)
                .map(|i| {
                    let re = ((i * 7 + seed * 5) % 11) as f64 - 5.0;
                    let im = ((i * 5 + seed * 3) % 7) as f64 - 3.0;
                    Complex64::new(re, im)
                })
                .collect()
        };
        let (a, b) = (values(count * 9, 1), values(count * 9, 2));
        let pairs: Vec<(usize, usize)> = (0..count).map(|t| (t, t)).collect();
        let result = pairwise
            .eval(&[
                Tensor::C128(array(&[count, 3, 3], &a)),
                Tensor::C128(array(&[count, 3, 3], &b)),
            ])
            .unwrap();
        let expected = naive_products(&a, &b, (3, 3, 3), &pairs);
        assert_eq!(result, vec![Tensor::C128(array(&[count, 3, 3], &expected))]);
    }
}

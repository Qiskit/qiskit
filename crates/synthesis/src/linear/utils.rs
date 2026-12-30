// This code is part of Qiskit.
//
// (C) Copyright IBM 2024
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use ndarray::{
    Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2, Axis, Zip, azip, concatenate, s,
};
use rand::prelude::*;
use rand::rngs::SysRng;
use rand_pcg::Pcg64Mcg;
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::prelude::IntoParallelIterator;

use qiskit_util::getenv_use_multiple_threads;

/// Specifies the minimum number of qubits in order to parallelize computations
/// (this number is chosen based on several local experiments).
const PARALLEL_THRESHOLD: usize = 10;

/// Binary matrix multiplication
pub fn binary_matmul_inner(
    mat1: ArrayView2<bool>,
    mat2: ArrayView2<bool>,
) -> Result<Array2<bool>, String> {
    let n1_rows = mat1.nrows();
    let n1_cols = mat1.ncols();
    let n2_rows = mat2.nrows();
    let n2_cols = mat2.ncols();
    if n1_cols != n2_rows {
        return Err(format!(
            "Cannot multiply matrices with inappropriate dimensions {n1_cols}, {n2_rows}"
        ));
    }

    let run_in_parallel = getenv_use_multiple_threads();

    if n1_rows < PARALLEL_THRESHOLD || !run_in_parallel {
        Ok(Array2::from_shape_fn((n1_rows, n2_cols), |(i, j)| {
            (0..n2_rows)
                .map(|k| mat1[[i, k]] & mat2[[k, j]])
                .fold(false, |acc, v| acc ^ v)
        }))
    } else {
        let mut result = Array2::from_elem((n1_rows, n2_cols), false);
        result
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(i, mut row)| {
                for j in 0..n2_cols {
                    row[j] = (0..n2_rows)
                        .map(|k| mat1[[i, k]] & mat2[[k, j]])
                        .fold(false, |acc, v| acc ^ v)
                }
            });
        Ok(result)
    }
}

/// Gauss elimination of a matrix mat with m rows and n columns.
/// If full_elim = True, it allows full elimination of mat[:, 0 : ncols]
/// Returns the matrix mat, and the permutation perm that was done on the rows during the process.
/// perm[0 : rank] represents the indices of linearly independent rows in the original matrix.
pub fn gauss_elimination_with_perm_inner(
    mut mat: ArrayViewMut2<bool>,
    ncols: Option<usize>,
    full_elim: Option<bool>,
) -> Vec<usize> {
    let (m, mut n) = (mat.nrows(), mat.ncols()); // no. of rows and columns
    if let Some(ncols_val) = ncols {
        n = usize::min(n, ncols_val); // no. of active columns
    }
    let mut perm: Vec<usize> = Vec::from_iter(0..m);

    let mut r = 0; // current rank
    let k = 0; // current pivot column
    let mut new_k = 0;
    while (r < m) && (k < n) {
        let mut is_non_zero = false;
        let mut new_r = r;
        for j in k..n {
            new_k = k;
            for i in r..m {
                if mat[(i, j)] {
                    is_non_zero = true;
                    new_k = j;
                    new_r = i;
                    break;
                }
            }
            if is_non_zero {
                break;
            }
        }
        if !is_non_zero {
            return perm; // A is in the canonical form
        }

        if new_r != r {
            let temp_r = mat.slice_mut(s![r, ..]).to_owned();
            let temp_new_r = mat.slice_mut(s![new_r, ..]).to_owned();
            mat.slice_mut(s![r, ..]).assign(&temp_new_r);
            mat.slice_mut(s![new_r, ..]).assign(&temp_r);
            perm.swap(r, new_r);
        }

        // Copy source row to avoid trying multiple borrows at once
        let row0 = mat.row(r).to_owned();
        mat.axis_iter_mut(Axis(0))
            .enumerate()
            .filter(|(i, row)| {
                (full_elim == Some(true) && (*i < r) && row[new_k])
                    || (*i > r && *i < m && row[new_k])
            })
            .for_each(|(_i, mut row)| {
                row.zip_mut_with(&row0, |x, &y| *x ^= y);
            });

        r += 1;
    }
    perm
}

/// Compact 64-bit word-packed binary matrix over GF(2).
///
/// Compared to [`gauss_elimination_with_perm_inner`], which operates on
/// `ArrayViewMut2<bool>` (one byte per bit with per-row heap allocations),
/// `BitMatrix` packs 64 entries per `u64` word for word-level row swaps and
/// XOR eliminations with zero per-row allocations. Its
/// [`BitMatrix::gauss_elimination_with_perm`] method follows the exact same
/// column-major pivot selection order and produces the exact same canonical
/// form and row permutation as [`gauss_elimination_with_perm_inner`], while
/// advancing the pivot column search past already-zeroed columns and returning
/// `(rank, perm)` directly.
pub struct BitMatrix {
    nrows: usize,
    ncols: usize,
    words_per_row: usize,
    data: Vec<u64>,
}

impl BitMatrix {
    /// Create a zero-initialized `nrows x ncols` bit-packed binary matrix.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        let words_per_row = ncols.div_ceil(64);
        Self {
            nrows,
            ncols,
            words_per_row,
            data: vec![0u64; nrows * words_per_row],
        }
    }

    /// Construct a `BitMatrix` from a 2D boolean `ndarray` view.
    pub fn from_array_view(mat: ArrayView2<bool>) -> Self {
        let (nrows, ncols) = (mat.nrows(), mat.ncols());
        let mut bm = Self::new(nrows, ncols);
        for i in 0..nrows {
            for j in 0..ncols {
                if mat[[i, j]] {
                    bm.set(i, j);
                }
            }
        }
        bm
    }

    /// Convert a column slice `[col_start..col_start + out_ncols]` into an `Array2<bool>`.
    pub fn slice_cols_to_array2(&self, col_start: usize, out_ncols: usize) -> Array2<bool> {
        debug_assert!(col_start + out_ncols <= self.ncols);
        let mut out = Array2::from_elem((self.nrows, out_ncols), false);
        for i in 0..self.nrows {
            for j in 0..out_ncols {
                if self.get(i, col_start + j) {
                    out[[i, j]] = true;
                }
            }
        }
        out
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> bool {
        (self.data[r * self.words_per_row + (c >> 6)] >> (c & 63)) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize) {
        self.data[r * self.words_per_row + (c >> 6)] |= 1u64 << (c & 63);
    }

    #[inline]
    pub fn swap_rows(&mut self, r1: usize, r2: usize) {
        if r1 == r2 {
            return;
        }
        let w = self.words_per_row;
        let off1 = r1 * w;
        let off2 = r2 * w;
        for k in 0..w {
            self.data.swap(off1 + k, off2 + k);
        }
    }

    #[inline]
    pub fn xor_row_into(&mut self, src: usize, dst: usize) {
        debug_assert_ne!(src, dst);
        let w = self.words_per_row;
        let src_off = src * w;
        let dst_off = dst * w;
        for k in 0..w {
            self.data[dst_off + k] ^= self.data[src_off + k];
        }
    }

    /// Gaussian elimination over GF(2) matching [`gauss_elimination_with_perm_inner`]'s
    /// exact column-major pivot selection order.
    ///
    /// If `ncols` is `Some(k)`, elimination is restricted to the first `min(self.ncols, k)`
    /// columns while applying row operations across all columns.
    /// If `full_elim` is `true`, entries both above and below each pivot are eliminated.
    ///
    /// Returns `(rank, perm)` where `perm[0..rank]` are the indices of linearly
    /// independent rows in the original matrix.
    pub fn gauss_elimination_with_perm(
        &mut self,
        ncols: Option<usize>,
        full_elim: bool,
    ) -> (usize, Vec<usize>) {
        let m = self.nrows;
        let n = match ncols {
            Some(k) => usize::min(self.ncols, k),
            None => self.ncols,
        };
        let mut perm: Vec<usize> = (0..m).collect();
        let mut r = 0usize;
        let mut start_col = 0usize;

        while r < m && start_col < n {
            let mut pivot = None;
            'outer: for j in start_col..n {
                for i in r..m {
                    if self.get(i, j) {
                        pivot = Some((i, j));
                        break 'outer;
                    }
                }
            }
            let Some((new_r, new_k)) = pivot else {
                break;
            };
            if new_r != r {
                self.swap_rows(r, new_r);
                perm.swap(r, new_r);
            }
            if full_elim {
                for i in 0..r {
                    if self.get(i, new_k) {
                        self.xor_row_into(r, i);
                    }
                }
            }
            for i in (r + 1)..m {
                if self.get(i, new_k) {
                    self.xor_row_into(r, i);
                }
            }
            r += 1;
            start_col = new_k + 1;
        }
        (r, perm)
    }

    /// In-place Gauss-Jordan elimination on an augmented matrix `[A | B]` of shape
    /// `(n, n + rhs_cols)`, transforming `[A | B] -> [I | A^{-1} B]`.
    ///
    /// Returns `Err` if the leading `n x n` block `A` is singular.
    pub fn solve_left_inverse_product(&mut self) -> Result<(), String> {
        let n = self.nrows;
        debug_assert!(self.ncols >= n);
        for j in 0..n {
            let pivot = (j..n).find(|&i| self.get(i, j));
            let Some(p) = pivot else {
                return Err("The matrix is not invertible.".to_string());
            };
            self.swap_rows(j, p);
            for i in 0..n {
                if i != j && self.get(i, j) {
                    self.xor_row_into(j, i);
                }
            }
        }
        Ok(())
    }
}

/// Given a boolean matrix A after Gaussian elimination, computes its rank
/// (i.e. simply the number of nonzero rows)
pub fn compute_rank_after_gauss_elim_inner(mat: ArrayView2<bool>) -> usize {
    let rank: usize = mat
        .axis_iter(Axis(0))
        .map(|row| row.fold(false, |out, val| out | *val) as usize)
        .sum();
    rank
}

/// Given a boolean matrix mat computes its rank
pub fn compute_rank_inner(mat: ArrayView2<bool>) -> usize {
    let mut temp_mat = mat.to_owned();
    gauss_elimination_with_perm_inner(temp_mat.view_mut(), None, Some(false));
    compute_rank_after_gauss_elim_inner(temp_mat.view())
}

/// Given a square boolean matrix mat, tries to compute its inverse.
pub fn calc_inverse_matrix_inner(
    mat: ArrayView2<bool>,
    verify: bool,
) -> Result<Array2<bool>, String> {
    if mat.shape()[0] != mat.shape()[1] {
        return Err("Matrix to invert is a non-square matrix.".to_string());
    }
    let n = mat.shape()[0];

    // concatenate the matrix and identity
    let identity_matrix: Array2<bool> = Array2::from_shape_fn((n, n), |(i, j)| i == j);
    let mut mat1 = concatenate(Axis(1), &[mat.view(), identity_matrix.view()]).unwrap();

    gauss_elimination_with_perm_inner(mat1.view_mut(), None, Some(true));

    let r = compute_rank_after_gauss_elim_inner(mat1.slice(s![.., 0..n]));
    if r < n {
        return Err("The matrix is not invertible.".to_string());
    }

    let invmat = mat1.slice(s![.., n..2 * n]).to_owned();

    if verify {
        let mat2 = binary_matmul_inner(mat, (&invmat).into())?;
        let identity_matrix: Array2<bool> = Array2::from_shape_fn((n, n), |(i, j)| i == j);
        if mat2.ne(&identity_matrix) {
            return Err("The inverse matrix is not correct.".to_string());
        }
    }

    Ok(invmat)
}

/// Mutate a matrix inplace by adding the value of the ``ctrl`` row to the
/// ``target`` row. If ``add_cols`` is true, add columns instead of rows.
pub fn _add_row_or_col(mut mat: ArrayViewMut2<bool>, add_cols: &bool, ctrl: usize, trgt: usize) {
    // get the two rows (or columns)
    let info = if *add_cols {
        (s![.., ctrl], s![.., trgt])
    } else {
        (s![ctrl, ..], s![trgt, ..])
    };
    let (row0, mut row1) = mat.multi_slice_mut(info);

    // add them inplace
    row1.zip_mut_with(&row0, |x, &y| *x ^= y);
}

/// Perform ROW operation on a matrix mat
pub fn _row_op(mat: ArrayViewMut2<bool>, ctrl: usize, trgt: usize) {
    _add_row_or_col(mat, &false, ctrl, trgt);
}

/// Perform COL operation on a matrix mat
pub fn _col_op(mat: ArrayViewMut2<bool>, ctrl: usize, trgt: usize) {
    _add_row_or_col(mat, &true, ctrl, trgt);
}

/// Returns the element-wise sum of two boolean rows (i.e. addition modulo 2)
pub fn _row_sum(row_1: ArrayView1<bool>, row_2: ArrayView1<bool>) -> Result<Array1<bool>, String> {
    if row_1.len() != row_2.len() {
        Err(format!(
            "row sum performed on rows with different lengths ({} and {})",
            row_1.len(),
            row_2.len()
        ))
    } else {
        Ok((0..row_1.len()).map(|i| row_1[i] ^ row_2[i]).collect())
    }
}

/// Generate a random invertible n x n binary matrix.
pub fn random_invertible_binary_matrix_inner(num_qubits: usize, seed: Option<u64>) -> Array2<bool> {
    let mut rng = match seed {
        Some(seed) => Pcg64Mcg::seed_from_u64(seed),
        None => Pcg64Mcg::try_from_rng(&mut SysRng).unwrap(),
    };

    let mut matrix = Array2::from_elem((num_qubits, num_qubits), false);

    loop {
        for value in matrix.iter_mut() {
            *value = rng.random_bool(0.5);
        }

        let rank = compute_rank_inner(matrix.view());
        if rank == num_qubits {
            break;
        }
    }
    matrix
}

/// Check that a binary matrix is invertible.
pub fn check_invertible_binary_matrix_inner(mat: ArrayView2<bool>) -> bool {
    if mat.nrows() != mat.ncols() {
        return false;
    }
    let rank = compute_rank_inner(mat);
    rank == mat.nrows()
}

/// Mutate matrix ``mat`` in-place by swapping the contents of rows ``i`` and ``j``.
pub fn swap_rows_inner(mut mat: ArrayViewMut2<bool>, i: usize, j: usize) {
    let (mut x, mut y) = mat.multi_slice_mut((s![i, ..], s![j, ..]));
    azip!((x in &mut x, y in &mut y) (*x, *y) = (*y, *x));
}

/// Mutate matrix ``mat`` in-place by replacing the contents of row ``i`` by ``row``.
pub fn replace_row_inner(mut mat: ArrayViewMut2<bool>, i: usize, row: ArrayView1<bool>) {
    let mut x = mat.slice_mut(s![i, ..]);
    let y = row.slice(s![..]);
    Zip::from(&mut x).and(&y).for_each(|x, &y| *x = y);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_matrix_gauss_elimination_matches_inner() {
        let mut rng = Pcg64Mcg::seed_from_u64(12345);
        for &(m, n, ncols, full_elim) in &[
            (4, 4, None, false),
            (4, 4, None, true),
            (6, 12, Some(6), false),
            (6, 12, Some(6), true),
            (10, 7, None, false),
            (17, 34, Some(17), false),
            (70, 140, Some(70), false),
        ] {
            let mat = Array2::from_shape_fn((m, n), |_| rng.random_bool(0.5));
            let mut mat_inner = mat.clone();
            let perm_inner =
                gauss_elimination_with_perm_inner(mat_inner.view_mut(), ncols, Some(full_elim));
            let active = ncols.unwrap_or(n);
            let rank_inner = compute_rank_after_gauss_elim_inner(mat_inner.slice(s![.., 0..active]));

            let mut bm = BitMatrix::from_array_view(mat.view());
            let (rank_bm, perm_bm) = bm.gauss_elimination_with_perm(ncols, full_elim);
            let mat_bm = bm.slice_cols_to_array2(0, n);

            assert_eq!(rank_bm, rank_inner);
            assert_eq!(perm_bm, perm_inner);
            assert_eq!(mat_bm, mat_inner);
        }
    }

    #[test]
    fn test_bit_matrix_solve_left_inverse_product() {
        let mut rng = Pcg64Mcg::seed_from_u64(67890);
        for n in [1usize, 4, 16, 65] {
            let a = random_invertible_binary_matrix_inner(n, Some(42 + n as u64));
            let b = Array2::from_shape_fn((n, n), |_| rng.random_bool(0.5));

            let a_inv = calc_inverse_matrix_inner(a.view(), false).unwrap();
            let expected = binary_matmul_inner(a_inv.view(), b.view()).unwrap();

            let mut aug = BitMatrix::new(n, 2 * n);
            for i in 0..n {
                for j in 0..n {
                    if a[[i, j]] {
                        aug.set(i, j);
                    }
                    if b[[i, j]] {
                        aug.set(i, n + j);
                    }
                }
            }
            aug.solve_left_inverse_product().unwrap();
            let actual = aug.slice_cols_to_array2(n, n);
            assert_eq!(actual, expected);
        }
    }
}

// Adapted from SciPy 1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
// scipy/interpolate/src/__fitpack.cc, `qr_reduce` and `fpback` (which follow
// FITPACK's row-by-row Givens reduction and `fpback`). The reduction keeps their
// shifted packed layout and their rotation order. The rotations are colmat's
// `JacobiRotation` (LAPACK `?LARTG` semantics, unitary for complex data) instead of
// SciPy's real `DLARTG`/`fprota`, the right-hand sides are rotated as one block,
// and the solve checks every diagonal entry before it touches the right-hand side.
// Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.SCIPY.BSD.

//! Banded QR by Givens rotations and banded back substitution.
//!
//! This is the analogue of SciPy's `qr_reduce` and `fpback`, which solve the
//! least-squares problems of spline fitting (`make_lsq_spline`). The matrix
//! `A` has `m` rows and `nc` columns, and every row has at most `nz`
//! consecutive nonzero entries. Row `i` stores them as row `i` of an `m x nz`
//! packed matrix, whose entry `(i, l)` is `A[i, offsets[i] + l]`.
//!
//! [`qr_in_place`] rotates the rows into an upper-triangular `R` and applies the
//! same unitary rotations to a block of right-hand sides, which becomes `Q^H B`.
//! [`BandedQrRef::solve_in_place`] then solves `R x = (Q^H B)[..nc]` by back
//! substitution. No pivoting is done, so a rank-deficient `A` shows up as an
//! exactly zero diagonal entry of `R`.
//!
//! # Layout of `R`
//!
//! After [`qr_in_place`], row `j < min(m, nc)` of the packed matrix holds the
//! dense row `R[j, ..]` shifted so that **the diagonal sits in packed column
//! zero**: entry `(j, l)` is `R[j, j + l]`. Entries with `j + l >= nc` are zero,
//! and so are all rows `j >= nc`. This is SciPy's layout, and it is why the
//! reduction needs `offsets[i] <= i` for `i < nc` (see [`qr_in_place`]).
//!
//! # Example
//!
//! Fit the line `y = a + b x` to four points by least squares. Each row of `A`
//! is `[1, x]`, so `nz = 2`, `nc = 2` and every offset is zero.
//!
//! ```
//! use colmat::dyn_stack::MemStack;
//! use colmat::linalg::qr::banded::{self, BandedQrRef};
//! use colmat::{Mat, Par, mat};
//!
//! let mut packed = mat![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]];
//! let mut rhs: Mat<f64> = mat![[1.0], [3.0], [5.0], [7.0]];
//! let qr = banded::qr_in_place(
//!     packed.as_mut(),
//!     &[0, 0, 0, 0],
//!     2,
//!     rhs.as_mut(),
//!     0,
//!     Par::Seq,
//!     MemStack::new(&mut []),
//! );
//! qr.solve_in_place(rhs.as_mut(), Par::Seq, MemStack::new(&mut []))
//!     .unwrap();
//! // The data lie on y = 1 + 2 x.
//! assert!((rhs[(0, 0)] - 1.0).abs() < 1e-12);
//! assert!((rhs[(1, 0)] - 2.0).abs() < 1e-12);
//! // The residual part of Q^H b, stored below the solution, vanishes.
//! assert!(rhs[(2, 0)].abs() < 1e-12 && rhs[(3, 0)].abs() < 1e-12);
//! ```
use crate::internal_prelude::*;
use crate::linalg::jacobi::JacobiRotation;
use crate::linalg::lu::divide_pivot;

/// An error from [`BandedQrRef::solve_in_place`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BandedQrError {
	/// The diagonal entry of `R` in the given zero-based dense column is exactly zero.
	///
	/// The index is the diagonal position of `R`, so it is a column of the dense matrix
	/// `A` (and of the unknowns), not a packed input row.
	ZeroDiagonal { index: usize },
}

impl core::fmt::Display for BandedQrError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::ZeroDiagonal { index } => {
				write!(
					f,
					"banded QR has a zero diagonal in column {index} of R; \
					 the matrix is rank deficient, append rows that constrain this column"
				)
			},
		}
	}
}

impl core::error::Error for BandedQrError {}

/// A reduced banded matrix `R`, borrowing its packed storage for repeated solves.
///
/// See the [module documentation](self) for the layout of `R`.
#[derive(Debug)]
pub struct BandedQrRef<'a, T> {
	r: MatRef<'a, T>,
	nc: usize,
}

/// Workspace for [`qr_in_place`]. The rotations are applied in place.
pub fn qr_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}

/// Workspace for [`BandedQrRef::solve_in_place`]. The right-hand side is updated directly.
pub fn solve_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}

/// Reduces a packed banded matrix to upper-triangular `R` by Givens rotations, and applies the
/// same rotations to a block of right-hand sides.
///
/// `r` is the `m x nz` packed matrix: `r[(i, l)]` is the entry of the dense `m x nc` matrix `A` in
/// row `i` and column `offsets[i] + l`, and every other entry of the row is zero. The offsets of
/// the rows reduced by one call do not decrease. `rhs` holds `m` rows, one column per right-hand side `B`.
///
/// Rows are processed in order from `start_row`. Row `i` is rotated against the rows `j` with
/// `offsets[i] <= j < min(i, nc)` above it, with LAPACK `?LARTG` semantics
/// ([`JacobiRotation`]); for complex data the rotations are unitary. On return
///
/// * `r` holds `R` in the layout described in the [module documentation](self): row `j` holds
///   dense row `R[j, j..j + nz]`, the diagonal is in packed column zero, and the rows `j >= nc`
///   are zero;
/// * `rhs` holds `Q^H B`, where `Q` is the product of the rotations: its first `nc` rows are the
///   right-hand side of `R x = (Q^H B)[..nc]`, and the remaining rows carry the least-squares
///   residual, with `||B[.., c] - A x[.., c]||` equal to the norm of column `c` of those rows.
///
/// # Appending rows
///
/// The rows `0..start_row` are taken to be reduced already, as left by an earlier call: the new rows
/// are rotated against them, and their offsets are not consulted (a reduced row `j < nc` has the
/// implicit offset `j`). To append rows, reduce the first `m1` rows, then store the new rows below
/// them, extend `offsets`, and call again with `start_row = m1`. The first new row may have a
/// smaller offset than the row before it, so rows can be added anywhere in the band. If the offsets
/// of all rows together do not decrease, the result is bit for bit the one-shot reduction.
/// The reduction never fails: a rank lost by the first rows can be restored by a later row, and
/// rank deficiency is reported only by [`BandedQrRef::solve_in_place`].
///
/// The reduction is sequential for either parallelism token, because every rotation depends on the
/// previous one. The returned handle borrows `r`; drop it to append more rows.
///
/// # Panics
///
/// Panics if `offsets.len()` or `rhs.nrows()` differs from the number of rows of `r`, if
/// `start_row > m`, or for a row `i >= start_row` if
///
/// * `i > start_row` and its offset is smaller than the previous row's (offsets must not decrease
///   within one call; row `start_row` is not compared with the reduced row before it);
/// * the band exceeds the matrix, `offsets[i] + nz > nc`;
/// * `i < nc` and `offsets[i] > i`. The diagonal of row `i` of `R` would then lie to the left of
///   its first possible nonzero, which the packed layout cannot hold. Such a matrix has fewer
///   than `offsets[i]` rows in its first `offsets[i]` columns, so it is rank deficient, and the later
///   rows of the same call, whose offsets do not decrease, cannot change that.
///
/// # Examples
///
/// Appending rows to an earlier reduction gives the same bits as reducing all rows at once:
///
/// ```
/// use colmat::dyn_stack::MemStack;
/// use colmat::linalg::qr::banded;
/// use colmat::{Mat, Par};
///
/// let (m, nz, nc) = (9, 2, 5);
/// let offsets: Vec<usize> = (0..m).map(|i| (i / 2).min(nc - nz)).collect();
/// let a = Mat::from_fn(m, nz, |i, l| 1.0 + ((3 * i + 5 * l) % 7) as f64);
/// let b = Mat::from_fn(m, 2, |i, c| (i + 2 * c) as f64);
///
/// let (mut r1, mut y1) = (a.clone(), b.clone());
/// let _ = banded::qr_in_place(
///     r1.as_mut(),
///     &offsets,
///     nc,
///     y1.as_mut(),
///     0,
///     Par::Seq,
///     MemStack::new(&mut []),
/// );
///
/// let (mut r2, mut y2) = (a.clone(), b.clone());
/// let m1 = 4;
/// let _ = banded::qr_in_place(
///     r2.as_mut().submatrix_mut(0, 0, m1, nz),
///     &offsets[..m1],
///     nc,
///     y2.as_mut().submatrix_mut(0, 0, m1, 2),
///     0,
///     Par::Seq,
///     MemStack::new(&mut []),
/// );
/// let _ = banded::qr_in_place(
///     r2.as_mut(),
///     &offsets,
///     nc,
///     y2.as_mut(),
///     m1,
///     Par::Seq,
///     MemStack::new(&mut []),
/// );
/// assert!(r1 == r2 && y1 == y2);
/// ```
#[track_caller]
pub fn qr_in_place<'a, T: ComplexField>(
	mut r: MatMut<'a, T>,
	offsets: &[usize],
	nc: usize,
	mut rhs: MatMut<'_, T>,
	start_row: usize,
	_par: Par<'_>,
	_stack: &mut MemStack,
) -> BandedQrRef<'a, T> {
	let (m, nz) = (r.nrows(), r.ncols());
	core::assert!(
		offsets.len() == m,
		"offsets must have one entry per row of the packed matrix"
	);
	core::assert!(
		rhs.nrows() == m,
		"rhs must have as many rows as the packed matrix"
	);
	core::assert!(
		start_row <= m,
		"start_row must not exceed the number of rows"
	);
	for i in start_row + 1..m {
		core::assert!(
			offsets[i - 1] <= offsets[i],
			"offsets must not decrease (row {i})"
		);
	}
	for (i, &offset) in offsets.iter().enumerate().skip(start_row) {
		core::assert!(
			offset.saturating_add(nz) <= nc,
			"band exceeds the matrix: offsets[{i}] + nz > nc"
		);
		core::assert!(
			i >= nc || offset <= i,
			"offsets[i] <= i is required for every row i < nc (row {i} has offset {offset})"
		);
	}

	if nz > 0 {
		for i in start_row..m {
			for j in offsets[i]..i.min(nc) {
				// Row `j` has its diagonal in packed column 0. Row `i` has been shifted
				// once per rotation, so its packed column 0 is also dense column `j`.
				let (rot, diagonal) =
					JacobiRotation::rotg(r[(j, 0)].copy(), r[(i, 0)].copy());
				r[(j, 0)] = diagonal;
				if nz > 1 {
					let (upper, lower) = r.rb_mut().two_rows_mut(j, i);
					rot.apply_on_the_left_in_place((
						upper.subcols_mut(1, nz - 1),
						lower.subcols_mut(1, nz - 1),
					));
				}
				// The rotation zeroed `R[i, j]`; shift row `i` one column to the left.
				for l in 1..nz {
					r[(i, l - 1)] = r[(i, l)].copy();
				}
				r[(i, nz - 1)] = zero();
				if rhs.ncols() > 0 {
					let (upper, lower) = rhs.rb_mut().two_rows_mut(j, i);
					rot.apply_on_the_left_in_place((upper, lower));
				}
			}
		}
	}
	BandedQrRef {
		r: r.into_const(),
		nc,
	}
}

impl<'a, T: ComplexField> BandedQrRef<'a, T> {
	/// Wraps a packed matrix that already holds the reduced `R` of a matrix with `nc` columns,
	/// in the layout produced by [`qr_in_place`], for example one stored from an earlier run.
	pub fn new(r: MatRef<'a, T>, nc: usize) -> Self {
		Self { r, nc }
	}

	/// Solves `R x = (Q^H B)[..nc]` by back substitution, replacing the first `nc` rows of
	/// `rhs` with `x`.
	///
	/// `rhs` has one column per right-hand side and as many rows as the packed matrix, and is
	/// the `Q^H B` produced by [`qr_in_place`]. Rows `nc..` (the residual part) are left as
	/// they are. Strided views are accepted, and independent columns can run concurrently on
	/// the caller's team; the result is the same for every `par`, bit for bit.
	///
	/// # Errors
	///
	/// Returns [`BandedQrError::ZeroDiagonal`] with the smallest zero-based dense column `j < nc`
	/// whose diagonal entry of `R` is exactly zero. A column with no row of `R` at all
	/// (`nc > m`) counts as zero. `rhs` is not modified in that case.
	///
	/// # Panics
	///
	/// Panics if `rhs.nrows()` differs from the number of rows of the packed matrix.
	///
	/// # Examples
	///
	/// ```
	/// use colmat::dyn_stack::MemStack;
	/// use colmat::linalg::qr::banded::{BandedQrError, BandedQrRef};
	/// use colmat::{Par, mat};
	///
	/// // R = [[2, 1], [0, 0]]: the second column has no pivot.
	/// let r = mat![[2.0, 1.0], [0.0, 0.0]];
	/// let mut y = mat![[1.0], [1.0]];
	/// let err = BandedQrRef::new(r.as_ref(), 2)
	///     .solve_in_place(y.as_mut(), Par::Seq, MemStack::new(&mut []))
	///     .unwrap_err();
	/// assert_eq!(err, BandedQrError::ZeroDiagonal { index: 1 });
	/// assert_eq!(y, mat![[1.0], [1.0]]);
	/// ```
	#[track_caller]
	pub fn solve_in_place(
		&self,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
		_stack: &mut MemStack,
	) -> Result<(), BandedQrError> {
		let (m, nz, nc) = (self.r.nrows(), self.r.ncols(), self.nc);
		core::assert!(
			rhs.nrows() == m,
			"rhs must have as many rows as the packed matrix"
		);
		for j in 0..nc {
			if j >= m || nz == 0 || self.r[(j, 0)] == zero() {
				return Err(BandedQrError::ZeroDiagonal { index: j });
			}
		}
		if nc == 0 || rhs.ncols() == 0 {
			return Ok(());
		}

		#[cfg(feature = "threadteam")]
		{
			let jobs = par.degree().min(rhs.ncols());
			if jobs > 1 {
				crate::utils::thread::for_each(
					par,
					jobs,
					rhs.par_col_iter_mut(),
					|col| {
						self.solve_column(col);
					},
				);
				return Ok(());
			}
		}
		_ = par;
		for col in rhs.col_iter_mut() {
			self.solve_column(col);
		}
		Ok(())
	}

	fn solve_column(&self, mut x: ColMut<'_, T>) {
		let (nz, nc) = (self.r.ncols(), self.nc);
		for j in (0..nc).rev() {
			let mut value = x[j].copy();
			for l in 1..nz.min(nc - j) {
				value -= &(&self.r[(j, l)] * &x[j + l]);
			}
			x[j] = divide_pivot(&value, &self.r[(j, 0)]);
		}
	}
}

#[cfg(test)]
mod tests;

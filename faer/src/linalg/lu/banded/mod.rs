// Adapted from LAPACK 3.12.0, OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// lapack-netlib/SRC/{dgbtf2,dgbtrs}.f. Uses direct in-place band indexing,
// a typed early exit for zero pivots, and independent solves over RHS columns.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

//! Partial-pivoted LU and reusable solves for square general band matrices.
//!
//! The storage and elimination conventions follow LAPACK 3.12.0's `?GBTF2`
//! and the no-transpose path of `?GBTRS` (OpenBLAS `791b02a1a00c996b66a894f6df93421c53b62d80`,
//! `lapack-netlib/SRC`). Pivots use Rust's zero-based row indices.
use super::divide_pivot;
use crate::internal_prelude::*;

/// An error from [`lu_in_place`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BandedLuError {
	/// The pivot at the given zero-based step is exactly zero after pivoting.
	SingularPivot { index: usize },
}

impl core::fmt::Display for BandedLuError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::SingularPivot { index } => {
				write!(f, "banded LU has a zero pivot at index {index}")
			},
		}
	}
}

impl core::error::Error for BandedLuError {}

/// A successful banded factorization borrowing the packed factors and pivot buffer.
#[derive(Debug)]
pub struct BandedLuRef<'a, T> {
	band: MatRef<'a, T>,
	pivots: &'a [usize],
	kl: usize,
	diagonal: usize,
}

/// Workspace for [`lu_in_place`]. The packed band and pivot output suffice for all shapes.
pub fn lu_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}

/// Workspace for [`BandedLuRef::solve_in_place`]. The right-hand side is updated directly.
pub fn solve_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}

/// Factors a finite, square general band matrix using partial row pivoting.
///
/// `band` has `n` columns, unit row stride and at least `2 * kl + ku + 1` rows,
/// where `kl` and `ku` count the lower and upper diagonals. In zero-based
/// coordinates, store `A[i, j]` at row `kl + ku + i - j` of column `j`.
/// The top `kl` rows are workspace for pivot fill and may contain arbitrary
/// values on input. Extra rows and entries outside the matrix are ignored.
/// The factorization runs sequentially with either parallelism token.
///
/// On success, the band holds the upper factor with up to `kl + ku` upper
/// diagonals, then the lower multipliers. At step `j`, row `j` was exchanged
/// with `pivots[j]`, whose index is relative to the original matrix shape.
///
/// # Errors
///
/// Returns [`BandedLuError::SingularPivot`] at the first zero pivot. The band
/// and pivots can have been partially overwritten, and no solve handle is
/// returned.
///
/// # Panics
///
/// Panics if the storage shape or column-major strides are invalid, the
/// bandwidths overflow the storage height, or `pivots.len() != n`.
#[track_caller]
pub fn lu_in_place<'a, T: ComplexField>(
	mut band: MatMut<'a, T>,
	kl: usize,
	ku: usize,
	pivots: &'a mut [usize],
	_par: Par<'_>,
	_stack: &mut MemStack,
) -> Result<BandedLuRef<'a, T>, BandedLuError> {
	let n = band.ncols();
	let rows = kl
		.checked_mul(2)
		.and_then(|rows| rows.checked_add(ku))
		.and_then(|rows| rows.checked_add(1))
		.expect("bandwidths overflow band storage height");
	core::assert!(band.nrows() >= rows);
	core::assert!(pivots.len() == n);
	core::assert!(n == 0 || band.row_stride() == 1);
	core::assert!(n <= 1 || band.col_stride() >= band.nrows() as isize);
	let diagonal = kl + ku;

	// Initialize only the fill slots that correspond to a row of the matrix.
	for j in 0..n {
		for row in diagonal.saturating_sub(j)..kl {
			band[(row, j)] = zero();
		}
	}

	let mut last = 0;
	for (j, pivot) in pivots.iter_mut().enumerate() {
		let lower = kl.min(n - 1 - j);
		let mut offset = 0;
		let mut max = band[(diagonal, j)].abs1();
		for i in 1..=lower {
			let score = band[(diagonal + i, j)].abs1();
			if score > max {
				offset = i;
				max = score;
			}
		}
		if max == zero() {
			return Err(BandedLuError::SingularPivot { index: j });
		}
		*pivot = j + offset;
		last = last.max(pivot.saturating_add(ku).min(n - 1));

		// INVARIANT: the active row segment extends at most kl + ku columns
		// to the right of j. Earlier columns retain their elimination multipliers.
		if offset != 0 {
			for col in j..=last {
				let row = diagonal - (col - j);
				let value = band[(row, col)].copy();
				band[(row, col)] = band[(row + offset, col)].copy();
				band[(row + offset, col)] = value;
			}
		}

		if lower == 0 {
			continue;
		}
		let pivot_value = band[(diagonal, j)].copy();
		for i in 1..=lower {
			let entry = &mut band[(diagonal + i, j)];
			*entry = divide_pivot(entry, &pivot_value);
		}
		for col in j + 1..=last {
			let row = diagonal - (col - j);
			let upper = band[(row, col)].copy();
			for i in 1..=lower {
				let update = &band[(diagonal + i, j)] * &upper;
				band[(row + i, col)] -= &update;
			}
		}
	}

	Ok(BandedLuRef {
		band: band.into_const(),
		pivots,
		kl,
		diagonal,
	})
}

impl<T: ComplexField> BandedLuRef<'_, T> {
	/// Solves `A X = B`, replacing `rhs` with `X`.
	///
	/// Each column is a right-hand side. Strided views are accepted, and
	/// independent columns can run concurrently on the caller's team.
	///
	/// # Panics
	///
	/// Panics if the number of rows of `rhs` differs from the order of `A`.
	#[track_caller]
	pub fn solve_in_place(
		&self,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
		_stack: &mut MemStack,
	) {
		let n = self.band.ncols();
		core::assert!(rhs.nrows() == n);
		if n == 0 {
			return;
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
				return;
			}
		}
		_ = par;
		for col in rhs.col_iter_mut() {
			self.solve_column(col);
		}
	}

	fn solve_column(&self, mut rhs: ColMut<'_, T>) {
		let n = self.band.ncols();
		let diagonal = self.diagonal;
		for (j, &pivot) in self.pivots.iter().enumerate().take(n - 1) {
			let value = rhs[pivot].copy();
			if pivot != j {
				rhs[pivot] = rhs[j].copy();
				rhs[j] = value.copy();
			}
			for i in 1..=self.kl.min(n - 1 - j) {
				rhs[j + i] -= &(&self.band[(diagonal + i, j)] * &value);
			}
		}
		// Back substitution by column keeps the active part of U contiguous.
		for j in (0..n).rev() {
			let value = divide_pivot(&rhs[j], &self.band[(diagonal, j)]);
			rhs[j] = value.copy();
			for i in 1..=diagonal.min(j) {
				rhs[j - i] -= &(&self.band[(diagonal - i, j)] * &value);
			}
		}
	}
}

#[cfg(test)]
mod lapack;
#[cfg(test)]
mod tests;

// Adapted from LAPACK 3.12.0, OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// lapack-netlib/SRC/{d,z}pbtf2.f and {d,z}pbtrs.f. Uses lower-band indexing for
// the rank-one update and the two triangular substitutions, with RHS-column parallelism.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

//! Cholesky factorization and reusable solves for positive-definite lower bands.
use super::llt::factor::LltError;
use crate::internal_prelude::*;

/// A positive-definite band factorization borrowing its packed lower factor.
#[derive(Debug)]
pub struct BandedLltRef<'a, T> {
	band: MatRef<'a, T>,
	kd: usize,
}

/// Workspace for [`cholesky_in_place`]. The packed band suffices for all shapes.
pub fn cholesky_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}

/// Workspace for [`BandedLltRef::solve_in_place`]. The RHS is updated directly.
pub fn solve_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}

/// Computes `A = L Lᴴ` for a symmetric or Hermitian positive-definite band matrix.
///
/// Supply the lower triangle in LAPACK's column-major band layout. With
/// `n = band.ncols()` and `kd` lower diagonals, store `A[i, j]` at
/// `band[(i - j, j)]` for `j <= i < n` and `i - j <= kd`. Row zero
/// holds the diagonal. Its real part is used for complex input, and the
/// factor has a real positive diagonal. Padding and slots outside the
/// matrix are ignored. The factorization runs sequentially with either
/// parallelism token.
///
/// On success, the band contains `L` in the same layout. The returned
/// handle borrows it for repeated solves.
///
/// # Errors
///
/// Returns [`LltError::NonPositivePivot`] with the zero-based index of the
/// first non-positive or NaN pivot. The band can have been partially overwritten.
///
/// # Panics
///
/// Panics if there are fewer than `kd + 1` rows, the bandwidth overflows
/// that storage height, or the band view lacks column-major strides.
#[track_caller]
pub fn cholesky_in_place<'a, T: ComplexField>(
	mut band: MatMut<'a, T>,
	kd: usize,
	_par: Par<'_>,
	_stack: &mut MemStack,
) -> Result<BandedLltRef<'a, T>, LltError> {
	let n = band.ncols();
	let rows = kd
		.checked_add(1)
		.expect("bandwidth overflows storage height");
	core::assert!(
		band.nrows() >= rows,
		"lower band needs at least {rows} rows"
	);
	core::assert!(
		n == 0 || band.row_stride() == 1,
		"band must have unit row stride"
	);
	core::assert!(
		n <= 1
			|| usize::try_from(band.col_stride())
				.is_ok_and(|stride| stride >= band.nrows()),
		"band must have a positive column stride of at least its row count",
	);

	for j in 0..n {
		let pivot = band[(0, j)].real();
		if pivot <= zero() || pivot.is_nan() {
			return Err(LltError::NonPositivePivot { index: j });
		}
		let root = pivot.sqrt();
		band[(0, j)] = from_real(&root);
		let inv_root = root.recip();
		let len = kd.min(n - 1 - j);
		for i in 1..=len {
			band[(i, j)] = band[(i, j)].mul_real(&inv_root);
		}

		// INVARIANT: the updated triangle spans j + 1 through j + len.
		// Each (j + i, j + k) in it is stored at band[(i - k, j + k)].
		for k in 1..=len {
			let col = j + k;
			let entry = &band[(k, j)];
			let diagonal = band[(0, col)].real() - entry.abs2();
			let conjugate = entry.conj();
			band[(0, col)] = from_real(&diagonal);
			for i in k + 1..=len {
				let update = &band[(i, j)] * &conjugate;
				band[(i - k, col)] -= &update;
			}
		}
	}

	Ok(BandedLltRef {
		band: band.into_const(),
		kd,
	})
}

impl<T: ComplexField> BandedLltRef<'_, T> {
	/// Solves `A X = B`, replacing `rhs` with `X`.
	///
	/// Each column is a right-hand side. Strided views are accepted, and
	/// independent columns can run concurrently on the caller's team.
	///
	/// # Panics
	///
	/// Panics if the RHS row count differs from the order of the factor.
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
		// The Cholesky diagonal is real. Its reciprocal is representable
		// because it is the reciprocal of the square root of a positive pivot.
		for j in 0..n {
			let value = rhs[j].mul_real(self.band[(0, j)].real().recip());
			rhs[j] = value.copy();
			for i in 1..=self.kd.min(n - 1 - j) {
				rhs[j + i] -= &(&self.band[(i, j)] * &value);
			}
		}
		for j in (0..n).rev() {
			let mut value = rhs[j].copy();
			for i in 1..=self.kd.min(n - 1 - j) {
				value -= &(self.band[(i, j)].conj() * &rhs[j + i]);
			}
			rhs[j] = value.mul_real(self.band[(0, j)].real().recip());
		}
	}
}

#[cfg(test)]
mod lapack;
#[cfg(test)]
mod tests;

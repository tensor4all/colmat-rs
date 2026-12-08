// Adapted from LAPACK 3.12.0, OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// lapack-netlib/SRC/{dgttrf,zgttrf,dgtts2}.f. Uses boolean row exchanges,
// caller scratch for fill, an early error on a zero pivot, and independent RHS solves.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

//! General tridiagonal solves using partial pivoting between adjacent rows.
use super::divide_pivot;
use crate::internal_prelude::*;

/// An error from [`solve_in_place`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TridiagonalError {
	/// The pivot at this zero-based elimination step is exactly zero after pivoting.
	SingularPivot { index: usize },
}

impl core::fmt::Display for TridiagonalError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::SingularPivot { index } => {
				write!(f, "tridiagonal solve has a zero pivot at index {index}")
			},
		}
	}
}

impl core::error::Error for TridiagonalError {}

/// Workspace for [`solve_in_place`] on an order-`n` matrix with `nrhs` right-hand sides.
///
/// The workspace holds `n - 2` scalar fill entries and `n - 1` row-swap flags,
/// with each length clamped to zero. An empty problem needs no workspace.
pub fn solve_in_place_scratch<T: ComplexField>(
	n: usize,
	nrhs: usize,
) -> StackReq {
	if nrhs == 0 {
		return StackReq::EMPTY;
	}
	if n <= 2 {
		return StackReq::new::<bool>(n.saturating_sub(1));
	}
	// The scalar array starts at an aligned address and the flags follow it
	// at byte alignment, so the two arrays need no intervening padding.
	let Some(bytes) = (n - 2)
		.checked_mul(core::mem::size_of::<T>())
		.and_then(|bytes| bytes.checked_add(n - 1))
	else {
		return StackReq::OVERFLOW;
	};
	StackReq::new_aligned::<u8>(bytes, core::mem::align_of::<T>())
}

/// Solves `A X = B` in place for a finite general tridiagonal matrix.
///
/// Supply the subdiagonal, diagonal and superdiagonal of `A` in `lower`,
/// `diagonal` and `upper`, respectively. The two off-diagonal slices have
/// length `n.saturating_sub(1)` for `n = diagonal.len()`. The diagonal
/// and superdiagonal become the first two diagonals of the upper factor.
/// The subdiagonal is overwritten with the elimination multipliers.
/// A problem with zero rows or zero right-hand sides leaves its buffers untouched.
///
/// Each column of `rhs` is replaced by the corresponding solution. The factorization
/// runs sequentially. Independent RHS columns can run concurrently on the caller's
/// team, and the RHS may be a strided matrix view.
///
/// # Errors
///
/// Returns [`TridiagonalError::SingularPivot`] at the first zero pivot after
/// pivoting. The diagonals can be partially factored, and `rhs` is untouched.
///
/// # Panics
///
/// Panics if the off-diagonal lengths or RHS row count do not match the order of
/// the matrix, or if `stack` provides less than [`solve_in_place_scratch`].
#[track_caller]
pub fn solve_in_place<T: ComplexField>(
	lower: &mut [T],
	diagonal: &mut [T],
	upper: &mut [T],
	rhs: MatMut<'_, T>,
	par: Par<'_>,
	stack: &mut MemStack,
) -> Result<(), TridiagonalError> {
	let n = diagonal.len();
	let off_diagonal = n.saturating_sub(1);
	core::assert!(lower.len() == off_diagonal);
	core::assert!(upper.len() == off_diagonal);
	core::assert!(rhs.nrows() == n);
	if n == 0 || rhs.ncols() == 0 {
		return Ok(());
	}

	let mut fill_buffer;
	let (fill, stack) = if n > 2 {
		let (buffer, tail) = stack.make_with(n - 2, |_| zero::<T>());
		fill_buffer = buffer;
		(&mut *fill_buffer, tail)
	} else {
		(&mut [][..], stack)
	};
	let (mut swapped, _) = stack.make_with(off_diagonal, |_| false);
	factor(lower, diagonal, upper, fill, &mut swapped)?;

	let solve = |col| solve_column(lower, diagonal, upper, fill, &swapped, col);
	#[cfg(feature = "threadteam")]
	{
		let jobs = par.degree().min(rhs.ncols());
		if jobs > 1 {
			crate::utils::thread::for_each(
				par,
				jobs,
				rhs.par_col_iter_mut(),
				solve,
			);
			return Ok(());
		}
	}
	_ = par;
	rhs.col_iter_mut().for_each(solve);
	Ok(())
}

fn factor<T: ComplexField>(
	lower: &mut [T],
	diagonal: &mut [T],
	upper: &mut [T],
	fill: &mut [T],
	swapped: &mut [bool],
) -> Result<(), TridiagonalError> {
	for i in 0..lower.len() {
		if lower[i].abs1() > diagonal[i].abs1() {
			let multiplier = divide_pivot(&diagonal[i], &lower[i]);
			diagonal[i] = lower[i].copy();
			let next_diagonal = diagonal[i + 1].copy();
			diagonal[i + 1] = &upper[i] - &(&multiplier * &next_diagonal);
			upper[i] = next_diagonal;
			if i < fill.len() {
				fill[i] = upper[i + 1].copy();
				upper[i + 1] = -(&multiplier * &fill[i]);
			}
			lower[i] = multiplier;
			swapped[i] = true;
		} else {
			if diagonal[i] == zero() {
				return Err(TridiagonalError::SingularPivot { index: i });
			}
			let multiplier = divide_pivot(&lower[i], &diagonal[i]);
			diagonal[i + 1] -= &(&multiplier * &upper[i]);
			lower[i] = multiplier;
		}
	}

	let last = diagonal.len() - 1;
	if diagonal[last] == zero() {
		return Err(TridiagonalError::SingularPivot { index: last });
	}
	Ok(())
}

fn solve_column<T: ComplexField>(
	lower: &[T],
	diagonal: &[T],
	upper: &[T],
	fill: &[T],
	swapped: &[bool],
	mut rhs: ColMut<'_, T>,
) {
	for (i, &swap) in swapped.iter().enumerate() {
		let current = rhs[i].copy();
		let next = rhs[i + 1].copy();
		if swap {
			rhs[i + 1] = &current - &(&lower[i] * &next);
			rhs[i] = next;
		} else {
			rhs[i + 1] = &next - &(&lower[i] * &current);
		}
	}

	let last = diagonal.len() - 1;
	rhs[last] = divide_pivot(&rhs[last], &diagonal[last]);
	if last > 0 {
		let i = last - 1;
		let value = &rhs[i] - &(&upper[i] * &rhs[i + 1]);
		rhs[i] = divide_pivot(&value, &diagonal[i]);
	}
	for i in (0..fill.len()).rev() {
		let value =
			(&rhs[i] - &(&upper[i] * &rhs[i + 1])) - &(&fill[i] * &rhs[i + 2]);
		rhs[i] = divide_pivot(&value, &diagonal[i]);
	}
}

#[cfg(test)]
mod lapack;
#[cfg(test)]
mod tests;

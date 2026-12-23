// Adapted from LAPACK 3.12.1,
// https://github.com/Reference-LAPACK/lapack/tree/v3.12.1,
// SRC/{dsygst,zhegst,dsygs2,zhegs2}.f, ITYPE = 1, UPLO = 'L'. One generic
// routine for real and complex scalars; the diagonal is divided by the pivot
// twice instead of by its square; ?SYMM / ?HEMM is a general product with the
// diagonal block mirrored into scratch; ?SYR2K / ?HER2K is two
// triangular-destination products; the unblocked vector operations use `zip!`
// and the library triangular solve; ILAENV's block size 64 is a constant.
// Copyright (c) 1992-2025 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2025 The University of California Berkeley.
// Copyright (c) 2006-2025 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

//! Reduction of a self-adjoint definite pair to standard form, in place.

use crate::assert;
use crate::internal_prelude::*;
use linalg::matmul::triangular::{self, BlockStructure};
use linalg::triangular_solve::solve_lower_triangular_in_place;

/// `ILAENV`'s block size for `?sygst`; not tuned for this library
const BLOCK_SIZE: usize = 64;

/// size and alignment of the scratch used by
/// [`self_adjoint_to_standard_in_place`] for an `n × n` problem
pub fn self_adjoint_to_standard_in_place_scratch<T: ComplexField>(
	n: usize,
	par: ParShape,
) -> StackReq {
	_ = par;
	// the self-adjoint diagonal block, needed only when there is a panel
	let nb = if n > BLOCK_SIZE { BLOCK_SIZE } else { 0 };
	temp_mat_scratch::<T>(nb, nb)
}

/// overwrites the lower triangle of the self-adjoint matrix $A$ with that of
/// $L^{-1} A L^{-H}$, where $L$ is lower triangular (LAPACK `?sygst` /
/// `?hegst` with `itype = 1`, `uplo = 'L'`)
///
/// with $B = L L^H$ a Cholesky factorization, this turns $A x = \lambda B x$
/// into $C y = \lambda y$, where $C = L^{-1} A L^{-H}$ and $x = L^{-H} y$.
///
/// only the lower triangles (diagonal included) of `a` and `l` are read, and
/// the strict upper triangle of `a` is not touched. for complex scalars the
/// imaginary part of the diagonal of `a` is ignored on input and zero on
/// output. the diagonal of `l` must be real and nonzero, as that of a cholesky
/// factor is; a zero real part panics, while a nonzero imaginary part is not
/// checked and is ignored.
///
/// nothing is allocated; the workspace is `stack`, sized by
/// [`self_adjoint_to_standard_in_place_scratch`].
///
/// # upper triangle
/// if instead the **upper** triangle of `a` holds $A$, and $B = U^H U$ with $U$
/// upper triangular, pass `a.transpose_mut()` and `u.transpose()`. the upper
/// triangle of `a` then receives that of $U^{-H} A U^{-1}$.
///
/// use the plain **transpose** of $U$, not its adjoint, and do not conjugate
/// anything afterwards. the lower triangle of `a.transpose_mut()` holds
/// $\bar A$, the lower cholesky factor of $\bar B$ is $U^T$, and the reduction
/// of the conjugated pair is $\bar C$, whose lower triangle stored through the
/// transposed view is the upper triangle of $C$.
///
/// # panics
/// panics if `a` or `l` is not square, if their dimensions differ, if any
/// diagonal entry of `l` has zero real part, or if `stack` is too small.
///
/// # example
/// ```
/// use colmat::dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::gevd::{
///     self_adjoint_to_standard_in_place,
///     self_adjoint_to_standard_in_place_scratch,
/// };
/// use colmat::{Par, mat};
///
/// // the upper triangles are not read
/// let mut a = mat![[4.0, 99.0], [6.0, 17.0]];
/// let l = mat![[2.0, 99.0], [1.0, 1.0]];
///
/// let mut mem = MemBuffer::new(self_adjoint_to_standard_in_place_scratch::<
///     f64,
/// >(2, Par::Seq.shape()));
/// self_adjoint_to_standard_in_place(
///     a.as_mut(),
///     l.as_ref(),
///     Par::Seq,
///     MemStack::new(&mut mem),
/// );
///
/// assert_eq!(a, mat![[1.0, 99.0], [2.0, 12.0]]);
/// ```
#[track_caller]
pub fn self_adjoint_to_standard_in_place<T: ComplexField>(
	a: MatMut<'_, T>,
	l: MatRef<'_, T>,
	par: Par<'_>,
	stack: &mut MemStack,
) {
	let n = a.nrows();
	assert!(all(a.ncols() == n, l.nrows() == n, l.ncols() == n));
	let zero = zero::<T::Real>();
	for k in 0..n {
		core::assert!(
			l[(k, k)].real() != zero,
			"diagonal of l must be nonzero (at index {k})",
		);
	}
	blocked(a, l, BLOCK_SIZE, par, stack);
}

fn blocked<T: ComplexField>(
	mut a: MatMut<'_, T>,
	l: MatRef<'_, T>,
	block_size: usize,
	mut par: Par<'_>,
	stack: &mut MemStack,
) {
	let n = a.nrows();
	if n <= block_size {
		unblocked(a, l);
		return;
	}
	let (mut full, _) =
		unsafe { temp_mat_uninit::<T, _, _>(block_size, block_size, stack) };
	let mut full = full.as_mat_mut();
	let minus_half = from_f64::<T>(-0.5);
	let minus_one = -one::<T>();

	let mut k0 = 0;
	while k0 < n {
		let bs = Ord::min(block_size, n - k0);
		let k = k0 + bs;
		unblocked(a.rb_mut().get_mut(k0..k, k0..k), l.get(k0..k, k0..k));
		if k == n {
			break;
		}

		let l11 = l.get(k0..k, k0..k);
		let l21 = l.get(k.., k0..k);
		let l22 = l.get(k.., k..);
		let (top, bot) = a.rb_mut().get_mut(k0.., k0..).split_at_row_mut(bs);
		let a11 = top.rb().get(.., ..bs);
		let (a21, a22) = bot.split_at_col_mut(bs);
		let mut a21 = a21;
		let mut a22 = a22;

		// A21 := A21 L11^-H, as a left solve on the transpose
		solve_lower_triangular_in_place(
			l11.conjugate(),
			a21.rb_mut().transpose_mut(),
			par.reborrow(),
		);

		// the whole self-adjoint A11, from its lower triangle
		let mut full = full.rb_mut().get_mut(..bs, ..bs);
		for j in 0..bs {
			for i in j..bs {
				full[(i, j)] = a11[(i, j)].copy();
				full[(j, i)] = a11[(i, j)].conj();
			}
		}
		let full = full.rb();

		linalg::matmul::matmul(
			a21.rb_mut(),
			Accum::Add,
			l21,
			full,
			minus_half.copy(),
			par.reborrow(),
		);
		// A22 -= A21 L21^H + L21 A21^H
		triangular::matmul(
			a22.rb_mut(),
			BlockStructure::TriangularLower,
			Accum::Add,
			a21.rb(),
			BlockStructure::Rectangular,
			l21.adjoint(),
			BlockStructure::Rectangular,
			minus_one.copy(),
			par.reborrow(),
		);
		triangular::matmul(
			a22.rb_mut(),
			BlockStructure::TriangularLower,
			Accum::Add,
			l21,
			BlockStructure::Rectangular,
			a21.rb().adjoint(),
			BlockStructure::Rectangular,
			minus_one.copy(),
			par.reborrow(),
		);
		linalg::matmul::matmul(
			a21.rb_mut(),
			Accum::Add,
			l21,
			full,
			minus_half.copy(),
			par.reborrow(),
		);
		// A21 := L22^-1 A21
		solve_lower_triangular_in_place(l22, a21, par.reborrow());
		k0 = k;
	}
}

/// `x / s` for a nonzero real `s`, componentwise (no reciprocal overflow and no
/// squared complex denominator).
#[inline]
fn div_real<T: ComplexField>(x: &T, s: &T::Real) -> T {
	let re = &x.real() / s;
	if T::IS_REAL {
		T::from_real_impl(&re)
	} else {
		let im = &x.imag() / s;
		if crate::hacks::nonstatic_typeid::<T>()
			== crate::hacks::nonstatic_typeid::<Complex<T::Real>>()
		{
			// SAFETY: `T` and `Complex<T::Real>` have the same `TypeId`, so
			// `coerce` is an identity conversion.
			unsafe {
				crate::hacks::coerce::<Complex<T::Real>, T>(Complex { re, im })
			}
		} else {
			T::from_real_impl(&re) + from_f64::<T>(-1.0).sqrt().mul_real(&im)
		}
	}
}

/// `?sygs2` / `?hegs2` with `itype = 1`, `uplo = 'L'`
fn unblocked<T: ComplexField>(mut a: MatMut<'_, T>, l: MatRef<'_, T>) {
	let n = a.nrows();
	for k in 0..n {
		let lkk = &l[(k, k)].real();
		let akk = &(&a[(k, k)].real() / lkk) / lkk;
		a[(k, k)] = T::from_real_impl(&akk);
		if k + 1 == n {
			break;
		}
		let ct = &from_f64::<T>(-0.5).mul_real(&akk);

		let (_, _, bot_left, mut trailing) =
			a.rb_mut().split_at_mut(k + 1, k + 1);
		let mut x = bot_left.col_mut(k);
		let y = l.col(k).get(k + 1..);

		zip!(x.rb_mut(), y).for_each(|unzip!(x, y)| {
			*x = &div_real(x, lkk) + ct * y;
		});
		// trailing -= x y^H + y x^H, lower triangle
		for j in 0..n - k - 1 {
			let xj = &x[j].conj();
			let yj = &y[j].conj();
			zip!(
				trailing.rb_mut().col_mut(j).get_mut(j..),
				x.rb().get(j..),
				y.get(j..)
			)
			.for_each(|unzip!(t, x, y)| {
				*t = &*t - x * yj - y * xj;
			});
		}
		zip!(x.rb_mut(), y).for_each(|unzip!(x, y)| {
			*x = &*x + ct * y;
		});
		solve_lower_triangular_in_place(
			l.get(k + 1.., k + 1..),
			x.as_mat_mut(),
			Par::Seq,
		);
	}
}

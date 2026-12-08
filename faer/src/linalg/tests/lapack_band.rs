// Adapted from LAPACK 3.12.0, OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// lapack-netlib/TESTING/LIN/{d,z}gtt02.f and {d,z}pbt02.f.
// See docs/lapack-validation-sources.json.
// Retains LAMCH(E), the modulus-based matrix 1-norm and DZASUM vector norms.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

use crate::internal_prelude::*;

pub(in crate::linalg) fn matrix_norm<T: ComplexField>(
	a: MatRef<'_, T>,
) -> T::Real {
	a.col_iter()
		.map(|col| col.iter().fold(zero::<T::Real>(), |sum, x| sum + x.abs()))
		.fold(zero::<T::Real>(), |max, col| {
			core::assert!(col.is_finite(), "non-finite column norm");
			max.fmax(col)
		})
}

pub(in crate::linalg) fn solve_ratio<T: ComplexField>(
	a: MatRef<'_, T>,
	x: MatRef<'_, T>,
	b: MatRef<'_, T>,
) -> T::Real {
	let epsilon = eps::<T::Real>() * from_f64::<T::Real>(0.5);
	if a.nrows() == 0 || x.ncols() == 0 {
		return zero();
	}
	let anorm = matrix_norm(a);
	if anorm == zero() {
		return epsilon.recip();
	}
	let residual = b - a * x;
	let mut max = zero::<T::Real>();
	for (r, x) in residual.col_iter().zip(x.col_iter()) {
		let rnorm = r.iter().fold(zero::<T::Real>(), |sum, q| sum + q.abs1());
		let xnorm = x.iter().fold(zero::<T::Real>(), |sum, q| sum + q.abs1());
		let ratio = if xnorm == zero() {
			epsilon.recip()
		} else {
			((rnorm / &anorm) / xnorm) / &epsilon
		};
		core::assert!(ratio.is_finite(), "non-finite solve residual");
		max = max.fmax(ratio);
	}
	max
}

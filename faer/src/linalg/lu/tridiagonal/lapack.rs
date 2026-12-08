// Adapted from LAPACK 3.12.0, OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// lapack-netlib/TESTING/LIN/{d,z}gtt{01,02}.f. See docs/lapack-validation-sources.json.
// Retains LAMCH(E), the GTT01 reconstruction ratio, and the GTT02 solve ratio,
// including ZLANGT/ZLANHS matrix norms and DZASUM vector norms. Rust fixtures
// replace CHKGT's matrix generator. Reconstruction uses a dense test matrix.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

use super::*;
use crate::linalg::tests::lapack_band::{matrix_norm, solve_ratio};
use alloc::vec::Vec;
use dyn_stack::MemBuffer;

fn reconstruction_ratio<T: ComplexField>(
	a: MatRef<'_, T>,
	mut lower: Vec<T>,
	mut diagonal: Vec<T>,
	mut upper: Vec<T>,
) -> T::Real {
	let n = diagonal.len();
	if n == 0 {
		return zero();
	}
	let mut fill = alloc::vec![zero::<T>(); n.saturating_sub(2)];
	let mut swapped = alloc::vec![false; n - 1];
	factor(
		&mut lower,
		&mut diagonal,
		&mut upper,
		&mut fill,
		&mut swapped,
	)
	.unwrap();
	let mut work = Mat::from_fn(n, n, |i, j| match j.checked_sub(i) {
		Some(0) => diagonal[i].copy(),
		Some(1) => upper[i].copy(),
		Some(2) => fill[i].copy(),
		_ => zero(),
	});
	for i in (0..n - 1).rev() {
		for j in i..n {
			let update = &lower[i] * &work[(i, j)];
			work[(i + 1, j)] += &update;
			if swapped[i] {
				let value = work[(i, j)].copy();
				work[(i, j)] = work[(i + 1, j)].copy();
				work[(i + 1, j)] = value;
			}
		}
	}

	let diff = work.as_ref() - a;
	let resid = matrix_norm(diff.as_ref());
	let anorm = matrix_norm(a);
	let epsilon = eps::<T::Real>() * from_f64::<T::Real>(0.5);
	if anorm != zero() {
		(resid / anorm) / epsilon
	} else if resid != zero() {
		epsilon.recip()
	} else {
		zero()
	}
}

fn fixture<T: ComplexField>(
	n: usize,
	kind: usize,
	scalar: impl Fn(f64, f64) -> T,
) -> Mat<T> {
	Mat::from_fn(n, n, |i, j| {
		let tag = ((13 * i + 17 * j) % 7) as f64;
		let imag = (tag - 3.0) / 128.0;
		if i == j {
			match kind {
				1 if i + 1 < n => zero(),
				1 => scalar(1.0, imag),
				2 if i % 3 == 0 => scalar(0.125, imag),
				_ => scalar(3.0 + tag / 16.0, imag),
			}
		} else if i == j + 1 {
			scalar(1.0 + tag / 128.0, imag)
		} else if j == i + 1 {
			scalar(1.0 - tag / 64.0, -imag)
		} else {
			zero()
		}
	})
}

fn check<T: ComplexField>(
	n: usize,
	nrhs: usize,
	kind: usize,
	scalar: impl Fn(f64, f64) -> T,
	mut par: Par<'_>,
) {
	let a = fixture(n, kind, &scalar);
	let off = n.saturating_sub(1);
	let mut lower: Vec<_> = (0..off).map(|i| a[(i + 1, i)].copy()).collect();
	let mut diagonal: Vec<_> = (0..n).map(|i| a[(i, i)].copy()).collect();
	let mut upper: Vec<_> = (0..off).map(|i| a[(i, i + 1)].copy()).collect();
	let factor = reconstruction_ratio(
		a.as_ref(),
		lower.clone(),
		diagonal.clone(),
		upper.clone(),
	);

	let x = Mat::from_fn(n, nrhs, |i, j| {
		scalar(
			(1 + (13 * i + j) % 7) as f64 / 8.0,
			((i + 2 * j) % 3) as f64 / 8.0,
		)
	});
	let b = &a * &x;
	let mut solved = b.clone();
	let mut scratch = MemBuffer::new(solve_in_place_scratch::<T>(n, nrhs));
	let seq_inputs = (par.degree() > 1)
		.then(|| (lower.clone(), diagonal.clone(), upper.clone()));
	solve_in_place(
		&mut lower,
		&mut diagonal,
		&mut upper,
		solved.as_mut(),
		par.reborrow(),
		MemStack::new(&mut scratch),
	)
	.unwrap();

	let threshold = from_f64::<T::Real>(30.0);
	let solve = solve_ratio(a.as_ref(), solved.as_ref(), b.as_ref());
	core::assert!(factor < threshold, "GTT01 n={n}, kind={kind}: {factor:?}");
	core::assert!(
		solve < threshold,
		"GTT02 n={n}, nrhs={nrhs}, kind={kind}: {solve:?}"
	);

	if let Some((mut lower, mut diagonal, mut upper)) = seq_inputs {
		let mut seq = b;
		solve_in_place(
			&mut lower,
			&mut diagonal,
			&mut upper,
			seq.as_mut(),
			Par::Seq,
			MemStack::new(&mut scratch),
		)
		.unwrap();
		let delta = matrix_norm((&seq - &solved).as_ref());
		let limit = threshold * eps::<T::Real>() * matrix_norm(seq.as_ref());
		core::assert!(
			delta <= limit,
			"team solve disagrees with sequential solve: {delta:?} > {limit:?}"
		);
	}
}

const SIZES: [usize; 7] = [0, 1, 2, 3, 8, 33, 100];

fn cases<T: ComplexField>(dtype: &str, scalar: impl Fn(f64, f64) -> T + Copy) {
	let planned = SIZES.len() * 3 * 2;
	let mut attempted = 0;
	for n in SIZES {
		for kind in 0..3 {
			for nrhs in [1, 4] {
				check(n, nrhs, kind, scalar, Par::Seq);
				attempted += 1;
			}
		}
	}
	record(dtype, planned, attempted);
}

#[cfg(feature = "threadteam")]
fn parallel<T: ComplexField>(
	dtype: &str,
	scalar: impl Fn(f64, f64) -> T + Copy,
) {
	let planned = 2 * 3;
	let mut attempted = 0;
	for width in [2, 4] {
		crate::team::with_team(width, |mut par| {
			for kind in 0..3 {
				check(33, 5, kind, scalar, par.reborrow());
				attempted += 1;
			}
		});
	}
	record(dtype, planned, attempted);
}

fn record(dtype: &str, planned: usize, attempted: usize) {
	assert_eq!(attempted, planned);
	std::println!(
		"LAPACK_CASES family=tridiagonal_solve dtype={dtype} planned={planned} attempted={attempted} call_failures=0 diagnostics=0"
	);
}

macro_rules! suite {
	($dtype:ident, $scalar:expr) => {
		mod $dtype {
			use super::*;
			#[test]
			#[ignore = "LAPACK numerical validation"]
			fn lapack_tridiagonal_solve_cases() {
				cases(stringify!($dtype), $scalar);
			}
			#[cfg(feature = "threadteam")]
			#[test]
			#[ignore = "LAPACK numerical validation"]
			fn lapack_tridiagonal_solve_parallel() {
				parallel(stringify!($dtype), $scalar);
			}
		}
	};
}

suite!(f32, |re, _im| re as f32);
suite!(f64, |re, _im| re);
suite!(c32, |re, im| crate::c32::new(re as f32, im as f32));
suite!(c64, crate::c64::new);

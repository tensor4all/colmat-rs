// Adapted from LAPACK 3.12.0, OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// lapack-netlib/TESTING/LIN/{d,z}gbt{01,02}.f. See docs/lapack-validation-sources.json.
// The checker ratios retain LAPACK's column 1-norm (abs1 for complex), dimension
// factor and LAMCH(E). A dense reconstruction replaces GBT01's band workspace.
// Deterministic fixtures replace DRVGB's matrix generator and error-estimation cases.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

use super::*;
use dyn_stack::MemBuffer;

fn matrix_norm<T: ComplexField>(a: MatRef<'_, T>) -> T::Real {
	a.col_iter()
		.map(|col| col.iter().fold(zero::<T::Real>(), |sum, x| sum + x.abs1()))
		.fold(zero::<T::Real>(), |max, col| {
			core::assert!(col.is_finite(), "non-finite column norm");
			max.fmax(col)
		})
}

fn factor_ratio<T: ComplexField>(
	a: MatRef<'_, T>,
	lu: &BandedLuRef<'_, T>,
) -> T::Real {
	let n = a.nrows();
	let d = lu.diagonal;
	let mut work = Mat::from_fn(n, n, |i, j| {
		if i <= j && j - i <= d {
			lu.band[(d - (j - i), j)].copy()
		} else {
			zero()
		}
	});
	// Reverse each forward elimination, restoring the row interchange last.
	for (j, &pivot) in lu.pivots.iter().enumerate().rev() {
		for col in j..n {
			let v = work[(j, col)].copy();
			for i in 1..=lu.kl.min(n - 1 - j) {
				work[(j + i, col)] += &(&lu.band[(d + i, j)] * &v);
			}
			let old = work[(j, col)].copy();
			work[(j, col)] = work[(pivot, col)].copy();
			work[(pivot, col)] = old;
		}
	}

	let diff = Mat::from_fn(n, n, |i, j| &work[(i, j)] - &a[(i, j)]);
	let resid = matrix_norm(diff.as_ref());
	let anorm = matrix_norm(a);
	let epsilon = eps::<T::Real>() * from_f64::<T::Real>(0.5);
	if n == 0 || resid == zero() {
		zero()
	} else if anorm == zero() {
		epsilon.recip()
	} else {
		((resid / from_f64::<T::Real>(n as f64)) / anorm) / epsilon
	}
}

fn fixture<T: ComplexField>(
	n: usize,
	kl: usize,
	ku: usize,
	swap_pairs: bool,
	scalar: impl Fn(f64, f64) -> T,
) -> Mat<T> {
	Mat::from_fn(n, n, |row, j| {
		// In the pivoting cases swap adjacent rows of a narrower, diagonally
		// dominant band. The extra diagonal on each side admits the swapped entries.
		let mut i = row;
		let inset = usize::from(swap_pairs);
		if swap_pairs && (i ^ 1) < n {
			i ^= 1;
		}
		if i == j {
			scalar(4.0, 0.125)
		} else if i > j && i - j <= kl - inset || j > i && j - i <= ku - inset {
			let re = (((3 * i + 5 * j) % 17) as f64 - 8.0) / 64.0;
			let im = (((7 * i + 3 * j) % 13) as f64 - 6.0) / 64.0;
			scalar(re, im)
		} else {
			zero()
		}
	})
}

fn solve_ratio<T: ComplexField>(
	a: MatRef<'_, T>,
	x: MatRef<'_, T>,
	b: MatRef<'_, T>,
) -> T::Real {
	let anorm = matrix_norm(a);
	let epsilon = eps::<T::Real>() * from_f64::<T::Real>(0.5);
	if a.nrows() == 0 || x.ncols() == 0 {
		return zero();
	}
	if anorm == zero() {
		return epsilon.recip();
	}
	let residual = b - a * x;
	let mut ratio = zero::<T::Real>();
	for j in 0..x.ncols() {
		let bnorm = matrix_norm(residual.as_ref().subcols(j, 1));
		let xnorm = matrix_norm(x.subcols(j, 1));
		let value = if xnorm == zero() {
			epsilon.recip()
		} else {
			((bnorm / &anorm) / xnorm) / &epsilon
		};
		core::assert!(
			value.is_finite(),
			"non-finite solve residual in column {j}"
		);
		ratio = ratio.fmax(value);
	}
	ratio
}

fn check<T: ComplexField>(
	n: usize,
	kl: usize,
	ku: usize,
	swap_pairs: bool,
	scalar: impl Fn(f64, f64) -> T,
	mut par: Par<'_>,
) {
	let a = fixture(n, kl, ku, swap_pairs, &scalar);
	let d = kl + ku;
	let mut storage = Mat::from_fn(d + kl + 1, n, |row, col| {
		let i = (col + row).checked_sub(d);
		match i {
			Some(i) if row >= kl && i < n => a[(i, col)].copy(),
			_ => nan(),
		}
	});
	let mut pivots = alloc::vec![usize::MAX; n];
	let mut factor_mem = MemBuffer::new(lu_in_place_scratch());
	let mut solve_mem = MemBuffer::new(solve_in_place_scratch());
	let lu = lu_in_place(
		storage.as_mut(),
		kl,
		ku,
		&mut pivots,
		par.reborrow(),
		MemStack::new(&mut factor_mem),
	)
	.unwrap();
	if swap_pairs {
		assert_eq!(lu.pivots[0], 1);
	}
	let rhs_count = 5;
	let x = Mat::from_fn(n, rhs_count, |i, j| {
		scalar(
			(1 + (13 * i + j) % 7) as f64 / 8.0,
			((i + 2 * j) % 3) as f64 / 8.0,
		)
	});
	let b = &a * &x;
	let mut solved = b.clone();
	lu.solve_in_place(
		solved.as_mut(),
		par.reborrow(),
		MemStack::new(&mut solve_mem),
	);

	let threshold = from_f64::<T::Real>(30.0);
	let factor = factor_ratio(a.as_ref(), &lu);
	let solve = solve_ratio(a.as_ref(), solved.as_ref(), b.as_ref());
	core::assert!(
		factor < threshold,
		"GBT01 n={n}, kl={kl}, ku={ku}, pairs={swap_pairs}: {factor:?}"
	);
	core::assert!(
		solve < threshold,
		"GBT02 n={n}, kl={kl}, ku={ku}, pairs={swap_pairs}: {solve:?}"
	);

	if par.degree() > 1 {
		let mut seq = b;
		lu.solve_in_place(
			seq.as_mut(),
			Par::Seq,
			MemStack::new(&mut solve_mem),
		);
		let delta = matrix_norm((&seq - &solved).as_ref());
		let limit = threshold * eps::<T::Real>() * matrix_norm(seq.as_ref());
		core::assert!(
			delta <= limit,
			"team solve disagrees with sequential solve: {delta:?} > {limit:?}"
		);
	}
}

const SIZES: [usize; 7] = [0, 1, 2, 3, 8, 33, 100];
const BANDS: [(usize, usize); 6] =
	[(0, 0), (1, 0), (0, 2), (1, 2), (2, 1), (3, 3)];
const PIVOT_BANDS: [(usize, usize); 3] = [(1, 2), (2, 1), (3, 3)];

fn cases<T: ComplexField>(dtype: &str, scalar: impl Fn(f64, f64) -> T + Copy) {
	let planned =
		SIZES.len() * BANDS.len() + (SIZES.len() - 2) * PIVOT_BANDS.len();
	let mut attempted = 0;
	for n in SIZES {
		for (kl, ku) in BANDS {
			check(n, kl, ku, false, scalar, Par::Seq);
			attempted += 1;
		}
		if n >= 2 {
			for (kl, ku) in PIVOT_BANDS {
				check(n, kl, ku, true, scalar, Par::Seq);
				attempted += 1;
			}
		}
	}
	assert_eq!(attempted, planned);
	std::println!(
		"LAPACK_CASES family=banded_lu dtype={dtype} planned={planned} attempted={attempted} call_failures=0 diagnostics=0"
	);
}

#[cfg(feature = "threadteam")]
fn parallel<T: ComplexField>(
	dtype: &str,
	scalar: impl Fn(f64, f64) -> T + Copy,
) {
	let planned = 2 * PIVOT_BANDS.len();
	let mut attempted = 0;
	for width in [2, 4] {
		crate::team::with_team(width, |mut par| {
			for (kl, ku) in PIVOT_BANDS {
				check(33, kl, ku, true, scalar, par.reborrow());
				attempted += 1;
			}
		});
	}
	assert_eq!(attempted, planned);
	std::println!(
		"LAPACK_CASES family=banded_lu dtype={dtype} planned={planned} attempted={attempted} call_failures=0 diagnostics=0"
	);
}

macro_rules! suite {
	($dtype:ident, $scalar:expr) => {
		mod $dtype {
			use super::*;
			#[test]
			#[ignore = "LAPACK numerical validation"]
			fn lapack_banded_lu_cases() {
				cases(stringify!($dtype), $scalar);
			}
			#[cfg(feature = "threadteam")]
			#[test]
			#[ignore = "LAPACK numerical validation"]
			fn lapack_banded_lu_parallel() {
				parallel(stringify!($dtype), $scalar);
			}
		}
	};
}

suite!(f32, |re, _im| re as f32);
suite!(f64, |re, _im| re);
suite!(c32, |re, im| crate::c32::new(re as f32, im as f32));
suite!(c64, crate::c64::new);

// Adapted from LAPACK 3.12.0, OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// lapack-netlib/TESTING/LIN/{d,z}pbt{01,02}.f. See docs/lapack-validation-sources.json.
// Reconstructs L Lᴴ in a dense test matrix and checks the PBT01 and PBT02 ratios.
// Deterministically generated lower factors replace CHKPB's matrix generator.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

use super::*;
use crate::linalg::tests::lapack_band::{matrix_norm, solve_ratio};
use dyn_stack::MemBuffer;

fn fixture<T: ComplexField>(
	n: usize,
	kd: usize,
	scale: f64,
	scalar: impl Fn(f64, f64) -> T,
) -> Mat<T> {
	let band_scale = 1.0 / (1 + kd.min(n)) as f64;
	let lower = Mat::from_fn(n, n, |i, j| {
		if i == j {
			scalar((1.0 + ((11 * i) % 17) as f64 / 16.0) * scale, 0.0)
		} else if i > j && i - j <= kd {
			let re = (((3 * i + 5 * j) % 17) as f64 - 8.0) / 8.0;
			let im = (((7 * i + 3 * j) % 13) as f64 - 6.0) / 8.0;
			scalar(re * band_scale * scale, im * band_scale * scale)
		} else {
			zero()
		}
	});
	&lower * lower.adjoint()
}

fn reconstruction_ratio<T: ComplexField>(
	a: MatRef<'_, T>,
	llt: &BandedLltRef<'_, T>,
) -> T::Real {
	let n = a.nrows();
	if n == 0 {
		return zero();
	}
	let epsilon = eps::<T::Real>() * from_f64::<T::Real>(0.5);
	let anorm = matrix_norm(a);
	if anorm == zero() {
		return epsilon.recip();
	}
	let l = Mat::from_fn(n, n, |i, j| match i.checked_sub(j) {
		Some(0) => {
			let d = &llt.band[(0, j)];
			core::assert!(d.real() > zero() && d.imag() == zero());
			d.copy()
		},
		Some(offset) if offset <= llt.kd => llt.band[(offset, j)].copy(),
		_ => zero(),
	});
	let residual = &l * l.adjoint() - a;
	((matrix_norm(residual.as_ref()) / from_f64::<T::Real>(n as f64)) / anorm)
		/ epsilon
}

fn check<T: ComplexField>(
	n: usize,
	kd: usize,
	scale: f64,
	scalar: impl Fn(f64, f64) -> T,
	mut par: Par<'_>,
) {
	let a = fixture(n, kd, scale, &scalar);
	let mut storage = Mat::from_fn(kd + 2, n, |row, col| {
		if row <= kd && row + col < n {
			a[(row + col, col)].copy()
		} else {
			nan()
		}
	});
	let mut factor_mem = MemBuffer::new(cholesky_in_place_scratch());
	let mut solve_mem = MemBuffer::new(solve_in_place_scratch());
	let llt = cholesky_in_place(
		storage.as_mut(),
		kd,
		par.reborrow(),
		MemStack::new(&mut factor_mem),
	)
	.unwrap();

	let x = Mat::from_fn(n, 5, |i, j| {
		scalar(
			(1 + (13 * i + j) % 7) as f64 / 8.0,
			((i + 2 * j) % 3) as f64 / 8.0,
		)
	});
	let b = &a * &x;
	let mut solved = b.clone();
	llt.solve_in_place(
		solved.as_mut(),
		par.reborrow(),
		MemStack::new(&mut solve_mem),
	);

	let threshold = from_f64::<T::Real>(30.0);
	let factor = reconstruction_ratio(a.as_ref(), &llt);
	let solve = solve_ratio(a.as_ref(), solved.as_ref(), b.as_ref());
	core::assert!(
		factor < threshold,
		"PBT01 n={n}, kd={kd}, scale={scale}: {factor:?}"
	);
	core::assert!(
		solve < threshold,
		"PBT02 n={n}, kd={kd}, scale={scale}: {solve:?}"
	);

	if par.degree() > 1 {
		let mut seq = b;
		llt.solve_in_place(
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
const BANDS: [usize; 4] = [0, 1, 3, 8];

fn cases<T: ComplexField>(dtype: &str, scalar: impl Fn(f64, f64) -> T + Copy) {
	let planned = SIZES.len() * BANDS.len() * 2 + 2;
	let mut attempted = 0;
	for n in SIZES {
		for kd in BANDS {
			for scale in [1.0, 0.0625] {
				check(n, kd, scale, scalar, Par::Seq);
				attempted += 1;
			}
		}
	}
	for n in [8, 33] {
		check(n, n - 1, 1.0, scalar, Par::Seq);
		attempted += 1;
	}
	record(dtype, planned, attempted);
}

#[cfg(feature = "threadteam")]
fn parallel<T: ComplexField>(
	dtype: &str,
	scalar: impl Fn(f64, f64) -> T + Copy,
) {
	let planned = 2 * BANDS.len();
	let mut attempted = 0;
	for width in [2, 4] {
		crate::team::with_team(width, |mut par| {
			for kd in BANDS {
				check(33, kd, 1.0, scalar, par.reborrow());
				attempted += 1;
			}
		});
	}
	record(dtype, planned, attempted);
}

fn record(dtype: &str, planned: usize, attempted: usize) {
	assert_eq!(attempted, planned);
	std::println!(
		"LAPACK_CASES family=banded_cholesky dtype={dtype} planned={planned} attempted={attempted} call_failures=0 diagnostics=0"
	);
}

macro_rules! suite {
	($dtype:ident, $scalar:expr) => {
		mod $dtype {
			use super::*;
			#[test]
			#[ignore = "LAPACK numerical validation"]
			fn lapack_banded_cholesky_cases() {
				cases(stringify!($dtype), $scalar);
			}
			#[cfg(feature = "threadteam")]
			#[test]
			#[ignore = "LAPACK numerical validation"]
			fn lapack_banded_cholesky_parallel() {
				parallel(stringify!($dtype), $scalar);
			}
		}
	};
}

suite!(f32, |re, _im| re as f32);
suite!(f64, |re, _im| re);
suite!(c32, |re, im| crate::c32::new(re as f32, im as f32));
suite!(c64, crate::c64::new);

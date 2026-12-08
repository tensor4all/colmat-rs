// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (tensor4all/colmat-rs#325): Rust translation of LAPACK 3.12.0
// `SRC/dlaln2.f` as shipped in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80 (`lapack-netlib/SRC`). The
// arithmetic is identical to Reference-LAPACK 3.12.1 `6ec7f2bc` (verified by
// diff; only the no-op `DLABAD` call differs, and it is dropped). Material
// changes: restricted to the real `2 x 2` system (`na = 2`, `nw = 1`, the
// branch at `dlaln2.f:372`) with `ca = d1 = d2 = 1` and `wi = 0`, which is the
// only case `?TRSYL` uses; the `1 x 1` branch and the complex-shift branches
// are not ported. LAPACK's copyright notice and license terms are in
// `faer/COPYING.LAPACK.BSD`, which ships with the crate (see `NOTICE`).
//! DLALN2 restricted to `na = 2`, `nw = 1`, `wi = 0`, `ca = d1 = d2 = 1`:
//! solves $(\mathrm{op}(A) - w I) x = \mathrm{scale} \cdot b$ for a $2 \times
//! 2$ real $A$ and a real shift $w$, perturbing near-singular pivots to `smin`.
use crate::internal_prelude::*;

/// result of [`laln2_2x1`]
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Laln2<T> {
	/// the solution `x`
	pub x: [T; 2],
	/// `scale <= 1`, chosen to keep `x` from overflowing
	pub scale: T,
	/// the infinity norm of `x`
	pub xnorm: T,
	/// LAPACK `info = 1`: a pivot below `smin` was perturbed
	pub perturbed: bool,
}

/// restricted DLALN2: `a` is `2 x 2`, `ltrans` solves with its transpose, `wr`
/// is the real shift, `b` the right-hand side
pub(crate) fn laln2_2x1<T: RealField>(
	ltrans: bool,
	smin: T,
	a: MatRef<'_, T>,
	wr: T,
	b: [T; 2],
) -> Laln2<T> {
	// `IPIVOT(4, 4)` of the source, column major, 0-based; `ZSWAP` and `RSWAP`
	const IPIVOT: [[usize; 4]; 4] =
		[[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]];
	const ZSWAP: [bool; 4] = [false, false, true, true];
	const RSWAP: [bool; 4] = [false, true, false, true];

	let one = one::<T>();
	let zero = zero::<T>();
	let smlnum = from_f64::<T>(2.0) * min_positive::<T>();
	let bignum = &one / &smlnum;
	let smini = smin.fmax(smlnum);
	let mut scale = one.copy();
	let mut perturbed = false;

	// C = A - w I, column major: (1,1), (2,1), (1,2), (2,2)
	let (c21, c12) = if ltrans {
		(a[(0, 1)].copy(), a[(1, 0)].copy())
	} else {
		(a[(1, 0)].copy(), a[(0, 1)].copy())
	};
	let crv = [&a[(0, 0)] - &wr, c21, c12, &a[(1, 1)] - &wr];

	// the largest element of C
	let mut cmax = zero.copy();
	let mut icmax = usize::MAX;
	for (j, v) in crv.iter().enumerate() {
		if v.abs() > cmax {
			cmax = v.abs();
			icmax = j;
		}
	}

	// if norm(C) < SMINI, use SMINI * identity
	if cmax < smini {
		let bnorm = b[0].abs().fmax(b[1].abs());
		if smini < one && bnorm > one && bnorm > &bignum * &smini {
			scale = &one / &bnorm;
		}
		let temp = &scale / &smini;
		return Laln2 {
			x: [&temp * &b[0], &temp * &b[1]],
			scale,
			xnorm: &temp * &bnorm,
			perturbed: true,
		};
	}

	// Gaussian elimination with complete pivoting
	let ur11 = crv[icmax].copy();
	let cr21 = &crv[IPIVOT[icmax][1]];
	let ur12 = &crv[IPIVOT[icmax][2]];
	let cr22 = &crv[IPIVOT[icmax][3]];
	let ur11r = &one / &ur11;
	let lr21 = &ur11r * cr21;
	let mut ur22 = cr22 - ur12 * &lr21;

	// if the smaller pivot < SMINI, use SMINI
	if ur22.abs() < smini {
		ur22 = smini;
		perturbed = true;
	}
	let (br1, mut br2) = if RSWAP[icmax] {
		(b[1].copy(), b[0].copy())
	} else {
		(b[0].copy(), b[1].copy())
	};
	br2 = &br2 - &lr21 * &br1;
	let bbnd = (&br1 * (&ur22 * &ur11r)).abs().fmax(br2.abs());
	if bbnd > one && ur22.abs() < one && bbnd >= &bignum * ur22.abs() {
		scale = &one / &bbnd;
	}

	let xr2 = (&br2 * &scale) / &ur22;
	let xr1 = (&scale * &br1) * &ur11r - &xr2 * (&ur11r * ur12);
	let mut x = if ZSWAP[icmax] {
		[xr2.copy(), xr1.copy()]
	} else {
		[xr1.copy(), xr2.copy()]
	};
	let mut xnorm = xr1.abs().fmax(xr2.abs());

	// further scaling if norm(A) norm(X) > overflow
	if xnorm > one && cmax > one && xnorm > &bignum / &cmax {
		let temp = &cmax / &bignum;
		x = [&temp * &x[0], &temp * &x[1]];
		xnorm = &temp * &xnorm;
		scale = &temp * &scale;
	}
	Laln2 {
		x,
		scale,
		xnorm,
		perturbed,
	}
}

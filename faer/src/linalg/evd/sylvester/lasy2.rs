// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (tensor4all/colmat-rs#325): Rust translation of LAPACK 3.12.0
// `SRC/dlasy2.f` (and `slasy2.f`), as shipped in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80 (`lapack-netlib/SRC`). The
// arithmetic is identical to Reference-LAPACK 3.12.1 `6ec7f2bc` (verified by
// diff; only a doc-group comment differs). Material changes: none in the
// arithmetic (`DLAMCH('P')` and `DLAMCH('S')` are `eps` and `min_positive`;
// `isgn` is the enum `SylvesterSign`). It is a separate port from the private
// `lasy2` and `lasy2_12_21` of `schur::real_schur`, which stay untouched.
// LAPACK's copyright notice and license terms are in `faer/COPYING.LAPACK.BSD`,
// which ships with the crate (see `NOTICE`).
//! full DLASY2: solves $\mathrm{op}(T_L) X + \mathrm{isgn} \cdot X
//! \mathrm{op}(T_R) = \mathrm{scale} \cdot B$ for $1 \times 1$ or $2 \times 2$
//! real $T_L$ and $T_R$.
use super::SylvesterSign;
use crate::internal_prelude::*;

/// result of [`lasy2`]
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Lasy2<T> {
	/// `scale <= 1`, chosen to keep `X` from overflowing
	pub scale: T,
	/// the infinity norm of `X`
	pub xnorm: T,
	/// LAPACK `info = 1`: perturbed pivots were used
	pub perturbed: bool,
}

/// DLASY2 for `n1, n2 in {1, 2}`: `tl` is `n1 x n1`, `tr` is `n2 x n2`, `b` and
/// the output `x` are `n1 x n2`; `ltranl` / `ltranr` transpose `tl` / `tr`.
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
#[allow(clippy::needless_range_loop)] // the 4 x 4 elimination keeps LAPACK's index loops
pub(crate) fn lasy2<T: RealField>(
	ltranl: bool,
	ltranr: bool,
	sign: SylvesterSign,
	n1: usize,
	n2: usize,
	tl: MatRef<'_, T>,
	tr: MatRef<'_, T>,
	b: MatRef<'_, T>,
	mut x: MatMut<'_, T>,
) -> Lasy2<T> {
	const LOCU12: [usize; 4] = [2, 3, 0, 1];
	const LOCL21: [usize; 4] = [1, 0, 3, 2];
	const LOCU22: [usize; 4] = [3, 2, 1, 0];
	const XSWPIV: [bool; 4] = [false, false, true, true];
	const BSWPIV: [bool; 4] = [false, true, false, true];

	let one = one::<T>();
	let zero = zero::<T>();
	let two = from_f64::<T>(2.0);
	let half = from_f64::<T>(0.5);
	let eight = from_f64::<T>(8.0);
	let mut perturbed = false;
	if n1 == 0 || n2 == 0 {
		return Lasy2 {
			scale: one,
			xnorm: zero,
			perturbed,
		};
	}
	let eps = eps::<T>();
	let smlnum = min_positive::<T>() / &eps;
	let sgn = match sign {
		SylvesterSign::Plus => one.copy(),
		SylvesterSign::Minus => -&one,
	};

	// 1 by 1: TL11 * X + SGN * X * TR11 = B11
	if n1 == 1 && n2 == 1 {
		let mut tau1 = &tl[(0, 0)] + &sgn * &tr[(0, 0)];
		let mut bet = tau1.abs();
		if bet <= smlnum {
			tau1 = smlnum.copy();
			bet = smlnum.copy();
			perturbed = true;
		}
		let mut scale = one.copy();
		let gam = b[(0, 0)].abs();
		if &smlnum * &gam > bet {
			scale = &one / &gam;
		}
		x[(0, 0)] = (&b[(0, 0)] * &scale) / &tau1;
		let xnorm = x[(0, 0)].abs();
		return Lasy2 {
			scale,
			xnorm,
			perturbed,
		};
	}

	if n1 + n2 == 3 {
		// 1 by 2 or 2 by 1, a 2 by 2 system solved by complete pivoting
		let (smin, tmp, mut btmp) = if n1 == 1 {
			// TL11 * [X11 X12] + ISGN * [X11 X12] * op[TR11 TR12; TR21 TR22] =
			// [B11 B12]
			let smin = (&eps
				* tl[(0, 0)]
					.abs()
					.fmax(tr[(0, 0)].abs())
					.fmax(tr[(0, 1)].abs())
					.fmax(tr[(1, 0)].abs())
					.fmax(tr[(1, 1)].abs()))
			.fmax(smlnum.copy());
			let (t2, t3) = if ltranr {
				(&sgn * &tr[(1, 0)], &sgn * &tr[(0, 1)])
			} else {
				(&sgn * &tr[(0, 1)], &sgn * &tr[(1, 0)])
			};
			(
				smin,
				[
					&tl[(0, 0)] + &sgn * &tr[(0, 0)],
					t2,
					t3,
					&tl[(0, 0)] + &sgn * &tr[(1, 1)],
				],
				[b[(0, 0)].copy(), b[(0, 1)].copy()],
			)
		} else {
			// op[TL11 TL12; TL21 TL22] * [X11; X21] + ISGN * [X11; X21] * TR11
			// = [B11; B21]
			let smin = (&eps
				* tr[(0, 0)]
					.abs()
					.fmax(tl[(0, 0)].abs())
					.fmax(tl[(0, 1)].abs())
					.fmax(tl[(1, 0)].abs())
					.fmax(tl[(1, 1)].abs()))
			.fmax(smlnum.copy());
			let (t2, t3) = if ltranl {
				(tl[(0, 1)].copy(), tl[(1, 0)].copy())
			} else {
				(tl[(1, 0)].copy(), tl[(0, 1)].copy())
			};
			(
				smin,
				[
					&tl[(0, 0)] + &sgn * &tr[(0, 0)],
					t2,
					t3,
					&tl[(1, 1)] + &sgn * &tr[(0, 0)],
				],
				[b[(0, 0)].copy(), b[(1, 0)].copy()],
			)
		};
		// solve the 2 by 2 system using complete pivoting; pivots below SMIN
		// are set to SMIN
		let mut ipiv = 0;
		for i in 1..4 {
			if tmp[i].abs() > tmp[ipiv].abs() {
				ipiv = i;
			}
		}
		let mut u11 = tmp[ipiv].copy();
		if u11.abs() <= smin {
			perturbed = true;
			u11 = smin.copy();
		}
		let u12 = tmp[LOCU12[ipiv]].copy();
		let l21 = &tmp[LOCL21[ipiv]] / &u11;
		let mut u22 = &tmp[LOCU22[ipiv]] - &u12 * &l21;
		let xswap = XSWPIV[ipiv];
		let bswap = BSWPIV[ipiv];
		if u22.abs() <= smin {
			perturbed = true;
			u22 = smin.copy();
		}
		if bswap {
			let temp = btmp[1].copy();
			btmp[1] = &btmp[0] - &l21 * &temp;
			btmp[0] = temp;
		} else {
			btmp[1] = &btmp[1] - &l21 * &btmp[0];
		}
		let mut scale = one.copy();
		let two_smlnum = &two * &smlnum;
		if &two_smlnum * btmp[1].abs() > u22.abs()
			|| &two_smlnum * btmp[0].abs() > u11.abs()
		{
			scale = &half / btmp[0].abs().fmax(btmp[1].abs());
			btmp[0] = &btmp[0] * &scale;
			btmp[1] = &btmp[1] * &scale;
		}
		let mut x2 = [zero.copy(), &btmp[1] / &u22];
		x2[0] = &btmp[0] / &u11 - (&u12 / &u11) * &x2[1];
		if xswap {
			x2.swap(0, 1);
		}
		x[(0, 0)] = x2[0].copy();
		let xnorm = if n1 == 1 {
			x[(0, 1)] = x2[1].copy();
			x[(0, 0)].abs() + x[(0, 1)].abs()
		} else {
			x[(1, 0)] = x2[1].copy();
			x[(0, 0)].abs().fmax(x[(1, 0)].abs())
		};
		return Lasy2 {
			scale,
			xnorm,
			perturbed,
		};
	}

	// 2 by 2: solve the equivalent 4 by 4 system using complete pivoting;
	// pivots below SMIN are set to SMIN
	let mut smin = tr[(0, 0)]
		.abs()
		.fmax(tr[(0, 1)].abs())
		.fmax(tr[(1, 0)].abs())
		.fmax(tr[(1, 1)].abs());
	smin = smin
		.fmax(tl[(0, 0)].abs())
		.fmax(tl[(0, 1)].abs())
		.fmax(tl[(1, 0)].abs())
		.fmax(tl[(1, 1)].abs());
	let smin = (&eps * &smin).fmax(smlnum.copy());
	let mut t16: [[T; 4]; 4] =
		core::array::from_fn(|_| core::array::from_fn(|_| zero.copy()));
	t16[0][0] = &tl[(0, 0)] + &sgn * &tr[(0, 0)];
	t16[1][1] = &tl[(1, 1)] + &sgn * &tr[(0, 0)];
	t16[2][2] = &tl[(0, 0)] + &sgn * &tr[(1, 1)];
	t16[3][3] = &tl[(1, 1)] + &sgn * &tr[(1, 1)];
	if ltranl {
		t16[0][1] = tl[(1, 0)].copy();
		t16[1][0] = tl[(0, 1)].copy();
		t16[2][3] = tl[(1, 0)].copy();
		t16[3][2] = tl[(0, 1)].copy();
	} else {
		t16[0][1] = tl[(0, 1)].copy();
		t16[1][0] = tl[(1, 0)].copy();
		t16[2][3] = tl[(0, 1)].copy();
		t16[3][2] = tl[(1, 0)].copy();
	}
	if ltranr {
		t16[0][2] = &sgn * &tr[(0, 1)];
		t16[1][3] = &sgn * &tr[(0, 1)];
		t16[2][0] = &sgn * &tr[(1, 0)];
		t16[3][1] = &sgn * &tr[(1, 0)];
	} else {
		t16[0][2] = &sgn * &tr[(1, 0)];
		t16[1][3] = &sgn * &tr[(1, 0)];
		t16[2][0] = &sgn * &tr[(0, 1)];
		t16[3][1] = &sgn * &tr[(0, 1)];
	}
	let mut btmp = [
		b[(0, 0)].copy(),
		b[(1, 0)].copy(),
		b[(0, 1)].copy(),
		b[(1, 1)].copy(),
	];

	// elimination; `t16[row][col]`
	let mut jpiv = [0usize; 4];
	for i in 0..3 {
		let mut xmax = zero.copy();
		let (mut ipsv, mut jpsv) = (i, i);
		for ip in i..4 {
			for jp in i..4 {
				if t16[ip][jp].abs() >= xmax {
					xmax = t16[ip][jp].abs();
					ipsv = ip;
					jpsv = jp;
				}
			}
		}
		if ipsv != i {
			t16.swap(ipsv, i);
			btmp.swap(i, ipsv);
		}
		if jpsv != i {
			for row in t16.iter_mut() {
				row.swap(jpsv, i);
			}
		}
		jpiv[i] = jpsv;
		if t16[i][i].abs() < smin {
			perturbed = true;
			t16[i][i] = smin.copy();
		}
		for j in i + 1..4 {
			t16[j][i] = &t16[j][i] / &t16[i][i];
			btmp[j] = &btmp[j] - &t16[j][i] * &btmp[i];
			for k in i + 1..4 {
				t16[j][k] = &t16[j][k] - &t16[j][i] * &t16[i][k];
			}
		}
	}
	if t16[3][3].abs() < smin {
		perturbed = true;
		t16[3][3] = smin.copy();
	}
	let mut scale = one.copy();
	let eight_smlnum = &eight * &smlnum;
	if (0..4).any(|i| &eight_smlnum * btmp[i].abs() > t16[i][i].abs()) {
		scale = (&one / &eight)
			/ btmp[0]
				.abs()
				.fmax(btmp[1].abs())
				.fmax(btmp[2].abs())
				.fmax(btmp[3].abs());
		for v in btmp.iter_mut() {
			*v = &*v * &scale;
		}
	}
	let mut tmp: [T; 4] = core::array::from_fn(|_| zero.copy());
	for k in (0..4).rev() {
		let temp = &one / &t16[k][k];
		tmp[k] = &btmp[k] * &temp;
		for j in k + 1..4 {
			tmp[k] = &tmp[k] - (&temp * &t16[k][j]) * &tmp[j];
		}
	}
	// LAPACK: DO 130 I = 1, 3 swaps TMP(4-I) with TMP(JPIV(4-I)), i.e. the
	// 0-based indices 2, 1, 0
	for i in (0..3).rev() {
		if jpiv[i] != i {
			tmp.swap(i, jpiv[i]);
		}
	}
	x[(0, 0)] = tmp[0].copy();
	x[(1, 0)] = tmp[1].copy();
	x[(0, 1)] = tmp[2].copy();
	x[(1, 1)] = tmp[3].copy();
	let xnorm = (tmp[0].abs() + tmp[2].abs()).fmax(tmp[1].abs() + tmp[3].abs());
	Lasy2 {
		scale,
		xnorm,
		perturbed,
	}
}

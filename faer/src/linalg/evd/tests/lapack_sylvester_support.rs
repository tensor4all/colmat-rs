// Shared support of the Sylvester kernel tests (tensor4all/colmat-rs#325): the LAPACK residual ratio,
// deterministic fixtures and the kernel runner. `include!`d by `lapack_sylvester.rs` (the LAPACK
// family) and by `evd/sylvester/tests.rs` (the unit tests), after `lapack_support.rs`.
//
// The residual ratio is the one of LAPACK 3.12.0 TESTING/EIG/dget35.f:233 and dsyl01.f:252,
// distributed in OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.
// Deterministic Rust fixtures replace xLATMR.

/// `DLAMCH('P')`
fn syl_eps() -> Real {
	Real::EPSILON
}
/// `DLAMCH('S') / EPS`, the `SMLNUM` of ZGET35 and SYL01 (and of DGET32)
fn syl_smlnum() -> Real {
	Real::MIN_POSITIVE / Real::EPSILON
}
/// `4 * DLAMCH('S') / EPS`, the `SMLNUM` of DGET35 and SGET35 (dget35.f:134)
fn get35_real_smlnum() -> Real {
	4.0 * Real::MIN_POSITIVE / Real::EPSILON
}
/// the threshold of every LAPACK ratio here (`*ec.in`, line 2)
const SYL_THRESH: Real = 20.0;

fn sign_value(sign: SylvesterSign) -> Real {
	match sign {
		SylvesterSign::Plus => 1.0,
		SylvesterSign::Minus => -1.0,
	}
}
fn flip(op: SylvesterOp) -> SylvesterOp {
	match op {
		SylvesterOp::Identity => SylvesterOp::Adjoint,
		SylvesterOp::Adjoint => SylvesterOp::Identity,
	}
}
/// `op(a)` as an owned matrix; `Adjoint` is `T` for real and `C` for complex input
fn op_mat(op: SylvesterOp, a: MatRef<'_, Scalar>) -> Mat<Scalar> {
	match op {
		SylvesterOp::Identity => a.to_owned(),
		SylvesterOp::Adjoint => adjoint(a),
	}
}
const OPS: [SylvesterOp; 2] = [SylvesterOp::Identity, SylvesterOp::Adjoint];
const SIGNS: [SylvesterSign; 2] = [SylvesterSign::Minus, SylvesterSign::Plus];

/// `rho = ||op(A) X + isgn X op(B) - scale C||_max /
/// max(smlnum, smlnum ||X||_max, (rmul tnrm eps) ||X||_max)`, with the overflow guard `rmul` of
/// dget35.f:217-232 and `tnrm = max(||A||_max, ||B||_max)` (`1` when both are zero, as zget35.f:119)
#[allow(clippy::too_many_arguments)]
fn residual_ratio(
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	a: MatRef<'_, Scalar>,
	b: MatRef<'_, Scalar>,
	x: MatRef<'_, Scalar>,
	c: MatRef<'_, Scalar>,
	scale: Real,
	smlnum: Real,
) -> Real {
	let bignum = 1.0 / smlnum;
	let mut tnrm = max_entry(a).max(max_entry(b));
	if tnrm == 0.0 {
		tnrm = 1.0;
	}
	let xnrm = max_entry(x);
	if !xnrm.is_finite() || !tnrm.is_finite() || !scale.is_finite() {
		return Real::INFINITY;
	}
	let mut rmul = 1.0;
	if xnrm > 1.0 && tnrm > 1.0 && xnrm > bignum / tnrm {
		rmul = 1.0 / xnrm.max(tnrm);
	}
	let ax = op_mat(op_a, a) * x.to_owned();
	let xb = x.to_owned() * op_mat(op_b, b);
	let sgn = sign_value(sign);
	let res = Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
		ax[(i, j)] * rmul - c[(i, j)] * (scale * rmul)
			+ xb[(i, j)] * (sgn * rmul)
	});
	let res1 = max_entry(res.as_ref());
	res1 / smlnum
		.max(smlnum * xnrm)
		.max(((rmul * tnrm) * syl_eps()) * xnrm)
}

/// `ILAENV(1, 'xTRSYL', ...)` of LAPACK 3.12.0 (ilaenv.f:487-495) raised to 8 as in
/// dtrsyl3.f:250: the tile size of `TrsylMethod::Blocked` with `block_size = 0`
fn ilaenv_block_size(m: usize, n: usize) -> usize {
	let k = m.min(n);
	let nb = if <Scalar as ComplexField>::IS_REAL {
		(k * 16 / 100).clamp(48, 240)
	} else {
		(k * 8 / 100).clamp(24, 80)
	};
	nb.max(8)
}
/// the tile size `Blocked` uses for `(m, n)` under `block_size`
fn tile_size(block_size: usize, m: usize, n: usize) -> usize {
	if block_size == 0 {
		ilaenv_block_size(m, n)
	} else {
		block_size.max(8)
	}
}

fn trsyl_params(
	method: TrsylMethod,
	block_size: usize,
) -> Spec<TrsylParams, Scalar> {
	let mut p = <TrsylParams as Auto<Scalar>>::auto();
	p.method = method;
	p.block_size = block_size;
	p.into()
}

/// one kernel call with an exactly sized scratch: the solution and the report
#[allow(clippy::too_many_arguments)]
fn run_kernel(
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	a: MatRef<'_, Scalar>,
	b: MatRef<'_, Scalar>,
	c: MatRef<'_, Scalar>,
	par: Par,
	params: Spec<TrsylParams, Scalar>,
) -> (Mat<Scalar>, TrsylReport<Real>) {
	let (m, n) = c.shape();
	let mut mem = MemBuffer::new(sylvester_from_schur_scratch::<Scalar>(
		m,
		n,
		par.shape(),
		params,
	));
	let mut x = c.to_owned();
	let report = trsyl_kernel(
		op_a,
		op_b,
		sign,
		a,
		b,
		x.as_mut(),
		par,
		MemStack::new(&mut mem),
		params,
	);
	(x, report)
}

// ---- deterministic fixtures ------------------------------------------------------------------

/// a value in `(-1, 1)` from a splitmix64 hash of `(seed, i, j)`
fn unit_noise(seed: u64, i: usize, j: usize) -> Real {
	let mut x = seed
		.wrapping_mul(0x9E37_79B9_7F4A_7C15)
		.wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
		.wrapping_add((j as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
		.wrapping_add(0x5359_4C56);
	x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	x ^= x >> 31;
	((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as Real
}
/// a fixture entry in the unit disc box: real for real `Scalar`
fn noise(seed: u64, i: usize, j: usize) -> Scalar {
	scalar(
		unit_noise(2 * seed, i, j),
		if <Scalar as ComplexField>::IS_REAL {
			0.0
		} else {
			unit_noise(2 * seed + 1, i, j)
		},
	)
}
/// a dense `m x n` right-hand side
fn rhs(m: usize, n: usize, seed: u64) -> Mat<Scalar> {
	Mat::from_fn(m, n, |i, j| noise(seed, i, j))
}
/// an upper quasi-triangular `n x n` matrix (upper triangular for complex `Scalar`).
///
/// The diagonal lies in `[1.5, 2.5]` (negated when `negate`), so that `A + B` (`B` negated for
/// `Minus`) has a spectrum bounded away from zero; the strict upper part is scaled by `offdiag`.
/// For real `Scalar`, a standardized 2x2 block (equal diagonal, `b * c < 0`) opens at every row
/// in `blocks`; the blocks must not touch.
fn quasi_tri(
	n: usize,
	seed: u64,
	blocks: &[usize],
	negate: bool,
	offdiag: Real,
) -> Mat<Scalar> {
	let sgn = if negate { -1.0 } else { 1.0 };
	let real = <Scalar as ComplexField>::IS_REAL;
	let mut t = Mat::from_fn(n, n, |i, j| {
		if i < j {
			noise(seed, i, j) * offdiag
		} else if i == j {
			let v = noise(seed + 77, i, i);
			scalar(
				sgn * (2.0 + 0.5 * real_part(v)),
				if real { 0.0 } else { 0.25 * imag(&v) },
			)
		} else {
			z(0.0)
		}
	});
	if real {
		for &r in blocks {
			crate::assert!(r + 1 < n);
			let d = real_part(t[(r, r)]);
			t[(r + 1, r + 1)] = z(d);
			t[(r, r + 1)] = z(0.45 + 0.25 * real_part(noise(seed + 5, r, r)));
			t[(r + 1, r)] =
				z(-(0.45 + 0.25 * real_part(noise(seed + 9, r, r))));
		}
	}
	t
}
fn real_part(x: Scalar) -> Real {
	real(&x)
}
/// `a` with every entry the kernel must not read set to NaN: below the first subdiagonal for real
/// `Scalar`, below the diagonal for complex
fn poison_unread(a: MatRef<'_, Scalar>) -> Mat<Scalar> {
	let below = if <Scalar as ComplexField>::IS_REAL {
		2
	} else {
		1
	};
	Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
		if i >= j + below {
			scalar(Real::NAN, Real::NAN)
		} else {
			a[(i, j)]
		}
	})
}
/// `X / scale`, the solution of the unscaled problem
fn unscaled(x: MatRef<'_, Scalar>, scale: Real) -> Mat<Scalar> {
	Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] / scale)
}
/// `common::tolerance`: `200 n eps`
fn syl_tolerance(n: usize) -> Real {
	syl_eps() * 200.0 * n.max(1) as Real
}
/// `||a - b||_max <= syl_tolerance(max(m, n)) ||b||_max`, the forward-error comparison of the
/// kernel tests (well separated spectra only)
fn close_to(a: MatRef<'_, Scalar>, b: MatRef<'_, Scalar>) -> bool {
	let diff = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - b[(i, j)]);
	let bound = syl_tolerance(a.nrows().max(a.ncols())) * max_entry(b);
	max_entry(diff.as_ref()) <= bound
}

// ---- DGET32 ratio ---------------------------------------------------------------------------

/// `2 x 2` real arrays, indexed `[row][column]`
type Arr2 = [[Real; 2]; 2];

/// the ratio of dget32.f for one `DLASY2` call: the residual of `op(TL) X + isgn X op(TR) = scale B`
/// over its denominator, `+ 1/eps` for `scale > 1` and `+ |xnorm - ||X||| / max(smlnum, xnorm) / eps`
/// for a wrong returned norm (dget32.f:158-410). `perturbed` is `info = 1`.
#[allow(clippy::too_many_arguments)]
fn get32_ratio(
	n1: usize,
	n2: usize,
	ltranl: bool,
	ltranr: bool,
	sign: SylvesterSign,
	tl: Arr2,
	tr: Arr2,
	b: Arr2,
	x: Arr2,
	scale: Real,
	xnorm: Real,
	perturbed: bool,
) -> Real {
	let eps = syl_eps();
	let smlnum = syl_smlnum();
	let sgn = sign_value(sign);
	let mut tl = tl;
	let mut tr = tr;
	// the residuals below are written for the transposed operand, as in dget32.f
	if ltranl && n1 == 2 {
		let t = tl[0][1];
		tl[0][1] = tl[1][0];
		tl[1][0] = t;
	}
	if ltranr && n2 == 2 {
		let t = tr[0][1];
		tr[0][1] = tr[1][0];
		tr[1][0] = t;
	}
	let mut res;
	match (n1, n2) {
		(1, 1) => {
			res =
				((tl[0][0] + sgn * tr[0][0]) * x[0][0] - scale * b[0][0]).abs();
			let den = if !perturbed {
				(eps * ((tr[0][0].abs() + tl[0][0].abs()) * x[0][0].abs()))
					.max(smlnum)
			} else {
				smlnum * x[0][0].abs().max(1.0)
			};
			res /= den;
			if scale > 1.0 {
				res += 1.0 / eps;
			}
			res += (xnorm - x[0][0].abs()).abs() / smlnum.max(xnorm) / eps;
			return res;
		},
		(2, 1) => {
			res = ((tl[0][0] + sgn * tr[0][0]) * x[0][0] + tl[0][1] * x[1][0]
				- scale * b[0][0])
				.abs();
			res += ((tl[1][1] + sgn * tr[0][0]) * x[1][0] + tl[1][0] * x[0][0]
				- scale * b[1][0])
				.abs();
			let tnrm = tr[0][0].abs()
				+ tl[0][0].abs()
				+ tl[0][1].abs()
				+ tl[1][0].abs()
				+ tl[1][1].abs();
			let xnrm = x[0][0].abs().max(x[1][0].abs());
			let den = smlnum.max(smlnum * xnrm).max((tnrm * eps) * xnrm);
			res /= den;
			if scale > 1.0 {
				res += 1.0 / eps;
			}
			res += (xnorm - xnrm).abs() / smlnum.max(xnorm) / eps;
			return res;
		},
		(1, 2) => {
			let tnrm = tl[0][0].abs()
				+ tr[0][0].abs()
				+ tr[0][1].abs()
				+ tr[1][1].abs()
				+ tr[1][0].abs();
			let xnrm = x[0][0].abs() + x[0][1].abs();
			res = ((tl[0][0] + sgn * tr[0][0]) * x[0][0]
				+ (sgn * tr[1][0]) * x[0][1]
				- scale * b[0][0])
				.abs();
			res += ((tl[0][0] + sgn * tr[1][1]) * x[0][1]
				+ (sgn * tr[0][1]) * x[0][0]
				- scale * b[0][1])
				.abs();
			let den = smlnum.max(smlnum * xnrm).max((tnrm * eps) * xnrm);
			res /= den;
			if scale > 1.0 {
				res += 1.0 / eps;
			}
			res += (xnorm - xnrm).abs() / smlnum.max(xnorm) / eps;
			return res;
		},
		_ => {},
	}
	let tnrm = tr[0][0].abs()
		+ tr[1][0].abs()
		+ tr[0][1].abs()
		+ tr[1][1].abs()
		+ tl[0][0].abs()
		+ tl[1][0].abs()
		+ tl[0][1].abs()
		+ tl[1][1].abs();
	let xnrm =
		(x[0][0].abs() + x[0][1].abs()).max(x[1][0].abs() + x[1][1].abs());
	res = ((tl[0][0] + sgn * tr[0][0]) * x[0][0]
		+ (sgn * tr[1][0]) * x[0][1]
		+ tl[0][1] * x[1][0]
		- scale * b[0][0])
		.abs();
	res += (tl[0][0] * x[0][1]
		+ (sgn * tr[0][1]) * x[0][0]
		+ (sgn * tr[1][1]) * x[0][1]
		+ tl[0][1] * x[1][1]
		- scale * b[0][1])
		.abs();
	res += (tl[1][0] * x[0][0]
		+ (sgn * tr[0][0]) * x[1][0]
		+ (sgn * tr[1][0]) * x[1][1]
		+ tl[1][1] * x[1][0]
		- scale * b[1][0])
		.abs();
	res += ((tl[1][1] + sgn * tr[1][1]) * x[1][1]
		+ (sgn * tr[0][1]) * x[1][0]
		+ tl[1][0] * x[0][1]
		- scale * b[1][1])
		.abs();
	let den = smlnum.max(smlnum * xnrm).max((tnrm * eps) * xnrm);
	res /= den;
	if scale > 1.0 {
		res += 1.0 / eps;
	}
	res += (xnorm - xnrm).abs() / smlnum.max(xnorm) / eps;
	res
}

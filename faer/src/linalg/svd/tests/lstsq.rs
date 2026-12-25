// Unit tests of the truncated-svd least squares routines (#347):
// `lstsq_from_svd`, `svd_lstsq` and their scratch queries, instantiated at
// f32, f64, c32 and c64. `Scalar`, `Real` and `cx` come from the enclosing
// per-dtype module. The fixtures have prescribed singular values,
// `A = Q1 diag(sigma) Q2^H` with `Q1`, `Q2` from the QR of a deterministic
// pseudo-random matrix (no `rand` feature). Tolerances scale with the
// precision, `max(m, n)` and the conditioning of the kept part.
// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT

use super::super::super::*;
use super::{Real, Scalar, cx};
use crate::assert;
use crate::diag::Diag;
use dyn_stack::MemBuffer;

const EPS: Real = Real::EPSILON;
const NAN: Real = Real::NAN;
const INF: Real = Real::INFINITY;

fn rnd(seed: u64, i: usize, j: usize) -> Scalar {
	let mut x = (i as u64 + 7).wrapping_mul(0x9E3779B97F4A7C15)
		^ (j as u64 + 19).wrapping_mul(0xD1B54A32D192ED03)
		^ seed.wrapping_mul(0x2545F4914F6CDD1D);
	let mut next = || {
		x ^= x >> 30;
		x = x.wrapping_mul(0xBF58476D1CE4E5B9);
		x ^= x >> 27;
		x = x.wrapping_mul(0x94D049BB133111EB);
		x ^= x >> 31;
		((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as Real
	};
	let re = next();
	let im = next();
	cx(re, im)
}

fn rand_mat(m: usize, n: usize, seed: u64) -> Mat<Scalar> {
	Mat::from_fn(m, n, |i, j| rnd(seed, i, j))
}

fn nrm(a: MatRef<'_, Scalar>) -> Real {
	a.norm_l2()
}

fn diag_of(s: &[Real]) -> Diag<Scalar> {
	let mut d = Diag::<Scalar>::zeros(s.len());
	for (i, &x) in s.iter().enumerate() {
		d.column_vector_mut()[i] = Scalar::from(x);
	}
	d
}

/// the singular values written by a call, as reals
fn reals(s: &Diag<Scalar>) -> Vec<Real> {
	(0..s.dim()).map(|i| real(&s.column_vector()[i])).collect()
}

fn params(
	abs_tol: Option<f64>,
	rel_tol: Option<f64>,
) -> Spec<SvdLstsqParams, Scalar> {
	Spec::new(SvdLstsqParams {
		abs_tol,
		rel_tol,
		..<SvdLstsqParams as Auto<Scalar>>::auto()
	})
}

/// `m x n` matrix with the singular values `sigma` (any order, `min(m, n)`
/// of them) and the factors that built it
struct Fix {
	a: Mat<Scalar>,
	/// thin `m x k`
	u: Mat<Scalar>,
	/// thin `n x k`
	v: Mat<Scalar>,
	/// full `m x m` (its first `k` columns are `u`)
	uf: Mat<Scalar>,
	/// full `n x n` (its first `k` columns are `v`)
	vf: Mat<Scalar>,
	s: Vec<Real>,
}

fn full_q(m: usize, seed: u64) -> Mat<Scalar> {
	if m == 0 {
		return Mat::zeros(0, 0);
	}
	rand_mat(m, m, seed)
		.as_ref()
		.qr(Par::Seq)
		.compute_Q(Par::Seq)
}

fn fixture(m: usize, n: usize, sigma: &[Real], seed: u64) -> Fix {
	let k = m.min(n);
	assert_eq!(sigma.len(), k);
	let uf = full_q(m, seed);
	let vf = full_q(n, seed + 1000);
	let u = Mat::from_fn(m, k, |i, j| uf[(i, j)]);
	let v = Mat::from_fn(n, k, |i, j| vf[(i, j)]);
	let us = Mat::from_fn(m, k, |i, j| u[(i, j)] * Scalar::from(sigma[j]));
	let a = us.as_ref() * v.as_ref().adjoint();
	Fix {
		a,
		u,
		v,
		uf,
		vf,
		s: sigma.to_vec(),
	}
}

fn tol(m: usize, n: usize) -> Real {
	EPS * 30.0 * m.max(n).max(1) as Real
}

/// `sum_{j kept} v_j sigma_j^-1 u_j^H B`, by explicit loops
fn explicit(
	v: MatRef<'_, Scalar>,
	u: MatRef<'_, Scalar>,
	s: &[Real],
	keep: &[bool],
	b: MatRef<'_, Scalar>,
) -> Mat<Scalar> {
	Mat::from_fn(v.nrows(), b.ncols(), |i, c| {
		let mut acc = zero::<Scalar>();
		for j in 0..keep.len() {
			if keep[j] {
				let mut w = zero::<Scalar>();
				for r in 0..u.nrows() {
					w += conj(&u[(r, j)]) * b[(r, c)];
				}
				// divided, not multiplied by 1 / s[j], which overflows for a
				// subnormal
				acc += v[(i, j)] * (w / Scalar::from(s[j]));
			}
		}
		acc
	})
}

fn prefix(k: usize, rank: usize) -> Vec<bool> {
	(0..k).map(|j| j < rank).collect()
}

/// the three properties of the truncated minimum-norm solution of
/// `min |A X - B|`, with the first `rank` singular values of the fixture
/// kept: it is the explicit sum, the residual is orthogonal to the kept left
/// vectors, and `X` lies in the span of the kept right vectors
#[track_caller]
fn check_solution(
	f: &Fix,
	x: MatRef<'_, Scalar>,
	b: MatRef<'_, Scalar>,
	keep: &[bool],
) {
	let (m, n) = f.a.shape();
	let t = tol(m, n);
	let smax = f.s.iter().cloned().fold(0.0, Real::max);
	let smin =
		f.s.iter()
			.zip(keep)
			.filter(|(_, k)| **k)
			.map(|(s, _)| *s)
			.fold(smax, Real::min);
	let cond = if smin > 0.0 { smax / smin } else { 1.0 };
	let expected = explicit(f.v.as_ref(), f.u.as_ref(), &f.s, keep, b);
	let err = nrm((x - expected.as_ref()).as_ref());
	let bound = t * cond * nrm(expected.as_ref());
	assert!(
		err.is_finite() && err <= bound,
		"|X - X_exact| {err:?} > {bound:?}"
	);

	let kept: Vec<usize> = (0..keep.len()).filter(|&j| keep[j]).collect();
	let uk = Mat::from_fn(m, kept.len(), |i, c| f.u[(i, kept[c])]);
	let vk = Mat::from_fn(n, kept.len(), |i, c| f.v[(i, kept[c])]);
	let r = f.a.as_ref() * x - b;
	let ortho = nrm((uk.as_ref().adjoint() * r.as_ref()).as_ref());
	let bound = t * (nrm(b) + smax * nrm(x));
	assert!(ortho <= bound, "|U_K^H R| {ortho:?} > {bound:?}");
	let outside = nrm((x - vk.as_ref() * (vk.as_ref().adjoint() * x)).as_ref());
	let bound = t * cond * nrm(x);
	assert!(
		outside <= bound,
		"X leaves range(V_K): {outside:?} > {bound:?}"
	);
}

/// `lstsq_from_svd` on a scratch of exactly the queried size
#[allow(clippy::too_many_arguments)]
fn call_lfs(
	x: MatMut<'_, Scalar>,
	s: &[Real],
	u: MatRef<'_, Scalar>,
	v: MatRef<'_, Scalar>,
	rhs: MatRef<'_, Scalar>,
	abs_tol: Option<f64>,
	rel_tol: Option<f64>,
	par: Par<'_>,
) -> usize {
	let (m, n) = (u.nrows(), v.nrows());
	let sd = diag_of(s);
	let mut mem = MemBuffer::new(lstsq_from_svd_scratch::<Scalar>(
		m,
		n,
		rhs.ncols(),
		par.shape(),
	));
	lstsq_from_svd(
		x,
		sd.as_ref(),
		u,
		v,
		rhs,
		par,
		MemStack::new(&mut mem),
		params(abs_tol, rel_tol),
	)
	.rank
}

/// `svd_lstsq` on a scratch of exactly the queried size
fn call_svd_lstsq(
	a: MatRef<'_, Scalar>,
	x: MatMut<'_, Scalar>,
	rhs: MatRef<'_, Scalar>,
	abs_tol: Option<f64>,
	rel_tol: Option<f64>,
	par: Par<'_>,
) -> Result<(usize, Vec<Real>), SvdError> {
	let (m, n) = a.shape();
	let mut s = Diag::<Scalar>::zeros(m.min(n));
	let mut mem = MemBuffer::new(svd_lstsq_scratch::<Scalar>(
		m,
		n,
		rhs.ncols(),
		par.shape(),
		Default::default(),
	));
	let info = svd_lstsq(
		a,
		x,
		s.as_mut(),
		rhs,
		par,
		MemStack::new(&mut mem),
		params(abs_tol, rel_tol),
		Default::default(),
	)?;
	Ok((info.rank, reals(&s)))
}

fn nan_mat(m: usize, n: usize) -> Mat<Scalar> {
	Mat::full(m, n, cx(NAN, NAN))
}

fn is_all_zero(x: MatRef<'_, Scalar>) -> bool {
	(0..x.ncols())
		.all(|j| (0..x.nrows()).all(|i| x[(i, j)] == zero::<Scalar>()))
}

fn has_nan(x: MatRef<'_, Scalar>) -> bool {
	(0..x.ncols()).any(|j| (0..x.nrows()).any(|i| !x[(i, j)].is_finite()))
}

fn all_finite(x: MatRef<'_, Scalar>) -> bool {
	!has_nan(x)
}

fn identity(k: usize) -> Mat<Scalar> {
	Mat::identity(k, k)
}

// U1
#[test]
fn full_rank_tall() {
	for (m, n, nrhs) in [(7, 4, 3), (33, 8, 2), (5, 1, 1)] {
		let k = m.min(n);
		let sigma: Vec<Real> = (0..k)
			.map(|j| 1.0 - 0.9 * j as Real / k.max(2) as Real)
			.collect();
		let f = fixture(m, n, &sigma, 1);
		let b = rand_mat(m, nrhs, 2);
		let mut x = nan_mat(n, nrhs);
		let (rank, s) = call_svd_lstsq(
			f.a.as_ref(),
			x.as_mut(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		)
		.unwrap();
		assert_eq!(rank, k);
		for j in 0..k {
			assert!((s[j] - sigma[j]).abs() <= tol(m, n));
		}
		check_solution(&f, x.as_ref(), b.as_ref(), &prefix(k, k));
		// the normal equations A^H A X = A^H B
		let ata = f.a.as_ref().adjoint() * f.a.as_ref();
		let atb = f.a.as_ref().adjoint() * b.as_ref();
		let xn = ata
			.as_ref()
			.partial_piv_lu(Par::Seq)
			.solve(atb.as_ref(), Par::Seq);
		let err = nrm((x.as_ref() - xn.as_ref()).as_ref());
		assert!(err <= tol(m, n) * 100.0 * nrm(x.as_ref()), "{err:?}");
	}
}

// U2
#[test]
fn full_rank_wide() {
	for (m, n, nrhs) in [(4, 7, 3), (8, 33, 2), (1, 5, 1)] {
		let k = m.min(n);
		let sigma: Vec<Real> = (0..k)
			.map(|j| 1.0 - 0.9 * j as Real / k.max(2) as Real)
			.collect();
		let f = fixture(m, n, &sigma, 3);
		let b = rand_mat(m, nrhs, 4);
		let mut x = nan_mat(n, nrhs);
		let (rank, _) = call_svd_lstsq(
			f.a.as_ref(),
			x.as_mut(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		)
		.unwrap();
		assert_eq!(rank, k);
		// underdetermined and consistent: A X = B
		let r = f.a.as_ref() * x.as_ref() - b.as_ref();
		assert!(
			nrm(r.as_ref()) <= tol(m, n) * 10.0 * nrm(b.as_ref()),
			"|AX - B| = {:?}",
			nrm(r.as_ref())
		);
		check_solution(&f, x.as_ref(), b.as_ref(), &prefix(k, k));
		// X is orthogonal to the null space V2 of A
		let v2 = Mat::from_fn(n, n - k, |i, j| f.vf[(i, k + j)]);
		let leak = nrm((v2.as_ref().adjoint() * x.as_ref()).as_ref());
		assert!(leak <= tol(m, n) * 10.0 * nrm(x.as_ref()), "{leak:?}");
	}
}

// U3
#[test]
fn rank_deficient_default_rank_two() {
	let sigma: [Real; 4] = [1.0, 1e-3, 1e-20, 0.0];
	for (m, n) in [(9, 4), (4, 9), (33, 4), (4, 33)] {
		let f = fixture(m, n, &sigma, 5);
		let b = rand_mat(m, 2, 6);
		let mut x = nan_mat(n, 2);
		let (rank, s) = call_svd_lstsq(
			f.a.as_ref(),
			x.as_mut(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		)
		.unwrap();
		assert_eq!(rank, 2, "{m}x{n}");
		assert!(s.windows(2).all(|w| w[0] >= w[1]));
		check_solution(&f, x.as_ref(), b.as_ref(), &prefix(4, 2));
	}
}

// U4: agreement with the pseudoinverse, kept count included
#[test]
fn agrees_with_pseudoinverse() {
	let sigma: Vec<Real> = (0..6).map(|j| (0.1 as Real).powi(j)).collect();
	let pairs: [(Option<f64>, Option<f64>); 7] = [
		(None, None),
		(Some(5e-3), None),
		(None, Some(2e-3)),
		(Some(5e-2), Some(1e-4)),
		(Some(0.0), Some(0.0)),
		(Some(0.5), Some(5e-5)),
		(None, Some(0.5)),
	];
	for (m, n) in [(9, 6), (6, 9), (6, 6)] {
		let f = fixture(m, n, &sigma, 7);
		let b = rand_mat(m, 3, 8);
		for (abs_tol, rel_tol) in pairs {
			let mut x = nan_mat(n, 3);
			let rank = call_lfs(
				x.as_mut(),
				&f.s,
				f.u.as_ref(),
				f.v.as_ref(),
				b.as_ref(),
				abs_tol,
				rel_tol,
				Par::Seq,
			);
			let abs = abs_tol.unwrap_or(0.0) as Real;
			let rel =
				rel_tol.map(|r| r as Real).unwrap_or(EPS * m.max(n) as Real);
			let t = abs.max(rel * f.s[0]);
			let expected_rank = f.s.iter().filter(|&&s| s > t).count();
			assert_eq!(rank, expected_rank, "{m}x{n} {abs_tol:?} {rel_tol:?}");

			let sd = diag_of(&f.s);
			let mut pinv = Mat::<Scalar>::zeros(n, m);
			let mut mem = MemBuffer::new(pseudoinverse_from_svd_scratch::<
				Scalar,
			>(m, n, Par::Seq.shape()));
			pseudoinverse_from_svd_with_tolerance(
				pinv.as_mut(),
				sd.as_ref(),
				f.u.as_ref(),
				f.v.as_ref(),
				abs,
				rel,
				Par::Seq,
				MemStack::new(&mut mem),
			);
			let xp = pinv.as_ref() * b.as_ref();
			let cond = f.s[0] / f.s[expected_rank.max(1) - 1];
			let err = nrm((x.as_ref() - xp.as_ref()).as_ref());
			assert!(
				err <= tol(m, n) * cond * nrm(xp.as_ref()),
				"{m}x{n} {abs_tol:?} {rel_tol:?}: {err:?}"
			);

			// the same bound is too weak in single precision for a kept
			// condition number near 1e5 (30 * 9 * 2^-23 * 1e5 is above 1, so
			// X = 0 passes it). the coefficients of X in the kept right vectors
			// are checked on their own scale, with no conditioning factor:
			// V_K^H X = Sigma_K^-1 U_K^H B, and X has no component outside V_K
			let kept: Vec<usize> = (0..expected_rank).collect();
			let uk = Mat::from_fn(m, kept.len(), |i, c| f.u[(i, kept[c])]);
			let vk = Mat::from_fn(n, kept.len(), |i, c| f.v[(i, kept[c])]);
			let coeff = Mat::from_fn(kept.len(), 3, |c, j| {
				let mut w = zero::<Scalar>();
				for r in 0..m {
					w += conj(&uk[(r, c)]) * b[(r, j)];
				}
				w / Scalar::from(f.s[c])
			});
			let cn = nrm(coeff.as_ref());
			let got = vk.as_ref().adjoint() * x.as_ref();
			let e1 = nrm((got.as_ref() - coeff.as_ref()).as_ref());
			let outside =
				nrm((x.as_ref() - vk.as_ref() * got.as_ref()).as_ref());
			assert!(
				e1 <= tol(m, n) * cn && outside <= tol(m, n) * cn,
				"{m}x{n} {abs_tol:?} {rel_tol:?}: coefficients {e1:?}, \
				 outside {outside:?}, scale {cn:?}"
			);
		}
	}
}

// U5: a value exactly at the threshold is dropped
#[test]
fn value_at_threshold_is_dropped() {
	let b = Mat::from_fn(3, 1, |i, _| Scalar::from((i + 1) as Real));
	let run = |s: [Real; 3], abs_tol: f64, rel_tol: f64| {
		let mut x = nan_mat(3, 1);
		let rank = call_lfs(
			x.as_mut(),
			&s,
			identity(3).as_ref(),
			identity(3).as_ref(),
			b.as_ref(),
			Some(abs_tol),
			Some(rel_tol),
			Par::Seq,
		);
		(rank, x)
	};
	let (rank, x) = run([1.0, 0.5, 0.25], 0.5, 0.0);
	assert_eq!(rank, 1);
	assert_eq!(x[(0, 0)], cx(1.0, 0.0));
	assert_eq!(x[(1, 0)], zero());
	assert_eq!(x[(2, 0)], zero());
	let (rank, x) = run([1.0, 0.5 * (1.0 + EPS), 0.25], 0.5, 0.0);
	assert_eq!(rank, 2);
	assert!(x[(1, 0)] != zero::<Scalar>());
	// the relative term: sigma_max * rel_tol = 0.5 exactly
	let (rank, _) = run([1.0, 0.5, 0.25], 0.0, 0.5);
	assert_eq!(rank, 1);
	let (rank, _) = run([1.0, 0.5 * (1.0 + EPS), 0.25], 0.0, 0.5);
	assert_eq!(rank, 2);
	// a zero singular value is dropped even at zero tolerance
	let (rank, x) = run([1.0, 0.5, 0.0], 0.0, 0.0);
	assert_eq!(rank, 2);
	assert!(all_finite(x.as_ref()));
}

// U6: rel_tol is relative to sigma_max, not to the previous value
#[test]
fn rel_tol_is_relative_to_the_largest() {
	let s: Vec<Real> = (0..10).map(|j| (0.9 as Real).powi(j)).collect();
	let b = rand_mat(10, 2, 9);
	for scale in [1.0, 1e3, 1e-3] {
		let scaled: Vec<Real> = s.iter().map(|v| v * scale).collect();
		let mut x = nan_mat(10, 2);
		let rank = call_lfs(
			x.as_mut(),
			&scaled,
			identity(10).as_ref(),
			identity(10).as_ref(),
			b.as_ref(),
			None,
			Some(0.5),
			Par::Seq,
		);
		// 0.9^6 = 0.531 > 0.5 > 0.9^7 = 0.478
		assert_eq!(rank, 7, "scale {scale}");
	}
}

// U7
#[test]
fn empty_and_degenerate() {
	// A = 0
	let a = Mat::<Scalar>::zeros(3, 2);
	let b = rand_mat(3, 2, 10);
	let mut x = nan_mat(2, 2);
	let (rank, s) = call_svd_lstsq(
		a.as_ref(),
		x.as_mut(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!(rank, 0);
	assert!(s.iter().all(|&v| v == 0.0));
	assert!(is_all_zero(x.as_ref()));

	// m = 0, n = 3: X is 3 x nrhs zeros
	let a = Mat::<Scalar>::zeros(0, 3);
	let b = Mat::<Scalar>::zeros(0, 2);
	let mut x = nan_mat(3, 2);
	let (rank, s) = call_svd_lstsq(
		a.as_ref(),
		x.as_mut(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!((rank, s.len()), (0, 0));
	assert!(is_all_zero(x.as_ref()));
	let mut x = nan_mat(3, 2);
	let rank = call_lfs(
		x.as_mut(),
		&[],
		Mat::zeros(0, 0).as_ref(),
		Mat::zeros(3, 0).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 0);
	assert!(is_all_zero(x.as_ref()));

	// n = 0: nothing to write
	let a = Mat::<Scalar>::zeros(3, 0);
	let b = rand_mat(3, 2, 11);
	let mut x = Mat::<Scalar>::zeros(0, 2);
	let (rank, _) = call_svd_lstsq(
		a.as_ref(),
		x.as_mut(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!(rank, 0);

	// nrhs = 0: the rank is reported and the sentinel around x survives
	let f = fixture(5, 2, &[2.0, 1.0], 12);
	let b = Mat::<Scalar>::zeros(5, 0);
	let sentinel = cx(7.0, -3.0);
	let mut parent = Mat::full(2, 3, sentinel);
	let (rank, s) = call_svd_lstsq(
		f.a.as_ref(),
		parent.as_mut().get_mut(.., 1..1),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!(rank, 2);
	assert_eq!(s.len(), 2);
	assert!(
		(0..3).all(|j| (0..2).all(|i| parent[(i, j)] == sentinel)),
		"x was touched"
	);
	let mut parent = Mat::full(2, 3, sentinel);
	let rank = call_lfs(
		parent.as_mut().get_mut(.., 2..2),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 2);
	assert!((0..3).all(|j| (0..2).all(|i| parent[(i, j)] == sentinel)));

	// 1 x 1
	let cases: [(Real, usize); 2] = [(3.0, 1), (0.0, 0)];
	for (a, expected_rank) in cases {
		let a = Mat::from_fn(1, 1, |_, _| Scalar::from(a));
		let b = Mat::from_fn(1, 1, |_, _| cx(6.0, 0.0));
		let mut x = nan_mat(1, 1);
		let (rank, _) = call_svd_lstsq(
			a.as_ref(),
			x.as_mut(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		)
		.unwrap();
		assert_eq!(rank, expected_rank);
		let expected: Real = if expected_rank == 1 { 2.0 } else { 0.0 };
		assert!((x[(0, 0)] - Scalar::from(expected)).abs() <= 4.0 * EPS);
	}
}

// U8: non-finite values in `lstsq_from_svd`
#[test]
fn non_finite_values() {
	let b = rand_mat(4, 2, 13);
	let id = identity(4);
	let run = |s: [Real; 4], abs_tol: Option<f64>, rel_tol: Option<f64>| {
		let mut x = nan_mat(4, 2);
		let rank = call_lfs(
			x.as_mut(),
			&s,
			id.as_ref(),
			id.as_ref(),
			b.as_ref(),
			abs_tol,
			rel_tol,
			Par::Seq,
		);
		(rank, x)
	};
	// a NaN sigma, also in the middle, is kept and propagates
	let (rank, x) = run([2.0, NAN, 1.0, 0.5], None, None);
	assert_eq!(rank, 4);
	assert!(has_nan(x.as_ref()));
	let (rank, x) = run([NAN, 1.0, 1.0, 1.0], Some(0.5), None);
	assert_eq!(rank, 4);
	assert!(has_nan(x.as_ref()));
	// sigma_max = inf does not drop the finite values
	let (rank, x) = run([INF, 1.0, 0.5, 0.0], None, None);
	assert_eq!(rank, 3);
	assert!(all_finite(x.as_ref()));
	// a negative or NaN abs_tol counts as 0
	for abs_tol in [f64::NAN, -1.0, -f64::INFINITY] {
		let (rank, x) = run([1.0, 1e-3, 1e-9, 0.0], Some(abs_tol), Some(0.0));
		assert_eq!(rank, 3, "abs_tol {abs_tol}");
		assert!(all_finite(x.as_ref()));
	}
	// a negative or NaN rel_tol makes the relative term 0: tol = abs_tol
	for rel_tol in [f64::NAN, -1.0] {
		let (rank, _) = run([1.0, 0.5, 0.25, 0.0], Some(0.4), Some(rel_tol));
		assert_eq!(rank, 2, "rel_tol {rel_tol}");
	}
	// an explicit infinite tolerance drops every finite value and writes 0
	for (abs_tol, rel_tol) in
		[(Some(f64::INFINITY), None), (None, Some(f64::INFINITY))]
	{
		let (rank, x) = run([1.0, 0.5, 0.25, 0.1], abs_tol, rel_tol);
		assert_eq!(rank, 0);
		assert!(is_all_zero(x.as_ref()));
	}
	// infinity times a zero sigma_max is not a threshold
	let (rank, x) = run([0.0; 4], None, Some(f64::INFINITY));
	assert_eq!(rank, 0);
	assert!(is_all_zero(x.as_ref()));
	// an infinite relative tolerance does not act through an infinite sigma_max
	let (rank, _) = run([INF, 1.0, 0.5, 0.25], None, Some(f64::INFINITY));
	assert_eq!(rank, 4);
	// a zero sigma is never inverted
	let (rank, x) = run([1.0, 0.0, 0.0, 0.0], None, None);
	assert_eq!(rank, 1);
	assert!(all_finite(x.as_ref()));
	// non-finite rhs propagates
	let mut bad = b.clone();
	bad[(2, 1)] = cx(NAN, 0.0);
	let mut x = nan_mat(4, 2);
	let rank = call_lfs(
		x.as_mut(),
		&[1.0, 0.5, 0.25, 0.125],
		id.as_ref(),
		id.as_ref(),
		bad.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 4);
	assert!(has_nan(x.as_ref()));
}

// U8: a NaN in a dropped column of U or V does not reach X
#[test]
fn non_finite_dropped_columns_do_not_leak() {
	let f = fixture(6, 4, &[2.0, 1.0, 0.5, 1e-30], 14);
	let b = rand_mat(6, 3, 15);
	let mut x = nan_mat(4, 3);
	let reference_rank = call_lfs(
		x.as_mut(),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(reference_rank, 3);
	let mut u = f.u.clone();
	let mut v = f.v.clone();
	for i in 0..6 {
		u[(i, 3)] = cx(NAN, INF);
	}
	for i in 0..4 {
		v[(i, 3)] = cx(INF, NAN);
	}
	let mut y = nan_mat(4, 3);
	let rank = call_lfs(
		y.as_mut(),
		&f.s,
		u.as_ref(),
		v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 3);
	assert!(all_finite(y.as_ref()));
	check_solution(&f, y.as_ref(), b.as_ref(), &prefix(4, 3));
}

// U9: an unsorted `s`: kept values are used wherever they sit
#[test]
fn unsorted_singular_values_use_runs() {
	let s: [Real; 7] = [0.5, 1e-30, 2.0, 1e-30, 4.0, 0.25, 1e-30];
	for (m, n) in [(9, 7), (7, 9)] {
		let f = fixture(m, n, &s, 16);
		let b = rand_mat(m, 3, 17);
		let mut x = nan_mat(n, 3);
		let rank = call_lfs(
			x.as_mut(),
			&f.s,
			f.u.as_ref(),
			f.v.as_ref(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		);
		assert_eq!(rank, 4);
		let keep = [true, false, true, false, true, true, false];
		let expected =
			explicit(f.v.as_ref(), f.u.as_ref(), &f.s, &keep, b.as_ref());
		let err = nrm((x.as_ref() - expected.as_ref()).as_ref());
		assert!(err <= tol(m, n) * 16.0 * nrm(expected.as_ref()), "{err:?}");
	}
	// sigma_max is the maximum over all entries, not s[0]: with s[0] = 1e-3
	// and rel_tol = 1e-2, tol = 1e-2 * 1.0 drops s[0]; reading sigma_max from
	// s[0] would give tol = 1e-5 and keep it
	let s: [Real; 2] = [1e-3, 1.0];
	let f = fixture(3, 2, &s, 18);
	let b = rand_mat(3, 1, 19);
	let mut x = nan_mat(2, 1);
	let rank = call_lfs(
		x.as_mut(),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		Some(1e-2),
		Par::Seq,
	);
	assert_eq!(rank, 1);
	let expected =
		explicit(f.v.as_ref(), f.u.as_ref(), &f.s, &[false, true], b.as_ref());
	let err = nrm((x.as_ref() - expected.as_ref()).as_ref());
	assert!(err <= tol(3, 2) * 16.0 * nrm(expected.as_ref()), "{err:?}");
}

// U10: views, full factors, a reused `x`
#[test]
fn strided_views_full_factors_and_reused_x() {
	let (m, n, nrhs) = (8, 5, 3);
	let f = fixture(m, n, &[3.0, 2.0, 1.0, 0.5, 1e-30], 18);
	let b = rand_mat(m, nrhs, 19);
	let mut reference = nan_mat(n, nrhs);
	let rank = call_lfs(
		reference.as_mut(),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 4);
	let close = |x: MatRef<'_, Scalar>| {
		let err = nrm((x - reference.as_ref()).as_ref());
		assert!(err <= tol(m, n) * 8.0 * nrm(reference.as_ref()), "{err:?}");
	};

	// full factors: the columns past k are never read (poisoned)
	let mut uf = f.uf.clone();
	let mut vf = f.vf.clone();
	for j in 5..m {
		for i in 0..m {
			uf[(i, j)] = cx(NAN, NAN);
		}
	}
	for j in 5..n {
		for i in 0..n {
			vf[(i, j)] = cx(NAN, NAN);
		}
	}
	let mut x = nan_mat(n, nrhs);
	assert_eq!(
		call_lfs(
			x.as_mut(),
			&f.s,
			uf.as_ref(),
			vf.as_ref(),
			b.as_ref(),
			None,
			None,
			Par::Seq
		),
		4
	);
	close(x.as_ref());
	// `s` longer than k
	let mut long = f.s.clone();
	long.push(NAN);
	let mut x = nan_mat(n, nrhs);
	call_lfs(
		x.as_mut(),
		&long,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	close(x.as_ref());

	// transposed (row-major) views of every operand
	let u_rm = Mat::from_fn(5, m, |i, j| f.u[(j, i)]);
	let v_rm = Mat::from_fn(5, n, |i, j| f.v[(j, i)]);
	let b_rm = Mat::from_fn(nrhs, m, |i, j| b[(j, i)]);
	let mut x_rm = nan_mat(nrhs, n);
	call_lfs(
		x_rm.as_mut().transpose_mut(),
		&f.s,
		u_rm.as_ref().transpose(),
		v_rm.as_ref().transpose(),
		b_rm.as_ref().transpose(),
		None,
		None,
		Par::Seq,
	);
	close(x_rm.as_ref().transpose());

	// reversed rows and columns (negative strides)
	let u_rev = Mat::from_fn(m, 5, |i, j| f.u[(m - 1 - i, 4 - j)]);
	let v_rev = Mat::from_fn(n, 5, |i, j| f.v[(n - 1 - i, 4 - j)]);
	let b_rev = Mat::from_fn(m, nrhs, |i, j| b[(m - 1 - i, nrhs - 1 - j)]);
	let mut x_rev = nan_mat(n, nrhs);
	let rank = call_lfs(
		x_rev.as_mut().reverse_rows_mut().reverse_cols_mut(),
		&f.s,
		u_rev.as_ref().reverse_rows().reverse_cols(),
		v_rev.as_ref().reverse_rows().reverse_cols(),
		b_rev.as_ref().reverse_rows().reverse_cols(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 4);
	close(x_rev.as_ref().reverse_rows().reverse_cols());

	// a sub-block view of a larger NaN parent: only the block is written
	let mut parent = nan_mat(n + 2, nrhs + 2);
	call_lfs(
		parent.as_mut().submatrix_mut(1, 1, n, nrhs),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	close(parent.as_ref().submatrix(1, 1, n, nrhs));
	for j in 0..nrhs + 2 {
		for i in 0..n + 2 {
			let inside = (1..=n).contains(&i) && (1..=nrhs).contains(&j);
			assert!(inside || has_nan(parent.as_ref().submatrix(i, j, 1, 1)));
		}
	}

	// svd_lstsq with a strided `a`, `rhs` and `x`
	let a_rm = Mat::from_fn(n, m, |i, j| f.a[(j, i)]);
	let mut x = nan_mat(n, nrhs);
	let (rank, _) = call_svd_lstsq(
		a_rm.as_ref().transpose(),
		x.as_mut(),
		b_rm.as_ref().transpose(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!(rank, 4);
	close(x.as_ref());
}

// U11
#[cfg(feature = "threadteam")]
#[test]
fn team_agrees_with_sequential() {
	let (m, n, nrhs) = (70, 50, 20);
	let k = n;
	let sigma: Vec<Real> = (0..k).map(|j| 1.0 / (1.0 + j as Real)).collect();
	let f = fixture(m, n, &sigma, 20);
	let b = rand_mat(m, nrhs, 21);
	let mut seq = nan_mat(n, nrhs);
	let (rank_seq, _) = call_svd_lstsq(
		f.a.as_ref(),
		seq.as_mut(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	let mut seq_f = nan_mat(n, nrhs);
	let rank_f = call_lfs(
		seq_f.as_mut(),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!((rank_seq, rank_f), (k, k));
	for threads in [2, 4] {
		crate::team::with_team(threads, |mut par| {
			let mut x = nan_mat(n, nrhs);
			let (rank, _) = call_svd_lstsq(
				f.a.as_ref(),
				x.as_mut(),
				b.as_ref(),
				None,
				None,
				par.reborrow(),
			)
			.unwrap();
			assert_eq!(rank, k);
			let cond = 1.0 / sigma[k - 1];
			let err = nrm((x.as_ref() - seq.as_ref()).as_ref());
			assert!(err <= tol(m, n) * cond * nrm(seq.as_ref()), "{err:?}");
			let mut y = nan_mat(n, nrhs);
			let rank = call_lfs(
				y.as_mut(),
				&f.s,
				f.u.as_ref(),
				f.v.as_ref(),
				b.as_ref(),
				None,
				None,
				par.reborrow(),
			);
			assert_eq!(rank, k);
			let err = nrm((y.as_ref() - seq_f.as_ref()).as_ref());
			assert!(err <= tol(m, n) * cond * nrm(seq_f.as_ref()), "{err:?}");
		});
	}
}

// U12
#[test]
fn svd_lstsq_agrees_with_svd_then_lstsq_from_svd() {
	for (m, n) in [(9, 5), (5, 9), (6, 6), (1, 4), (4, 1)] {
		let k = m.min(n);
		let a = rand_mat(m, n, 22);
		let b = rand_mat(m, 2, 23);
		let mut x = nan_mat(n, 2);
		let (rank, s) = call_svd_lstsq(
			a.as_ref(),
			x.as_mut(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		)
		.unwrap();
		assert!(s.windows(2).all(|w| w[0] >= w[1]), "{s:?}");

		let mut sd = Diag::<Scalar>::zeros(k);
		let mut u = Mat::<Scalar>::zeros(m, k);
		let mut v = Mat::<Scalar>::zeros(n, k);
		let mut mem = MemBuffer::new(svd_scratch::<Scalar>(
			m,
			n,
			ComputeSvdVectors::Thin,
			ComputeSvdVectors::Thin,
			Par::Seq.shape(),
			Default::default(),
		));
		svd(
			a.as_ref(),
			sd.as_mut(),
			Some(u.as_mut()),
			Some(v.as_mut()),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		assert_eq!(reals(&sd), s);
		let mut y = nan_mat(n, 2);
		let rank2 = call_lfs(
			y.as_mut(),
			&s,
			u.as_ref(),
			v.as_ref(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		);
		assert_eq!(rank, rank2);
		let cond = s[0] / s[k - 1];
		let err = nrm((x.as_ref() - y.as_ref()).as_ref());
		assert!(
			err <= tol(m, n) * cond * nrm(y.as_ref()),
			"{m}x{n}: {err:?}"
		);
	}
	// a non-finite `a` is the svd's error
	for bad in [cx(NAN, 0.0), cx(INF, 0.0)] {
		let mut a = rand_mat(4, 3, 24);
		a[(1, 1)] = bad;
		let b = rand_mat(4, 1, 25);
		let mut x = nan_mat(3, 1);
		assert_eq!(
			call_svd_lstsq(
				a.as_ref(),
				x.as_mut(),
				b.as_ref(),
				None,
				None,
				Par::Seq
			)
			.unwrap_err(),
			SvdError::NoConvergence
		);
	}
}

// U13: every call above already runs on a buffer of exactly the queried size;
// here the shapes at the edges, with the query itself pinned
#[test]
fn exact_scratch() {
	for (m, n, nrhs) in [
		(9, 4, 3),
		(4, 9, 3),
		(5, 5, 2),
		(0, 3, 2),
		(3, 0, 2),
		(5, 3, 0),
	] {
		let k = m.min(n);
		// svd_lstsq_scratch is U and V plus the larger of svd's query and the
		// solve's
		assert_eq!(
			svd_lstsq_scratch::<Scalar>(
				m,
				n,
				nrhs,
				ParShape::Seq,
				Default::default()
			),
			StackReq::all_of(&[
				temp_mat_scratch::<Scalar>(m, k),
				temp_mat_scratch::<Scalar>(n, k),
				StackReq::any_of(&[
					svd_scratch::<Scalar>(
						m,
						n,
						ComputeSvdVectors::Thin,
						ComputeSvdVectors::Thin,
						ParShape::Seq,
						Default::default()
					),
					lstsq_from_svd_scratch::<Scalar>(m, n, nrhs, ParShape::Seq),
				]),
			]),
			"svd_lstsq_scratch({m}, {n}, {nrhs})"
		);
		let req = lstsq_from_svd_scratch::<Scalar>(m, n, nrhs, ParShape::Seq);
		assert_eq!(
			req,
			if k == 0 || nrhs == 0 {
				StackReq::EMPTY
			} else {
				StackReq::all_of(&[
					temp_mat_scratch::<Scalar>(k, nrhs),
					temp_mat_scratch::<Scalar>(m, 1),
				])
			},
			"lstsq_from_svd_scratch({m}, {n}, {nrhs}) must hold W and one \
			 rescaled column of B, or nothing when the solve returns early"
		);
		let sigma: Vec<Real> =
			(0..k).map(|j| 1.0 / (1.0 + j as Real)).collect();
		let f = fixture(m, n, &sigma, 26);
		let b = rand_mat(m, nrhs, 27);
		let mut x = nan_mat(n, nrhs);
		let rank = call_lfs(
			x.as_mut(),
			&f.s,
			f.u.as_ref(),
			f.v.as_ref(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		);
		assert_eq!(rank, k);
		let mut x = nan_mat(n, nrhs);
		let (rank, _) = call_svd_lstsq(
			f.a.as_ref(),
			x.as_mut(),
			b.as_ref(),
			None,
			None,
			Par::Seq,
		)
		.unwrap();
		assert_eq!(rank, k);
		if nrhs > 0 && k > 0 {
			check_solution(&f, x.as_ref(), b.as_ref(), &prefix(k, k));
		}
	}
}

// a subnormal singular value: 1 / sigma overflows, w / sigma does not
#[test]
fn subnormal_singular_value_is_divided_not_inverted() {
	let tiny = Real::MIN_POSITIVE / 16.0;
	let one_by_one = |v: Real| Mat::from_fn(1, 1, |_, _| Scalar::from(v));
	// svd_lstsq: A = B = [tiny], x = 1
	let a = one_by_one(tiny);
	let b = one_by_one(tiny);
	let mut x = nan_mat(1, 1);
	let (rank, _) = call_svd_lstsq(
		a.as_ref(),
		x.as_mut(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!(rank, 1);
	assert!(
		(x[(0, 0)] - cx(1.0, 0.0)).abs() <= 8.0 * EPS,
		"{:?}",
		x[(0, 0)]
	);
	// lstsq_from_svd: U = V = [1], s = B = [tiny], x = 1
	let mut x = nan_mat(1, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[tiny],
		identity(1).as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	assert!(
		(x[(0, 0)] - cx(1.0, 0.0)).abs() <= 8.0 * EPS,
		"{:?}",
		x[(0, 0)]
	);
	// several right-hand sides and a larger factor: x_j = b_j / tiny
	let b = Mat::from_fn(1, 3, |_, j| Scalar::from(tiny * (j + 1) as Real));
	let mut x = nan_mat(1, 3);
	call_lfs(
		x.as_mut(),
		&[tiny],
		identity(1).as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	for j in 0..3 {
		assert!(
			(x[(0, j)] - Scalar::from((j + 1) as Real)).abs()
				<= 8.0 * EPS * 3.0
		);
	}
}

// a large rhs: |rhs| = MAX / (2 sqrt(m)) with m = 4 gives a finite x
#[test]
fn rhs_at_half_the_documented_bound_is_finite() {
	let m = 4;
	let big = Real::MAX / (2.0 * (m as Real).sqrt());
	let a = Mat::from_fn(m, 1, |_, _| cx(1.0, 0.0));
	let b = Mat::from_fn(m, 1, |_, _| Scalar::from(big));
	// A x = b with A = ones: x = mean(b) = big
	let mut x = nan_mat(1, 1);
	let (rank, _) = call_svd_lstsq(
		a.as_ref(),
		x.as_mut(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!(rank, 1);
	assert!(all_finite(x.as_ref()));
	assert!((x[(0, 0)] - Scalar::from(big)).abs() <= 8.0 * EPS * big);
	let f = fixture(m, 1, &[2.0], 40);
	let mut x = nan_mat(1, 1);
	call_lfs(
		x.as_mut(),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert!(all_finite(x.as_ref()));
}

// quotients near the top of the range with rows of different exponents:
// U = V = I, s = [4 MIN_POSITIVE, 2 MIN_POSITIVE], B = [1; 1] gives
// x = [1/s_0; 1/s_1] (2^1020 and 2^1021 for f64)
#[test]
fn quotients_near_max_keep_their_relative_scale() {
	let s = [4.0 * Real::MIN_POSITIVE, 2.0 * Real::MIN_POSITIVE];
	let b = Mat::from_fn(2, 1, |_, _| cx(1.0, 0.0));
	let mut x = nan_mat(2, 1);
	let rank = call_lfs(
		x.as_mut(),
		&s,
		identity(2).as_ref(),
		identity(2).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 2);
	for i in 0..2 {
		let expected = 1.0 / s[i];
		assert!(expected.is_finite());
		assert!(
			(x[(i, 0)] - Scalar::from(expected)).abs() <= 8.0 * EPS * expected,
			"x[{i}] = {:?}",
			x[(i, 0)]
		);
	}
}

// an f64 rel_tol below the real type's range keeps its exponent until after
// the product. s = [2^100, 2^-52], rel_tol = 2^-151: the threshold 2^-51 is
// representable in f32 too, so the rank is 1 (narrowing rel_tol to f32 first
// would round it to zero and keep both)
#[test]
fn rel_tol_below_the_real_range_keeps_its_exponent() {
	let two: Real = 2.0;
	let s = [two.powi(100), two.powi(-52)];
	let b = Mat::from_fn(2, 1, |_, _| cx(1.0, 0.0));
	let mut x = nan_mat(2, 1);
	let rank = call_lfs(
		x.as_mut(),
		&s,
		identity(2).as_ref(),
		identity(2).as_ref(),
		b.as_ref(),
		None,
		Some(2f64.powi(-151)),
		Par::Seq,
	);
	assert_eq!(rank, 1);
	// and the boundary stays strict: rel_tol = 2^-152 puts the threshold at
	// exactly s[1] = 2^-52, which is dropped
	let mut x = nan_mat(2, 1);
	let rank = call_lfs(
		x.as_mut(),
		&s,
		identity(2).as_ref(),
		identity(2).as_ref(),
		b.as_ref(),
		None,
		Some(2f64.powi(-152)),
		Par::Seq,
	);
	assert_eq!(rank, 1);
	// one exponent lower the threshold is 2^-53 < s[1]: both kept
	let mut x = nan_mat(2, 1);
	let rank = call_lfs(
		x.as_mut(),
		&s,
		identity(2).as_ref(),
		identity(2).as_ref(),
		b.as_ref(),
		None,
		Some(2f64.powi(-153)),
		Par::Seq,
	);
	assert_eq!(rank, 2);
}

/// `2^e` in `Real`, for `e` inside its normal range
fn pow2(e: i32) -> Real {
	let two: Real = 2.0;
	two.powi(e)
}

// right-hand sides are independent: identity factors, s = [1],
// B = [2^(MAX_EXP - 1), 2^-100] gives X = B exactly (a scale shared across the
// columns would flush the second to zero)
#[test]
fn a_large_rhs_does_not_erase_an_independent_small_one() {
	let (big, small) = (pow2(Real::MAX_EXP - 1), pow2(-100));
	let b = Mat::from_fn(1, 2, |_, j| {
		Scalar::from(if j == 0 { big } else { small })
	});
	let mut x = nan_mat(1, 2);
	let rank = call_lfs(
		x.as_mut(),
		&[1.0],
		identity(1).as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	assert_eq!(x[(0, 0)], Scalar::from(big));
	assert_eq!(x[(0, 1)], Scalar::from(small));
}

// independent quotients: s = [2^-a], B = [2^(MAX_EXP - 1 - a), 2^(t - a)], so
// the two solutions 2^(MAX_EXP - 1) and 2^t are both finite and exact (f64:
// a = 900, t = -100; f32: a = 100, t = -20)
#[test]
fn a_large_quotient_does_not_erase_an_independent_small_one() {
	let (a, t) = if Real::MAX_EXP == 1024 {
		(900, -100)
	} else {
		(100, -20)
	};
	let b = Mat::from_fn(1, 2, |_, j| {
		Scalar::from(if j == 0 {
			pow2(Real::MAX_EXP - 1 - a)
		} else {
			pow2(t - a)
		})
	});
	let mut x = nan_mat(1, 2);
	let rank = call_lfs(
		x.as_mut(),
		&[pow2(-a)],
		identity(1).as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	assert_eq!(x[(0, 0)], Scalar::from(pow2(Real::MAX_EXP - 1)));
	assert_eq!(x[(0, 1)], Scalar::from(pow2(t)));
}

// a large entry of B in the residual does not disturb the solution: U = [0; 1],
// s = [1], V = [1], B = [2^(MAX_EXP - 1); 2^-100] gives x = 2^-100 exactly
#[test]
fn a_large_residual_does_not_erase_the_solution() {
	let u = Mat::from_fn(2, 1, |i, _| cx(if i == 0 { 0.0 } else { 1.0 }, 0.0));
	let b = Mat::from_fn(2, 1, |i, _| {
		Scalar::from(if i == 0 {
			pow2(Real::MAX_EXP - 1)
		} else {
			pow2(-100)
		})
	});
	let mut x = nan_mat(1, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[1.0],
		u.as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	assert_eq!(x[(0, 0)], Scalar::from(pow2(-100)));
}

// s = [smallest subnormal], rel_tol = 1: the threshold is s[0] itself, so the
// strict cut-off drops it (rank 0, X = 0); `rel_tol * sigma_max` must not round
// to zero before its exponent is applied
#[test]
fn rel_tol_one_on_the_smallest_subnormal_drops_it() {
	let smallest = Real::MIN_POSITIVE * EPS;
	let b = Mat::from_fn(1, 1, |_, _| cx(1.0, 0.0));
	let mut x = nan_mat(1, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[smallest],
		identity(1).as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		Some(1.0),
		Par::Seq,
	);
	assert_eq!(rank, 0);
	assert!(is_all_zero(x.as_ref()));
	// and just below 1 it is kept
	let mut x = nan_mat(1, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[smallest],
		identity(1).as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		Some(0.5),
		Par::Seq,
	);
	assert_eq!(rank, 1);
}

// the native rounding of the threshold (see `SvdLstsqParams`): `rel_tol`'s
// mantissa is rounded to the real type before it multiplies sigma_max's. s =
// [1.5, 0.75 + 2^-24], rel_tol = 0.5 + 3 2^-27: for f32 the mantissa rounds to
// 1, the threshold is 0.75 and s[1] is kept (the correctly rounded exact
// product would be 0.75 + 2^-24 and drop it); for f64 the product is exact,
// below s[1], and s[1] is kept too. rank 2 for every dtype
#[test]
fn rel_tol_mantissa_is_rounded_to_the_real_type_first() {
	let s = [1.5, 0.75 + pow2(-24)];
	let b = Mat::from_fn(2, 1, |_, _| cx(1.0, 0.0));
	let mut x = nan_mat(2, 1);
	let rank = call_lfs(
		x.as_mut(),
		&s,
		identity(2).as_ref(),
		identity(2).as_ref(),
		b.as_ref(),
		None,
		Some(0.5 + 3.0 * 2f64.powi(-27)),
		Par::Seq,
	);
	assert_eq!(rank, 2);
	assert!(all_finite(x.as_ref()));
}

// a quotient above MAX with a representable solution (review of #353): U = [1],
// s = [1/2], V = [1/2; 1/2; 1/2; 1/2] (thin factors of A = [1/4, 1/4, 1/4,
// 1/4]), B = [3/4 MAX]: W / sigma = 3/2 MAX overflows, every entry of X is 3/4
// MAX. and the projection overflow: A = [a; a] with a = MAX / 16, B = [3/4 MAX;
// 3/4 MAX]: U^H B = 3/4 MAX sqrt 2 overflows unscaled, x = 12
#[test]
fn quotient_above_max_with_a_representable_solution_is_finite() {
	let big = 0.75 * Real::MAX;
	let v = Mat::from_fn(4, 1, |_, _| cx(0.5, 0.0));
	let b = Mat::from_fn(1, 1, |_, _| Scalar::from(big));
	let mut x = nan_mat(4, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[0.5],
		identity(1).as_ref(),
		v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	for i in 0..4 {
		assert!(
			(x[(i, 0)] - Scalar::from(big)).abs() <= 8.0 * EPS * big,
			"x[{i}] = {:?}",
			x[(i, 0)]
		);
	}
	let a_val = Real::MAX / 16.0;
	let a = Mat::from_fn(2, 1, |_, _| Scalar::from(a_val));
	let b = Mat::from_fn(2, 1, |_, _| Scalar::from(big));
	let mut x = nan_mat(1, 1);
	let (rank, _) = call_svd_lstsq(
		a.as_ref(),
		x.as_mut(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	)
	.unwrap();
	assert_eq!(rank, 1);
	assert!(
		(x[(0, 0)] - cx(12.0, 0.0)).abs() <= 64.0 * EPS * 12.0,
		"{:?}",
		x[(0, 0)]
	);
}

// a projection that underflows before the division by a tiny sigma would bring
// it back (review of #353): U = 16 x 1 of 1/4, V = [1], s = [4 MIN_POSITIVE] (A
// is a column of MIN_POSITIVE), B = [smallest subnormal; 0; ...]: rank 1 and
// x = b u / sigma = EPS / 16, nonzero
#[test]
fn tiny_projection_is_not_flushed_to_zero() {
	let u = Mat::from_fn(16, 1, |_, _| cx(0.25, 0.0));
	let smallest = Real::MIN_POSITIVE * EPS;
	assert!(smallest > 0.0);
	let b = Mat::from_fn(16, 1, |i, _| {
		Scalar::from(if i == 0 { smallest } else { 0.0 })
	});
	let mut x = nan_mat(1, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[4.0 * Real::MIN_POSITIVE],
		u.as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	let expected = EPS / 16.0;
	assert!(
		(x[(0, 0)] - Scalar::from(expected)).abs() <= 8.0 * EPS * expected,
		"{:?}",
		x[(0, 0)]
	);
}

// a finite complex entry whose `|re| + |im|` overflows must not switch the
// range repair off (review of #353): U = [r; r] (r = 1/sqrt 2), s = [2], V =
// [1], B = [z; z] with z = 3/4 MAX (1 + i) for complex dtypes and 3/4 MAX for
// real ones: U^H B = sqrt 2 z overflows, X = r z is finite
#[test]
fn finite_rhs_near_max_in_both_components_is_repaired() {
	let big = 0.75 * Real::MAX;
	let z = cx(big, big);
	let r = (0.5 as Real).sqrt();
	let u = Mat::from_fn(2, 1, |_, _| Scalar::from(r));
	let b = Mat::from_fn(2, 1, |_, _| z);
	let mut x = nan_mat(1, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[2.0],
		u.as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	let expected = z.mul_real(&r);
	assert!(all_finite(x.as_ref()), "{:?}", x[(0, 0)]);
	assert!(
		(x[(0, 0)] - expected).abs() <= 16.0 * EPS * big,
		"{:?} vs {expected:?}",
		x[(0, 0)]
	);
}

// a quotient just below MAX must not be rounded over it (review of #370): U = V
// = [1], s = [7/8], B = [7/8 MAX]. the fast path overflows (7/8 MAX / 7/8 is
// MAX or rounds to it), the repair shifts B down and divides; multiplying by
// the rounded reciprocal of 7/8 instead rounded up and gave inf. x is B / s,
// rounded once, so exactly what the real division gives
#[test]
fn quotient_just_below_max_is_divided_not_multiplied_by_a_reciprocal() {
	let big: Real = 0.875 * Real::MAX;
	let expected: Real = big / 0.875;
	assert!(expected.is_finite());
	let b = Mat::from_fn(1, 1, |_, _| cx(big, 0.0));
	let mut x = nan_mat(1, 1);
	let rank = call_lfs(
		x.as_mut(),
		&[0.875],
		identity(1).as_ref(),
		identity(1).as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(rank, 1);
	assert_eq!(x[(0, 0)], cx(expected, 0.0));
}

// the real part of `s` is the singular value: an imaginary part is ignored
#[test]
fn imaginary_parts_of_s_are_ignored() {
	let f = fixture(7, 4, &[2.0, 1.0, 0.5, 1e-30], 50);
	let b = rand_mat(7, 2, 51);
	let (m, n) = (7, 4);
	let mut want = nan_mat(n, 2);
	let want_rank = call_lfs(
		want.as_mut(),
		&f.s,
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		None,
		None,
		Par::Seq,
	);
	assert_eq!(want_rank, 3);
	// the same singular values with a large imaginary part (no-op for real
	// types)
	let mut sd = diag_of(&f.s);
	for (i, &s) in f.s.iter().enumerate() {
		sd.column_vector_mut()[i] = cx(s, 100.0 * (i + 1) as Real);
	}
	let mut x = nan_mat(n, 2);
	let mut mem = MemBuffer::new(lstsq_from_svd_scratch::<Scalar>(
		m,
		n,
		2,
		ParShape::Seq,
	));
	let rank = lstsq_from_svd(
		x.as_mut(),
		sd.as_ref(),
		f.u.as_ref(),
		f.v.as_ref(),
		b.as_ref(),
		Par::Seq,
		MemStack::new(&mut mem),
		params(None, None),
	)
	.rank;
	assert_eq!(rank, want_rank);
	let err = nrm((x.as_ref() - want.as_ref()).as_ref());
	assert!(err <= tol(m, n) * nrm(want.as_ref()), "{err:?}");
	// an imaginary part alone is not a singular value: real part 0 is dropped
	let mut sd = diag_of(&[1.0, 0.0]);
	sd.column_vector_mut()[1] = cx(0.0, 5.0);
	let id = identity(2);
	let b = rand_mat(2, 1, 52);
	let mut x = nan_mat(2, 1);
	let mut mem = MemBuffer::new(lstsq_from_svd_scratch::<Scalar>(
		2,
		2,
		1,
		ParShape::Seq,
	));
	let rank = lstsq_from_svd(
		x.as_mut(),
		sd.as_ref(),
		id.as_ref(),
		id.as_ref(),
		b.as_ref(),
		Par::Seq,
		MemStack::new(&mut mem),
		params(None, None),
	)
	.rank;
	assert_eq!(rank, 1);
	assert!(all_finite(x.as_ref()));
}

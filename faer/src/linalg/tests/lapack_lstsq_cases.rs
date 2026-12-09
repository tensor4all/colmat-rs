// DRVLS/QRT16/QRT17 residuals; QRT14 row-space property adapted to literal SVD minimum-norm solutions.
// Adapted LAPACK LIN numerical properties, LAPACK 3.12.0, OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80. Deterministic Rust fixtures replace LATMS/LATMR.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.

use crate::linalg::{
	qr::{col_pivoting as cp, no_pivoting as np},
	solvers::{SolveLstsqCore, Svd},
};
fn normal_ratio(
	a: MatRef<'_, Scalar>,
	x: MatRef<'_, Scalar>,
	b: MatRef<'_, Scalar>,
	inconsistent: bool,
) -> Real {
	if a.nrows() == 0 || a.ncols() == 0 || b.ncols() == 0 {
		return 0.0;
	}
	let scale = max_entry(a);
	if !scale.is_finite()
		|| !max_entry(x).is_finite()
		|| !max_entry(b).is_finite()
	{
		return Real::INFINITY;
	}
	if scale == 0.0 {
		return 0.0;
	}
	let an = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] / scale);
	let bn = Mat::from_fn(b.nrows(), b.ncols(), |i, j| b[(i, j)] / scale);
	let ax = product(an.as_ref(), x);
	let r = Mat::from_fn(b.nrows(), b.ncols(), |i, j| bn[(i, j)] - ax[(i, j)]);
	let rn = max_entry(r.as_ref());
	if !rn.is_finite() {
		return Real::INFINITY;
	}
	if rn == 0.0 {
		return 0.0;
	}
	let rnorm = Mat::from_fn(r.nrows(), r.ncols(), |i, j| r[(i, j)] / rn);
	let ra = product(adjoint(rnorm.as_ref()).as_ref(), an.as_ref());
	let error = norm_one(ra.as_ref()) / norm_one(an.as_ref());
	let alpha = if inconsistent {
		rn
	} else {
		norm_one(bn.as_ref())
	};
	if alpha == 0.0 {
		return if error == 0.0 { 0.0 } else { Real::INFINITY };
	}
	error * (rn / alpha)
		/ lin_eps()
		/ a.nrows().max(a.ncols()).max(b.ncols()).max(1) as Real
}
#[cfg(feature = "rayon")]
#[test]
fn lapack_lstsq_checkers() {
	let a = Mat::from_fn(3, 2, |i, j| if i == j { phase(j) } else { z(0.0) });
	let x = Mat::from_fn(2, 1, |i, _| z((i + 1) as Real));
	let mut b = product(a.as_ref(), x.as_ref());
	b[(2, 0)] = phase(1);
	crate::assert!(
		normal_ratio(a.as_ref(), x.as_ref(), b.as_ref(), true) == 0.0
	);
	let mut wrong = x.clone();
	wrong[(0, 0)] += z(1.0);
	crate::assert!(
		normal_ratio(a.as_ref(), wrong.as_ref(), b.as_ref(), true) > 30.0
	);
}
fn qr_lstsq_case(
	run: &mut Run,
	m: usize,
	n: usize,
	kind: usize,
	layout: usize,
	pivot: bool,
	mut par: Par,
) {
	let q = unitary(m);
	let sigma: Vec<_> = (0..n)
		.map(|i| {
			if kind == 1 {
				Real::EPSILON.sqrt().powf(i as Real / n.max(1) as Real)
			} else {
				1.0 + i as Real / n.max(1) as Real
			}
		})
		.collect();
	let scale = match kind {
		2 => Real::MAX.sqrt() / 16.0,
		3 => Real::MIN_POSITIVE.sqrt() * 16.0,
		_ => 1.0,
	};
	let a = Mat::from_fn(m, n, |i, j| q[(i, j)] * (sigma[j] * scale));
	let want = known_solution(n, 3);
	let mut ap = guarded(m, n, layout);
	let mut xp = guarded(m, 3, layout);
	let mut coeff = Mat::full(4, n, guard());
	let mut p = vec![usize::MAX; n];
	let mut ip = p.clone();
	let np = Spec::new(np::factor::QrParams { ..auto!(Scalar) });
	let cp = Spec::new(cp::factor::ColPivQrParams { ..auto!(Scalar) });
	let mut mem = MemBuffer::new(if pivot {
		cp::factor::qr_in_place_scratch::<usize, Scalar>(m, n, 4, par.shape(), cp)
	} else {
		np::factor::qr_in_place_scratch::<Scalar>(m, n, 4, par.shape(), np)
	});
	let mut sm = MemBuffer::new(if pivot {
		cp::solve::solve_lstsq_in_place_scratch::<usize, Scalar>(
			m, n, 4, 3, par.shape(),
		)
	} else {
		np::solve::solve_lstsq_in_place_scratch::<Scalar>(m, n, 4, 3, par.shape())
	});
	for pass in 0..2 {
		let input = scaled(a.as_ref(), if pass == 0 { 1.0 } else { 0.5 });
		interior_mut(ap.as_mut(), layout).copy_from(&input);
		let ctx = format!(
			"LS m={m} n={n} kind={kind} pivot={pivot} layout={layout} pass={pass} par={par:?}"
		);
		if run.call(&ctx, || {
			if pivot {
				cp::factor::qr_in_place(
					interior_mut(ap.as_mut(), layout),
					coeff.as_mut(),
					&mut p,
					&mut ip,
					par.reborrow(),
					MemStack::new(&mut mem),
					cp,
				);
			} else {
				np::factor::qr_in_place(
					interior_mut(ap.as_mut(), layout),
					coeff.as_mut(),
					par.reborrow(),
					MemStack::new(&mut mem),
					np,
				);
				for i in 0..n {
					p[i] = i;
					ip[i] = i;
				}
			}
			Ok::<_, ()>(())
		}) {
			run.require(&ctx, "invalid permutation", permutation_ok(&p, &ip));
			if permutation_ok(&p, &ip) {
				let before = ap.clone();
				let packed = interior(ap.as_ref(), layout);
				let perm = crate::perm::PermRef::new_checked(&p, &ip, n);
				for conjugate in [false, true] {
					for inconsistent in [false, true] {
						let op = Mat::from_fn(m, n, |i, j| {
							if conjugate {
								conj(&input[(i, j)])
							} else {
								input[(i, j)]
							}
						});
						let mut b = product(op.as_ref(), want.as_ref());
						if inconsistent && m > n {
							for j in 0..3 {
								for i in 0..m {
									b[(i, j)] += (if conjugate {
										conj(&q[(i, n)])
									} else {
										q[(i, n)]
									}) * (scale
										* if pass == 0 { 1.0 } else { 0.5 })
										* (j + 1) as Real;
								}
							}
						}
						interior_mut(xp.as_mut(), layout).copy_from(&b);
						if run.aux(&ctx, || {
							let c =
								if conjugate { Conj::Yes } else { Conj::No };
							if pivot {
								cp::solve::solve_lstsq_in_place_with_conj(
									packed,
									coeff.as_ref(),
									packed.subrows(0, n),
									perm,
									c,
									interior_mut(xp.as_mut(), layout),
									par.reborrow(),
									MemStack::new(&mut sm),
								);
							} else {
								np::solve::solve_lstsq_in_place_with_conj(
									packed,
									coeff.as_ref(),
									packed.subrows(0, n),
									c,
									interior_mut(xp.as_mut(), layout),
									par.reborrow(),
									MemStack::new(&mut sm),
								);
							}
							Ok::<_, ()>(())
						}) {
							let x = interior(xp.as_ref(), layout).subrows(0, n);
							run.ratio(
								&ctx,
								"normal residual",
								normal_ratio(
									op.as_ref(),
									x,
									b.as_ref(),
									inconsistent && m > n,
								),
								30.0,
							);
							run.ratio(
								&ctx,
								"condition-scaled known solution",
								lin_difference(x, want.as_ref(), m)
									* sigma
										.iter()
										.fold(1.0 as Real, |m, x| m.min(*x)),
								30.0,
							);
							if !inconsistent {
								run.ratio(
									&ctx,
									"QRT16 residual",
									solve_ratio(op.as_ref(), x, b.as_ref())
										/ m.max(n).max(1) as Real,
									30.0,
								);
							}
						}
					}
				}
				run.require(
					&ctx,
					"factor changed",
					same_bits(ap.as_ref(), before.as_ref()),
				);
			}
		}
		run.require(
			&ctx,
			"guards overwritten",
			guards_ok(ap.as_ref()) && guards_ok(xp.as_ref()),
		);
	}
}
fn svd_lstsq_case(
	run: &mut Run,
	m: usize,
	n: usize,
	kind: usize,
	layout: usize,
	mut par: Par,
) {
	let a = if kind == 1 {
		Mat::from_fn(m, n, |i, j| {
			if i == 0 {
				if j == 0 {
					z(1.0)
				} else if j == 1 {
					phase(0) * 2.0
				} else {
					z(0.0)
				}
			} else {
				z(0.0)
			}
		})
	} else {
		Mat::from_fn(m, n, |i, j| {
			if i == j && i + 1 < n {
				phase(j) * (i + 1) as Real
			} else {
				z(0.0)
			}
		})
	};
	let mut ap = guarded(m, n, layout);
	interior_mut(ap.as_mut(), layout).copy_from(&a);
	let before = ap.clone();
	let mut xp = guarded(m, 3, layout);
	let ctx = format!("SVD LS m={m} n={n} kind={kind} layout={layout}");
	let mut svd = None;
	if run.call(&ctx, || {
		svd = Some(Svd::new_thin(
			interior(ap.as_ref(), layout),
			par.reborrow(),
		)?);
		Ok::<_, crate::linalg::svd::SvdError>(())
	}) {
		let svd = svd.unwrap();
		for pass in 0..2 {
			for conjugate in [false, true] {
				let b = Mat::from_fn(m, 3, |i, j| {
					if i == 0 {
						z((j + 1) as Real * if pass == 0 { 1.0 } else { 0.5 })
					} else if i + 1 == m {
						phase(j)
					} else {
						z(0.0)
					}
				});
				interior_mut(xp.as_mut(), layout).copy_from(&b);
				let mut want = Mat::zeros(n, 3);
				for j in 0..3 {
					if kind == 1 {
						want[(0, j)] = b[(0, j)] / 5.0;
						if n > 1 {
							want[(1, j)] = (if conjugate {
								phase(0)
							} else {
								conj(&phase(0))
							}) * (2.0 / 5.0) * b[(0, j)];
						}
					} else if n > 1 {
						want[(0, j)] = b[(0, j)]
							/ if conjugate {
								conj(&phase(0))
							} else {
								phase(0)
							};
					}
				}
				if run.aux(&ctx, || {
					svd.solve_lstsq_in_place_with_conj(
						if conjugate { Conj::Yes } else { Conj::No },
						interior_mut(xp.as_mut(), layout),
						par.reborrow(),
					);
					Ok::<_, ()>(())
				}) {
					let x = interior(xp.as_ref(), layout).subrows(0, n);
					let op = Mat::from_fn(m, n, |i, j| {
						if conjugate {
							conj(&a[(i, j)])
						} else {
							a[(i, j)]
						}
					});
					run.ratio(
						&ctx,
						"literal minimum-norm solution",
						lin_difference(x, want.as_ref(), n),
						30.0,
					);
					run.ratio(
						&ctx,
						"normal residual",
						normal_ratio(op.as_ref(), x, b.as_ref(), true),
						30.0,
					);
					if kind == 0 && n > 0 {
						run.require(
							&ctx,
							"nonzero nullspace component",
							(0..3).all(|j| {
								magnitude(x[(n - 1, j)]) < 30.0 * Real::EPSILON
							}),
						);
					}
				}
			}
		}
		run.require(
			&ctx,
			"input changed",
			same_bits(ap.as_ref(), before.as_ref()),
		);
	}
	run.require(&ctx, "guards overwritten", guards_ok(xp.as_ref()));
}
#[test]
#[ignore = "opt-in LAPACK numerical validation (#31)"]
fn lapack_lstsq_cases() {
	let mut run = Run::new("lstsq");
	for (m, n) in [
		(0, 0),
		(1, 0),
		(1, 1),
		(3, 2),
		(5, 3),
		(10, 5),
		(50, 10),
		(63, 32),
		(64, 32),
		(65, 32),
	] {
		for kind in 0..4 {
			for pivot in [false, true] {
				qr_lstsq_case(
					&mut run,
					m,
					n,
					kind,
					(m + kind) % 4,
					pivot,
					Par::Seq,
				);
			}
		}
	}
	for (m, n) in [(3, 2), (5, 3), (10, 5)] {
		for kind in [0, 1] {
			for layout in 0..4 {
				svd_lstsq_case(&mut run, m, n, kind, layout, Par::Seq);
			}
		}
	}
	run.finish(10 * 4 * 2 * 2 + 3 * 2 * 4);
}
#[test]
#[ignore = "opt-in LAPACK numerical validation (#31)"]
fn lapack_lstsq_parallel() {
	let mut run = Run::new("lstsq_parallel");
	for pivot in [false, true] {
		qr_lstsq_case(&mut run, 257, 193, 0, 0, pivot, Par::Seq);
		for threads in [2, 4] {
			crate::team::with_team(threads, |par| {
				qr_lstsq_case(
					&mut run,
					257,
					193,
					0,
					threads / 2,
					pivot,
					par,
				)
			});
		}
	}
	run.finish(12);
}

// ?GELSS cases (#347): the GELSS part of DRVLS for `linalg::svd::svd_lstsq`.
//
// Port site. Project: LAPACK 3.12.0 as distributed by OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80, lapack-netlib/TESTING/LIN/
// {ddrvls.f, zdrvls.f} (the GELSS block: results 11-14), source
// https://github.com/OpenMathLib/OpenBLAS/blob/791b02a1a00c996b66a894f6df93421c53b62d80/lapack-netlib/TESTING/LIN/ddrvls.f
// (and the other files below in the same directory), DQRT15/ZQRT15 (the
// matrix generator), DQRT16/DQRT17/DQRT14 (checks; QRT16 and QRT17 are the
// helpers `solve_ratio` and `normal_ratio` above), and TESTING/dtest.in
// (https://github.com/OpenMathLib/OpenBLAS/blob/791b02a1a00c996b66a894f6df93421c53b62d80/lapack-netlib/TESTING/dtest.in; the
// M, N and NRHS values 0 1 2 3 5 10 50 and 1 2 15, threshold 30).
// Material changes:
//  * QRT15's `DLARND`/`DLARNV`/`DLAROR` random draws and the random reflector
//    and orthogonal factors are replaced by deterministic fixtures built from
//    `sample`: A = H [diag(S) 0] Q with H = I - 2 v v^H, Q the unitary factor
//    of the QR of a sample matrix, B = H(:, :rank) C. The singular values (1,
//    then rank-1 values in [0.1, 1], zero below the rank 3*min(m,n)/4) and the
//    three scalings (1, up to BIGNUM, down to SMLNUM) are QRT15's.
//  * DRVLS's RCOND = sqrt(eps) - (sqrt(eps) - eps)/2 is passed as `rel_tol =
//    Some(RCOND)`. DGELSS rescales A into [SMLNUM, BIGNUM] and floors its own
//    threshold at SFMIN, so the two thresholds are not bit-equal; as in DRVLS
//    the computed rank is therefore compared with the generator's known rank,
//    whose singular values stay at least 0.1 above and exactly 0 below the cut.
//    The margin is about 2e7 for f64 (RCOND about 5.3e-9) and about 819 for f32
//    (RCOND about 1.22e-4), a factor the fixtures separate cleanly.
//  * Result 11 is DRVLS's `sum|S - COPYS| / sum|COPYS| / (eps min(m,n))`.
//    DQRT12 (the computed singular values of the R factor, used for the GELSY
//    result at ddrvls.f:829; GELSD's singular values are compared directly at
//    :935-945) has no counterpart here: `svd_lstsq` returns the singular values
//    themselves.
//  * Result 14 (DQRT14, X in the row space) is checked against the generator's
//    known null space, `Q(rank.., :) X`, instead of factoring [A; X^H], as the
//    QR/SVD least squares cases above do. It is scaled as QRT14 is, by `max(m,
//    n, nrhs) eps` after normalizing X.
//  * The matrices and X live in guarded views (four layouts), X is poisoned
//    before the call (it must never be read), and the inputs are checked
//    unchanged.
fn gelss_rcond() -> Real {
	let eps = lin_eps();
	eps.sqrt() - (eps.sqrt() - eps) / 2.0
}
fn gelss_unit(seed: usize, i: usize) -> Real {
	// uniform in [0, 1)
	(real(&sample(i + 3 * seed, 5 * seed + 1)) + 1.0) / 2.0
}
fn gelss_unitary(n: usize, seed: usize) -> Mat<Scalar> {
	if n == 0 {
		return Mat::zeros(0, 0);
	}
	Mat::from_fn(n, n, |i, j| sample(i + 7 * seed, j + 13 * seed + 1))
		.as_ref()
		.qr(Par::Seq)
		.compute_Q(Par::Seq)
}
struct GelssCase {
	a: Mat<Scalar>,
	b: Mat<Scalar>,
	/// the generator's singular values, in decreasing order, scaled like A
	s: Vec<Real>,
	rank: usize,
	/// A = [H(:, :rank) diag(S(:rank)) 0] Q (up to scale): the row space of A
	/// is spanned by the conjugated first `rank` rows of Q
	q: Mat<Scalar>,
}
fn gelss_case_data(
	m: usize,
	n: usize,
	nrhs: usize,
	scale: usize,
	rank_kind: usize,
	seed: usize,
) -> GelssCase {
	let mn = m.min(n);
	let rank = if rank_kind == 1 { mn } else { (3 * mn) / 4 };
	let mut s = vec![0.0 as Real; mn];
	let q = gelss_unitary(n, seed);
	let (a, b) = if rank > 0 {
		s[0] = 1.0;
		for (j, sj) in s.iter_mut().enumerate().take(rank).skip(1) {
			*sj = 0.1 + 0.9 * gelss_unit(seed, j);
		}
		s[..rank].sort_by(|x, y| y.partial_cmp(x).unwrap());
		let mut v: Vec<Scalar> =
			(0..m).map(|i| sample(i + 11 * seed, 77 + seed)).collect();
		let mut norm =
			v.iter().map(|x| magnitude(*x).powi(2)).sum::<Real>().sqrt();
		if norm == 0.0 {
			// a zero draw (`sample` can return exactly 0 for m = 1) is not a
			// direction
			v[0] = z(1.0);
			norm = 1.0;
		}
		for x in v.iter_mut() {
			*x /= norm;
		}
		// the first `rank` columns of H = I - 2 v v^H
		let h = Mat::from_fn(m, rank, |i, j| {
			(if i == j { z(1.0) } else { z(0.0) }) - 2.0 * v[i] * conj(&v[j])
		});
		let c = Mat::from_fn(rank, nrhs, |i, j| sample(i + 5 * seed, j + 101));
		let b = product(h.as_ref(), c.as_ref());
		let hs = Mat::from_fn(m, n, |i, j| {
			if j < rank { h[(i, j)] * s[j] } else { z(0.0) }
		});
		(product(hs.as_ref(), q.as_ref()), b)
	} else {
		(Mat::zeros(m, n), Mat::zeros(m, nrhs))
	};
	let (mut a, mut b) = (a, b);
	if scale != 1 {
		let eps = lin_eps();
		let smlnum = (Real::MIN_POSITIVE / eps) / eps;
		let target = if scale == 2 { 1.0 / smlnum } else { smlnum };
		let norma = max_entry(a.as_ref());
		if norma != 0.0 {
			let factor = target / norma;
			a = scaled(a.as_ref(), factor);
			b = scaled(b.as_ref(), factor);
			for x in s.iter_mut() {
				*x *= factor;
			}
		}
	}
	GelssCase { a, b, s, rank, q }
}
/// the GELSS checks of one DRVLS case, through `svd_lstsq`
#[allow(clippy::too_many_arguments)] // one DRVLS case: flat like the QR cases above
fn gelss_case(
	run: &mut Run,
	m: usize,
	n: usize,
	nrhs: usize,
	scale: usize,
	rank_kind: usize,
	layout: usize,
	mut par: Par,
) {
	use crate::linalg::svd::{SvdLstsqParams, svd_lstsq, svd_lstsq_scratch};
	let mn = m.min(n);
	let case = gelss_case_data(m, n, nrhs, scale, rank_kind, m + 3 * n + nrhs);
	let ctx = format!(
		"GELSS m={m} n={n} nrhs={nrhs} scale={scale} rank_kind={rank_kind} \
		 layout={layout} par={par:?}"
	);
	let mut ap = guarded(m, n, layout);
	let mut bp = guarded(m, nrhs, layout);
	let mut xp = guarded(n, nrhs, layout);
	interior_mut(ap.as_mut(), layout).copy_from(&case.a);
	interior_mut(bp.as_mut(), layout).copy_from(&case.b);
	// x is only written: poison it
	interior_mut(xp.as_mut(), layout).fill(scalar(Real::NAN, Real::NAN));
	let (a_before, b_before) = (ap.clone(), bp.clone());
	let mut sv = crate::diag::Diag::<Scalar>::zeros(mn);
	let mut rank = usize::MAX;
	let params = Spec::new(SvdLstsqParams {
		rel_tol: Some(gelss_rcond() as f64),
		..auto!(Scalar)
	});
	if run.call(&ctx, || {
		let mut mem = MemBuffer::new(svd_lstsq_scratch::<Scalar>(
			m,
			n,
			nrhs,
			par.shape(),
			Default::default(),
		));
		rank = svd_lstsq(
			interior(ap.as_ref(), layout),
			interior_mut(xp.as_mut(), layout),
			sv.as_mut(),
			interior(bp.as_ref(), layout),
			par.reborrow(),
			MemStack::new(&mut mem),
			params,
			Default::default(),
		)?
		.rank;
		Ok::<_, crate::linalg::svd::SvdError>(())
	}) {
		let x = interior(xp.as_ref(), layout);
		run.require(&ctx, "rank is the generator's", rank == case.rank);
		let s: Vec<Real> =
			(0..mn).map(|i| real(&sv.column_vector()[i])).collect();
		run.require(
			&ctx,
			"singular values are non-increasing and non-negative",
			s.iter().all(|v| *v >= 0.0) && s.windows(2).all(|w| w[0] >= w[1]),
		);
		// result 11: relative error in the singular values
		let result11 = if case.rank > 0 {
			let diff: Real =
				s.iter().zip(&case.s).map(|(a, b)| (a - b).abs()).sum();
			let norm: Real = case.s.iter().sum();
			diff / norm / (lin_eps() * mn as Real)
		} else {
			0.0
		};
		run.ratio(&ctx, "DRVLS 11 singular values", result11, 30.0);
		// result 12: QRT16 residual, with its max(m, n) factor. QRT16 returns 0
		// when both norm(A) and the residual are 0 (A = 0, so B = 0 and X = 0);
		// `solve_ratio` is written for the nonzero matrices of the QR cases and
		// reports that case as infinite
		let result12 = if case.rank == 0 {
			if (0..nrhs).all(|j| (0..n).all(|i| x[(i, j)] == z(0.0))) {
				0.0
			} else {
				Real::INFINITY
			}
		} else {
			solve_ratio(case.a.as_ref(), x, case.b.as_ref())
				/ m.max(n).max(1) as Real
		};
		run.ratio(&ctx, "DRVLS 12 QRT16 residual", result12, 30.0);
		// result 13: QRT17, the residual is orthogonal to A, when m > rank
		if m > case.rank {
			run.ratio(
				&ctx,
				"DRVLS 13 QRT17 normal residual",
				normal_ratio(case.a.as_ref(), x, case.b.as_ref(), false),
				30.0,
			);
		}
		// result 14: X in the row space of A, when n > rank
		if n > case.rank {
			let xmax = max_entry(x);
			let leak = if xmax == 0.0 {
				0.0
			} else {
				let xn = scaled(x, 1.0 / xmax);
				let null = case.q.as_ref().subrows(case.rank, n - case.rank);
				max_entry(product(null, xn.as_ref()).as_ref())
					/ (lin_eps() * m.max(n).max(nrhs) as Real)
			};
			run.ratio(&ctx, "DRVLS 14 QRT14 row space", leak, 30.0);
		}
		run.require(
			&ctx,
			"inputs changed",
			same_bits(ap.as_ref(), a_before.as_ref())
				&& same_bits(bp.as_ref(), b_before.as_ref()),
		);
	}
	run.require(
		&ctx,
		"guards overwritten",
		guards_ok(ap.as_ref())
			&& guards_ok(bp.as_ref())
			&& guards_ok(xp.as_ref()),
	);
}
const GELSS_DIMS: [usize; 7] = [0, 1, 2, 3, 5, 10, 50];
#[test]
#[ignore = "opt-in LAPACK numerical validation (#31)"]
fn lapack_lstsq_gelss_cases() {
	let mut run = Run::new("lstsq_gelss");
	for m in GELSS_DIMS {
		for n in GELSS_DIMS {
			for nrhs in [1, 2, 15] {
				for rank_kind in [1, 2] {
					for scale in [1, 2, 3] {
						gelss_case(
							&mut run,
							m,
							n,
							nrhs,
							scale,
							rank_kind,
							(m + n + nrhs + scale) % 4,
							Par::Seq,
						);
					}
				}
			}
		}
	}
	run.finish(7 * 7 * 3 * 2 * 3);
}
#[test]
#[ignore = "opt-in LAPACK numerical validation (#31)"]
fn lapack_lstsq_gelss_parallel() {
	let mut run = Run::new("lstsq_gelss_parallel");
	for (m, n) in [(130, 90), (90, 130)] {
		for rank_kind in [1, 2] {
			gelss_case(&mut run, m, n, 5, 1, rank_kind, 0, Par::Seq);
			for threads in [2, 4] {
				crate::team::with_team(threads, |par| {
					gelss_case(
						&mut run,
						m,
						n,
						5,
						1,
						rank_kind,
						threads / 2,
						par,
					)
				});
			}
		}
	}
	run.finish(2 * 2 * 3);
}

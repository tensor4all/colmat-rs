//! tensor4all/colmat-rs#520: the complex QZ shift computed its discriminant from
//! `t1^2 + ad12*ad21 - ad11*ad22`, a difference of O(|lambda|^2) terms. For a
//! repeated eigenvalue the true discriminant is zero, the rounding error of
//! that order turned into an O(sqrt(eps) |lambda|) shift error through the
//! square root, and the iteration returned `NoConvergence`.
//!
//! The shift now forms `g = sqrt(abi12)*sqrt(ad21)` and the root from the
//! diagonal difference `x = (ad11 - abi22)/2`, `y = sqrt(x^2 + g^2)`, choosing
//! the sign of `y` by `Re(x * conj(y)) >= 0`. This file checks:
//!
//! - the 2x2 c64 reproduction from the issue, in c64 and c32;
//! - a small seeded sweep of `A = N W`, `B = W` with `N` normal and every
//!   eigenvalue doubled, for n = 2, 4, 6 and n = 20 (above the blocked-path
//!   threshold), in c64 and c32;
//! - the five pencils of JuliaLang/julia#40279 (from JuliaLang/LinearAlgebra.jl
//!   `test/schur.jl`, testset "Generalized Schur convergence"), stored as
//!   sparse real triplets in `tests/fixtures/gevd_520_julia_40279.txt`;
//! - a distinct-eigenvalue normal pencil against its closed-form spectrum.
//!
//! All checks assert convergence and residuals, not exact eigenvalues for the
//! repeated cases.
use colmat::linalg::solvers::GeneralizedEigen;
use colmat::{Mat, MatRef, Par, c32, c64};

fn rng(s: &mut u64) -> f64 {
	*s ^= *s << 13;
	*s ^= *s >> 7;
	*s ^= *s << 17;
	(*s >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.
}

fn c64_norm_max(a: MatRef<'_, c64>) -> f64 {
	let mut m = 0.0f64;
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			m = m.max(a[(i, j)].norm());
		}
	}
	m
}

fn c32_norm_max(a: MatRef<'_, c32>) -> f32 {
	let mut m = 0.0f32;
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			m = m.max(a[(i, j)].norm());
		}
	}
	m
}

/// Checks every right eigenvector column against `beta*A*u - alpha*B*u` in the
/// normwise relative form, plus finite, nonzero `alpha`/`beta`.
fn assert_residuals_c64(
	a: &Mat<c64>,
	b: &Mat<c64>,
	e: &GeneralizedEigen<f64>,
	tol: f64,
	label: &str,
) {
	let n = a.nrows();
	let an = c64_norm_max(a.as_ref());
	let bn = c64_norm_max(b.as_ref());
	for j in 0..n {
		let alpha = e.S_a().column_vector()[j];
		let beta = e.S_b().column_vector()[j];
		assert!(
			alpha.re.is_finite()
				&& alpha.im.is_finite()
				&& beta.re.is_finite()
				&& beta.im.is_finite(),
			"{label}: non-finite alpha/beta at {j}"
		);
		let u = e.U().col(j);
		let mut un = 0.0f64;
		let mut r = 0.0f64;
		for i in 0..n {
			let mut au = c64::new(0.0, 0.0);
			let mut bu = c64::new(0.0, 0.0);
			for k in 0..n {
				au += a[(i, k)] * u[k];
				bu += b[(i, k)] * u[k];
			}
			un = un.max(u[i].norm());
			r = r.max((beta * au - alpha * bu).norm());
		}
		let scale = (beta.norm() * an + alpha.norm() * bn) * un;
		assert!(
			scale > 0.0,
			"{label}: zero scale (alpha={alpha:?}, beta={beta:?}, u norm={un})"
		);
		let rel = r / scale;
		assert!(rel < tol, "{label}: column {j} residual {rel:e} >= {tol:e}");
	}
}

fn assert_residuals_c32(
	a: &Mat<c32>,
	b: &Mat<c32>,
	e: &GeneralizedEigen<f32>,
	tol: f32,
	label: &str,
) {
	let n = a.nrows();
	let an = c32_norm_max(a.as_ref());
	let bn = c32_norm_max(b.as_ref());
	for j in 0..n {
		let alpha = e.S_a().column_vector()[j];
		let beta = e.S_b().column_vector()[j];
		assert!(
			alpha.re.is_finite()
				&& alpha.im.is_finite()
				&& beta.re.is_finite()
				&& beta.im.is_finite(),
			"{label}: non-finite alpha/beta at {j}"
		);
		let u = e.U().col(j);
		let mut un = 0.0f32;
		let mut r = 0.0f32;
		for i in 0..n {
			let mut au = c32::new(0.0, 0.0);
			let mut bu = c32::new(0.0, 0.0);
			for k in 0..n {
				au += a[(i, k)] * u[k];
				bu += b[(i, k)] * u[k];
			}
			un = un.max(u[i].norm());
			r = r.max((beta * au - alpha * bu).norm());
		}
		let scale = (beta.norm() * an + alpha.norm() * bn) * un;
		assert!(
			scale > 0.0,
			"{label}: zero scale (alpha={alpha:?}, beta={beta:?}, u norm={un})"
		);
		let rel = r / scale;
		assert!(rel < tol, "{label}: column {j} residual {rel:e} >= {tol:e}");
	}
}

/// `A = N W`, `B = W`, `N = Q diag(lambda) Q^H` with every eigenvalue doubled.
fn doubled_pencil_c64(n: usize, seed: u64) -> (Mat<c64>, Mat<c64>) {
	let mut s = seed;
	let g = Mat::from_fn(n, n, |_, _| c64::new(rng(&mut s), rng(&mut s)));
	let q = g.qr(Par::Seq).compute_Q(Par::Seq);
	let w = Mat::from_fn(n, n, |_, _| c64::new(rng(&mut s), rng(&mut s)));
	let mut ev = Vec::with_capacity(n);
	for i in 0..n {
		if i % 2 == 0 {
			ev.push(c64::new(rng(&mut s), rng(&mut s)));
		} else {
			ev.push(ev[i - 1]);
		}
	}
	let qd = Mat::from_fn(n, n, |i, j| q[(i, j)] * ev[j]);
	let normal = &qd * q.adjoint();
	let a = &normal * &w;
	(a, w)
}

fn doubled_pencil_c32(n: usize, seed: u64) -> (Mat<c32>, Mat<c32>) {
	let mut s = seed;
	let g = Mat::from_fn(n, n, |_, _| {
		c32::new(rng(&mut s) as f32, rng(&mut s) as f32)
	});
	let q = g.qr(Par::Seq).compute_Q(Par::Seq);
	let w = Mat::from_fn(n, n, |_, _| {
		c32::new(rng(&mut s) as f32, rng(&mut s) as f32)
	});
	let mut ev = Vec::with_capacity(n);
	for i in 0..n {
		if i % 2 == 0 {
			ev.push(c32::new(rng(&mut s) as f32, rng(&mut s) as f32));
		} else {
			ev.push(ev[i - 1]);
		}
	}
	let qd = Mat::from_fn(n, n, |i, j| q[(i, j)] * ev[j]);
	let normal = &qd * q.adjoint();
	let a = &normal * &w;
	(a, w)
}

#[test]
fn issue_2x2_example_converges_c64_and_c32() {
	let lambda = c64::new(0.5, 0.7);
	let b = [[0.4, 0.4], [0.6, 0.4]];
	let bm = Mat::from_fn(2, 2, |i, j| c64::new(b[i][j], 0.0));
	let am = Mat::from_fn(2, 2, |i, j| lambda * bm[(i, j)]);
	let e = am
		.generalized_eigen(&bm, Par::Seq)
		.expect("c64 2x2 repeated-eigenvalue pencil");
	assert_residuals_c64(&am, &bm, &e, 1e-13, "issue 2x2 c64");
	for j in 0..2 {
		let got = e.S_a().column_vector()[j] / e.S_b().column_vector()[j];
		// LAPACK values quoted in the issue: 0.5 + 0.6999999999999994i and
		// 0.5000000000000002 + 0.7i.
		assert!(
			(got - lambda).norm() < 1e-13,
			"c64 eigenvalue {j}: {got:?}, expected {lambda:?}"
		);
	}

	let lambda32 = c32::new(0.5, 0.7);
	let b32 = Mat::from_fn(2, 2, |i, j| c32::new(b[i][j] as f32, 0.0));
	let a32 = Mat::from_fn(2, 2, |i, j| lambda32 * b32[(i, j)]);
	let e32 = a32
		.generalized_eigen(&b32, Par::Seq)
		.expect("c32 2x2 repeated-eigenvalue pencil");
	assert_residuals_c32(&a32, &b32, &e32, 1e-6, "issue 2x2 c32");
	for j in 0..2 {
		let got = e32.S_a().column_vector()[j] / e32.S_b().column_vector()[j];
		assert!(
			(got - lambda32).norm() < 1e-6,
			"c32 eigenvalue {j}: {got:?}, expected {lambda32:?}"
		);
	}
}

#[test]
fn doubled_eigenvalue_sweep_c64_converges_and_residuals() {
	// 8 deterministic pencils per size. n = 20 is above the blocked-path
	// threshold (15), so it exercises the AED/multishift route too.
	for n in [2usize, 4, 6, 20] {
		let cases = if n == 20 { 4 } else { 8 };
		for seed in 0..cases {
			let (a, b) = doubled_pencil_c64(
				n,
				0xDEADBEEFCAFEu64 + n as u64 + (seed as u64) * 0x1000,
			);
			let e =
				GeneralizedEigen::<f64>::new(a.as_ref(), b.as_ref(), Par::Seq)
					.unwrap_or_else(|err| {
						panic!("c64 n={n} seed={seed}: {err:?}")
					});
			assert_residuals_c64(
				&a,
				&b,
				&e,
				1e-10,
				&format!("c64 doubled n={n} seed={seed}"),
			);
		}
	}
}

#[test]
fn doubled_eigenvalue_sweep_c32_converges_and_residuals() {
	for n in [2usize, 4, 6, 20] {
		let cases = if n == 20 { 2 } else { 4 };
		for seed in 0..cases {
			let (a, b) = doubled_pencil_c32(
				n,
				0xDEADBEEFCAFEu64 + n as u64 + (seed as u64) * 0x1000,
			);
			let e =
				GeneralizedEigen::<f32>::new(a.as_ref(), b.as_ref(), Par::Seq)
					.unwrap_or_else(|err| {
						panic!("c32 n={n} seed={seed}: {err:?}")
					});
			assert_residuals_c32(
				&a,
				&b,
				&e,
				1e-3,
				&format!("c32 doubled n={n} seed={seed}"),
			);
		}
	}
}

fn parse_julia_pencils() -> Vec<(Mat<c64>, Mat<c64>)> {
	let text = include_str!("fixtures/gevd_520_julia_40279.txt");
	let body: String = text
		.lines()
		.filter(|l| !l.starts_with('#'))
		.collect::<Vec<_>>()
		.join("\n");
	let mut toks = body.split_whitespace();
	let mut next =
		|| -> &str { toks.next().expect("truncated Julia pencil fixture") };
	let count: usize = next().parse().unwrap();
	let mut out = Vec::with_capacity(count);
	for _ in 0..count {
		let n: usize = next().parse().unwrap();
		let mut mats = Vec::with_capacity(2);
		for _ in 0..2 {
			let mut m = Mat::<c64>::zeros(n, n);
			let nnz: usize = next().parse().unwrap();
			for _ in 0..nnz {
				let i: usize = next().parse().unwrap();
				let j: usize = next().parse().unwrap();
				let v: f64 = next().parse().unwrap();
				m[(i, j)] = c64::new(v, 0.0);
			}
			mats.push(m);
		}
		let b = mats.pop().unwrap();
		let a = mats.pop().unwrap();
		out.push((a, b));
	}
	assert!(
		toks.next().is_none(),
		"trailing tokens in Julia pencil fixture"
	);
	out
}

#[test]
fn julia_40279_five_pencils_converge_and_residuals() {
	let pencils = parse_julia_pencils();
	assert_eq!(pencils.len(), 5);
	let sizes: Vec<usize> = pencils.iter().map(|(a, _)| a.nrows()).collect();
	assert_eq!(sizes, vec![16, 24, 16, 20, 40]);
	for (k, (a, b)) in pencils.iter().enumerate() {
		let e = GeneralizedEigen::<f64>::new(a.as_ref(), b.as_ref(), Par::Seq)
			.unwrap_or_else(|err| {
				panic!("Julia #40279 pencil {k} (n={}): {err:?}", a.nrows())
			});
		assert_residuals_c64(
			a,
			b,
			&e,
			1e-9,
			&format!("Julia #40279 pencil {k} n={}", a.nrows()),
		);
	}
}

#[test]
fn distinct_eigenvalues_match_closed_form_c64_and_c32() {
	let n = 6usize;
	let mut s = 0x52070001u64;
	let g = Mat::from_fn(n, n, |_, _| c64::new(rng(&mut s), rng(&mut s)));
	let q = g.qr(Par::Seq).compute_Q(Par::Seq);
	let w = Mat::from_fn(n, n, |_, _| c64::new(rng(&mut s), rng(&mut s)));
	let ev: Vec<c64> = (0..n)
		.map(|k| c64::new(0.25 + k as f64, -0.5 + 0.2 * k as f64))
		.collect();
	let qd = Mat::from_fn(n, n, |i, j| q[(i, j)] * ev[j]);
	let normal = &qd * q.adjoint();
	let a = &normal * &w;
	let e = GeneralizedEigen::<f64>::new(a.as_ref(), w.as_ref(), Par::Seq)
		.expect("distinct-eigenvalue c64 pencil");
	assert_residuals_c64(&a, &w, &e, 1e-12, "distinct c64");
	let mut matched = vec![false; n];
	for j in 0..n {
		let got = e.S_a().column_vector()[j] / e.S_b().column_vector()[j];
		let (k, dist) = ev
			.iter()
			.enumerate()
			.map(|(k, &want)| (k, (got - want).norm()))
			.min_by(|x, y| x.1.total_cmp(&y.1))
			.unwrap();
		assert!(dist < 1e-10, "c64 eigenvalue {got:?} nearest {k}: {dist:e}");
		matched[k] = true;
	}
	assert!(matched.iter().all(|&x| x));

	let mut s = 0x52070002u64;
	let g = Mat::from_fn(n, n, |_, _| {
		c32::new(rng(&mut s) as f32, rng(&mut s) as f32)
	});
	let q = g.qr(Par::Seq).compute_Q(Par::Seq);
	let w = Mat::from_fn(n, n, |_, _| {
		c32::new(rng(&mut s) as f32, rng(&mut s) as f32)
	});
	let ev32: Vec<c32> = ev
		.iter()
		.map(|z| c32::new(z.re as f32, z.im as f32))
		.collect();
	let qd = Mat::from_fn(n, n, |i, j| q[(i, j)] * ev32[j]);
	let normal = &qd * q.adjoint();
	let a = &normal * &w;
	let e = GeneralizedEigen::<f32>::new(a.as_ref(), w.as_ref(), Par::Seq)
		.expect("distinct-eigenvalue c32 pencil");
	assert_residuals_c32(&a, &w, &e, 1e-4, "distinct c32");
	let mut matched = vec![false; n];
	for j in 0..n {
		let got = e.S_a().column_vector()[j] / e.S_b().column_vector()[j];
		let (k, dist) = ev32
			.iter()
			.enumerate()
			.map(|(k, &want)| (k, (got - want).norm()))
			.min_by(|x, y| x.1.total_cmp(&y.1))
			.unwrap();
		assert!(dist < 1e-4, "c32 eigenvalue {got:?} nearest {k}: {dist:e}");
		matched[k] = true;
	}
	assert!(matched.iter().all(|&x| x));
}

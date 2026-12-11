//! tensor4all/colmat-rs#345 (PR 2): `EvdParams::balance` and `SchurDecompParams::balance`.
//!
//! The EVD driver balances `A = P D B D⁻¹ Pᵀ` (`?GEBAL`), reduces and iterates on the active
//! range `ilo..ihi` only, and maps the eigenvectors back (`?GEBAK`); the Schur driver accepts
//! `BalanceJob::Permute` only. Every check is on fixed inputs: eigenvector residuals for the four
//! jobs, the eigenvalues compared across jobs, exact spectra where the permutation isolates them,
//! and the Schur form's backward error.
mod common;
use colmat::diag::Diag;
use colmat::linalg::evd::*;
use colmat::prelude::ReborrowMut;
use colmat::{Spec, auto};
use common::*;
use num_complex::Complex;

const JOBS: [BalanceJob; 4] = [
	BalanceJob::None,
	BalanceJob::Permute,
	BalanceJob::Scale,
	BalanceJob::Both,
];

/// The eigenvalues and the optional left/right eigenvectors, widened to `c64`.
type EvdOut = (Vec<c64>, Option<Mat<c64>>, Option<Mat<c64>>);
/// `T`, the optional `Z` and the eigenvalues (widened).
type SchurOut<T> = (Mat<T>, Option<Mat<T>>, Vec<c64>);

/// The four scalar types, with their results widened to `c64` for the checks.
trait Scalar: ComplexField + Copy {
	const EPS: f64;
	fn make(re: f64, im: f64) -> Self;
	fn widen(self) -> c64;
	/// Eigenvalues and (optional) left/right eigenvectors, widened; the real driver's conjugate
	/// pairs are expanded as `xGEEV` documents them.
	fn evd(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		left: bool,
		right: bool,
		par: Par<'_>,
	) -> Result<EvdOut, EvdError>;
	/// `T`, `Z` and the eigenvalues of the Schur driver.
	fn schur(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		z: bool,
		par: Par<'_>,
	) -> Result<SchurOut<Self>, EvdError>;
}

fn widen_mat<T: Scalar>(a: MatRef<'_, T>) -> Mat<c64> {
	Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].widen())
}

/// `xGEEV`'s real encoding: a pair `j`, `j + 1` holds `re` and `im` of the eigenvector of the
/// eigenvalue with the positive imaginary part; the next one is its conjugate.
fn expand_real<T: Scalar>(u: MatRef<'_, T>, s_im: &[f64]) -> Mat<c64> {
	let n = u.nrows();
	let mut out = Mat::<c64>::zeros(n, n);
	let mut j = 0;
	while j < n {
		if s_im[j] == 0.0 {
			for i in 0..n {
				out[(i, j)] = u[(i, j)].widen();
			}
			j += 1;
		} else {
			for i in 0..n {
				let (re, im) = (u[(i, j)].widen().re, u[(i, j + 1)].widen().re);
				out[(i, j)] = c64::new(re, im);
				out[(i, j + 1)] = c64::new(re, -im);
			}
			j += 2;
		}
	}
	out
}

fn evd_real_imp<T: Scalar + RealField>(
	a: MatRef<'_, T>,
	job: BalanceJob,
	left: bool,
	right: bool,
	par: Par<'_>,
) -> Result<EvdOut, EvdError> {
	let n = a.nrows();
	let params = Spec::new(EvdParams {
		balance: job,
		..auto!(T)
	});
	let yes = |b: bool| {
		if b {
			ComputeEigenvectors::Yes
		} else {
			ComputeEigenvectors::No
		}
	};
	let mut mem = MemBuffer::new(evd_scratch::<T>(
		n,
		yes(left),
		yes(right),
		par.shape(),
		params,
	));
	let (mut s_re, mut s_im) = (Diag::<T>::zeros(n), Diag::<T>::zeros(n));
	let (mut ul, mut ur) = (Mat::<T>::zeros(n, n), Mat::<T>::zeros(n, n));
	evd_real(
		a,
		s_re.as_mut(),
		s_im.as_mut(),
		if left { Some(ul.as_mut()) } else { None },
		if right { Some(ur.as_mut()) } else { None },
		par,
		MemStack::new(&mut mem),
		params,
	)?;
	let im: Vec<f64> = (0..n).map(|i| s_im[i].widen().re).collect();
	let s = (0..n)
		.map(|i| c64::new(s_re[i].widen().re, im[i]))
		.collect();
	Ok((
		s,
		left.then(|| expand_real(ul.as_ref(), &im)),
		right.then(|| expand_real(ur.as_ref(), &im)),
	))
}

fn evd_cplx_imp<R: RealField>(
	a: MatRef<'_, Complex<R>>,
	job: BalanceJob,
	left: bool,
	right: bool,
	par: Par<'_>,
) -> Result<EvdOut, EvdError>
where
	Complex<R>: Scalar,
{
	let n = a.nrows();
	let params = Spec::new(EvdParams {
		balance: job,
		..auto!(Complex<R>)
	});
	let yes = |b: bool| {
		if b {
			ComputeEigenvectors::Yes
		} else {
			ComputeEigenvectors::No
		}
	};
	let mut mem = MemBuffer::new(evd_scratch::<Complex<R>>(
		n,
		yes(left),
		yes(right),
		par.shape(),
		params,
	));
	let mut s = Diag::<Complex<R>>::zeros(n);
	let mut ul = Mat::<Complex<R>>::zeros(n, n);
	let mut ur = Mat::<Complex<R>>::zeros(n, n);
	evd_cplx(
		a,
		s.as_mut(),
		if left { Some(ul.as_mut()) } else { None },
		if right { Some(ur.as_mut()) } else { None },
		par,
		MemStack::new(&mut mem),
		params,
	)?;
	Ok((
		(0..n).map(|i| s[i].widen()).collect(),
		left.then(|| widen_mat(ul.as_ref())),
		right.then(|| widen_mat(ur.as_ref())),
	))
}

fn schur_real_imp<T: Scalar + RealField>(
	a: MatRef<'_, T>,
	job: BalanceJob,
	z: bool,
	par: Par<'_>,
) -> Result<SchurOut<T>, EvdError> {
	let n = a.nrows();
	let params = Spec::new(SchurDecompParams {
		balance: job,
		..auto!(T)
	});
	let mut mem = MemBuffer::new(schur_scratch::<T>(n, z, par.shape(), params));
	let mut t = a.to_owned();
	let mut zm = Mat::<T>::zeros(n, n);
	let (mut wr, mut wi) = (Col::<T>::zeros(n), Col::<T>::zeros(n));
	schur_real(
		t.as_mut(),
		if z { Some(zm.as_mut()) } else { None },
		wr.as_mut(),
		wi.as_mut(),
		par,
		MemStack::new(&mut mem),
		params,
	)?;
	let w = (0..n)
		.map(|i| c64::new(wr[i].widen().re, wi[i].widen().re))
		.collect();
	Ok((t, z.then_some(zm), w))
}

fn schur_cplx_imp<T: Scalar>(
	a: MatRef<'_, T>,
	job: BalanceJob,
	z: bool,
	par: Par<'_>,
) -> Result<SchurOut<T>, EvdError> {
	let n = a.nrows();
	let params = Spec::new(SchurDecompParams {
		balance: job,
		..auto!(T)
	});
	let mut mem = MemBuffer::new(schur_scratch::<T>(n, z, par.shape(), params));
	let mut t = a.to_owned();
	let mut zm = Mat::<T>::zeros(n, n);
	let mut w = Col::<T>::zeros(n);
	schur_cplx(
		t.as_mut(),
		if z { Some(zm.as_mut()) } else { None },
		w.as_mut(),
		par,
		MemStack::new(&mut mem),
		params,
	)?;
	Ok((t, z.then_some(zm), (0..n).map(|i| w[i].widen()).collect()))
}

impl Scalar for f64 {
	const EPS: f64 = f64::EPSILON;

	fn make(re: f64, _: f64) -> Self {
		re
	}

	fn widen(self) -> c64 {
		c64::new(self, 0.0)
	}

	fn evd(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		left: bool,
		right: bool,
		par: Par<'_>,
	) -> Result<EvdOut, EvdError> {
		evd_real_imp(a, job, left, right, par)
	}

	fn schur(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		z: bool,
		par: Par<'_>,
	) -> Result<SchurOut<Self>, EvdError> {
		schur_real_imp(a, job, z, par)
	}
}
impl Scalar for f32 {
	const EPS: f64 = f32::EPSILON as f64;

	fn make(re: f64, _: f64) -> Self {
		re as f32
	}

	fn widen(self) -> c64 {
		c64::new(self as f64, 0.0)
	}

	fn evd(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		left: bool,
		right: bool,
		par: Par<'_>,
	) -> Result<EvdOut, EvdError> {
		evd_real_imp(a, job, left, right, par)
	}

	fn schur(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		z: bool,
		par: Par<'_>,
	) -> Result<SchurOut<Self>, EvdError> {
		schur_real_imp(a, job, z, par)
	}
}
impl Scalar for c64 {
	const EPS: f64 = f64::EPSILON;

	fn make(re: f64, im: f64) -> Self {
		c64::new(re, im)
	}

	fn widen(self) -> c64 {
		self
	}

	fn evd(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		left: bool,
		right: bool,
		par: Par<'_>,
	) -> Result<EvdOut, EvdError> {
		evd_cplx_imp(a, job, left, right, par)
	}

	fn schur(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		z: bool,
		par: Par<'_>,
	) -> Result<SchurOut<Self>, EvdError> {
		schur_cplx_imp(a, job, z, par)
	}
}
impl Scalar for c32 {
	const EPS: f64 = f32::EPSILON as f64;

	fn make(re: f64, im: f64) -> Self {
		c32::new(re as f32, im as f32)
	}

	fn widen(self) -> c64 {
		c64::new(self.re as f64, self.im as f64)
	}

	fn evd(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		left: bool,
		right: bool,
		par: Par<'_>,
	) -> Result<EvdOut, EvdError> {
		evd_cplx_imp(a, job, left, right, par)
	}

	fn schur(
		a: MatRef<'_, Self>,
		job: BalanceJob,
		z: bool,
		par: Par<'_>,
	) -> Result<SchurOut<Self>, EvdError> {
		schur_cplx_imp(a, job, z, par)
	}
}

/// Frobenius norm in `c64`, summed with a scale so that `2^±500` entries do not overflow.
fn norm(a: MatRef<'_, c64>) -> f64 {
	let m = (0..a.ncols())
		.flat_map(|j| (0..a.nrows()).map(move |i| (i, j)))
		.fold(0.0f64, |m, (i, j)| m.max(a[(i, j)].norm()));
	if m == 0.0 {
		return 0.0;
	}
	let mut s = 0.0;
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			s += (a[(i, j)] / m).norm_sqr();
		}
	}
	m * s.sqrt()
}

/// `max_j ‖A u_j − λ_j u_j‖ / (‖A‖ ‖u_j‖)` (right), `‖u_jᴴ A − λ_j u_jᴴ‖ / (‖A‖ ‖u_j‖)` (left).
fn residual(
	a: MatRef<'_, c64>,
	s: &[c64],
	u: MatRef<'_, c64>,
	left: bool,
) -> f64 {
	let n = a.nrows();
	let na = norm(a);
	let mut worst = 0.0f64;
	for (j, &lambda) in s.iter().enumerate().take(n) {
		let v = u.col(j);
		let r = if left {
			// (uᴴ A)ᴴ = Aᴴ u, against conj(λ) u
			let mut r = a.adjoint() * v;
			for i in 0..n {
				r[i] -= lambda.conj() * v[i];
			}
			r
		} else {
			let mut r = a * v;
			for i in 0..n {
				r[i] -= lambda * v[i];
			}
			r
		};
		let nv = norm(v.as_mat());
		assert!(nv > 0.0, "zero eigenvector {j}");
		worst = worst.max(norm(r.as_mat()) / (na.max(f64::MIN_POSITIVE) * nv));
	}
	worst
}

/// Every eigenvector has unit 2-norm (the real driver's pairs as `re + i im`).
fn unit_columns(u: MatRef<'_, c64>, eps: f64) {
	for j in 0..u.ncols() {
		let nv = norm(u.col(j).as_mat());
		assert!((nv - 1.0).abs() <= 100.0 * eps, "column {j} has norm {nv}");
	}
}

/// Pairs `x` with `y` (nearest unused) and returns the largest distance.
fn spectrum_distance(x: &[c64], y: &[c64]) -> f64 {
	let mut used = vec![false; y.len()];
	let mut worst = 0.0f64;
	for a in x {
		let (k, d) = y
			.iter()
			.enumerate()
			.filter(|(k, _)| !used[*k])
			.map(|(k, b)| (k, (a - b).norm()))
			.min_by(|p, q| p.1.total_cmp(&q.1))
			.unwrap();
		used[k] = true;
		worst = worst.max(d);
	}
	worst
}

fn sorted(x: &[c64]) -> Vec<(f64, f64)> {
	let mut v: Vec<(f64, f64)> = x.iter().map(|z| (z.re, z.im)).collect();
	v.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.total_cmp(&q.1)));
	v
}

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
	let mut state = seed;
	let mut p: Vec<usize> = (0..n).collect();
	for i in (1..n).rev() {
		state = state
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		p.swap(i, (state >> 33) as usize % (i + 1));
	}
	p
}

/// The fixed inputs: `(label, matrix, exact spectrum when the permutation isolates every
/// eigenvalue)`.
fn inputs<T: Scalar>(grade: i32) -> Vec<(&'static str, Mat<T>, bool)> {
	let n = 10;
	let mut out = Vec::new();
	// rows and columns spanning 2^-grade..2^grade: D B D⁻¹ with D = diag(2^e_i), shuffled e_i
	let e: Vec<i32> = shuffled(n, 7)
		.iter()
		.map(|&k| -grade / 2 + (grade * k as i32) / (n as i32 - 1))
		.collect();
	let graded = Mat::<T>::from_fn(n, n, |i, j| {
		let f = 2.0f64.powi(e[i] - e[j]);
		T::make(f * sample(i, j), f * sample(j + 3, i))
	});
	out.push(("graded", graded, false));
	// a dense upper triangular matrix under a symmetric permutation
	let p = shuffled(n, 11);
	let tri = Mat::<T>::from_fn(n, n, |i, j| {
		let (i, j) = (p[i], p[j]);
		if i < j {
			T::make(sample(i, j), sample(j, i))
		} else if i == j {
			T::make(1.0 + i as f64, 0.5 * i as f64 - 2.0)
		} else {
			T::make(0.0, 0.0)
		}
	});
	out.push(("permuted triangular", tri, true));
	// diagonal, distinct; and repeated values
	let diag = Mat::<T>::from_fn(n, n, |i, j| {
		if i == j {
			T::make(-3.0 + 0.75 * i as f64, 0.25 * i as f64)
		} else {
			T::make(0.0, 0.0)
		}
	});
	out.push(("diagonal", diag, true));
	let rep = Mat::<T>::from_fn(n, n, |i, j| {
		if i == j {
			T::make(1.0 + (i / 3) as f64, -((i / 3) as f64))
		} else {
			T::make(0.0, 0.0)
		}
	});
	out.push(("repeated diagonal", rep, true));
	// the #345 pole sum: diag(ε_k − iγ_k)
	let pole = Mat::<T>::from_fn(n, n, |i, j| {
		if i == j {
			let e = (core::f64::consts::PI * (2 * i + 1) as f64
				/ (2 * n) as f64)
				.cos();
			let g = 10.0f64.powf(-3.0 + 3.0 * i as f64 / (n - 1) as f64);
			T::make(e, -g)
		} else {
			T::make(0.0, 0.0)
		}
	});
	out.push(("pole-sum diagonal", pole, true));
	// block upper triangular, blocks 1, 3, 2, 1, 3
	let block = |i: usize| match i {
		0 => 0,
		1..=3 => 1,
		4..=5 => 2,
		6 => 3,
		_ => 4,
	};
	let bt = Mat::<T>::from_fn(n, n, |i, j| {
		if block(i) == block(j) {
			let d = if i == j { 2.0 * block(i) as f64 } else { 0.0 };
			T::make(sample(i + 5, j) + d, sample(j, i + 9))
		} else if block(i) < block(j) {
			T::make(0.3 * sample(i, j + 1), 0.3 * sample(j + 1, i))
		} else {
			T::make(0.0, 0.0)
		}
	});
	out.push(("block triangular", bt, false));
	// dense, with an isolated zero row and/or zero column (off the diagonal): the active ranges
	// 0..n-1 (zero-based; `ilo = 1`, `ihi = n - 1` in LAPACK's terms), 1..n (`ilo = 2`,
	// `ihi = n`), and 1..n-1
	for (label, row, col) in [
		("zero row", Some(3), None),
		("zero column", None, Some(6)),
		("zero row and column", Some(2), Some(7)),
	] {
		let a = Mat::<T>::from_fn(n, n, |i, j| {
			if (Some(i) == row || Some(j) == col) && i != j {
				T::make(0.0, 0.0)
			} else {
				T::make(
					sample(i + 1, j + 2) + if i == j { 0.5 } else { 0.0 },
					sample(j + 4, i),
				)
			}
		});
		out.push((label, a, false));
	}
	out
}

/// The active range of `a` under `job`, through the public balancing.
fn active_range<T: Scalar>(
	a: MatRef<'_, T>,
	job: BalanceJob,
) -> core::ops::Range<usize> {
	let n = a.nrows();
	let mut b = a.to_owned();
	let (mut perm, mut scale) = (vec![0; n], vec![zero::<T::Real>(); n]);
	balance_in_place_with(
		b.as_mut(),
		&mut perm,
		&mut scale,
		job,
		Par::Seq,
		MemStack::new(&mut MemBuffer::new(balance_scratch())),
	)
	.unwrap()
}

fn check_evd<T: Scalar>(grade: i32) {
	for (label, a, exact) in inputs::<T>(grade) {
		let n = a.nrows();
		let aw = widen_mat(a.as_ref());
		let tol = 64.0 * n as f64 * T::EPS;
		let mut spectra = Vec::new();
		for job in JOBS {
			let (s, ul, ur) = T::evd(a.as_ref(), job, true, true, Par::Seq)
				.unwrap_or_else(|e| panic!("{label} {job:?}: {e:?}"));
			let (ul, ur) = (ul.unwrap(), ur.unwrap());
			let rr = residual(aw.as_ref(), &s, ur.as_ref(), false);
			let rl = residual(aw.as_ref(), &s, ul.as_ref(), true);
			assert!(
				rr <= tol && rl <= tol,
				"{label} {job:?}: right {rr:e}, left {rl:e}, tol {tol:e}"
			);
			unit_columns(ur.as_ref(), T::EPS);
			unit_columns(ul.as_ref(), T::EPS);
			// the eigenvalues without eigenvectors are those with them
			let (s_only, _, _) =
				T::evd(a.as_ref(), job, false, false, Par::Seq).unwrap();
			let d = spectrum_distance(&s, &s_only);
			assert!(
				d <= tol * norm(aw.as_ref()),
				"{label} {job:?}: values only differ by {d:e}"
			);
			if exact && matches!(job, BalanceJob::Permute | BalanceJob::Both) {
				// every eigenvalue is isolated: the spectrum is the diagonal, bit for bit
				let diag: Vec<c64> = (0..n).map(|i| aw[(i, i)]).collect();
				assert_eq!(sorted(&s), sorted(&diag), "{label} {job:?}");
				assert_eq!(sorted(&s_only), sorted(&diag), "{label} {job:?}");
			}
			spectra.push((job, s));
		}
		// the jobs agree on the spectrum (normwise, as the backward error allows)
		let (_, s0) = &spectra[0];
		for (job, s) in &spectra[1..] {
			let d = spectrum_distance(s0, s);
			assert!(
				d <= 1e3 * tol * norm(aw.as_ref()),
				"{label}: None vs {job:?} differ by {d:e}"
			);
		}
	}
}

#[test]
fn evd_residuals_for_every_job() {
	check_evd::<f64>(500);
	check_evd::<c64>(500);
	check_evd::<f32>(50);
	check_evd::<c32>(50);
}

/// The graded matrix `D B D⁻¹` has the spectrum of `B` (entries near one). Normwise, `None`
/// only resolves it to `eps ‖A‖ ≈ eps 2^500`; scaling recovers it to `eps ‖B‖`.
#[test]
fn scaling_recovers_the_graded_spectrum() {
	fn run<T: Scalar>(grade: i32) {
		let (_, a, _) = inputs::<T>(grade).into_iter().next().unwrap();
		let n = a.nrows();
		let e: Vec<i32> = shuffled(n, 7)
			.iter()
			.map(|&k| -grade / 2 + (grade * k as i32) / (n as i32 - 1))
			.collect();
		let b = Mat::<T>::from_fn(n, n, |i, j| {
			let f = 2.0f64.powi(e[j] - e[i]);
			let x = a[(i, j)].widen() * f;
			T::make(x.re, x.im)
		});
		let (sb, _, _) =
			T::evd(b.as_ref(), BalanceJob::None, false, false, Par::Seq)
				.unwrap();
		let nb = norm(widen_mat(b.as_ref()).as_ref());
		for job in [BalanceJob::Scale, BalanceJob::Both] {
			let (s, _, _) =
				T::evd(a.as_ref(), job, false, true, Par::Seq).unwrap();
			let d = spectrum_distance(&s, &sb);
			assert!(d <= 1e3 * n as f64 * T::EPS * nb, "{job:?}: {d:e}");
		}
	}
	run::<f64>(500);
	run::<c64>(500);
	run::<f32>(50);
	run::<c32>(50);
}

#[test]
fn isolated_rows_and_columns_bound_the_active_range() {
	let n = 10;
	let ranges: Vec<_> = inputs::<f64>(500)
		.into_iter()
		.filter(|(label, _, _)| label.starts_with("zero"))
		.map(|(label, a, _)| {
			(label, active_range(a.as_ref(), BalanceJob::Permute))
		})
		.collect();
	assert_eq!(
		ranges,
		[
			("zero row", 0..n - 1),
			("zero column", 1..n),
			("zero row and column", 1..n - 1),
		]
	);
	// a permuted triangular matrix isolates everything
	let (_, tri, _) = inputs::<c64>(500).into_iter().nth(1).unwrap();
	assert!(active_range(tri.as_ref(), BalanceJob::Permute).is_empty());
}

fn check_schur<T: Scalar>(grade: i32, real: bool) {
	for (label, a, exact) in inputs::<T>(grade) {
		if label == "graded" {
			// a permutation does not help a graded matrix, and the backward error is normwise
			continue;
		}
		let n = a.nrows();
		let (t, z, w) =
			T::schur(a.as_ref(), BalanceJob::Permute, true, Par::Seq).unwrap();
		let z = z.unwrap();
		close((&z * &t * z.adjoint()).as_ref(), a.as_ref());
		unitary(z.as_ref());
		schur_form(t.as_ref(), real);
		// `Z = None` gives the same `T` and eigenvalues, bit for bit
		let (t1, _, w1) =
			T::schur(a.as_ref(), BalanceJob::Permute, false, Par::Seq).unwrap();
		assert!(t1 == t && w1 == w, "{label}: z = None differs");
		if exact {
			let diag: Vec<c64> = (0..n).map(|i| a[(i, i)].widen()).collect();
			assert_eq!(sorted(&w), sorted(&diag), "{label}");
			// `Z` is a permutation
			for j in 0..n {
				let col: Vec<c64> = (0..n).map(|i| z[(i, j)].widen()).collect();
				assert_eq!(
					col.iter().filter(|x| **x != c64::new(0.0, 0.0)).count(),
					1
				);
				assert!(col.contains(&c64::new(1.0, 0.0)));
			}
		}
		let (_, _, w0) =
			T::schur(a.as_ref(), BalanceJob::None, false, Par::Seq).unwrap();
		let tol = 1e3
			* 64.0 * n as f64
			* T::EPS * norm(widen_mat(a.as_ref()).as_ref());
		assert!(
			spectrum_distance(&w, &w0) <= tol,
			"{label}: None vs Permute"
		);
	}
}

#[test]
fn schur_permute_backward_error_and_structure() {
	check_schur::<f64>(500, true);
	check_schur::<f32>(50, true);
	check_schur::<c64>(500, false);
	check_schur::<c32>(50, false);
}

#[test]
#[should_panic(expected = "BalanceJob::None or BalanceJob::Permute")]
fn schur_cplx_rejects_scale() {
	let a = Mat::<c64>::identity(2, 2);
	let _ = c64::schur(a.as_ref(), BalanceJob::Scale, true, Par::Seq);
}

#[test]
#[should_panic(expected = "BalanceJob::None or BalanceJob::Permute")]
fn schur_real_rejects_both() {
	let a = Mat::<f64>::identity(2, 2);
	let _ = f64::schur(a.as_ref(), BalanceJob::Both, false, Par::Seq);
}

#[test]
fn defaults_are_none() {
	let e: EvdParams = auto!(f64);
	let s: SchurDecompParams = auto!(c64);
	assert_eq!((e.balance, s.balance), (BalanceJob::None, BalanceJob::None));
}

#[test]
fn edge_sizes() {
	fn run<T: Scalar>() {
		for n in 0..=2 {
			// upper triangular for n = 2, so every job isolates or keeps it
			let a = Mat::<T>::from_fn(n, n, |i, j| {
				if i <= j {
					T::make(1.0 + (i + 2 * j) as f64, 0.5)
				} else {
					T::make(0.0, 0.0)
				}
			});
			let full = Mat::<T>::from_fn(n, n, |i, j| {
				T::make(1.0 + (i + 2 * j) as f64, j as f64)
			});
			for a in [&a, &full] {
				let aw = widen_mat(a.as_ref());
				for job in JOBS {
					let (s, ul, ur) =
						T::evd(a.as_ref(), job, true, true, Par::Seq).unwrap();
					assert_eq!(s.len(), n);
					if n > 0 {
						let tol = 64.0 * T::EPS;
						assert!(
							residual(
								aw.as_ref(),
								&s,
								ur.unwrap().as_ref(),
								false
							) <= tol
						);
						assert!(
							residual(
								aw.as_ref(),
								&s,
								ul.unwrap().as_ref(),
								true
							) <= tol
						);
					}
				}
				let (t, z, _) =
					T::schur(a.as_ref(), BalanceJob::Permute, true, Par::Seq)
						.unwrap();
				let z = z.unwrap();
				if n > 0 {
					close((&z * &t * z.adjoint()).as_ref(), a.as_ref());
				}
			}
		}
	}
	run::<f64>();
	run::<f32>();
	run::<c64>();
	run::<c32>();
}

/// A row-major input and strided eigenvector outputs give the results of the contiguous call: bit
/// for bit for the eigenvalues and a column-major output with a larger stride, to rounding for a
/// row-major output.
#[test]
fn strided_views() {
	let n = 10;
	let (_, a, _) = inputs::<c64>(500).into_iter().nth(8).unwrap();
	for job in JOBS {
		let params = Spec::new(EvdParams {
			balance: job,
			..auto!(c64)
		});
		let scratch = evd_scratch::<c64>(
			n,
			ComputeEigenvectors::Yes,
			ComputeEigenvectors::Yes,
			ParShape::Seq,
			params,
		);
		let run = |a: MatRef<'_, c64>,
		           mut ul: colmat::MatMut<'_, c64>,
		           mut ur: colmat::MatMut<'_, c64>| {
			let mut s = Diag::<c64>::zeros(n);
			evd_cplx(
				a,
				s.as_mut(),
				Some(ul.rb_mut()),
				Some(ur.rb_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(scratch)),
				params,
			)
			.unwrap();
			s
		};
		let (mut ul, mut ur) =
			(Mat::<c64>::zeros(n, n), Mat::<c64>::zeros(n, n));
		let s = run(a.as_ref(), ul.as_mut(), ur.as_mut());
		// the input as a transposed (row-major) view, the outputs inside larger matrices
		let at = a.transpose().to_owned();
		let mut big_l = Mat::<c64>::zeros(2 * n + 1, n + 3);
		let mut big_r = Mat::<c64>::zeros(n + 5, 2 * n);
		let s2 = run(
			at.transpose(),
			big_l.as_mut().submatrix_mut(1, 2, n, n),
			big_r.as_mut().transpose_mut().submatrix_mut(3, 1, n, n),
		);
		assert!(s == s2, "{job:?}");
		assert!(big_l.as_ref().submatrix(1, 2, n, n) == ul, "{job:?}");
		// a row-major output takes another matmul kernel: equal to rounding, not bit for bit
		close(
			big_r.as_ref().transpose().submatrix(3, 1, n, n),
			ur.as_ref(),
		);
	}
}

/// `Par::Team` agrees with `Par::Seq` (eigenvalues normwise, residuals at the same tolerance).
#[cfg(feature = "threadteam")]
#[test]
fn par_team_agrees_with_seq() {
	fn run<T: Scalar>(par: &mut Par<'_>) {
		for (label, a, _) in inputs::<T>(if T::EPS < 1e-10 { 500 } else { 50 })
		{
			let n = a.nrows();
			let aw = widen_mat(a.as_ref());
			let tol = 64.0 * n as f64 * T::EPS;
			for job in JOBS {
				let (s, _, ur) =
					T::evd(a.as_ref(), job, false, true, par.reborrow())
						.unwrap();
				assert!(
					residual(aw.as_ref(), &s, ur.unwrap().as_ref(), false)
						<= tol,
					"{label} {job:?}"
				);
				let (s_seq, _, _) =
					T::evd(a.as_ref(), job, false, true, Par::Seq).unwrap();
				assert!(
					spectrum_distance(&s, &s_seq)
						<= 1e3 * tol * norm(aw.as_ref()),
					"{label} {job:?}"
				);
			}
		}
	}
	colmat::team::with_team(2, |mut par| {
		run::<f64>(&mut par);
		run::<c64>(&mut par);
		run::<f32>(&mut par);
		run::<c32>(&mut par);
	});
}

/// A nonfinite input returns `NoConvergence` before any output is written, whatever the job.
#[test]
fn nonfinite_input_leaves_outputs_untouched() {
	let n = 4;
	for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
		for job in JOBS {
			let a = Mat::<c64>::from_fn(n, n, |i, j| {
				if (i, j) == (2, 1) {
					c64::new(bad, 0.0)
				} else {
					c64::new(sample(i, j), 0.0)
				}
			});
			let params = Spec::new(EvdParams {
				balance: job,
				..auto!(c64)
			});
			let sentinel = c64::new(42.0, -7.0);
			let mut s = Diag::<c64>::full(n, sentinel);
			let mut ul = Mat::<c64>::from_fn(n, n, |_, _| sentinel);
			let mut ur = Mat::<c64>::from_fn(n, n, |_, _| sentinel);
			let mut mem = MemBuffer::new(evd_scratch::<c64>(
				n,
				ComputeEigenvectors::Yes,
				ComputeEigenvectors::Yes,
				ParShape::Seq,
				params,
			));
			let r = evd_cplx(
				a.as_ref(),
				s.as_mut(),
				Some(ul.as_mut()),
				Some(ur.as_mut()),
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			);
			assert_eq!(r, Err(EvdError::NoConvergence));
			assert!((0..n).all(|i| s[i] == sentinel));
			assert!(ul == Mat::<c64>::from_fn(n, n, |_, _| sentinel));
			assert!(ur == Mat::<c64>::from_fn(n, n, |_, _| sentinel));

			let ar = Mat::<f64>::from_fn(n, n, |i, j| a[(i, j)].re);
			let (mut sr, mut si) =
				(Diag::<f64>::full(n, 42.0), Diag::<f64>::full(n, 42.0));
			let mut u = Mat::<f64>::from_fn(n, n, |_, _| 42.0);
			let rparams = Spec::new(EvdParams {
				balance: job,
				..auto!(f64)
			});
			let mut mem = MemBuffer::new(evd_scratch::<f64>(
				n,
				ComputeEigenvectors::No,
				ComputeEigenvectors::Yes,
				ParShape::Seq,
				rparams,
			));
			let r = evd_real(
				ar.as_ref(),
				sr.as_mut(),
				si.as_mut(),
				None,
				Some(u.as_mut()),
				Par::Seq,
				MemStack::new(&mut mem),
				rparams,
			);
			assert_eq!(r, Err(EvdError::NoConvergence));
			assert!((0..n).all(|i| sr[i] == 42.0 && si[i] == 42.0));
			assert!(u == Mat::<f64>::from_fn(n, n, |_, _| 42.0));
		}
		// the Schur driver with `Permute`
		let mut a = Mat::<c64>::from_fn(n, n, |i, j| {
			if (i, j) == (0, 3) {
				c64::new(0.0, bad)
			} else {
				c64::new(sample(i, j), 0.0)
			}
		});
		let a0 = a.clone();
		let params = Spec::new(SchurDecompParams {
			balance: BalanceJob::Permute,
			..auto!(c64)
		});
		let sentinel = c64::new(3.0, 3.0);
		let mut z = Mat::<c64>::from_fn(n, n, |_, _| sentinel);
		let mut w = Col::<c64>::from_fn(n, |_| sentinel);
		let r = schur_cplx(
			a.as_mut(),
			Some(z.as_mut()),
			w.as_mut(),
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(schur_scratch::<c64>(
				n,
				true,
				ParShape::Seq,
				params,
			))),
			params,
		);
		assert_eq!(r, Err(EvdError::NoConvergence));
		assert!((0..n).all(|j| {
			(0..n).all(|i| {
				a[(i, j)].re.to_bits() == a0[(i, j)].re.to_bits()
					&& a[(i, j)].im.to_bits() == a0[(i, j)].im.to_bits()
			})
		}));
		assert!(z == Mat::<c64>::from_fn(n, n, |_, _| sentinel));
		assert!((0..n).all(|i| w[i] == sentinel));
	}
}

//! Fixed-input tests for runtime `Option<usize>` overrides on [`SchurParams`]
//! and [`GeneralizedSchurParams`], and for the public default heuristics
//! (tensor4all/colmat-rs#134).

use core::sync::atomic::{AtomicUsize, Ordering};
use std::hint::black_box;

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
	self, ComputeEigenvectors, EvdParams, SchurParams,
	default_recommended_deflation_window, default_recommended_shift_count,
};
use colmat::linalg::gevd::{
	self, GeneralizedSchurParams,
	default_relative_cost_estimate_of_shift_chase_to_matmul,
};
use colmat::{Col, Mat, Par, ParShape, Spec, auto, c64};

fn sample(i: usize, j: usize) -> f64 {
	let mut x =
		(i as u64 + 7).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64 + 19);
	x ^= x >> 30;
	x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
	x ^= x >> 27;
	(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn real_matrix(n: usize) -> Mat<f64> {
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			1.5 + (i as f64) / (n as f64)
		} else {
			0.25 * sample(i, j)
		}
	})
}

fn cplx_matrix(n: usize) -> Mat<c64> {
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			c64::new(1.5 + (i as f64) / (n as f64), 0.1 * sample(j, i))
		} else {
			c64::new(0.2 * sample(i, j), 0.2 * sample(j + n, i + 3))
		}
	})
}

fn real_pencil(n: usize) -> (Mat<f64>, Mat<f64>) {
	let a = Mat::from_fn(n, n, |i, j| {
		if i == j {
			1.0 + i as f64 / n as f64
		} else if i == j + 1 {
			0.35
		} else if i < j {
			0.08 * sample(i, j)
		} else {
			0.0
		}
	});
	let b = Mat::from_fn(n, n, |i, j| {
		if i == j {
			2.0 + 0.1 * (i as f64) / (n as f64)
		} else if i < j {
			0.05 * sample(j, i)
		} else {
			0.0
		}
	});
	(a, b)
}

fn cplx_pencil(n: usize) -> (Mat<c64>, Mat<c64>) {
	let a = Mat::from_fn(n, n, |i, j| {
		if i == j {
			c64::new(1.0 + i as f64 / n as f64, 0.15 * sample(i, j))
		} else if i == j + 1 {
			c64::new(0.35, 0.05)
		} else if i < j {
			c64::new(0.08 * sample(i, j), 0.08 * sample(j + n, i))
		} else {
			c64::new(0.0, 0.0)
		}
	});
	let b = Mat::from_fn(n, n, |i, j| {
		if i == j {
			c64::new(2.0 + 0.1 * (i as f64) / (n as f64), 0.0)
		} else if i < j {
			c64::new(0.05 * sample(j, i), 0.05 * sample(i + n, j))
		} else {
			c64::new(0.0, 0.0)
		}
	});
	(a, b)
}

fn run_evd_real(
	a: &Mat<f64>,
	schur: SchurParams,
) -> (Col<f64>, Col<f64>, Mat<f64>) {
	let n = a.nrows();
	let mut evd_params: EvdParams = auto!(f64);
	evd_params.schur = schur;
	let params = Spec::new(evd_params);
	let mut s_re = Col::<f64>::zeros(n);
	let mut s_im = Col::<f64>::zeros(n);
	let mut u = Mat::<f64>::zeros(n, n);
	let req = evd::evd_scratch::<f64>(
		n,
		ComputeEigenvectors::No,
		ComputeEigenvectors::Yes,
		ParShape::Seq,
		params,
	);
	let mut mem = MemBuffer::new(req);
	evd::evd_real(
		a.as_ref(),
		s_re.as_diagonal_mut(),
		s_im.as_diagonal_mut(),
		None,
		Some(u.as_mut()),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.expect("evd_real should converge");
	assert!(
		(0..n).all(|i| s_re[i].is_finite() && s_im[i].is_finite()),
		"evd_real produced non-finite eigenvalues",
	);
	(s_re, s_im, u)
}

fn run_evd_cplx(a: &Mat<c64>, schur: SchurParams) -> (Col<c64>, Mat<c64>) {
	let n = a.nrows();
	let mut evd_params: EvdParams = auto!(c64);
	evd_params.schur = schur;
	let params = Spec::new(evd_params);
	let mut s = Col::<c64>::zeros(n);
	let mut u = Mat::<c64>::zeros(n, n);
	let req = evd::evd_scratch::<c64>(
		n,
		ComputeEigenvectors::No,
		ComputeEigenvectors::Yes,
		ParShape::Seq,
		params,
	);
	let mut mem = MemBuffer::new(req);
	evd::evd_cplx(
		a.as_ref(),
		s.as_diagonal_mut(),
		None,
		Some(u.as_mut()),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.expect("evd_cplx should converge");
	assert!(
		(0..n).all(|i| s[i].re.is_finite() && s[i].im.is_finite()),
		"evd_cplx produced non-finite eigenvalues",
	);
	(s, u)
}

type QzRealOutput = (
	Mat<f64>,
	Mat<f64>,
	Mat<f64>,
	Mat<f64>,
	Col<f64>,
	Col<f64>,
	Col<f64>,
);

fn run_qz_real(
	a0: &Mat<f64>,
	b0: &Mat<f64>,
	params: GeneralizedSchurParams,
) -> QzRealOutput {
	let n = a0.nrows();
	let mut a = a0.clone();
	let mut b = b0.clone();
	let mut q = Mat::<f64>::identity(n, n);
	let mut z = Mat::<f64>::identity(n, n);
	let mut ar = Col::<f64>::zeros(n);
	let mut ai = Col::<f64>::zeros(n);
	let mut beta = Col::<f64>::zeros(n);
	let req = gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
		n,
		ParShape::Seq,
		params,
	);
	let mut mem = MemBuffer::new(req);
	gevd::qz_real::hessenberg_to_qz(
		a.as_mut(),
		b.as_mut(),
		Some(q.as_mut()),
		Some(z.as_mut()),
		ar.as_mut(),
		ai.as_mut(),
		beta.as_mut(),
		ComputeEigenvectors::Yes,
		Par::Seq,
		params,
		MemStack::new(&mut mem),
	);
	let res_a = (a0 - &q * &a * z.transpose()).norm_max();
	let res_b = (b0 - &q * &b * z.transpose()).norm_max();
	assert!(res_a < 1e-10, "real QZ A residual too large: {res_a}");
	assert!(res_b < 1e-10, "real QZ B residual too large: {res_b}");
	assert!(
		(0..n)
			.all(|i| ar[i].is_finite() && ai[i].is_finite() && beta[i] != 0.0),
		"real QZ produced invalid eigenvalues",
	);
	(a, b, q, z, ar, ai, beta)
}

type QzCplxOutput =
	(Mat<c64>, Mat<c64>, Mat<c64>, Mat<c64>, Col<c64>, Col<c64>);

fn run_qz_cplx(
	a0: &Mat<c64>,
	b0: &Mat<c64>,
	params: GeneralizedSchurParams,
) -> QzCplxOutput {
	let n = a0.nrows();
	let mut a = a0.clone();
	let mut b = b0.clone();
	let mut q = Mat::<c64>::identity(n, n);
	let mut z = Mat::<c64>::identity(n, n);
	let mut alpha = Col::<c64>::zeros(n);
	let mut beta = Col::<c64>::zeros(n);
	let req = gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
		n,
		ParShape::Seq,
		params,
	);
	let mut mem = MemBuffer::new(req);
	gevd::qz_cplx::hessenberg_to_qz(
		a.as_mut(),
		b.as_mut(),
		Some(q.as_mut()),
		Some(z.as_mut()),
		alpha.as_mut(),
		beta.as_mut(),
		ComputeEigenvectors::Yes,
		Par::Seq,
		params,
		MemStack::new(&mut mem),
	);
	let res_a = (a0 - &q * &a * z.adjoint()).norm_max();
	let res_b = (b0 - &q * &b * z.adjoint()).norm_max();
	assert!(res_a < 1e-10, "complex QZ A residual too large: {res_a}");
	assert!(res_b < 1e-10, "complex QZ B residual too large: {res_b}");
	assert!(
		(0..n).all(|i| {
			alpha[i].re.is_finite()
				&& alpha[i].im.is_finite()
				&& beta[i].norm() > 0.0
		}),
		"complex QZ produced invalid eigenvalues",
	);
	(a, b, q, z, alpha, beta)
}

fn assert_f64_mat_bits_eq(lhs: &Mat<f64>, rhs: &Mat<f64>, what: &str) {
	assert_eq!(
		(lhs.nrows(), lhs.ncols()),
		(rhs.nrows(), rhs.ncols()),
		"{what}: shape"
	);
	for j in 0..lhs.ncols() {
		for i in 0..lhs.nrows() {
			assert_eq!(
				lhs[(i, j)].to_bits(),
				rhs[(i, j)].to_bits(),
				"{what}: entry ({i}, {j})"
			);
		}
	}
}

fn assert_c64_mat_bits_eq(lhs: &Mat<c64>, rhs: &Mat<c64>, what: &str) {
	assert_eq!(
		(lhs.nrows(), lhs.ncols()),
		(rhs.nrows(), rhs.ncols()),
		"{what}: shape"
	);
	for j in 0..lhs.ncols() {
		for i in 0..lhs.nrows() {
			assert_eq!(
				lhs[(i, j)].re.to_bits(),
				rhs[(i, j)].re.to_bits(),
				"{what}: entry ({i}, {j}) real part"
			);
			assert_eq!(
				lhs[(i, j)].im.to_bits(),
				rhs[(i, j)].im.to_bits(),
				"{what}: entry ({i}, {j}) imaginary part"
			);
		}
	}
}

fn assert_f64_col_bits_eq(lhs: &Col<f64>, rhs: &Col<f64>, what: &str) {
	assert_eq!(lhs.nrows(), rhs.nrows(), "{what}: length");
	for i in 0..lhs.nrows() {
		assert_eq!(lhs[i].to_bits(), rhs[i].to_bits(), "{what}: entry {i}");
	}
}

fn assert_c64_col_bits_eq(lhs: &Col<c64>, rhs: &Col<c64>, what: &str) {
	assert_eq!(lhs.nrows(), rhs.nrows(), "{what}: length");
	for i in 0..lhs.nrows() {
		assert_eq!(
			lhs[i].re.to_bits(),
			rhs[i].re.to_bits(),
			"{what}: entry {i} real part"
		);
		assert_eq!(
			lhs[i].im.to_bits(),
			rhs[i].im.to_bits(),
			"{what}: entry {i} imaginary part"
		);
	}
}

#[test]
fn public_defaults_are_callable_and_match_auto() {
	let sp: SchurParams = auto!(f64);
	let gsp: GeneralizedSchurParams = auto!(f64);

	assert_eq!(sp.shift_count, None);
	assert_eq!(sp.deflation_window, None);
	assert_eq!(gsp.shift_chase_cost, None);
	assert_eq!(gsp.shift_count, None);
	assert_eq!(gsp.deflation_window, None);

	for n in [10, 40, 100, 300, 1000, 4000, 8000] {
		assert_eq!(
			default_recommended_shift_count(n, n),
			(sp.recommended_shift_count)(n, n),
		);
		assert_eq!(
			default_recommended_deflation_window(n, n),
			(sp.recommended_deflation_window)(n, n),
		);
		assert_eq!(
			gevd::default_recommended_shift_count(n, n),
			default_recommended_shift_count(n, n),
		);
		assert_eq!(
			gevd::default_recommended_deflation_window(n, n),
			default_recommended_deflation_window(n, n),
		);
		assert_eq!(
			default_relative_cost_estimate_of_shift_chase_to_matmul(n, n),
			(gsp.relative_cost_estimate_of_shift_chase_to_matmul)(n, n),
		);
	}

	// Verify delegation pattern: override one size range, delegate the rest.
	extern "C" fn delegated_shifts(n: usize, nh: usize) -> usize {
		if n == 100 {
			16
		} else {
			default_recommended_shift_count(n, nh)
		}
	}
	assert_eq!(delegated_shifts(100, 100), 16);
	assert_eq!(
		delegated_shifts(40, 40),
		default_recommended_shift_count(40, 40)
	);
}

#[test]
fn none_overrides_reproduce_the_default_and_callback_paths_bit_for_bit() {
	let n = 54;
	let a_real = real_matrix(n);
	let a_cplx = cplx_matrix(n);

	// `auto!` and an explicit `None` are the same default path.
	let auto_schur: SchurParams = auto!(f64);
	let mut none_schur = auto_schur;
	none_schur.shift_count = None;
	none_schur.deflation_window = None;
	assert_eq!(none_schur.shift_count, None);
	assert_eq!(none_schur.deflation_window, None);

	let (ar0, ai0, u0) = run_evd_real(&a_real, auto_schur);
	let (ar1, ai1, u1) = run_evd_real(&a_real, none_schur);
	assert_f64_col_bits_eq(&ar0, &ar1, "real EVD eigenvalues (real)");
	assert_f64_col_bits_eq(&ai0, &ai1, "real EVD eigenvalues (imag)");
	assert_f64_mat_bits_eq(&u0, &u1, "real EVD eigenvectors");

	let (s0, v0) = run_evd_cplx(&a_cplx, auto_schur);
	let (s1, v1) = run_evd_cplx(&a_cplx, none_schur);
	assert_c64_col_bits_eq(&s0, &s1, "complex EVD eigenvalues");
	assert_c64_mat_bits_eq(&v0, &v1, "complex EVD eigenvectors");

	// `Some(v)` and the fn-pointer path agree bit for bit when the callback
	// returns the same value for every call, including recursive subproblems.
	extern "C" fn fixed_shift(_: usize, _: usize) -> usize {
		4
	}
	extern "C" fn fixed_window(_: usize, _: usize) -> usize {
		6
	}

	let mut via_fn = auto_schur;
	via_fn.blocking_threshold = 15;
	via_fn.recommended_shift_count = fixed_shift;
	via_fn.recommended_deflation_window = fixed_window;
	let mut via_override = via_fn;
	via_override.shift_count = Some(4);
	via_override.deflation_window = Some(6);
	assert_eq!(via_override.shift_count, Some(4));
	assert_eq!(via_override.deflation_window, Some(6));

	let (ar0, ai0, u0) = run_evd_real(&a_real, via_fn);
	let (ar1, ai1, u1) = run_evd_real(&a_real, via_override);
	assert_f64_col_bits_eq(
		&ar0,
		&ar1,
		"real EVD overridden eigenvalues (real)",
	);
	assert_f64_col_bits_eq(
		&ai0,
		&ai1,
		"real EVD overridden eigenvalues (imag)",
	);
	assert_f64_mat_bits_eq(&u0, &u1, "real EVD overridden eigenvectors");

	let (s0, v0) = run_evd_cplx(&a_cplx, via_fn);
	let (s1, v1) = run_evd_cplx(&a_cplx, via_override);
	assert_c64_col_bits_eq(&s0, &s1, "complex EVD overridden eigenvalues");
	assert_c64_mat_bits_eq(&v0, &v1, "complex EVD overridden eigenvectors");

	// QZ: explicit `None` equals the default heuristic, and each `Some(v)`
	// equals the fn-pointer path returning the same constant.
	let (qr_a, qr_b) = real_pencil(n);
	let (qc_a, qc_b) = cplx_pencil(n);
	let auto_qz: GeneralizedSchurParams = auto!(f64);
	let mut none_qz = auto_qz;
	none_qz.shift_chase_cost = None;
	none_qz.shift_count = None;
	none_qz.deflation_window = None;
	assert_eq!(none_qz.shift_chase_cost, None);
	assert_eq!(none_qz.shift_count, None);
	assert_eq!(none_qz.deflation_window, None);

	let (a0, b0, q0, z0, ar0, ai0, beta0) = run_qz_real(&qr_a, &qr_b, auto_qz);
	let (a1, b1, q1, z1, ar1, ai1, beta1) = run_qz_real(&qr_a, &qr_b, none_qz);
	assert_f64_mat_bits_eq(&a0, &a1, "real QZ A");
	assert_f64_mat_bits_eq(&b0, &b1, "real QZ B");
	assert_f64_mat_bits_eq(&q0, &q1, "real QZ Q");
	assert_f64_mat_bits_eq(&z0, &z1, "real QZ Z");
	assert_f64_col_bits_eq(&ar0, &ar1, "real QZ alphar");
	assert_f64_col_bits_eq(&ai0, &ai1, "real QZ alphai");
	assert_f64_col_bits_eq(&beta0, &beta1, "real QZ beta");

	let (a0, b0, q0, z0, alpha0, beta0) = run_qz_cplx(&qc_a, &qc_b, auto_qz);
	let (a1, b1, q1, z1, alpha1, beta1) = run_qz_cplx(&qc_a, &qc_b, none_qz);
	assert_c64_mat_bits_eq(&a0, &a1, "complex QZ A");
	assert_c64_mat_bits_eq(&b0, &b1, "complex QZ B");
	assert_c64_mat_bits_eq(&q0, &q1, "complex QZ Q");
	assert_c64_mat_bits_eq(&z0, &z1, "complex QZ Z");
	assert_c64_col_bits_eq(&alpha0, &alpha1, "complex QZ alpha");
	assert_c64_col_bits_eq(&beta0, &beta1, "complex QZ beta");

	extern "C" fn fixed_cost(_: usize, _: usize) -> usize {
		25
	}

	let mut qz_fn = auto_qz;
	qz_fn.blocking_threshold = 15;
	qz_fn.recommended_shift_count = fixed_shift;
	qz_fn.recommended_deflation_window = fixed_window;
	qz_fn.relative_cost_estimate_of_shift_chase_to_matmul = fixed_cost;
	let mut qz_override = qz_fn;
	qz_override.shift_count = Some(4);
	qz_override.deflation_window = Some(6);
	qz_override.shift_chase_cost = Some(25);
	assert_eq!(qz_override.shift_count, Some(4));
	assert_eq!(qz_override.deflation_window, Some(6));
	assert_eq!(qz_override.shift_chase_cost, Some(25));

	let (a0, b0, q0, z0, ar0, ai0, beta0) = run_qz_real(&qr_a, &qr_b, qz_fn);
	let (a1, b1, q1, z1, ar1, ai1, beta1) =
		run_qz_real(&qr_a, &qr_b, qz_override);
	assert_f64_mat_bits_eq(&a0, &a1, "real QZ overridden A");
	assert_f64_mat_bits_eq(&b0, &b1, "real QZ overridden B");
	assert_f64_mat_bits_eq(&q0, &q1, "real QZ overridden Q");
	assert_f64_mat_bits_eq(&z0, &z1, "real QZ overridden Z");
	assert_f64_col_bits_eq(&ar0, &ar1, "real QZ overridden alphar");
	assert_f64_col_bits_eq(&ai0, &ai1, "real QZ overridden alphai");
	assert_f64_col_bits_eq(&beta0, &beta1, "real QZ overridden beta");

	let (a0, b0, q0, z0, alpha0, beta0) = run_qz_cplx(&qc_a, &qc_b, qz_fn);
	let (a1, b1, q1, z1, alpha1, beta1) =
		run_qz_cplx(&qc_a, &qc_b, qz_override);
	assert_c64_mat_bits_eq(&a0, &a1, "complex QZ overridden A");
	assert_c64_mat_bits_eq(&b0, &b1, "complex QZ overridden B");
	assert_c64_mat_bits_eq(&q0, &q1, "complex QZ overridden Q");
	assert_c64_mat_bits_eq(&z0, &z1, "complex QZ overridden Z");
	assert_c64_col_bits_eq(&alpha0, &alpha1, "complex QZ overridden alpha");
	assert_c64_col_bits_eq(&beta0, &beta1, "complex QZ overridden beta");
}

#[test]
fn schur_shift_count_override_changes_scratch_and_bypasses_callback() {
	static CALLS: AtomicUsize = AtomicUsize::new(0);
	extern "C" fn counting_shifts(n: usize, nh: usize) -> usize {
		CALLS.fetch_add(1, Ordering::Relaxed);
		default_recommended_shift_count(n, nh)
	}
	extern "C" fn const_200(_: usize, _: usize) -> usize {
		200
	}

	let n_scratch = 20;
	let runtime_shifts = black_box(200usize);
	let base: SchurParams = auto!(f64);
	let mut overridden = base;
	overridden.shift_count = Some(runtime_shifts);
	assert_eq!(overridden.shift_count, Some(runtime_shifts));

	let mut via_fn = base;
	via_fn.recommended_shift_count = const_200;

	let base_req = evd::hessenberg_schur_scratch::<f64>(
		n_scratch,
		true,
		ParShape::Seq,
		Spec::new(base),
	);
	let overridden_req = evd::hessenberg_schur_scratch::<f64>(
		n_scratch,
		true,
		ParShape::Seq,
		Spec::new(overridden),
	);
	let via_fn_req = evd::hessenberg_schur_scratch::<f64>(
		n_scratch,
		true,
		ParShape::Seq,
		Spec::new(via_fn),
	);
	assert!(
		overridden_req.size_bytes() > base_req.size_bytes(),
		"shift_count override must grow multishift_qr_scratch: {} vs {}",
		overridden_req.size_bytes(),
		base_req.size_bytes(),
	);
	assert_eq!(overridden_req.size_bytes(), via_fn_req.size_bytes());

	let n = 24;
	let a_real = real_matrix(n);
	let a_cplx = cplx_matrix(n);
	let mut params: SchurParams = auto!(f64);
	params.blocking_threshold = 15;
	params.recommended_shift_count = counting_shifts;

	// With override set: callback must not be called.
	let runtime_ns = black_box(4usize);
	params.shift_count = Some(runtime_ns);
	assert_eq!(params.shift_count, Some(runtime_ns));
	CALLS.store(0, Ordering::Relaxed);
	run_evd_real(&a_real, params);
	run_evd_cplx(&a_cplx, params);
	assert_eq!(
		CALLS.load(Ordering::Relaxed),
		0,
		"recommended_shift_count must be bypassed when shift_count is Some",
	);

	// With override cleared: falls back to callback.
	params.shift_count = None;
	assert_eq!(params.shift_count, None);
	CALLS.store(0, Ordering::Relaxed);
	run_evd_real(&a_real, params);
	let after_real = CALLS.load(Ordering::Relaxed);
	assert!(
		after_real > 0,
		"real EVD must fall back to fn pointer when None"
	);
	CALLS.store(0, Ordering::Relaxed);
	run_evd_cplx(&a_cplx, params);
	let after_cplx = CALLS.load(Ordering::Relaxed);
	assert!(
		after_cplx > 0,
		"complex EVD must fall back to fn pointer when None",
	);
}

#[test]
fn schur_deflation_window_override_changes_aed_branch_and_bypasses_callback() {
	static WINDOW_CALLS: AtomicUsize = AtomicUsize::new(0);
	static MIN_SHIFT_DIM: AtomicUsize = AtomicUsize::new(usize::MAX);

	extern "C" fn counting_window(n: usize, nh: usize) -> usize {
		WINDOW_CALLS.fetch_add(1, Ordering::Relaxed);
		default_recommended_deflation_window(n, nh)
	}
	extern "C" fn recording_shifts(n: usize, nh: usize) -> usize {
		MIN_SHIFT_DIM.fetch_min(n, Ordering::Relaxed);
		default_recommended_shift_count(n, nh)
	}

	// n = 54 => nw_max = (54 - 3) / 3 = 17.
	// With blocking_threshold = 15:
	// - deflation_window = Some(10) keeps AED window jw = 10 < 15 (uses lahqr; no recursive multishift_qr).
	// - deflation_window = Some(16) sets AED window jw = 16 >= 15 (recursively calls multishift_qr at dim = 16).
	let n = 54;
	let a_cplx = cplx_matrix(n);
	let a_real = real_matrix(n);

	let mut params: SchurParams = auto!(f64);
	params.blocking_threshold = 15;
	params.recommended_deflation_window = counting_window;
	params.recommended_shift_count = recording_shifts;

	let small_win = black_box(10usize);
	params.deflation_window = Some(small_win);
	assert_eq!(params.deflation_window, Some(small_win));
	WINDOW_CALLS.store(0, Ordering::Relaxed);
	MIN_SHIFT_DIM.store(usize::MAX, Ordering::Relaxed);
	run_evd_cplx(&a_cplx, params);
	assert_eq!(WINDOW_CALLS.load(Ordering::Relaxed), 0);
	assert_eq!(
		MIN_SHIFT_DIM.load(Ordering::Relaxed),
		n,
		"window 10 < blocking_threshold 15 must not recurse into multishift_qr",
	);

	let large_win = black_box(16usize);
	params.deflation_window = Some(large_win);
	assert_eq!(params.deflation_window, Some(large_win));
	WINDOW_CALLS.store(0, Ordering::Relaxed);
	MIN_SHIFT_DIM.store(usize::MAX, Ordering::Relaxed);
	run_evd_cplx(&a_cplx, params);
	assert_eq!(WINDOW_CALLS.load(Ordering::Relaxed), 0);
	assert_eq!(
		MIN_SHIFT_DIM.load(Ordering::Relaxed),
		large_win,
		"window 16 >= blocking_threshold 15 must recurse into multishift_qr with dim = 16",
	);

	// Also check real EVD bypass and fallback.
	WINDOW_CALLS.store(0, Ordering::Relaxed);
	run_evd_real(&a_real, params);
	assert_eq!(WINDOW_CALLS.load(Ordering::Relaxed), 0);

	params.deflation_window = None;
	assert_eq!(params.deflation_window, None);
	WINDOW_CALLS.store(0, Ordering::Relaxed);
	run_evd_real(&a_real, params);
	assert!(WINDOW_CALLS.load(Ordering::Relaxed) > 0);
	WINDOW_CALLS.store(0, Ordering::Relaxed);
	run_evd_cplx(&a_cplx, params);
	assert!(WINDOW_CALLS.load(Ordering::Relaxed) > 0);
}

#[test]
fn qz_shift_count_override_changes_scratch_and_bypasses_callback() {
	static CALLS: AtomicUsize = AtomicUsize::new(0);
	extern "C" fn counting_shifts(n: usize, nh: usize) -> usize {
		CALLS.fetch_add(1, Ordering::Relaxed);
		default_recommended_shift_count(n, nh)
	}
	extern "C" fn const_64(_: usize, _: usize) -> usize {
		64
	}

	let n_scratch = 100;
	let runtime_shifts = black_box(64usize);
	let base: GeneralizedSchurParams = auto!(f64);
	let mut overridden = base;
	overridden.shift_count = Some(runtime_shifts);
	assert_eq!(overridden.shift_count, Some(runtime_shifts));

	let mut via_fn = base;
	via_fn.recommended_shift_count = const_64;

	let base_real = gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
		n_scratch,
		ParShape::Seq,
		base,
	);
	let ov_real = gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
		n_scratch,
		ParShape::Seq,
		overridden,
	);
	let fn_real = gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
		n_scratch,
		ParShape::Seq,
		via_fn,
	);
	assert!(ov_real.size_bytes() > base_real.size_bytes());
	assert_eq!(ov_real.size_bytes(), fn_real.size_bytes());

	let base_cplx = gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
		n_scratch,
		ParShape::Seq,
		base,
	);
	let ov_cplx = gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
		n_scratch,
		ParShape::Seq,
		overridden,
	);
	let fn_cplx = gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
		n_scratch,
		ParShape::Seq,
		via_fn,
	);
	assert!(ov_cplx.size_bytes() > base_cplx.size_bytes());
	assert_eq!(ov_cplx.size_bytes(), fn_cplx.size_bytes());

	let n = 24;
	let (ar, br) = real_pencil(n);
	let (ac, bc) = cplx_pencil(n);
	let mut params: GeneralizedSchurParams = auto!(f64);
	params.blocking_threshold = 15;
	params.recommended_shift_count = counting_shifts;

	let runtime_ns = black_box(4usize);
	params.shift_count = Some(runtime_ns);
	assert_eq!(params.shift_count, Some(runtime_ns));
	CALLS.store(0, Ordering::Relaxed);
	run_qz_real(&ar, &br, params);
	run_qz_cplx(&ac, &bc, params);
	assert_eq!(CALLS.load(Ordering::Relaxed), 0);

	params.shift_count = None;
	assert_eq!(params.shift_count, None);
	CALLS.store(0, Ordering::Relaxed);
	run_qz_real(&ar, &br, params);
	assert!(CALLS.load(Ordering::Relaxed) > 0);
	CALLS.store(0, Ordering::Relaxed);
	run_qz_cplx(&ac, &bc, params);
	assert!(CALLS.load(Ordering::Relaxed) > 0);
}

#[test]
fn qz_shift_chase_cost_override_changes_sweep_block_and_bypasses_callback() {
	static CALLS: AtomicUsize = AtomicUsize::new(0);
	extern "C" fn counting_cost(n: usize, nh: usize) -> usize {
		CALLS.fetch_add(1, Ordering::Relaxed);
		default_relative_cost_estimate_of_shift_chase_to_matmul(n, nh)
	}
	extern "C" fn const_1(_: usize, _: usize) -> usize {
		1
	}
	extern "C" fn const_10000(_: usize, _: usize) -> usize {
		10_000
	}

	let n_scratch = 100;
	let low_cost = black_box(1usize);
	let high_cost = black_box(10_000usize);

	let mut p_low: GeneralizedSchurParams = auto!(f64);
	p_low.shift_count = Some(60);
	p_low.shift_chase_cost = Some(low_cost);
	assert_eq!(p_low.shift_chase_cost, Some(low_cost));

	let mut p_high = p_low;
	p_high.shift_chase_cost = Some(high_cost);
	assert_eq!(p_high.shift_chase_cost, Some(high_cost));

	let mut p_low_fn = p_low;
	p_low_fn.shift_chase_cost = None;
	p_low_fn.relative_cost_estimate_of_shift_chase_to_matmul = const_1;

	let mut p_high_fn = p_high;
	p_high_fn.shift_chase_cost = None;
	p_high_fn.relative_cost_estimate_of_shift_chase_to_matmul = const_10000;

	let low_real = gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
		n_scratch,
		ParShape::Seq,
		p_low,
	);
	let high_real = gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
		n_scratch,
		ParShape::Seq,
		p_high,
	);
	assert!(
		high_real.size_bytes() > low_real.size_bytes(),
		"higher shift_chase_cost must enlarge QZ sweep block scratch (real): {} vs {}",
		high_real.size_bytes(),
		low_real.size_bytes(),
	);
	assert_eq!(
		low_real.size_bytes(),
		gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
			n_scratch,
			ParShape::Seq,
			p_low_fn,
		)
		.size_bytes(),
	);
	assert_eq!(
		high_real.size_bytes(),
		gevd::qz_real::hessenberg_to_qz_scratch::<f64>(
			n_scratch,
			ParShape::Seq,
			p_high_fn,
		)
		.size_bytes(),
	);

	let low_cplx = gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
		n_scratch,
		ParShape::Seq,
		p_low,
	);
	let high_cplx = gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
		n_scratch,
		ParShape::Seq,
		p_high,
	);
	assert!(
		high_cplx.size_bytes() > low_cplx.size_bytes(),
		"higher shift_chase_cost must enlarge QZ sweep block scratch (cplx): {} vs {}",
		high_cplx.size_bytes(),
		low_cplx.size_bytes(),
	);
	assert_eq!(
		low_cplx.size_bytes(),
		gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
			n_scratch,
			ParShape::Seq,
			p_low_fn,
		)
		.size_bytes(),
	);
	assert_eq!(
		high_cplx.size_bytes(),
		gevd::qz_cplx::hessenberg_to_qz_scratch::<c64>(
			n_scratch,
			ParShape::Seq,
			p_high_fn,
		)
		.size_bytes(),
	);

	let n = 24;
	let (ar, br) = real_pencil(n);
	let (ac, bc) = cplx_pencil(n);
	let mut params: GeneralizedSchurParams = auto!(f64);
	params.blocking_threshold = 15;
	params.relative_cost_estimate_of_shift_chase_to_matmul = counting_cost;

	let runtime_cost = black_box(25usize);
	params.shift_chase_cost = Some(runtime_cost);
	assert_eq!(params.shift_chase_cost, Some(runtime_cost));
	CALLS.store(0, Ordering::Relaxed);
	run_qz_real(&ar, &br, params);
	run_qz_cplx(&ac, &bc, params);
	assert_eq!(CALLS.load(Ordering::Relaxed), 0);

	params.shift_chase_cost = None;
	assert_eq!(params.shift_chase_cost, None);
	CALLS.store(0, Ordering::Relaxed);
	run_qz_real(&ar, &br, params);
	assert!(CALLS.load(Ordering::Relaxed) > 0);
	CALLS.store(0, Ordering::Relaxed);
	run_qz_cplx(&ac, &bc, params);
	assert!(CALLS.load(Ordering::Relaxed) > 0);
}

#[test]
fn qz_deflation_window_override_changes_aed_window_and_bypasses_callback() {
	static WINDOW_CALLS: AtomicUsize = AtomicUsize::new(0);
	static FIRST_SUB_DIM: AtomicUsize = AtomicUsize::new(0);

	extern "C" fn counting_window(n: usize, nh: usize) -> usize {
		WINDOW_CALLS.fetch_add(1, Ordering::Relaxed);
		default_recommended_deflation_window(n, nh)
	}
	extern "C" fn recording_shifts(n: usize, nh: usize) -> usize {
		// Record the first AED recursive subproblem dimension (< 30).
		if n < 30 {
			let _ = FIRST_SUB_DIM.compare_exchange(
				0,
				n,
				Ordering::Relaxed,
				Ordering::Relaxed,
			);
		}
		default_recommended_shift_count(n, nh)
	}

	// n = 30, blocking_threshold = 15 => nw_max = 10 (real) / 9 (cplx).
	// Setting deflation_window to 4 vs 8 directly sets the AED subproblem size.
	let n = 30;
	let (ar, br) = real_pencil(n);
	let (ac, bc) = cplx_pencil(n);

	let mut params: GeneralizedSchurParams = auto!(f64);
	params.blocking_threshold = 15;
	params.recommended_deflation_window = counting_window;
	params.recommended_shift_count = recording_shifts;

	for window in [black_box(4usize), black_box(8usize)] {
		params.deflation_window = Some(window);
		assert_eq!(params.deflation_window, Some(window));

		WINDOW_CALLS.store(0, Ordering::Relaxed);
		FIRST_SUB_DIM.store(0, Ordering::Relaxed);
		run_qz_real(&ar, &br, params);
		assert_eq!(WINDOW_CALLS.load(Ordering::Relaxed), 0);
		assert_eq!(
			FIRST_SUB_DIM.load(Ordering::Relaxed),
			window,
			"real QZ AED window must match deflation_window override",
		);

		WINDOW_CALLS.store(0, Ordering::Relaxed);
		FIRST_SUB_DIM.store(0, Ordering::Relaxed);
		run_qz_cplx(&ac, &bc, params);
		assert_eq!(WINDOW_CALLS.load(Ordering::Relaxed), 0);
		assert_eq!(
			FIRST_SUB_DIM.load(Ordering::Relaxed),
			window,
			"complex QZ AED window must match deflation_window override",
		);
	}

	// Clearing override falls back to the fn pointer.
	params.deflation_window = None;
	assert_eq!(params.deflation_window, None);
	WINDOW_CALLS.store(0, Ordering::Relaxed);
	run_qz_real(&ar, &br, params);
	assert!(WINDOW_CALLS.load(Ordering::Relaxed) > 0);
	WINDOW_CALLS.store(0, Ordering::Relaxed);
	run_qz_cplx(&ac, &bc, params);
	assert!(WINDOW_CALLS.load(Ordering::Relaxed) > 0);
}

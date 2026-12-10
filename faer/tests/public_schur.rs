//! Public contract and numerical tests for the `?GEES`-shaped Schur drivers
//! `schur_scratch`, `schur_real`, and `schur_cplx` (tensor4all/colmat-rs#345).
mod common;
use colmat::ColRef;
use colmat::linalg::evd::*;
use colmat::prelude::{Reborrow, ReborrowMut};
use common::*;

/// Deterministic LCG (matches the probe in colmat-rs#345 comment 2).
struct Lcg(u64);
impl Lcg {
	fn new(seed: u64) -> Self {
		Self(seed)
	}

	fn next_f64(&mut self) -> f64 {
		self.0 = self
			.0
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
	}
}

/// Scale-safe Schur-form check: verifies strict zeros below the triangle and
/// standardized 2x2 blocks without forming `b * c`, which underflows to 0.0
/// when `|b|, |c| < sqrt(min_positive)` (e.g. at `2^-960`).
fn check_schur_structure<T: ComplexField>(t: MatRef<'_, T>, real: bool) {
	let n = t.nrows();
	for j in 0..n {
		for i in j + if real { 2 } else { 1 }..n {
			assert_eq!(
				t[(i, j)],
				zero(),
				"nonzero below Schur band at ({i},{j})"
			);
		}
		if real && j + 1 < n && t[(j + 1, j)] != zero() {
			assert_eq!(
				t[(j, j)],
				t[(j + 1, j + 1)],
				"2x2 block diagonals differ at {j}"
			);
			let b = t[(j, j + 1)].real();
			let c = t[(j + 1, j)].real();
			assert!(
				b != zero() && (b > zero()) != (c > zero()),
				"2x2 block off-diagonals at {j} do not have opposite signs: b={b:?}, c={c:?}"
			);
			if j + 2 < n {
				assert_eq!(
					t[(j + 2, j + 1)],
					zero(),
					"consecutive subdiagonals at {j}"
				);
			}
		}
	}
}

fn check_real_eigenvalues<T: RealField>(
	t: MatRef<'_, T>,
	wr: ColRef<'_, T>,
	wi: ColRef<'_, T>,
	scale_norm: T,
) {
	let n = t.nrows();
	let tol = tolerance::<T>(n) * scale_norm.fmax(min_positive::<T>());
	let mut j = 0;
	while j < n {
		assert!(
			(&wr[j] - &t[(j, j)]).abs() <= tol,
			"wr[{j}]={:?} != t[({j},{j})]={:?} (tol={tol:?})",
			wr[j],
			t[(j, j)]
		);
		if j + 1 < n && t[(j + 1, j)] != zero() {
			assert_eq!(t[(j, j)], t[(j + 1, j + 1)]);
			assert!(
				t[(j, j + 1)] != zero()
					&& (t[(j, j + 1)] > zero()) != (t[(j + 1, j)] > zero())
			);
			let im = t[(j, j + 1)].abs().sqrt() * t[(j + 1, j)].abs().sqrt();
			assert!(wi[j] > zero() && wi[j + 1] < zero());
			assert!(
				(&wi[j] - &im).abs() <= tol,
				"wi[{j}]={:?} != sqrt(|b||c|)={im:?} (tol={tol:?})",
				wi[j]
			);
			assert_eq!(wi[j], -&wi[j + 1]);
			assert_eq!(wr[j], wr[j + 1]);
			j += 2;
		} else {
			assert_eq!(wi[j], zero());
			j += 1;
		}
	}
}

fn check_cplx_eigenvalues<T: ComplexField>(
	t: MatRef<'_, T>,
	w: ColRef<'_, T>,
	scale_norm: T::Real,
) {
	let n = t.nrows();
	let tol = tolerance::<T>(n) * scale_norm.fmax(min_positive::<T::Real>());
	for j in 0..n {
		assert!(
			(&w[j] - &t[(j, j)]).abs() <= tol,
			"w[{j}]={:?} != t[({j},{j})]={:?} (tol={tol:?})",
			w[j],
			t[(j, j)]
		);
	}
}

/// Checks `schur_real` on `a`, measuring backward error on `a / s` and `t / s`
/// so extreme power-of-two scales do not overflow/underflow the residual norm.
fn verify_real_scaled<T: RealField>(
	base: MatRef<'_, T>,
	scale: T,
	factor_bound: f64,
	label: &str,
) {
	let n = base.nrows();
	let a = Mat::<T>::from_fn(n, n, |i, j| &base[(i, j)] * &scale);
	let mut t = a.clone();
	let mut z = Mat::<T>::from_fn(n, n, |_, _| nan());
	let mut wr = Col::<T>::from_fn(n, |_| nan());
	let mut wi = Col::<T>::from_fn(n, |_| nan());
	let req = schur_scratch::<T>(n, true, ParShape::Seq, Default::default());
	let mut mem = MemBuffer::new(req);
	schur_real(
		t.as_mut(),
		Some(z.as_mut()),
		wr.as_mut(),
		wi.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap_or_else(|e| panic!("{label}: unexpected error {e:?}"));

	check_schur_structure(t.as_ref(), true);

	let inv = scale.recip();
	let t_unscaled = Mat::<T>::from_fn(n, n, |i, j| &t[(i, j)] * &inv);
	schur_form(t_unscaled.as_ref(), true);
	let res = (base - &z * &t_unscaled * z.transpose()).norm_l2();
	let anrm = base.norm_l2().fmax(one::<T>());
	let bound = from_f64::<T>(factor_bound * n.max(1) as f64) * eps::<T>();
	let rel = &res / &anrm;
	assert!(
		rel.is_finite() && rel <= bound,
		"{label}: backward error {rel:?} > bound {bound:?}",
	);

	let orth = (z.transpose() * &z - Mat::<T>::identity(n, n)).norm_l2();
	assert!(
		orth.is_finite() && orth <= bound,
		"{label}: orthogonality error {orth:?} > bound {bound:?}"
	);

	let wr_u = Col::<T>::from_fn(n, |i| &wr[i] * &inv);
	let wi_u = Col::<T>::from_fn(n, |i| &wi[i] * &inv);
	check_real_eigenvalues(
		t_unscaled.as_ref(),
		wr_u.as_ref(),
		wi_u.as_ref(),
		anrm,
	);
}

fn verify_cplx_scaled<T: ComplexField>(
	base: MatRef<'_, T>,
	scale: T::Real,
	factor_bound: f64,
	label: &str,
) {
	let n = base.nrows();
	let a = Mat::<T>::from_fn(n, n, |i, j| base[(i, j)].mul_real(&scale));
	let mut t = a.clone();
	let mut z = Mat::<T>::from_fn(n, n, |_, _| nan());
	let mut w = Col::<T>::from_fn(n, |_| nan());
	let req = schur_scratch::<T>(n, true, ParShape::Seq, Default::default());
	let mut mem = MemBuffer::new(req);
	schur_cplx(
		t.as_mut(),
		Some(z.as_mut()),
		w.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap_or_else(|e| panic!("{label}: unexpected error {e:?}"));

	schur_form(t.as_ref(), false);

	let inv = scale.recip();
	let t_unscaled = Mat::<T>::from_fn(n, n, |i, j| t[(i, j)].mul_real(&inv));
	let res = (base - &z * &t_unscaled * z.adjoint()).norm_l2();
	let anrm = base.norm_l2().fmax(one::<T::Real>());
	let bound =
		from_f64::<T::Real>(factor_bound * n.max(1) as f64) * eps::<T::Real>();
	let rel = &res / &anrm;
	assert!(
		rel.is_finite() && rel <= bound,
		"{label}: backward error {rel:?} > bound {bound:?}",
	);

	let orth = (z.adjoint() * &z - Mat::<T>::identity(n, n)).norm_l2();
	assert!(
		orth.is_finite() && orth <= bound,
		"{label}: unitarity error {orth:?} > bound {bound:?}"
	);

	let w_u = Col::<T>::from_fn(n, |i| w[i].mul_real(&inv));
	check_cplx_eigenvalues(t_unscaled.as_ref(), w_u.as_ref(), anrm);
}

#[test]
fn scaling_range_f64_and_c64() {
	// Fixed sequence matching colmat-rs#345 comment 2, covering 2^-1000 .. 2^1021
	// (including the 2^-960 bug case).
	let mut rng = Lcg::new(12345);
	for n in [1usize, 2, 4, 10, 30] {
		let base_r = Mat::<f64>::from_fn(n, n, |_, _| rng.next_f64());
		let base_c = Mat::<c64>::from_fn(n, n, |_, _| {
			c64::new(rng.next_f64(), rng.next_f64())
		});
		for exp in [-1000, -990, -960, -500, 0, 500, 1020, 1021] {
			let s = 2.0f64.powi(exp);
			verify_real_scaled(
				base_r.as_ref(),
				s,
				60.0,
				&format!("f64 n={n} s=2^{exp}"),
			);
			verify_cplx_scaled(
				base_c.as_ref(),
				s,
				60.0,
				&format!("c64 n={n} s=2^{exp}"),
			);
		}
	}
	// Subnormal inputs: entries below f64::MIN_POSITIVE = 2^-1022.
	let mut rng = Lcg::new(98765);
	let n = 4;
	let base_r = Mat::<f64>::from_fn(n, n, |_, _| rng.next_f64());
	let base_c = Mat::<c64>::from_fn(n, n, |_, _| {
		c64::new(rng.next_f64(), rng.next_f64())
	});
	// At 2^-1040 entries have ~34 bits of significand (~1e-10 relative accuracy).
	let s = 2.0f64.powi(-1040);
	let a_r = Mat::<f64>::from_fn(n, n, |i, j| base_r[(i, j)] * s);
	let mut t_r = a_r.clone();
	let mut z_r = Mat::<f64>::zeros(n, n);
	let (mut wr, mut wi) = (Col::<f64>::zeros(n), Col::<f64>::zeros(n));
	let mut mem = MemBuffer::new(schur_scratch::<f64>(
		n,
		true,
		ParShape::Seq,
		Default::default(),
	));
	schur_real(
		t_r.as_mut(),
		Some(z_r.as_mut()),
		wr.as_mut(),
		wi.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap();
	check_schur_structure(t_r.as_ref(), true);
	unitary(z_r.as_ref());
	let inv_half = 2.0f64.powi(520);
	let a_u =
		Mat::<f64>::from_fn(n, n, |i, j| (a_r[(i, j)] * inv_half) * inv_half);
	let t_u =
		Mat::<f64>::from_fn(n, n, |i, j| (t_r[(i, j)] * inv_half) * inv_half);
	let rel_r =
		(&a_u - &z_r * &t_u * z_r.transpose()).norm_l2() / a_u.norm_l2();
	assert!(
		rel_r < 1e-8,
		"f64 subnormal backward error too large: {rel_r:e}"
	);

	let a_c = Mat::<c64>::from_fn(n, n, |i, j| base_c[(i, j)] * s);
	let mut t_c = a_c.clone();
	let mut z_c = Mat::<c64>::zeros(n, n);
	let mut w = Col::<c64>::zeros(n);
	let mut mem = MemBuffer::new(schur_scratch::<c64>(
		n,
		true,
		ParShape::Seq,
		Default::default(),
	));
	schur_cplx(
		t_c.as_mut(),
		Some(z_c.as_mut()),
		w.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap();
	schur_form(t_c.as_ref(), false);
	unitary(z_c.as_ref());
	let a_u =
		Mat::<c64>::from_fn(n, n, |i, j| (a_c[(i, j)] * inv_half) * inv_half);
	let t_u =
		Mat::<c64>::from_fn(n, n, |i, j| (t_c[(i, j)] * inv_half) * inv_half);
	let rel_c = (&a_u - &z_c * &t_u * z_c.adjoint()).norm_l2() / a_u.norm_l2();
	assert!(
		rel_c < 1e-8,
		"c64 subnormal backward error too large: {rel_c:e}"
	);
}

#[test]
fn scaling_range_f32_and_c32() {
	let mut rng = Lcg::new(54321);
	for n in [4usize, 10, 20] {
		let base_r = Mat::<f32>::from_fn(n, n, |_, _| rng.next_f64() as f32);
		let base_c = Mat::<c32>::from_fn(n, n, |_, _| {
			c32::new(rng.next_f64() as f32, rng.next_f64() as f32)
		});
		for exp in [-120, -110, -90, -50, 0, 50, 120, 124] {
			let s = 2.0f32.powi(exp);
			verify_real_scaled(
				base_r.as_ref(),
				s,
				60.0,
				&format!("f32 n={n} s=2^{exp}"),
			);
			verify_cplx_scaled(
				base_c.as_ref(),
				s,
				60.0,
				&format!("c32 n={n} s=2^{exp}"),
			);
		}
	}
}

#[test]
fn real_standardized_2x2_blocks_and_spectrum() {
	fn run<T: RealField>(exps: &[i32], to_f64: fn(T) -> f64) {
		// Similarity-transformed matrix with exact known eigenvalues:
		// real -3.0, conjugate pair 1.0 ± 2.5i, conjugate pair -0.5 ± 4.0i, real 2.0.
		let block = Mat::<T>::from_fn(6, 6, |i, j| {
			let v = match (i, j) {
				(0, 0) => -3.0,
				(1, 1) => 1.0,
				(1, 2) => 5.0,
				(2, 1) => -1.25,
				(2, 2) => 1.0,
				(3, 3) => -0.5,
				(3, 4) => 2.0,
				(4, 3) => -8.0,
				(4, 4) => -0.5,
				(5, 5) => 2.0,
				_ if i < j => 0.3 * sample(i, j),
				_ => 0.0,
			};
			from_f64(v)
		});
		// Apply a deterministic orthogonal similarity so the input is dense.
		let u = {
			let mut q = Mat::<T>::identity(6, 6);
			for (p, r, theta) in [
				(0, 3, 0.7f64),
				(1, 4, -1.1),
				(2, 5, 0.9),
				(0, 2, 0.4),
				(3, 5, -0.6),
			] {
				let (s, c) = theta.sin_cos();
				let (s, c) = (from_f64::<T>(s), from_f64::<T>(c));
				for i in 0..6 {
					let qp = q[(i, p)].copy();
					let qr = q[(i, r)].copy();
					q[(i, p)] = &c * &qp - &s * &qr;
					q[(i, r)] = &s * &qp + &c * &qr;
				}
			}
			q
		};
		let dense = &u * &block * u.transpose();

		let mut expected = [
			(-3.0f64, 0.0f64),
			(1.0, 2.5),
			(1.0, -2.5),
			(-0.5, 4.0),
			(-0.5, -4.0),
			(2.0, 0.0),
		];
		expected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));

		for &exp in exps {
			let scale = from_f64::<T>(2.0f64.powi(exp));
			let inv = scale.recip();
			let a = Mat::<T>::from_fn(6, 6, |i, j| &dense[(i, j)] * &scale);
			let mut t = a.clone();
			let mut z = Mat::<T>::zeros(6, 6);
			let (mut wr, mut wi) = (Col::<T>::zeros(6), Col::<T>::zeros(6));
			let mut mem = MemBuffer::new(schur_scratch::<T>(
				6,
				true,
				ParShape::Seq,
				Default::default(),
			));
			schur_real(
				t.as_mut(),
				Some(z.as_mut()),
				wr.as_mut(),
				wi.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				Default::default(),
			)
			.unwrap();

			// Verify standardized 2x2 blocks directly on `t`.
			check_schur_structure(t.as_ref(), true);
			let mut blocks_2x2 = 0usize;
			let mut j = 0;
			while j < 6 {
				if j + 1 < 6 && t[(j + 1, j)] != zero() {
					blocks_2x2 += 1;
					assert_eq!(t[(j, j)], t[(j + 1, j + 1)]);
					assert!(
						t[(j, j + 1)] != zero()
							&& (t[(j, j + 1)] > zero())
								!= (t[(j + 1, j)] > zero())
					);
					assert!(wi[j] > zero());
					assert_eq!(wi[j + 1], -&wi[j]);
					j += 2;
				} else {
					assert_eq!(wi[j], zero());
					j += 1;
				}
			}
			assert_eq!(blocks_2x2, 2, "expected two standardized 2x2 blocks");

			// Compare unscaled spectrum against exact known eigenvalues.
			let mut got: Vec<(f64, f64)> = (0..6)
				.map(|i| (to_f64(&wr[i] * &inv), to_f64(&wi[i] * &inv)))
				.collect();
			got.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
			let eig_tol = 1e3 * to_f64(eps::<T>());
			for (g, e) in got.iter().zip(expected.iter()) {
				assert!(
					(g.0 - e.0).abs() <= eig_tol
						&& (g.1 - e.1).abs() <= eig_tol,
					"exp={exp}: eigenvalue mismatch got={g:?} expected={e:?}"
				);
			}
		}
	}
	run::<f64>(&[-960, 0, 1000], |x| x);
	run::<f32>(&[-100, 0, 100], |x| x as f64);
}

fn check_structured_real<T: RealField>(a: MatRef<'_, T>, label: &str) {
	let n = a.nrows();
	let mut t = a.to_owned();
	let mut z = Mat::<T>::from_fn(n, n, |_, _| nan());
	let (mut wr, mut wi) = (Col::<T>::zeros(n), Col::<T>::zeros(n));
	let mut mem = MemBuffer::new(schur_scratch::<T>(
		n,
		true,
		ParShape::Seq,
		Default::default(),
	));
	schur_real(
		t.as_mut(),
		Some(z.as_mut()),
		wr.as_mut(),
		wi.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap_or_else(|e| panic!("{label}: unexpected error {e:?}"));
	close((&z * &t * z.transpose()).as_ref(), a);
	unitary(z.as_ref());
	schur_form(t.as_ref(), true);
	check_real_eigenvalues(
		t.as_ref(),
		wr.as_ref(),
		wi.as_ref(),
		a.norm_l2().fmax(one::<T>()),
	);
}

fn check_structured_cplx<T: ComplexField>(a: MatRef<'_, T>, label: &str) {
	let n = a.nrows();
	let mut t = a.to_owned();
	let mut z = Mat::<T>::from_fn(n, n, |_, _| nan());
	let mut w = Col::<T>::zeros(n);
	let mut mem = MemBuffer::new(schur_scratch::<T>(
		n,
		true,
		ParShape::Seq,
		Default::default(),
	));
	schur_cplx(
		t.as_mut(),
		Some(z.as_mut()),
		w.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap_or_else(|e| panic!("{label}: unexpected error {e:?}"));
	close((&z * &t * z.adjoint()).as_ref(), a);
	unitary(z.as_ref());
	schur_form(t.as_ref(), false);
	check_cplx_eigenvalues(
		t.as_ref(),
		w.as_ref(),
		a.norm_l2().fmax(one::<T::Real>()),
	);
}

#[test]
fn structured_inputs_real() {
	fn run<T: RealField>() {
		let n = 12;
		// 1. Diagonal (distinct)
		let diag = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				from_f64((i as f64) - 5.5)
			} else {
				zero()
			}
		});
		check_structured_real(diag.as_ref(), "real diagonal");

		// 2. Diagonal with repeated eigenvalues
		let diag_rep = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				from_f64((i / 3) as f64 + 1.0)
			} else {
				zero()
			}
		});
		check_structured_real(diag_rep.as_ref(), "real diagonal repeated");

		// 3. Upper triangular & lower triangular
		let upper = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				from_f64(1.0 + i as f64)
			} else if i < j {
				from_f64(sample(i, j))
			} else {
				zero()
			}
		});
		check_structured_real(upper.as_ref(), "real upper triangular");
		let lower = upper.transpose().to_owned();
		check_structured_real(lower.as_ref(), "real lower triangular");

		// 4. Block-triangular (2x2 complex-conjugate and 3x3 blocks)
		let block_tri = Mat::<T>::from_fn(9, 9, |i, j| {
			let v = if i < 2 && j < 2 {
				[[1.0, 2.0], [-2.0, 1.0]][i][j]
			} else if (2..5).contains(&i) && (2..5).contains(&j) {
				[[3.0, 1.0, -0.5], [0.5, 2.0, 1.5], [-1.0, -0.5, 2.5]][i - 2]
					[j - 2]
			} else if (5..7).contains(&i) && (5..7).contains(&j) {
				[[-2.0, 3.0], [-1.0, -2.0]][i - 5][j - 5]
			} else if (7..9).contains(&i) && (7..9).contains(&j) {
				[[4.0, 0.5], [0.0, 4.0]][i - 7][j - 7]
			} else if i < j {
				0.2 * sample(i, j)
			} else {
				0.0
			};
			from_f64(v)
		});
		check_structured_real(block_tri.as_ref(), "real block-triangular");

		// 5. Repeated eigenvalues: Jordan block 2I + N and near-Jordan
		let jordan = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				from_f64(2.0)
			} else if j == i + 1 {
				one()
			} else {
				zero()
			}
		});
		check_structured_real(jordan.as_ref(), "real Jordan");
		let near_jordan = Mat::<T>::from_fn(n, n, |i, j| {
			&jordan[(i, j)] + from_f64::<T>(1e-5 * sample(i, j))
		});
		check_structured_real(near_jordan.as_ref(), "real near-Jordan");

		// 6. Grcar matrix
		let grcar = Mat::<T>::from_fn(10, 10, |i, j| {
			let v = if i == j + 1 {
				-1.0
			} else if j >= i && j <= i + 3 {
				1.0
			} else {
				0.0
			};
			from_f64(v)
		});
		check_structured_real(grcar.as_ref(), "real Grcar");

		// 7. Zero matrix
		let z = Mat::<T>::zeros(n, n);
		check_structured_real(z.as_ref(), "real zero");
	}
	run::<f64>();
	run::<f32>();
}

#[test]
fn structured_inputs_complex() {
	fn run<T: ComplexField>(make: fn(f64, f64) -> T) {
		let n = 12;
		// 1. Issue #345 pole-sum diagonal
		let pole_diag = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				let e = (core::f64::consts::PI * (2 * i + 1) as f64
					/ (2 * n) as f64)
					.cos();
				let g = 10.0f64.powf(-3.0 + 3.0 * i as f64 / (n - 1) as f64);
				make(e, -g)
			} else {
				zero()
			}
		});
		check_structured_cplx(pole_diag.as_ref(), "cplx pole diagonal");

		// 2. Diagonal with repeated complex eigenvalues
		let diag_rep = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				make((i / 3) as f64 + 1.0, -0.5 * ((i / 3) as f64))
			} else {
				zero()
			}
		});
		check_structured_cplx(diag_rep.as_ref(), "cplx diagonal repeated");

		// 3. Upper and lower triangular
		let upper = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				make(1.0 + i as f64, -0.25 * i as f64)
			} else if i < j {
				make(sample(i, j), sample(j + 1, i))
			} else {
				zero()
			}
		});
		check_structured_cplx(upper.as_ref(), "cplx upper triangular");
		let lower = upper.adjoint().to_owned();
		check_structured_cplx(lower.as_ref(), "cplx lower triangular");

		// 4. Block-triangular
		let block_tri = Mat::<T>::from_fn(9, 9, |i, j| {
			let b = |idx: usize| match idx {
				0..=1 => 0,
				2..=4 => 1,
				5..=6 => 2,
				_ => 3,
			};
			if b(i) == b(j) {
				make(
					sample(i + 3, j + 5)
						+ if i == j { (b(i) + 1) as f64 } else { 0.0 },
					sample(j + 7, i + 2),
				)
			} else if b(i) < b(j) {
				make(0.2 * sample(i, j), 0.2 * sample(j, i))
			} else {
				zero()
			}
		});
		check_structured_cplx(block_tri.as_ref(), "cplx block-triangular");

		// 5. Repeated eigenvalues: Jordan block and near-Jordan
		let jordan = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				make(2.0, -1.0)
			} else if j == i + 1 {
				make(1.0, 0.0)
			} else {
				zero()
			}
		});
		check_structured_cplx(jordan.as_ref(), "cplx Jordan");
		let near_jordan = Mat::<T>::from_fn(n, n, |i, j| {
			&jordan[(i, j)] + make(1e-5 * sample(i, j), 1e-5 * sample(j, i))
		});
		check_structured_cplx(near_jordan.as_ref(), "cplx near-Jordan");

		// 6. Grcar matrix with complex diagonal shift
		let grcar = Mat::<T>::from_fn(10, 10, |i, j| {
			if i == j + 1 {
				make(-1.0, 0.0)
			} else if i == j {
				make(1.0, 0.25)
			} else if j > i && j <= i + 3 {
				make(1.0, 0.0)
			} else {
				zero()
			}
		});
		check_structured_cplx(grcar.as_ref(), "cplx Grcar");

		// 7. Zero matrix
		let z = Mat::<T>::zeros(n, n);
		check_structured_cplx(z.as_ref(), "cplx zero");
	}
	run::<c64>(c64::new);
	run::<c32>(|r, i| c32::new(r as f32, i as f32));
}

#[test]
fn z_none_matches_z_some_and_edge_sizes() {
	fn run_real<T: RealField>() {
		for n in [0usize, 1, 2, 3, 8, 17] {
			let a = Mat::<T>::from_fn(n, n, |i, j| from_f64(sample(i, j)));
			let req_with =
				schur_scratch::<T>(n, true, ParShape::Seq, Default::default());
			let req_without =
				schur_scratch::<T>(n, false, ParShape::Seq, Default::default());
			if n <= 1 {
				assert_eq!(req_with.size_bytes(), 0);
				assert_eq!(req_without.size_bytes(), 0);
			}
			let mut t1 = a.clone();
			let mut z1 = Mat::<T>::from_fn(n, n, |_, _| nan());
			let (mut wr1, mut wi1) = (
				Col::<T>::from_fn(n, |_| nan()),
				Col::<T>::from_fn(n, |_| nan()),
			);
			let mut mem1 = MemBuffer::new(req_with);
			schur_real(
				t1.as_mut(),
				Some(z1.as_mut()),
				wr1.as_mut(),
				wi1.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem1),
				Default::default(),
			)
			.unwrap();

			let mut t2 = a.clone();
			let (mut wr2, mut wi2) = (
				Col::<T>::from_fn(n, |_| nan()),
				Col::<T>::from_fn(n, |_| nan()),
			);
			let mut mem2 = MemBuffer::new(req_without);
			schur_real(
				t2.as_mut(),
				None,
				wr2.as_mut(),
				wi2.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem2),
				Default::default(),
			)
			.unwrap();

			assert_eq!(t1, t2, "real n={n}: Z=None T differs from Z=Some");
			assert_eq!(wr1, wr2, "real n={n}: Z=None wr differs from Z=Some");
			assert_eq!(wi1, wi2, "real n={n}: Z=None wi differs from Z=Some");
			if n > 0 {
				close((&z1 * &t1 * z1.transpose()).as_ref(), a.as_ref());
				unitary(z1.as_ref());
				schur_form(t1.as_ref(), true);
			}
		}
	}
	fn run_cplx<T: ComplexField>(make: fn(f64, f64) -> T) {
		for n in [0usize, 1, 2, 3, 8, 17] {
			let a = Mat::<T>::from_fn(n, n, |i, j| {
				make(sample(i, j), sample(j + 1, i))
			});
			let req_with =
				schur_scratch::<T>(n, true, ParShape::Seq, Default::default());
			let req_without =
				schur_scratch::<T>(n, false, ParShape::Seq, Default::default());
			if n <= 1 {
				assert_eq!(req_with.size_bytes(), 0);
				assert_eq!(req_without.size_bytes(), 0);
			}
			let mut t1 = a.clone();
			let mut z1 = Mat::<T>::from_fn(n, n, |_, _| nan());
			let mut w1 = Col::<T>::from_fn(n, |_| nan());
			let mut mem1 = MemBuffer::new(req_with);
			schur_cplx(
				t1.as_mut(),
				Some(z1.as_mut()),
				w1.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem1),
				Default::default(),
			)
			.unwrap();

			let mut t2 = a.clone();
			let mut w2 = Col::<T>::from_fn(n, |_| nan());
			let mut mem2 = MemBuffer::new(req_without);
			schur_cplx(
				t2.as_mut(),
				None,
				w2.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem2),
				Default::default(),
			)
			.unwrap();

			assert_eq!(t1, t2, "cplx n={n}: Z=None T differs from Z=Some");
			assert_eq!(w1, w2, "cplx n={n}: Z=None w differs from Z=Some");
			if n > 0 {
				close((&z1 * &t1 * z1.adjoint()).as_ref(), a.as_ref());
				unitary(z1.as_ref());
				schur_form(t1.as_ref(), false);
			}
		}
	}
	run_real::<f64>();
	run_real::<f32>();
	run_cplx::<c64>(c64::new);
	run_cplx::<c32>(|r, i| c32::new(r as f32, i as f32));
}

#[test]
fn strided_views() {
	fn run_real<T: RealField>() {
		let m = 6;
		let a = Mat::<T>::from_fn(m, m, |i, j| from_f64(sample(i, j)));
		let mut backing_a = Mat::<T>::from_fn(m + 2, m + 3, |_, _| nan());
		let mut backing_z = Mat::<T>::from_fn(m + 3, m + 2, |_, _| nan());
		let mut av =
			backing_a.as_mut().submatrix_mut(1, 1, m, m).transpose_mut();
		let mut zv =
			backing_z.as_mut().submatrix_mut(1, 1, m, m).transpose_mut();
		for j in 0..m {
			for i in 0..m {
				av[(i, j)] = a[(i, j)].copy();
			}
		}
		let orig = av.rb().to_owned();
		let (mut wr, mut wi) = (Col::<T>::zeros(m), Col::<T>::zeros(m));
		let mut mem = MemBuffer::new(schur_scratch::<T>(
			m,
			true,
			ParShape::Seq,
			Default::default(),
		));
		schur_real(
			av.rb_mut(),
			Some(zv.rb_mut()),
			wr.as_mut(),
			wi.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		close(
			(zv.rb() * av.rb() * zv.rb().transpose()).as_ref(),
			orig.as_ref(),
		);
		unitary(zv.rb());
		schur_form(av.rb(), true);
	}

	fn run_cplx<T: ComplexField>(make: fn(f64, f64) -> T) {
		let m = 6;
		let a = Mat::<T>::from_fn(m, m, |i, j| {
			make(sample(i, j), sample(j + 1, i))
		});
		let mut backing_a = Mat::<T>::from_fn(m + 2, m + 3, |_, _| nan());
		let mut backing_z = Mat::<T>::from_fn(m + 3, m + 2, |_, _| nan());
		let mut av =
			backing_a.as_mut().submatrix_mut(1, 1, m, m).transpose_mut();
		let mut zv =
			backing_z.as_mut().submatrix_mut(1, 1, m, m).transpose_mut();
		for j in 0..m {
			for i in 0..m {
				av[(i, j)] = a[(i, j)].copy();
			}
		}
		let orig = av.rb().to_owned();
		let mut w = Col::<T>::zeros(m);
		let mut mem = MemBuffer::new(schur_scratch::<T>(
			m,
			true,
			ParShape::Seq,
			Default::default(),
		));
		schur_cplx(
			av.rb_mut(),
			Some(zv.rb_mut()),
			w.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		close(
			(zv.rb() * av.rb() * zv.rb().adjoint()).as_ref(),
			orig.as_ref(),
		);
		unitary(zv.rb());
		schur_form(av.rb(), false);
	}

	run_real::<f64>();
	run_real::<f32>();
	run_cplx::<c64>(c64::new);
	run_cplx::<c32>(|r, i| c32::new(r as f32, i as f32));
}

#[cfg(feature = "threadteam")]
#[test]
fn par_team_agrees_with_seq() {
	let n = 36;
	fn run_real<T: RealField>(
		n: usize,
		par: &mut Par<'_>,
		to_f64: fn(T) -> f64,
	) {
		let a = Mat::<T>::from_fn(n, n, |i, j| from_f64(sample(i, j)));
		let mut t_seq = a.clone();
		let (mut wr_s, mut wi_s) = (Col::<T>::zeros(n), Col::<T>::zeros(n));
		let mut mem_s = MemBuffer::new(schur_scratch::<T>(
			n,
			false,
			ParShape::Seq,
			Default::default(),
		));
		schur_real(
			t_seq.as_mut(),
			None,
			wr_s.as_mut(),
			wi_s.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem_s),
			Default::default(),
		)
		.unwrap();

		let mut t_team = a.clone();
		let mut z_team = Mat::<T>::zeros(n, n);
		let (mut wr_t, mut wi_t) = (Col::<T>::zeros(n), Col::<T>::zeros(n));
		let mut mem = MemBuffer::new(schur_scratch::<T>(
			n,
			true,
			par.shape(),
			Default::default(),
		));
		schur_real(
			t_team.as_mut(),
			Some(z_team.as_mut()),
			wr_t.as_mut(),
			wi_t.as_mut(),
			par.reborrow(),
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		close(
			(&z_team * &t_team * z_team.transpose()).as_ref(),
			a.as_ref(),
		);
		unitary(z_team.as_ref());
		schur_form(t_team.as_ref(), true);
		check_real_eigenvalues(
			t_team.as_ref(),
			wr_t.as_ref(),
			wi_t.as_ref(),
			a.norm_l2(),
		);
		let mut eig_s: Vec<(f64, f64)> = (0..n)
			.map(|i| (to_f64(wr_s[i].copy()), to_f64(wi_s[i].copy())))
			.collect();
		let mut eig_t: Vec<(f64, f64)> = (0..n)
			.map(|i| (to_f64(wr_t[i].copy()), to_f64(wi_t[i].copy())))
			.collect();
		eig_s.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
		eig_t.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
		let etol = 1e3 * n as f64 * to_f64(eps::<T>()) * to_f64(a.norm_l2());
		for (s, t) in eig_s.iter().zip(eig_t.iter()) {
			assert!(
				(s.0 - t.0).abs() <= etol && (s.1 - t.1).abs() <= etol,
				"Seq vs Team real eigenvalue mismatch: seq={s:?} team={t:?}"
			);
		}
	}

	fn run_cplx<T: ComplexField>(
		n: usize,
		make: fn(f64, f64) -> T,
		to_parts: fn(T) -> (f64, f64),
		par: &mut Par<'_>,
	) {
		let a = Mat::<T>::from_fn(n, n, |i, j| {
			make(sample(i, j), sample(j + 1, i))
		});
		let mut t_seq = a.clone();
		let mut w_s = Col::<T>::zeros(n);
		let mut mem_s = MemBuffer::new(schur_scratch::<T>(
			n,
			false,
			ParShape::Seq,
			Default::default(),
		));
		schur_cplx(
			t_seq.as_mut(),
			None,
			w_s.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem_s),
			Default::default(),
		)
		.unwrap();

		let mut t_team = a.clone();
		let mut z_team = Mat::<T>::zeros(n, n);
		let mut w_t = Col::<T>::zeros(n);
		let mut mem = MemBuffer::new(schur_scratch::<T>(
			n,
			true,
			par.shape(),
			Default::default(),
		));
		schur_cplx(
			t_team.as_mut(),
			Some(z_team.as_mut()),
			w_t.as_mut(),
			par.reborrow(),
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		close((&z_team * &t_team * z_team.adjoint()).as_ref(), a.as_ref());
		unitary(z_team.as_ref());
		schur_form(t_team.as_ref(), false);
		check_cplx_eigenvalues(t_team.as_ref(), w_t.as_ref(), a.norm_l2());
		let mut eig_s: Vec<(f64, f64)> =
			(0..n).map(|i| to_parts(w_s[i].copy())).collect();
		let mut eig_t: Vec<(f64, f64)> =
			(0..n).map(|i| to_parts(w_t[i].copy())).collect();
		eig_s.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
		eig_t.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
		let etol = 1e3
			* n as f64
			* to_parts(from_real::<T>(&eps::<T::Real>())).0
			* to_parts(from_real::<T>(&a.norm_l2())).0;
		for (s, t) in eig_s.iter().zip(eig_t.iter()) {
			assert!(
				(s.0 - t.0).abs() <= etol && (s.1 - t.1).abs() <= etol,
				"Seq vs Team cplx eigenvalue mismatch: seq={s:?} team={t:?}"
			);
		}
	}

	colmat::team::with_team(2, |mut par| {
		run_real::<f64>(n, &mut par, |x| x);
		run_real::<f32>(n, &mut par, |x| x as f64);
		run_cplx::<c64>(n, c64::new, |z| (z.re, z.im), &mut par);
		run_cplx::<c32>(
			n,
			|r, i| c32::new(r as f32, i as f32),
			|z| (z.re as f64, z.im as f64),
			&mut par,
		);
	});
}

#[test]
fn no_convergence_nonfinite_and_unrepresentable_overflow() {
	// 1. Non-finite inputs (NaN / +Inf / -Inf) leave outputs untouched and
	//    return Err(EvdError::NoConvergence).
	fn check_nonfinite_real<T: RealField>(bad: T, n: usize) {
		let mut a = Mat::<T>::from_fn(n, n, |i, j| {
			if i == 0 && j == 0 { bad.copy() } else { one() }
		});
		let sentinel = from_f64::<T>(42.0);
		let mut z = Mat::<T>::from_fn(n, n, |_, _| sentinel.copy());
		let mut wr = Col::<T>::from_fn(n, |_| sentinel.copy());
		let mut wi = Col::<T>::from_fn(n, |_| sentinel.copy());
		let mut mem = MemBuffer::new(schur_scratch::<T>(
			n,
			true,
			ParShape::Seq,
			Default::default(),
		));
		let err = schur_real(
			a.as_mut(),
			Some(z.as_mut()),
			wr.as_mut(),
			wi.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		);
		assert_eq!(err, Err(EvdError::NoConvergence));
		for j in 0..n {
			assert_eq!(wr[j], sentinel);
			assert_eq!(wi[j], sentinel);
			for i in 0..n {
				assert_eq!(z[(i, j)], sentinel);
			}
		}
	}
	fn check_nonfinite_cplx<T: ComplexField>(bad: T, n: usize) {
		let mut a = Mat::<T>::from_fn(n, n, |i, j| {
			if i == 0 && j == 0 { bad.copy() } else { one() }
		});
		let sentinel = one::<T>();
		let mut z = Mat::<T>::from_fn(n, n, |_, _| sentinel.copy());
		let mut w = Col::<T>::from_fn(n, |_| sentinel.copy());
		let mut mem = MemBuffer::new(schur_scratch::<T>(
			n,
			true,
			ParShape::Seq,
			Default::default(),
		));
		let err = schur_cplx(
			a.as_mut(),
			Some(z.as_mut()),
			w.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		);
		assert_eq!(err, Err(EvdError::NoConvergence));
		for j in 0..n {
			assert_eq!(w[j], sentinel);
			for i in 0..n {
				assert_eq!(z[(i, j)], sentinel);
			}
		}
	}
	for n in [1usize, 4] {
		for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
			check_nonfinite_real(bad, n);
			check_nonfinite_cplx(c64::new(bad, 0.0), n);
			check_nonfinite_cplx(c64::new(0.0, bad), n);
		}
		for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
			check_nonfinite_real(bad, n);
			check_nonfinite_cplx(c32::new(bad, 0.0), n);
			check_nonfinite_cplx(c32::new(0.0, bad), n);
		}
	}

	// 2. Finite input whose eigenvalue overflows on unscaling:
	//    [[s, s], [s, s]] has eigenvalues 2s and 0. With s = 1.5 * 2^1023
	//    (f64) or 1.5 * 2^127 (f32), 2s = 3 * 2^1023 / 3 * 2^127 overflows
	//    to +inf -> must return Err(NoConvergence).
	{
		let s = 1.5 * 2.0f64.powi(1023);
		let mut a = colmat::mat![[s, s], [s, s]];
		let mut z = Mat::<f64>::zeros(2, 2);
		let (mut wr, mut wi) = (Col::<f64>::zeros(2), Col::<f64>::zeros(2));
		let mut mem = MemBuffer::new(schur_scratch::<f64>(
			2,
			true,
			ParShape::Seq,
			Default::default(),
		));
		assert_eq!(
			schur_real(
				a.as_mut(),
				Some(z.as_mut()),
				wr.as_mut(),
				wi.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				Default::default(),
			),
			Err(EvdError::NoConvergence)
		);

		let cs = c64::new(s, 0.0);
		let mut ac = colmat::mat![[cs, cs], [cs, cs]];
		let mut zc = Mat::<c64>::zeros(2, 2);
		let mut wc = Col::<c64>::zeros(2);
		let mut mem = MemBuffer::new(schur_scratch::<c64>(
			2,
			true,
			ParShape::Seq,
			Default::default(),
		));
		assert_eq!(
			schur_cplx(
				ac.as_mut(),
				Some(zc.as_mut()),
				wc.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				Default::default(),
			),
			Err(EvdError::NoConvergence)
		);
	}
	{
		let s = 1.5 * 2.0f32.powi(127);
		let mut a = colmat::mat![[s, s], [s, s]];
		let mut z = Mat::<f32>::zeros(2, 2);
		let (mut wr, mut wi) = (Col::<f32>::zeros(2), Col::<f32>::zeros(2));
		let mut mem = MemBuffer::new(schur_scratch::<f32>(
			2,
			true,
			ParShape::Seq,
			Default::default(),
		));
		assert_eq!(
			schur_real(
				a.as_mut(),
				Some(z.as_mut()),
				wr.as_mut(),
				wi.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				Default::default(),
			),
			Err(EvdError::NoConvergence)
		);

		let cs = c32::new(s, 0.0);
		let mut ac = colmat::mat![[cs, cs], [cs, cs]];
		let mut zc = Mat::<c32>::zeros(2, 2);
		let mut wc = Col::<c32>::zeros(2);
		let mut mem = MemBuffer::new(schur_scratch::<c32>(
			2,
			true,
			ParShape::Seq,
			Default::default(),
		));
		assert_eq!(
			schur_cplx(
				ac.as_mut(),
				Some(zc.as_mut()),
				wc.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				Default::default(),
			),
			Err(EvdError::NoConvergence)
		);
	}
}

#[test]
fn real_2x2_offdiagonal_underflow_on_unscaling_stays_consistent() {
	// A 2x2 block at tiny scale with a huge asymmetry between off-diagonals so
	// that after scaling up -> Schur -> unscaling, one off-diagonal can
	// underflow to zero. T and (wr, wi) must stay mutually consistent and
	// satisfy the standardized real Schur invariant.
	let s = 2.0f64.powi(-1000);
	let tiny = 2.0f64.powi(-1070);
	for a_in in [
		colmat::mat![[s, s], [-tiny, s]],
		colmat::mat![[s, tiny], [-s, s]],
	] {
		let mut t = a_in.clone();
		let mut z = Mat::<f64>::zeros(2, 2);
		let (mut wr, mut wi) = (Col::<f64>::zeros(2), Col::<f64>::zeros(2));
		let mut mem = MemBuffer::new(schur_scratch::<f64>(
			2,
			true,
			ParShape::Seq,
			Default::default(),
		));
		schur_real(
			t.as_mut(),
			Some(z.as_mut()),
			wr.as_mut(),
			wi.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		check_schur_structure(t.as_ref(), true);
		unitary(z.as_ref());
		if t[(1, 0)] == 0.0 {
			assert_eq!(wi[0], 0.0);
			assert_eq!(wi[1], 0.0);
		} else {
			assert_eq!(t[(0, 0)], t[(1, 1)]);
			assert!(t[(0, 1)] != 0.0 && (t[(0, 1)] > 0.0) != (t[(1, 0)] > 0.0));
			assert!(wi[0] > 0.0 && wi[1] == -wi[0]);
		}
		let inv = 2.0f64.powi(1000);
		let a_u = Mat::<f64>::from_fn(2, 2, |i, j| a_in[(i, j)] * inv);
		let t_u = Mat::<f64>::from_fn(2, 2, |i, j| t[(i, j)] * inv);
		close((&z * &t_u * z.transpose()).as_ref(), a_u.as_ref());
	}
}

#[test]
fn custom_schur_decomp_params() {
	let n = 16;
	let a = Mat::<c64>::from_fn(n, n, |i, j| {
		c64::new(sample(i, j), sample(j + 1, i))
	});
	let mut params: SchurDecompParams = colmat::auto!(c64);
	params.schur.shift_count = Some(4);
	params.schur.deflation_window = Some(4);
	params.hessenberg.blocking_threshold = 64;
	let params = colmat::Spec::new(params);
	let mut t = a.clone();
	let mut z = Mat::<c64>::zeros(n, n);
	let mut w = Col::<c64>::zeros(n);
	let mut mem =
		MemBuffer::new(schur_scratch::<c64>(n, true, ParShape::Seq, params));
	schur_cplx(
		t.as_mut(),
		Some(z.as_mut()),
		w.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();
	close((&z * &t * z.adjoint()).as_ref(), a.as_ref());
	unitary(z.as_ref());
	schur_form(t.as_ref(), false);
}

#[test]
#[should_panic]
fn schur_cplx_rejects_real_scalar() {
	let mut a = Mat::<f64>::identity(2, 2);
	let mut w = Col::<f64>::zeros(2);
	let mut mem = MemBuffer::new(schur_scratch::<f64>(
		2,
		false,
		ParShape::Seq,
		Default::default(),
	));
	let _ = schur_cplx(
		a.as_mut(),
		None,
		w.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	);
}

//! Tests for `self_adjoint_evd_in_place`.
//!
//! The lower side must reproduce `self_adjoint_evd` bit for bit.  The upper
//! side reads only the upper triangle and overwrites both; its eigenpairs are
//! compared through the residual.  A non-finite input must leave `a` unchanged.
#![cfg(feature = "std")]
use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
	ComputeEigenvectors, EvdError, SelfAdjointEvdParams, self_adjoint_evd,
	self_adjoint_evd_in_place, self_adjoint_evd_in_place_scratch,
	self_adjoint_evd_scratch,
};
use colmat::{Mat, Par, Side, Spec, c64};

fn rnd(seed: u64, i: usize, j: usize) -> f64 {
	let k = seed
		.wrapping_add((i as u64).wrapping_mul(31))
		.wrapping_add(j as u64);
	(k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64 / (1u64 << 53) as f64
		- 0.5
}

fn hermite_f64(n: usize) -> Mat<f64> {
	let mut a = Mat::<f64>::zeros(n, n);
	for j in 0..n {
		for i in j..n {
			let v = rnd(7, i, j);
			a[(i, j)] = v;
			a[(j, i)] = v;
		}
		a[(j, j)] += n as f64;
	}
	a
}

fn hermite_c64(n: usize) -> Mat<c64> {
	let mut a = Mat::<c64>::zeros(n, n);
	for j in 0..n {
		for i in j..n {
			let v = c64::new(rnd(11, i, j), rnd(13, i, j));
			a[(i, j)] = v;
			a[(j, i)] = v.conj();
		}
		a[(j, j)] = c64::new(a[(j, j)].re + n as f64, 0.0);
	}
	a
}

fn bits<T>(x: &T) -> &[u8] {
	unsafe {
		core::slice::from_raw_parts(
			x as *const T as *const u8,
			core::mem::size_of::<T>(),
		)
	}
}

fn check_lower_f64(n: usize) {
	let a0 = hermite_f64(n);
	let params = Spec::<SelfAdjointEvdParams, f64>::default();
	let mut s_ref = Diag::<f64>::zeros(n);
	let mut u_ref = Mat::<f64>::zeros(n, n);
	let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
		n,
		ComputeEigenvectors::Yes,
		Par::Seq.shape(),
		params,
	));
	self_adjoint_evd(
		a0.as_ref(),
		s_ref.as_mut(),
		Some(u_ref.as_mut()),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();

	let mut a = a0.clone();
	let mut s = Diag::<f64>::zeros(n);
	let mut mem = MemBuffer::new(self_adjoint_evd_in_place_scratch::<f64>(
		n,
		Side::Lower,
		Par::Seq.shape(),
		params,
	));
	self_adjoint_evd_in_place(
		a.as_mut(),
		Side::Lower,
		s.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();
	for i in 0..n {
		assert_eq!(bits(&s[i]), bits(&s_ref[i]));
	}
	for j in 0..n {
		for i in 0..n {
			assert_eq!(bits(&a[(i, j)]), bits(&u_ref[(i, j)]));
		}
	}
}

fn check_upper_f64(n: usize) {
	let a0 = hermite_f64(n);
	let params = Spec::<SelfAdjointEvdParams, f64>::default();
	let mut a = Mat::<f64>::zeros(n, n);
	for j in 0..n {
		for i in 0..=j {
			a[(i, j)] = a0[(i, j)];
		}
	}
	for j in 0..n {
		for i in j + 1..n {
			a[(i, j)] = f64::NAN;
		}
	}
	let mut s = Diag::<f64>::zeros(n);
	let mut mem = MemBuffer::new(self_adjoint_evd_in_place_scratch::<f64>(
		n,
		Side::Upper,
		Par::Seq.shape(),
		params,
	));
	self_adjoint_evd_in_place(
		a.as_mut(),
		Side::Upper,
		s.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();
	// A v = v s, and the vectors are orthonormal.
	for j in 0..n {
		for i in 0..n {
			let mut acc = 0.0;
			for k in 0..n {
				acc += a0[(i, k)] * a[(k, j)];
			}
			assert!((acc - s[j] * a[(i, j)]).abs() < 1e-12);
		}
	}
	for i in 0..n {
		for j in 0..n {
			let mut acc = 0.0;
			for k in 0..n {
				acc += a[(k, i)] * a[(k, j)];
			}
			let want = if i == j { 1.0 } else { 0.0 };
			assert!((acc - want).abs() < 1e-12);
		}
	}
}

fn check_failure_f64(side: Side) {
	let n = 5;
	let mut a = hermite_f64(n);
	match side {
		Side::Lower => a[(0, 0)] = f64::NAN,
		Side::Upper => a[(0, n - 1)] = f64::NAN,
	}
	let before = a.clone();
	let params = Spec::<SelfAdjointEvdParams, f64>::default();
	let mut s = Diag::<f64>::zeros(n);
	let mut mem = MemBuffer::new(self_adjoint_evd_in_place_scratch::<f64>(
		n,
		side,
		Par::Seq.shape(),
		params,
	));
	let res = self_adjoint_evd_in_place(
		a.as_mut(),
		side,
		s.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	);
	assert!(matches!(res, Err(EvdError::NoConvergence)));
	for j in 0..n {
		for i in 0..n {
			assert_eq!(bits(&a[(i, j)]), bits(&before[(i, j)]));
		}
	}
}

fn check_c64(n: usize) {
	let a0 = hermite_c64(n);
	let params = Spec::<SelfAdjointEvdParams, c64>::default();
	let mut s_ref = Diag::<c64>::zeros(n);
	let mut u_ref = Mat::<c64>::zeros(n, n);
	let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<c64>(
		n,
		ComputeEigenvectors::Yes,
		Par::Seq.shape(),
		params,
	));
	self_adjoint_evd(
		a0.as_ref(),
		s_ref.as_mut(),
		Some(u_ref.as_mut()),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();
	let mut a = a0.clone();
	let mut s = Diag::<c64>::zeros(n);
	let mut mem = MemBuffer::new(self_adjoint_evd_in_place_scratch::<c64>(
		n,
		Side::Lower,
		Par::Seq.shape(),
		params,
	));
	self_adjoint_evd_in_place(
		a.as_mut(),
		Side::Lower,
		s.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();
	for i in 0..n {
		assert_eq!(bits(&s[i]), bits(&s_ref[i]));
	}
	for j in 0..n {
		for i in 0..n {
			assert_eq!(bits(&a[(i, j)]), bits(&u_ref[(i, j)]));
		}
	}
}

#[test]
fn in_place_lower_f64() {
	for n in [1, 5, 32] {
		check_lower_f64(n);
	}
}

#[test]
fn in_place_upper_f64() {
	for n in [1, 5, 32] {
		check_upper_f64(n);
	}
}

#[test]
fn in_place_failure_leaves_a_unchanged() {
	check_failure_f64(Side::Lower);
	check_failure_f64(Side::Upper);
}

fn check_upper_c64(n: usize) {
	let a0 = hermite_c64(n);
	let params = Spec::<SelfAdjointEvdParams, c64>::default();
	let mut a = Mat::<c64>::zeros(n, n);
	for j in 0..n {
		for i in 0..=j {
			a[(i, j)] = a0[(i, j)];
		}
	}
	for j in 0..n {
		for i in j + 1..n {
			a[(i, j)] = c64::new(f64::NAN, f64::NAN);
		}
	}
	let mut s = Diag::<c64>::zeros(n);
	let mut mem = MemBuffer::new(self_adjoint_evd_in_place_scratch::<c64>(
		n,
		Side::Upper,
		Par::Seq.shape(),
		params,
	));
	self_adjoint_evd_in_place(
		a.as_mut(),
		Side::Upper,
		s.as_mut(),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();
	for j in 0..n {
		for i in 0..n {
			let mut acc = c64::new(0.0, 0.0);
			for k in 0..n {
				acc += a0[(i, k)] * a[(k, j)];
			}
			assert!((acc - s[j] * a[(i, j)]).norm() < 1e-12);
		}
	}
	for i in 0..n {
		for j in 0..n {
			let mut acc = c64::new(0.0, 0.0);
			for k in 0..n {
				acc += a[(k, i)].conj() * a[(k, j)];
			}
			let want = if i == j { 1.0 } else { 0.0 };
			assert!((acc - c64::new(want, 0.0)).norm() < 1e-12);
		}
	}
}

#[test]
fn in_place_lower_c64() {
	for n in [1, 5, 32] {
		check_c64(n);
	}
}

#[test]
fn in_place_upper_c64() {
	for n in [1, 5, 32] {
		check_upper_c64(n);
	}
}

/// Runs the in-place EVD on `a0` with only the `side` triangle filled (the
/// other triangle is NaN) and returns `(a, s)`.
macro_rules! run_in_place {
	($T:ty, $nan:expr, $a0:expr, $side:expr, $par:expr) => {{
		let a0: &Mat<$T> = $a0;
		let n = a0.nrows();
		let side: Side = $side;
		let par: Par<'_> = $par;
		let params = Spec::<SelfAdjointEvdParams, $T>::default();
		let mut a = Mat::<$T>::zeros(n, n);
		for j in 0..n {
			for i in 0..n {
				let keep = match side {
					Side::Lower => i >= j,
					Side::Upper => i <= j,
				};
				a[(i, j)] = if keep { a0[(i, j)] } else { $nan };
			}
		}
		let mut s = Diag::<$T>::zeros(n);
		let mut mem = MemBuffer::new(self_adjoint_evd_in_place_scratch::<$T>(
			n,
			side,
			par.shape(),
			params,
		));
		self_adjoint_evd_in_place(
			a.as_mut(),
			side,
			s.as_mut(),
			par,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
		(a, s)
	}};
}

fn check_team_f64(n: usize, side: Side, par: Par<'_>) {
	let a0 = hermite_f64(n);
	let (_, s_seq) = run_in_place!(f64, f64::NAN, &a0, side, Par::Seq);
	let (a, s) = run_in_place!(f64, f64::NAN, &a0, side, par);
	for j in 0..n {
		assert!((s[j] - s_seq[j]).abs() < 1e-12);
		for i in 0..n {
			let mut acc = 0.0;
			for k in 0..n {
				acc += a0[(i, k)] * a[(k, j)];
			}
			assert!((acc - s[j] * a[(i, j)]).abs() < 1e-12);
		}
	}
	for i in 0..n {
		for j in 0..n {
			let mut acc = 0.0;
			for k in 0..n {
				acc += a[(k, i)] * a[(k, j)];
			}
			let want = if i == j { 1.0 } else { 0.0 };
			assert!((acc - want).abs() < 1e-12);
		}
	}
}

fn check_team_c64(n: usize, side: Side, par: Par<'_>) {
	let a0 = hermite_c64(n);
	let nan = c64::new(f64::NAN, f64::NAN);
	let (_, s_seq) = run_in_place!(c64, nan, &a0, side, Par::Seq);
	let (a, s) = run_in_place!(c64, nan, &a0, side, par);
	for j in 0..n {
		assert!((s[j] - s_seq[j]).norm() < 1e-12);
		for i in 0..n {
			let mut acc = c64::new(0.0, 0.0);
			for k in 0..n {
				acc += a0[(i, k)] * a[(k, j)];
			}
			assert!((acc - s[j] * a[(i, j)]).norm() < 1e-12);
		}
	}
	for i in 0..n {
		for j in 0..n {
			let mut acc = c64::new(0.0, 0.0);
			for k in 0..n {
				acc += a[(k, i)].conj() * a[(k, j)];
			}
			let want = if i == j { 1.0 } else { 0.0 };
			assert!((acc - c64::new(want, 0.0)).norm() < 1e-12);
		}
	}
}

#[test]
fn in_place_team_f64() {
	colmat::team::with_team(4, |mut par| {
		for side in [Side::Lower, Side::Upper] {
			for n in [1, 5, 32, 96] {
				check_team_f64(n, side, par.reborrow());
			}
		}
	});
}

#[test]
fn in_place_team_c64() {
	colmat::team::with_team(4, |mut par| {
		for side in [Side::Lower, Side::Upper] {
			for n in [1, 5, 32, 96] {
				check_team_c64(n, side, par.reborrow());
			}
		}
	});
}

/// The upper side of c64 against the copying path run on the equivalent
/// lower-triangle input (the conjugate transpose of the upper triangle).
/// Bitwise equality is not expected, because the upper side reads a different
/// triangle, so the eigenvalues are compared to a tight tolerance and the
/// eigenvectors through the residual of the lower-input oracle.
#[test]
fn in_place_upper_c64_matches_copying_lower() {
	for n in [1, 5, 32] {
		let a0 = hermite_c64(n);
		let params = Spec::<SelfAdjointEvdParams, c64>::default();
		// Lower triangle of the equivalent input: L[i][j] = conj(U[j][i]).
		let mut low = Mat::<c64>::zeros(n, n);
		for j in 0..n {
			for i in j..n {
				low[(i, j)] = a0[(j, i)].conj();
			}
		}
		let mut s_ref = Diag::<c64>::zeros(n);
		let mut u_ref = Mat::<c64>::zeros(n, n);
		let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<c64>(
			n,
			ComputeEigenvectors::Yes,
			Par::Seq.shape(),
			params,
		));
		self_adjoint_evd(
			low.as_ref(),
			s_ref.as_mut(),
			Some(u_ref.as_mut()),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
		let nan = c64::new(f64::NAN, f64::NAN);
		let (a, s) = run_in_place!(c64, nan, &a0, Side::Upper, Par::Seq);
		for j in 0..n {
			assert!((s[j] - s_ref[j]).norm() < 1e-12);
			// Columns agree up to a unit phase; |<u_ref, a>| == 1.
			let mut dot = c64::new(0.0, 0.0);
			for k in 0..n {
				dot += u_ref[(k, j)].conj() * a[(k, j)];
			}
			assert!((dot.norm() - 1.0).abs() < 1e-10);
		}
	}
}

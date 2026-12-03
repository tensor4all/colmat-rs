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
	let k = seed.wrapping_add((i as u64).wrapping_mul(31)).wrapping_add(j as u64);
	(k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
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

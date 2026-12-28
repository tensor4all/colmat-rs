//! #502: the public contract of the low-level SVD pseudoinverse routines:
//! rectangular factors and an `n x m` destination, the default threshold, the
//! strict cutoff boundary (with exact factor data), and reuse of one workspace
//! and destination for two cutoffs.
use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::svd::{
	pseudoinverse_from_svd, pseudoinverse_from_svd_scratch,
	pseudoinverse_from_svd_with_tolerance,
};
use colmat::{Mat, MatRef, Par, ParShape};

fn assert_close(actual: MatRef<'_, f64>, expected: MatRef<'_, f64>) {
	assert_eq!(
		(actual.nrows(), actual.ncols()),
		(expected.nrows(), expected.ncols())
	);
	let err = (actual - expected).norm_max();
	assert!(err < 1e-14, "max error {err:?}");
}

#[test]
fn thin_svd_reuses_factors_workspace_and_destination() {
	let a = Mat::from_fn(3, 2, |i, j| match (i, j) {
		(0, 0) => 4.0,
		(1, 1) => 1.0,
		_ => 0.0,
	});
	let (m, n) = a.shape();
	let k = m.min(n);
	let svd = a.as_ref().thin_svd(Par::Seq).unwrap();
	assert_eq!((svd.U().nrows(), svd.U().ncols()), (m, k));
	assert_eq!(svd.S().dim(), k);
	assert_eq!((svd.V().nrows(), svd.V().ncols()), (n, k));

	let mut mem = MemBuffer::new(pseudoinverse_from_svd_scratch::<f64>(
		m,
		n,
		ParShape::Seq,
	));
	let mut pinv = Mat::<f64>::zeros(n, m);
	let full = Mat::from_fn(n, m, |i, j| {
		if i == j {
			if i == 0 { 0.25 } else { 1.0 }
		} else {
			0.0
		}
	});
	let truncated =
		Mat::from_fn(n, m, |i, j| if i == 0 && j == 0 { 0.25 } else { 0.0 });

	// default threshold keeps both singular values
	pseudoinverse_from_svd(
		pinv.as_mut(),
		svd.S(),
		svd.U(),
		svd.V(),
		Par::Seq,
		MemStack::new(&mut mem),
	);
	assert_close(pinv.as_ref(), full.as_ref());

	// cutoff equal to the factor's smaller singular value: strictly greater
	// fails, so only the larger one is kept
	let sigma_small = svd.S().column_vector()[1];
	pseudoinverse_from_svd_with_tolerance(
		pinv.as_mut(),
		svd.S(),
		svd.U(),
		svd.V(),
		sigma_small,
		0.0,
		Par::Seq,
		MemStack::new(&mut mem),
	);
	assert_close(pinv.as_ref(), truncated.as_ref());

	// the same workspace and destination can be overwritten again
	pseudoinverse_from_svd(
		pinv.as_mut(),
		svd.S(),
		svd.U(),
		svd.V(),
		Par::Seq,
		MemStack::new(&mut mem),
	);
	assert_close(pinv.as_ref(), full.as_ref());
}

#[test]
fn exact_factors_check_the_strict_cutoff_boundary() {
	// 3 x 2 diagonal embedding of diag(4, 1): U is [I_2; 0], V is I_2.
	let u = Mat::from_fn(3, 2, |i, j| if i == j { 1.0 } else { 0.0 });
	let v = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });
	let mut s = Diag::<f64>::zeros(2);
	s.column_vector_mut()[0] = 4.0;
	s.column_vector_mut()[1] = 1.0;

	let mut mem = MemBuffer::new(pseudoinverse_from_svd_scratch::<f64>(
		3,
		2,
		ParShape::Seq,
	));
	let mut pinv = Mat::<f64>::zeros(2, 3);
	let full = Mat::from_fn(2, 3, |i, j| {
		if i == j {
			if i == 0 { 0.25 } else { 1.0 }
		} else {
			0.0
		}
	});
	let truncated =
		Mat::from_fn(2, 3, |i, j| if i == 0 && j == 0 { 0.25 } else { 0.0 });

	// relative threshold 0.25 * 4 = 1 exactly: sigma_2 == tol is dropped
	pseudoinverse_from_svd_with_tolerance(
		pinv.as_mut(),
		s.as_ref(),
		u.as_ref(),
		v.as_ref(),
		0.0,
		0.25,
		Par::Seq,
		MemStack::new(&mut mem),
	);
	assert_close(pinv.as_ref(), truncated.as_ref());

	// absolute threshold 1 exactly: sigma_2 == tol is dropped
	pseudoinverse_from_svd_with_tolerance(
		pinv.as_mut(),
		s.as_ref(),
		u.as_ref(),
		v.as_ref(),
		1.0,
		0.0,
		Par::Seq,
		MemStack::new(&mut mem),
	);
	assert_close(pinv.as_ref(), truncated.as_ref());

	// just below the threshold keeps sigma_2
	let just_below = f64::from_bits(1.0_f64.to_bits() - 1);
	pseudoinverse_from_svd_with_tolerance(
		pinv.as_mut(),
		s.as_ref(),
		u.as_ref(),
		v.as_ref(),
		just_below,
		0.0,
		Par::Seq,
		MemStack::new(&mut mem),
	);
	assert_close(pinv.as_ref(), full.as_ref());

	// default routine keeps both
	pseudoinverse_from_svd(
		pinv.as_mut(),
		s.as_ref(),
		u.as_ref(),
		v.as_ref(),
		Par::Seq,
		MemStack::new(&mut mem),
	);
	assert_close(pinv.as_ref(), full.as_ref());
}

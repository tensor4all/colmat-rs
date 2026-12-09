//! #347: the public contract of the truncated-SVD least squares routines
//! (`svd_lstsq`, `lstsq_from_svd` and their scratch queries) through the public
//! API only: the default-parameter path, an output that is overwritten and
//! never read, the `Err` path, the rejected shapes and parameters built from
//! outside the crate. Tall and wide, `f32`, `f64`, `c32` and `c64`. The
//! numerical detail (thresholds, non-finite values, views, scratch) is in the
//! unit tests of `linalg::svd`.
mod common;
use colmat::diag::Diag;
use colmat::linalg::solvers::Solve;
use colmat::linalg::svd::{
	ComputeSvdVectors, SvdError, SvdLstsqInfo, SvdLstsqParams, lstsq_from_svd,
	lstsq_from_svd_scratch, svd, svd_lstsq, svd_lstsq_scratch, svd_scratch,
};
use colmat::{Auto, Spec};
use common::*;

fn entry<T: ComplexField>(
	make: &impl Fn(f64, f64) -> T,
	i: usize,
	j: usize,
	seed: usize,
) -> T {
	make(sample(i + 31 * seed, j), sample(j + 17, i + 5 * seed))
}

fn mat<T: ComplexField>(
	make: &impl Fn(f64, f64) -> T,
	m: usize,
	n: usize,
	seed: usize,
) -> Mat<T> {
	Mat::from_fn(m, n, |i, j| {
		// a dominant diagonal keeps the problem well conditioned
		entry(make, i, j, seed) + if i == j { T::from_f64(2.0) } else { zero() }
	})
}

/// `svd_lstsq` with default parameters on exactly the queried scratch
fn solve<T: ComplexField>(
	a: MatRef<'_, T>,
	rhs: MatRef<'_, T>,
	x: colmat::MatMut<'_, T>,
	par: Par<'_>,
) -> Result<(SvdLstsqInfo, Diag<T>), SvdError> {
	let (m, n) = a.shape();
	let mut s = Diag::<T>::zeros(m.min(n));
	let mut mem = MemBuffer::new(svd_lstsq_scratch::<T>(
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
		Default::default(),
		Default::default(),
	)?;
	Ok((info, s))
}

fn close_to<T: ComplexField>(a: MatRef<'_, T>, b: MatRef<'_, T>, scale: f64) {
	let error = (a - b).norm_l2();
	let bound = eps::<T::Real>()
		* from_f64::<T::Real>(
			scale * 100.0 * a.nrows().max(a.ncols()).max(1) as f64,
		)
		* b.norm_l2().fmax(one::<T::Real>());
	assert!(
		error.is_finite() && error <= bound,
		"error {error:?}, bound {bound:?}"
	);
}

// P1: the default path, tall: a consistent system is solved exactly
fn tall_consistent<T: ComplexField>(make: impl Fn(f64, f64) -> T) {
	for (m, n, nrhs) in [(6, 3, 2), (33, 8, 1)] {
		let a = mat(&make, m, n, 1);
		let x0 = mat(&make, n, nrhs, 2);
		let b = a.as_ref() * x0.as_ref();
		let mut x = Mat::<T>::zeros(n, nrhs);
		let (info, s) =
			solve(a.as_ref(), b.as_ref(), x.as_mut(), Par::Seq).unwrap();
		assert_eq!(info.rank, n);
		let s = s.column_vector();
		assert!((1..n).all(|j| s[j - 1].real() >= s[j].real()));
		close_to(x.as_ref(), x0.as_ref(), 4.0);
	}
}
#[test]
fn p1_tall_consistent() {
	tall_consistent::<f32>(|re, _| re as f32);
	tall_consistent::<f64>(|re, _| re);
	tall_consistent::<c32>(|re, im| c32::new(re as f32, im as f32));
	tall_consistent::<c64>(c64::new);
}

// P2: wide: the minimum-norm solution Aᴴ (A Aᴴ)⁻¹ B
fn wide_minimum_norm<T: ComplexField>(make: impl Fn(f64, f64) -> T) {
	for (m, n, nrhs) in [(3, 6, 2), (8, 33, 1)] {
		let a = mat(&make, m, n, 3);
		let b = mat(&make, m, nrhs, 4);
		let mut x = Mat::<T>::zeros(n, nrhs);
		let (info, _) =
			solve(a.as_ref(), b.as_ref(), x.as_mut(), Par::Seq).unwrap();
		assert_eq!(info.rank, m);
		let aat = a.as_ref() * a.as_ref().adjoint();
		let y = aat
			.as_ref()
			.partial_piv_lu(Par::Seq)
			.solve(b.as_ref(), Par::Seq);
		let expected = a.as_ref().adjoint() * y.as_ref();
		close_to(x.as_ref(), expected.as_ref(), 8.0);
	}
}
#[test]
fn p2_wide_minimum_norm() {
	wide_minimum_norm::<f32>(|re, _| re as f32);
	wide_minimum_norm::<f64>(|re, _| re);
	wide_minimum_norm::<c32>(|re, im| c32::new(re as f32, im as f32));
	wide_minimum_norm::<c64>(c64::new);
}

// P3: `x` is written and never read: any previous content is overwritten
fn output_is_overwritten<T: ComplexField>(make: impl Fn(f64, f64) -> T) {
	for (m, n) in [(7, 4), (4, 7)] {
		let a = mat(&make, m, n, 5);
		let b = mat(&make, m, 2, 6);
		let mut fresh = Mat::<T>::zeros(n, 2);
		solve(a.as_ref(), b.as_ref(), fresh.as_mut(), Par::Seq).unwrap();
		for poison in [T::nan(), T::from_f64(1e30)] {
			let mut x = Mat::<T>::full(n, 2, poison);
			solve(a.as_ref(), b.as_ref(), x.as_mut(), Par::Seq).unwrap();
			close_to(x.as_ref(), fresh.as_ref(), 2.0);
		}
	}
	// the same for `A = 0`: rank 0 writes zeros
	let a = Mat::<T>::zeros(3, 2);
	let b = mat(&make, 3, 1, 7);
	let mut x = Mat::<T>::full(2, 1, T::nan());
	let (info, _) =
		solve(a.as_ref(), b.as_ref(), x.as_mut(), Par::Seq).unwrap();
	assert_eq!(info.rank, 0);
	assert!(x.as_ref().norm_max() == zero::<T::Real>());
}
#[test]
fn p3_output_is_overwritten() {
	output_is_overwritten::<f32>(|re, _| re as f32);
	output_is_overwritten::<f64>(|re, _| re);
	output_is_overwritten::<c32>(|re, im| c32::new(re as f32, im as f32));
	output_is_overwritten::<c64>(c64::new);
}

// P4: a non-finite `a` is the svd's error
fn err_path<T: ComplexField>(make: impl Fn(f64, f64) -> T) {
	for bad in [T::nan(), T::from_f64(f64::INFINITY)] {
		let mut a = mat(&make, 5, 3, 8);
		a[(2, 1)] = bad;
		let b = mat(&make, 5, 1, 9);
		let mut x = Mat::<T>::zeros(3, 1);
		let err =
			solve(a.as_ref(), b.as_ref(), x.as_mut(), Par::Seq).unwrap_err();
		assert_eq!(err, SvdError::NoConvergence);
	}
}
#[test]
fn p4_err_path() {
	err_path::<f32>(|re, _| re as f32);
	err_path::<f64>(|re, _| re);
	err_path::<c32>(|re, im| c32::new(re as f32, im as f32));
	err_path::<c64>(c64::new);
}

// P5: parameters built from outside the crate with `..Auto::auto()`
fn tolerances<T: ComplexField>(make: impl Fn(f64, f64) -> T) {
	// A = diag(1, 1e-3, 1e-6) padded with a zero row
	let a = Mat::<T>::from_fn(4, 3, |i, j| {
		if i == j {
			make([1.0, 1e-3, 1e-6][i], 0.0)
		} else {
			zero()
		}
	});
	let b = Mat::<T>::from_fn(4, 1, |i, _| make(1.0 + i as f64, 0.0));
	let run = |params: Spec<SvdLstsqParams, T>| {
		let mut s = Diag::<T>::zeros(3);
		let mut x = Mat::<T>::full(3, 1, T::nan());
		let mut mem = MemBuffer::new(svd_lstsq_scratch::<T>(
			4,
			3,
			1,
			ParShape::Seq,
			Default::default(),
		));
		let info = svd_lstsq(
			a.as_ref(),
			x.as_mut(),
			s.as_mut(),
			b.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
			Default::default(),
		)
		.unwrap();
		(info.rank, x)
	};
	let with = |abs_tol, rel_tol| {
		Spec::new(SvdLstsqParams {
			abs_tol,
			rel_tol,
			..Auto::<T>::auto()
		})
	};
	assert_eq!(run(Default::default()).0, 3);
	assert_eq!(run(with(None, Some(1e-4))).0, 2);
	assert_eq!(run(with(Some(0.5), None)).0, 1);
	assert_eq!(run(with(Some(0.5), Some(0.0))).0, 1);
	let (rank, x) = run(with(Some(1e-2), Some(0.0)));
	assert_eq!(rank, 1);
	// only the first singular direction is used: X = e_0 b_0
	let expected =
		Mat::<T>::from_fn(
			3,
			1,
			|i, _| if i == 0 { make(1.0, 0.0) } else { zero() },
		);
	close_to(x.as_ref(), expected.as_ref(), 2.0);
	let (rank, x) = run(with(Some(f64::INFINITY), None));
	assert_eq!(rank, 0);
	assert!(x.as_ref().norm_max() == zero::<T::Real>());
}
#[test]
fn p5_tolerances_from_outside_the_crate() {
	tolerances::<f32>(|re, _| re as f32);
	tolerances::<f64>(|re, _| re);
	tolerances::<c32>(|re, im| c32::new(re as f32, im as f32));
	tolerances::<c64>(c64::new);
}

// P6: `lstsq_from_svd` from the factors of `svd` is `svd_lstsq`
fn from_factors<T: ComplexField>(make: impl Fn(f64, f64) -> T) {
	for (m, n) in [(8, 5), (5, 8)] {
		let k = m.min(n);
		let a = mat(&make, m, n, 10);
		let b = mat(&make, m, 3, 11);
		let mut s = Diag::<T>::zeros(k);
		let mut u = Mat::<T>::zeros(m, k);
		let mut v = Mat::<T>::zeros(n, k);
		let mut mem = MemBuffer::new(svd_scratch::<T>(
			m,
			n,
			ComputeSvdVectors::Thin,
			ComputeSvdVectors::Thin,
			ParShape::Seq,
			Default::default(),
		));
		svd(
			a.as_ref(),
			s.as_mut(),
			Some(u.as_mut()),
			Some(v.as_mut()),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		let mut x = Mat::<T>::full(n, 3, T::nan());
		let mut mem =
			MemBuffer::new(lstsq_from_svd_scratch::<T>(m, n, 3, ParShape::Seq));
		let info = lstsq_from_svd(
			x.as_mut(),
			s.as_ref(),
			u.as_ref(),
			v.as_ref(),
			b.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		);
		let mut y = Mat::<T>::zeros(n, 3);
		let (info2, _) =
			solve(a.as_ref(), b.as_ref(), y.as_mut(), Par::Seq).unwrap();
		assert_eq!(info, info2);
		close_to(x.as_ref(), y.as_ref(), 4.0);
	}
}
#[test]
fn p6_from_svd_factors() {
	from_factors::<f32>(|re, _| re as f32);
	from_factors::<f64>(|re, _| re);
	from_factors::<c32>(|re, im| c32::new(re as f32, im as f32));
	from_factors::<c64>(c64::new);
}

// P7: rejected shapes. Each case is valid but for one dimension, and the
// scratch is sized for the valid problem, so only the shape check can panic.
#[track_caller]
fn bad_svd_lstsq(
	a: (usize, usize),
	x: (usize, usize),
	rhs: (usize, usize),
	s: usize,
) {
	let (m, n) = a;
	let a = Mat::<f64>::zeros(m, n);
	let mut x = Mat::<f64>::zeros(x.0, x.1);
	let rhs = Mat::<f64>::zeros(rhs.0, rhs.1);
	let mut s = Diag::<f64>::zeros(s);
	let mut mem = MemBuffer::new(svd_lstsq_scratch::<f64>(
		m + 8,
		n + 8,
		rhs.ncols() + 8,
		ParShape::Seq,
		Default::default(),
	));
	let _ = svd_lstsq(
		a.as_ref(),
		x.as_mut(),
		s.as_mut(),
		rhs.as_ref(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
		Default::default(),
	);
}
#[test]
#[should_panic(expected = "x.nrows() == a.ncols()")]
fn p7_svd_lstsq_x_rows() {
	bad_svd_lstsq((5, 3), (4, 2), (5, 2), 3);
}
#[test]
#[should_panic(expected = "rhs.nrows() == a.nrows()")]
fn p7_svd_lstsq_rhs_rows() {
	bad_svd_lstsq((5, 3), (3, 2), (4, 2), 3);
}
#[test]
#[should_panic(expected = "x.ncols() == rhs.ncols()")]
fn p7_svd_lstsq_x_cols() {
	bad_svd_lstsq((5, 3), (3, 1), (5, 2), 3);
}
#[test]
#[should_panic(expected = "s.dim() ==")]
fn p7_svd_lstsq_s_dim() {
	bad_svd_lstsq((5, 3), (3, 2), (5, 2), 4);
}

#[track_caller]
fn bad_from_svd(
	u: (usize, usize),
	v: (usize, usize),
	x: (usize, usize),
	rhs: (usize, usize),
	s: usize,
) {
	let u = Mat::<f64>::zeros(u.0, u.1);
	let v = Mat::<f64>::zeros(v.0, v.1);
	let mut x = Mat::<f64>::zeros(x.0, x.1);
	let rhs = Mat::<f64>::zeros(rhs.0, rhs.1);
	let s = Diag::<f64>::zeros(s);
	let mut mem = MemBuffer::new(lstsq_from_svd_scratch::<f64>(
		u.nrows() + 8,
		v.nrows() + 8,
		rhs.ncols() + 8,
		ParShape::Seq,
	));
	let _ = lstsq_from_svd(
		x.as_mut(),
		s.as_ref(),
		u.as_ref(),
		v.as_ref(),
		rhs.as_ref(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	);
}
#[test]
#[should_panic(expected = "u.nrows() == rhs.nrows()")]
fn p7_from_svd_rhs_rows() {
	bad_from_svd((5, 3), (4, 3), (4, 2), (6, 2), 3);
}
#[test]
#[should_panic(expected = "v.nrows() == x.nrows()")]
fn p7_from_svd_x_rows() {
	bad_from_svd((5, 3), (4, 3), (3, 2), (5, 2), 3);
}
#[test]
#[should_panic(expected = "x.ncols() == rhs.ncols()")]
fn p7_from_svd_x_cols() {
	bad_from_svd((5, 3), (4, 3), (4, 1), (5, 2), 3);
}
#[test]
#[should_panic(expected = "u.ncols() >= k")]
fn p7_from_svd_u_cols() {
	bad_from_svd((5, 2), (4, 4), (4, 2), (5, 2), 4);
}
#[test]
#[should_panic(expected = "v.ncols() >= k")]
fn p7_from_svd_v_cols() {
	bad_from_svd((5, 4), (4, 2), (4, 2), (5, 2), 4);
}
#[test]
#[should_panic(expected = "s.dim() >= k")]
fn p7_from_svd_s_dim() {
	bad_from_svd((5, 4), (4, 4), (4, 2), (5, 2), 3);
}

/// review of #370: an infinite `rel_tol` drops every finite singular value when
/// `sigma_max` is finite and positive, for every scalar type. in double-double
/// arithmetic (`fx128`) `inf * sigma_max` is NaN, which the cut-off would turn
/// into a zero relative term and so keep the value (rank 1 instead of 0)
#[test]
fn infinite_rel_tol_drops_every_finite_value_for_fx128() {
	use colmat::fx128;
	let one = fx128::from_f64(1.0);
	let u = Mat::<fx128>::from_fn(1, 1, |_, _| one);
	let v = u.clone();
	let s = Mat::<fx128>::from_fn(1, 1, |_, _| fx128::from_f64(2.0));
	let b = Mat::<fx128>::from_fn(1, 1, |_, _| one);
	let mut x = Mat::<fx128>::from_fn(1, 1, |_, _| one);
	let mut mem = dyn_stack::MemBuffer::new(lstsq_from_svd_scratch::<fx128>(
		1,
		1,
		1,
		colmat::ParShape::Seq,
	));
	let params: Spec<SvdLstsqParams, fx128> = Spec::new(SvdLstsqParams {
		rel_tol: Some(f64::INFINITY),
		..<SvdLstsqParams as Auto<fx128>>::auto()
	});
	let info = lstsq_from_svd(
		x.as_mut(),
		s.col(0).as_diagonal(),
		u.as_ref(),
		v.as_ref(),
		b.as_ref(),
		Par::Seq,
		dyn_stack::MemStack::new(&mut mem),
		params,
	);
	assert_eq!(info.rank, 0);
	assert_eq!(x[(0, 0)], fx128::from_f64(0.0));
}

/// `lstsq_from_svd` for `fx128` with `U = V = [1]`, `s = [sigma]` and
/// `B = [b]`, on exactly the queried scratch: `(rank, x)`
fn fx128_one_by_one(
	sigma: colmat::fx128,
	b: colmat::fx128,
	rel_tol: Option<f64>,
) -> (usize, colmat::fx128) {
	use colmat::fx128;
	let one = fx128::from_f64(1.0);
	let u = Mat::<fx128>::from_fn(1, 1, |_, _| one);
	let s = Mat::<fx128>::from_fn(1, 1, |_, _| sigma);
	let b = Mat::<fx128>::from_fn(1, 1, |_, _| b);
	let mut x = Mat::<fx128>::from_fn(1, 1, |_, _| one);
	let mut mem = dyn_stack::MemBuffer::new(lstsq_from_svd_scratch::<fx128>(
		1,
		1,
		1,
		colmat::ParShape::Seq,
	));
	let params: Spec<SvdLstsqParams, fx128> = Spec::new(SvdLstsqParams {
		rel_tol,
		..<SvdLstsqParams as Auto<fx128>>::auto()
	});
	let info = lstsq_from_svd(
		x.as_mut(),
		s.col(0).as_diagonal(),
		u.as_ref(),
		u.as_ref(),
		b.as_ref(),
		Par::Seq,
		dyn_stack::MemStack::new(&mut mem),
		params,
	);
	(info.rank, x[(0, 0)])
}

/// review of #370: a finite `rel_tol` whose product with `sigma_max` overflows
/// is an infinite threshold, so every finite value is dropped. `s = [2^1022]`,
/// `rel_tol = 4`: rank 0 for `f64`; double-double `fx128` produced NaN for the
/// overflowing product, which the cut-off turned into a zero term (rank 1)
#[test]
fn overflowing_rel_tol_product_drops_every_finite_value_for_fx128() {
	use colmat::fx128;
	let sigma = fx128::from_f64(2f64.powi(1022));
	let (rank, x) = fx128_one_by_one(sigma, fx128::from_f64(1.0), Some(4.0));
	assert_eq!(rank, 0);
	assert_eq!(x, fx128::from_f64(0.0));
}

/// review of #370: the quotient keeps double-double precision for a large
/// `sigma`. a rounded reciprocal of `sigma` lost its low word once `1 / sigma`
/// fell below about `2^-970`; dividing keeps it. `B = (1 + 2^-80) 2^e`,
/// `s = 3 2^(e - 3)`, compared with `B / s` formed directly in `fx128`
#[test]
fn large_sigma_keeps_fx128_precision() {
	use colmat::fx128;
	use colmat::traits::math_utils::abs;
	let tail = fx128::from_f64(1.0) + fx128::from_f64(2f64.powi(-80));
	for e in [900, 1000, 1023] {
		let b = fx128::from_f64(2f64.powi(e)) * tail;
		let sigma = fx128::from_f64(3.0 * 2f64.powi(e - 3));
		let (rank, x) = fx128_one_by_one(sigma, b, Some(0.0));
		assert_eq!(rank, 1);
		let expected = b / sigma;
		let err = abs(&(x - expected)) / abs(&expected);
		assert!(
			err <= fx128::from_f64(4.0 * 2f64.powi(-104)),
			"e = {e}: relative error {err:?}"
		);
	}
}

//! Dynamic regularization of the LLT factorization must be reflected in the factor
//! (tensor4all/colmat-rs#332). `cholesky_in_place` counts a regularized pivot but the leaf scaled
//! the raw `A[j, j]` by `1/sqrt(delta)`, so the diagonal stayed zero and, above the leaf size, the
//! panel solve divided by zero and produced non-finite entries. The contract is
//! `L L^H = A + E`, with `E` diagonal and nonzero only at the counted pivots.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::*;
use colmat::{Mat, Par, c32, c64};
use colmat_traits::ComplexField;
use colmat_traits::ext::*;
use colmat_traits::math_utils::{from_f64, from_real, one, zero};

fn check<T: ComplexField + Copy>(n: usize, tolerance: f64) {
	// `ones(n, n)` is positive semidefinite of rank one: every pivot after the first is zero, so
	// every one of them is regularized to `delta`.
	let a = Mat::<T>::from_fn(n, n, |_, _| from_f64::<T>(1.0));
	let regularization = LltRegularization {
		dynamic_regularization_delta: from_f64::<T::Real>(1e-2),
		dynamic_regularization_epsilon: from_f64::<T::Real>(1e-8),
	};
	let mut l = a;
	let mut mem = MemBuffer::new(cholesky_in_place_scratch::<T>(
		n,
		Par::Seq.shape(),
		Default::default(),
	));
	let info = cholesky_in_place(
		l.as_mut(),
		regularization,
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap();
	assert_eq!(info.dynamic_regularization_count, n - 1, "n = {n}");
	assert!(
		l[(0, 0)].real() > zero::<T::Real>() && l[(0, 0)].is_finite(),
		"n = {n}: first pivot"
	);
	let regularized_diagonal = from_f64::<T::Real>(1e-2).sqrt();
	for j in 1..n {
		assert!(
			(l[(j, j)].real() - regularized_diagonal.clone()).abs()
				<= from_f64::<T::Real>(tolerance),
			"n = {n}: L[{j}, {j}] = {:?}",
			l[(j, j)]
		);
		assert!(l[(j, j)].is_finite(), "n = {n}: L[{j}, {j}] is not finite");
	}
	let mut llh = Mat::<T>::zeros(n, n);
	for j in 0..n {
		for i in j..n {
			let mut sum = zero::<T>();
			for k in 0..=j {
				sum += l[(i, k)] * l[(j, k)].conj();
			}
			llh[(i, j)] = sum;
		}
	}
	for i in 0..n {
		for j in 0..=i {
			let expected = if i == j && j > 0 {
				one::<T::Real>() + from_f64::<T::Real>(1e-2)
			} else {
				one::<T::Real>()
			};
			assert!(
				(llh[(i, j)] - from_real::<T>(&expected)).abs()
					<= from_f64::<T::Real>(tolerance),
				"n = {n}: L L^H[{i}, {j}] = {:?}, expected {expected:?}",
				llh[(i, j)]
			);
		}
	}
}

#[test]
fn dynamic_regularization_updates_the_f64_factor_diagonal() {
	// 3 is below the f64 LLT leaf size (32) and exercises the SIMD leaf's last columns; 40 and 100
	// cross into the blocked recursion, where the panel solve used to read the zero diagonal.
	check::<f64>(3, 1e-12);
	check::<f64>(40, 1e-12);
	check::<f64>(100, 1e-12);
}

#[test]
fn dynamic_regularization_updates_single_precision_and_complex_factors() {
	check::<f32>(40, 1e-4);
	check::<c64>(40, 1e-12);
	check::<c32>(40, 1e-4);
}

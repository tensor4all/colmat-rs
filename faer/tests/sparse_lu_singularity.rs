//! a reciprocal condition estimate as the numeric-singularity signal of the
//! sparse LU paths
//!
//! see tensor4all/colmat-rs#72: the factorizations report
//! [`LuError::NumericSingular`] only for an exactly zero pivot, so an exactly
//! singular matrix whose pivot rounds to a tiny nonzero value factors as `Ok`.
//! the chosen signal is the reciprocal condition estimate
//! [`LuRef::rcond_estimate`], whose cutoff belongs to the caller. these tests
//! pin the exact-zero behaviour that stays and check the estimate against a
//! dense reference.
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::solvers::DenseSolveCore;
use colmat::sparse::SparseColMat;
use colmat::sparse::Triplet;
use colmat::sparse::linalg::LuError;
use colmat::sparse::linalg::{SupernodalThreshold, lu::*};
use colmat::traits::ComplexField;
use colmat::traits::ext::ComplexFieldExt;
use colmat::traits::math_utils::from_f64;
use colmat::{Par, ParShape};

const BACKENDS: [SupernodalThreshold; 2] = [
	SupernodalThreshold::FORCE_SIMPLICIAL,
	SupernodalThreshold::FORCE_SUPERNODAL,
];

fn csc<T: ComplexField>(
	n: usize,
	f: impl Fn(usize, usize) -> T,
) -> SparseColMat<usize, T> {
	let trips: Vec<_> = (0..n)
		.flat_map(|j| (0..n).map(move |i| (i, j)))
		.map(|(i, j)| Triplet {
			row: i,
			col: j,
			val: f(i, j),
		})
		.collect();
	SparseColMat::<usize, T>::try_new_from_triplets(n, n, &trips).unwrap()
}

fn from_rows<T: ComplexField>(rows: &[&[f64]]) -> SparseColMat<usize, T> {
	csc(rows.len(), |i, j| from_f64::<T>(rows[i][j]))
}

/// runs `f` on the factorization of `a`, with the symbolic and numeric parts
/// kept alive for the duration of the call
fn with_lu<T: ComplexField, R>(
	a: &SparseColMat<usize, T>,
	threshold: SupernodalThreshold,
	f: impl FnOnce(Result<LuRef<'_, usize, T>, LuError>) -> R,
) -> R {
	let sym = factorize_symbolic_lu(
		a.symbolic(),
		LuSymbolicParams {
			supernodal_flop_ratio_threshold: threshold,
			..Default::default()
		},
	)
	.unwrap();
	let mut num = NumericLu::new();
	let mut mem =
		MemBuffer::new(sym.factorize_numeric_lu_scratch::<T>(
			ParShape::Seq,
			Default::default(),
		));
	let res = sym.factorize_numeric_lu(
		&mut num,
		a.as_ref(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	);
	f(res)
}

/// the estimate, or the error the factorization itself returned: the same
/// factorization is used for both branches, so a target that reports an exact
/// zero pivot is observed on the failure it actually produced
fn estimate<T: ComplexField>(
	a: &SparseColMat<usize, T>,
	threshold: SupernodalThreshold,
) -> Result<T::Real, LuError> {
	with_lu(a, threshold, |res| match res {
		Ok(f) => {
			let mut mem =
				MemBuffer::new(f.rcond_estimate_scratch(ParShape::Seq));
			Ok(f.rcond_estimate(Par::Seq, MemStack::new(&mut mem)))
		},
		Err(e) => Err(e),
	})
}

/// asserts that the factorization reported an exactly zero pivot
fn assert_numeric_singular<T: ComplexField>(
	a: &SparseColMat<usize, T>,
	threshold: SupernodalThreshold,
) {
	match estimate(a, threshold) {
		Err(LuError::NumericSingular { .. }) => {},
		Err(e) => panic!("expected a numeric singularity, got {e:?}"),
		Ok(rc) => panic!("expected a numeric singularity, got rcond {rc:?}"),
	}
}

/// the exact reciprocal $1$-norm condition number of the dense matrix, with
/// $\|A^{-1}\|_1$ from the dense partial-pivoting LU: an implementation that
/// shares no code with the sparse estimator
fn exact_rcond<T: ComplexField>(a: &SparseColMat<usize, T>) -> T::Real {
	let n = a.nrows();
	let dense = a.to_dense();
	let inv = dense.partial_piv_lu(Par::Seq).inverse(Par::Seq);
	let mut a_norm = from_f64::<T::Real>(0.0);
	let mut inv_norm = from_f64::<T::Real>(0.0);
	for j in 0..n {
		let mut a_sum = from_f64::<T::Real>(0.0);
		let mut inv_sum = from_f64::<T::Real>(0.0);
		for i in 0..n {
			a_sum += dense[(i, j)].abs();
			inv_sum += inv[(i, j)].abs();
		}
		if a_sum > a_norm {
			a_norm = a_sum;
		}
		if inv_sum > inv_norm {
			inv_norm = inv_sum;
		}
	}
	(a_norm * inv_norm).recip()
}

fn assert_estimate_matches_reference<T: ComplexField>() {
	let rows: [&[f64]; 4] = [
		&[4.0, 1.0, 0.0, 2.0],
		&[1.0, 5.0, -1.0, 0.0],
		&[0.0, -1.0, 3.0, 1.0],
		&[2.0, 0.0, 1.0, 6.0],
	];
	let a = from_rows::<T>(&rows);
	for threshold in BACKENDS {
		let est = estimate(&a, threshold)
			.expect("well-conditioned matrix must factor");
		let reference = exact_rcond(&a);
		// an upper bound, so `est` sits above the reference by at most the
		// rounding slack; an overly optimistic estimate would fall below it
		let slack = from_f64::<T::Real>(1e-5);
		let lower =
			reference.clone() * (from_f64::<T::Real>(1.0) - slack.clone());
		let upper = reference.clone() * (from_f64::<T::Real>(1.0) + slack);
		assert!(est >= lower, "{est:?} vs {reference:?}");
		// and this fixture is not a Hager counterexample: the estimate is tight
		assert!(est <= upper, "{est:?} vs {reference:?}");
	}
}

#[test]
fn estimate_matches_dense_reference() {
	assert_estimate_matches_reference::<f64>();
	assert_estimate_matches_reference::<f32>();
}

#[test]
fn exactly_singular_matrix_is_reported() {
	// exactly rank deficient in exact arithmetic, but the last pivot does not
	// round to an exact zero, so the factorization succeeds: the estimate is the
	// signal the caller gets
	let a = from_rows::<f64>(&[
		&[1.0, 2.0, 3.0],
		&[4.0, 5.0, 6.0],
		&[7.0, 8.0, 9.0],
	]);
	for threshold in BACKENDS {
		match estimate(&a, threshold) {
			// the pivot rounds to a tiny nonzero value on this target
			Ok(rc) => {
				assert!(rc < 1e-14, "rcond {rc:?} should be at rounding level")
			},
			// a target whose code generation leaves an exact zero pivot
			Err(LuError::NumericSingular { .. }) => {},
			Err(e) => panic!("unexpected factorization error {e:?}"),
		}
	}
}

#[test]
fn exact_zero_pivot_is_still_an_error() {
	// a pivot that is exactly zero keeps returning the structured error, in both
	// backends; the estimate does not replace it
	let a = from_rows::<f64>(&[
		&[1.0, 1.0, 1.0],
		&[1.0, 2.0, 3.0],
		&[2.0, 3.0, 4.0],
	]);
	for threshold in BACKENDS {
		assert_numeric_singular(&a, threshold);
	}
	let diagonal = from_rows::<f64>(&[
		&[1.0, 0.0, 0.0],
		&[0.0, 0.0, 0.0],
		&[0.0, 0.0, 1.0],
	]);
	for threshold in BACKENDS {
		assert_numeric_singular(&diagonal, threshold);
	}
}

#[test]
fn near_singular_matrix_has_a_small_estimate() {
	let eps = 1e-13;
	let a = from_rows::<f64>(&[&[1.0, 1.0], &[1.0, 1.0 + eps]]);
	for threshold in BACKENDS {
		let rc =
			estimate(&a, threshold).expect("a nonsingular matrix must factor");
		// kappa_1 = 1 / rcond is of the order 4 / eps
		assert!(rc < 1e-11, "rcond {rc:?}");
		assert!(rc > 1e-15, "rcond {rc:?}");
	}
}

#[test]
fn uniform_probe_blind_spot_is_not_a_false_positive() {
	// a matrix whose rows are nearly identical and whose inverse is nearly
	// constant-signed: the uniform starting probe does not hide the near
	// singularity, the estimate follows `delta / (2 - delta)`
	let delta = 1e-8;
	let a = from_rows::<f64>(&[&[1.0, 1.0 - delta], &[1.0 - delta, 1.0]]);
	for threshold in BACKENDS {
		let rc =
			estimate(&a, threshold).expect("a nonsingular matrix must factor");
		let expected = delta / (2.0 - delta);
		assert!((rc - expected).abs() < 1e-3 * expected, "rcond {rc:?}");
	}
}

#[test]
fn alternating_sign_probe_catches_a_missed_maximizing_column() {
	// A = diag(0.25, B) with B = [[1, 1-d], [1-d, 1]] and d = 1e-8. in exact
	// arithmetic the uniform probe picks the 0.25 block, the next Hager
	// iteration reproduces `est = 4` and stops, so the estimate is
	// `1 / (4 (2-d))` while the true reciprocal condition number is
	// `d / (2-d)`: already at n = 3 the Hager estimate alone is too large by
	// a factor of order `1/d`. the alternating-sign probe sees the `B` block
	let d = 1e-8;
	let a = from_rows::<f64>(&[
		&[0.25, 0.0, 0.0],
		&[0.0, 1.0, 1.0 - d],
		&[0.0, 1.0 - d, 1.0],
	]);
	let reference = exact_rcond(&a);
	let true_rcond = d / (2.0 - d);
	assert!(
		(reference - true_rcond).abs() < 1e-2 * true_rcond,
		"dense reference {reference:?} vs {true_rcond:?}"
	);
	for threshold in BACKENDS {
		let est =
			estimate(&a, threshold).expect("a nonsingular matrix must factor");
		// the estimate is an upper bound of the true reciprocal condition
		// number, so it may not fall below it by more than rounding: both the
		// dense reference and the triangular solves carry a relative error of
		// order `kappa * eps` here, which is `1e-8` for `kappa ~ 1e8`
		assert!(est >= reference * (1.0 - 1e-6), "{est:?} vs {reference:?}");
		// and the probe removes the old `1 / (4 d)` factor: the estimate stays
		// within a small factor of the reference
		assert!(est <= reference * 4.0, "{est:?} vs {reference:?}");
	}
}

#[test]
fn ill_conditioned_three_by_three_estimate() {
	// rows 2 and 3 differ by `eps` in the last entry, so the last pivot is of
	// order `eps` and the estimate must follow it
	let eps = 1e-10;
	let a = from_rows::<f64>(&[
		&[2.0, 1.0, 1.0],
		&[4.0, 3.0, 1.0],
		&[4.0, 3.0, 1.0 + eps],
	]);
	for threshold in BACKENDS {
		let rc =
			estimate(&a, threshold).expect("a nonsingular matrix must factor");
		assert!(rc < 1e-9, "rcond {rc:?}");
	}
	let well = from_rows::<f64>(&[
		&[2.0, 1.0, 1.0],
		&[4.0, 3.0, 1.0],
		&[4.0, 3.0, 2.0],
	]);
	for threshold in BACKENDS {
		let rc = estimate(&well, threshold)
			.expect("a nonsingular matrix must factor");
		assert!(rc > 1e-2, "rcond {rc:?}");
	}
}

#[test]
fn well_conditioned_control_is_not_flagged() {
	let a = from_rows::<f64>(&[&[4.0, 1.0], &[1.0, 3.0]]);
	for threshold in BACKENDS {
		let rc = estimate(&a, threshold)
			.expect("well-conditioned matrix must factor");
		// exact value: 1 / (5 * 5 / 11) = 11 / 25
		assert!((rc - 0.44).abs() < 1e-12, "rcond {rc:?}");
	}
	// diagonally dominant 5x5
	let rows: [&[f64]; 5] = [
		&[10.0, 1.0, 0.0, 0.0, 1.0],
		&[1.0, 9.0, 1.0, 0.0, 0.0],
		&[0.0, 1.0, 8.0, 1.0, 0.0],
		&[0.0, 0.0, 1.0, 7.0, 1.0],
		&[1.0, 0.0, 0.0, 1.0, 6.0],
	];
	let a = from_rows::<f64>(&rows);
	for threshold in BACKENDS {
		let rc = estimate(&a, threshold)
			.expect("well-conditioned matrix must factor");
		assert!(rc > 0.1, "rcond {rc:?}");
	}
}

#[test]
fn asymmetric_exact_estimate() {
	// A = [[1, 1, 1], [0, 1, 0], [0, 0, 1]] has ||A||_1 = 2 and
	// ||A^{-1}||_1 = 2, so rcond = 1/4, while the same computation on the
	// transpose would give 1/(3*3) = 1/9: a transposed estimate fails here
	let a = from_rows::<f64>(&[
		&[1.0, 1.0, 1.0],
		&[0.0, 1.0, 0.0],
		&[0.0, 0.0, 1.0],
	]);
	for threshold in BACKENDS {
		let rc =
			estimate(&a, threshold).expect("a nonsingular matrix must factor");
		assert!((rc - 0.25).abs() < 1e-15, "rcond {rc:?}");
	}
	// A = [[1, 2], [3, 4]]: 1 / (6 * 3.5) = 1/21
	let small = from_rows::<f64>(&[&[1.0, 2.0], &[3.0, 4.0]]);
	for threshold in BACKENDS {
		let rc = estimate(&small, threshold)
			.expect("a nonsingular matrix must factor");
		assert!((rc - 1.0 / 21.0).abs() < 1e-15, "rcond {rc:?}");
	}
}

#[test]
fn rescaling_does_not_change_the_estimate() {
	// a power of two scales every entry exactly, so the estimate is unchanged
	let rows: [&[f64]; 3] =
		[&[2.0, 1.0, 0.0], &[1.0, 3.0, 1.0], &[0.0, 1.0, 4.0]];
	let a = from_rows::<f64>(&rows);
	let scaled = csc(3, |i, j| rows[i][j] * 1024.0);
	for threshold in BACKENDS {
		let rc = estimate(&a, threshold).unwrap();
		let rc_scaled = estimate(&scaled, threshold).unwrap();
		assert!((rc - rc_scaled).abs() < 1e-12, "{rc:?} vs {rc_scaled:?}");
	}
}

#[test]
fn complex_estimate_matches_dense_reference() {
	use colmat::c64;
	let entries = [
		[c64::new(3.0, 1.0), c64::new(1.0, 0.0), c64::new(0.0, 0.0)],
		[c64::new(-1.0, 0.0), c64::new(2.0, -1.0), c64::new(1.0, 0.0)],
		[c64::new(0.0, 0.0), c64::new(1.0, 1.0), c64::new(4.0, 0.0)],
	];
	let a = csc::<c64>(3, |i, j| entries[i][j]);
	for threshold in BACKENDS {
		let est = estimate(&a, threshold).unwrap();
		let reference = exact_rcond(&a);
		// the estimate is an upper bound of the reference, and this fixture is
		// one where the probe reaches the maximizing column, so the comparison
		// is tight in both directions
		assert!(est <= reference * 1.0001, "{est:?} vs {reference:?}");
		assert!(est >= reference * 0.9999, "{est:?} vs {reference:?}");
		assert!(est > 0.01);
	}
	// the norm and the phase both use the complex modulus, so a 1x1 matrix is
	// perfectly conditioned (the 1-norm of |1+i| is sqrt(2), not 2)
	let scalar = csc::<c64>(1, |_, _| c64::new(1.0, 1.0));
	for threshold in BACKENDS {
		let rc = estimate(&scalar, threshold).unwrap();
		assert!((rc - 1.0).abs() < 1e-15, "rcond {rc:?}");
	}
	// a rank-one complex matrix: exactly singular, tiny estimate
	let singular = csc::<c64>(2, |i, j| {
		c64::new(1.0 + i as f64, 1.0) * c64::new(1.0, 2.0 + j as f64)
	});
	for threshold in BACKENDS {
		match estimate(&singular, threshold) {
			Ok(rc) => assert!(rc < 1e-14, "rcond {rc:?}"),
			Err(LuError::NumericSingular { .. }) => {},
			Err(e) => panic!("unexpected factorization error {e:?}"),
		}
	}
}

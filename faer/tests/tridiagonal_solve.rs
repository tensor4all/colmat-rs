use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::lu::tridiagonal::{self, TridiagonalError};
use colmat::{Mat, Par, mat};

#[test]
fn adjacent_swaps_and_fill_with_strided_rhs() {
	// [[0, 1, 0, 0], [2, 0, 1, 0], [0, 4, 0, 1], [0, 0, 8, 2]].
	// All three elimination steps swap rows. The first two create U fill.
	let mut lower = [2.0, 4.0, 8.0];
	let mut diagonal = [0.0, 0.0, 0.0, 2.0];
	let mut upper = [1.0; 3];
	let mut rhs = mat![[32.0, 12.0, 5.0, 2.0], [4.0, 6.0, -4.0, 1.0]];
	let mut scratch =
		MemBuffer::new(tridiagonal::solve_in_place_scratch::<f64>(4, 2));
	tridiagonal::solve_in_place(
		&mut lower,
		&mut diagonal,
		&mut upper,
		rhs.as_mut().transpose_mut().reverse_rows_mut(),
		Par::Seq,
		MemStack::new(&mut scratch),
	)
	.unwrap();
	assert_eq!(rhs, mat![[4.0, 3.0, 2.0, 1.0], [2.0, 0.0, 1.0, -2.0]]);
	assert_eq!(diagonal, [2.0, 4.0, 8.0, -0.25]);
	assert_eq!(lower, [0.0, 0.25, 0.0]);
	assert_eq!(upper, [0.0, 0.0, 2.0]);

	// All pivots stay on the diagonal in this second call. The same scratch
	// buffer still contains row swaps and fill from the first system.
	tridiagonal::solve_in_place(
		&mut [0.0; 3],
		&mut [1.0; 4],
		&mut [0.0; 3],
		rhs.as_mut().transpose_mut(),
		Par::Seq,
		MemStack::new(&mut scratch),
	)
	.unwrap();
	assert_eq!(rhs, mat![[4.0, 3.0, 2.0, 1.0], [2.0, 0.0, 1.0, -2.0]]);
}

#[test]
fn not_a_knot_cubic_spline() {
	// Default CubicSpline on [0, 1, 2, 3], for y = x^3. The first and last
	// rows are not diagonally dominant. The derivatives are [0, 3, 12, 27].
	let mut rhs: Mat<f64> = mat![[6.0], [24.0], [78.0], [51.0]];
	let mut scratch =
		MemBuffer::new(tridiagonal::solve_in_place_scratch::<f64>(4, 1));
	tridiagonal::solve_in_place(
		&mut [1.0, 1.0, 2.0],
		&mut [1.0, 4.0, 4.0, 1.0],
		&mut [2.0, 1.0, 1.0],
		rhs.as_mut(),
		Par::Seq,
		MemStack::new(&mut scratch),
	)
	.unwrap();
	let expected = [0.0, 3.0, 12.0, 27.0];
	for (i, expected) in expected.into_iter().enumerate() {
		assert!(
			(rhs[(i, 0)] - expected).abs()
				<= 32.0 * f64::EPSILON * expected.abs().max(1.0)
		);
	}
}

#[test]
fn singular_pivot_leaves_rhs_untouched() {
	let b = mat![[2.0, 3.0], [5.0, 8.0]];
	let mut rhs = b.clone();
	let mut scratch =
		MemBuffer::new(tridiagonal::solve_in_place_scratch::<f64>(2, 2));
	let err = tridiagonal::solve_in_place(
		&mut [1.0],
		&mut [1.0, 1.0],
		&mut [1.0],
		rhs.as_mut(),
		Par::Seq,
		MemStack::new(&mut scratch),
	)
	.unwrap_err();
	assert_eq!(err, TridiagonalError::SingularPivot { index: 1 });
	assert_eq!(rhs, b);

	let mut scalar = mat![[5.0]];
	let err = tridiagonal::solve_in_place(
		&mut [],
		&mut [0.0],
		&mut [],
		scalar.as_mut(),
		Par::Seq,
		MemStack::new(&mut []),
	)
	.unwrap_err();
	assert_eq!(err, TridiagonalError::SingularPivot { index: 0 });
	assert_eq!(scalar, mat![[5.0]]);
}

#[test]
fn empty_problem_leaves_diagonals_untouched() {
	assert_eq!(
		tridiagonal::solve_in_place_scratch::<f64>(0, 3).size_bytes(),
		0
	);
	tridiagonal::solve_in_place(
		&mut [],
		&mut [],
		&mut [],
		Mat::<f64>::zeros(0, 3).as_mut(),
		Par::Seq,
		MemStack::new(&mut []),
	)
	.unwrap();

	assert_eq!(
		tridiagonal::solve_in_place_scratch::<f64>(3, 0).size_bytes(),
		0
	);
	let mut lower = [2.0, 3.0];
	let mut diagonal = [0.0, 0.0, 4.0];
	let mut upper = [5.0, 6.0];
	tridiagonal::solve_in_place(
		&mut lower,
		&mut diagonal,
		&mut upper,
		Mat::<f64>::zeros(3, 0).as_mut(),
		Par::Seq,
		MemStack::new(&mut []),
	)
	.unwrap();
	assert_eq!(lower, [2.0, 3.0]);
	assert_eq!(diagonal, [0.0, 0.0, 4.0]);
	assert_eq!(upper, [5.0, 6.0]);
}

#[test]
#[should_panic]
fn rejects_mismatched_off_diagonal() {
	let _ = tridiagonal::solve_in_place(
		&mut [],
		&mut [1.0, 2.0],
		&mut [1.0],
		Mat::<f64>::zeros(2, 1).as_mut(),
		Par::Seq,
		MemStack::new(&mut []),
	);
}

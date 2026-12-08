use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::lu::banded::{self, BandedLuError};
use colmat::{Mat, Par, mat};

#[test]
fn pivot_fill_and_factor_reuse() {
	// A = [[0, 1, 0], [1, 2, 1], [0, 1, 2]]. Step zero swaps the
	// first two rows and creates U[0, 2] in the fill row.
	let mut storage = mat![
		[f64::NAN, f64::NAN, f64::NAN],
		[f64::NAN, 1.0, 1.0],
		[0.0, 2.0, 2.0],
		[1.0, 1.0, f64::NAN],
		[987.0, 987.0, 987.0],
	];
	let mut pivots = [usize::MAX; 3];
	let mut factor_mem = MemBuffer::new(banded::lu_in_place_scratch());
	let mut solve_mem = MemBuffer::new(banded::solve_in_place_scratch());
	{
		// The four-row view has a larger column stride than its row count.
		let lu = banded::lu_in_place(
			storage.as_mut().submatrix_mut(0, 0, 4, 3),
			1,
			1,
			&mut pivots,
			Par::Seq,
			MemStack::new(&mut factor_mem),
		)
		.unwrap();
		// Transposing and reversing this view gives a non-unit, negative row stride.
		let mut rhs = mat![[8.0, 8.0, 2.0], [2.0, 0.0, -2.0]];
		lu.solve_in_place(
			rhs.as_mut().transpose_mut().reverse_rows_mut(),
			Par::Seq,
			MemStack::new(&mut solve_mem),
		);
		assert_eq!(rhs, mat![[3.0, 2.0, 1.0], [2.0, -2.0, 2.0]]);
		let mut rhs = mat![[0.0], [1.0], [0.0]];
		lu.solve_in_place(
			rhs.as_mut(),
			Par::Seq,
			MemStack::new(&mut solve_mem),
		);
		assert_eq!(rhs, mat![[1.0], [0.0], [0.0]]);
		lu.solve_in_place(
			Mat::<f64>::zeros(3, 0).as_mut(),
			Par::Seq,
			MemStack::new(&mut solve_mem),
		);
	}
	assert_eq!(pivots, [1, 1, 2]);
	assert_eq!(storage[(0, 2)], 1.0);
	assert!(storage[(0, 0)].is_nan());
	assert!(storage[(0, 1)].is_nan());
	assert_eq!(storage[(4, 2)], 987.0);
}

#[test]
fn singular_pivot_reports_elimination_step() {
	let mut band = mat![[0.0, 0.0], [0.0, 2.0], [1.0, 2.0], [1.0, 0.0]];
	let mut pivots = [usize::MAX; 2];
	let err = banded::lu_in_place(
		band.as_mut(),
		1,
		1,
		&mut pivots,
		Par::Seq,
		MemStack::new(&mut []),
	)
	.unwrap_err();
	assert_eq!(err, BandedLuError::SingularPivot { index: 1 });
}

#[test]
fn empty_problem() {
	let mut band = Mat::<f64>::zeros(1, 0);
	let lu = banded::lu_in_place(
		band.as_mut(),
		0,
		0,
		&mut [],
		Par::Seq,
		MemStack::new(&mut []),
	)
	.unwrap();
	lu.solve_in_place(
		Mat::<f64>::zeros(0, 2).as_mut(),
		Par::Seq,
		MemStack::new(&mut []),
	);
}

#[test]
#[should_panic]
fn rejects_row_major_band() {
	let mut band = Mat::<f64>::zeros(3, 4);
	let _ = banded::lu_in_place(
		band.as_mut().transpose_mut(),
		1,
		1,
		&mut [0; 3],
		Par::Seq,
		MemStack::new(&mut []),
	);
}

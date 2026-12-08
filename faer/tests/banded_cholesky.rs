use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::{banded, llt::factor::LltError};
use colmat::{Mat, Par, c64, mat};

#[test]
fn hermitian_lower_band_reuse_and_padding() {
	let z = c64::new;
	// L has diagonal [2, 2, 1] and lower diagonal [1 + i, 2 - i].
	let a = mat![
		[z(4.0, 0.0), z(2.0, -2.0), z(0.0, 0.0)],
		[z(2.0, 2.0), z(6.0, 0.0), z(4.0, 2.0)],
		[z(0.0, 0.0), z(4.0, -2.0), z(6.0, 0.0)],
	];
	let ignored = z(f64::NAN, f64::NAN);
	let padding = z(123.0, 456.0);
	let mut storage = mat![
		[z(4.0, f64::NAN), z(6.0, f64::NAN), z(6.0, f64::NAN)],
		[z(2.0, 2.0), z(4.0, -2.0), ignored],
		[padding, padding, padding],
	];
	let mut factor_mem = MemBuffer::new(banded::cholesky_in_place_scratch());
	let mut solve_mem = MemBuffer::new(banded::solve_in_place_scratch());
	{
		let factor = banded::cholesky_in_place(
			storage.as_mut().submatrix_mut(0, 0, 2, 3),
			1,
			Par::Seq,
			MemStack::new(&mut factor_mem),
		)
		.unwrap();
		let x = mat![
			[z(1.0, 2.0), z(0.0, -2.0)],
			[z(2.0, 0.0), z(3.0, 1.0)],
			[z(0.0, 1.0), z(4.0, 0.0)]
		];
		let b = &a * &x;
		let mut rhs = b.as_ref().reverse_rows().transpose().to_owned();
		factor.solve_in_place(
			rhs.as_mut().transpose_mut().reverse_rows_mut(),
			Par::Seq,
			MemStack::new(&mut solve_mem),
		);
		assert_eq!(rhs, x.as_ref().reverse_rows().transpose().to_owned());

		let mut rhs = a.as_ref().subcols(0, 1).to_owned();
		factor.solve_in_place(
			rhs.as_mut(),
			Par::Seq,
			MemStack::new(&mut solve_mem),
		);
		assert_eq!(rhs, mat![[z(1.0, 0.0)], [z(0.0, 0.0)], [z(0.0, 0.0)]]);
		factor.solve_in_place(
			Mat::<c64>::zeros(3, 0).as_mut(),
			Par::Seq,
			MemStack::new(&mut solve_mem),
		);
	}
	assert_eq!(storage[(0, 0)], z(2.0, 0.0));
	assert_eq!(storage[(0, 1)], z(2.0, 0.0));
	assert_eq!(storage[(0, 2)], z(1.0, 0.0));
	assert_eq!(storage[(1, 0)], z(1.0, 1.0));
	assert_eq!(storage[(1, 1)], z(2.0, -1.0));
	assert!(storage[(1, 2)].re.is_nan());
	assert_eq!(storage[(2, 2)], padding);
}

#[test]
fn non_positive_pivot_reports_elimination_step() {
	let mut band = mat![[4.0, 4.0], [4.0, f64::NAN]];
	let err = banded::cholesky_in_place(
		band.as_mut(),
		1,
		Par::Seq,
		MemStack::new(&mut []),
	)
	.unwrap_err();
	assert!(matches!(err, LltError::NonPositivePivot { index: 1 }));

	for initial in [-1.0, 0.0, f64::NAN] {
		let mut band = mat![[initial]];
		let err = banded::cholesky_in_place(
			band.as_mut(),
			0,
			Par::Seq,
			MemStack::new(&mut []),
		)
		.unwrap_err();
		assert!(matches!(err, LltError::NonPositivePivot { index: 0 }));
	}
}

#[test]
fn empty_problem() {
	let mut band = Mat::<f64>::zeros(2, 0);
	let factor = banded::cholesky_in_place(
		band.as_mut(),
		1,
		Par::Seq,
		MemStack::new(&mut []),
	)
	.unwrap();
	factor.solve_in_place(
		Mat::<f64>::zeros(0, 2).as_mut(),
		Par::Seq,
		MemStack::new(&mut []),
	);
}

#[test]
#[should_panic(expected = "unit row stride")]
fn rejects_row_major_band() {
	let mut band = Mat::<f64>::zeros(3, 2);
	let _ = banded::cholesky_in_place(
		band.as_mut().transpose_mut(),
		1,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

use super::*;

fn range<T: ComplexField>(scalar: impl Fn(T::Real, T::Real) -> T) {
	let min = min_positive::<T::Real>();
	let max = max_positive::<T::Real>();
	let half = from_f64::<T::Real>(0.5);
	let one = scalar(one(), zero());
	for scale in [&min * &half, min.copy(), max * from_f64::<T::Real>(0.125)] {
		let diagonal = scalar(scale.copy() + &scale, zero());
		let subdiagonal = scalar(&scale * &half, scale * &half);
		let mut band = Mat::from_fn(2, 2, |i, j| match (i, j) {
			(0, _) => diagonal.copy(),
			(1, 0) => subdiagonal.copy(),
			_ => nan(),
		});
		let mut rhs = Mat::from_fn(2, 1, |i, _| {
			if i == 0 {
				diagonal.copy()
			} else {
				subdiagonal.copy()
			}
		});
		let llt = cholesky_in_place(
			band.as_mut(),
			1,
			Par::Seq,
			MemStack::new(&mut []),
		)
		.unwrap();
		llt.solve_in_place(rhs.as_mut(), Par::Seq, MemStack::new(&mut []));
		let err = (&rhs[(0, 0)] - &one).abs1() + rhs[(1, 0)].abs1();
		core::assert!(
			err <= from_f64::<T::Real>(8.0) * eps::<T::Real>(),
			"{err:?}"
		);
	}

	let tiny = scalar(min * eps::<T::Real>(), zero());
	let mut band = Mat::from_fn(1, 1, |_, _| tiny.copy());
	let mut rhs = band.clone();
	let llt =
		cholesky_in_place(band.as_mut(), 0, Par::Seq, MemStack::new(&mut []))
			.unwrap();
	llt.solve_in_place(rhs.as_mut(), Par::Seq, MemStack::new(&mut []));
	let err = (&rhs[(0, 0)] - &one).abs1();
	core::assert!(
		err <= from_f64::<T::Real>(4.0) * eps::<T::Real>(),
		"{err:?}"
	);
}

#[test]
fn range_limits() {
	range::<f32>(|re, _| re);
	range::<f64>(|re, _| re);
	range(c32::new);
	range(c64::new);
}

use super::*;

fn pivot_range<R: RealField, T: ComplexField<Real = R>>(
	scalar: impl Fn(R, R) -> T,
) {
	let min = min_positive::<R>();
	let max = max_positive::<R>();
	let half = from_f64::<R>(0.5);
	let one = one::<R>;
	for scale in [&min * &half, min, max * half] {
		// The quotient of identically scaled complex numbers is representable
		// even when squaring the pivot would overflow or underflow.
		let pivot = scalar(scale.copy(), scale.copy());
		let mut band = Mat::from_fn(3, 2, |i, j| match (i, j) {
			(1, 0) | (1, 1) | (2, 0) => pivot.copy(),
			_ => zero(),
		});
		let mut pivots = [0; 2];
		let lu = lu_in_place(
			band.as_mut(),
			1,
			0,
			&mut pivots,
			Par::Seq,
			MemStack::new(&mut []),
		)
		.unwrap();
		let mut rhs = Mat::from_fn(2, 1, |_, _| pivot.copy());
		lu.solve_in_place(rhs.as_mut(), Par::Seq, MemStack::new(&mut []));
		let err =
			(&rhs[(0, 0)] - &scalar(one(), zero())).abs1() + rhs[(1, 0)].abs1();
		core::assert!(err <= from_f64::<R>(4.0) * eps::<R>(), "{err:?}");
	}
}

#[test]
fn finite_quotients_at_range_limits() {
	pivot_range::<f32, f32>(|re, _| re);
	pivot_range::<f64, f64>(|re, _| re);
	pivot_range(c32::new);
	pivot_range(c64::new);
}

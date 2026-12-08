use super::*;
use dyn_stack::MemBuffer;

fn range<T: ComplexField>(scalar: impl Fn(T::Real, T::Real) -> T) {
	let min = min_positive::<T::Real>();
	let max = max_positive::<T::Real>();
	let half = from_f64::<T::Real>(0.5);
	let expected = scalar(one(), zero());
	for scale in [&min * &half, min, max * half] {
		let pivot = scalar(scale.copy(), scale);
		for swap in [false, true] {
			let mut diagonal =
				[if swap { zero() } else { pivot.copy() }, pivot.copy()];
			let mut lower = [pivot.copy()];
			let mut upper = [if swap { pivot.copy() } else { zero() }];
			let mut rhs = Mat::from_fn(2, 1, |i, _| {
				if i == 0 && swap { zero() } else { pivot.copy() }
			});
			let mut scratch = MemBuffer::new(solve_in_place_scratch::<T>(2, 1));
			solve_in_place(
				&mut lower,
				&mut diagonal,
				&mut upper,
				rhs.as_mut(),
				Par::Seq,
				MemStack::new(&mut scratch),
			)
			.unwrap();
			let error = (&rhs[(0, 0)] - &expected).abs1() + rhs[(1, 0)].abs1();
			core::assert!(
				error <= from_f64::<T::Real>(4.0) * eps::<T::Real>(),
				"{error:?}"
			);
		}
	}
}

#[test]
fn range_limits() {
	range::<f32>(|re, _| re);
	range::<f64>(|re, _| re);
	range(c32::new);
	range(c64::new);
}

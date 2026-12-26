//! The safe `ZipEq::new_unchecked` reads out of bounds when the shapes differ.

use faer::linalg::zip::{LastEq, ZipEq};
use faer::{Mat, unzip};

fn main() {
	// `small` is a 2 x 2 view inside a 4 x 4 allocation, so the stray reads stay in memory we own
	let storage = Mat::<f64>::from_fn(4, 4, |i, j| (10 * i + j) as f64);
	let big = Mat::<f64>::zeros(4, 4);
	let small = storage.get(..2, ..2);
	std::panic::set_hook(Box::new(|_| {}));
	let seen = std::panic::catch_unwind(|| {
		let mut seen = vec![];
		ZipEq::new_unchecked(
			big.as_ref(),
			LastEq(small, core::marker::PhantomData),
		)
		.for_each(|unzip!(_, s)| seen.push(*s));
		seen
	});
	println!("a 4 x 4 view zipped with the 2 x 2 view [0, 1; 10, 11]");
	println!("expected: a panic");
	println!("actual:   {:?}", seen.as_ref().map_err(|_| "panic"));
	let wrong = seen.is_ok();

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

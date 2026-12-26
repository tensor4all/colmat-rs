//! The complex modulus is 0 for a deep subnormal and inf near the largest value.

use faer::traits::math_utils::abs;
use faer::{c32, c64};

fn main() {
	let mut wrong = false;
	for z in [
		c64::new(3.0, 4.0),
		c64::new(0.0, f64::from_bits(16)),
		c64::new(f64::MAX, 0.0),
	] {
		let (expected, actual) = (z.re.hypot(z.im), abs(&z));
		println!(
			"c64 |{:e} + {:e}i|: expected {expected:e}  actual {actual:e}",
			z.re, z.im
		);
		wrong |= expected != actual;
	}
	for z in [
		c32::new(3.0, 4.0),
		c32::new(0.0, f32::from_bits(512)),
		c32::new(f32::MAX, 0.0),
	] {
		let (expected, actual) = (z.re.hypot(z.im), abs(&z));
		println!(
			"c32 |{:e} + {:e}i|: expected {expected:e}  actual {actual:e}",
			z.re, z.im
		);
		wrong |= expected != actual;
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

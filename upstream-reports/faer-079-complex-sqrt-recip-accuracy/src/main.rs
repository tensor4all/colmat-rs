//! The complex square root loses its small component; the reciprocal flushes to zero.

use faer::c64;
use faer::traits::math_utils::{recip, sqrt};

fn main() {
	let mut wrong = false;
	for (z, expected) in [
		(c64::new(3.0, 4.0), c64::new(2.0, 1.0)),
		(c64::new(1.0, 1e-8), c64::new(1.0, 5e-9)),
		(c64::new(-1.0, 1e-8), c64::new(5e-9, 1.0)),
	] {
		let actual = sqrt(&z);
		println!(
			"sqrt({:e} + {:e}i): expected {:e} + {:e}i  actual {:e} + {:e}i",
			z.re, z.im, expected.re, expected.im, actual.re, actual.im
		);
		wrong |= !((actual.re / expected.re - 1.0).abs() < 1e-14
			&& (actual.im / expected.im - 1.0).abs() < 1e-14);
	}
	let x = 1.2e308f64;
	let (expected, actual) = (1.0 / x, recip(&c64::new(x, 0.0)).re);
	println!("recip({x:e} + 0i): expected {expected:e}  actual {actual:e}");
	wrong |= !((actual / expected - 1.0).abs() < 1e-12);

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

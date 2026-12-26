//! The complex SIMD load forms an address outside the allocation for a short tail.
//!
//! The defect has no visible symptom in a normal build, so the program runs itself under Miri.

use faer_traits::ComplexField;
use num_complex::Complex;
use pulp::WithSimd;
use std::process::{Command, exit};

type C = Complex<f32>;

/// Loads one element through a mask that enables only that element.
struct Load(Box<C>);
impl WithSimd for Load {
	type Output = C;

	fn with_simd<S: pulp::Simd>(self, simd: S) -> C {
		let ctx = <C as ComplexField>::simd_ctx(simd);
		let mask = <C as ComplexField>::simd_mem_mask_between(&ctx, 0, 1);
		let ptr =
			&*self.0 as *const C as *const <C as ComplexField>::SimdVec<S>;
		let v = unsafe { <C as ComplexField>::simd_mask_load(&ctx, mask, ptr) };
		<C as ComplexField>::simd_reduce_sum(&ctx, v)
	}
}

fn main() {
	if cfg!(miri) {
		let x = Load(Box::new(C::new(1.0, 2.0))).with_simd(pulp::Scalar256b);
		assert_eq!(x, C::new(1.0, 2.0));
		return;
	}
	let out = Command::new("rustup")
		.args(["run", "nightly", "cargo", "miri", "run", "--locked"])
		.output();
	let (ok, log) = match out {
		Ok(o) => (
			o.status.success(),
			String::from_utf8_lossy(&o.stderr).into_owned(),
		),
		Err(e) => (false, e.to_string()),
	};
	let ub = log.lines().find(|l| l.contains("Undefined Behavior"));
	println!(
		"masked load of 1 complex element in a 256-bit vector, under Miri"
	);
	println!("expected: no undefined behaviour");
	match (ok, ub) {
		(true, _) => println!("actual:   no undefined behaviour\n\nPASS"),
		(false, Some(line)) => {
			println!("actual:   {}\n\nWRONG", line.trim());
			exit(1);
		},
		(false, None) => {
			println!("actual:   Miri did not run\n\n{log}");
			exit(2);
		},
	}
}

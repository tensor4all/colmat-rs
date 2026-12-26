//! LSMR returns inf or 0 with `Ok` for a well conditioned system at the ends of the range.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::IdentityPrecond;
use faer::matrix_free::lsmr::*;
use faer::{Mat, Par, mat};

fn main() {
	let mut wrong = false;
	for s in [1.0, 1e-300, 1e300f64] {
		let a = mat![[s, 0.0], [0.0, s]];
		let b = mat![[1.0], [1.0f64]];
		let p = IdentityPrecond { dim: 2 };
		let mut x = Mat::<f64>::zeros(2, 1);
		let mut mem = MemBuffer::new(lsmr_scratch(p, a.as_ref(), 1, Par::Seq));
		let r = lsmr(
			x.as_mut(),
			p,
			a.as_ref(),
			b.as_ref(),
			LsmrParams::default(),
			|_| {},
			Par::Seq,
			MemStack::new(&mut mem),
		);
		let (expected, actual) = (1.0 / s, x[(0, 0)]);
		println!(
			"A = {s:e} I: expected x0 = {expected:e}  actual {actual:e}, {}",
			if r.is_ok() { "Ok" } else { "Err" }
		);
		wrong |= !((actual / expected - 1.0).abs() < 1e-10);
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

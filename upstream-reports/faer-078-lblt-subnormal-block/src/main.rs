//! LBL^T returns inf or NaN for a nonsingular matrix with subnormal entries.

use faer::linalg::solvers::Solve;
use faer::{Mat, Side, mat};

fn main() {
	let mut wrong = false;
	let sub = f64::from_bits(1 << 34);
	for s in [2.0, sub] {
		for (name, a) in [
			("1x1 block", mat![[s]]),
			("2x2 block", mat![[0.0, s], [s, 0.0]]),
		] {
			// A X = A has the exact solution X = I
			let x = a.lblt(Side::Lower).solve(&a);
			let err =
				(&x - Mat::<f64>::identity(a.nrows(), a.nrows())).norm_l2();
			println!(
				"{name}, s = {s:e}: |X - I| expected 0  actual {err:e}, X[0, 0] = {}",
				x[(0, 0)]
			);
			wrong |= !(err < 1e-13);
		}
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

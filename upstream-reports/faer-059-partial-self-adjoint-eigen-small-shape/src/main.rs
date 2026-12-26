//! `partial_self_adjoint_eigen` panics for every small matrix.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::eigen::*;
use faer::{Col, Mat, Par};

fn main() {
	let mut wrong = false;
	for n in [4usize, 64, 65] {
		let a = Mat::<f64>::from_fn(n, n, |i, j| {
			if i == j { (i + 1) as f64 } else { 0.0 }
		});
		let v0 = Col::<f64>::from_fn(n, |_| 1.0 / (n as f64).sqrt());
		let result =
			std::panic::catch_unwind(|| {
				let mut u = Mat::<f64>::zeros(n, 1);
				let mut s = [0.0];
				let params = PartialEigenParams::default();
				let mut mem = MemBuffer::new(
					partial_self_adjoint_eigen_scratch(&a, 1, Par::Seq, params),
				);
				let info = partial_self_adjoint_eigen(
					u.as_mut(),
					&mut s,
					&a,
					v0.as_ref(),
					1e-10,
					Par::Seq,
					MemStack::new(&mut mem),
					params,
				);
				(info.n_converged_eigen, s[0])
			});
		println!(
			"n = {n}: expected no panic  actual {:?}",
			result.as_ref().map_err(|_| "PANIC")
		);
		wrong |= result.is_err();
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

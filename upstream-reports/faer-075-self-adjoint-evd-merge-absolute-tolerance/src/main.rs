//! The divide and conquer self-adjoint EVD is wrong for a matrix with small entries.

use faer::{Mat, Side};

fn main() {
	let n = 200;
	let exact = |i: usize| -1.0 + 2.0 * i as f64 / (n - 1) as f64;
	// fixed plane rotations applied to a known diagonal
	let mut q = Mat::<f64>::identity(n, n);
	for i in 1..n {
		for j in 0..n {
			let (x, y) = (q[(i - 1, j)], q[(i, j)]);
			q[(i - 1, j)] = 0.6 * x - 0.8 * y;
			q[(i, j)] = 0.8 * x + 0.6 * y;
		}
	}
	let d =
		Mat::<f64>::from_fn(n, n, |i, j| if i == j { exact(i) } else { 0.0 });
	let unit = &q * &d * q.transpose();
	let mut wrong = false;
	for s in [1.0, 1e-10, 1e-16, 1e-20, 1e-100f64] {
		let a = Mat::from_fn(n, n, |i, j| s * unit[(i, j)]);
		let evd = a.self_adjoint_eigen(Side::Lower).unwrap();
		let err = (0..n)
			.map(|i| (evd.S()[i] / s - exact(i)).abs())
			.fold(0.0, f64::max);
		println!(
			"|A| = {s:e}: relative eigenvalue error expected < 1e-12  actual {err:.3e}"
		);
		wrong |= !(err < 1e-12);
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

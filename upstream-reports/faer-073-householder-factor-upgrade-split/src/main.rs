//! `upgrade_householder_factor` splits a multiple-block factor inside a block.

use faer::linalg::householder::upgrade_householder_factor;
use faer::{Mat, Par};

fn main() {
	let (n, b) = (9usize, 2usize);
	let v = Mat::<f64>::from_fn(n, n, |i, j| {
		if i == j {
			1.0
		} else if i > j {
			0.1
		} else {
			0.0
		}
	});
	let mut t = Mat::<f64>::zeros(n, n);
	for j in 0..n {
		t[(j, j)] = (1.0 + 0.01 * (n - j - 1) as f64) / 2.0;
	}
	upgrade_householder_factor(t.as_mut(), v.as_ref(), b, 1, Par::Seq);
	let mut wrong = false;
	for j in 0..n {
		for i in 0..j {
			// within a target block T[i, j] = (V^H V)[i, j]; other entries stay untouched
			let expected = if i / b == j / b {
				0.1 + 0.01 * (n - j - 1) as f64
			} else {
				0.0
			};
			if (t[(i, j)] - expected).abs() > 1e-12 {
				println!(
					"T[{i}, {j}]: expected {expected:.2}  actual {:.2}",
					t[(i, j)]
				);
				wrong = true;
			}
		}
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

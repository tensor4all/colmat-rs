//! Pivoted Cholesky never returns when `block_size` is zero.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt_pivoting::factor::*;
use faer::{Mat, Par, Spec};
use std::time::Duration;

fn main() {
	let (tx, rx) = std::sync::mpsc::channel();
	std::thread::spawn(move || {
		let result = std::panic::catch_unwind(|| {
			let mut params: Spec<PivLltParams, f64> = Default::default();
			params.config.block_size = 0;
			let mut a = Mat::<f64>::identity(1, 1);
			let (mut p, mut pi) = ([0usize], [0usize]);
			let mut mem = MemBuffer::new(
				cholesky_in_place_scratch::<usize, f64>(1, Par::Seq, params),
			);
			cholesky_in_place(
				a.as_mut(),
				&mut p,
				&mut pi,
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			)
			.is_ok()
		});
		let _ = tx.send(result.is_ok());
	});
	println!("A = [1], block_size = 0");
	println!("expected: the call returns or rejects the parameter");
	let wrong = match rx.recv_timeout(Duration::from_secs(10)) {
		Ok(returned) => {
			println!(
				"actual:   {}",
				if returned {
					"returned"
				} else {
					"rejected with a panic"
				}
			);
			false
		},
		Err(_) => {
			println!("actual:   still running after 10 s");
			true
		},
	};

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

//! LSMR reports a zero residual when the initial guess already converges.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::lsmr::*;
use faer::matrix_free::{IdentityPrecond, InitialGuessStatus};
use faer::{Mat, Par, mat};

fn main() {
	let a = Mat::<f64>::identity(2, 2);
	let b = mat![[1.0], [1.0f64]];
	let p = IdentityPrecond { dim: 2 };
	// x = 0.5 leaves the normal residual A^H (b - A x) = [0.5, 0.5], below 0.9 * |A^H b|
	let mut x = Mat::<f64>::full(2, 1, 0.5);
	let expected = (a.adjoint() * (&b - &a * &x)).norm_l2();
	let mut mem = MemBuffer::new(lsmr_scratch(p, a.as_ref(), 1, Par::Seq));
	let params = LsmrParams {
		initial_guess: InitialGuessStatus::MaybeNonZero,
		rel_tolerance: 0.9,
		max_iters: 0,
		..Default::default()
	};
	let info = lsmr(
		x.as_mut(),
		p,
		a.as_ref(),
		b.as_ref(),
		params,
		|_| {},
		Par::Seq,
		MemStack::new(&mut mem),
	)
	.unwrap();
	println!(
		"iterations {}, x unchanged: {}",
		info.iter_count,
		x[(0, 0)] == 0.5
	);
	println!(
		"abs_residual: expected {expected:.6}  actual {:.6}",
		info.abs_residual
	);
	println!(
		"rel_residual: expected {:.6}  actual {:.6}",
		expected / 2f64.sqrt(),
		info.rel_residual
	);
	let wrong = (info.abs_residual - expected).abs() > 1e-12;

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

//! Conjugate gradient blames the operator when the preconditioner is indefinite.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::conjugate_gradient::*;
use faer::{Mat, Par, mat};

fn main() {
	let a = mat![[1.0, 0.0], [0.0, 2.0f64]];
	let m = mat![[-1.0, 0.0], [0.0, -1.0f64]];
	let b = mat![[1.0], [1.0f64]];
	let mut x = Mat::<f64>::zeros(2, 1);
	let mut mem = MemBuffer::new(conjugate_gradient_scratch(
		m.as_ref(),
		a.as_ref(),
		1,
		Par::Seq,
	));
	let r = conjugate_gradient(
		x.as_mut(),
		m.as_ref(),
		a.as_ref(),
		b.as_ref(),
		CgParams::default(),
		|_| {},
		Par::Seq,
		MemStack::new(&mut mem),
	);
	println!("A = diag(1, 2), preconditioner M = -I");
	println!("expected: Err(NonPositiveDefinitePreconditioner)");
	println!("actual:   {r:?}");
	let wrong = !matches!(r, Err(CgError::NonPositiveDefinitePreconditioner));

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

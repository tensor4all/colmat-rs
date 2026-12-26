//! `bicgstab` divides by zero at a breakdown and returns a NaN iterate.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::IdentityPrecond;
use faer::matrix_free::bicgstab::*;
use faer::{Mat, Par, mat};

fn main() {
	// after one step the shadow residual is orthogonal to r, so the next pivot is zero
	let a = mat![[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0f64]];
	let b = mat![[1.0], [0.0], [0.0f64]];
	let p = IdentityPrecond { dim: 3 };
	let mut x = Mat::<f64>::zeros(3, 1);
	let mut mem =
		MemBuffer::new(bicgstab_scratch(p, p, a.as_ref(), 1, Par::Seq));
	let params = BicgParams {
		max_iters: 10,
		..Default::default()
	};
	let r = bicgstab(
		x.as_mut(),
		p,
		p,
		a.as_ref(),
		b.as_ref(),
		params,
		|_| {},
		Par::Seq,
		MemStack::new(&mut mem),
	);
	println!("result:   {r:?}");
	println!("expected: a finite iterate");
	println!(
		"actual:   x = [{}, {}, {}]",
		x[(0, 0)],
		x[(1, 0)],
		x[(2, 0)]
	);
	let wrong = !x.norm_l2().is_finite();

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

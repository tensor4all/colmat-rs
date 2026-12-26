//! `bicgstab` and `conjugate_gradient` report the initial residual in
//! `NoConvergence`, not the residual of the iterate they return.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::bicgstab::*;
use faer::matrix_free::conjugate_gradient::*;
use faer::matrix_free::{IdentityPrecond, InitialGuessStatus};
use faer::{Mat, Par, mat};

fn main() {
	let a = mat![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0f64]];
	let b = mat![[1.0], [1.0], [1.0f64]];
	let p = IdentityPrecond { dim: 3 };
	let mut wrong = false;

	let mut x = Mat::<f64>::zeros(3, 1);
	let mut mem =
		MemBuffer::new(bicgstab_scratch(p, p, a.as_ref(), 1, Par::Seq));
	let params = BicgParams {
		max_iters: 1,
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
	let Err(BicgError::NoConvergence { abs_residual, .. }) = r else {
		panic!("one step must not converge")
	};
	let truth = (&b - &a * &x).norm_l2();
	println!(
		"bicgstab            expected {truth:.6}  actual {abs_residual:.6}"
	);
	wrong |= (abs_residual - truth).abs() > 1e-12;

	let mut x = Mat::<f64>::zeros(3, 1);
	let mut mem =
		MemBuffer::new(conjugate_gradient_scratch(p, a.as_ref(), 1, Par::Seq));
	let params = CgParams {
		max_iters: 1,
		..Default::default()
	};
	let r = conjugate_gradient(
		x.as_mut(),
		p,
		a.as_ref(),
		b.as_ref(),
		params,
		|_| {},
		Par::Seq,
		MemStack::new(&mut mem),
	);
	let Err(CgError::NoConvergence { abs_residual, .. }) = r else {
		panic!("one step must not converge")
	};
	let truth = (&b - &a * &x).norm_l2();
	println!(
		"conjugate_gradient  expected {truth:.6}  actual {abs_residual:.6}"
	);
	wrong |= (abs_residual - truth).abs() > 1e-12;

	// a zero initial guess is implicit; without an iteration the caller's buffer comes back
	let mut x = Mat::<f64>::full(3, 1, 7.0);
	let mut mem =
		MemBuffer::new(bicgstab_scratch(p, p, a.as_ref(), 1, Par::Seq));
	let params = BicgParams {
		max_iters: 0,
		initial_guess: InitialGuessStatus::Zero,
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
	assert!(r.is_err());
	println!(
		"bicgstab, zero guess, max_iters = 0: expected x[0] = 0  actual {}",
		x[(0, 0)]
	);
	wrong |= x[(0, 0)] != 0.0;

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

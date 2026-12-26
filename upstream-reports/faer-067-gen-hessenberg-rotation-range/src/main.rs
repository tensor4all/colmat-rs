//! The generalized Hessenberg reduction returns NaN for finite entries at the ends of the range.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::gevd::gen_hessenberg::*;
use faer::{Mat, Par};

fn main() {
	let mut wrong = false;
	for (f, g) in [
		(-3.0, 4.0),
		(1e-200, 1e-200),
		(1e-320, 1.0),
		(1e300, 1e300f64),
	] {
		let mut a = Mat::<f64>::identity(3, 3);
		a[(1, 0)] = f;
		a[(2, 0)] = g;
		let mut b = Mat::<f64>::identity(3, 3);
		let mut q = Mat::<f64>::identity(3, 3);
		let mut z = Mat::<f64>::identity(3, 3);
		let params: GeneralizedHessenbergParams = faer::auto!(f64);
		let mut mem =
			MemBuffer::new(generalized_hessenberg_scratch::<f64>(3, params));
		generalized_hessenberg(
			a.as_mut(),
			b.as_mut(),
			Some(q.as_mut()),
			Some(z.as_mut()),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		);
		let expected = f.hypot(g);
		let actual = a[(1, 0)].abs();
		let orth = (q.transpose() * &q - Mat::<f64>::identity(3, 3)).norm_max();
		println!(
			"a[1..3, 0] = [{f:e}, {g:e}]: |h10| expected {expected:e}  actual {actual:e}, |Q^T Q - I| = {orth:e}"
		);
		wrong |= !((actual / expected - 1.0).abs() < 1e-3) || !(orth < 1e-13);
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

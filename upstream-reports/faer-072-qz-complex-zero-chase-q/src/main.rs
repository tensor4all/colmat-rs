//! The complex QZ rotates rows of Q instead of columns when it chases a zero down B.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::gevd::{
	ComputeEigenvectors, GeneralizedSchurParams, qz_cplx,
};
use faer::{Col, Mat, Par, c64};

fn main() {
	let n = 3;
	let mut wrong = false;
	for singular in [false, true] {
		let a = Mat::<c64>::from_fn(n, n, |i, j| {
			if i > j + 1 {
				c64::new(0.0, 0.0)
			} else {
				c64::new(1.0 + (2 * i + j) as f64, 0.5 * j as f64 - i as f64)
			}
		});
		let mut b = Mat::<c64>::from_fn(n, n, |i, j| {
			if i > j {
				c64::new(0.0, 0.0)
			} else {
				c64::new(2.0 + (i * j) as f64, 0.25 * (i + j) as f64)
			}
		});
		if singular {
			// an exact infinite eigenvalue at the top of B
			b[(0, 0)] = c64::new(0.0, 0.0);
		}
		let (mut s, mut t) = (a.clone(), b.clone());
		let mut q = Mat::<c64>::identity(n, n);
		let mut z = Mat::<c64>::identity(n, n);
		let (mut al, mut be) = (Col::<c64>::zeros(n), Col::<c64>::zeros(n));
		let params: GeneralizedSchurParams = faer::auto!(c64);
		let req = qz_cplx::hessenberg_to_qz_scratch::<c64>(n, Par::Seq, params);
		let mut mem = MemBuffer::new(StackReq::all_of(&[
			req,
			StackReq::new::<u8>(1 << 16),
		]));
		qz_cplx::hessenberg_to_qz(
			s.as_mut(),
			t.as_mut(),
			Some(q.as_mut()),
			Some(z.as_mut()),
			al.as_mut(),
			be.as_mut(),
			ComputeEigenvectors::Yes,
			Par::Seq,
			params,
			MemStack::new(&mut mem),
		);
		let ra = (&q * &s * z.adjoint() - &a).norm_max() / a.norm_max();
		let rb = (&q * &t * z.adjoint() - &b).norm_max() / b.norm_max();
		println!(
			"b[0, 0] = {}: |Q S Z^H - A| / |A| expected < 1e-13  actual {ra:.3e}; same for B: {rb:.3e}",
			b[(0, 0)].re
		);
		wrong |= !(ra < 1e-13 && rb < 1e-13);
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

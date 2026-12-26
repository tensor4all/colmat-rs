//! The QZ workspace query is too small for the multishift sweep with two shifts.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::gevd::{
	ComputeEigenvectors, GeneralizedSchurParams, qz_cplx,
};
use faer::{Col, Mat, Par, c64};

fn sample(i: usize, j: usize) -> f64 {
	let mut x =
		(i as u64 + 7).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64 + 19);
	x ^= x >> 30;
	x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
	x ^= x >> 27;
	(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// A Hessenberg, B upper triangular with 2 on the diagonal (nonsingular).
fn pencil(n: usize) -> (Mat<f64>, Mat<f64>) {
	let a = Mat::from_fn(n, n, |i, j| {
		if i == j {
			1.0 + i as f64 / n as f64
		} else if i == j + 1 {
			0.2
		} else if i < j {
			0.02 * sample(i, j)
		} else {
			0.0
		}
	});
	let b = Mat::from_fn(n, n, |i, j| {
		if i == j {
			2.0
		} else if i < j {
			0.01 * sample(j, i)
		} else {
			0.0
		}
	});
	(a, b)
}

extern "C" fn two_shifts(_: usize, _: usize) -> usize {
	2
}

fn run(n: usize, threshold: usize, slack: usize) {
	let (a, b) = pencil(n);
	let mut s = Mat::<c64>::from_fn(n, n, |i, j| {
		c64::new(
			a[(i, j)],
			if i <= j { 0.01 * sample(i + 3, j) } else { 0.0 },
		)
	});
	let mut t = Mat::<c64>::from_fn(n, n, |i, j| c64::new(b[(i, j)], 0.0));
	let mut q = Mat::<c64>::identity(n, n);
	let mut z = Mat::<c64>::identity(n, n);
	let (mut al, mut be) = (Col::<c64>::zeros(n), Col::<c64>::zeros(n));
	let mut params: GeneralizedSchurParams = faer::auto!(c64);
	params.blocking_threshold = threshold;
	params.recommended_shift_count = two_shifts;
	let req = qz_cplx::hessenberg_to_qz_scratch::<c64>(n, Par::Seq, params);
	let mut mem =
		MemBuffer::new(StackReq::all_of(&[req, StackReq::new::<u8>(slack)]));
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
}

fn main() {
	let mut wrong = false;
	for (n, slack) in [(15usize, 1usize << 16), (15, 0)] {
		let ok = std::panic::catch_unwind(|| run(n, 15, slack)).is_ok();
		println!(
			"n = {n}, queried workspace + {slack} bytes: expected no panic  actual {}",
			if ok { "ok" } else { "PANIC" }
		);
		wrong |= !ok;
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

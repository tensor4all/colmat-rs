//! The blocked QZ clamps a whole-block deflation window, stalls and loses accuracy.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::gevd::{
	ComputeEigenvectors, GeneralizedSchurParams, qz_real,
};
use faer::{Col, Mat, Par};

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

/// Runs the public real QZ on the exact queried workspace plus `slack` bytes.
fn run(
	n: usize,
	params: GeneralizedSchurParams,
	slack: usize,
) -> [Mat<f64>; 4] {
	let (mut s, mut t) = pencil(n);
	let mut q = Mat::<f64>::identity(n, n);
	let mut z = Mat::<f64>::identity(n, n);
	let (mut ar, mut ai, mut be) = (
		Col::<f64>::zeros(n),
		Col::<f64>::zeros(n),
		Col::<f64>::zeros(n),
	);
	let req = qz_real::hessenberg_to_qz_scratch::<f64>(n, Par::Seq, params);
	let mut mem =
		MemBuffer::new(StackReq::all_of(&[req, StackReq::new::<u8>(slack)]));
	qz_real::hessenberg_to_qz(
		s.as_mut(),
		t.as_mut(),
		Some(q.as_mut()),
		Some(z.as_mut()),
		ar.as_mut(),
		ai.as_mut(),
		be.as_mut(),
		ComputeEigenvectors::Yes,
		Par::Seq,
		params,
		MemStack::new(&mut mem),
	);
	[s, t, q, z]
}

fn main() {
	let mut wrong = false;
	for (n, threshold) in [(18usize, 1000usize), (18, 15)] {
		let mut params: GeneralizedSchurParams = faer::auto!(f64);
		params.blocking_threshold = threshold;
		// ample workspace, so only the accuracy is measured
		let [s, t, q, z] = run(n, params, 1 << 22);
		let (a, b) = pencil(n);
		let scale = n as f64 * f64::EPSILON;
		let ra = (&q * &s * z.transpose() - &a)
			.norm_l2()
			.max((&q * &t * z.transpose() - &b).norm_l2())
			/ a.norm_l2().max(b.norm_l2())
			/ scale;
		let ro =
			(q.transpose() * &q - Mat::<f64>::identity(n, n)).norm_l2() / scale;
		println!(
			"n = {n}, blocking_threshold = {threshold}: backward error {ra:.2} n eps, |Q^T Q - I| {ro:.2} n eps (expected < 10)"
		);
		wrong |= !(ra < 10.0 && ro < 10.0);
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

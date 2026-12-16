//! The benchmark-only instruction-set knob of the packed x86_64 products
//! (feature `bench-internals`, tensor4all/colmat-rs#253 E5): forcing the AVX2
//! kernels makes every packed product dispatch to them (the counters say so),
//! the product stays correct, and releasing the knob restores the detected
//! instruction set. One test function: the knob is process-wide.
#![cfg(all(feature = "bench-internals", target_arch = "x86_64"))]

use colmat::bench_internals::{
	set_x86_gemm_force_avx2, x86_gemm_dispatch_counts,
};
use colmat::{Accum, Mat, Par};

fn product(a: &Mat<f64>, b: &Mat<f64>) -> (Mat<f64>, (usize, usize)) {
	let mut c = Mat::<f64>::zeros(a.nrows(), b.ncols());
	let (x0, y0) = x86_gemm_dispatch_counts();
	colmat::linalg::matmul::matmul(
		c.as_mut(),
		Accum::Replace,
		a.as_ref(),
		b.as_ref(),
		1.0,
		Par::Seq,
	);
	let (x1, y1) = x86_gemm_dispatch_counts();
	(c, (x1 - x0, y1 - y0))
}

#[test]
fn forcing_avx2_dispatches_to_avx2() {
	let avx2 =
		is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
	let avx512 = is_x86_feature_detected!("avx512f");
	if !avx2 {
		assert!(!set_x86_gemm_force_avx2(true));
		return;
	}
	// 1-based integer entries: every product below is exact in f64
	let (m, k, n) = (131usize, 67usize, 97usize);
	let a =
		Mat::<f64>::from_fn(m, k, |i, j| ((i * 3 + j * 5) % 7) as f64 - 3.0);
	let b = Mat::<f64>::from_fn(k, n, |i, j| ((i * 11 + j) % 5) as f64 - 2.0);
	let exact = Mat::<f64>::from_fn(m, n, |i, j| {
		(0..k).map(|p| a[(i, p)] * b[(p, j)]).sum()
	});

	assert!(set_x86_gemm_force_avx2(false));
	let (c, (x, y)) = product(&a, &b);
	assert!(c == exact);
	assert!(
		if avx512 {
			x > 0 && y == 0
		} else {
			x == 0 && y > 0
		},
		"{x} {y}"
	);

	assert!(set_x86_gemm_force_avx2(true));
	let (c, (x, y)) = product(&a, &b);
	assert!(c == exact);
	assert!(x == 0 && y > 0, "{x} {y}");

	assert!(set_x86_gemm_force_avx2(false));
	let (_, (x, y)) = product(&a, &b);
	assert!(
		if avx512 {
			x > 0 && y == 0
		} else {
			x == 0 && y > 0
		},
		"{x} {y}"
	);
}

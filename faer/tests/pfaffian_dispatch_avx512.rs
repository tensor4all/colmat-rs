//! Keep this binary single-test: GEMM dispatch counters and the ISA override
//! are process-global.
#![cfg(all(target_arch = "x86_64", feature = "bench-internals"))]

use colmat::bench_internals::{
	set_x86_gemm_force_avx2, x86_gemm_dispatch_counts,
};
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::pfaffian::{pfaffian, pfaffian_scratch};
use colmat::{Mat, Par, c64};
use colmat_traits::{ComplexField, ext::*};

#[test]
fn trailing_update_dispatches_to_detected_and_forced_gemm() {
	assert!(
		is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
		"requires AVX2/FMA"
	);
	let expected = if is_x86_feature_detected!("avx512f") {
		(4, 0)
	} else {
		(0, 4)
	};

	fn check<T: ComplexField<Real = f64>>(
		entry: impl Fn(f64, f64) -> T,
		expected: (usize, usize),
	) {
		let a = Mat::from_fn(64, 64, |i, j| {
			let (p, q) = (i.min(j), i.max(j));
			let re = if p % 2 == 0 && q == p + 1 { 1.0 } else { 0.0 };
			let x = entry(
				re + ((p + 3 * q) % 19) as f64 * 0.001,
				((5 * p + q) % 23) as f64 * 0.001,
			);
			if i == j {
				entry(0.0, 0.0)
			} else if i < j {
				x
			} else {
				-x
			}
		});
		let mut memory = MemBuffer::new(pfaffian_scratch::<T>(64));
		let mut compute =
			|| pfaffian(a.as_ref(), Par::Seq, MemStack::new(&mut memory));
		let (x0, y0) = x86_gemm_dispatch_counts();
		let detected = compute().unwrap();
		let (x1, y1) = x86_gemm_dispatch_counts();
		// One 24x24 tile and one 16x24 edge tile at n = 64: two matmul
		// calls per tile, four dispatches total.
		assert_eq!((x1 - x0, y1 - y0), expected);

		assert!(set_x86_gemm_force_avx2(true));
		let forced = compute();
		assert!(set_x86_gemm_force_avx2(false));
		let forced = forced.unwrap();
		let (x2, y2) = x86_gemm_dispatch_counts();
		assert_eq!((x2 - x1, y2 - y1), (0, 4));
		assert!(detected.is_finite() && forced.is_finite());
		assert!(
			(&detected - &forced).abs()
				<= 2e-11 * (detected.abs() + forced.abs()),
			"detected={detected:?}, forced={forced:?}"
		);
	}

	check(|re, _| re, expected);
	check(c64::new, expected);
}

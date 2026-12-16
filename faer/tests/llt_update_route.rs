//! The benchmark-only LLT trailing-update route (feature `bench-internals`,
//! tensor4all/colmat-rs#281): forcing the packed 8x6 SYRK or the generic
//! product changes which one runs (the counters say so), the factor stays
//! accurate and leaves the strict upper triangle untouched on either route,
//! and on a CPU the kernel's gate admits, the forced packed route gives the
//! production factor bit for bit. One test function, because the route is
//! process-wide state. The counters exist only on x86_64.
#![cfg(all(feature = "bench-internals", target_arch = "x86_64"))]

use colmat::bench_internals::{
	LltUpdateRoute, llt_packed_admitted_by_production, llt_trailing_update,
	llt_update_counts, set_llt_update_route,
};
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::{
	LltParams, cholesky_in_place, cholesky_in_place_scratch,
};
use colmat::{Mat, Par, Spec};

const SENTINEL: u64 = 0x7FF8_DEAD_BEEF_0003;

/// `A = M M^T / n + I` with a fixed integer pattern for `M`; the strict upper
/// triangle holds a NaN sentinel the factorization must not read or write.
fn spd(n: usize) -> Mat<f64> {
	let m = Mat::<f64>::from_fn(n, n, |i, j| {
		((i * 7 + j * 13) % 17) as f64 / 17.0 - 0.5
	});
	let a = &m * m.transpose();
	Mat::from_fn(n, n, |i, j| {
		if i < j {
			f64::from_bits(SENTINEL)
		} else {
			a[(i, j)] / n as f64 + if i == j { 1.0 } else { 0.0 }
		}
	})
}

/// Factors `A` (block size `bs`, leaves 32) and returns the factor and the
/// counter deltas of the call.
fn factor(a: &Mat<f64>, bs: usize) -> (Mat<f64>, usize, usize) {
	let n = a.nrows();
	let mut params = Spec::<LltParams, f64>::default();
	params.block_size = bs;
	params.recursion_threshold = 32;
	let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
		n,
		Par::Seq.shape(),
		params,
	));
	let mut l = a.clone();
	let before = llt_update_counts();
	cholesky_in_place(
		l.as_mut(),
		Default::default(),
		Par::Seq,
		MemStack::new(&mut mem),
		params,
	)
	.unwrap();
	let after = llt_update_counts();
	(
		l,
		after.packed_blocks - before.packed_blocks,
		after.generic_updates - before.generic_updates,
	)
}

fn residual(a: &Mat<f64>, l: &Mat<f64>) -> f64 {
	let n = a.nrows();
	let low =
		Mat::<f64>::from_fn(n, n, |i, j| if i >= j { l[(i, j)] } else { 0.0 });
	let llt = &low * low.transpose();
	let (mut num, mut den) = (0.0f64, 0.0f64);
	for j in 0..n {
		for i in j..n {
			num += (a[(i, j)] - llt[(i, j)]).powi(2);
			den += a[(i, j)].powi(2);
		}
	}
	(num / den).sqrt()
}

fn upper_untouched(l: &Mat<f64>) -> bool {
	let n = l.nrows();
	(0..n).all(|j| (0..j).all(|i| l[(i, j)].to_bits() == SENTINEL))
}

#[test]
fn forced_routes_run_what_they_say() {
	let packed_here = set_llt_update_route(LltUpdateRoute::Packed);
	assert!(set_llt_update_route(LltUpdateRoute::Production));
	let admitted = llt_packed_admitted_by_production();
	assert!(!admitted || packed_here);

	// a 200 x 64 update alone: one packed block on `Par::Seq`, or the generic product
	let l = Mat::<f64>::from_fn(200, 64, |i, j| ((i * 3 + j) % 7) as f64 / 7.0);
	let c0 = Mat::<f64>::from_fn(200, 200, |i, j| {
		if i >= j {
			1.0
		} else {
			f64::from_bits(SENTINEL)
		}
	});
	let mut updates = Vec::new();
	for route in [LltUpdateRoute::Generic, LltUpdateRoute::Packed] {
		if !set_llt_update_route(route) {
			continue;
		}
		let mut c = c0.clone();
		let blocks = llt_trailing_update(l.as_ref(), c.as_mut(), Par::Seq);
		assert!(
			blocks == usize::from(route == LltUpdateRoute::Packed),
			"{route:?}"
		);
		assert!(upper_untouched(&c), "{route:?}");
		updates.push(c);
	}
	if let [generic, packed] = &updates[..] {
		for j in 0..200 {
			for i in j..200 {
				let d = (generic[(i, j)] - packed[(i, j)]).abs();
				assert!(d <= 1e-13, "({i}, {j}): {d:e}");
			}
		}
	}

	// whole factorizations: n = 300 has trailing updates above and below the 128-row floor,
	// and partial 8-row tiles
	for bs in [32usize, 64] {
		let a = spd(300);
		assert!(set_llt_update_route(LltUpdateRoute::Generic));
		let (lg, packed_g, generic_g) = factor(&a, bs);
		assert!(packed_g == 0 && generic_g > 0, "bs={bs}");
		assert!(residual(&a, &lg) < 1e-15, "bs={bs}");
		assert!(upper_untouched(&lg), "bs={bs}");

		assert!(set_llt_update_route(LltUpdateRoute::Production));
		let (lp, packed_p, generic_p) = factor(&a, bs);
		assert!(packed_p + generic_p == generic_g, "bs={bs}");
		assert!((packed_p > 0) == admitted, "bs={bs}");
		if !admitted {
			assert!(
				lp.col_iter().zip(lg.col_iter()).all(|(x, y)| x
					.iter()
					.zip(y.iter())
					.all(|(x, y)| x.to_bits() == y.to_bits())),
				"production is the generic route here: bs={bs}"
			);
		}

		if set_llt_update_route(LltUpdateRoute::Packed) {
			let (lk, packed_k, generic_k) = factor(&a, bs);
			// the number of updates does not depend on the route; on `Par::Seq` every
			// routed update is one block
			assert!(
				packed_k > 0 && packed_k + generic_k == generic_g,
				"bs={bs}"
			);
			assert!(residual(&a, &lk) < 1e-15, "bs={bs}");
			assert!(upper_untouched(&lk), "bs={bs}");
			if admitted {
				assert!(
					lk.col_iter().zip(lp.col_iter()).all(|(x, y)| x
						.iter()
						.zip(y.iter())
						.all(|(x, y)| x.to_bits() == y.to_bits())),
					"forced packed differs from production: bs={bs}"
				);
			}
		}
	}
	assert!(set_llt_update_route(LltUpdateRoute::Production));
}

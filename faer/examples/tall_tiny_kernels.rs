//! `nano_gemm::planless` against the general kernel on the same tall, tiny-`k,n` operands
//! (tensor4all/colmat-rs#438, the aarch64 half). Temporary measurement harness.
//!
//! The two kernels are called directly, with the arguments `matmul_imp` gives them, because
//! `matmul` itself now sends these shapes to its `tall_tiny` kernels. On an aarch64 host with FCMA
//! the general route is `gemm::gemm` for f64 and c64 (`split_complex::gemm` forwards to it), and
//! the harness refuses to run elsewhere.
//!
//! Grid: `k, n` in 2..=4, 11 heights, f64 and c64, one thread, `alpha = 1`, destination
//! overwritten. A block is one `(pass, dtype, k, n)`. The 1-minute load average is read before
//! every block and must be below 4 (owner decision of 2026-12-27 for this measurement; the earlier
//! rule was below 2): the harness waits for it, and exits with status 3 when the
//! wait budget is used up. Each cell is the best of 7 timed loops per kernel, the kernels taking
//! turns loop by loop.
//!
//! ```sh
//! cargo run --release -p colmat --example tall_tiny_kernels -- [wait budget in s, default 600]
//! ```

use colmat::prelude::*;
use colmat::traits::ComplexField;
use std::hint::black_box;
use std::time::{Duration, Instant};

const HEIGHTS: [usize; 11] =
	[64, 128, 256, 512, 682, 683, 1024, 1025, 1638, 2048, 4096];
const LOOPS: usize = 7;
const LOOP_SECONDS: f64 = 0.01;
const MAX_LOAD: f64 = 4.0;

trait Elem: ComplexField + Copy + 'static {
	const NAME: &'static str;
	fn from_seed(i: usize) -> Self;
	fn dist(a: Self, b: Self) -> f64;
	/// # Safety
	/// `dst`, `lhs`, `rhs` are valid `m x n`, `m x k`, `k x n` views with unit row stride.
	unsafe fn nano(
		mnk: (usize, usize, usize),
		dst: (*mut Self, isize),
		lhs: (*const Self, isize),
		rhs: (*const Self, isize),
	);
}

fn seed(i: usize) -> f64 {
	// a cheap deterministic value in [0.5, 1.5): non-zero, no cancellation
	let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11;
	(x as f64) / ((1u64 << 53) as f64) + 0.5
}

macro_rules! elem {
	($t:ty, $name:literal, $nano:ident, $seed:expr, $dist:expr) => {
		impl Elem for $t {
			const NAME: &'static str = $name;

			fn from_seed(i: usize) -> Self {
				$seed(i)
			}

			fn dist(a: Self, b: Self) -> f64 {
				$dist(a - b)
			}

			#[inline(always)]
			unsafe fn nano(
				(m, n, k): (usize, usize, usize),
				dst: (*mut Self, isize),
				lhs: (*const Self, isize),
				rhs: (*const Self, isize),
			) {
				nano_gemm::planless::$nano(
					m,
					n,
					k,
					dst.0,
					1,
					dst.1,
					lhs.0,
					1,
					lhs.1,
					rhs.0,
					1,
					rhs.1,
					Self::zero_impl(),
					Self::one_impl(),
					false,
					false,
				);
			}
		}
	};
}
elem!(f64, "f64", execute_f64, seed, f64::abs);
elem!(
	c64,
	"c64",
	execute_c64,
	|i| c64::new(seed(2 * i), seed(2 * i + 1)),
	|z: c64| z.norm()
);

/// # Safety
/// as for [`Elem::nano`]
#[inline(always)]
unsafe fn general<T: Elem>(
	(m, n, k): (usize, usize, usize),
	dst: (*mut T, isize),
	lhs: (*const T, isize),
	rhs: (*const T, isize),
) {
	gemm::gemm(
		m,
		n,
		k,
		dst.0,
		dst.1,
		1,
		false,
		lhs.0,
		lhs.1,
		1,
		rhs.0,
		rhs.1,
		1,
		T::zero_impl(),
		T::one_impl(),
		false,
		false,
		false,
		gemm::Parallelism::None,
	);
}

extern "C" {
	fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

fn load() -> [f64; 3] {
	let mut l = [f64::NAN; 3];
	// SAFETY: three slots for three samples.
	let got = unsafe { getloadavg(l.as_mut_ptr(), 3) };
	assert!(got == 3, "getloadavg failed");
	l
}

/// Waits until the 1-minute load is below [`MAX_LOAD`]; exits with status 3 past the deadline.
fn quiet(deadline: Instant) -> [f64; 3] {
	loop {
		let l = load();
		if l[0] < MAX_LOAD {
			return l;
		}
		if Instant::now() >= deadline {
			eprintln!("load {l:.2?} is not below {MAX_LOAD}: giving up");
			std::process::exit(3);
		}
		std::thread::sleep(Duration::from_secs(10));
	}
}

fn timed(calls: usize, f: &mut dyn FnMut(usize)) -> f64 {
	let t = Instant::now();
	f(calls);
	t.elapsed().as_secs_f64() / calls as f64
}

fn cell<T: Elem>(m: usize, n: usize, k: usize) -> (isize, f64, f64) {
	let a = Mat::<T>::from_fn(m, k, |i, j| T::from_seed(i + m * j));
	let b = Mat::<T>::from_fn(k, n, |i, j| T::from_seed(7 + i + k * j + m * k));
	let mut c = Mat::<T>::zeros(m, n);
	let stride = c.col_stride();
	let dst = (c.as_ptr_mut(), stride);
	let lhs = (a.as_ptr(), a.col_stride());
	let rhs = (b.as_ptr(), b.col_stride());

	let mut nano = |calls: usize| {
		for _ in 0..calls {
			// SAFETY: the three matrices outlive the loop and have the shapes given.
			unsafe {
				T::nano(
					black_box((m, n, k)),
					black_box(dst),
					black_box(lhs),
					black_box(rhs),
				)
			}
		}
	};
	let mut gen = |calls: usize| {
		for _ in 0..calls {
			// SAFETY: as above.
			unsafe {
				general::<T>(
					black_box((m, n, k)),
					black_box(dst),
					black_box(lhs),
					black_box(rhs),
				)
			}
		}
	};

	// warm up, and size a loop to about `LOOP_SECONDS`
	let size = |f: &mut dyn FnMut(usize)| {
		f(200);
		let once = timed(2000, f);
		((LOOP_SECONDS / once).ceil() as usize).max(1)
	};
	let calls = (size(&mut nano), size(&mut gen));
	let mut best = (f64::INFINITY, f64::INFINITY);
	for _ in 0..LOOPS {
		// a short untimed run first: the other kernel had the core just before
		nano(200);
		best.0 = best.0.min(timed(calls.0, &mut nano));
		gen(200);
		best.1 = best.1.min(timed(calls.1, &mut gen));
	}

	// both kernels against a direct sum
	for which in 0..2 {
		for j in 0..n {
			for i in 0..m {
				// SAFETY: `(i, j)` is inside the `m x n` allocation.
				unsafe {
					*dst.0.offset(i as isize + j as isize * stride) =
						T::nan_impl()
				};
			}
		}
		if which == 0 {
			nano(1)
		} else {
			gen(1)
		}
		for j in 0..n {
			for i in 0..m {
				let mut s = T::zero_impl();
				for p in 0..k {
					s = s + a[(i, p)] * b[(p, j)];
				}
				// SAFETY: as above.
				let got =
					unsafe { *dst.0.offset(i as isize + j as isize * stride) };
				assert!(
					T::dist(got, s) < 1e-13,
					"kernel {which}: entry ({i}, {j}) of {m}x{n}x{k}"
				);
			}
		}
	}
	(stride, best.0 * 1e9, best.1 * 1e9)
}

fn block<T: Elem>(pass: usize, k: usize, n: usize, deadline: Instant) {
	let before = quiet(deadline);
	let rows = HEIGHTS.map(|m| (m, cell::<T>(m, n, k)));
	let after = load();
	println!(
		"block,{pass},{},{k},{n},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
		T::NAME,
		before[0],
		before[1],
		before[2],
		after[0],
		after[1],
		after[2],
	);
	for (m, (stride, nano, gen)) in rows {
		println!(
			"cell,{pass},{},{k},{n},{m},{stride},{nano:.3},{gen:.3}",
			T::NAME
		);
	}
}

#[cfg(target_arch = "aarch64")]
fn check_host() {
	assert!(
		std::arch::is_aarch64_feature_detected!("fcma"),
		"no FCMA: the general c64 route here is `split_complex`, not `gemm::gemm`"
	);
}

#[cfg(not(target_arch = "aarch64"))]
fn check_host() {
	panic!("this harness is for the aarch64 half of #438");
}

#[cfg(target_vendor = "apple")]
fn prefer_fast_cores() {
	extern "C" {
		fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
	}
	// QOS_CLASS_USER_INTERACTIVE for this thread only; keeps it off the slower cores.
	// SAFETY: a plain call on the current thread.
	let status = unsafe { pthread_set_qos_class_self_np(0x21, 0) };
	assert!(status == 0, "pthread_set_qos_class_self_np: {status}");
}

#[cfg(not(target_vendor = "apple"))]
fn prefer_fast_cores() {}

fn main() {
	let wait = std::env::args()
		.nth(1)
		.map_or(600, |s| s.parse().expect("seconds"));
	check_host();
	prefer_fast_cores();
	println!(
		"#block,pass,dtype,k,n,before1,before5,before15,after1,after5,after15"
	);
	println!("#cell,pass,dtype,k,n,m,col_stride,nano_ns,general_ns");
	let deadline = Instant::now() + Duration::from_secs(wait);
	for pass in 1..=2 {
		for k in 2..=4 {
			for n in 2..=4 {
				block::<f64>(pass, k, n, deadline);
			}
		}
		for k in 2..=4 {
			for n in 2..=4 {
				block::<c64>(pass, k, n, deadline);
			}
		}
	}
}

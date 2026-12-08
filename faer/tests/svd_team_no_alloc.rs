//! colmat-rs#375: a warm thin `svd` on a caller-held team allocates nothing on
//! the heap once the scratch is sized by `svd_scratch` for the team's
//! `ParShape` (steady-state zero-allocation rule, tensor4all/faer#111). The
//! counting allocator is the one of `sylvester_team_no_alloc.rs`: it counts
//! every allocation of the process while the call runs, except those of
//! libtest's harness thread. The tests of this binary run one at a time.
//! Off x86_64 `matmul` falls back to the `gemm` crate, which allocates per
//! call (#56), so the test is ignored there.
#![cfg(all(feature = "std", feature = "threadteam"))]
use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::svd::{ComputeSvdVectors, svd, svd_scratch};
use colmat::{Auto, Mat, c64};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
/// Sizes of the first counted allocations, so a failure says what allocated.
static SIZES: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];

std::thread_local! {
	/// Set while `count` itself runs on this thread, so its own allocations are not counted.
	static IN_COUNT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Counts one allocation of `size` bytes and records its size, unless it comes
/// from libtest's harness thread.
///
/// libtest runs each test on a thread of its own, named after the test. The
/// process's `main` thread is the harness: it waits for results and works as a
/// watchdog, and once a test has run for 60 s it prints `test ... has been
/// running for over 60 seconds`. That warning allocates three times:
/// `Vec<TestDesc>::push` in `get_timed_out_tests` (`library/test/src/lib.rs`)
/// and the `format!` in `PrettyFormatter::write_timeout`
/// (`library/test/src/formatters/pretty.rs`), which allocates once and grows
/// once. Under `cargo llvm-cov` this test runs for minutes. The warning then
/// lands inside whichever warm call is being counted, and the count reports
/// libtest's three allocations as faer's (#362: f64 n = 1024 F on the CI
/// runner, f32 on a Zen 2 host). The harness thread is therefore excluded. The
/// test body and the team's workers never run on `main` (the `assert_ne!` in
/// the test asserts this for the body), so no allocation of the measured call is dropped.
///
/// `thread::current()` can allocate the first time a thread calls it, and that
/// allocation comes back into this allocator. `IN_COUNT` makes the nested call
/// return without counting, so the filter neither recurses nor counts its own
/// allocation. The thread is only inspected while `COUNTING` is set.
fn count(size: usize) {
	if !COUNTING.load(Ordering::Relaxed) {
		return;
	}
	let _ = IN_COUNT.try_with(|in_count| {
		if in_count.replace(true) {
			return;
		}
		if std::thread::current().name() != Some("main") {
			let i = ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
			if i < SIZES.len() {
				SIZES[i].store(size, Ordering::Relaxed);
			}
		}
		in_count.set(false);
	});
}

unsafe impl GlobalAlloc for Counting {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		count(layout.size());
		unsafe { System.alloc(layout) }
	}

	unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
		count(layout.size());
		unsafe { System.alloc_zeroed(layout) }
	}

	unsafe fn realloc(
		&self,
		ptr: *mut u8,
		layout: Layout,
		new_size: usize,
	) -> *mut u8 {
		count(new_size);
		unsafe { System.realloc(ptr, layout, new_size) }
	}

	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		unsafe { System.dealloc(ptr, layout) }
	}
}
#[global_allocator]
static GLOBAL: Counting = Counting;

/// The tests of this binary share the counter, so they run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// a deterministic entry in `(-1, 1)`
fn noise(i: usize, j: usize, seed: usize) -> f64 {
	let h = (i * 2_654_435_761 + j * 40_503 + seed * 97) % 1_000_003;
	h as f64 / 500_001.5 - 1.0
}

macro_rules! warm {
	($T:ty, $m:expr, $n:expr, $par:expr, $gen:expr) => {{
		let (m, n): (usize, usize) = ($m, $n);
		let a = Mat::<$T>::from_fn(m, n, $gen);
		let k = m.min(n);
		let mut s = Diag::<$T>::zeros(k);
		let mut u = Mat::<$T>::zeros(m, k);
		let mut v = Mat::<$T>::zeros(n, k);
		let p = <colmat::linalg::svd::SvdParams as Auto<$T>>::auto();
		let mut mem = MemBuffer::new(svd_scratch::<$T>(
			m,
			n,
			ComputeSvdVectors::Thin,
			ComputeSvdVectors::Thin,
			$par.shape(),
			p.into(),
		));
		let mut call = || {
			svd(
				a.as_ref(),
				s.as_mut(),
				Some(u.as_mut()),
				Some(v.as_mut()),
				$par.reborrow(),
				MemStack::new(&mut mem),
				p.into(),
			)
			.unwrap();
		};
		call();
		call();
		ALLOCATIONS.store(0, Ordering::SeqCst);
		COUNTING.store(true, Ordering::SeqCst);
		call();
		COUNTING.store(false, Ordering::SeqCst);
		ALLOCATIONS.load(Ordering::SeqCst)
	}};
}

/// a warm thin `svd` allocates nothing on teams of 2, 4 and 8

#[test]
#[cfg_attr(
	not(target_arch = "x86_64"),
	ignore = "off x86_64 matmul reaches the gemm crate, which allocates per \
	          call (#56)"
)]
fn svd_on_a_team_allocates_nothing() {
	let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
	assert_ne!(
		std::thread::current().name(),
		Some("main"),
		"the test body runs on the harness thread, whose allocations are not \
		 counted"
	);
	for width in [2, 4, 8] {
		colmat::team::with_team(width, |mut par| {
			let mut failures = Vec::new();
			for (m, n) in [(400, 300), (300, 400)] {
				let c = warm!(f64, m, n, par, |i, j| noise(i, j, 1));
				println!("f64 {m}x{n} team {width}: {c}");
				if c != 0 {
					failures.push(format!(
						"f64 {m}x{n} team {width}: {c} allocations"
					));
				}
				let c = warm!(c64, m, n, par, |i, j| c64::new(
					noise(i, j, 1),
					noise(j, i, 2)
				));
				println!("c64 {m}x{n} team {width}: {c}");
				if c != 0 {
					failures.push(format!(
						"c64 {m}x{n} team {width}: {c} allocations"
					));
				}
			}
			assert!(failures.is_empty(), "warm calls allocated: {failures:#?}");
		});
	}
}

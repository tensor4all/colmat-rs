//! colmat-rs#325: `?trsyl3` (`TrsylMethod::Blocked`) on a caller-held team of
//! two allocates nothing on a warm call: the real and the complex kernel, with
//! the scratch sized by `sylvester_from_schur_scratch` for the team's
//! `ParShape`, built beforehand. The tile loop is sequential and its GEMM
//! updates go through `matmul(.., par)`, whose team branches must not
//! allocate per call (the defect of tensor4all/faer#271,
//! `schur_eigenvectors_team_no_alloc.rs`, whose counting allocator is reused
//! here: it counts every allocation of the process while the call runs, except
//! those of libtest's harness thread, and the tests of this binary run one at a
//! time).
//!
//! Whether a product of a given size runs on the team is the cost model's
//! decision; the sizes are chosen above the tile size and large enough for the
//! team branch of `matmul` on common hosts. The back-transform and the tile
//! updates are full `matmul`s, which off x86_64 fall back to the `gemm` crate,
//! whose packing buffer is allocated per call above its retention cap (#56);
//! the test is therefore ignored off x86_64, as
//! `schur_eigenvectors_team_no_alloc.rs` is for its `q` case.
//!
//! Red-test stage: the first call reaches a `todo!()` stub and the test panics.
#![cfg(all(feature = "std", feature = "threadteam"))]
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
	SylvesterOp, SylvesterParams, SylvesterSign, TrsylMethod, TrsylParams,
	continuous_lyapunov_hermitian, continuous_lyapunov_hermitian_scratch,
	sylvester_from_schur_cplx, sylvester_from_schur_real,
	sylvester_from_schur_scratch,
};
use colmat::{Auto, Mat, Par, c64};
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
/// test body and the team's workers never run on `main` (`check_all` asserts
/// this for the body), so no allocation of the measured call is dropped.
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
fn triangular_f64(n: usize, seed: usize) -> Mat<f64> {
	let mut t = Mat::from_fn(n, n, |i, j| {
		if i < j {
			0.05 * noise(i, j, seed)
		} else if i == j {
			2.5 + 0.5 * noise(i, i, seed)
		} else {
			0.0
		}
	});
	for r in [5, 30, 101] {
		if r + 1 < n {
			t[(r + 1, r + 1)] = t[(r, r)];
			t[(r, r + 1)] = 0.5;
			t[(r + 1, r)] = -0.5;
		}
	}
	t
}
fn triangular_c64(n: usize, seed: usize) -> Mat<c64> {
	Mat::from_fn(n, n, |i, j| {
		if i < j {
			c64::new(0.05 * noise(i, j, seed), 0.05 * noise(j, i, seed))
		} else if i == j {
			c64::new(2.5 + 0.5 * noise(i, i, seed), 0.3 * noise(i, i, seed + 1))
		} else {
			c64::new(0.0, 0.0)
		}
	})
}

/// Allocations of the third of three identical `Blocked` kernel calls on the
/// team (the first two are warm-up), for `(m, n)` with `m != n`.
fn warm_allocations(
	m: usize,
	n: usize,
	complex: bool,
	par: &mut Par<'_>,
) -> usize {
	let run =
		|par: &mut Par<'_>| -> usize {
			let counted = |call: &mut dyn FnMut()| {
				call();
				call();
				ALLOCATIONS.store(0, Ordering::SeqCst);
				COUNTING.store(true, Ordering::SeqCst);
				call();
				COUNTING.store(false, Ordering::SeqCst);
				ALLOCATIONS.load(Ordering::SeqCst)
			};
			if complex {
				let mut p = <TrsylParams as Auto<c64>>::auto();
				p.method = TrsylMethod::Blocked;
				let p = p.into();
				let (a, b) = (triangular_c64(m, 1), triangular_c64(n, 2));
				let c = Mat::<c64>::from_fn(m, n, |i, j| {
					c64::new(noise(i, j, 3), noise(j, i, 4))
				});
				let mut x = c.clone();
				let mut mem = MemBuffer::new(
					sylvester_from_schur_scratch::<c64>(m, n, par.shape(), p),
				);
				counted(&mut || {
					sylvester_from_schur_cplx(
						SylvesterOp::Identity,
						SylvesterOp::Adjoint,
						SylvesterSign::Plus,
						a.as_ref(),
						b.as_ref(),
						x.as_mut(),
						par.reborrow(),
						MemStack::new(&mut mem),
						p,
					);
				})
			} else {
				let mut p = <TrsylParams as Auto<f64>>::auto();
				p.method = TrsylMethod::Blocked;
				let p = p.into();
				let (a, b) = (triangular_f64(m, 1), triangular_f64(n, 2));
				let c = Mat::<f64>::from_fn(m, n, |i, j| noise(i, j, 3));
				let mut x = c.clone();
				let mut mem = MemBuffer::new(
					sylvester_from_schur_scratch::<f64>(m, n, par.shape(), p),
				);
				counted(&mut || {
					sylvester_from_schur_real(
						SylvesterOp::Identity,
						SylvesterOp::Adjoint,
						SylvesterSign::Plus,
						a.as_ref(),
						b.as_ref(),
						x.as_mut(),
						par.reborrow(),
						MemStack::new(&mut mem),
						p,
					);
				})
			}
		};
	run(par)
}

/// N2: the `Blocked` kernel on a team of two, warm, allocates nothing
#[test]
#[cfg_attr(
	not(target_arch = "x86_64"),
	ignore = "off x86_64 the tile updates reach the gemm crate, which \
	          allocates per call (#56)"
)]
fn blocked_kernel_on_a_team_allocates_nothing() {
	let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
	// `count` leaves out the thread named `main` (libtest's harness); a body
	// running there would have its own allocations dropped and the test would
	// pass without measuring anything
	assert_ne!(
		std::thread::current().name(),
		Some("main"),
		"the test body runs on the harness thread, whose allocations are not \
		 counted"
	);
	colmat::team::with_team(2, |mut par| {
		let mut failures = Vec::new();
		for (m, n) in [(200, 150), (130, 170)] {
			for (name, complex) in [("f64", false), ("c64", true)] {
				let count = warm_allocations(m, n, complex, &mut par);
				println!("{name} {m}x{n}: {count}");
				if count != 0 {
					failures
						.push(format!("{name} {m}x{n}: {count} allocations"));
				}
			}
		}
		assert!(failures.is_empty(), "warm calls allocated: {failures:#?}");
	});
}

/// N3: `continuous_lyapunov_hermitian` on a team of two, warm, allocates
/// nothing
#[test]
#[cfg_attr(
	not(target_arch = "x86_64"),
	ignore = "off x86_64 the tile updates reach the gemm crate, which \
	          allocates per call (#56)"
)]
fn lyapunov_hermitian_on_a_team_allocates_nothing() {
	let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
	assert_ne!(
		std::thread::current().name(),
		Some("main"),
		"the test body runs on the harness thread, whose allocations are not \
		 counted"
	);
	let n = 100;
	colmat::team::with_team(2, |mut par| {
		let counted = |call: &mut dyn FnMut()| {
			call();
			call();
			ALLOCATIONS.store(0, Ordering::SeqCst);
			COUNTING.store(true, Ordering::SeqCst);
			call();
			COUNTING.store(false, Ordering::SeqCst);
			ALLOCATIONS.load(Ordering::SeqCst)
		};

		let mut p = <SylvesterParams as Auto<f64>>::auto();
		p.trsyl.method = TrsylMethod::Blocked;
		p.trsyl.block_size = 24;
		let p = p.into();
		let a_r = Mat::<f64>::from_fn(n, n, |i, j| {
			0.1 * noise(i, j, 21) - if i == j { 4.0 } else { 0.0 }
		});
		let q_r =
			Mat::<f64>::from_fn(n, n, |i, j| noise(i.min(j), i.max(j), 22));
		let mut x_r = Mat::<f64>::zeros(n, n);
		let mut mem_r = MemBuffer::new(
			continuous_lyapunov_hermitian_scratch::<f64>(n, par.shape(), p),
		);
		let count_r = counted(&mut || {
			continuous_lyapunov_hermitian(
				a_r.as_ref(),
				q_r.as_ref(),
				x_r.as_mut(),
				par.reborrow(),
				MemStack::new(&mut mem_r),
				p,
			)
			.unwrap();
		});

		let mut p = <SylvesterParams as Auto<c64>>::auto();
		p.trsyl.method = TrsylMethod::Blocked;
		p.trsyl.block_size = 24;
		let p = p.into();
		let a_c = Mat::<c64>::from_fn(n, n, |i, j| {
			c64::new(
				0.1 * noise(i, j, 23) - if i == j { 4.0 } else { 0.0 },
				0.1 * noise(j, i, 24),
			)
		});
		let q_c = Mat::<c64>::from_fn(n, n, |i, j| {
			let (a, b) = (i.min(j), i.max(j));
			let re = noise(a, b, 25);
			let im = if i == j {
				0.0
			} else if i < j {
				0.3 * noise(a, b, 26)
			} else {
				-0.3 * noise(a, b, 26)
			};
			c64::new(re, im)
		});
		let mut x_c = Mat::<c64>::zeros(n, n);
		let mut mem_c = MemBuffer::new(
			continuous_lyapunov_hermitian_scratch::<c64>(n, par.shape(), p),
		);
		let count_c = counted(&mut || {
			continuous_lyapunov_hermitian(
				a_c.as_ref(),
				q_c.as_ref(),
				x_c.as_mut(),
				par.reborrow(),
				MemStack::new(&mut mem_c),
				p,
			)
			.unwrap();
		});

		assert_eq!(
			[count_r, count_c],
			[0, 0],
			"warm team calls allocated (f64, c64)"
		);
	});
}

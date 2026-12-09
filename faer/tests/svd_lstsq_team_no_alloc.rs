//! colmat-rs#347: `lstsq_from_svd` and `svd_lstsq` on a caller-held team of
//! two, with the scratch sized by their `*_scratch` queries for the team's
//! `ParShape`, built beforehand. `svd_lstsq_no_alloc.rs` covers `Par::Seq`.
//!
//! T1, `lstsq_from_svd`: the team branches of the two `matmul`s of the solve
//! allocate nothing on a warm call on x86_64 (measured on x86_64 with AVX-512:
//! 0 allocations at 2048 x 2048 with 1024 right-hand sides, on `Par::Seq` and
//! on a team of 2). Off x86_64 `matmul` reaches the `gemm` crate, whose packing
//! buffer is allocated per call above its retention cap (#56), and T1 is
//! ignored there.
//!
//! T2, `svd_lstsq` (the thin `svd` plus the solve), on the same team: it runs
//! on x86_64 since tensor4all/colmat-rs#375 removed the thin `svd`'s per-call
//! allocations on a team, and is ignored off x86_64 for the same `gemm` reason
//! as T1.
//!
//! In both, column 0 of `B` is scaled below `sfmin / eps` and column 1 up to
//! about `MAX / 2`, so the solve's per-column repair runs and takes its
//! `m x 1` column of scratch inside the counted call.
//!
//! The counting allocator is the one of `sylvester_team_no_alloc.rs`: it
//! counts every allocation of the process while the call runs, except those of
//! libtest's harness thread (see there for why), and the tests of this binary
//! run one at a time. Whether a product runs on the team is the cost model's
//! decision; the sizes are large enough for the team branch of `matmul` on
//! common hosts.
#![cfg(all(feature = "std", feature = "threadteam"))]
use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::svd::{
	ComputeSvdVectors, lstsq_from_svd, lstsq_from_svd_scratch, svd, svd_lstsq,
	svd_lstsq_scratch, svd_scratch,
};
use colmat::traits::ComplexField;
use colmat::{Mat, Par, c64};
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
/// from libtest's harness thread (`main`); see `sylvester_team_no_alloc.rs`.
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

trait Sample: ComplexField + Copy {
	fn sample(i: usize, j: usize, seed: usize) -> Self;
}
impl Sample for f64 {
	fn sample(i: usize, j: usize, seed: usize) -> Self {
		noise(i, j, seed)
	}
}
impl Sample for c64 {
	fn sample(i: usize, j: usize, seed: usize) -> Self {
		c64::new(noise(i, j, seed), noise(j, i, seed + 1))
	}
}

/// an `m x n` matrix of full rank `min(m, n)`: hash noise (which on its own is
/// numerically rank deficient) plus `10` on the diagonal
fn full_rank<T: Sample>(m: usize, n: usize, seed: usize) -> Mat<T> {
	Mat::from_fn(m, n, |i, j| {
		let x = T::sample(i, j, seed);
		if i == j {
			x + T::from_f64_impl(10.0)
		} else {
			x
		}
	})
}

/// Runs `call` twice to warm up, then counts the allocations of a third run.
fn counted(call: &mut dyn FnMut()) -> usize {
	call();
	call();
	ALLOCATIONS.store(0, Ordering::SeqCst);
	COUNTING.store(true, Ordering::SeqCst);
	call();
	COUNTING.store(false, Ordering::SeqCst);
	ALLOCATIONS.load(Ordering::SeqCst)
}

fn sizes_of(count: usize) -> Vec<usize> {
	SIZES[..count.min(SIZES.len())]
		.iter()
		.map(|s| s.load(Ordering::SeqCst))
		.collect()
}

/// `b` with the column-repair path of the solve exercised: column 0 is scaled
/// below `sfmin / eps` (a projection that may underflow) and column 1, if
/// any, up to about `MAX / 2` (a projection that may overflow). both are
/// solved again on their own, which takes the `m x 1` column of the scratch
fn with_repaired_columns<T: ComplexField>(mut b: Mat<T>) -> Mat<T> {
	use colmat::traits::math_utils::{max_positive, min_positive, mul_real};
	let tiny = min_positive::<T::Real>();
	let huge = mul_real(
		&max_positive::<T::Real>(),
		&colmat::traits::math_utils::from_f64::<T::Real>(0.5),
	);
	for i in 0..b.nrows() {
		if b.ncols() > 0 {
			b[(i, 0)] = mul_real(&b[(i, 0)], &tiny);
		}
		if b.ncols() > 1 {
			b[(i, 1)] = mul_real(&b[(i, 1)], &huge);
		}
	}
	b
}

/// Warm allocations of `lstsq_from_svd` on `par` for an `m x n` matrix with
/// `nrhs` right-hand sides; the factors come from a sequential thin `svd`
/// outside the counted interval.
fn lstsq_from_svd_allocations<T: Sample>(
	m: usize,
	n: usize,
	nrhs: usize,
	par: &mut Par<'_>,
) -> usize {
	let k = m.min(n);
	let a = full_rank::<T>(m, n, 1);
	let b = with_repaired_columns(Mat::<T>::from_fn(m, nrhs, |i, j| {
		T::sample(i, j, 2)
	}));
	let mut s = Diag::<T>::zeros(k);
	let mut u = Mat::<T>::zeros(m, k);
	let mut v = Mat::<T>::zeros(n, k);
	let mut mem = MemBuffer::new(svd_scratch::<T>(
		m,
		n,
		ComputeSvdVectors::Thin,
		ComputeSvdVectors::Thin,
		colmat::ParShape::Seq,
		Default::default(),
	));
	svd(
		a.as_ref(),
		s.as_mut(),
		Some(u.as_mut()),
		Some(v.as_mut()),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap();
	let mut x = Mat::<T>::zeros(n, nrhs);
	let mut mem =
		MemBuffer::new(lstsq_from_svd_scratch::<T>(m, n, nrhs, par.shape()));
	counted(&mut || {
		let info = lstsq_from_svd(
			x.as_mut(),
			s.as_ref(),
			u.as_ref(),
			v.as_ref(),
			b.as_ref(),
			par.reborrow(),
			MemStack::new(&mut mem),
			Default::default(),
		);
		assert_eq!(info.rank, k);
	})
}

/// Warm allocations of `svd_lstsq` on `par`.
fn svd_lstsq_allocations<T: Sample>(
	m: usize,
	n: usize,
	nrhs: usize,
	par: &mut Par<'_>,
) -> usize {
	let k = m.min(n);
	let a = full_rank::<T>(m, n, 3);
	let b = with_repaired_columns(Mat::<T>::from_fn(m, nrhs, |i, j| {
		T::sample(i, j, 4)
	}));
	let mut s = Diag::<T>::zeros(k);
	let mut x = Mat::<T>::zeros(n, nrhs);
	let mut mem = MemBuffer::new(svd_lstsq_scratch::<T>(
		m,
		n,
		nrhs,
		par.shape(),
		Default::default(),
	));
	counted(&mut || {
		let info = svd_lstsq(
			a.as_ref(),
			x.as_mut(),
			s.as_mut(),
			b.as_ref(),
			par.reborrow(),
			MemStack::new(&mut mem),
			Default::default(),
			Default::default(),
		)
		.unwrap();
		assert_eq!(info.rank, k);
	})
}

fn check_all(run: impl Fn(usize, usize, usize, bool, &mut Par<'_>) -> usize) {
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
		for (m, n, nrhs) in [(400, 300, 96), (300, 400, 96)] {
			for (name, complex) in [("f64", false), ("c64", true)] {
				let count = run(m, n, nrhs, complex, &mut par);
				println!("{name} {m}x{n} nrhs={nrhs}: {count}");
				if count != 0 {
					failures.push(format!(
						"{name} {m}x{n} nrhs={nrhs}: {count} allocations, \
						 sizes {:?}",
						sizes_of(count)
					));
				}
			}
		}
		assert!(failures.is_empty(), "warm calls allocated: {failures:#?}");
	});
}

/// T1: `lstsq_from_svd` on a team of two, warm, allocates nothing
#[test]
#[cfg_attr(
	not(target_arch = "x86_64"),
	ignore = "off x86_64 matmul reaches the gemm crate, which allocates per \
	          call (#56)"
)]
fn lstsq_from_svd_on_a_team_allocates_nothing() {
	let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
	check_all(|m, n, nrhs, complex, par| {
		if complex {
			lstsq_from_svd_allocations::<c64>(m, n, nrhs, par)
		} else {
			lstsq_from_svd_allocations::<f64>(m, n, nrhs, par)
		}
	});
}

/// T2: `svd_lstsq` (thin svd plus the solve) on a team of two, warm, allocates
/// nothing
#[test]
#[cfg_attr(
	not(target_arch = "x86_64"),
	ignore = "off x86_64 matmul reaches the gemm crate, which allocates per \
	          call (#56)"
)]
fn svd_lstsq_on_a_team_allocates_nothing() {
	let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
	check_all(|m, n, nrhs, complex, par| {
		if complex {
			svd_lstsq_allocations::<c64>(m, n, nrhs, par)
		} else {
			svd_lstsq_allocations::<f64>(m, n, nrhs, par)
		}
	});
}

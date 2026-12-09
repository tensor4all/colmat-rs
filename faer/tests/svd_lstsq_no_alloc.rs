//! #347: `lstsq_from_svd` and `svd_lstsq` allocate nothing on the heap once the
//! caller's `MemStack` is sized by `lstsq_from_svd_scratch` /
//! `svd_lstsq_scratch`. The allocator counts every allocation **of the counting
//! thread** while the call runs (the calls are `Par::Seq`, so every allocation
//! they make is made on this thread, and a line libtest prints on another
//! thread is not theirs, as in `svd_values_no_alloc.rs`); the matrices and the
//! scratch are built outside the counted interval and each call is warmed up
//! once first. The sizes stay below the packing-buffer retention cap of the
//! `gemm` fallback that off x86_64 allocates per call above it (#56).
#![cfg(feature = "std")]
use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::svd::{
	ComputeSvdVectors, lstsq_from_svd, lstsq_from_svd_scratch, svd, svd_lstsq,
	svd_lstsq_scratch, svd_scratch,
};
use colmat::traits::ComplexField;
use colmat::{Mat, Par, ParShape, c32, c64};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
std::thread_local! {
	static COUNTING: Cell<bool> = const { Cell::new(false) };
}
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn counting() -> bool {
	COUNTING.try_with(Cell::get).unwrap_or(false)
}
unsafe impl GlobalAlloc for Counting {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		if counting() {
			ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
		}
		unsafe { System.alloc(layout) }
	}

	unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
		if counting() {
			ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
		}
		unsafe { System.alloc_zeroed(layout) }
	}

	unsafe fn realloc(
		&self,
		ptr: *mut u8,
		layout: Layout,
		new_size: usize,
	) -> *mut u8 {
		if counting() {
			ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
		}
		unsafe { System.realloc(ptr, layout, new_size) }
	}

	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		unsafe { System.dealloc(ptr, layout) }
	}
}
#[global_allocator]
static GLOBAL: Counting = Counting;

/// The counter is process wide, so the tests of this binary take turns.
static GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn sample(i: usize, j: usize, seed: u64) -> f64 {
	let mut x = (i as u64 + 7).wrapping_mul(0x9E3779B97F4A7C15)
		^ (j as u64 + 19).wrapping_mul(0xD1B54A32D192ED03)
		^ seed;
	x ^= x >> 30;
	x = x.wrapping_mul(0xBF58476D1CE4E5B9);
	x ^= x >> 27;
	(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn counted<R>(mut run: impl FnMut() -> R) -> usize {
	run(); // warm-up: first-use allocations (lazy statics, feature detection) are not the call's
	ALLOCATIONS.store(0, Ordering::SeqCst);
	COUNTING.with(|c| c.set(true));
	let result = run();
	COUNTING.with(|c| c.set(false));
	drop(result);
	ALLOCATIONS.load(Ordering::SeqCst)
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

/// Allocations of one `svd_lstsq` and one `lstsq_from_svd` call, on exactly
/// the queried scratch
fn allocations<T: ComplexField>(
	make: impl Fn(f64, f64) -> T,
	m: usize,
	n: usize,
	nrhs: usize,
) -> [usize; 2] {
	let k = m.min(n);
	let a = Mat::<T>::from_fn(m, n, |i, j| {
		make(sample(i, j, 1), sample(j, i, 2))
			+ if i == j {
				make(2.0, 0.0)
			} else {
				make(0.0, 0.0)
			}
	});
	let b = with_repaired_columns(Mat::<T>::from_fn(m, nrhs, |i, j| {
		make(sample(i, j, 3), sample(j, i, 4))
	}));
	let mut x = Mat::<T>::zeros(n, nrhs);
	let mut s = Diag::<T>::zeros(k);

	let mut mem = MemBuffer::new(svd_lstsq_scratch::<T>(
		m,
		n,
		nrhs,
		ParShape::Seq,
		Default::default(),
	));
	let full = counted(|| {
		svd_lstsq(
			a.as_ref(),
			x.as_mut(),
			s.as_mut(),
			b.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
			Default::default(),
		)
		.unwrap()
	});

	let mut u = Mat::<T>::zeros(m, k);
	let mut v = Mat::<T>::zeros(n, k);
	let mut svd_mem = MemBuffer::new(svd_scratch::<T>(
		m,
		n,
		ComputeSvdVectors::Thin,
		ComputeSvdVectors::Thin,
		ParShape::Seq,
		Default::default(),
	));
	svd(
		a.as_ref(),
		s.as_mut(),
		Some(u.as_mut()),
		Some(v.as_mut()),
		Par::Seq,
		MemStack::new(&mut svd_mem),
		Default::default(),
	)
	.unwrap();
	let mut mem =
		MemBuffer::new(lstsq_from_svd_scratch::<T>(m, n, nrhs, ParShape::Seq));
	let from_svd = counted(|| {
		lstsq_from_svd(
			x.as_mut(),
			s.as_ref(),
			u.as_ref(),
			v.as_ref(),
			b.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
	});
	[full, from_svd]
}

fn check_cell(m: usize, n: usize, nrhs: usize) {
	let _turn = GATE.lock().unwrap_or_else(|e| e.into_inner());
	let counts = [
		allocations::<f32>(|re, _| re as f32, m, n, nrhs),
		allocations::<f64>(|re, _| re, m, n, nrhs),
		allocations::<c32>(|re, im| c32::new(re as f32, im as f32), m, n, nrhs),
		allocations::<c64>(c64::new, m, n, nrhs),
	];
	assert_eq!(
		counts, [[0; 2]; 4],
		"{m} x {n}, {nrhs} rhs: allocations [svd_lstsq, lstsq_from_svd] for \
		 (f32, f64, c32, c64)"
	);
}

macro_rules! cells {
	($($name:ident: ($m:expr, $n:expr, $r:expr);)*) => {
		$(
			#[test]
			fn $name() {
				check_cell($m, $n, $r);
			}
		)*
	};
}
// tall, wide, square, one right-hand side, many, none, and the empty shapes
cells! {
	lstsq_allocates_nothing_9x4: (9, 4, 3);
	lstsq_allocates_nothing_4x9: (4, 9, 3);
	lstsq_allocates_nothing_17x17: (17, 17, 1);
	lstsq_allocates_nothing_40x33: (40, 33, 5);
	lstsq_allocates_nothing_33x40: (33, 40, 5);
	lstsq_allocates_nothing_no_rhs: (9, 4, 0);
	lstsq_allocates_nothing_no_rows: (0, 4, 2);
	lstsq_allocates_nothing_no_columns: (9, 0, 2);
}

//! colmat-rs#345: `schur_real` and `schur_cplx` allocate nothing on the heap
//! once the caller's `MemStack` is sized by `schur_scratch`, for both
//! `z = Some` and `z = None`, including inputs that trigger internal
//! `geev_scaling`.
#![cfg(feature = "std")]
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{schur_cplx, schur_real, schur_scratch};
use colmat::{Col, Mat, Par, ParShape, c32, c64};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
thread_local! {
	static COUNTING: Cell<bool> = const { Cell::new(false) };
}
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

fn count() {
	if COUNTING.with(Cell::get) {
		ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
	}
}
unsafe impl GlobalAlloc for Counting {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		count();
		unsafe { System.alloc(layout) }
	}

	unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
		count();
		unsafe { System.alloc_zeroed(layout) }
	}

	unsafe fn realloc(
		&self,
		ptr: *mut u8,
		layout: Layout,
		new_size: usize,
	) -> *mut u8 {
		count();
		unsafe { System.realloc(ptr, layout, new_size) }
	}

	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		unsafe { System.dealloc(ptr, layout) }
	}
}
#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations(mut run: impl FnMut()) -> usize {
	run();
	ALLOCATIONS.store(0, Ordering::SeqCst);
	COUNTING.with(|c| c.set(true));
	run();
	COUNTING.with(|c| c.set(false));
	ALLOCATIONS.load(Ordering::SeqCst)
}

fn entry(i: usize, j: usize) -> f64 {
	let h = (i * 2_654_435_761 + j * 40_503 + 97) % 1_000_003;
	h as f64 / 500_001.5 - 1.0
}

#[test]
fn schur_real_and_cplx_zero_alloc() {
	let n = 20;
	for compute_z in [true, false] {
		for scale_exp in [0, -960] {
			let s = 2.0f64.powi(scale_exp);
			let src = Mat::<f64>::from_fn(n, n, |i, j| entry(i, j) * s);
			let mut a = src.clone();
			let mut z = Mat::<f64>::zeros(n, n);
			let (mut wr, mut wi) = (Col::<f64>::zeros(n), Col::<f64>::zeros(n));
			let mut mem = MemBuffer::new(schur_scratch::<f64>(
				n,
				compute_z,
				ParShape::Seq,
				Default::default(),
			));
			let n_alloc = allocations(|| {
				a.copy_from(&src);
				schur_real(
					a.as_mut(),
					compute_z.then_some(z.as_mut()),
					wr.as_mut(),
					wi.as_mut(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap();
			});
			assert_eq!(
				n_alloc, 0,
				"schur_real<f64> compute_z={compute_z} s=2^{scale_exp} allocated {n_alloc} times"
			);

			let src_c = Mat::<c64>::from_fn(n, n, |i, j| {
				c64::new(entry(i, j) * s, entry(j + 1, i) * s)
			});
			let mut ac = src_c.clone();
			let mut zc = Mat::<c64>::zeros(n, n);
			let mut wc = Col::<c64>::zeros(n);
			let mut mem_c = MemBuffer::new(schur_scratch::<c64>(
				n,
				compute_z,
				ParShape::Seq,
				Default::default(),
			));
			let n_alloc_c = allocations(|| {
				ac.copy_from(&src_c);
				schur_cplx(
					ac.as_mut(),
					compute_z.then_some(zc.as_mut()),
					wc.as_mut(),
					Par::Seq,
					MemStack::new(&mut mem_c),
					Default::default(),
				)
				.unwrap();
			});
			assert_eq!(
				n_alloc_c, 0,
				"schur_cplx<c64> compute_z={compute_z} s=2^{scale_exp} allocated {n_alloc_c} times"
			);
		}

		let s32 = 2.0f32.powi(-100);
		let src32 = Mat::<f32>::from_fn(n, n, |i, j| entry(i, j) as f32 * s32);
		let mut a32 = src32.clone();
		let mut z32 = Mat::<f32>::zeros(n, n);
		let (mut wr32, mut wi32) = (Col::<f32>::zeros(n), Col::<f32>::zeros(n));
		let mut mem32 = MemBuffer::new(schur_scratch::<f32>(
			n,
			compute_z,
			ParShape::Seq,
			Default::default(),
		));
		let n_alloc32 = allocations(|| {
			a32.copy_from(&src32);
			schur_real(
				a32.as_mut(),
				compute_z.then_some(z32.as_mut()),
				wr32.as_mut(),
				wi32.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem32),
				Default::default(),
			)
			.unwrap();
		});
		assert_eq!(
			n_alloc32, 0,
			"schur_real<f32> compute_z={compute_z} allocated"
		);

		let src_c32 = Mat::<c32>::from_fn(n, n, |i, j| {
			c32::new(entry(i, j) as f32 * s32, entry(j + 1, i) as f32 * s32)
		});
		let mut ac32 = src_c32.clone();
		let mut zc32 = Mat::<c32>::zeros(n, n);
		let mut wc32 = Col::<c32>::zeros(n);
		let mut mem_c32 = MemBuffer::new(schur_scratch::<c32>(
			n,
			compute_z,
			ParShape::Seq,
			Default::default(),
		));
		let n_alloc_c32 = allocations(|| {
			ac32.copy_from(&src_c32);
			schur_cplx(
				ac32.as_mut(),
				compute_z.then_some(zc32.as_mut()),
				wc32.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem_c32),
				Default::default(),
			)
			.unwrap();
		});
		assert_eq!(
			n_alloc_c32, 0,
			"schur_cplx<c32> compute_z={compute_z} allocated"
		);
	}
}

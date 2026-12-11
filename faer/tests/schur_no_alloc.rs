//! colmat-rs#345: `schur_real` and `schur_cplx` allocate nothing on the heap
//! once the caller's `MemStack` is sized by `schur_scratch`, for both
//! `z = Some` and `z = None`, including inputs that trigger internal
//! `geev_scaling`.
#![cfg(feature = "std")]
use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
	BalanceJob, ComputeEigenvectors, EvdParams, SchurDecompParams, evd_cplx,
	evd_real, evd_scratch, schur_cplx, schur_real, schur_scratch,
};
use colmat::{Col, Mat, Par, ParShape, Spec, auto, c32, c64};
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

/// colmat-rs#345 PR 2: the balanced paths allocate nothing either: the Schur
/// drivers with `BalanceJob::Permute` and the EVD driver with every job, with
/// and without eigenvectors, on a block upper triangular input that leaves a
/// nonempty active range with isolated rows and columns on both sides.
#[test]
fn balanced_schur_and_evd_zero_alloc() {
	let n = 12;
	// isolated 0 and n - 1, an active block 1..n - 1 with a graded coupling
	let block = |i: usize| (i > 0) as usize + (i + 1 == n) as usize;
	let pattern = |i: usize, j: usize| {
		if block(i) > block(j) {
			0.0
		} else {
			entry(i, j) * 2.0f64.powi(i as i32 - j as i32)
		}
	};
	let src = Mat::<f64>::from_fn(n, n, pattern);
	let src_c = Mat::<c64>::from_fn(n, n, |i, j| {
		let x = pattern(i, j);
		c64::new(x, if x == 0.0 { 0.0 } else { entry(j, i) })
	});
	let permute_c = Spec::new(SchurDecompParams {
		balance: BalanceJob::Permute,
		..auto!(c64)
	});
	let permute = Spec::new(SchurDecompParams {
		balance: BalanceJob::Permute,
		..auto!(f64)
	});
	for compute_z in [true, false] {
		let mut a = src.clone();
		let mut z = Mat::<f64>::zeros(n, n);
		let (mut wr, mut wi) = (Col::<f64>::zeros(n), Col::<f64>::zeros(n));
		let mut mem = MemBuffer::new(schur_scratch::<f64>(
			n,
			compute_z,
			ParShape::Seq,
			permute,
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
				permute,
			)
			.unwrap();
		});
		assert_eq!(n_alloc, 0, "schur_real Permute compute_z={compute_z}");

		let mut ac = src_c.clone();
		let mut zc = Mat::<c64>::zeros(n, n);
		let mut wc = Col::<c64>::zeros(n);
		let mut mem_c = MemBuffer::new(schur_scratch::<c64>(
			n,
			compute_z,
			ParShape::Seq,
			permute_c,
		));
		let n_alloc_c = allocations(|| {
			ac.copy_from(&src_c);
			schur_cplx(
				ac.as_mut(),
				compute_z.then_some(zc.as_mut()),
				wc.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem_c),
				permute_c,
			)
			.unwrap();
		});
		assert_eq!(n_alloc_c, 0, "schur_cplx Permute compute_z={compute_z}");
	}
	for balance in [
		BalanceJob::None,
		BalanceJob::Permute,
		BalanceJob::Scale,
		BalanceJob::Both,
	] {
		for vectors in [ComputeEigenvectors::No, ComputeEigenvectors::Yes] {
			let params = Spec::new(EvdParams {
				balance,
				..auto!(f64)
			});
			let params_c = Spec::new(EvdParams {
				balance,
				..auto!(c64)
			});
			let want = vectors == ComputeEigenvectors::Yes;
			let (mut s_re, mut s_im) =
				(Diag::<f64>::zeros(n), Diag::<f64>::zeros(n));
			let (mut ul, mut ur) =
				(Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
			let mut mem = MemBuffer::new(evd_scratch::<f64>(
				n,
				vectors,
				vectors,
				ParShape::Seq,
				params,
			));
			let n_alloc = allocations(|| {
				evd_real(
					src.as_ref(),
					s_re.as_mut(),
					s_im.as_mut(),
					want.then_some(ul.as_mut()),
					want.then_some(ur.as_mut()),
					Par::Seq,
					MemStack::new(&mut mem),
					params,
				)
				.unwrap();
			});
			assert_eq!(n_alloc, 0, "evd_real {balance:?} vectors={want}");

			let mut s = Diag::<c64>::zeros(n);
			let (mut ul, mut ur) =
				(Mat::<c64>::zeros(n, n), Mat::<c64>::zeros(n, n));
			let mut mem = MemBuffer::new(evd_scratch::<c64>(
				n,
				vectors,
				vectors,
				ParShape::Seq,
				params_c,
			));
			let n_alloc = allocations(|| {
				evd_cplx(
					src_c.as_ref(),
					s.as_mut(),
					want.then_some(ul.as_mut()),
					want.then_some(ur.as_mut()),
					Par::Seq,
					MemStack::new(&mut mem),
					params_c,
				)
				.unwrap();
			});
			assert_eq!(n_alloc, 0, "evd_cplx {balance:?} vectors={want}");
		}
	}
}

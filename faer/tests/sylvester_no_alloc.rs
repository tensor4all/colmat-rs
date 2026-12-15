//! colmat-rs#325: the Sylvester and continuous Lyapunov solvers allocate
//! nothing on the heap once the caller's `MemStack` is sized by the scratch
//! queries: `sylvester` and `continuous_lyapunov` (real and complex), and the
//! kernels `sylvester_from_schur_{real,cplx}` with `Unblocked` (LAPACK
//! `?trsyl`) and `Blocked` (`?trsyl3`), at `m != n` and with more than one
//! tile. The allocator counts every allocation **of the counting thread** while
//! the call runs (the pattern of `polar_no_alloc.rs`); the inputs, the outputs
//! and the scratch are built outside the counted interval, and one identical
//! call before it warms the lazily initialized state.
//!
//! The team variant is `sylvester_team_no_alloc.rs`.
//!
//! Red-test stage: the first call reaches a `todo!()` stub and the tests panic.
#![cfg(feature = "std")]
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
	SylvesterOp, SylvesterParams, SylvesterSign, TrsylMethod, TrsylParams,
	continuous_lyapunov, continuous_lyapunov_hermitian,
	continuous_lyapunov_hermitian_scratch, continuous_lyapunov_scratch,
	sylvester, sylvester_from_schur_cplx, sylvester_from_schur_real,
	sylvester_from_schur_scratch, sylvester_scratch,
};
use colmat::{Auto, Mat, Par, ParShape, c64};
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

/// the allocations of one call of `run`, after one warm-up call
fn allocations(mut run: impl FnMut()) -> usize {
	run();
	ALLOCATIONS.store(0, Ordering::SeqCst);
	COUNTING.with(|c| c.set(true));
	run();
	COUNTING.with(|c| c.set(false));
	ALLOCATIONS.load(Ordering::SeqCst)
}

/// a deterministic entry in `(-1, 1)`
fn noise(i: usize, j: usize, seed: usize) -> f64 {
	let h = (i * 2_654_435_761 + j * 40_503 + seed * 97) % 1_000_003;
	h as f64 / 500_001.5 - 1.0
}
/// upper triangular with the diagonal in `[2, 3]`; real input also gets 2x2
/// blocks (equal diagonal, opposite off-diagonal signs) at rows 5 and 30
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
	for r in [5, 30] {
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
fn dense_f64(m: usize, n: usize, seed: usize) -> Mat<f64> {
	Mat::from_fn(m, n, |i, j| {
		noise(i, j, seed) + if i == j { 4.0 } else { 0.0 }
	})
}
fn dense_c64(m: usize, n: usize, seed: usize) -> Mat<c64> {
	Mat::from_fn(m, n, |i, j| {
		c64::new(
			noise(i, j, seed) + if i == j { 4.0 } else { 0.0 },
			noise(j, i, seed + 1),
		)
	})
}

/// N1: the kernels, both methods, `m != n`, above one tile (the real tile size
/// is 48, the complex 24)
#[test]
fn trsyl_kernels_allocate_nothing() {
	let (m, n) = (70, 50);
	for method in [
		TrsylMethod::Unblocked,
		TrsylMethod::Blocked,
		TrsylMethod::Auto,
	] {
		let mut params = <TrsylParams as Auto<f64>>::auto();
		params.method = method;
		let params = params.into();
		let (a, b) = (triangular_f64(m, 1), triangular_f64(n, 2));
		let c = dense_f64(m, n, 3);
		let mut x = c.clone();
		let mut mem = MemBuffer::new(sylvester_from_schur_scratch::<f64>(
			m,
			n,
			ParShape::Seq,
			params,
		));
		let real = allocations(|| {
			sylvester_from_schur_real(
				SylvesterOp::Identity,
				SylvesterOp::Adjoint,
				SylvesterSign::Plus,
				a.as_ref(),
				b.as_ref(),
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			);
		});
		let mut params = <TrsylParams as Auto<c64>>::auto();
		params.method = method;
		let params = params.into();
		let (a, b) = (triangular_c64(m, 4), triangular_c64(n, 5));
		let c = dense_c64(m, n, 6);
		let mut x = c.clone();
		let mut mem = MemBuffer::new(sylvester_from_schur_scratch::<c64>(
			m,
			n,
			ParShape::Seq,
			params,
		));
		let cplx = allocations(|| {
			sylvester_from_schur_cplx(
				SylvesterOp::Adjoint,
				SylvesterOp::Identity,
				SylvesterSign::Minus,
				a.as_ref(),
				b.as_ref(),
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			);
		});
		assert_eq!([real, cplx], [0, 0], "{method:?}: allocations (f64, c64)");
	}
}

/// N1: the drivers, real and complex, `m != n`
#[test]
fn drivers_allocate_nothing() {
	let (m, n) = (70, 50);
	let params = <SylvesterParams as Auto<f64>>::auto().into();
	let (a, b, c) =
		(dense_f64(m, m, 7), dense_f64(n, n, 8), dense_f64(m, n, 9));
	let mut x = Mat::<f64>::zeros(m, n);
	let mut mem =
		MemBuffer::new(sylvester_scratch::<f64>(m, n, ParShape::Seq, params));
	let sylv_f64 = allocations(|| {
		sylvester(
			a.as_ref(),
			b.as_ref(),
			c.as_ref(),
			x.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
	});
	let q = Mat::<f64>::from_fn(m, m, |i, j| noise(i.min(j), i.max(j), 10));
	let neg = Mat::<f64>::from_fn(m, m, |i, j| {
		dense_f64(m, m, 11)[(i, j)] - if i == j { 8.0 } else { 0.0 }
	});
	let mut y = Mat::<f64>::zeros(m, m);
	let mut mem = MemBuffer::new(continuous_lyapunov_scratch::<f64>(
		m,
		ParShape::Seq,
		params,
	));
	let lyap_f64 = allocations(|| {
		continuous_lyapunov(
			neg.as_ref(),
			q.as_ref(),
			y.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
	});
	let mut mem = MemBuffer::new(continuous_lyapunov_hermitian_scratch::<f64>(
		m,
		ParShape::Seq,
		params,
	));
	let lyap_herm_f64 = allocations(|| {
		continuous_lyapunov_hermitian(
			neg.as_ref(),
			q.as_ref(),
			y.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
	});
	let params = <SylvesterParams as Auto<c64>>::auto().into();
	let (a, b, c) = (
		dense_c64(m, m, 12),
		dense_c64(n, n, 13),
		dense_c64(m, n, 14),
	);
	let mut x = Mat::<c64>::zeros(m, n);
	let mut mem =
		MemBuffer::new(sylvester_scratch::<c64>(m, n, ParShape::Seq, params));
	let sylv_c64 = allocations(|| {
		sylvester(
			a.as_ref(),
			b.as_ref(),
			c.as_ref(),
			x.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
	});
	let q = Mat::<c64>::from_fn(m, m, |i, j| {
		let (u, v) = (dense_c64(m, m, 15)[(i, j)], dense_c64(m, m, 15)[(j, i)]);
		(u + v.conj()) * 0.5
	});
	let neg = Mat::<c64>::from_fn(m, m, |i, j| {
		dense_c64(m, m, 16)[(i, j)]
			- c64::new(if i == j { 8.0 } else { 0.0 }, 0.0)
	});
	let mut y = Mat::<c64>::zeros(m, m);
	let mut mem = MemBuffer::new(continuous_lyapunov_scratch::<c64>(
		m,
		ParShape::Seq,
		params,
	));
	let lyap_c64 = allocations(|| {
		continuous_lyapunov(
			neg.as_ref(),
			q.as_ref(),
			y.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
	});
	let mut mem = MemBuffer::new(continuous_lyapunov_hermitian_scratch::<c64>(
		m,
		ParShape::Seq,
		params,
	));
	let lyap_herm_c64 = allocations(|| {
		continuous_lyapunov_hermitian(
			neg.as_ref(),
			q.as_ref(),
			y.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
	});
	assert_eq!(
		[
			sylv_f64,
			lyap_f64,
			lyap_herm_f64,
			sylv_c64,
			lyap_c64,
			lyap_herm_c64
		],
		[0, 0, 0, 0, 0, 0],
		"allocations (sylvester f64, lyapunov f64, lyapunov_hermitian f64, \
		 sylvester c64, lyapunov c64, lyapunov_hermitian c64)"
	);
}

//! #462: `self_adjoint_to_standard_in_place` allocates nothing on the heap once
//! the caller's `MemStack` is sized by its scratch query. The allocator counts
//! every allocation of the counting thread, so the call is `Par::Seq`.
#![cfg(feature = "std")]
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::gevd::{
	self_adjoint_to_standard_in_place,
	self_adjoint_to_standard_in_place_scratch,
};
use colmat::traits::ComplexField;
use colmat::{Mat, Par, c32, c64};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;
thread_local! {
	static COUNTING: Cell<bool> = const { Cell::new(false) };
	static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn count() {
	if COUNTING.with(Cell::get) {
		ALLOCATIONS.with(|c| c.set(c.get() + 1));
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

fn allocations<T: ComplexField>(n: usize) -> usize {
	let mut a = Mat::<T>::identity(n, n);
	let l = Mat::<T>::identity(n, n);
	let mut mem = MemBuffer::new(self_adjoint_to_standard_in_place_scratch::<T>(
		n,
		Par::Seq.shape(),
	));
	let mut run = || {
		self_adjoint_to_standard_in_place(
			a.as_mut(),
			l.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem),
		)
	};
	run(); // warm-up: first-use allocations are not the call's
	ALLOCATIONS.with(|c| c.set(0));
	COUNTING.with(|c| c.set(true));
	run();
	COUNTING.with(|c| c.set(false));
	ALLOCATIONS.with(Cell::get)
}

#[test]
fn allocates_nothing() {
	for n in [0, 1, 2, 64, 65, 300, 700] {
		assert_eq!(allocations::<f32>(n), 0, "f32 n = {n}");
		assert_eq!(allocations::<f64>(n), 0, "f64 n = {n}");
		assert_eq!(allocations::<c32>(n), 0, "c32 n = {n}");
		assert_eq!(allocations::<c64>(n), 0, "c64 n = {n}");
	}
}

//! A large `Mat::zeros` buffer of a native scalar is over-allocated at a small
//! alignment and its pointer aligned up inside the allocation
//! (tensor4all/colmat-rs#342). This binary's global allocator checks that every
//! large allocation is freed with exactly the pointer and layout it was
//! allocated with, so a matrix freed through its aligned pointer, or with the
//! aligned layout, fails here instead of being undefined behavior.
//!
//! One test in its own binary: the allocator's records are global.

use colmat::traits::ComplexField;
use colmat::{Mat, c32, c64};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::SeqCst;

/// allocations at least this large are recorded; every matrix below is larger
const TRACKED_MIN: usize = 16 * 1024;
const SLOTS: usize = 256;

static BASE: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static SIZE: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static ALIGN: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
/// frees whose pointer or layout did not match an allocation, plus records
/// that did not fit in the table
static MISMATCHES: AtomicUsize = AtomicUsize::new(0);
static ZEROED: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);

struct Checked;

fn record(ptr: *mut u8, layout: Layout) {
	if ptr.is_null() || layout.size() < TRACKED_MIN {
		return;
	}
	for i in 0..SLOTS {
		if BASE[i]
			.compare_exchange(0, ptr.addr(), SeqCst, SeqCst)
			.is_ok()
		{
			SIZE[i].store(layout.size(), SeqCst);
			ALIGN[i].store(layout.align(), SeqCst);
			return;
		}
	}
	MISMATCHES.fetch_add(1, SeqCst);
}

unsafe impl GlobalAlloc for Checked {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		let ptr = unsafe { System.alloc(layout) };
		record(ptr, layout);
		ptr
	}

	unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
		let ptr = unsafe { System.alloc_zeroed(layout) };
		if layout.size() >= TRACKED_MIN {
			ZEROED.fetch_add(1, SeqCst);
		}
		record(ptr, layout);
		ptr
	}

	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		for i in 0..SLOTS {
			if BASE[i].load(SeqCst) == ptr.addr() {
				if SIZE[i].load(SeqCst) == layout.size()
					&& ALIGN[i].load(SeqCst) == layout.align()
				{
					BASE[i].store(0, SeqCst);
					FREED.fetch_add(1, SeqCst);
					unsafe { System.dealloc(ptr, layout) };
				} else {
					// leak it: passing a wrong layout on is the defect itself
					MISMATCHES.fetch_add(1, SeqCst);
				}
				return;
			}
		}
		if layout.size() >= TRACKED_MIN {
			// a large free of a pointer this allocator never returned, e.g. the
			// aligned pointer instead of the allocation's base
			MISMATCHES.fetch_add(1, SeqCst);
			return;
		}
		unsafe { System.dealloc(ptr, layout) };
	}
}

#[global_allocator]
static GLOBAL: Checked = Checked;

/// the recorded allocation that holds `ptr`: (base, size, align)
fn allocation_of(ptr: *const u8) -> Option<(usize, usize, usize)> {
	let addr = ptr.addr();
	(0..SLOTS).find_map(|i| {
		let base = BASE[i].load(SeqCst);
		let size = SIZE[i].load(SeqCst);
		(base != 0 && base <= addr && addr < base + size)
			.then(|| (base, size, ALIGN[i].load(SeqCst)))
	})
}

/// the size from which `Mat::zeros` over-allocates (`ZEROED_OVERALLOC_MIN_BYTES`)
const OVERALLOC_MIN: usize = 128 * 1024;

/// returns the offset of the matrix pointer inside its allocation, for a buffer
/// that was over-allocated
fn check<T: ComplexField + Copy>(m: usize, n: usize) -> Option<usize> {
	let one = T::one_impl();
	let mismatches = MISMATCHES.load(SeqCst);

	let zeroed = ZEROED.load(SeqCst);
	let freed = FREED.load(SeqCst);
	let a = Mat::<T>::zeros(m, n);
	assert!(ZEROED.load(SeqCst) == zeroed + 1);
	assert!(a.as_ptr().addr().is_multiple_of(64));
	let buffer = a.row_capacity() * n * core::mem::size_of::<T>();
	let (base, size, align) = allocation_of(a.as_ptr() as *const u8).unwrap();
	let offset = a.as_ptr().addr() - base;
	assert!(offset + buffer <= size);
	let realigned = if buffer >= OVERALLOC_MIN {
		// a large buffer: allocated at a small alignment, pointer aligned up
		assert!(align <= core::mem::align_of::<usize>());
		Some(offset)
	} else {
		// a smaller one: a plain allocation at the full alignment
		assert!(align == 64 && offset == 0 && size == buffer);
		None
	};
	drop(a);
	assert!(FREED.load(SeqCst) == freed + 1);

	// the other paths that free or move the buffer
	let b = Mat::<T>::zeros(m, n).into_shape(m, n);
	drop(b);
	let mut c = Mat::<T>::zeros(m, n);
	c.truncate(m / 2, n / 2);
	c.resize_with(m, n, |_, _| one);
	drop(c);
	let mut d = Mat::<T>::zeros(m, n);
	d.reserve(m + 3, n + 3);
	d.resize_with(m + 3, n + 3, |_, _| one);
	assert!(d[(m + 2, n + 2)] == one);
	drop(d);

	assert!(
		MISMATCHES.load(SeqCst) == mismatches,
		"a zeroed {m} x {n} matrix was freed with a pointer or layout it was \
		 not allocated with",
	);
	realigned
}

#[test]
fn zeros_frees_exactly_the_allocation_it_made() {
	let mut offsets = Vec::new();
	let mut plain = 0;
	// (8191, 3) and (4095, 3) straddle the 128 KiB threshold for the four types
	for (m, n) in [
		(4096, 4096),
		(16383, 3),
		(3, 20000),
		(1000, 1000),
		(8191, 3),
		(4095, 3),
	] {
		for offset in [
			check::<f32>(m, n),
			check::<f64>(m, n),
			check::<c32>(m, n),
			check::<c64>(m, n),
		] {
			match offset {
				Some(offset) => offsets.push(offset),
				None => plain += 1,
			}
		}
	}
	assert!(offsets.len() >= 16 && plain >= 1);
	// whether the pointer had to move depends on where the allocator puts the
	// block. glibc serves the 4096 x 4096 matrices with `mmap` and returns the
	// block 16 bytes past a page boundary, so there the pointers sit 48 bytes
	// into the allocation and the frees above went through realigned pointers.
	// other allocators may return 64-byte aligned blocks (macOS page-aligns
	// large ones), where the offset is 0; the exact-free check above holds
	// either way
	if cfg!(all(target_os = "linux", target_env = "gnu")) {
		assert!(
			offsets[..4].iter().all(|&offset| offset == 48),
			"{offsets:?}"
		);
	}
	assert!(MISMATCHES.load(SeqCst) == 0);
}

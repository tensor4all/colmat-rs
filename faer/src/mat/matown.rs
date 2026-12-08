use super::*;
use crate::internal_prelude::*;
use crate::{Idx, IdxInc, TryReserveError, assert};
use colmat_traits::ComplexField;
use core::alloc::Layout;
use dyn_stack::StackReq;
#[inline]
pub(crate) fn align_for(size: usize, align: usize, needs_drop: bool) -> usize {
	if needs_drop || !size.is_power_of_two() {
		align
	} else {
		Ord::max(align, 64)
	}
}
#[inline(never)]
unsafe fn noalias_annotate<T, Rows: Shape, Cols: Shape>(
	iter: &mut [core::mem::MaybeUninit<T>],
	new_nrows: IdxInc<Rows>,
	old_nrows: IdxInc<Rows>,
	f: &mut impl FnMut(Idx<Rows>, Idx<Cols>) -> T,
	j: Idx<Cols>,
) {
	// derive the raw pointer once: re-borrowing `iter` for every element would
	// invalidate the pointer held by `guard` under stacked borrows.
	let base = iter.as_mut_ptr() as *mut T;
	// the guard owns exactly the slots `[old_nrows, old_nrows + nrows)` of this
	// column, i.e. the new elements written so far. the old rows belong to the
	// matrix and must not be dropped here. `nrows` is bumped immediately after
	// each `write`, and nothing between the write and the bump can unwind, so
	// on a panic in `f` the guard describes exactly the initialised slots.
	let mut guard = DropCol {
		ptr: base.add(old_nrows.unbound()),
		nrows: 0,
	};
	for i in Rows::indices(old_nrows, new_nrows) {
		base.add(i.unbound()).write((*f)(i, j));
		guard.nrows += 1;
	}
	core::mem::forget(guard);
}
pub(crate) struct DropIter<I: Iterator>(pub I);
impl<I: Iterator> Drop for DropIter<I> {
	#[inline]
	fn drop(&mut self) {
		pub struct DropIterRetry<'a, I: Iterator>(pub &'a mut I);
		impl<I: Iterator> Drop for DropIterRetry<'_, I> {
			#[inline]
			fn drop(&mut self) {
				self.0.for_each(drop);
			}
		}
		let in_case_of_panic = DropIterRetry(&mut self.0);
		in_case_of_panic.0.for_each(drop);
		core::mem::forget(in_case_of_panic);
	}
}
extern crate alloc;
/// alignment of an over-allocated zeroed buffer (see
/// `RawMatUnit::try_with_capacity`); `align_of::<usize>()` is at most std's
/// `MIN_ALIGN` on every target
const ZEROED_BASE_ALIGN: usize = core::mem::align_of::<usize>();
/// smallest zeroed buffer, in bytes, that is over-allocated to reach `calloc`.
/// below it the memory comes from the allocator's heap, not from fresh pages
/// (128 KiB is glibc's default mmap threshold), so `calloc` writes the zeros
/// anyway and the extra `align - ZEROED_BASE_ALIGN` bytes would buy nothing;
/// such buffers use `alloc_zeroed` at the full alignment instead
const ZEROED_OVERALLOC_MIN_BYTES: usize = 128 * 1024;
struct RawMatUnit<T> {
	ptr: NonNull<T>,
	row_capacity: usize,
	col_capacity: usize,
	// the allocation starts `alloc_offset` bytes before `ptr` and has the size
	// and alignment of `layout`; the offset is nonzero only for a large zeroed
	// buffer that was over-allocated to keep `calloc`, see `try_with_capacity`
	layout: StackReq,
	alloc_offset: usize,
	__marker: PhantomData<T>,
}
struct RawMat<T> {
	ptr: NonNull<T>,
	row_capacity: usize,
	col_capacity: usize,
	layout: StackReq,
	alloc_offset: usize,
	__marker: PhantomData<T>,
}
impl<T> RawMatUnit<T> {
	/// with `zeroed`, every byte of the buffer is zero and comes from
	/// `alloc_zeroed`
	fn try_with_capacity(
		mut row_capacity: usize,
		col_capacity: usize,
		zeroed: bool,
	) -> Result<Self, TryReserveError> {
		let size = core::mem::size_of::<T>();
		let prev_align = core::mem::align_of::<T>();
		let align = align_for(size, prev_align, core::mem::needs_drop::<T>());
		// rows are padded so that the byte stride `row_capacity * size` is a
		// multiple of `align`; a zero-sized element has a zero stride, so there
		// is nothing to pad and `align / size` is undefined
		if size > 0 && align > size {
			row_capacity = row_capacity
				.msrv_checked_next_multiple_of(align / size)
				.ok_or(TryReserveError::CapacityOverflow)?;
		}
		let size = size
			.checked_mul(row_capacity)
			.and_then(|size| size.checked_mul(col_capacity))
			.ok_or(TryReserveError::CapacityOverflow)?;
		let layout;
		let mut alloc_offset = 0;
		let ptr = if size == 0 {
			layout = StackReq::empty();
			core::ptr::null_mut::<u8>().wrapping_add(align)
		} else if zeroed
			&& align > ZEROED_BASE_ALIGN
			&& size >= ZEROED_OVERALLOC_MIN_BYTES
		{
			// std's `System::alloc_zeroed` calls `calloc`, which hands out fresh
			// zero pages for a large size without writing them, only when the
			// alignment is at most `MIN_ALIGN` (16 on x86_64 and aarch64);
			// otherwise it allocates and writes every byte, so the whole buffer
			// becomes resident. so allocate `align - ZEROED_BASE_ALIGN` more
			// bytes at that small alignment and align the pointer up inside the
			// allocation (tensor4all/colmat-rs#342)
			let base_size = size
				.checked_add(align - ZEROED_BASE_ALIGN)
				.ok_or(TryReserveError::CapacityOverflow)?;
			let base_layout =
				Layout::from_size_align(base_size, ZEROED_BASE_ALIGN)
					.map_err(|_| TryReserveError::CapacityOverflow)?;
			layout = StackReq::new_aligned::<u8>(
				base_layout.size(),
				base_layout.align(),
			);
			let base = unsafe { alloc::alloc::alloc_zeroed(base_layout) };
			if base.is_null() {
				return Err(TryReserveError::AllocError {
					layout: base_layout,
				});
			}
			// `base` is a multiple of `ZEROED_BASE_ALIGN` and both alignments
			// are powers of two, so the next multiple of `align` is at most
			// `align - ZEROED_BASE_ALIGN` bytes ahead and `size` bytes from it
			// stay inside the allocation
			alloc_offset = base.addr().wrapping_neg() & (align - 1);
			unsafe { base.add(alloc_offset) }
		} else {
			let new_layout = Layout::from_size_align(size, align)
				.map_err(|_| TryReserveError::CapacityOverflow)?;
			layout = StackReq::new_aligned::<u8>(
				new_layout.size(),
				new_layout.align(),
			);
			let ptr = unsafe {
				if zeroed {
					alloc::alloc::alloc_zeroed(new_layout)
				} else {
					alloc::alloc::alloc(new_layout)
				}
			};
			if ptr.is_null() {
				return Err(TryReserveError::AllocError { layout: new_layout });
			}
			ptr
		};
		let ptr = ptr as *mut T;
		Ok(Self {
			ptr: unsafe { NonNull::new_unchecked(ptr) },
			row_capacity,
			col_capacity,
			layout,
			alloc_offset,
			__marker: PhantomData,
		})
	}

	fn into_raw_parts(self) -> (NonNull<T>, usize, usize, StackReq, usize) {
		let this = core::mem::ManuallyDrop::new(self);
		(
			this.ptr,
			this.row_capacity,
			this.col_capacity,
			this.layout,
			this.alloc_offset,
		)
	}
}
impl<T> Drop for RawMatUnit<T> {
	#[inline]
	fn drop(&mut self) {
		if self.layout.size_bytes() > 0 {
			unsafe {
				alloc::alloc::dealloc(
					(self.ptr.as_ptr() as *mut u8)
						.wrapping_sub(self.alloc_offset),
					Layout::from_size_align_unchecked(
						self.layout.size_bytes(),
						self.layout.align_bytes(),
					),
				)
			};
		}
	}
}
impl<T> RawMat<T> {
	#[inline]
	fn try_with_capacity(
		row_capacity: usize,
		col_capacity: usize,
	) -> Result<Self, TryReserveError> {
		Self::try_alloc(row_capacity, col_capacity, false)
	}

	/// same as [`Self::try_with_capacity`], with every byte of the buffer zero
	#[inline]
	fn try_with_capacity_zeroed(
		row_capacity: usize,
		col_capacity: usize,
	) -> Result<Self, TryReserveError> {
		Self::try_alloc(row_capacity, col_capacity, true)
	}

	#[cold]
	fn try_alloc(
		row_capacity: usize,
		col_capacity: usize,
		zeroed: bool,
	) -> Result<Self, TryReserveError> {
		let mut err = None;
		let alloc = {
			let alloc = RawMatUnit::<T>::try_with_capacity(
				row_capacity,
				col_capacity,
				zeroed,
			);
			if let Err(alloc_err) = &alloc {
				err = Some(*alloc_err);
			}
			alloc
		};
		if let Some(err) = err {
			return Err(err);
		}
		let layout;
		let row_capacity;
		let alloc_offset;
		let ptr = {
			let (ptr, new_row_capacity, _, unit_layout, unit_alloc_offset) =
				alloc.unwrap().into_raw_parts();
			row_capacity = new_row_capacity;
			layout = unit_layout;
			alloc_offset = unit_alloc_offset;
			ptr
		};
		Ok(Self {
			ptr,
			row_capacity,
			col_capacity,
			layout,
			alloc_offset,
			__marker: PhantomData,
		})
	}

	#[cold]
	fn do_reserve_with(
		&mut self,
		nrows: usize,
		ncols: usize,
		new_row_capacity: usize,
		new_col_capacity: usize,
	) -> Result<(), TryReserveError> {
		let old_row_capacity = self.row_capacity;
		let size = core::mem::size_of::<T>();
		let new = Self::try_with_capacity(new_row_capacity, new_col_capacity)?;
		let new_row_capacity = new.row_capacity;
		unsafe fn move_mat(
			mut new: *mut u8,
			mut old: *const u8,
			col_bytes: usize,
			ncols: usize,
			new_byte_stride: isize,
			old_byte_stride: isize,
		) {
			for _ in 0..ncols {
				core::ptr::copy_nonoverlapping(old, new, col_bytes);
				new = new.wrapping_offset(new_byte_stride);
				old = old.wrapping_offset(old_byte_stride);
			}
		}
		{
			let new = new.ptr;
			let old = self.ptr;
			let new = new.as_ptr() as *mut u8;
			let old = old.as_ptr() as *const u8;
			unsafe {
				move_mat(
					new,
					old,
					nrows * size,
					ncols,
					(new_row_capacity * size) as isize,
					(old_row_capacity * size) as isize,
				)
			};
		};
		*self = new;
		Ok(())
	}

	fn try_reserve(
		&mut self,
		nrows: usize,
		ncols: usize,
		new_row_capacity: usize,
		new_col_capacity: usize,
	) -> Result<(), TryReserveError> {
		let new_row_capacity = Ord::max(new_row_capacity, nrows);
		let new_col_capacity = Ord::max(new_col_capacity, ncols);
		if new_row_capacity > self.row_capacity
			|| new_col_capacity > self.col_capacity
		{
			self.do_reserve_with(
				nrows,
				ncols,
				new_row_capacity,
				new_col_capacity,
			)?
		}
		Ok(())
	}
}
impl<T> Drop for RawMat<T> {
	fn drop(&mut self) {
		let ptr = self.ptr;
		drop(RawMatUnit {
			ptr,
			row_capacity: self.row_capacity,
			col_capacity: self.col_capacity,
			layout: self.layout,
			alloc_offset: self.alloc_offset,
			__marker: PhantomData,
		});
	}
}
/// see [`super::Mat`]
pub struct Own<T, Rows: Shape = usize, Cols: Shape = usize> {
	raw: RawMat<T>,
	nrows: Rows,
	ncols: Cols,
}
unsafe impl<T: Send, Rows: Shape, Cols: Shape> Send for Own<T, Rows, Cols> {}
unsafe impl<T: Sync, Rows: Shape, Cols: Shape> Sync for Own<T, Rows, Cols> {}
pub(crate) struct DropCol<T> {
	ptr: *mut T,
	nrows: usize,
}
pub(crate) struct DropMat<T> {
	ptr: *mut T,
	nrows: usize,
	ncols: usize,
	byte_col_stride: usize,
}
impl<T> Drop for DropCol<T> {
	#[inline]
	fn drop(&mut self) {
		if const { core::mem::needs_drop::<T>() } {
			unsafe {
				let slice =
					core::slice::from_raw_parts_mut(self.ptr, self.nrows);
				core::ptr::drop_in_place(slice);
			}
		}
	}
}
impl<T> Drop for DropMat<T> {
	#[inline]
	fn drop(&mut self) {
		if const { core::mem::needs_drop::<T>() } {
			let mut ptr = self.ptr;
			let nrows = self.nrows;
			let byte_col_stride = self.byte_col_stride;
			if nrows > 0 {
				DropIter((0..self.ncols).map(|_| {
					// advance *before* dropping: if an element's `Drop`
					// panics, `DropIter` resumes with the next column and must
					// not visit this one again (the slice drop glue has
					// already dropped the rest of this column).
					let col = ptr;
					ptr = ptr.wrapping_byte_add(byte_col_stride);
					DropCol { ptr: col, nrows };
				}));
			}
		}
	}
}
impl<T, Rows: Shape, Cols: Shape> Drop for Own<T, Rows, Cols> {
	#[inline]
	fn drop(&mut self) {
		if const { core::mem::needs_drop::<T>() }
			&& self.nrows.unbound() > 0
			&& self.ncols.unbound() > 0
		{
			let size = core::mem::size_of::<T>();
			let ptr = self.raw.ptr.as_ptr();
			let row_capacity = self.raw.row_capacity;
			let stride = row_capacity * size;
			drop(DropMat {
				ptr,
				nrows: self.nrows.unbound(),
				ncols: self.ncols.unbound(),
				byte_col_stride: stride,
			})
		}
	}
}
impl<T> Mat<T> {
	#[allow(clippy::new_without_default)] // adding `Default` would add public API; the fork keeps upstream surface only
	/// returns an empty matrix of dimension `0×0`.
	#[inline]
	pub const fn new() -> Self {
		Self(Own {
			raw: RawMat {
				ptr: NonNull::dangling(),
				row_capacity: 0,
				col_capacity: 0,
				layout: StackReq::EMPTY,
				alloc_offset: 0,
				__marker: PhantomData,
			},
			nrows: 0,
			ncols: 0,
		})
	}

	/// reserves the minimum capacity for `row_capacity` rows and `col_capacity`
	/// columns without reallocating. does nothing if the capacity is already
	/// sufficient
	#[track_caller]
	pub fn with_capacity(row_capacity: usize, col_capacity: usize) -> Self {
		let mut me = Self::new();
		me.reserve(row_capacity, col_capacity);
		me
	}
}
impl<T, Rows: Shape, Cols: Shape> Mat<T, Rows, Cols> {
	unsafe fn init_with(
		ptr: *mut T,
		old_nrows: IdxInc<Rows>,
		old_ncols: IdxInc<Cols>,
		new_nrows: IdxInc<Rows>,
		new_ncols: IdxInc<Cols>,
		row_capacity: usize,
		f: &mut impl FnMut(Idx<Rows>, Idx<Cols>) -> T,
	) {
		let stride = row_capacity;
		let mut ptr = ptr.wrapping_add(stride * old_ncols.unbound());
		// on a panic in `f` this guard drops the new elements of the columns
		// completed so far (rows `[old_nrows, new_nrows)`); the partially
		// written column is dropped by `noalias_annotate`'s own guard. the old
		// rows are never touched.
		let mut col_guard = DropMat {
			ptr: ptr.wrapping_add(old_nrows.unbound()),
			nrows: new_nrows.unbound() - old_nrows.unbound(),
			ncols: 0,
			byte_col_stride: stride * core::mem::size_of::<T>(),
		};
		for j in Cols::indices(old_ncols, new_ncols) {
			let old = ptr;
			noalias_annotate::<T, Rows, Cols>(
				core::slice::from_raw_parts_mut(
					ptr as *mut _,
					new_nrows.unbound(),
				),
				new_nrows,
				old_nrows,
				f,
				j,
			);
			col_guard.ncols += 1;
			ptr = old.wrapping_add(stride);
		}
		core::mem::forget(col_guard);
	}

	/// returns a new matrix with dimensions `(nrows, ncols)`, filled with the
	/// provided function
	pub fn from_fn(
		nrows: Rows,
		ncols: Cols,
		f: impl FnMut(Idx<Rows>, Idx<Cols>) -> T,
	) -> Self {
		unsafe {
			let raw = RawMat::<T>::try_with_capacity(
				nrows.unbound(),
				ncols.unbound(),
			)
			.unwrap();
			let ptr = raw.ptr.as_ptr();
			Self::init_with(
				ptr,
				Rows::start(),
				Cols::start(),
				nrows.end(),
				ncols.end(),
				raw.row_capacity,
				&mut { f },
			);
			Self(Own { raw, nrows, ncols })
		}
	}

	/// returns a new matrix with dimensions `(nrows, ncols)`, filled with zeros
	#[inline]
	pub fn zeros(nrows: Rows, ncols: Cols) -> Self
	where
		T: ComplexField,
	{
		// `ComplexField` is a public trait, so the all-zero bit pattern is only
		// known to be `zero_impl()` for the native scalars (the same flags
		// `dispatch!` trusts before it transmutes); other scalars keep the
		// element-wise path
		if const {
			T::IS_NATIVE_F32
				|| T::IS_NATIVE_F64
				|| T::IS_NATIVE_C32
				|| T::IS_NATIVE_C64
		} {
			unsafe { Self::zeroed(nrows, ncols) }
		} else {
			Self::from_fn(nrows, ncols, |_, _| T::zero_impl())
		}
	}

	/// returns a new matrix with dimensions `(nrows, ncols)` whose buffer, row
	/// padding included, is all zero bytes (tensor4all/colmat-rs#258, #342)
	///
	/// # safety
	/// the all-zero bit pattern must be a valid `T`
	unsafe fn zeroed(nrows: Rows, ncols: Cols) -> Self {
		// the allocator returns the memory already zeroed (`alloc_zeroed`), so
		// a large matrix can start on fresh pages that become resident only
		// when they are written
		let raw = RawMat::<T>::try_with_capacity_zeroed(
			nrows.unbound(),
			ncols.unbound(),
		)
		.unwrap();
		Self(Own { raw, nrows, ncols })
	}

	/// returns a new matrix with dimensions `(nrows, ncols)`, filled with ones
	#[inline]
	pub fn ones(nrows: Rows, ncols: Cols) -> Self
	where
		T: ComplexField,
	{
		Self::from_fn(nrows, ncols, |_, _| T::one_impl())
	}

	/// returns a new identity matrix, with ones on the diagonal and zeros
	/// everywhere else
	#[inline]
	pub fn identity(nrows: Rows, ncols: Cols) -> Self
	where
		T: ComplexField,
	{
		Self::from_fn(nrows, ncols, |i, j| {
			if i.unbound() == j.unbound() {
				T::one_impl()
			} else {
				T::zero_impl()
			}
		})
	}

	/// returns a new matrix with dimensions `(nrows, ncols)`, filled with
	/// `value`
	#[inline]
	pub fn full(nrows: Rows, ncols: Cols, value: T) -> Self
	where
		T: Clone,
	{
		Self::from_fn(nrows, ncols, |_, _| value.clone())
	}

	/// reserves the minimum capacity for `new_row_capacity` rows and
	/// `new_col_capacity` columns without reallocating, or returns an error in
	/// case of failure. does nothing if the capacity is already sufficient
	pub fn try_reserve(
		&mut self,
		new_row_capacity: usize,
		new_col_capacity: usize,
	) -> Result<(), TryReserveError> {
		self.0.raw.try_reserve(
			self.0.nrows.unbound(),
			self.0.ncols.unbound(),
			new_row_capacity,
			new_col_capacity,
		)
	}

	/// reserves the minimum capacity for `new_row_capacity` rows and
	/// `new_col_capacity` columns without reallocating. does nothing if the
	/// capacity is already sufficient
	#[track_caller]
	pub fn reserve(
		&mut self,
		new_row_capacity: usize,
		new_col_capacity: usize,
	) {
		self.try_reserve(new_row_capacity, new_col_capacity)
			.unwrap()
	}

	/// resizes the matrix in-place so that the new dimensions are `(new_nrows,
	/// new_ncols)`. new elements are created with the given function `f`, so
	/// that elements at index `(i, j)` are created by calling `f(i, j)`.
	///
	/// # panic safety
	/// `f` may panic at any element, and an element's `Drop` may panic while
	/// the matrix shrinks. on unwind every element is dropped exactly once and
	/// none is leaked or dropped twice: the elements of a partially built
	/// growth step are dropped, and the matrix keeps the elements it owned before
	/// the call. its dimensions are between `min(old, new)` and `new` in each
	/// direction (the shrink happens first, and a completed row growth is kept
	/// if the column growth then panics). the matrix stays valid and usable.
	pub fn resize_with(
		&mut self,
		new_nrows: Rows,
		new_ncols: Cols,
		f: impl FnMut(Idx<Rows>, Idx<Cols>) -> T,
	) {
		unsafe {
			let this = &mut *self;
			if new_nrows == this.0.nrows && new_ncols == this.0.ncols {
				return;
			}
			this.truncate(new_nrows, new_ncols);
			if new_nrows > this.0.nrows || new_ncols > this.0.ncols {
				this.reserve(new_nrows.unbound(), new_ncols.unbound());
			}
			let mut f = f;
			if new_nrows > this.0.nrows {
				Self::init_with(
					this.0.raw.ptr.as_ptr(),
					this.0.nrows.end(),
					Cols::start(),
					new_nrows.end(),
					this.0.ncols.end(),
					this.0.raw.row_capacity,
					&mut f,
				);
				this.0.nrows = new_nrows;
			}
			if new_ncols > this.0.ncols {
				Self::init_with(
					this.0.raw.ptr.as_ptr(),
					Rows::start(),
					this.0.ncols.end(),
					new_nrows.end(),
					new_ncols.end(),
					this.0.raw.row_capacity,
					&mut f,
				);
				this.0.ncols = new_ncols;
			}
		};
	}

	/// truncates the matrix so that its new dimensions are `new_nrows` and
	/// `new_ncols`. both of the new dimensions must be smaller than or equal
	/// to the current dimensions
	///
	/// # panics
	/// the function panics if any of the following conditions are violated:
	/// - `new_nrows > self.nrows()`
	/// - `new_ncols > self.ncols()`
	///
	/// # panic safety
	/// if an element's `Drop` panics, every removed element is still dropped
	/// exactly once and the matrix remains valid; it keeps the elements that
	/// were not removed (the column truncation is committed before the row
	/// truncation, so a panic in the first leaves the old row count).
	pub fn truncate(&mut self, new_nrows: Rows, new_ncols: Cols) {
		// the dimensions are committed *before* the tail is dropped: the
		// `DropMat` temporary owns the removed elements from that point on, so
		// if an element's `Drop` panics, the matrix no longer claims them and
		// they are dropped exactly once (by the guard's unwind path).
		if new_ncols < self.0.ncols {
			let stride = self.0.raw.row_capacity;
			let old_ncols = self.0.ncols.unbound();
			self.0.ncols = new_ncols;
			drop(DropMat {
				ptr: self
					.0
					.raw
					.ptr
					.as_ptr()
					.wrapping_add(stride * new_ncols.unbound()),
				nrows: self.0.nrows.unbound(),
				ncols: old_ncols - new_ncols.unbound(),
				byte_col_stride: stride * core::mem::size_of::<T>(),
			});
		}
		if new_nrows < self.0.nrows {
			let size = core::mem::size_of::<T>();
			let stride = size * self.0.raw.row_capacity;
			let old_nrows = self.0.nrows.unbound();
			self.0.nrows = new_nrows;
			drop(DropMat {
				ptr: self.0.raw.ptr.as_ptr().wrapping_add(new_nrows.unbound()),
				nrows: old_nrows - new_nrows.unbound(),
				ncols: self.0.ncols.unbound(),
				byte_col_stride: stride,
			});
		}
	}

	/// see [`MatRef::as_shape`]
	#[track_caller]
	pub fn into_shape<V: Shape, H: Shape>(
		self,
		nrows: V,
		ncols: H,
	) -> Mat<T, V, H> {
		assert!(all(
			self.nrows().unbound() == nrows.unbound(),
			self.ncols().unbound() == ncols.unbound()
		));
		let this = core::mem::ManuallyDrop::new(self);
		Mat {
			0: Own {
				raw: RawMat {
					ptr: this.0.raw.ptr,
					row_capacity: this.0.raw.row_capacity,
					col_capacity: this.0.raw.col_capacity,
					layout: this.0.raw.layout,
					alloc_offset: this.0.raw.alloc_offset,
					__marker: PhantomData,
				},
				nrows,
				ncols,
			},
		}
	}

	/// set the dimensions of the matrix.
	///
	/// # Safety
	/// the behavior is undefined if any of the following conditions are
	/// violated:
	/// - `nrows <= self.row_capacity()`
	/// - `ncols <= self.col_capacity()`
	/// - the elements that were previously out of bounds but are now in bounds
	///   must be
	///   initialized
	pub unsafe fn set_dims(&mut self, nrows: Rows, ncols: Cols) {
		self.0.nrows = nrows;
		self.0.ncols = ncols;
	}

	/// returns a reference to a slice over the column at the given index
	pub fn col_as_slice(&self, j: Idx<Cols>) -> &[T] {
		self.col(j).try_as_col_major().unwrap().as_slice()
	}

	/// returns a reference to a slice over the column at the given index
	pub fn col_as_slice_mut(&mut self, j: Idx<Cols>) -> &mut [T] {
		self.col_mut(j)
			.try_as_col_major_mut()
			.unwrap()
			.as_slice_mut()
	}
}
impl<T, Rows: Shape, Cols: Shape> Mat<T, Rows, Cols> {
	/// returns the allocated row capacity, in scalar elements per column.
	///
	/// this may exceed the requested minimum because of alignment padding.
	/// dimensions within both capacities can be reached without reallocating.
	///
	/// # Examples
	///
	/// ```
	/// use colmat::Mat;
	/// let mut matrix = Mat::<f64>::with_capacity(9, 3);
	/// let rows = matrix.row_capacity();
	/// let pointer = matrix.as_ptr();
	/// assert!(rows >= 9);
	/// matrix.resize_with(rows, 3, |_, _| 2.0);
	/// assert_eq!(matrix.as_ptr(), pointer);
	/// assert_eq!(matrix[(rows - 1, 2)], 2.0);
	/// ```
	#[inline]
	pub fn row_capacity(&self) -> usize {
		self.0.raw.row_capacity
	}

	/// returns the allocated column capacity.
	///
	/// dimensions within both capacities can be reached without reallocating.
	///
	/// # Examples
	///
	/// ```
	/// use colmat::Mat;
	/// let mut matrix = Mat::<f64>::with_capacity(3, 9);
	/// let cols = matrix.col_capacity();
	/// let pointer = matrix.as_ptr();
	/// assert!(cols >= 9);
	/// matrix.resize_with(3, cols, |_, _| 2.0);
	/// assert_eq!(matrix.as_ptr(), pointer);
	/// assert_eq!(matrix[(2, cols - 1)], 2.0);
	/// ```
	#[inline]
	pub fn col_capacity(&self) -> usize {
		self.0.raw.col_capacity
	}

	/// returns the number of rows of the matrix
	#[inline]
	pub fn nrows(&self) -> Rows {
		self.0.nrows
	}

	/// returns the number of columns of the matrix
	#[inline]
	pub fn ncols(&self) -> Cols {
		self.0.ncols
	}
}
impl<T: Clone, Rows: Shape, Cols: Shape> Clone for Own<T, Rows, Cols> {
	#[inline]
	fn clone(&self) -> Self {
		let __self__ = Mat::from_inner_ref(self);
		with_dim!(M, __self__.nrows().unbound());
		with_dim!(N, __self__.ncols().unbound());
		let this = __self__.as_ref().as_shape(M, N);
		Mat::from_fn(this.nrows(), this.ncols(), |i, j| this.at(i, j).clone())
			.into_shape(__self__.nrows(), __self__.ncols())
			.0
	}
}
impl<T: core::fmt::Debug, Rows: Shape, Cols: Shape> core::fmt::Debug
	for Own<T, Rows, Cols>
{
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		self.rb().fmt(f)
	}
}
impl<T, Rows: Shape, Cols: Shape> Mat<T, Rows, Cols> {
	/// returns a pointer to the matrix data
	#[inline(always)]
	pub fn as_ptr(&self) -> *const T {
		self.as_ref().as_ptr()
	}

	/// returns the number of rows and columns of the matrix
	#[inline(always)]
	pub fn shape(&self) -> (Rows, Cols) {
		(self.nrows(), self.ncols())
	}

	/// returns the row stride of the matrix, specified in number of elements,
	/// not in bytes
	#[inline(always)]
	pub fn row_stride(&self) -> isize {
		1
	}

	/// returns the column stride of the matrix, specified in number of
	/// elements, not in bytes
	#[inline(always)]
	pub fn col_stride(&self) -> isize {
		self.0.raw.row_capacity as isize
	}

	#[inline]
	pub fn map<U>(&self, f: impl Fn(&T) -> U) -> Mat<U, Rows, Cols> {
		self.rb().map(f)
	}

	#[inline]
	pub fn for_each(&self, f: impl Fn(&T)) {
		self.rb().for_each(f)
	}

	#[inline]
	pub fn map_mut<U>(
		&mut self,
		f: impl FnMut(&mut T) -> U,
	) -> Mat<U, Rows, Cols> {
		self.rb_mut().map_mut(f)
	}

	#[inline]
	pub fn for_each_mut(&mut self, f: impl FnMut(&mut T)) {
		self.rb_mut().for_each_mut(f)
	}

	/// returns a raw pointer to the element at the given index
	#[inline(always)]
	pub fn ptr_at(&self, row: IdxInc<Rows>, col: IdxInc<Cols>) -> *const T {
		self.as_ref().ptr_at(row, col)
	}

	/// returns a raw pointer to the element at the given index, assuming the
	/// provided index is within the matrix bounds
	///
	/// # Safety
	/// the behavior is undefined if any of the following conditions are
	/// violated:
	/// * `row < self.nrows()`
	/// * `col < self.ncols()`
	#[inline(always)]
	#[track_caller]
	pub unsafe fn ptr_inbounds_at(
		&self,
		row: Idx<Rows>,
		col: Idx<Cols>,
	) -> *const T {
		self.as_ref().ptr_inbounds_at(row, col)
	}

	#[allow(clippy::type_complexity)] // faer signature shape, kept explicit to match upstream
	#[inline]
	#[track_caller]
	/// see [`MatRef::split_at`]
	pub fn split_at(
		&self,
		row: IdxInc<Rows>,
		col: IdxInc<Cols>,
	) -> (
		MatRef<'_, T, usize, usize>,
		MatRef<'_, T, usize, usize>,
		MatRef<'_, T, usize, usize>,
		MatRef<'_, T, usize, usize>,
	) {
		self.as_ref().split_at(row, col)
	}

	#[inline]
	#[track_caller]
	/// see [`MatRef::split_at_row`]
	pub fn split_at_row(
		&self,
		row: IdxInc<Rows>,
	) -> (MatRef<'_, T, usize, Cols>, MatRef<'_, T, usize, Cols>) {
		self.as_ref().split_at_row(row)
	}

	#[inline]
	#[track_caller]
	/// see [`MatRef::split_at_col`]
	pub fn split_at_col(
		&self,
		col: IdxInc<Cols>,
	) -> (MatRef<'_, T, Rows, usize>, MatRef<'_, T, Rows, usize>) {
		self.as_ref().split_at_col(col)
	}

	#[inline(always)]
	/// see [`MatRef::transpose`]
	pub fn transpose(&self) -> MatRef<'_, T, Cols, Rows> {
		self.as_ref().transpose()
	}

	#[inline(always)]
	/// see [`MatRef::conjugate`]
	pub fn conjugate(&self) -> MatRef<'_, T::Conj, Rows, Cols>
	where
		T: Conjugate,
	{
		self.as_ref().conjugate()
	}

	#[inline(always)]
	/// see [`MatRef::canonical`]
	pub fn canonical(&self) -> MatRef<'_, T::Canonical, Rows, Cols>
	where
		T: Conjugate,
	{
		self.as_ref().canonical()
	}

	#[inline(always)]
	/// see [`MatRef::adjoint`]
	pub fn adjoint(&self) -> MatRef<'_, T::Conj, Cols, Rows>
	where
		T: Conjugate,
	{
		self.as_ref().adjoint()
	}

	#[inline]
	/// see [`MatRef::reverse_rows`]
	pub fn reverse_rows(&self) -> MatRef<'_, T, Rows, Cols> {
		self.as_ref().reverse_rows()
	}

	#[inline]
	/// see [`MatRef::reverse_cols`]
	pub fn reverse_cols(&self) -> MatRef<'_, T, Rows, Cols> {
		self.as_ref().reverse_cols()
	}

	#[inline]
	/// see [`MatRef::reverse_rows_and_cols`]
	pub fn reverse_rows_and_cols(&self) -> MatRef<'_, T, Rows, Cols> {
		self.as_ref().reverse_rows_and_cols()
	}

	#[inline]
	/// see [`MatRef::submatrix`]
	pub fn submatrix<V: Shape, H: Shape>(
		&self,
		row_start: IdxInc<Rows>,
		col_start: IdxInc<Cols>,
		nrows: V,
		ncols: H,
	) -> MatRef<'_, T, V, H> {
		self.as_ref().submatrix(row_start, col_start, nrows, ncols)
	}

	#[inline]
	/// see [`MatRef::subrows`]
	pub fn subrows<V: Shape>(
		&self,
		row_start: IdxInc<Rows>,
		nrows: V,
	) -> MatRef<'_, T, V, Cols> {
		self.as_ref().subrows(row_start, nrows)
	}

	#[inline]
	/// see [`MatRef::subcols`]
	pub fn subcols<H: Shape>(
		&self,
		col_start: IdxInc<Cols>,
		ncols: H,
	) -> MatRef<'_, T, Rows, H> {
		self.as_ref().subcols(col_start, ncols)
	}

	#[inline]
	/// see [`MatRef::as_shape`]
	pub fn as_shape<V: Shape, H: Shape>(
		&self,
		nrows: V,
		ncols: H,
	) -> MatRef<'_, T, V, H> {
		self.as_ref().as_shape(nrows, ncols)
	}

	#[inline]
	/// see [`MatRef::as_row_shape`]
	pub fn as_row_shape<V: Shape>(&self, nrows: V) -> MatRef<'_, T, V, Cols> {
		self.as_ref().as_row_shape(nrows)
	}

	#[inline]
	/// see [`MatRef::as_col_shape`]
	pub fn as_col_shape<H: Shape>(&self, ncols: H) -> MatRef<'_, T, Rows, H> {
		self.as_ref().as_col_shape(ncols)
	}

	#[inline]
	/// see [`MatRef::as_dyn_stride`]
	pub fn as_dyn_stride(&self) -> MatRef<'_, T, Rows, Cols, isize, isize> {
		self.as_ref().as_dyn_stride()
	}

	#[inline]
	/// see [`MatRef::as_dyn`]
	pub fn as_dyn(&self) -> MatRef<'_, T, usize, usize> {
		self.as_ref().as_dyn()
	}

	#[inline]
	/// see [`MatRef::as_dyn_rows`]
	pub fn as_dyn_rows(&self) -> MatRef<'_, T, usize, Cols> {
		self.as_ref().as_dyn_rows()
	}

	#[inline]
	/// see [`MatRef::as_dyn_cols`]
	pub fn as_dyn_cols(&self) -> MatRef<'_, T, Rows, usize> {
		self.as_ref().as_dyn_cols()
	}

	#[inline]
	/// see [`MatRef::row`]
	pub fn row(&self, i: Idx<Rows>) -> RowRef<'_, T, Cols> {
		self.as_ref().row(i)
	}

	#[inline]
	#[track_caller]
	/// see [`MatRef::col`]
	pub fn col(&self, j: Idx<Cols>) -> ColRef<'_, T, Rows> {
		self.as_ref().col(j)
	}

	#[inline]
	/// see [`MatRef::col_iter`]
	pub fn col_iter(
		&self,
	) -> impl '_ + ExactSizeIterator + DoubleEndedIterator<Item = ColRef<'_, T, Rows>>
	{
		self.as_ref().col_iter()
	}

	#[inline]
	/// see [`MatRef::row_iter`]
	pub fn row_iter(
		&self,
	) -> impl '_ + ExactSizeIterator + DoubleEndedIterator<Item = RowRef<'_, T, Cols>>
	{
		self.as_ref().row_iter()
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatRef::par_col_iter`]
	pub fn par_col_iter(
		&self,
	) -> impl '_ + rayon::iter::IndexedParallelIterator<Item = ColRef<'_, T, Rows>>
	where
		T: Sync,
	{
		self.as_ref().par_col_iter()
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatRef::par_row_iter`]
	pub fn par_row_iter(
		&self,
	) -> impl '_ + rayon::iter::IndexedParallelIterator<Item = RowRef<'_, T, Cols>>
	where
		T: Sync,
	{
		self.as_ref().par_row_iter()
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatRef::par_col_chunks`]
	pub fn par_col_chunks(
		&self,
		chunk_size: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatRef<'_, T, Rows, usize>,
	>
	where
		T: Sync,
	{
		self.as_ref().par_col_chunks(chunk_size)
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatRef::par_col_partition`]
	pub fn par_col_partition(
		&self,
		count: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatRef<'_, T, Rows, usize>,
	>
	where
		T: Sync,
	{
		self.as_ref().par_col_partition(count)
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatRef::par_row_chunks`]
	pub fn par_row_chunks(
		&self,
		chunk_size: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatRef<'_, T, usize, Cols>,
	>
	where
		T: Sync,
	{
		self.as_ref().par_row_chunks(chunk_size)
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatRef::par_row_partition`]
	pub fn par_row_partition(
		&self,
		count: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatRef<'_, T, usize, Cols>,
	>
	where
		T: Sync,
	{
		self.as_ref().par_row_partition(count)
	}

	#[inline]
	/// see [`MatRef::try_as_col_major`]
	pub fn try_as_col_major(
		&self,
	) -> Option<MatRef<'_, T, Rows, Cols, ContiguousFwd>> {
		self.as_ref().try_as_col_major()
	}

	#[inline]
	/// see [`MatRef::try_as_row_major`]
	pub fn try_as_row_major(
		&self,
	) -> Option<MatRef<'_, T, Rows, Cols, isize, ContiguousFwd>> {
		self.as_ref().try_as_row_major()
	}

	#[track_caller]
	#[inline]
	/// see [`MatRef::get`]
	pub fn get<RowRange, ColRange>(
		&self,
		row: RowRange,
		col: ColRange,
	) -> <MatRef<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::Target
	where
		for<'a> MatRef<'a, T, Rows, Cols>: MatIndex<RowRange, ColRange>,
	{
		<MatRef<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::get(
			self.as_ref(),
			row,
			col,
		)
	}

	///
	/// # Safety
	/// the given ranges must be in bounds of the view.
	#[track_caller]
	#[inline]
	/// see [`MatRef::get_unchecked`]
	pub unsafe fn get_unchecked<RowRange, ColRange>(
		&self,
		row: RowRange,
		col: ColRange,
	) -> <MatRef<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::Target
	where
		for<'a> MatRef<'a, T, Rows, Cols>: MatIndex<RowRange, ColRange>,
	{
		unsafe {
			<MatRef<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::get_unchecked(self.as_ref(), row, col)
		}
	}

	#[track_caller]
	#[inline]
	/// see [`MatMut::get_mut`]
	pub fn get_mut<RowRange, ColRange>(
		&mut self,
		row: RowRange,
		col: ColRange,
	) -> <MatMut<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::Target
	where
		for<'a> MatMut<'a, T, Rows, Cols>: MatIndex<RowRange, ColRange>,
	{
		<MatMut<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::get(
			self.as_mut(),
			row,
			col,
		)
	}

	///
	/// # Safety
	/// the given ranges must be in bounds of the view and must not overlap any other live borrow of the same elements.
	#[track_caller]
	#[inline]
	/// see [`MatMut::get_mut_unchecked`]
	pub unsafe fn get_mut_unchecked<RowRange, ColRange>(
		&mut self,
		row: RowRange,
		col: ColRange,
	) -> <MatMut<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::Target
	where
		for<'a> MatMut<'a, T, Rows, Cols>: MatIndex<RowRange, ColRange>,
	{
		unsafe {
			<MatMut<'_, T, Rows, Cols> as MatIndex<RowRange, ColRange>>::get_unchecked(self.as_mut(), row, col)
		}
	}
}
impl<T, Rows: Shape, Cols: Shape> Mat<T, Rows, Cols> {
	#[inline(always)]
	/// returns a pointer to the matrix data
	pub fn as_ptr_mut(&mut self) -> *mut T {
		self.as_mut().as_ptr_mut()
	}

	#[inline(always)]
	/// returns a raw pointer to the element at the given index
	pub fn ptr_at_mut(
		&mut self,
		row: IdxInc<Rows>,
		col: IdxInc<Cols>,
	) -> *mut T {
		self.as_mut().ptr_at_mut(row, col)
	}

	#[inline(always)]
	#[track_caller]
	/// returns a raw pointer to the element at the given index, assuming the
	/// provided index is within the matrix bounds
	///
	/// # Safety
	/// the behavior is undefined if any of the following conditions are
	/// violated:
	/// * `row < self.nrows()`
	/// * `col < self.ncols()`
	pub unsafe fn ptr_inbounds_at_mut(
		&mut self,
		row: Idx<Rows>,
		col: Idx<Cols>,
	) -> *mut T {
		self.as_mut().ptr_inbounds_at_mut(row, col)
	}

	#[allow(clippy::type_complexity)] // faer signature shape, kept explicit to match upstream
	#[inline]
	#[track_caller]
	/// see [`MatMut::split_at_mut`]
	pub fn split_at_mut(
		&mut self,
		row: IdxInc<Rows>,
		col: IdxInc<Cols>,
	) -> (
		MatMut<'_, T, usize, usize>,
		MatMut<'_, T, usize, usize>,
		MatMut<'_, T, usize, usize>,
		MatMut<'_, T, usize, usize>,
	) {
		self.as_mut().split_at_mut(row, col)
	}

	#[inline]
	#[track_caller]
	/// see [`MatMut::split_at_row_mut`]
	pub fn split_at_row_mut(
		&mut self,
		row: IdxInc<Rows>,
	) -> (MatMut<'_, T, usize, Cols>, MatMut<'_, T, usize, Cols>) {
		self.as_mut().split_at_row_mut(row)
	}

	#[inline]
	#[track_caller]
	/// see [`MatMut::split_at_col_mut`]
	pub fn split_at_col_mut(
		&mut self,
		col: IdxInc<Cols>,
	) -> (MatMut<'_, T, Rows, usize>, MatMut<'_, T, Rows, usize>) {
		self.as_mut().split_at_col_mut(col)
	}

	#[inline(always)]
	/// see [`MatMut::transpose_mut`]
	pub fn transpose_mut(&mut self) -> MatMut<'_, T, Cols, Rows> {
		self.as_mut().transpose_mut()
	}

	#[inline(always)]
	/// see [`MatMut::conjugate_mut`]
	pub fn conjugate_mut(&mut self) -> MatMut<'_, T::Conj, Rows, Cols>
	where
		T: Conjugate,
	{
		self.as_mut().conjugate_mut()
	}

	#[inline(always)]
	/// see [`MatMut::canonical_mut`]
	pub fn canonical_mut(&mut self) -> MatMut<'_, T::Canonical, Rows, Cols>
	where
		T: Conjugate,
	{
		self.as_mut().canonical_mut()
	}

	#[inline(always)]
	/// see [`MatMut::adjoint_mut`]
	pub fn adjoint_mut(&mut self) -> MatMut<'_, T::Conj, Cols, Rows>
	where
		T: Conjugate,
	{
		self.as_mut().adjoint_mut()
	}

	#[inline]
	/// see [`MatMut::reverse_rows_mut`]
	pub fn reverse_rows_mut(&mut self) -> MatMut<'_, T, Rows, Cols> {
		self.as_mut().reverse_rows_mut()
	}

	#[inline]
	/// see [`MatMut::reverse_cols_mut`]
	pub fn reverse_cols_mut(&mut self) -> MatMut<'_, T, Rows, Cols> {
		self.as_mut().reverse_cols_mut()
	}

	#[inline]
	/// see [`MatMut::reverse_rows_and_cols_mut`]
	pub fn reverse_rows_and_cols_mut(&mut self) -> MatMut<'_, T, Rows, Cols> {
		self.as_mut().reverse_rows_and_cols_mut()
	}

	#[inline]
	/// see [`MatMut::submatrix_mut`]
	pub fn submatrix_mut<V: Shape, H: Shape>(
		&mut self,
		row_start: IdxInc<Rows>,
		col_start: IdxInc<Cols>,
		nrows: V,
		ncols: H,
	) -> MatMut<'_, T, V, H> {
		self.as_mut()
			.submatrix_mut(row_start, col_start, nrows, ncols)
	}

	#[inline]
	/// see [`MatMut::subrows_mut`]
	pub fn subrows_mut<V: Shape>(
		&mut self,
		row_start: IdxInc<Rows>,
		nrows: V,
	) -> MatMut<'_, T, V, Cols> {
		self.as_mut().subrows_mut(row_start, nrows)
	}

	#[inline]
	/// see [`MatMut::subcols_mut`]
	pub fn subcols_mut<H: Shape>(
		&mut self,
		col_start: IdxInc<Cols>,
		ncols: H,
	) -> MatMut<'_, T, Rows, H> {
		self.as_mut().subcols_mut(col_start, ncols)
	}

	#[inline]
	#[track_caller]
	/// see [`MatMut::as_shape_mut`]
	pub fn as_shape_mut<V: Shape, H: Shape>(
		&mut self,
		nrows: V,
		ncols: H,
	) -> MatMut<'_, T, V, H> {
		self.as_mut().as_shape_mut(nrows, ncols)
	}

	#[inline]
	/// see [`MatMut::as_row_shape_mut`]
	pub fn as_row_shape_mut<V: Shape>(
		&mut self,
		nrows: V,
	) -> MatMut<'_, T, V, Cols> {
		self.as_mut().as_row_shape_mut(nrows)
	}

	#[inline]
	/// see [`MatMut::as_col_shape_mut`]
	pub fn as_col_shape_mut<H: Shape>(
		&mut self,
		ncols: H,
	) -> MatMut<'_, T, Rows, H> {
		self.as_mut().as_col_shape_mut(ncols)
	}

	#[inline]
	/// see [`MatMut::as_dyn_stride_mut`]
	pub fn as_dyn_stride_mut(
		&mut self,
	) -> MatMut<'_, T, Rows, Cols, isize, isize> {
		self.as_mut().as_dyn_stride_mut()
	}

	#[inline]
	/// see [`MatMut::as_dyn_mut`]
	pub fn as_dyn_mut(&mut self) -> MatMut<'_, T, usize, usize> {
		self.as_mut().as_dyn_mut()
	}

	#[inline]
	/// see [`MatMut::as_dyn_rows_mut`]
	pub fn as_dyn_rows_mut(&mut self) -> MatMut<'_, T, usize, Cols> {
		self.as_mut().as_dyn_rows_mut()
	}

	#[inline]
	/// see [`MatMut::as_dyn_cols_mut`]
	pub fn as_dyn_cols_mut(&mut self) -> MatMut<'_, T, Rows, usize> {
		self.as_mut().as_dyn_cols_mut()
	}

	#[inline]
	/// see [`MatMut::row_mut`]
	pub fn row_mut(&mut self, i: Idx<Rows>) -> RowMut<'_, T, Cols> {
		self.as_mut().row_mut(i)
	}

	#[inline]
	/// see [`MatMut::col_mut`]
	pub fn col_mut(&mut self, j: Idx<Cols>) -> ColMut<'_, T, Rows> {
		self.as_mut().col_mut(j)
	}

	#[inline]
	/// see [`MatMut::col_iter_mut`]
	pub fn col_iter_mut(
		&mut self,
	) -> impl '_ + ExactSizeIterator + DoubleEndedIterator<Item = ColMut<'_, T, Rows>>
	{
		self.as_mut().col_iter_mut()
	}

	#[inline]
	/// see [`MatMut::row_iter_mut`]
	pub fn row_iter_mut(
		&mut self,
	) -> impl '_ + ExactSizeIterator + DoubleEndedIterator<Item = RowMut<'_, T, Cols>>
	{
		self.as_mut().row_iter_mut()
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatMut::par_col_iter_mut`]
	pub fn par_col_iter_mut(
		&mut self,
	) -> impl '_ + rayon::iter::IndexedParallelIterator<Item = ColMut<'_, T, Rows>>
	where
		T: Send,
	{
		self.as_mut().par_col_iter_mut()
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatMut::par_row_iter_mut`]
	pub fn par_row_iter_mut(
		&mut self,
	) -> impl '_ + rayon::iter::IndexedParallelIterator<Item = RowMut<'_, T, Cols>>
	where
		T: Send,
	{
		self.as_mut().par_row_iter_mut()
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatMut::par_col_chunks_mut`]
	pub fn par_col_chunks_mut(
		&mut self,
		chunk_size: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatMut<'_, T, Rows, usize>,
	>
	where
		T: Send,
	{
		self.as_mut().par_col_chunks_mut(chunk_size)
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatMut::par_col_partition_mut`]
	pub fn par_col_partition_mut(
		&mut self,
		count: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatMut<'_, T, Rows, usize>,
	>
	where
		T: Send,
	{
		self.as_mut().par_col_partition_mut(count)
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatMut::par_row_chunks_mut`]
	pub fn par_row_chunks_mut(
		&mut self,
		chunk_size: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatMut<'_, T, usize, Cols>,
	>
	where
		T: Send,
	{
		self.as_mut().par_row_chunks_mut(chunk_size)
	}

	#[inline]
	#[track_caller]
	#[cfg(feature = "rayon")]
	/// see [`MatMut::par_row_partition_mut`]
	pub fn par_row_partition_mut(
		&mut self,
		count: usize,
	) -> impl '_
	+ rayon::iter::IndexedParallelIterator<
		Item = MatMut<'_, T, usize, Cols>,
	>
	where
		T: Send,
	{
		self.as_mut().par_row_partition_mut(count)
	}

	#[allow(clippy::type_complexity)] // faer signature shape, kept explicit to match upstream
	#[inline]
	/// see [`MatMut::split_first_row_mut`]
	pub fn split_first_row_mut(
		&mut self,
	) -> Option<(RowMut<'_, T, Cols>, MatMut<'_, T, usize, Cols>)> {
		self.as_mut().split_first_row_mut()
	}

	#[inline]
	/// see [`MatMut::try_as_col_major_mut`]
	pub fn try_as_col_major_mut(
		&mut self,
	) -> Option<MatMut<'_, T, Rows, Cols, ContiguousFwd>> {
		self.as_mut().try_as_col_major_mut()
	}

	#[inline]
	/// see [`MatMut::try_as_row_major_mut`]
	pub fn try_as_row_major_mut(
		&mut self,
	) -> Option<MatMut<'_, T, Rows, Cols, isize, ContiguousFwd>> {
		self.as_mut().try_as_row_major_mut()
	}

	#[inline]
	#[track_caller]
	/// see [`MatMut::two_cols_mut`]
	pub fn two_cols_mut(
		&mut self,
		i0: Idx<Cols>,
		i1: Idx<Cols>,
	) -> (ColMut<'_, T, Rows>, ColMut<'_, T, Rows>) {
		self.as_mut().two_cols_mut(i0, i1)
	}

	#[inline]
	#[track_caller]
	/// see [`MatMut::two_rows_mut`]
	pub fn two_rows_mut(
		&mut self,
		i0: Idx<Rows>,
		i1: Idx<Rows>,
	) -> (RowMut<'_, T, Cols>, RowMut<'_, T, Cols>) {
		self.as_mut().two_rows_mut(i0, i1)
	}
}
impl<T, Dim: Shape> Mat<T, Dim, Dim> {
	#[inline]
	/// see [`MatRef::diagonal`]
	pub fn diagonal(&self) -> DiagRef<'_, T, Dim, isize> {
		self.as_ref().diagonal()
	}

	#[inline]
	/// see [`MatMut::diagonal_mut`]
	pub fn diagonal_mut(&mut self) -> DiagMut<'_, T, Dim, isize> {
		self.as_mut().diagonal_mut()
	}
}
impl<'short, T, Rows: Shape, Cols: Shape> Reborrow<'short>
	for Own<T, Rows, Cols>
{
	type Target = Ref<'short, T, Rows, Cols>;

	#[inline]
	fn rb(&'short self) -> Self::Target {
		Ref {
			imp: MatView {
				ptr: self.raw.ptr,
				nrows: self.nrows,
				ncols: self.ncols,
				row_stride: 1,
				col_stride: self.raw.row_capacity as isize,
			},
			__marker: PhantomData,
		}
	}
}
impl<'short, T, Rows: Shape, Cols: Shape> ReborrowMut<'short>
	for Own<T, Rows, Cols>
{
	type Target = Mut<'short, T, Rows, Cols>;

	#[inline]
	fn rb_mut(&'short mut self) -> Self::Target {
		Mut {
			imp: MatView {
				ptr: self.raw.ptr,
				nrows: self.nrows,
				ncols: self.ncols,
				row_stride: 1,
				col_stride: self.raw.row_capacity as isize,
			},
			__marker: PhantomData,
		}
	}
}
impl<T, Cols: Shape> Mat<T, usize, Cols> {
	/// inserts a row at the end of the matrix
	/// # panics
	/// The function panics if the number of columns in the row does not match
	/// the number of columns in the matrix
	pub fn push_row(&mut self, row: RowRef<'_, T, Cols>)
	where
		T: Clone,
	{
		self::assert!(
			self.ncols() == row.ncols(),
			"row ncols ({:?}) must match matrix ncols ({:?})",
			row.ncols(),
			self.ncols()
		);
		self.resize_with(self.nrows() + 1, self.ncols(), |_, j| row[j].clone());
	}
}
impl<T, Rows: Shape> Mat<T, Rows, usize> {
	/// inserts a col at the end of the matrix
	/// # panics
	/// The function panics if the number of rows in the col does not match the
	/// number of rows in the matrix
	pub fn push_col(&mut self, col: ColRef<'_, T, Rows>)
	where
		T: Clone,
	{
		self::assert!(
			self.nrows() == col.nrows(),
			"col nrows ({:?}) must match matrix nrows ({:?})",
			col.nrows(),
			self.nrows()
		);
		self.resize_with(self.nrows(), self.ncols() + 1, |i, _| col[i].clone());
	}
}
impl<T, Rows: Shape, Cols: Shape> Mat<T, Rows, Cols>
where
	T: RealField,
{
	/// see [MatRef::min]
	pub fn min(self) -> Option<T> {
		MatRef::internal_min(self.as_dyn())
	}

	/// see [MatRef::min]
	pub fn max(self) -> Option<T> {
		MatRef::internal_max(self.as_dyn())
	}
}
#[cfg(test)]
mod tests {
	use super::Mat;
	use crate::assert;
	#[test]
	fn test_resize() {
		let mut m = mat![
			[1.0, 2.0, 3.0],
			[4.0, 5.0, 6.0],
			[7.0, 8.0, 9.0],
			[10.0, 11.0, 12.0],
		];
		m.resize_with(m.nrows() + 1, m.ncols(), |_, _| 99.9);
		let target = mat![
			[1.0, 2.0, 3.0],
			[4.0, 5.0, 6.0],
			[7.0, 8.0, 9.0],
			[10.0, 11.0, 12.0],
			[99.9, 99.9, 99.9],
		];
		assert!(m == target);
	}
	#[test]
	fn test_resize_5() {
		let mut m = mat![
			[1.0, 2.0, 3.0],
			[4.0, 5.0, 6.0],
			[7.0, 8.0, 9.0],
			[10.0, 11.0, 12.0],
		];
		m.resize_with(m.nrows() + 5, m.ncols(), |_, _| 99.9);
		let target = mat![
			[1.0, 2.0, 3.0],
			[4.0, 5.0, 6.0],
			[7.0, 8.0, 9.0],
			[10.0, 11.0, 12.0],
			[99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9],
		];
		assert!(m == target);
	}
	#[test]
	fn test_resize_5_1() {
		let mut m = mat![
			[1.0, 2.0, 3.0],
			[4.0, 5.0, 6.0],
			[7.0, 8.0, 9.0],
			[10.0, 11.0, 12.0],
		];
		m.resize_with(m.nrows() + 5, m.ncols() + 1, |_, _| 99.9);
		let target = mat![
			[1.0, 2.0, 3.0, 99.9],
			[4.0, 5.0, 6.0, 99.9],
			[7.0, 8.0, 9.0, 99.9],
			[10.0, 11.0, 12.0, 99.9],
			[99.9, 99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9, 99.9],
			[99.9, 99.9, 99.9, 99.9],
		];
		assert!(m == target);
	}
	#[test]
	fn test_push_row() {
		let mut m = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0],];
		let row = row![10.0, 11.0, 12.0];
		m.push_row(row.as_ref());
		let target = mat![
			[1.0, 2.0, 3.0],
			[4.0, 5.0, 6.0],
			[7.0, 8.0, 9.0],
			[10.0, 11.0, 12.0],
		];
		assert!(m == target);
	}
	#[test]
	#[should_panic]
	fn test_push_row_panic() {
		let mut m = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0],];
		let row = row![10.0, 11.0, 12.0, 13.0];
		m.push_row(row.as_ref());
	}
	#[test]
	fn test_push_col() {
		let mut m = mat![[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0],];
		let col = col![4.0, 4.0, 4.0];
		m.push_col(col.as_ref());
		let target = mat![
			[1.0, 2.0, 3.0, 4.0],
			[1.0, 2.0, 3.0, 4.0],
			[1.0, 2.0, 3.0, 4.0],
		];
		assert!(m == target);
	}
	#[test]
	#[should_panic]
	fn test_push_col_panic() {
		let mut m = mat![[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0],];
		let col = col![4.0, 4.0, 4.0, 4.0];
		m.push_col(col.as_ref());
	}
	#[test]
	fn test_min() {
		use crate::Mat;
		let m = mat![[1.0, 5.0, 3.0], [4.0, 2.0, 9.0], [7.0, 8.0, 6.0],];
		assert_eq!(m.min(), Some(1.0));
		let empty: Mat<f64> = Mat::new();
		assert_eq!(empty.min(), None);
	}
	#[test]
	fn test_max() {
		use crate::Mat;
		let m = mat![[1.0, 5.0, 3.0], [4.0, 2.0, 9.0], [7.0, 8.0, 6.0],];
		assert_eq!(m.max(), Some(9.0));
		let empty: Mat<f64> = Mat::new();
		assert_eq!(empty.max(), None);
	}

	fn check_zeros<T: crate::traits::ComplexField + Copy>() {
		// row counts straddle the 64-byte row padding of every native scalar
		for (m, n) in [(0, 0), (0, 5), (5, 0), (1, 1), (3, 7), (17, 9), (64, 3)]
		{
			let mut a = Mat::<T>::zeros(m, n);
			assert!(a.shape() == (m, n));
			let zero = T::zero_impl();
			let zero_bytes = unsafe {
				core::slice::from_raw_parts(
					&zero as *const T as *const u8,
					core::mem::size_of::<T>(),
				)
			};
			for j in 0..n {
				for i in 0..m {
					let x = a[(i, j)];
					let bytes = unsafe {
						core::slice::from_raw_parts(
							&x as *const T as *const u8,
							core::mem::size_of::<T>(),
						)
					};
					// bitwise, so a `-0.0` would not pass
					assert!(bytes == zero_bytes);
				}
			}
			// the matrix stays a normal owned matrix: growing it keeps the
			// zeros and initializes only the new elements
			a.resize_with(m + 2, n + 1, |_, _| T::one_impl());
			for j in 0..n + 1 {
				for i in 0..m + 2 {
					let expected = if i < m && j < n {
						T::zero_impl()
					} else {
						T::one_impl()
					};
					assert!(a[(i, j)] == expected);
				}
			}
		}
	}
	#[test]
	fn test_zeros_native_bulk() {
		// tensor4all/colmat-rs#258: the native scalars take the bulk zero fill
		check_zeros::<f32>();
		check_zeros::<f64>();
		check_zeros::<crate::c32>();
		check_zeros::<crate::c64>();
	}
	#[test]
	fn test_zeros_non_native() {
		// scalars without a native flag keep the element-wise path
		check_zeros::<crate::fx128>();
		check_zeros::<num_complex::Complex<crate::fx128>>();
	}

	fn check_zeros_storage<T: crate::traits::ComplexField + Copy>() {
		let size = core::mem::size_of::<T>();
		let align = super::align_for(size, core::mem::align_of::<T>(), false);
		let zero = T::zero_impl();
		let one = T::one_impl();
		let min = super::ZEROED_OVERALLOC_MIN_BYTES;
		// which allocation `Mat::zeros` made for a buffer of `buffer` bytes: a
		// large one at a small alignment with the pointer aligned up inside it,
		// a small one plain at the full alignment
		let check_path = |a: &Mat<T>, buffer: usize| {
			let raw = &a.0.raw;
			if buffer >= min {
				assert!(raw.layout.align_bytes() == super::ZEROED_BASE_ALIGN);
				assert!(
					raw.layout.size_bytes()
						== buffer + align - super::ZEROED_BASE_ALIGN
				);
				assert!(raw.alloc_offset <= align - super::ZEROED_BASE_ALIGN);
			} else if buffer > 0 {
				assert!(raw.layout.align_bytes() == align);
				assert!(raw.layout.size_bytes() == buffer);
				assert!(raw.alloc_offset == 0);
			}
			// either way the pointer has the alignment of the other
			// constructors
			assert!(a.as_ptr().addr().is_multiple_of(align));
		};

		// small shapes, checked element by element
		for (m, n) in [
			(0, 0),
			(0, 5),
			(5, 0),
			(1, 1),
			(1, 1000),
			(1000, 1),
			(3, 7),
			(17, 9),
			(65, 2),
		] {
			let a = Mat::<T>::zeros(m, n);
			let buffer = a.row_capacity() * n * size;
			assert!(buffer < min);
			check_path(&a, buffer);
			// the row padding is zero as well
			let bytes = unsafe {
				core::slice::from_raw_parts(a.as_ptr() as *const u8, buffer)
			};
			assert!(bytes.iter().all(|&b| b == 0));
			drop(a);

			// `into_shape` rebuilds the owner field by field and must carry
			// the offset to the allocation along
			let b = Mat::<T>::zeros(m, n).into_shape(m, n);
			assert!(b.shape() == (m, n));
			drop(b);

			// shrinking and regrowing inside the capacity keeps the buffer
			let mut c = Mat::<T>::zeros(m, n);
			let ptr = c.as_ptr();
			c.truncate(m / 2, n / 2);
			c.resize_with(m, n, |_, _| one);
			assert!(c.as_ptr() == ptr);
			for j in 0..n {
				for i in 0..m {
					let expected =
						if i < m / 2 && j < n / 2 { zero } else { one };
					assert!(c[(i, j)] == expected);
				}
			}

			// `reserve` moves the zeros into a plain allocation and frees the
			// zeroed one
			let (m2, n2) = (m + 3, 2 * n + 1);
			let mut d = Mat::<T>::zeros(m, n);
			d.reserve(m2, n2);
			assert!(d.row_capacity() >= m2 && d.col_capacity() >= n2);
			assert!(d.shape() == (m, n));
			d.resize_with(m2, n2, |_, _| one);
			for j in 0..n2 {
				for i in 0..m2 {
					let expected = if i < m && j < n { zero } else { one };
					assert!(d[(i, j)] == expected);
				}
			}
		}

		// three columns whose buffer is just below and just above the
		// threshold (row padding adds at most `align / size - 1` rows). these
		// are large, so only sampled entries are read (Miri is slow per
		// element); every path that frees or moves the buffer still runs, and
		// `faer/tests/zeros_dealloc_layout.rs` checks each free natively
		let below = min / (3 * size) - align / size;
		let above = min.div_ceil(3 * size) + 1;
		for (m, large) in [(below, false), (above, true)] {
			let n = 3;
			let a = Mat::<T>::zeros(m, n);
			let buffer = a.row_capacity() * n * size;
			assert!((buffer >= min) == large);
			check_path(&a, buffer);
			assert!(a[(0, 0)] == zero && a[(m - 1, n - 1)] == zero);
			assert!(a[(m / 2, 1)] == zero);
			drop(a);

			let b = Mat::<T>::zeros(m, n).into_shape(m, n);
			drop(b);

			let mut d = Mat::<T>::zeros(m, n);
			d.reserve(m + 3, n + 1);
			assert!(d.shape() == (m, n));
			assert!(d[(0, 0)] == zero && d[(m - 1, n - 1)] == zero);
			drop(d);
		}
	}
	#[test]
	fn test_zeros_storage() {
		// tensor4all/colmat-rs#342: the native scalars' large zeros come from an
		// over-allocated `alloc_zeroed` buffer; Miri checks that every path that
		// frees it passes the allocation's own pointer and layout
		check_zeros_storage::<f32>();
		check_zeros_storage::<f64>();
		check_zeros_storage::<crate::c32>();
		check_zeros_storage::<crate::c64>();
	}

	#[test]
	fn test_drop() {
		use core::cell::Cell;
		const M: usize = 5;
		const N: usize = 7;

		#[derive(Clone)]
		struct PanicOnDrop<'a> {
			counter: &'a Cell<usize>,
		}

		impl Drop for PanicOnDrop<'_> {
			fn drop(&mut self) {
				self.counter.set(self.counter.get() + 1);
				if self.counter.get() == M * (N / 2) {
					panic!();
				}
			}
		}

		let counter = &Cell::new(0);
		std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			drop(Mat::full(M, N, PanicOnDrop { counter }))
		}))
		.unwrap_err();
		// matrix elements + init value
		assert!(counter.get() == M * N + 1);
	}

	/// drop-counting element: every created id must be dropped exactly once.
	mod panic_safety {
		use super::Mat;
		use std::cell::{Cell, RefCell};
		use std::panic::{AssertUnwindSafe, catch_unwind};
		use std::rc::Rc;

		#[derive(Default)]
		struct Ctx {
			created: Cell<u32>,
			dropped: RefCell<Vec<u32>>,
			/// panic in the `Drop` of the element dropped when this hits 0
			drop_countdown: Cell<Option<usize>>,
		}
		struct D(u32, Rc<Ctx>);
		impl D {
			fn new(ctx: &Rc<Ctx>) -> Self {
				let id = ctx.created.get();
				ctx.created.set(id + 1);
				D(id, ctx.clone())
			}
		}
		impl Drop for D {
			fn drop(&mut self) {
				self.1.dropped.borrow_mut().push(self.0);
				if let Some(n) = self.1.drop_countdown.get() {
					if n == 0 {
						self.1.drop_countdown.set(None);
						panic!("drop {}", self.0);
					}
					self.1.drop_countdown.set(Some(n - 1));
				}
			}
		}
		fn assert_each_dropped_once(ctx: &Ctx) {
			let mut d = ctx.dropped.borrow().clone();
			d.sort();
			let expected: Vec<u32> = (0..ctx.created.get()).collect();
			assert!(d == expected, "dropped {d:?}, created {expected:?}");
		}

		#[test]
		fn resize_with_panicking_callback_every_position() {
			// (old shape, new shape): grow rows, grow cols, both, and mixed
			// grow/shrink (the shrink runs first)
			let cases = [
				((2, 1), (4, 1)),
				((2, 3), (4, 3)),
				((3, 2), (3, 5)),
				((2, 2), (4, 5)),
				((4, 3), (2, 5)),
				((3, 3), (5, 1)),
				((0, 0), (3, 3)),
			];
			for ((r0, c0), (r1, c1)) in cases {
				let mut k = 0;
				loop {
					let ctx = Rc::new(Ctx::default());
					let mut m = Mat::from_fn(r0, c0, |_, _| D::new(&ctx));
					let mut calls = 0;
					let res = catch_unwind(AssertUnwindSafe(|| {
						m.resize_with(r1, c1, |_, _| {
							if calls == k {
								panic!("callback");
							}
							calls += 1;
							D::new(&ctx)
						})
					}));
					if res.is_ok() {
						// k is past the last call: nothing left to test
						assert!(m.nrows() == r1 && m.ncols() == c1);
						drop(m);
						assert_each_dropped_once(&ctx);
						break;
					}
					// the matrix is valid: each dimension is between the
					// truncated and the requested size (row growth is
					// committed before column growth begins)
					assert!(m.nrows() >= r0.min(r1) && m.nrows() <= r1.max(r0));
					assert!(m.ncols() >= c0.min(c1) && m.ncols() <= c1.max(c0));
					drop(m);
					assert_each_dropped_once(&ctx);
					k += 1;
				}
			}
		}

		#[test]
		fn truncate_panicking_drop_every_position() {
			let cases = [
				((1, 3), (1, 1)),
				((4, 1), (2, 1)),
				((3, 4), (3, 2)),
				((4, 4), (2, 2)),
				((3, 3), (0, 0)),
			];
			for ((r0, c0), (r1, c1)) in cases {
				let removed = r0 * c0 - r1 * c1;
				for k in 0..removed {
					let ctx = Rc::new(Ctx::default());
					let mut m = Mat::from_fn(r0, c0, |_, _| D::new(&ctx));
					ctx.drop_countdown.set(Some(k));
					let res =
						catch_unwind(AssertUnwindSafe(|| m.truncate(r1, c1)));
					assert!(res.is_err());
					// the matrix is still valid: dimensions only ever shrink
					assert!(m.nrows() >= r1 && m.ncols() >= c1);
					assert!(m.nrows() <= r0 && m.ncols() <= c0);
					drop(m);
					assert_each_dropped_once(&ctx);
				}
			}
		}

		#[test]
		fn resize_with_shrink_panicking_drop_every_position() {
			let (r0, c0, r1, c1) = (3, 4, 2, 6);
			let removed = r0 * c0 - r1 * c1.min(c0);
			for k in 0..removed {
				let ctx = Rc::new(Ctx::default());
				let mut m = Mat::from_fn(r0, c0, |_, _| D::new(&ctx));
				ctx.drop_countdown.set(Some(k));
				let res = catch_unwind(AssertUnwindSafe(|| {
					m.resize_with(r1, c1, |_, _| D::new(&ctx))
				}));
				assert!(res.is_err());
				drop(m);
				assert_each_dropped_once(&ctx);
			}
		}
	}
}

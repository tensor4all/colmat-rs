//! Triangular solve module.
use crate::internal_prelude::*;
use crate::{assert, debug_assert};
use colmat_traits::{Conjugate, SimdArch};
use reborrow::*;
#[inline(always)]
fn identity<T: ComplexField>(x: T) -> T {
	x.copy()
}
#[inline(always)]
fn conjugate<T: ComplexField>(x: T) -> T {
	x.conj()
}
#[inline(always)]
fn solve_unit_lower_triangular_in_place_base_case_generic_imp<
	'N,
	'K,
	T: ComplexField,
>(
	tril: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
	maybe_conj_lhs: impl Fn(T) -> T,
) {
	let N = tril.nrows();
	let n = N.unbound();
	match n {
		0 | 1 => {},
		2 => {
			let i0 = N.check(0);
			let i1 = N.check(1);
			let nl10_div_l11 = &maybe_conj_lhs(-&tril[(i1, i0)]);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1)
				.for_each(|unzip!(x0, x1)| *x1 = &*x1 + nl10_div_l11 * &*x0);
		},
		3 => {
			let i0 = N.check(0);
			let i1 = N.check(1);
			let i2 = N.check(2);
			let nl10_div_l11 = &maybe_conj_lhs(-&tril[(i1, i0)]);
			let nl20_div_l22 = &maybe_conj_lhs(-&tril[(i2, i0)]);
			let nl21_div_l22 = &maybe_conj_lhs(-&tril[(i2, i1)]);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2).for_each(|unzip!(x0, x1, x2)| {
				let y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				y1 += nl10_div_l11 * &y0;
				y2 = y2 + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
			});
		},
		4 => {
			let i0 = N.check(0);
			let i1 = N.check(1);
			let i2 = N.check(2);
			let i3 = N.check(3);
			let nl10_div_l11 = &maybe_conj_lhs(-&tril[(i1, i0)]);
			let nl20_div_l22 = &maybe_conj_lhs(-&tril[(i2, i0)]);
			let nl21_div_l22 = &maybe_conj_lhs(-&tril[(i2, i1)]);
			let nl30_div_l33 = &maybe_conj_lhs(-&tril[(i3, i0)]);
			let nl31_div_l33 = &maybe_conj_lhs(-&tril[(i3, i1)]);
			let nl32_div_l33 = &maybe_conj_lhs(-&tril[(i3, i2)]);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			let (x3, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2, x3).for_each(|unzip!(x0, x1, x2, x3)| {
				let y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				let mut y3 = x3.copy();
				y1 += nl10_div_l11 * &y0;
				y2 = y2 + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				y3 = y3
					+ nl30_div_l33 * &y0
					+ nl31_div_l33 * &y1
					+ nl32_div_l33 * &y2;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
				*x3 = y3;
			});
		},
		_ => unreachable!(),
	}
}
#[inline(always)]
fn solve_lower_triangular_in_place_base_case_generic_imp<
	'N,
	'K,
	T: ComplexField,
>(
	tril: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
	maybe_conj_lhs: impl Fn(T) -> T,
) {
	let N = tril.nrows();
	let n = N.unbound();
	// Form residuals before division when a tiny pivot's reciprocal can overflow.
	if N.indices().any(|i| {
		let pivot = &tril[(i, i)];
		let max = pivot.real().abs().fmax(pivot.imag().abs());
		max != zero() && max < min_positive::<T::Real>()
	}) {
		let mut rhs = rhs;
		for i in N.indices() {
			let pivot = &maybe_conj_lhs(tril[(i, i)].copy());
			let inv = &pivot.recip();
			let scale = &(if T::IS_REAL || inv.is_finite() {
				one::<T::Real>()
			} else {
				// Leave headroom for both complex products when scaling a tiny divisor.
				from_f64::<T::Real>(0.25) * min_positive::<T::Real>().recip()
			});
			let scaled_pivot = &pivot.mul_real(scale);
			for k in rhs.ncols().indices() {
				let mut value = rhs[(i, k)].copy();
				for j in 0..i.unbound() {
					let j = N.check(j);
					value -= maybe_conj_lhs(tril[(i, j)].copy()) * &rhs[(j, k)];
				}
				rhs[(i, k)] = if T::IS_REAL {
					value / pivot
				} else if inv.is_finite() {
					value * inv
				} else {
					value.mul_real(scale) / scaled_pivot
				};
			}
		}
		return;
	}
	match n {
		0 => {},
		1 => {
			let i0 = N.check(0);
			let inv = &maybe_conj_lhs(tril[(i0, i0)].recip());
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0).for_each(|unzip!(x0)| *x0 = &*x0 * inv);
		},
		2 => {
			let i0 = N.check(0);
			let i1 = N.check(1);
			let l00_inv = &maybe_conj_lhs(tril[(i0, i0)].recip());
			let l11_inv = &maybe_conj_lhs(tril[(i1, i1)].recip());
			let nl10_div_l11 = &(maybe_conj_lhs(-&tril[(i1, i0)]) * l11_inv);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1).for_each(|unzip!(x0, x1)| {
				*x0 = &*x0 * l00_inv;
				*x1 = &*x1 * l11_inv + nl10_div_l11 * &*x0;
			});
		},
		3 => {
			let i0 = N.check(0);
			let i1 = N.check(1);
			let i2 = N.check(2);
			let l00_inv = &maybe_conj_lhs(tril[(i0, i0)].recip());
			let l11_inv = &maybe_conj_lhs(tril[(i1, i1)].recip());
			let l22_inv = &maybe_conj_lhs(tril[(i2, i2)].recip());
			let nl10_div_l11 = &(maybe_conj_lhs(-&tril[(i1, i0)]) * l11_inv);
			let nl20_div_l22 = &(maybe_conj_lhs(-&tril[(i2, i0)]) * l22_inv);
			let nl21_div_l22 = &(maybe_conj_lhs(-&tril[(i2, i1)]) * l22_inv);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2).for_each(|unzip!(x0, x1, x2)| {
				let mut y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				y0 *= l00_inv;
				y1 = y1 * l11_inv + nl10_div_l11 * &y0;
				y2 = y2 * l22_inv + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
			});
		},
		4 => {
			let i0 = N.check(0);
			let i1 = N.check(1);
			let i2 = N.check(2);
			let i3 = N.check(3);
			let l00_inv = &maybe_conj_lhs(tril[(i0, i0)].recip());
			let l11_inv = &maybe_conj_lhs(tril[(i1, i1)].recip());
			let l22_inv = &maybe_conj_lhs(tril[(i2, i2)].recip());
			let l33_inv = &maybe_conj_lhs(tril[(i3, i3)].recip());
			let nl10_div_l11 = &(maybe_conj_lhs(-&tril[(i1, i0)]) * l11_inv);
			let nl20_div_l22 = &(maybe_conj_lhs(-&tril[(i2, i0)]) * l22_inv);
			let nl21_div_l22 = &(maybe_conj_lhs(-&tril[(i2, i1)]) * l22_inv);
			let nl30_div_l33 = &(maybe_conj_lhs(-&tril[(i3, i0)]) * l33_inv);
			let nl31_div_l33 = &(maybe_conj_lhs(-&tril[(i3, i1)]) * l33_inv);
			let nl32_div_l33 = &(maybe_conj_lhs(-&tril[(i3, i2)]) * l33_inv);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			let (x3, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2, x3).for_each(|unzip!(x0, x1, x2, x3)| {
				let mut y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				let mut y3 = x3.copy();
				y0 *= l00_inv;
				y1 = y1 * l11_inv + nl10_div_l11 * &y0;
				y2 = y2 * l22_inv + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				y3 = y3 * l33_inv
					+ nl30_div_l33 * &y0
					+ nl31_div_l33 * &y1
					+ nl32_div_l33 * &y2;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
				*x3 = y3;
			});
		},
		_ => unreachable!(),
	}
}
#[inline]
fn block_size(n: usize) -> usize {
	let base_rem = n / 2;
	n - if n >= 32 {
		base_rem.div_ceil(16) * 16
	} else if n >= 16 {
		base_rem.div_ceil(8) * 8
	} else if n >= 8 {
		base_rem.div_ceil(4) * 4
	} else {
		base_rem
	}
}
#[inline]
fn recursion_threshold() -> usize {
	4
}
/// solves $L x = b$, implicitly conjugating $L$ if needed, and stores the
/// result in `rhs`
#[track_caller]
#[inline]
pub fn solve_lower_triangular_in_place_with_conj<
	T: ComplexField,
	N: Shape,
	K: Shape,
>(
	triangular_lower: MatRef<'_, T, N, N, impl Stride, impl Stride>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	assert!(all(
		triangular_lower.nrows() == triangular_lower.ncols(),
		rhs.nrows() == triangular_lower.ncols(),
	));
	make_guard!(N);
	make_guard!(K);
	let N = rhs.nrows().bind(N);
	let K = rhs.ncols().bind(K);
	solve_lower_triangular_in_place_imp(
		triangular_lower.as_dyn_stride().as_shape(N, N),
		conj_lhs,
		rhs.as_dyn_stride_mut().as_shape_mut(N, K),
		par,
	);
}
/// solves $L x = b$, implicitly conjugating $L$ if needed, and stores the
/// result in `rhs`
#[inline]
#[track_caller]
pub fn solve_lower_triangular_in_place<
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	triangular_lower: MatRef<'_, LhsT, N, N, impl Stride, impl Stride>,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	let tri = triangular_lower.canonical();
	solve_lower_triangular_in_place_with_conj(
		tri,
		Conj::get::<LhsT>(),
		rhs,
		par,
	)
}
/// solves $L x = b$, replacing the diagonal of $L$ with ones, and implicitly
/// conjugating $L$ if needed, and stores the result in `rhs`
#[track_caller]
#[inline]
pub fn solve_unit_lower_triangular_in_place_with_conj<
	T: ComplexField,
	N: Shape,
	K: Shape,
>(
	triangular_unit_lower: MatRef<'_, T, N, N, impl Stride, impl Stride>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	assert!(all(
		triangular_unit_lower.nrows() == triangular_unit_lower.ncols(),
		rhs.nrows() == triangular_unit_lower.ncols(),
	));
	make_guard!(N);
	make_guard!(K);
	let N = rhs.nrows().bind(N);
	let K = rhs.ncols().bind(K);
	solve_unit_lower_triangular_in_place_imp(
		triangular_unit_lower.as_dyn_stride().as_shape(N, N),
		conj_lhs,
		rhs.as_dyn_stride_mut().as_shape_mut(N, K),
		par,
	);
}
/// solves $L x = b$, replacing the diagonal of $L$ with ones, and implicitly
/// conjugating $L$ if needed, and stores the result in `rhs`
#[inline]
#[track_caller]
pub fn solve_unit_lower_triangular_in_place<
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	triangular_unit_lower: MatRef<'_, LhsT, N, N, impl Stride, impl Stride>,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	let tri = triangular_unit_lower.canonical();
	solve_unit_lower_triangular_in_place_with_conj(
		tri,
		Conj::get::<LhsT>(),
		rhs,
		par,
	)
}
/// solves $U x = b$, implicitly conjugating $U$ if needed, and stores the
/// result in `rhs`
#[track_caller]
#[inline]
pub fn solve_upper_triangular_in_place_with_conj<
	T: ComplexField,
	N: Shape,
	K: Shape,
>(
	triangular_upper: MatRef<'_, T, N, N, impl Stride, impl Stride>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	assert!(all(
		triangular_upper.nrows() == triangular_upper.ncols(),
		rhs.nrows() == triangular_upper.ncols(),
	));
	make_guard!(N);
	make_guard!(K);
	let N = rhs.nrows().bind(N);
	let K = rhs.ncols().bind(K);
	solve_upper_triangular_in_place_imp(
		triangular_upper.as_dyn_stride().as_shape(N, N),
		conj_lhs,
		rhs.as_dyn_stride_mut().as_shape_mut(N, K),
		par,
	);
}
/// solves $U x = b$, implicitly conjugating $U$ if needed, and stores the
/// result in `rhs`
#[inline]
#[track_caller]
pub fn solve_upper_triangular_in_place<
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	triangular_upper: MatRef<'_, LhsT, N, N, impl Stride, impl Stride>,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	let tri = triangular_upper.canonical();
	solve_upper_triangular_in_place_with_conj(
		tri,
		Conj::get::<LhsT>(),
		rhs,
		par,
	)
}
/// solves $U x = b$, replacing the diagonal of $U$ with ones, and implicitly
/// conjugating $U$ if needed, and stores the result in `rhs`
#[track_caller]
#[inline]
pub fn solve_unit_upper_triangular_in_place_with_conj<
	T: ComplexField,
	N: Shape,
	K: Shape,
>(
	triangular_unit_upper: MatRef<'_, T, N, N, impl Stride, impl Stride>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	assert!(all(
		triangular_unit_upper.nrows() == triangular_unit_upper.ncols(),
		rhs.nrows() == triangular_unit_upper.ncols(),
	));
	make_guard!(N);
	make_guard!(K);
	let N = rhs.nrows().bind(N);
	let K = rhs.ncols().bind(K);
	solve_unit_upper_triangular_in_place_imp(
		triangular_unit_upper.as_dyn_stride().as_shape(N, N),
		conj_lhs,
		rhs.as_dyn_stride_mut().as_shape_mut(N, K),
		par,
	);
}
/// solves $U x = b$, replacing the diagonal of $U$ with ones, and implicitly
/// conjugating $U$ if needed, and stores the result in `rhs`
#[inline]
#[track_caller]
pub fn solve_unit_upper_triangular_in_place<
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	triangular_unit_upper: MatRef<'_, LhsT, N, N, impl Stride, impl Stride>,
	rhs: MatMut<'_, T, N, K, impl Stride, impl Stride>,
	par: Par,
) {
	let tri = triangular_unit_upper.canonical();
	solve_unit_upper_triangular_in_place_with_conj(
		tri,
		Conj::get::<LhsT>(),
		rhs,
		par,
	)
}

/// Staging of a right hand side whose column stride aliases L1 sets (tensor4all/faer worklog
/// `2026-11-05-trsm-aliased-rhs.md`).
///
/// Below 128 rows the solve runs on column chunks of at most 64 right hand sides, and its base case
/// and its short products walk the chunk's rows. A column stride that is a multiple of 1 KiB puts the
/// same row of every column into one L1 set (`svd::work_rows`, PERFORMANCE_TIPS.md): a 512-row `f64`
/// matrix has a 4 KiB stride, so the 64 columns of a chunk compete for the 12 ways of one set and
/// every pass over the rows misses. That is the stride of every power-of-two LU, whose `U` panel solve
/// is this function. Measured on evo2 (Zen 5, `f64`, unit lower `b x b` against `b` columns, 1T):
///
/// | b   | stride 2b, aliased | stride 2b + 8 |
/// |-----|--------------------|---------------|
/// | 64  | 30.3 us            | 6.8 us        |
/// | 128 | 138 us             | 40 us         |
/// | 256 | 652 us             | 268 us        |
///
/// The triangle's stride does not matter (it is read through the products' packing and a few
/// scalars). A node of at most 128 rows and 64 columns whose columns crowd one L1 set
/// (`stage::conflicts`: at least 24 lines per set, which a 1 KiB stride never reaches, or more
/// than the 12 ways at a 4 KiB multiple, which 13 columns reach) therefore copies its right hand
/// side into a per-thread buffer with a stride that does not alias, solves it there with the
/// unchanged recursion, and copies it back: the same operations in the same order, so the
/// result is bitwise the same, for `O(n k)` copies against `O(n^2 k)` work. The buffer belongs to
/// the thread, grows once to at most `128 x 64` elements and is reused (AGENTS.md, working memory
/// in parallel code), so a steady-state call allocates nothing.
///
/// Since colmat-rs#419 the non-unit lower solve stages the same way (a power-of-two `trsm` was
/// 1.47x slower at 512 than at a padded stride, 1.24x at 1024; evo, 1T), and so do the two upper
/// solves, which reach the lower ones with their rows reversed (row stride -1).
#[cfg(feature = "std")]
mod stage {
	use crate::internal_prelude::*;
	use core::cell::RefCell;

	/// fewer rows than this are a few vectors per column: nothing to gain from a copy
	pub(super) const MIN_ROWS: usize = 16;
	/// L1 sets repeat every `64 sets * 64 bytes` (48 KiB, 12 ways on the Zen cores measured here)
	const SET_PERIOD: usize = 4096;
	/// A chunk is staged when this many of its lines (one per column) share an L1 set: twice the
	/// 12 ways. Measured on evo2 (`f64`, unit lower `b x b` against `b` columns, 1T, staged against
	/// in place at the same stride; lines per set = `k * gcd(stride, 4096) / 4096`):
	///
	/// | stride | b = k = 32       | 64              | 128            |
	/// |--------|------------------|-----------------|----------------|
	/// | 1 KiB  | 1.8 / 1.4 us (8) | 8.0 / 6.7 (16)  |                |
	/// | 2 KiB  | 1.9 / 1.9 (16)   | 8.2 / 12.8 (32) | 47 / 78 (64)   |
	/// | 4 KiB  | 2.0 / 6.1 (32)   | 8.5 / 30.7 (64) | 50 / 138 (128) |
	///
	/// At 16 lines or fewer the copy costs more than the conflicts (1 KiB, the n = 128 LU, was 6-8 %
	/// slower under a rule that staged every 1 KiB multiple); at 32 and more staging wins.
	const MIN_LINES_PER_SET: usize = 24;

	std::thread_local! {
		static BUF: RefCell<alloc::vec::Vec<u64>> = const { RefCell::new(alloc::vec::Vec::new()) };
	}

	/// staged nodes, for the tests that assert the path ran
	#[cfg(test)]
	pub(super) static STAGED: core::sync::atomic::AtomicUsize =
		core::sync::atomic::AtomicUsize::new(0);

	/// a native scalar the buffer of `u64` words can hold
	#[inline]
	pub(super) fn native<T: ComplexField>() -> bool {
		(const {
			T::IS_NATIVE_F32
				|| T::IS_NATIVE_F64
				|| T::IS_NATIVE_C32
				|| T::IS_NATIVE_C64
		}) && core::mem::align_of::<T>() <= core::mem::align_of::<u64>()
	}

	/// The ways of the L1 set (48 KiB, 12 ways on the Zen cores measured here).
	const L1_WAYS: usize = 12;

	/// `k` columns at this column stride crowd one L1 set: at least `MIN_LINES_PER_SET` lines in
	/// it, or, when the stride is a multiple of the set period (every column in the same set), more
	/// lines than the set has ways.
	///
	/// The second clause is colmat-rs#419. At a 4 KiB multiple a strip of rows across the `k`
	/// columns is `k` lines of one set, and the solve misses on every pass as soon as `k` exceeds
	/// the 12 ways. The `b = 16` `U` panel of a power-of-two LU (16 columns, 16 lines) was 2.2x
	/// slower than at a padded stride under the 24-line floor alone. Measured on evo (Zen 5,
	/// `f64`, 1T, staged against in place at 4 KiB; ratio in place / staged, unit and non-unit):
	///
	/// | b \ k | 8         | 12        | 13        | 16        | 20        |
	/// |-------|-----------|-----------|-----------|-----------|-----------|
	/// | 16    | 1.07/0.84 | 1.03/1.18 | 1.10/1.36 | 1.58/1.59 | 1.67/1.86 |
	/// | 32    | 1.17/0.93 | 1.18/1.39 | 1.25/1.56 | 1.74/1.83 | 1.95/1.99 |
	/// | 64    | 0.92/0.93 | 1.40/1.35 | 1.44/1.40 | 1.66/1.59 | 1.81/1.71 |
	/// | 128   | 0.94/0.95 | 1.06/0.97 | 1.02/0.99 | 1.15/1.09 | 1.31/1.22 |
	///
	/// The same 16 lines at a 1 KiB stride (`k = 64`) lose 7-26 % to the copy, and at 2 KiB
	/// (`k = 32`) they are level (0.92-1.02), so the other strides keep the 24-line floor.
	#[inline]
	pub(super) fn conflicts<T>(col_stride: isize, k: usize) -> bool {
		let bytes = col_stride.unsigned_abs() * core::mem::size_of::<T>();
		if bytes == 0 {
			return false;
		}
		// gcd(bytes, SET_PERIOD) for a power-of-two period
		let g = Ord::min(1usize << bytes.trailing_zeros(), SET_PERIOD);
		let lines = k * g / SET_PERIOD;
		lines >= MIN_LINES_PER_SET || (g == SET_PERIOD && lines > L1_WAYS)
	}

	/// a node of `n` rows whose right hand side is staged: rows in the staging range, contiguous
	/// rows (forward, or reversed by the upper solves), a native scalar and a conflicting stride
	#[inline]
	pub(super) fn applies<T: ComplexField>(
		n: usize,
		row_stride: isize,
		col_stride: isize,
		k: usize,
	) -> bool {
		(MIN_ROWS..=128).contains(&n)
			&& below::<T>(n, row_stride, col_stride, k)
	}

	/// some node of at most 128 rows under a node of `n` rows is staged (rows only shrink down the
	/// recursion; the strides and the column count are the same in every child)
	#[inline]
	pub(super) fn below<T: ComplexField>(
		n: usize,
		row_stride: isize,
		col_stride: isize,
		k: usize,
	) -> bool {
		n >= MIN_ROWS
			&& row_stride.unsigned_abs() == 1
			&& native::<T>()
			&& conflicts::<T>(col_stride, k)
	}

	/// the stride of the staged copy: `n`, or `n` plus 64 bytes when `n` itself would alias
	#[inline]
	fn staged_stride<T>(n: usize) -> usize {
		let size = core::mem::size_of::<T>();
		if (n * size).is_multiple_of(1024) {
			n + 64usize.div_ceil(size)
		} else {
			n
		}
	}

	/// Runs `f` on a staged copy of `rhs` and copies the result back. Returns `false`, without
	/// running `f`, when this thread's buffer is already in use (a re-entrant call); the caller then
	/// solves in place.
	pub(super) fn with_staged<'N, 'K, T: ComplexField>(
		rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
		f: impl FnOnce(MatMut<'_, T, Dim<'N>, Dim<'K>>),
	) -> bool {
		let mut rhs = rhs;
		let (N, K) = (rhs.nrows(), rhs.ncols());
		let (n, k) = (N.unbound(), K.unbound());
		let ld = staged_stride::<T>(n);
		let words = (ld * k * core::mem::size_of::<T>()).div_ceil(8);
		BUF.with(|buf| {
			let Ok(mut buf) = buf.try_borrow_mut() else {
				return false;
			};
			if buf.len() < words {
				buf.resize(words, 0);
			}
			// SAFETY: `T` is a native scalar (plain data, alignment at most 8, checked by `native`),
			// the buffer holds `ld * k` of them, and it is borrowed exclusively until the end of
			// this closure; the view is `n` rows of `k` columns with column stride `ld >= n`.
			let mut staged = unsafe {
				MatMut::from_raw_parts_mut(
					buf.as_mut_ptr() as *mut T,
					N,
					K,
					1isize,
					ld as isize,
				)
			};
			staged.copy_from(rhs.rb());
			#[cfg(test)]
			STAGED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
			f(staged.rb_mut());
			rhs.copy_from(staged.rb());
			true
		})
	}
}
// A single-RHS recursive product can use matvec or a strided GEMM fallback.
// Bound both costs without assuming which kernel has the larger rate.
#[inline]
fn single_rhs_estimate_ns(n: usize, matvec: f64, gemm: f64) -> f64 {
	let half = n / 2;
	half.saturating_mul(n - half) as f64 * matvec.max(gemm)
}

/// Downgrades `par` to `Par::Seq` when no recursive product or column split
/// inside an `n x k` triangular solve can pay for a single parallel section on
/// `par`.
///
/// Inside the recursion (`n > recursion_threshold()`), every `matmul_with_conj`
/// call has `m + p <= n`, so `m * p <= (n / 2) * (n - n / 2)` by AM-GM:
/// - for `k == 1`, bound both matvec and strided GEMM by the larger of their
///   rates;
/// - for `1 < k <= 64`, each product is a `gemm_team` priced at
///   `gemm_ns_per_mac::<T>()`;
/// - for `k > 64`, a descendant with `n' <= 128` may also take the column split
///   priced at `n'^2 * k / 2` with `rate::gemm_mac()`, bounded by `n * n * k /
///   2`.
///
/// Non-native scalars (`fx128` and custom `ComplexField` types) dispatch through
/// `matmul_vertical`, `matmul_horizontal`, or the schoolbook loop without a cost gate, so `par`
/// is left unchanged for them.
#[inline]
fn narrow_par<T: ComplexField>(par: Par<'_>, n: usize, k: usize) -> Par<'_> {
	if matches!(par, Par::Seq) {
		return par;
	}
	if par.degree() < 2 || k == 0 {
		return Par::Seq;
	}
	if const {
		!(T::IS_NATIVE_F32
			|| T::IS_NATIVE_F64
			|| T::IS_NATIVE_C32
			|| T::IS_NATIVE_C64)
	} {
		return par;
	}
	let estimate_ns = if k == 1 {
		single_rhs_estimate_ns(
			n,
			crate::utils::cost::rate::matvec().of::<T>(),
			crate::utils::cost::gemm_ns_per_mac::<T>(),
		)
	} else if k <= 64 {
		let half = n / 2;
		half.saturating_mul(n - half).saturating_mul(k) as f64
			* crate::utils::cost::gemm_ns_per_mac::<T>()
	} else {
		let ns = crate::utils::cost::gemm_ns_per_mac::<T>()
			.max(crate::utils::cost::rate::gemm_mac().of::<T>());
		(n.saturating_mul(n).saturating_mul(k) / 2) as f64 * ns
	};
	if crate::utils::cost::par_can_pay_ns(&par, estimate_ns, 1) {
		par
	} else {
		Par::Seq
	}
}
fn solve_unit_lower_triangular_in_place_imp<'N, 'K, T: ComplexField>(
	tril: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
	par: Par,
) {
	let N = tril.nrows();
	let K = rhs.ncols();
	let n = N.unbound();
	let k = K.unbound();
	if k > 64 && n <= 128 {
		// One flat split of the right hand sides over the budget when the whole solve pays for one
		// section; the halving below is the shape rule for a sequential run.
		#[cfg(feature = "rayon")]
		if par.degree() >= 2 {
			// the split: the widest number of jobs, at most `ceil(k / 64)` (the inherited cap), that
			// pays for its section; the region: the widest width that pays, shared out among the jobs
			let units = n.saturating_mul(n).saturating_mul(k) / 2;
			let rate = crate::utils::cost::rate::gemm_mac();
			let max_jobs = k.div_ceil(64);
			let jobs = crate::utils::cost::par_width_upto::<T>(
				&par, units, rate, 1, max_jobs,
			);
			if jobs >= 2 {
				let width = if max_jobs >= par.degree() {
					jobs
				} else {
					crate::utils::cost::par_width::<T>(&par, units, rate, 1)
				};
				crate::utils::thread::with_width(par, width, |par| {
					crate::utils::thread::for_each_with_par(
						par,
						jobs,
						rhs.as_dyn_cols_mut().par_col_partition_mut(jobs),
						|chunk, par| {
							make_guard!(CHUNK);
							let width = chunk.ncols().bind(CHUNK);
							solve_unit_lower_triangular_in_place_imp(
								tril,
								conj_lhs,
								chunk.as_col_shape_mut(width),
								par,
							)
						},
					)
				});
				return;
			}
		}
		// A split of the right hand sides, taken for every `par` (it is a shape rule, short
		// triangles against many columns). Under `rayon` (`threadteam` requires `rayon`),
		// `jobs < 2` above already tested width 2 (`k > 64` implies `k.div_ceil(64) >= 2`), so a
		// 2-way parallel join on the same `(units, rate, 1)` cannot pay either; without `rayon`,
		// `Par` is always `Par::Seq`.
		make_guard!(LEFT);
		make_guard!(RIGHT);
		let mid = K.partition(IdxInc::new_checked(k / 2, K), LEFT, RIGHT);
		let (rhs_left, rhs_right) = rhs.split_cols_with_mut(mid);
		solve_unit_lower_triangular_in_place_imp(
			tril,
			conj_lhs,
			rhs_left,
			Par::Seq,
		);
		solve_unit_lower_triangular_in_place_imp(
			tril,
			conj_lhs,
			rhs_right,
			Par::Seq,
		);
		return;
	}
	debug_assert!(all(
		tril.nrows() == tril.ncols(),
		rhs.nrows() == tril.ncols(),
	));
	if n <= recursion_threshold() {
		T::Arch::default().dispatch(
			#[inline(always)]
			|| match conj_lhs {
				Conj::Yes => {
					solve_unit_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, conjugate,
					)
				},
				Conj::No => {
					solve_unit_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, identity,
					)
				},
			},
		);
		return;
	}
	let mut par = narrow_par::<T>(par, n, k);
	let mut rhs = rhs;
	// a re-entrant use of this thread's buffer falls through to the in-place recursion below
	#[cfg(feature = "std")]
	if stage::applies::<T>(n, rhs.row_stride(), rhs.col_stride(), k)
		&& stage::with_staged(rhs.rb_mut(), |staged| {
			solve_unit_lower_triangular_in_place_imp(
				tril,
				conj_lhs,
				staged,
				par.reborrow(),
			)
		}) {
		return;
	}
	// a node above the staging range whose stride conflicts has staged children: keep the general
	// recursion for it
	#[cfg(feature = "std")]
	let stages_below = stage::below::<T>(n, rhs.row_stride(), rhs.col_stride(), k);
	#[cfg(not(feature = "std"))]
	let stages_below = false;
	if k <= 64 && !stages_below && matches!(par, Par::Seq) {
		return solve_unit_lower_triangular_in_place_seq(tril, conj_lhs, rhs);
	}
	make_guard!(HEAD);
	make_guard!(TAIL);
	let bs = N.partition(IdxInc::new_checked(block_size(n), N), HEAD, TAIL);
	let (tril_top_left, _, tril_bot_left, tril_bot_right) =
		tril.split_with(bs, bs);
	let (mut rhs_top, mut rhs_bot) = rhs.split_rows_with_mut(bs);
	solve_unit_lower_triangular_in_place_imp(
		tril_top_left,
		conj_lhs,
		rhs_top.rb_mut(),
		par.reborrow(),
	);
	crate::linalg::matmul::matmul_with_conj(
		rhs_bot.rb_mut(),
		Accum::Add,
		tril_bot_left,
		conj_lhs,
		rhs_top.into_const(),
		Conj::No,
		-one::<T>(),
		par.reborrow(),
	);
	solve_unit_lower_triangular_in_place_imp(
		tril_bot_right,
		conj_lhs,
		rhs_bot,
		par,
	);
}
/// The sequential recursion of [`solve_lower_triangular_in_place_imp`] for a node with at most 64
/// right hand sides that runs on `Par::Seq` (colmat-rs#315).
///
/// Below that node nothing of the parallel recursion can be taken: `narrow_par` keeps `Par::Seq`,
/// the column split needs more than 64 right hand sides, and a node's children keep its column
/// count. So this is upstream's recursion with the same split points, the same base case and the
/// same products in the same order, and the result is bitwise the same. It exists because the
/// general function's frame (the parallel column split and its closures) is paid on every one of
/// the `O(n / 4)` nodes, which at `n <= 128` with one right hand side costs 10-25% of the solve.
fn solve_lower_triangular_in_place_seq<'N, 'K, T: ComplexField>(
	tril: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
) {
	let N = tril.nrows();
	let n = N.unbound();
	debug_assert!(rhs.ncols().unbound() <= 64);
	if n <= recursion_threshold() {
		T::Arch::default().dispatch(
			#[inline(always)]
			|| match conj_lhs {
				Conj::Yes => {
					solve_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, conjugate,
					)
				},
				Conj::No => {
					solve_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, identity,
					)
				},
			},
		);
		return;
	}
	make_guard!(HEAD);
	make_guard!(TAIL);
	let bs = N.partition(IdxInc::new_checked(block_size(n), N), HEAD, TAIL);
	let (tril_top_left, _, tril_bot_left, tril_bot_right) =
		tril.split_with(bs, bs);
	let (mut rhs_top, mut rhs_bot) = rhs.split_rows_with_mut(bs);
	solve_lower_triangular_in_place_seq(
		tril_top_left,
		conj_lhs,
		rhs_top.rb_mut(),
	);
	crate::linalg::matmul::matmul_with_conj(
		rhs_bot.rb_mut(),
		Accum::Add,
		tril_bot_left,
		conj_lhs,
		rhs_top.into_const(),
		Conj::No,
		-one::<T>(),
		Par::Seq,
	);
	solve_lower_triangular_in_place_seq(tril_bot_right, conj_lhs, rhs_bot);
}
/// The unit-diagonal twin of [`solve_lower_triangular_in_place_seq`]. It is entered only when no
/// node under it would be staged: the staging check depends on the column stride and the column
/// count, both the same in every child, and on the node's rows, which only shrink.
fn solve_unit_lower_triangular_in_place_seq<'N, 'K, T: ComplexField>(
	tril: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
) {
	let N = tril.nrows();
	let n = N.unbound();
	debug_assert!(rhs.ncols().unbound() <= 64);
	if n <= recursion_threshold() {
		T::Arch::default().dispatch(
			#[inline(always)]
			|| match conj_lhs {
				Conj::Yes => {
					solve_unit_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, conjugate,
					)
				},
				Conj::No => {
					solve_unit_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, identity,
					)
				},
			},
		);
		return;
	}
	make_guard!(HEAD);
	make_guard!(TAIL);
	let bs = N.partition(IdxInc::new_checked(block_size(n), N), HEAD, TAIL);
	let (tril_top_left, _, tril_bot_left, tril_bot_right) =
		tril.split_with(bs, bs);
	let (mut rhs_top, mut rhs_bot) = rhs.split_rows_with_mut(bs);
	solve_unit_lower_triangular_in_place_seq(
		tril_top_left,
		conj_lhs,
		rhs_top.rb_mut(),
	);
	crate::linalg::matmul::matmul_with_conj(
		rhs_bot.rb_mut(),
		Accum::Add,
		tril_bot_left,
		conj_lhs,
		rhs_top.into_const(),
		Conj::No,
		-one::<T>(),
		Par::Seq,
	);
	solve_unit_lower_triangular_in_place_seq(tril_bot_right, conj_lhs, rhs_bot);
}
fn solve_lower_triangular_in_place_imp<'N, 'K, T: ComplexField>(
	tril: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
	par: Par,
) {
	let N = tril.nrows();
	let K = rhs.ncols();
	let n = N.unbound();
	let k = K.unbound();
	if k > 64 && n <= 128 {
		#[cfg(feature = "rayon")]
		if par.degree() >= 2 {
			// the split: the widest number of jobs, at most `ceil(k / 64)` (the inherited cap), that
			// pays for its section; the region: the widest width that pays, shared out among the jobs
			let units = n.saturating_mul(n).saturating_mul(k) / 2;
			let rate = crate::utils::cost::rate::gemm_mac();
			let max_jobs = k.div_ceil(64);
			let jobs = crate::utils::cost::par_width_upto::<T>(
				&par, units, rate, 1, max_jobs,
			);
			if jobs >= 2 {
				let width = if max_jobs >= par.degree() {
					jobs
				} else {
					crate::utils::cost::par_width::<T>(&par, units, rate, 1)
				};
				crate::utils::thread::with_width(par, width, |par| {
					crate::utils::thread::for_each_with_par(
						par,
						jobs,
						rhs.as_dyn_cols_mut().par_col_partition_mut(jobs),
						|chunk, par| {
							make_guard!(CHUNK);
							let width = chunk.ncols().bind(CHUNK);
							solve_lower_triangular_in_place_imp(
								tril,
								conj_lhs,
								chunk.as_col_shape_mut(width),
								par,
							)
						},
					)
				});
				return;
			}
		}
		// A split of the right hand sides, taken for every `par` (it is a shape rule, short
		// triangles against many columns). Under `rayon` (`threadteam` requires `rayon`),
		// `jobs < 2` above already tested width 2 (`k > 64` implies `k.div_ceil(64) >= 2`), so a
		// 2-way parallel join on the same `(units, rate, 1)` cannot pay either; without `rayon`,
		// `Par` is always `Par::Seq`.
		make_guard!(LEFT);
		make_guard!(RIGHT);
		let mid = K.partition(IdxInc::new_checked(k / 2, K), LEFT, RIGHT);
		let (rhs_left, rhs_right) = rhs.split_cols_with_mut(mid);
		solve_lower_triangular_in_place_imp(tril, conj_lhs, rhs_left, Par::Seq);
		solve_lower_triangular_in_place_imp(
			tril,
			conj_lhs,
			rhs_right,
			Par::Seq,
		);
		return;
	}
	debug_assert!(all(
		tril.nrows() == tril.ncols(),
		rhs.nrows() == tril.ncols(),
	));
	if n <= recursion_threshold() {
		T::Arch::default().dispatch(
			#[inline(always)]
			|| match conj_lhs {
				Conj::Yes => {
					solve_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, conjugate,
					)
				},
				Conj::No => {
					solve_lower_triangular_in_place_base_case_generic_imp(
						tril, rhs, identity,
					)
				},
			},
		);
		return;
	}
	let mut par = narrow_par::<T>(par, n, k);
	let mut rhs = rhs;
	// the staging of the unit solve, for the same right hand sides (colmat-rs#419: the non-unit
	// solve of a power-of-two `trsm` was 1.2-1.5x slower than at a padded stride)
	#[cfg(feature = "std")]
	if stage::applies::<T>(n, rhs.row_stride(), rhs.col_stride(), k)
		&& stage::with_staged(rhs.rb_mut(), |staged| {
			solve_lower_triangular_in_place_imp(
				tril,
				conj_lhs,
				staged,
				par.reborrow(),
			)
		}) {
		return;
	}
	#[cfg(feature = "std")]
	let stages_below = stage::below::<T>(n, rhs.row_stride(), rhs.col_stride(), k);
	#[cfg(not(feature = "std"))]
	let stages_below = false;
	if k <= 64 && !stages_below && matches!(par, Par::Seq) {
		return solve_lower_triangular_in_place_seq(tril, conj_lhs, rhs);
	}
	make_guard!(HEAD);
	make_guard!(TAIL);
	let bs = N.partition(IdxInc::new_checked(block_size(n), N), HEAD, TAIL);
	let (tril_top_left, _, tril_bot_left, tril_bot_right) =
		tril.split_with(bs, bs);
	let (mut rhs_top, mut rhs_bot) = rhs.split_rows_with_mut(bs);
	solve_lower_triangular_in_place_imp(
		tril_top_left,
		conj_lhs,
		rhs_top.rb_mut(),
		par.reborrow(),
	);
	crate::linalg::matmul::matmul_with_conj(
		rhs_bot.rb_mut(),
		Accum::Add,
		tril_bot_left,
		conj_lhs,
		rhs_top.into_const(),
		Conj::No,
		-one::<T>(),
		par.reborrow(),
	);
	solve_lower_triangular_in_place_imp(tril_bot_right, conj_lhs, rhs_bot, par);
}
#[inline]
fn solve_unit_upper_triangular_in_place_imp<'N, 'K, T: ComplexField>(
	triu: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
	par: Par,
) {
	solve_unit_lower_triangular_in_place_imp(
		triu.reverse_rows_and_cols(),
		conj_lhs,
		rhs.reverse_rows_mut(),
		par,
	);
}
#[inline]
fn solve_upper_triangular_in_place_imp<'N, 'K, T: ComplexField>(
	triu: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	conj_lhs: Conj,
	rhs: MatMut<'_, T, Dim<'N>, Dim<'K>>,
	par: Par,
) {
	solve_lower_triangular_in_place_imp(
		triu.reverse_rows_and_cols(),
		conj_lhs,
		rhs.reverse_rows_mut(),
		par,
	);
}
#[cfg(test)]
mod tests {
	use super::*;
	fn check_subnormal_solve<T: ComplexField>(pivot: T, coupled: bool) {
		let large =
			from_f64::<T>(0.0625).mul_real(min_positive::<T::Real>().recip());
		for n in [1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 65, 128, 129] {
			for upper in [false, true] {
				let diagonal = |i| {
					if coupled && i % 2 == 1 {
						large.copy()
					} else {
						pivot.copy()
					}
				};
				let a = Mat::<T>::from_fn(n, n, |i, j| {
					if i == j {
						diagonal(i)
					} else if coupled
						&& (if upper { j == i + 1 } else { i == j + 1 })
					{
						-diagonal(i)
					} else {
						zero()
					}
				});
				for conj in [Conj::No, Conj::Yes] {
					for row_major in [false, true] {
						let b = |i| {
							let d = if !coupled
								|| i == (if upper { n - 1 } else { 0 })
							{
								diagonal(i)
							} else {
								zero()
							};
							if conj == Conj::Yes { d.conj() } else { d }
						};
						let mut rhs = if row_major {
							Mat::<T>::from_fn(2, n, |_, i| b(i))
						} else {
							Mat::<T>::from_fn(n, 2, |i, _| b(i))
						};
						let view = if row_major {
							rhs.as_mut().transpose_mut()
						} else {
							rhs.as_mut()
						};
						if upper {
							solve_upper_triangular_in_place_with_conj(
								a.as_ref(),
								conj,
								view,
								Par::Seq,
							);
						} else {
							solve_lower_triangular_in_place_with_conj(
								a.as_ref(),
								conj,
								view,
								Par::Seq,
							);
						}
						for j in 0..rhs.ncols() {
							for i in 0..rhs.nrows() {
								assert_eq!(
									rhs[(i, j)],
									one::<T>(),
									"n={n}, upper={upper}, conj={conj:?}, row_major={row_major}, coupled={coupled}"
								);
							}
						}
					}
				}
			}
		}
	}
	#[test]
	fn subnormal_real_diagonal_solve() {
		for tiny in [f32::from_bits(1), f32::MIN_POSITIVE / 2.0, 1.0] {
			for pivot in [tiny, -tiny] {
				check_subnormal_solve(pivot, false);
			}
		}
		for tiny in [f64::from_bits(1), f64::MIN_POSITIVE / 2.0, 1.0] {
			for pivot in [tiny, -tiny] {
				check_subnormal_solve(pivot, false);
			}
		}
	}
	#[test]
	fn subnormal_complex_diagonal_solve() {
		for tiny in [f32::from_bits(1), f32::MIN_POSITIVE / 2.0, 1.0] {
			for pivot in [
				c32::new(0.0, tiny),
				c32::new(tiny, 0.0),
				c32::new(tiny, tiny),
			] {
				check_subnormal_solve(pivot, false);
			}
		}
		for tiny in [f64::from_bits(1), f64::MIN_POSITIVE / 2.0, 1.0] {
			for pivot in [
				c64::new(0.0, tiny),
				c64::new(tiny, 0.0),
				c64::new(tiny, tiny),
			] {
				check_subnormal_solve(pivot, false);
			}
		}
	}
	#[test]
	fn subnormal_coupled_solve() {
		check_subnormal_solve(f32::from_bits(1), true);
		check_subnormal_solve(f64::from_bits(1), true);
		check_subnormal_solve(c32::new(0.0, f32::from_bits(1)), true);
		check_subnormal_solve(c64::new(0.0, f64::from_bits(1)), true);
		check_subnormal_solve(
			c32::new(f32::from_bits(1), f32::from_bits(1)),
			true,
		);
		check_subnormal_solve(
			c64::new(f64::from_bits(1), f64::from_bits(1)),
			true,
		);
	}
	#[test]
	fn tiny_pivot_scalar_solve() {
		fn check<T: ComplexField + Clone>(pivot: T) {
			let a = Mat::<T>::from_fn(1, 1, |_, _| pivot.clone());
			for conj in [Conj::No, Conj::Yes] {
				let mut rhs = Mat::<T>::from_fn(1, 1, |_, _| pivot.clone());
				solve_lower_triangular_in_place_with_conj(
					a.as_ref(),
					conj,
					rhs.as_mut(),
					Par::Seq,
				);
				assert_eq!(rhs[(0, 0)].clone(), one::<T>());
			}
		}
		check(1e-310f64);
		check(1e-44f32);
	}
	/// a purely imaginary subnormal pivot (`tensor4all/faer#31`)
	#[test]
	fn tiny_imaginary_pivot_scalar_solve() {
		fn check<T: ComplexField + Clone>(pivot: T) {
			let a = Mat::<T>::from_fn(1, 1, |_, _| pivot.clone());
			for conj in [Conj::No, Conj::Yes] {
				let mut rhs = Mat::<T>::from_fn(1, 1, |_, _| match conj {
					Conj::No => pivot.clone(),
					Conj::Yes => pivot.conj(),
				});
				solve_lower_triangular_in_place_with_conj(
					a.as_ref(),
					conj,
					rhs.as_mut(),
					Par::Seq,
				);
				assert_eq!(rhs[(0, 0)].clone(), one::<T>());
				let mut rhs = Mat::<T>::from_fn(1, 1, |_, _| match conj {
					Conj::No => pivot.clone(),
					Conj::Yes => pivot.conj(),
				});
				solve_upper_triangular_in_place_with_conj(
					a.as_ref(),
					conj,
					rhs.as_mut(),
					Par::Seq,
				);
				assert_eq!(rhs[(0, 0)].clone(), one::<T>());
			}
		}
		check(c64::new(0.0, f64::MIN_POSITIVE / 2.0));
		check(c32::new(0.0, f32::MIN_POSITIVE / 2.0));
	}
}

#[cfg(test)]
#[path = "tests/lapack_triangular.rs"]
mod lapack;

#[cfg(test)]
#[path = "tests/blas_trsm.rs"]
mod blas;

#[cfg(all(test, feature = "std"))]
mod aliased_rhs {
	use super::*;
	use crate::{c32, c64};
	use core::sync::atomic::Ordering::Relaxed;

	fn next(state: &mut u64) -> f64 {
		*state = state
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
	}

	/// the four solves that stage their right hand side: the unit and non-unit lower solves, and
	/// the upper ones, which reach them with the rows reversed (row stride -1)
	#[derive(Copy, Clone, Debug)]
	enum Kind {
		UnitLower,
		Lower,
		UnitUpper,
		Upper,
	}

	/// The staged solve of an aliased right hand side is bitwise the in-place one: the same rows and
	/// columns at a stride that does not alias (not staged) give the same bits, sequentially and on a
	/// team, for shapes that cross the 128-row node and leave a column tail.
	///
	/// `(16, 16)` is the `b = 16` `U` panel of a power-of-two LU (colmat-rs#419): 16 lines in one
	/// L1 set, more than its 12 ways, so it is staged at a 4 KiB multiple. Before #419 only the
	/// unit lower solve staged, and only from 24 lines on.
	fn check<T: ComplexField>(kind: Kind, mk: impl Fn(f64, f64) -> T) {
		let size = core::mem::size_of::<T>();
		let mut state = 0x5EED;
		for (n, k) in [
			(16, 16),
			(16, 24),
			(64, 64),
			(100, 77),
			(128, 200),
			(200, 64),
			(300, 129),
		] {
			// the smallest multiple of 4 KiB that holds `n` rows, and the same plus 64 bytes
			let aliased = (n * size).div_ceil(4096) * 4096 / size;
			let padded = aliased + 64usize.div_ceil(size);
			let lower = matches!(kind, Kind::UnitLower | Kind::Lower);
			// a diagonal away from zero for the non-unit solves (the unit ones ignore it)
			let t = Mat::<T>::from_fn(n, n, |i, j| {
				if i == j {
					mk(2.0 + next(&mut state).abs(), next(&mut state))
				} else if (i > j) == lower {
					mk(next(&mut state), next(&mut state))
				} else {
					zero()
				}
			});
			let x = Mat::<T>::from_fn(n, k, |_, _| {
				mk(next(&mut state), next(&mut state))
			});
			for team in [1, 3] {
				for conj in [Conj::No, Conj::Yes] {
					let solve = |ld: usize| {
						let mut buf = Mat::<T>::zeros(ld, k);
						buf.as_mut().get_mut(..n, ..).copy_from(x.as_ref());
						let before = stage::STAGED.load(Relaxed);
						crate::utils::team::with_team(team, |par| {
							let rhs = buf.as_mut().get_mut(..n, ..);
							match kind {
								Kind::UnitLower => {
									solve_unit_lower_triangular_in_place_with_conj(
										t.as_ref(),
										conj,
										rhs,
										par,
									)
								},
								Kind::Lower => {
									solve_lower_triangular_in_place_with_conj(
										t.as_ref(),
										conj,
										rhs,
										par,
									)
								},
								Kind::UnitUpper => {
									solve_unit_upper_triangular_in_place_with_conj(
										t.as_ref(),
										conj,
										rhs,
										par,
									)
								},
								Kind::Upper => {
									solve_upper_triangular_in_place_with_conj(
										t.as_ref(),
										conj,
										rhs,
										par,
									)
								},
							}
						});
						(
							buf.as_ref().get(..n, ..).to_owned(),
							stage::STAGED.load(Relaxed) - before,
						)
					};
					let (staged, ran) = solve(aliased);
					let (plain, ran_plain) = solve(padded);
					// a 1 KiB stride (an odd multiple) puts at most 16 lines of a 64-column chunk in
					// a set: below the staging floor, where the copy costs more than it saves
					let kib = {
						let m = (n * size).div_ceil(1024);
						(m | 1) * 1024 / size
					};
					let (_, ran_kib) = solve(kib);
					core::assert_eq!(
						ran_kib,
						0,
						"{kind:?} n={n} k={k}: a 1 KiB stride was staged"
					);
					core::assert!(
						ran > 0,
						"{kind:?} n={n} k={k}: the aliased stride was not staged"
					);
					core::assert_eq!(
						ran_plain,
						0,
						"{kind:?} n={n} k={k}: a stride that does not alias was staged"
					);
					for j in 0..k {
						for i in 0..n {
							core::assert!(
								staged[(i, j)] == plain[(i, j)],
								"{kind:?} n={n} k={k} team={team} {conj:?}: ({i}, {j}) differs"
							);
						}
					}
				}
			}
		}
	}

	#[test]
	fn staged_solve_is_bitwise_the_in_place_one() {
		let _gate = crate::utils::team::team_turn();
		for kind in [Kind::UnitLower, Kind::Lower, Kind::UnitUpper, Kind::Upper]
		{
			check::<f32>(kind, |re, _| re as f32);
			check::<f64>(kind, |re, _| re);
			check::<c32>(kind, |re, im| c32::new(re as f32, im as f32));
			check::<c64>(kind, c64::new);
		}
	}

	/// The `k` lines of one set at a 4 KiB multiple: staged once they exceed the 12 ways, at any
	/// multiple of 4 KiB (colmat-rs#419); the 24-line floor elsewhere, and nothing at 1 KiB.
	#[test]
	fn conflicting_strides() {
		// f64: 512 rows is 4 KiB, 1024 rows 8 KiB, 256 rows 2 KiB, 128 rows 1 KiB
		for (ld, k, staged) in [
			(512, 12, false),
			(512, 13, true),
			(512, 16, true),
			(1024, 13, true),
			(520, 64, false),
			(256, 32, false),
			(256, 47, false),
			(256, 48, true),
			(128, 64, false),
		] {
			core::assert_eq!(
				stage::conflicts::<f64>(ld, k),
				staged,
				"ld={ld} k={k}"
			);
			core::assert_eq!(stage::conflicts::<f64>(-ld, k), staged);
		}
		// c64 has twice the bytes: 256 rows are 4 KiB
		core::assert!(stage::conflicts::<c64>(256, 16));
		core::assert!(!stage::conflicts::<c64>(128, 16));
	}
}

#[cfg(all(test, feature = "threadteam"))]
mod team_dispatch {
	use super::*;
	use crate::utils::team::stats;
	use crate::{c32, c64};

	fn next(state: &mut u64) -> f64 {
		*state = state
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
	}

	fn make_system<T: ComplexField>(
		n: usize,
		k: usize,
		upper: bool,
		unit: bool,
		seed: u64,
		mk: impl Fn(f64, f64) -> T,
	) -> (Mat<T>, Mat<T>) {
		let mut s = seed;
		let diag = mk(n as f64 + 1.0, 0.0);
		let a = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				if unit { one() } else { diag.copy() }
			} else if (upper && i < j) || (!upper && i > j) {
				mk(next(&mut s) * 0.05, next(&mut s) * 0.05)
			} else {
				zero()
			}
		});
		let b = Mat::<T>::from_fn(n, k, |_, _| mk(next(&mut s), next(&mut s)));
		(a, b)
	}

	fn run_solve<T: ComplexField>(
		a: MatRef<'_, T>,
		b: MatMut<'_, T>,
		upper: bool,
		unit: bool,
		conj: Conj,
		par: Par,
	) {
		match (upper, unit) {
			(false, false) => {
				solve_lower_triangular_in_place_with_conj(a, conj, b, par)
			},
			(false, true) => {
				solve_unit_lower_triangular_in_place_with_conj(a, conj, b, par)
			},
			(true, false) => {
				solve_upper_triangular_in_place_with_conj(a, conj, b, par)
			},
			(true, true) => {
				solve_unit_upper_triangular_in_place_with_conj(a, conj, b, par)
			},
		}
	}

	fn check_small_stays_sequential<T: ComplexField>(
		extra_k1_sizes: &[usize],
		mk: impl Fn(f64, f64) -> T,
	) {
		for threads in [4usize, 8] {
			crate::team::with_team(threads, |mut team| {
				// Common shapes stay below their host's dispatch threshold for
				// all native dtypes. `(32, 20)` exceeds NANO_GEMM_THRESHOLD;
				// `(8, 80)` covers the wide-RHS sequential fallback, and `(32,
				// 0)` the empty-RHS edge case. `extra_k1_sizes` adds `(128, 1)`
				// and `(160, 1)` for `f32`/`f64`/`c32`, where `(160, 1)` has
				// `80 * 80 * 1 = 6400 > NANO_GEMM_THRESHOLD` so strided layout
				// `2` would enter `gemm_team` (`gemm_below_floor > 0`) without
				// `narrow_par`.
				let base_shapes =
					[(32, 1), (64, 1), (96, 1), (32, 20), (8, 80), (32, 0)];
				for (n, k) in base_shapes
					.into_iter()
					.chain(extra_k1_sizes.iter().map(|&n| (n, 1)))
				{
					for upper in [false, true] {
						for unit in [false, true] {
							// `0`: F-order (`col_major` A and B);
							// `1`: C-order (`row_major` A, contiguous B; for `k == 1`, `row_stride == 1`
							//      so `matmul_imp` exercises `matvec_rowmajor::matvec`);
							// `2`: C-order A with padded strided B (`row_stride > 1`, bypassing
							//      `matvec`; hits `nano_gemm` for `n <= 128` where `m * p <= 4096`
							//      and exercises the strided `gemm_team` path for `n = 160` where
							//      `80 * 80 * 1 = 6400 > NANO_GEMM_THRESHOLD`).
							let layouts: &[u8] =
								if k == 1 { &[0, 1, 2] } else { &[0, 1] };
							for &layout in layouts {
								let (a, b) = make_system(
									n, k, upper, unit, 0x315_001, &mk,
								);
								let a_t = a.transpose().to_owned();
								let a_view = if layout == 0 {
									a.as_ref()
								} else {
									a_t.as_ref().transpose()
								};
								let transpose_b =
									(layout == 1 && k != 1) || layout == 2;
								let mut seq = if transpose_b {
									b.transpose().to_owned()
								} else {
									b.clone()
								};
								let mut par_buf = seq.clone();
								let seq_view = if transpose_b {
									seq.as_mut().transpose_mut()
								} else {
									seq.as_mut()
								};
								let par_view = if transpose_b {
									par_buf.as_mut().transpose_mut()
								} else {
									par_buf.as_mut()
								};
								if layout == 1 && k == 1 {
									core::assert_eq!(par_view.row_stride(), 1);
									core::assert_eq!(a_view.col_stride(), 1);
								}
								if layout == 2 && k == 1 {
									core::assert!(par_view.row_stride() > 1);
								}
								run_solve(
									a_view,
									seq_view,
									upper,
									unit,
									Conj::No,
									Par::Seq,
								);
								stats::enable(true);
								let _ = stats::take();
								run_solve(
									a_view,
									par_view,
									upper,
									unit,
									Conj::No,
									team.reborrow(),
								);
								stats::enable(false);
								let s = stats::take();
								let regions = s.run[2..].iter().sum::<usize>()
									+ s.split[2..].iter().sum::<usize>()
									+ s.gemm_tiled + s
									.gemm_team_kernel;
								core::assert_eq!(
									regions,
									0,
									"threads={threads} n={n} k={k} upper={upper} unit={unit} layout={layout}: dispatched parallel region ({s:?})"
								);
								core::assert_eq!(
									s.gemm_below_floor,
									0,
									"threads={threads} n={n} k={k} upper={upper} unit={unit} layout={layout}: entered gemm_team below floor ({s:?})"
								);
								// Exact bitwise equality holds because `regions == 0` and
								// `gemm_below_floor == 0` confirm both calls ran `Par::Seq`.
								for j in 0..seq.ncols() {
									for i in 0..seq.nrows() {
										core::assert!(
											seq[(i, j)] == par_buf[(i, j)],
											"threads={threads} n={n} k={k} upper={upper} unit={unit} layout={layout}: ({i}, {j}) differs"
										);
									}
								}
							}
						}
					}
				}
			});
		}
	}

	#[test]
	fn single_rhs_bound_covers_both_kernels_on_every_class() {
		use crate::utils::cost::{HostClass, Rates};
		for class in HostClass::ALL {
			let r = Rates::for_class(class);
			for (matvec, gemm) in [
				(r.matvec.of::<f32>(), r.gemm_single.real),
				(r.matvec.of::<f64>(), r.gemm_mac.real),
				(r.matvec.of::<c32>(), r.gemm_single.cplx),
				(r.matvec.of::<c64>(), r.gemm_mac.cplx),
			] {
				for (n, units) in
					[(0, 0.0), (1, 0.0), (145, 5256.0), (146, 5329.0)]
				{
					let bound = single_rhs_estimate_ns(n, matvec, gemm);
					assert_eq!(bound, units * matvec.max(gemm), "{class:?}");
					core::assert!(
						bound >= units * matvec && bound >= units * gemm
					);
				}
			}
		}
		let arm = Rates::for_class(HostClass::Aarch64);
		let below =
			single_rhs_estimate_ns(145, arm.matvec.cplx, arm.gemm_mac.cplx);
		let above =
			single_rhs_estimate_ns(146, arm.matvec.cplx, arm.gemm_mac.cplx);
		assert_eq!(below, 5256.0 * 1.69);
		assert_eq!(above, 5329.0 * 1.69);
		core::assert!(below < 9000.0 && above > 9000.0);
	}

	/// Direct unit test of `narrow_par`: verifies `Par::Seq` and 1-participant
	/// teams stay sequential, `k == 0` narrows to `Par::Seq`, non-native
	/// `fx128` keeps `Par::Team`, and each native scalar narrows below and
	/// retains `Par::Team` above the host's cost floor across the `k == 1`, `1
	/// < k <= 64`, and `k > 64` branches (`colmat-rs#315`).
	#[test]
	fn narrow_par_respects_cost_bounds_and_non_native_scalars() {
		let _gate = crate::utils::team::team_turn();
		// `Par::Seq` stays `Par::Seq` regardless of size.
		core::assert!(matches!(narrow_par::<f64>(Par::Seq, 32, 1), Par::Seq));
		core::assert!(matches!(
			narrow_par::<f64>(Par::Seq, 1024, 256),
			Par::Seq
		));
		// A real 1-participant `Par::Team` (not `with_team(1)`) narrows to `Par::Seq`.
		let team1 = threadteam::Pool::builder()
			.threads(1)
			.acquire_timeout(core::time::Duration::from_secs(30))
			.build()
			.unwrap()
			.into_team(1)
			.expect("an idle pool");
		let mut exec1 = team1.exec(1);
		exec1
			.team(|t| {
				let par = Par::Team(t);
				core::assert_eq!(par.degree(), 1);
				core::assert!(matches!(
					narrow_par::<f64>(par, 2048, 1),
					Par::Seq
				));
			})
			.expect("a team token for an idle team");

		fn check_native<T: ComplexField>(
			team: &mut Par<'_>,
			extra_k1_below: &[usize],
		) {
			// Empty RHS always narrows to `Par::Seq`.
			core::assert!(matches!(
				narrow_par::<T>(team.reborrow(), 2048, 0),
				Par::Seq
			));
			// Concrete small `#315` shapes stay below the floor on every host
			// class.
			for (n, k) in [(32, 1), (64, 1), (96, 1), (32, 20), (8, 80)]
				.into_iter()
				.chain(extra_k1_below.iter().map(|&n| (n, 1)))
			{
				core::assert!(
					matches!(narrow_par::<T>(team.reborrow(), n, k), Par::Seq),
					"expected Par::Seq for ({n}, {k})"
				);
			}
			// Concrete large shapes stay parallel.
			for (n, k) in [(1024, 1), (256, 64), (256, 256)] {
				core::assert!(
					matches!(
						narrow_par::<T>(team.reborrow(), n, k),
						Par::Team(_)
					),
					"expected Par::Team for ({n}, {k})"
				);
			}
			// Rate-derived boundary checks on the host's actual floor for all three `k` regimes.
			let floor_ns = crate::utils::cost::PAYS
				* team.shape().min_dispatch_cost().as_nanos() as f64;
			// `k == 1`: bound both matvec and strided GEMM.
			let mv_rate = crate::utils::cost::rate::matvec()
				.of::<T>()
				.max(crate::utils::cost::gemm_ns_per_mac::<T>());
			let mv_half = ((floor_ns - 1.0) / mv_rate).sqrt();
			let mv_n_below = 2 * (mv_half.floor() as usize).saturating_sub(1);
			let mv_n_above = 2 * (mv_half.ceil() as usize + 1);
			core::assert!(matches!(
				narrow_par::<T>(team.reborrow(), mv_n_below, 1),
				Par::Seq
			));
			core::assert!(matches!(
				narrow_par::<T>(team.reborrow(), mv_n_above, 1),
				Par::Team(_)
			));
			// `1 < k <= 64`: `estimate_ns = (n / 2)^2 * k * gemm_ns_per_mac()`.
			let k_mid = 20usize;
			let gemm_rate = crate::utils::cost::gemm_ns_per_mac::<T>();
			let mid_half =
				((floor_ns - 1.0) / (k_mid as f64 * gemm_rate)).sqrt();
			let mid_n_below = 2 * (mid_half.floor() as usize).saturating_sub(1);
			let mid_n_above = 2 * (mid_half.ceil() as usize + 1);
			core::assert!(matches!(
				narrow_par::<T>(team.reborrow(), mid_n_below, k_mid),
				Par::Seq
			));
			core::assert!(matches!(
				narrow_par::<T>(team.reborrow(), mid_n_above, k_mid),
				Par::Team(_)
			));
			// `k > 64`: `estimate_ns = (n * n * k / 2) * max(gemm_ns_per_mac, rate::gemm_mac)`.
			let k_wide = 80usize;
			let wide_rate =
				gemm_rate.max(crate::utils::cost::rate::gemm_mac().of::<T>());
			let wide_n =
				((floor_ns - 1.0) / ((k_wide / 2) as f64 * wide_rate)).sqrt();
			let wide_n_below = (wide_n.floor() as usize).saturating_sub(1);
			let wide_n_above = wide_n.ceil() as usize + 1;
			core::assert!(matches!(
				narrow_par::<T>(team.reborrow(), wide_n_below, k_wide),
				Par::Seq
			));
			core::assert!(matches!(
				narrow_par::<T>(team.reborrow(), wide_n_above, k_wide),
				Par::Team(_)
			));
		}

		for threads in [4usize, 8] {
			crate::team::with_team(threads, |mut team| {
				// Non-native scalars bypass cost narrowing and keep `Par::Team`.
				core::assert!(matches!(
					narrow_par::<crate::fx128>(team.reborrow(), 32, 1),
					Par::Team(_)
				));
				core::assert!(matches!(
					narrow_par::<crate::fx128>(team.reborrow(), 16, 20),
					Par::Team(_)
				));
				check_native::<f32>(&mut team, &[128, 160]);
				check_native::<f64>(&mut team, &[128, 160]);
				check_native::<c32>(&mut team, &[128, 160]);
				check_native::<c64>(&mut team, &[]);
			});
		}
	}

	/// Small `k = 1` cases of the `#315` grid (`n <= 128`, c64 only through 64) narrow to
	/// `Par::Seq` from the frame-wide floor (`cost::min_team_section_ns`) and not from the token:
	/// a one-column solve that small is below the cheapest section any row `threadteam` ships, so
	/// the decision never reads the token's cost table -- the copy of its three rows (28 ns) is the
	/// per-call constant that made a small call slower on four threads than on one. Pinned as a
	/// decision and as a count of floor rejections, never as a time.
	#[test]
	fn small_trsv_decision_comes_from_the_floor_not_the_token() {
		use core::sync::atomic::Ordering;
		let _gate = crate::utils::team::team_turn();
		fn narrow_k1<T: ComplexField>(
			sizes: &[usize],
			team: &mut Par<'_>,
			calls: &mut usize,
		) {
			for &n in sizes {
				core::assert!(
					matches!(narrow_par::<T>(team.reborrow(), n, 1), Par::Seq),
					"a one-column solve of {n} did not narrow to Par::Seq"
				);
				*calls += 1;
			}
		}
		for threads in [4usize, 8] {
			crate::team::with_team(threads, |mut team| {
				let before =
					crate::utils::cost::FLOOR_REJECTS.load(Ordering::Relaxed);
				let mut calls = 0usize;
				// `c64` stops at 64: the historical Aarch64 GEMM bound at 96
				// exceeds the global floor, though it still rejects against
				// that host's token.
				narrow_k1::<f64>(&[32, 64, 96, 128], &mut team, &mut calls);
				narrow_k1::<f32>(&[32, 64, 96, 128], &mut team, &mut calls);
				narrow_k1::<c32>(&[32, 64, 96, 128], &mut team, &mut calls);
				narrow_k1::<c64>(&[32, 64], &mut team, &mut calls);
				let floor = crate::utils::cost::FLOOR_REJECTS
					.load(Ordering::Relaxed)
					- before;
				core::assert!(
					floor >= calls,
					"{threads}T: {floor} of {calls} small decisions came from the floor"
				);
			});
		}
	}

	/// The sequential recursion (`*_seq`, at most 64 right hand sides on `Par::Seq`) and the
	/// general one it branches off (more than 64 right hand sides) solve an integer system
	/// exactly: `+-1` diagonals, entries in `{-1, 0, 1}` and an integer solution keep every
	/// partial sum an exact integer, whatever the summation order (colmat-rs#315).
	#[test]
	fn sequential_recursion_solves_integer_systems_exactly() {
		let entry = |i: usize, j: usize| ((i * 7 + j * 3) % 3) as f64 - 1.0;
		for n in [1usize, 4, 5, 17, 32, 33, 64, 96, 128, 129, 200] {
			for k in [1usize, 2, 64, 65] {
				for (lower, unit) in
					[(true, false), (true, true), (false, false), (false, true)]
				{
					let a = Mat::<f64>::from_fn(n, n, |i, j| {
						if i == j {
							if (i % 3) == 0 { -1.0 } else { 1.0 }
						} else if (i > j) == lower {
							entry(i, j)
						} else {
							0.0
						}
					});
					let mut eff = a.clone();
					if unit {
						for i in 0..n {
							eff[(i, i)] = 1.0;
						}
					}
					let x = Mat::<f64>::from_fn(n, k, |i, j| {
						((i + 2 * j) % 5) as f64 - 2.0
					});
					let mut rhs = &eff * &x;
					match (lower, unit) {
						(true, false) => solve_lower_triangular_in_place(
							a.as_ref(),
							rhs.as_mut(),
							Par::Seq,
						),
						(true, true) => solve_unit_lower_triangular_in_place(
							a.as_ref(),
							rhs.as_mut(),
							Par::Seq,
						),
						(false, false) => solve_upper_triangular_in_place(
							a.as_ref(),
							rhs.as_mut(),
							Par::Seq,
						),
						(false, true) => solve_unit_upper_triangular_in_place(
							a.as_ref(),
							rhs.as_mut(),
							Par::Seq,
						),
					}
					core::assert!(
						rhs == x,
						"n={n}, k={k}, lower={lower}, unit={unit}"
					);
				}
			}
		}
	}

	/// Small `triangular_solve` calls (`n <= 96` across all four dtypes, plus
	/// `(128, 1)` and strided `(160, 1)` above `NANO_GEMM_THRESHOLD` for
	/// `f32`/`f64`/`c32`, plus `(32, 20)`, `(8, 80)`, and empty RHS) on a
	/// multi-thread team narrow to `Par::Seq` without entering `gemm_team` or
	/// opening parallel sections (`colmat-rs#315`).
	#[test]
	fn small_trsv_and_trsm_stay_sequential_on_team() {
		let _gate = crate::utils::team::team_turn();
		// Confirm `(160, 1)` exceeds `NANO_GEMM_THRESHOLD` (`16^3 = 4096`), so layout `2`
		// exercises the strided `gemm_team` fallback rather than `nano_gemm`.
		let bs = block_size(160);
		core::assert!(bs * (160 - bs) > 16 * 16 * 16);
		check_small_stays_sequential::<f32>(&[128, 160], |re, _| re as f32);
		check_small_stays_sequential::<f64>(&[128, 160], |re, _| re);
		check_small_stays_sequential::<c32>(&[128, 160], |re, im| {
			c32::new(re as f32, im as f32)
		});
		check_small_stays_sequential::<c64>(&[], c64::new);
	}

	/// Large solves (large `n` TRSV, wide `k > 64` short-triangle split, and `n = 256` TRSM)
	/// still dispatch parallel sections on a team and agree with `Par::Seq`.
	#[test]
	fn large_trsv_and_trsm_dispatch_on_team() {
		let _gate = crate::utils::team::team_turn();
		crate::team::with_team(4, |mut team| {
			for (n, k, upper, unit, row_major) in [
				(1024, 1, true, false, false),
				(1024, 1, true, false, true),
				(1024, 1, false, true, false),
				(128, 2048, false, false, false),
				(128, 2048, false, true, false),
				(256, 256, true, false, false),
				(256, 256, true, false, true),
			] {
				let (a, b) = make_system::<f64>(
					n,
					k,
					upper,
					unit,
					0x315_002,
					|re, _| re,
				);
				let a_t = a.transpose().to_owned();
				let a_view = if row_major {
					a_t.as_ref().transpose()
				} else {
					a.as_ref()
				};
				// For `k == 1`, a contiguous C-order vector has `row_stride == 1`; transposing an
				// owned `1 x n` matrix would pad `col_stride` to 64 bytes and bypass `matvec_rowmajor`.
				let transpose_b = row_major && k != 1;
				let mut seq = if transpose_b {
					b.transpose().to_owned()
				} else {
					b.clone()
				};
				let mut par_buf = seq.clone();
				let seq_view = if transpose_b {
					seq.as_mut().transpose_mut()
				} else {
					seq.as_mut()
				};
				let par_view = if transpose_b {
					par_buf.as_mut().transpose_mut()
				} else {
					par_buf.as_mut()
				};
				if row_major && k == 1 {
					core::assert_eq!(par_view.row_stride(), 1);
					core::assert_eq!(a_view.col_stride(), 1);
				}
				run_solve(a_view, seq_view, upper, unit, Conj::No, Par::Seq);
				stats::enable(true);
				let _ = stats::take();
				run_solve(
					a_view,
					par_view,
					upper,
					unit,
					Conj::No,
					team.reborrow(),
				);
				stats::enable(false);
				let s = stats::take();
				let regions = s.run[2..].iter().sum::<usize>()
					+ s.split[2..].iter().sum::<usize>()
					+ s.gemm_tiled + s.gemm_team_kernel;
				core::assert!(
					regions > 0,
					"n={n} k={k} upper={upper} unit={unit} row_major={row_major}: stayed sequential ({s:?})"
				);
				for j in 0..seq.ncols() {
					for i in 0..seq.nrows() {
						core::assert!(
							(seq[(i, j)] - par_buf[(i, j)]).abs() < 1e-10,
							"n={n} k={k} upper={upper} unit={unit} row_major={row_major}: ({i}, {j}) differs"
						);
					}
				}
			}
		});
	}

	/// Non-power-of-two dimensions (including `n = 34`, where `block_size(34) = 2` leaves a
	/// larger `32 x 32` child) agree between `Par::Team` and `Par::Seq`.
	#[test]
	fn odd_dimensions_agree_with_serial() {
		let _gate = crate::utils::team::team_turn();
		crate::team::with_team(4, |mut team| {
			for (n, k) in
				[(5, 1), (17, 1), (33, 1), (34, 1), (65, 70), (129, 70)]
			{
				for upper in [false, true] {
					for unit in [false, true] {
						for conj in [Conj::No, Conj::Yes] {
							let (a, b) = make_system::<c64>(
								n,
								k,
								upper,
								unit,
								0x315_003,
								c64::new,
							);
							let mut seq = b.clone();
							let mut par_buf = b.clone();
							run_solve(
								a.as_ref(),
								seq.as_mut(),
								upper,
								unit,
								conj,
								Par::Seq,
							);
							run_solve(
								a.as_ref(),
								par_buf.as_mut(),
								upper,
								unit,
								conj,
								team.reborrow(),
							);
							for j in 0..k {
								for i in 0..n {
									core::assert!(
										(seq[(i, j)] - par_buf[(i, j)]).norm()
											< 1e-10,
										"n={n} k={k} upper={upper} unit={unit} conj={conj:?}: ({i}, {j}) differs"
									);
								}
							}
						}
					}
				}
			}
		});
	}
}

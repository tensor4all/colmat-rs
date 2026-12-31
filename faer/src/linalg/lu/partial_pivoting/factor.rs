#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod short;
use crate::internal_prelude::*;
use crate::perm::swap_rows_idx;
use crate::{assert, debug_assert};
#[inline]
pub(crate) fn swap_elems<T: ComplexField>(
	col: ColMut<'_, T>,
	i: usize,
	j: usize,
) {
	debug_assert!(all(i < col.nrows(), j < col.nrows()));
	let rs = col.row_stride();
	let col = col.as_ptr_mut();
	unsafe {
		let a = col.offset(i as isize * rs);
		let b = col.offset(j as isize * rs);
		core::ptr::swap(a, b);
	}
}
/// The first row of the largest `abs1` among the lanes of `val` (each lane holds the first row at
/// which it saw its maximum, so the smallest tied row is the first row of the column): the scalar
/// search's choice, whatever the lane count. 0 when every value is zero (or NaN), as there.
#[inline(always)]
fn first_of_max<T: ComplexField, S: pulp::Simd>(
	simd: &SimdCtx<'_, T, S>,
	val: colmat_traits::RealReg<T::SimdVec<S>>,
	idx: T::SimdIndex<S>,
) -> usize {
	let best = simd.reduce_max_real(val);
	let is_best = (**simd).ge(val, simd.splat_real(&best));
	let tied =
		simd.iselect(is_best, idx, simd.isplat(T::Index::truncate(usize::MAX)));
	let lanes = bytemuck::cast_slice::<T::SimdIndex<S>, T::Index>(
		core::slice::from_ref(&tied),
	);
	lanes.iter().map(|i| i.zx()).min().unwrap_or(0)
}

/// One column step of the leaf on contiguous columns, in one pass per column: `lhs` (rows below
/// the pivot of the pivot column) is scaled by `inv` when given, then `rest[.., c] -= lhs *
/// urow[c]` for every column of `rest`, and the first row of `rest[.., 0]` with the largest `abs1`
/// is returned (the next pivot, found while that column is written). With `lhs` empty of columns
/// to update, only the search runs when `search_lhs`: the first column of a leaf.
fn leaf_step_simd<T: ComplexField>(
	lhs: ColMut<'_, T, usize, ContiguousFwd>,
	rest: MatMut<'_, T, usize, usize, ContiguousFwd>,
	urow: RowRef<'_, T, usize>,
	inv: Option<T>,
	search_lhs: bool,
) -> usize {
	struct Impl<'a, 'M, 'N, T: ComplexField> {
		lhs: ColMut<'a, T, Dim<'M>, ContiguousFwd>,
		rest: MatMut<'a, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		urow: RowRef<'a, T, Dim<'N>>,
		inv: Option<T>,
		search_lhs: bool,
	}
	impl<'a, 'M, 'N, T: ComplexField> pulp::WithSimd for Impl<'a, 'M, 'N, T> {
		type Output = usize;

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> usize {
			let Self {
				mut lhs,
				mut rest,
				urow,
				inv,
				search_lhs,
			} = self;
			let M = lhs.nrows();
			let N = rest.ncols();
			let simd = SimdCtx::<'_, T, S>::new(T::simd_ctx(simd), M);
			let lanes = core::mem::size_of::<T::SimdVec<S>>()
				/ core::mem::size_of::<T>();
			let inc = simd.isplat(T::Index::truncate(lanes));
			let iota = T::simd_iota(&simd.0);
			let indices = simd.indices();
			let mut best_val = colmat_traits::RealReg(simd.zero());
			let mut best_idx = simd.izero();
			let track =
				|x: T::SimdVec<S>,
				 idx: T::SimdIndex<S>,
				 best_val: &mut colmat_traits::RealReg<T::SimdVec<S>>,
				 best_idx: &mut T::SimdIndex<S>| {
					let v = simd.abs1(x);
					let better = (*simd).gt(v, *best_val);
					*best_val = colmat_traits::RealReg(
						simd.select(better, v.0, best_val.0),
					);
					*best_idx = simd.iselect(better, idx, *best_idx);
				};
			// `x - l * u` in one fused multiply-add: the rounding of the scalar leaf's rank one
			// `matmul`, so the factor, and the pivots of near ties, do not depend on the layout
			// (a strided panel takes the scalar leaf)
			let update =
				|l: T::SimdVec<S>, u: T::SimdVec<S>, x: T::SimdVec<S>| {
					simd.mul_add(l, u, x)
				};
			if let Some(inv) = inv {
				let inv = simd.splat(&inv);
				simd_iter!(for i in [indices] {
					let x = simd.read(lhs.rb(), i);
					simd.write(lhs.rb_mut(), i, simd.mul(x, inv));
				});
			}
			if search_lhs {
				let mut idx = iota;
				simd_iter!(for i in [indices] {
					track(
						simd.read(lhs.rb(), i),
						idx,
						&mut best_val,
						&mut best_idx,
					);
					idx = simd.iadd(idx, inc);
				});
				let _ = idx;
				return first_of_max(&simd, best_val, best_idx);
			}
			let lhs = lhs.rb();
			for j in N.indices() {
				let u = simd.splat(&-urow[j].copy());
				let mut dst = rest.rb_mut().col_mut(j);
				if *j == 0 {
					let mut idx = iota;
					simd_iter!(for i in [indices] {
						let x = update(
							simd.read(lhs, i),
							u,
							simd.read(dst.rb(), i),
						);
						simd.write(dst.rb_mut(), i, x);
						track(x, idx, &mut best_val, &mut best_idx);
						idx = simd.iadd(idx, inc);
					});
					let _ = idx;
				} else {
					simd_iter!(for i in [indices] {
						let x = update(
							simd.read(lhs, i),
							u,
							simd.read(dst.rb(), i),
						);
						simd.write(dst.rb_mut(), i, x);
					});
				}
			}
			if *N == 0 {
				0
			} else {
				first_of_max(&simd, best_val, best_idx)
			}
		}
	}
	with_dim!(M, lhs.nrows());
	with_dim!(N, rest.ncols());
	dispatch!(
		Impl {
			lhs: lhs.as_row_shape_mut(M),
			rest: rest.as_shape_mut(M, N),
			urow: urow.as_col_shape(N),
			inv,
			search_lhs,
		},
		Impl,
		T
	)
}

/// The leaf on contiguous columns: the scalar leaf's steps (search, swap of the whole row, scaling,
/// rank one update of the leaf's columns) with the scaling, the update and the next column's search
/// in one SIMD pass per column, and no `matmul` call per column.
fn lu_in_place_unblocked_simd<I: Index, T: ComplexField>(
	mut matrix: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
) -> usize {
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	if let Some(count) = short::try_factor(matrix.rb_mut(), start, end, trans) {
		return count;
	}
	factor_panel(matrix.rb_mut(), start, end, trans, leaf_step_simd)
}

fn factor_panel<I: Index, T: ComplexField>(
	matrix: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
	step: impl Fn(
		ColMut<'_, T, usize, ContiguousFwd>,
		MatMut<'_, T, usize, usize, ContiguousFwd>,
		RowRef<'_, T, usize>,
		Option<T>,
		bool,
	) -> usize,
) -> usize {
	let mut matrix = matrix.try_as_col_major_mut().unwrap();
	let m = matrix.nrows();
	let mut n_trans = 0;
	let mut imax = {
		let col = matrix.rb_mut().col_mut(start);
		let empty = MatMut::from_column_major_slice_mut(&mut [], m, 0)
			.try_as_col_major_mut()
			.unwrap();
		step(col, empty, RowRef::from_slice(&[]), None, true)
	};
	for j in start..end {
		let row = j - start;
		trans[row] = I::truncate(imax - row);
		if imax != row {
			// The view already has contiguous columns. Swap in each
			// slice, including the columns outside the active panel.
			for col in matrix.rb_mut().col_iter_mut() {
				col.as_slice_mut().swap(row, imax);
			}
			n_trans += 1;
		}
		let panel = matrix.rb_mut().get_mut(.., j..end);
		let (top, bottom) = panel.split_at_row_mut(row + 1);
		let top = top.rb();
		let pivot = top[(row, 0)].copy();
		let (mut lhs, rest) = bottom.split_at_col_mut(1);
		let mut inv = None;
		// An exactly zero pivot column is a singular factor, not a division: OpenBLAS's
		// `getf2_k` leaves the (all zero) column alone instead of scaling it by infinity.
		if pivot != zero() {
			if pivot.abs() >= min_positive() {
				inv = Some(pivot.recip());
			} else {
				// see the scalar leaf: a subnormal pivot divides elementwise, rescaled
				let shift = &max_positive::<T::Real>();
				let pivot = &pivot.mul_real(shift);
				for i in 0..lhs.nrows() {
					lhs[(i, 0)] = &lhs[(i, 0)].mul_real(shift) / pivot;
				}
			}
		}
		let urow = top.row(row).subcols(1, end - j - 1);
		let next = step(lhs.col_mut(0), rest, urow, inv, false);
		imax = row + 1 + next;
	}
	n_trans
}

fn lu_in_place_unblocked<I: Index, T: ComplexField>(
	matrix: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
) -> usize {
	if start == end {
		return 0;
	}
	// real types only: the lane indices of the complex search were not right (the scalar leaf
	// stays the complex one)
	if const { T::SIMD_CAPABILITIES.is_simd() && T::IS_REAL }
		&& matrix.row_stride() == 1
	{
		lu_in_place_unblocked_simd(matrix, start, end, trans)
	} else {
		lu_in_place_unblocked_scalar(matrix, start, end, trans)
	}
}
/// Fewest rows one member of a panel group owns in
/// [`lu_in_place_unblocked_team`]: below it the barrier of a column costs more
/// than the rows it hands over.
const TEAM_LEAF_MIN_ROWS: usize = 128;
/// Widest matrix (columns, including the ones left of the leaf, whose rows the
/// swaps move too) the team leaf exchanges rows of through its shared buffers.
const TEAM_LEAF_MAX_COLS: usize = 128;

/// The leaf on a panel group: [`lu_in_place_unblocked_simd`] with the rows of
/// the matrix split into contiguous blocks, one per member of `par`. One
/// barrier per column:
///
/// 1. every member holds the first row of its block with the largest `abs1` of
///    the column (found in the same pass as the previous column's update), and
///    publishes it with that row's data and the data of the diagonal row, which
///    the swap needs;
/// 2. barrier; every member reduces the candidates in block order with a strict
///    `>`, which picks the first row of the column's maximum, the serial
///    search's choice whatever the blocks; then each member writes the rows of
///    the swap that it owns, scales and updates its own rows with
///    [`leaf_step_simd`] and finds its next candidate.
///
/// The scaling and the update are per element and use the serial leaf's
/// operations, so the leaf's output is bit for bit the serial leaf's (the
/// levels around it in a panel group are not, on aarch64: #338). Slots are
/// double-buffered by the parity of the column, so a member that is ahead never
/// overwrites what a slower one still reads. `None` when the leaf does
/// not qualify (not a contiguous real SIMD column-major matrix, too few rows,
/// too wide, `par` narrower than two): the caller then runs the serial leaf.
#[cfg(feature = "threadteam")]
fn lu_in_place_unblocked_team<I: Index, T: ComplexField>(
	matrix: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
	par: Par,
) -> Option<usize> {
	use crate::utils::thread::{Ptr, with_width};
	if !(const { T::SIMD_CAPABILITIES.is_simd() && T::IS_REAL })
		|| matrix.row_stride() != 1
		|| end <= start
	{
		return None;
	}
	let (m, ncols, cs) = (matrix.nrows(), matrix.ncols(), matrix.col_stride());
	let w = end - start;
	let a = Ord::min(par.degree(), m / TEAM_LEAF_MIN_ROWS);
	if a < 2 || ncols > TEAM_LEAF_MAX_COLS || w > m {
		return None;
	}
	let base = Ptr(matrix.as_ptr_mut());
	let blk = m.div_ceil(a).next_multiple_of(8);
	let bound = move |r: usize| Ord::min(m, r * blk);
	let owner = move |i: usize| Ord::min(i / blk, a - 1);
	// per parity `q`: `a` candidate rows then the diagonal row, each `ncols`
	// long
	let mut rows = alloc::vec![zero::<T>(); 2 * (a + 1) * ncols];
	let mut vals = alloc::vec![zero::<T::Real>(); 2 * a];
	let mut idxs = alloc::vec![usize::MAX; 2 * a];
	let rows_p = Ptr(rows.as_mut_ptr());
	let vals_p = Ptr(vals.as_mut_ptr());
	let idxs_p = Ptr(idxs.as_mut_ptr());
	let trans_p = Ptr(trans.as_mut_ptr());
	let n_trans = core::sync::atomic::AtomicUsize::new(0);
	let body = |me: &threadteam::Participant<'_>| {
		// whole pointers, not their fields: only `Ptr` is `Sync`
		let (base, rows_p, vals_p, idxs_p, trans_p) =
			(base, rows_p, vals_p, idxs_p, trans_p);
		let r = me.index();
		let (lo, hi) = (bound(r), bound(r + 1));
		// SAFETY (all accesses below): rows `lo..hi` of the matrix are written
		// by this member only; the shared buffers of parity `q` are written
		// before the barrier of the column and read after it, and a write of
		// parity `q` again comes after the next column's barrier, which
		// every reader of the first passed.
		let view = |r0: usize, r1: usize, c0: usize, c1: usize| unsafe {
			MatMut::<T>::from_raw_parts_mut(
				base.0.offset(r0 as isize + c0 as isize * cs),
				r1 - r0,
				c1 - c0,
				1,
				cs,
			)
		};
		let read_row = |i: usize, out: *mut T| unsafe {
			for k in 0..ncols {
				*out.add(k) =
					(*base.0.offset(i as isize + k as isize * cs)).copy();
			}
		};
		let write_row = |i: usize, src: *const T| unsafe {
			for k in 0..ncols {
				*base.0.offset(i as isize + k as isize * cs) =
					(*src.add(k)).copy();
			}
		};
		// a candidate: its row and the modulus of its entry, or none
		let candidate = |row: usize, col: usize| -> (usize, T::Real) {
			let v = unsafe {
				(*base.0.offset(row as isize + col as isize * cs)).abs1()
			};
			(row, if v > zero() { v } else { zero() })
		};
		let mut cand = (usize::MAX, zero::<T::Real>());
		if lo < hi {
			let col = view(lo, hi, start, start + 1)
				.col_mut(0)
				.try_as_col_major_mut()
				.unwrap();
			let empty =
				MatMut::from_column_major_slice_mut(&mut [], hi - lo, 0)
					.try_as_col_major_mut()
					.unwrap();
			let next =
				leaf_step_simd(col, empty, RowRef::from_slice(&[]), None, true);
			cand = candidate(lo + next, start);
		}
		let mut count = 0usize;
		for c in 0..w {
			let q = c & 1;
			let slot =
				|k: usize| unsafe { rows_p.0.add((q * (a + 1) + k) * ncols) };
			unsafe {
				*vals_p.0.add(q * a + r) = cand.1.clone();
				*idxs_p.0.add(q * a + r) = cand.0;
			}
			if cand.0 != usize::MAX {
				read_row(cand.0, slot(r));
			}
			if owner(c) == r {
				read_row(c, slot(a));
			}
			// `Err`: a member panicked, and the panic reaches the caller when
			// the section ends
			if me.barrier().is_err() {
				crate::utils::team::end_of_job();
				return;
			}
			// the first row of the largest modulus: the first member holding
			// one wins a tie
			let mut win = usize::MAX;
			let (mut best_idx, mut best_val) = (usize::MAX, zero::<T::Real>());
			for k in 0..a {
				let i = unsafe { *idxs_p.0.add(q * a + k) };
				if i == usize::MAX {
					continue;
				}
				let v = unsafe { (*vals_p.0.add(q * a + k)).clone() };
				if win == usize::MAX || v > best_val {
					win = k;
					best_idx = i;
					best_val = v;
				}
			}
			let imax = best_idx;
			if r == 0 {
				unsafe { *trans_p.0.add(c) = I::truncate(imax - c) };
			}
			let (pivot_row, old_row) = (slot(win), slot(a));
			if imax != c {
				count += 1;
				if owner(c) == r {
					write_row(c, pivot_row);
				}
				if owner(imax) == r {
					write_row(imax, old_row);
				}
			}
			let col = start + c;
			let pivot = unsafe { (*pivot_row.add(col)).copy() };
			let lo2 = Ord::max(lo, c + 1);
			let mut inv = None;
			if lo2 < hi {
				let mut lhs_col = view(lo2, hi, col, col + 1);
				if pivot != zero() {
					if pivot.abs() >= min_positive() {
						inv = Some(pivot.recip());
					} else {
						let shift = &max_positive::<T::Real>();
						let pivot = &pivot.mul_real(shift);
						for i in 0..hi - lo2 {
							lhs_col[(i, 0)] =
								&lhs_col[(i, 0)].mul_real(shift) / pivot;
						}
					}
				}
				let lhs = lhs_col.col_mut(0).try_as_col_major_mut().unwrap();
				let rest =
					view(lo2, hi, col + 1, end).try_as_col_major_mut().unwrap();
				let urow = RowRef::from_slice(unsafe {
					core::slice::from_raw_parts(
						pivot_row.add(col + 1),
						end - col - 1,
					)
				});
				let next = leaf_step_simd(lhs, rest, urow, inv, false);
				cand = if c + 1 < w {
					candidate(lo2 + next, col + 1)
				} else {
					(usize::MAX, zero())
				};
			} else {
				cand = (usize::MAX, zero());
			}
		}
		if r == 0 {
			n_trans.store(count, core::sync::atomic::Ordering::Relaxed);
		}
		crate::utils::team::end_of_job();
	};
	with_width(par, a, |par| match par {
		Par::Team(team) => team.run_with(body),
		_ => unreachable!("a width of two or more is a team"),
	});
	Some(n_trans.load(core::sync::atomic::Ordering::Relaxed))
}
#[allow(clippy::mut_range_bound)] // the mutated binding is the argmax, not the loop bound
fn lu_in_place_unblocked_scalar<I: Index, T: ComplexField>(
	matrix: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
) -> usize {
	let mut matrix = matrix;
	let m = matrix.nrows();
	let mut n_trans = 0;
	for j in start..end {
		let col = j;
		let row = j - start;
		let t = &mut trans[row];
		let mut argmax = row;
		let mut max = zero();
		for i in row..m {
			let abs = matrix[(i, col)].abs1();
			if abs > max {
				max = abs;
				argmax = i;
			}
		}
		*t = I::truncate(argmax - row);
		if argmax != row {
			swap_rows_idx(matrix.rb_mut(), row, argmax);
			n_trans += 1;
		}
		let mut matrix = matrix.rb_mut().get_mut(.., start..end);
		// An exactly zero pivot column is a singular factor, not a division: OpenBLAS's
		// `getf2_k` leaves the (all zero) column alone instead of scaling it by infinity.
		let pivot = matrix[(row, row)].copy();
		if pivot != zero() {
			if pivot.abs() >= min_positive() {
				let inv = &pivot.recip();
				for i in row + 1..m {
					matrix[(i, row)] *= inv;
				}
			} else {
				// the reciprocal of a subnormal pivot overflows, and the complex quotient
				// forms its squared denominator, so rescale both operands instead: a power
				// of two keeps the scaling exact and the squares in range (`dgetf2`
				// divides elementwise below `SFMIN`)
				let shift = &max_positive::<T::Real>();
				let pivot = &pivot.mul_real(shift);
				for i in row + 1..m {
					matrix[(i, row)] =
						&matrix[(i, row)].mul_real(shift) / pivot;
				}
			}
		}
		let (_, A01, A10, A11) = matrix.rb_mut().split_at_mut(row + 1, row + 1);
		let A01 = A01.row(row);
		let A10 = A10.col(row);
		linalg::matmul::matmul(
			A11,
			Accum::Add,
			A10.as_mat(),
			A01.as_mat(),
			-one::<T>(),
			Par::Seq,
		);
	}
	n_trans
}
/// Sections of the trailing update of one recursion level: the left half's row swaps with the
/// triangular solve (one section over column chunks of the right half), then the product; the
/// second runs on caches the first filled or evicted, so the two are counted as the cold-region
/// rule of the thresholds design (provisional).
const TRAILING_UPDATE_SECTIONS: u32 = 2;
/// Fewest columns of the right half one member swaps and solves in a trailing update.
const MIN_CHUNK_COLS: usize = 2;
/// Sections of the swap stage of one level when both the columns left of the panel and the
/// columns right of it are swapped: the two blocks one after the other, each a split of its
/// columns; memory bound, so a section costs more than its share of the work (provisional,
/// from the thresholds design). No caller reaches it since #276 (#296).
const SWAP_STAGE_SECTIONS: u32 = 4;
/// Sections of the swap stage when one side holds every column (the first panel of a wide
/// matrix, the last of a tall one): one split of the columns over the whole budget.
const SWAP_ONE_SIDE_SECTIONS: u32 = 1;
use crate::utils::cost::{
	gemm_ns_per_mac, max_region_width, par_width_time_upto, rate, serial_time,
};
use crate::utils::thread::with_width;

pub use crate::utils::cost::ParThreshold;

/// The width the trailing update (`b` row swaps over `cols` columns, `b x cols` solve,
/// `rows x cols x b` product) of a level runs at (1: sequential). [`ParThreshold::Derived`] is
/// the paying width of `par` with the lowest predicted parallel cost; [`Fixed`](ParThreshold::Fixed)
/// is an explicit floor in `f64` elements of the updated block, counted in flops (a complex element
/// carries four times the arithmetic), and takes the whole degree above it.
fn trailing_update_width<T: ComplexField>(
	par: &Par,
	par_threshold: ParThreshold,
	rows: usize,
	cols: usize,
	b: usize,
) -> usize {
	let floor = match par_threshold {
		ParThreshold::Never => return 1,
		ParThreshold::Fixed(n) => n,
		ParThreshold::Derived => {
			let macs = cols.saturating_mul(
				b.saturating_mul(b) / 2 + rows.saturating_mul(b),
			);
			// the region also applies the left half's `b` row swaps to its `cols` columns
			return par_width_time_upto(
				par,
				serial_time(macs, gemm_ns_per_mac::<T>())
					+ serial_time(
						b.saturating_mul(cols),
						rate::lu_swap().of::<T>(),
					),
				TRAILING_UPDATE_SECTIONS,
				max_region_width(par.degree()),
			);
		},
	};
	let work = rows.saturating_mul(cols).saturating_mul(if T::IS_REAL {
		2
	} else {
		8
	});
	if work > floor.saturating_mul(2) {
		par.degree()
	} else {
		1
	}
}

/// The width the swap stage (`n` row swaps over `cols` columns of an `m` row matrix) runs at;
/// `par_threshold` as in [`trailing_update_width`], where an explicit value counts `m * cols`
/// elements.
fn swap_stage_width<T: ComplexField>(
	par: &Par,
	par_threshold: ParThreshold,
	m: usize,
	n: usize,
	cols: usize,
	one_side: bool,
) -> usize {
	match par_threshold {
		ParThreshold::Never => 1,
		ParThreshold::Fixed(floor) => {
			if m.saturating_mul(cols) > floor {
				par.degree()
			} else {
				1
			}
		},
		ParThreshold::Derived => par_width_time_upto(
			par,
			serial_time(n.saturating_mul(cols), rate::lu_swap().of::<T>()),
			if one_side {
				SWAP_ONE_SIDE_SECTIONS
			} else {
				SWAP_STAGE_SECTIONS
			},
			max_region_width(par.degree()),
		),
	}
}
/// Applies the transpositions `trans` (row `j` with row `j + trans[j]`, in order) to every
/// column of `mat`.
fn apply_transpositions<I: Index, T: ComplexField>(
	mat: MatMut<'_, T>,
	trans: &[I],
) {
	let mut mat = mat;
	// a row-major block swaps whole rows, each a contiguous run (tensor4all/faer#314): the column
	// walk below would touch a cache line per element
	if is_row_major(mat.rb()) {
		for (j, &t) in trans.iter().enumerate() {
			swap_rows_idx(mat.rb_mut(), j, t.zx() + j);
		}
		return;
	}
	for j in 0..mat.ncols() {
		let mut col = mat.rb_mut().col_mut(j);
		for (j, &t) in trans.iter().enumerate() {
			swap_elems(col.rb_mut(), j, t.zx() + j);
		}
	}
}
/// Whether `mat` is row-major (`|col_stride| = 1`, `|row_stride| != 1`): the layout the native
/// row-major path of [`lu_in_place`] takes (tensor4all/faer#314). A matrix with one row or one
/// column has a unit stride on both sides when it is contiguous and counts as column-major.
#[inline]
fn is_row_major<T>(mat: MatRef<'_, T>) -> bool {
	mat.col_stride().unsigned_abs() == 1 && mat.row_stride().unsigned_abs() != 1
}

/// The leaf of a row-major matrix: the `m x w` panel (columns `start..end`, `w` at most the
/// recursion threshold) is copied into the column-major `buf`, factored there by the column-major
/// leaf -- the same search, swaps and arithmetic, so the same pivots and the same bits -- and
/// copied back; the panel's row swaps then reach the other columns of `A` as whole-row swaps,
/// which are contiguous in this layout. `buf` holds at least `m * w` elements.
fn lu_in_place_unblocked_row_major<I: Index, T: ComplexField>(
	A: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
	buf: &mut [T],
) -> usize {
	let mut A = A;
	let (m, w) = (A.nrows(), end - start);
	if w == 0 {
		return 0;
	}
	let mut panel =
		MatMut::from_column_major_slice_mut(&mut buf[..m * w], m, w);
	copy_panel(panel.rb_mut(), A.rb().subcols(start, w));
	let n_trans = lu_in_place_unblocked(panel.rb_mut(), 0, w, trans);
	copy_panel(A.rb_mut().subcols_mut(start, w), panel.rb());
	let (left, right) = A.split_at_col_mut(start);
	apply_transpositions(left, &trans[..w]);
	let rest = right.ncols() - w;
	apply_transpositions(right.subcols_mut(w, rest), &trans[..w]);
	n_trans
}

/// `dst = src` for a leaf panel (`m x w`, `w` at most the recursion threshold), a row at a time:
/// one side is row-major, so each row is a contiguous run of `w` elements on that side and `w`
/// column streams on the other. Measured against [`linalg::copy_across_layouts_block`]'s tiles on
/// a `4096 x 256` `f64` matrix (Apple M5 Max, one thread): the panel copies of a factorization,
/// with the leaves' swaps of the other columns, took 0.69 ms this way against 1.58 ms through the
/// tiles.
fn copy_panel<T: ComplexField>(dst: MatMut<'_, T>, src: MatRef<'_, T>) {
	let mut dst = dst;
	let (m, w) = src.shape();
	for i in 0..m {
		for j in 0..w {
			dst[(i, j)] = src[(i, j)].copy();
		}
	}
}

/// The column-major panel buffer of [`lu_in_place_unblocked_row_major`] for an `m x n` matrix
/// factored over `n` columns: `m * min(n, recursion_threshold)` elements, as every leaf is at most
/// that wide and has at most `m` rows (the leaves run one after the other, so one buffer serves
/// them all). Empty unless `A` is row-major.
fn row_major_leaf_buffer<T: ComplexField>(
	A: MatRef<'_, T>,
	n: usize,
	params: &PartialPivLuParams,
) -> alloc::vec::Vec<T> {
	if !is_row_major(A) {
		return alloc::vec::Vec::new();
	}
	let w = Ord::min(n, Ord::max(params.recursion_threshold, 1));
	alloc::vec![zero::<T>(); A.nrows() * w]
}

pub(crate) fn lu_in_place_recursion<I: Index, T: ComplexField>(
	A: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
	par: Par,
	params: Spec<PartialPivLuParams, T>,
) -> usize {
	let mut buf = row_major_leaf_buffer(A.rb(), end - start, &params.config);
	lu_in_place_recursion_imp(
		A, start, end, trans, par, params, &mut buf, 0, false,
	)
}

/// Width of a node's left half: half of it, rounded up to a multiple of 16 (of the next power of
/// two below 32).
#[inline]
fn left_width(n: usize) -> usize {
	let half = n / 2;
	let pow = Ord::min(16, half.next_power_of_two());
	half.next_multiple_of(pow)
}

/// Widest panel the look-ahead factors on the leader (see [`lookahead_panel`]): a panel this
/// narrow gains nothing from the team (at n = 512, 8 threads, the levels up to 64 columns took
/// 546 us against 581 us on one thread), so the leader loses nothing by factoring it alone.
/// Median ms, `f64`, column-major, dense leading dimension, evo (Ryzen AI 9 HX 470, boost off),
/// `T` threads on one L3 domain (`taskset 0-3` / `4-11`), with the [`lookahead_pays`] gate off:
///
/// | panel | 4T 256 | 4T 257 | 4T 512 | 8T 511 | 8T 513 | 8T 1024 |
/// |-------|--------|--------|--------|--------|--------|---------|
/// | off   | 0.321  | 0.322  | 1.556  | 1.128  | 1.174  | 5.80    |
/// | 16    | 0.339  | 0.339  | 1.671  | 1.158  | 1.208  | 5.93    |
/// | 32    | 0.340  | 0.341  | 1.624  | 1.179  | 1.217  | 5.89    |
/// | 64    | 0.312  | 0.310  | 1.518  | 1.094  | 1.145  | 5.80    |
/// | 128   | 0.327  | 0.307  | 1.467  | 1.141  | 1.181  | 5.82    |
/// | 256   | 0.323  | 0.323  | 1.551  | 1.133  | 1.183  | 6.02    |
///
/// A node whose right child is 64 columns or narrower does not look ahead: its half-width panel
/// was 2-3 % slower at every 8-thread size from 255 to 1024.
const LOOKAHEAD_PANEL: usize = 64;
/// Narrowest team on which a level looks ahead: the far product runs on the other members, and on
/// fewer than three of them it loses more than the panel hides.
const LOOKAHEAD_MIN_WIDTH: usize = 4;
/// Cost of a multiply-add of the panel factorization, in multiply-adds of the trailing product:
/// on one thread the levels up to 64 columns of an n = 512 factorization ran at 8.1 G
/// multiply-adds per second against the product's 15.5 G (evo, `f64`). See [`lookahead_pays`].
///
/// These three constants are fixed, not derived: they were measured for `f64` on one host (evo, one
/// L3 domain) and are applied unchanged to `f32`, `c64` and `c32` and to other hosts. That is a
/// gap, not a claim of independence: the `c64` leaf costs about four times the `f64` leaf per
/// column, and whether the panel-to-product ratio of 2 holds for it (or for `f32`/`c32`) has not
/// been measured. They are constants because only `f64` was scanned. They decide only whether a
/// level looks ahead; the factorization agrees either way within the bound of
/// `lu::tests::par_identity::lookahead_does_not_change_the_factorization`.
const LOOKAHEAD_PANEL_COST: usize = 2;

/// Whether a level of `p` participants gains by looking ahead. Without it the level spends
/// `F / p + P` (the far product `F` on the team, then the panel `P`, sequential in effect); with
/// it `max(P, F / (p - 1))`. The difference is positive exactly when `P > F / (p (p - 1))`: the
/// panel must outlast what the leader's share of the far product costs the others. `P` is the
/// panel's `rows * panel^2 / 2` multiply-adds at [`LOOKAHEAD_PANEL_COST`] times the product's
/// rate, `F` is `rows * far_cols * b`. Without the gate the 64-column look-ahead was 5.7 % slower
/// at 4T n = 1024 and 3 % at 8T n = 1536, where the leader waits on a long far product; with it
/// those two are 2 % faster and level.
fn lookahead_pays(
	rows: usize,
	panel: usize,
	far_cols: usize,
	b: usize,
	p: usize,
) -> bool {
	let panel_macs = rows.saturating_mul(panel).saturating_mul(panel) / 2;
	let far_macs = rows.saturating_mul(far_cols).saturating_mul(b);
	LOOKAHEAD_PANEL_COST
		.saturating_mul(panel_macs)
		.saturating_mul(p.saturating_mul(p.saturating_sub(1)))
		> far_macs
}

/// Widths of the panel group the step model offers, the leader included (1: the
/// leader alone).
const PANEL_GROUPS: [usize; 6] = [1, 2, 4, 8, 16, 32];
/// Cost of one column's barrier on a panel group, per `1 + log2(a)`, ns. QR's
/// `PANEL_TEAM` is one ratio of the panel's serial time because a QR panel is
/// blocks of work between a few syncs; an LU panel syncs once per column, so
/// its time on `a` members is `P(1) / a` plus that sync: `P(a) = P(1) / a +
/// cols * PANEL_SYNC_NS * (1 + log2 a)`. Measured with
/// `tests::panel_speedup_probe` (evo, Ryzen AI 9 HX 470, one L3 domain, 8
/// threads, `f64`, 64 columns, median of 100), ms:
///
/// | rows | a = 1 | 2     | 4     | 8     |
/// |------|-------|-------|-------|-------|
/// | 1024 | 0.217 | 0.163 | 0.136 | 0.155 |
/// | 2048 | 0.446 | 0.268 | 0.177 | 0.163 |
/// | 4096 | 0.878 | 0.495 | 0.283 | 0.203 |
/// | 8192 | 1.842 | 0.981 | 0.534 | 0.312 |
///
/// i.e. 55, 80 and 100 us over `P(1) / a` at 2, 4 and 8 members: 0.45 us per
/// column and level.
const PANEL_SYNC_NS: f64 = 450.0;

/// The panel group of a look-ahead step on `p = par.degree()` participants:
/// `Some(1)` is the leader alone (the look-ahead of #239, gated by
/// [`lookahead_pays`]), `Some(a)` a group of `a` members that factors the panel
/// together, `None` no look-ahead. The step model of QR's
/// `cost::lookahead_width`: one step either runs the panel on the leader and
/// then the far product on the team, `P(1) + F / p`, or the panel on `a`
/// members next to the far product on the other `p - a`, `max(P(a), F / (p -
/// a))` plus one split, with `P(1)` and `F` serial estimates at the
/// product's rate ([`LOOKAHEAD_PANEL_COST`] for the panel) and `P(a)` from
/// [`PANEL_SYNC_NS`]. A group is offered from 8 participants on and only when
/// it beats the leader alone. `forced` (tests, `0` for the model) takes that
/// group width whatever the model says.
fn lookahead_group<T: ComplexField>(
	par: &Par,
	rows: usize,
	panel: usize,
	far_cols: usize,
	b: usize,
	forced: usize,
) -> Option<usize> {
	let p = par.degree();
	if p < 2 {
		return None;
	}
	if forced != 0 {
		return Some(Ord::min(forced, p - 1));
	}
	let one = lookahead_pays(rows, panel, far_cols, b, p).then_some(1);
	if p < 8 {
		return one;
	}
	let ns = gemm_ns_per_mac::<T>();
	let panel_macs = rows.saturating_mul(panel).saturating_mul(panel) / 2;
	let panel_1 =
		serial_time(LOOKAHEAD_PANEL_COST.saturating_mul(panel_macs), ns)
			.as_secs_f64();
	let far = serial_time(rows.saturating_mul(far_cols).saturating_mul(b), ns)
		.as_secs_f64();
	let split = par
		.shape()
		.dispatch_cost(core::num::NonZeroUsize::new(p).unwrap())
		.as_secs_f64();
	let panel_on = |a: usize| {
		if a == 1 {
			panel_1
		} else {
			panel_1 / a as f64
				+ panel as f64
					* PANEL_SYNC_NS
					* 1e-9
					* (1 + a.trailing_zeros()) as f64
		}
	};
	let overlapped =
		|a: usize| f64::max(panel_on(a), far / (p - a) as f64) + split;
	let mut best: Option<(usize, f64)> = None;
	for a in PANEL_GROUPS {
		if a > 1 && a < p && best.is_none_or(|(_, c)| overlapped(a) < c) {
			best = Some((a, overlapped(a)));
		}
	}
	let sequential = panel_1 + far / p as f64;
	match best {
		Some((a, c))
			if c < sequential && (one.is_none() || c < overlapped(1)) =>
		{
			Some(a)
		},
		_ => one,
	}
}

/// Test-only control of the look-ahead, carried by one call's [`PartialPivLuParams`] so that
/// concurrent tests cannot see each other: `off` takes the no-look-ahead branch at every level
/// (the same call otherwise), and `ran` counts the levels of *this* call that looked ahead. The
/// counter is a reference and not a thread-local because the increment runs on whichever team
/// member leads the level, not on the caller's thread.
#[cfg(test)]
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct LookaheadProbe {
	pub(crate) off: bool,
	pub(crate) ran: Option<&'static core::sync::atomic::AtomicUsize>,
	/// the panel group width of every look-ahead (0: the step model)
	pub(crate) group: usize,
	/// counts the leaves of *this* call that a panel group factored together
	pub(crate) leaf: Option<&'static core::sync::atomic::AtomicUsize>,
}

/// The first panel of the right child of a node (`right` columns): the first node on its leftmost
/// chain (its left half, that one's left half, ...) that is at most [`LOOKAHEAD_PANEL`] columns
/// **or** a leaf (at most `recursion_threshold` columns), the first thing the right child factors
/// and the only part of it that needs nothing but this level's trailing update. 0 when there is no
/// such node short of the whole right child.
///
/// The panel is wider than [`LOOKAHEAD_PANEL`] only when the caller raises `recursion_threshold`
/// past it: the chain then stops at a leaf (`recursion_threshold = 128`, `right = 300` gives 80),
/// and the result cannot be clamped to 64 because a leaf has no 64-column node inside it to hand
/// back as `done`. Such a panel costs the leader nothing extra, since a leaf runs on one thread
/// with or without the look-ahead, and [`lookahead_pays`] is evaluated at the panel's actual width,
/// so the gate needs no bound on it. At the default thresholds (8 and 16) the panel is at most 64.
fn lookahead_panel(right: usize, recursion_threshold: usize) -> usize {
	if right <= LOOKAHEAD_PANEL || right <= recursion_threshold {
		return 0;
	}
	let mut w = right;
	while w > LOOKAHEAD_PANEL && w > recursion_threshold {
		let b = left_width(w);
		if b == 0 || b >= w {
			return 0;
		}
		w = b;
	}
	w
}

#[allow(clippy::too_many_arguments)] // the recursion's state: view, span, pivots, team, params, leaf buffer, look-ahead
fn lu_in_place_recursion_imp<I: Index, T: ComplexField>(
	A: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
	mut par: Par,
	params: Spec<PartialPivLuParams, T>,
	leaf_buf: &mut [T],
	done: usize,
	in_panel: bool,
) -> usize {
	let params = params.config;
	let mut A = A;
	let m = A.nrows();
	let ncols = A.ncols();
	let n = end - start;
	// `done`: the look-ahead of the level above already factored this node's first `done` columns
	// (a node of its leftmost chain), with its swaps and its `trans`
	if done == n {
		return trans[..n].iter().filter(|t| t.zx() != 0).count();
	}
	if n <= params.recursion_threshold {
		if is_row_major(A.rb()) && leaf_buf.len() >= m * n {
			return lu_in_place_unblocked_row_major(
				A, start, end, trans, leaf_buf,
			);
		}
		// the panel group of a look-ahead runs the leaf together; anywhere else
		// the leaf is the caller's alone
		#[cfg(feature = "threadteam")]
		if in_panel && par.degree() >= 2 {
			if let Some(count) = lu_in_place_unblocked_team(
				A.rb_mut(),
				start,
				end,
				trans,
				par.reborrow(),
			) {
				#[cfg(test)]
				if let Some(ran) = params.lookahead_probe.leaf {
					ran.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
				}
				return count;
			}
		}
		return lu_in_place_unblocked(A, start, end, trans);
	}
	let block_size = left_width(n);
	debug_assert!(done <= block_size);
	let mut n_trans = 0;
	assert!(n <= m);
	// The left half sees only its own columns: its transpositions reach the right half in the
	// trailing update below, inside the same section as the solve, so each worker swaps the rows
	// of the columns it then solves instead of the caller swapping them alone beforehand.
	n_trans += lu_in_place_recursion_imp(
		A.rb_mut().get_mut(.., start..start + block_size),
		0,
		block_size,
		&mut trans[..block_size],
		par.reborrow(),
		params.into(),
		leaf_buf,
		done,
		in_panel,
	);
	{
		let mut A = A.rb_mut().get_mut(.., start..end);
		let (A_l, A_r) = A.rb_mut().split_at_col_mut(block_size);
		let (A00, A10) = A_l.rb().split_at_row(block_size);
		let (left_trans, right_trans) = trans.split_at_mut(block_size);
		let left_trans = &*left_trans;
		let mut done_right = 0;
		// The panel solve and the trailing product below are this level's whole
		// parallel work, and the block size halves every level of the recursion, so
		// past a few levels they are a fork and a join around a handful of thousands
		// of flops. The region is decided by its serial time against the cost of its
		// sections: the solve (`b * b / 2` MACs per column of `A01`) and the product
		// (`b` MACs per element of `A11`) at the dtype's GEMM rate, two sections
		// (one join for the solve, one for the product), the second of them on
		// cold caches. Below it take `Par::Seq`; the recursion keeps the caller's
		// `par`, so every level decides for its own trailing update.
		let (rows1, cols1, b) = (A10.nrows(), A_r.ncols(), A10.ncols());
		let width = trailing_update_width::<T>(
			&par,
			params.par_threshold,
			rows1,
			cols1,
			b,
		);
		with_width(par.reborrow(), width, |mut par_here| {
			// the swap and the solve of one column chunk of the right half are the chunk's
			// worker's alone: one section, sequential work on every member
			let swap_and_solve = |mut chunk: MatMut<'_, T>| {
				apply_transpositions(chunk.rb_mut(), left_trans);
				linalg::triangular_solve::solve_unit_lower_triangular_in_place(
					A00,
					chunk.get_mut(..block_size, ..),
					Par::Seq,
				);
			};
			let mut A_r = A_r;
			match par_here {
				Par::Seq => swap_and_solve(A_r.rb_mut()),
				#[cfg(feature = "rayon")]
				_ => {
					// at least MIN_CHUNK_COLS columns per chunk: a one-column solve and product take the
					// matrix-vector route, which rounds differently from the same column inside a wider
					// call, so a split into single columns would change the factor's bits (#191)
					let k = Ord::min(
						par_here.degree(),
						Ord::max(1, A_r.ncols() / MIN_CHUNK_COLS),
					);
					crate::utils::thread::for_each(
						par_here.reborrow(),
						k,
						A_r.rb_mut().par_col_partition_mut(k),
						swap_and_solve,
					);
				},
			}
			let (A01, A11) = A_r.split_at_row_mut(block_size);
			let A01 = A01.rb();
			let mut A11 = A11;
			let p = par_here.degree();
			let panel = lookahead_panel(cols1, params.recursion_threshold);
			#[cfg(test)]
			let lookahead_off = params.lookahead_probe.off;
			#[cfg(not(test))]
			let lookahead_off = false;
			// a panel group's own recursion never looks ahead again (its right
			// children are at most `LOOKAHEAD_PANEL` wide unless the caller
			// raised the leaf threshold)
			let group = if panel == 0
				|| lookahead_off
				|| in_panel
				|| p < LOOKAHEAD_MIN_WIDTH
			{
				None
			} else {
				#[cfg(test)]
				let forced = params.lookahead_probe.group;
				#[cfg(not(test))]
				let forced = 0;
				lookahead_group::<T>(
					&par_here,
					rows1,
					panel,
					cols1 - panel,
					b,
					forced,
				)
			};
			let Some(group) = group else {
				linalg::matmul::matmul(
					A11.rb_mut(),
					Accum::Add,
					A10.rb(),
					A01.rb(),
					-one::<T>(),
					par_here,
				);
				return;
			};
			// Look-ahead: the right child starts with its first panel, which needs only the
			// columns of this product that it covers. Those are updated first; then the leader
			// factors the panel alone while the other members update the rest, which the right
			// child reads only after its panel. The panel is the sequential part of a team call,
			// so the members would otherwise wait for it. Each column gets the same mathematical
			// operations as without the split (the product's columns are independent), but the
			// two product calls need not round like the single one: the factor agrees within a
			// stated bound, and is bit-identical on x86_64 but not on aarch64 at every shape
			// (`lu::tests::par_identity::lookahead_does_not_change_the_factorization`). On
			// aarch64 a call at or below `NANO_GEMM_THRESHOLD` takes `nano_gemm`, whose real
			// kernels round the product and the sum separately (`vmlaq`) where `gemm` fuses them
			// (#338), so a split that moves a product across the threshold changes its rounding.
			#[cfg(test)]
			if let Some(ran) = params.lookahead_probe.ran {
				ran.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
			}
			let (mut near, far) = A11.split_at_col_mut(panel);
			let (A01_near, A01_far) = A01.split_at_col(panel);
			linalg::matmul::matmul(
				near.rb_mut(),
				Accum::Add,
				A10.rb(),
				A01_near,
				-one::<T>(),
				par_here.reborrow(),
			);
			let panel_trans = &mut right_trans[..panel];
			let leaf_buf = &mut *leaf_buf;
			// the panel runs on the `group` members the model gave it (a group
			// of one is the leader alone, `Par::Seq`): each owns a block of the
			// panel's rows in its leaves, and the levels between them run their
			// solve and product on the group. Their column-chunked solve rounds
			// like the whole one on x86_64 but not on aarch64 (#338, see
			// `lu::tests::par_identity::panel_group_agrees_with_the_leader_alone`)
			let factor_panel = |par: Par| {
				lu_in_place_recursion_imp(
					near,
					0,
					panel,
					panel_trans,
					par,
					params.into(),
					leaf_buf,
					0,
					true,
				);
			};
			let update_far = |par: Par| {
				linalg::matmul::matmul(
					far,
					Accum::Add,
					A10.rb(),
					A01_far,
					-one::<T>(),
					par,
				)
			};
			// the leader and its group (children 0) take the panel, the other members the far product
			#[cfg(feature = "rayon")]
			crate::utils::thread::join_sized(
				par_here,
				group,
				factor_panel,
				update_far,
			);
			#[cfg(not(feature = "rayon"))]
			{
				factor_panel(Par::Seq);
				update_far(par_here);
			}
			done_right = panel;
		});
		n_trans += lu_in_place_recursion_imp(
			A.rb_mut().get_mut(block_size..m, ..),
			block_size,
			n,
			right_trans,
			par.reborrow(),
			params.into(),
			leaf_buf,
			done_right,
			in_panel,
		);
	}
	let swap = |mat: MatMut<'_, T>| apply_transpositions(mat, &trans[..n]);
	let (A_left, A_right) = A.rb_mut().split_at_col_mut(start);
	let A_right = A_right.get_mut(.., end - start..ncols - start);
	let width = swap_stage_width::<T>(
		&par,
		params.par_threshold,
		m,
		n,
		ncols - n,
		start == 0 || end == ncols,
	);
	with_width(par.reborrow(), width, |par| {
		match par {
			Par::Seq => {
				swap(A_left);
				swap(A_right);
			},
			#[cfg(feature = "rayon")]
			mut par => {
				// The left recursion sees only its own columns and the right one ends at the
				// last column (#276), so one side of a swap stage is empty and the other takes
				// the whole budget. A caller with columns on both sides gets them one after the
				// other, each on the whole budget.
				let nthreads = par.degree();
				for A in [A_left, A_right] {
					if A.ncols() > 0 {
						crate::utils::thread::for_each(
							par.reborrow(),
							nthreads,
							A.par_col_partition_mut(nthreads),
							&swap,
						);
					}
				}
			},
		}
	});
	n_trans
}
/// $LU$ factorization tuning parameters
///
/// # Rank truncation
///
/// `max_rank`, `abs_tol` and `rel_tol` are all `None` by default, and then the factorization runs
/// to `min(m, n)` exactly as without them and reports `rank = min(m, n)`. Setting any of them
/// reports the number of accepted pivots in [`PartialPivLuInfo::rank`]:
///
/// - `max_rank = Some(r)`: only the first `r` columns are factored (clamped to `min(m, n)`): the
///   `m x r` panel runs through the same recursion as the full factorization, its row swaps are
///   applied to the other columns, and `U[:r, r:]` is one triangular solve. The Schur complement
///   update of the trailing block is skipped, which is the saving: `O(m r^2 + r^2 (n - r))`
///   instead of `O(m n min(m, n))`.
/// - `abs_tol`, `rel_tol`: the pivot of step `k` is accepted while
///   `|U[k, k]| > max(abs_tol, rel_tol * |U[0, 0]|)`, where `|.|` is the modulus and an absent
///   tolerance counts as `0`; `rank` is the index of the first rejected pivot. `rel_tol` is
///   measured against the **first** pivot `U[0, 0]`, **not** against the previous pivot;
///   relative to the previous pivot would be a different stopping rule. Partial pivoting picks
///   the largest entry of each column, so `|U[0, 0]|` is the largest entry of the first column,
///   and its pivots are not rank-revealing in general: the rule is the same as the full pivoting
///   one, its guarantee is weaker. The tolerance is checked on the computed factor, so it does
///   not shorten the factorization; only `max_rank` does. An exactly zero pivot is rejected by
///   any tolerance; with `max_rank` alone it is accepted, as in the full factorization.
/// - Non-finite input: if the matrix holds a NaN or an infinity, the tolerances are ignored and
///   `rank` is `min(m, n)` capped by `max_rank`, so a non-finite entry never shows up as a
///   truncated rank. A NaN pivot is never rejected, and a tolerance is ignored when the threshold
///   itself is not finite.
///
/// On `rank = r`: the first `r` entries of the permutation are the selected rows, and
/// `L[:, :r]` (unit lower) and `U[:r, :]` are the factors. With `max_rank`, the trailing
/// `(m - r) x (n - r)` block holds the row-permuted input, **not** the Schur complement. With a
/// tolerance stop below `max_rank` the factorization of the columns past `r` is present but is
/// not part of the rank-`r` factorization. The solve, inverse and reconstruct routines of this
/// module assume the full factorization and must not be given a truncated one.
#[derive(Copy, Clone, Debug)]
pub struct PartialPivLuParams {
	/// threshold at which the implementation should stop recursing
	pub recursion_threshold: usize,
	/// blocking variant step size
	pub block_size: usize,
	/// floor of the parallel regions; [`ParThreshold::Derived`] (the default) derives them from
	/// the serial time of each region and the dispatch cost of the parallelism
	/// ([`ParShape::dispatch_cost`]), per region: the trailing update of a recursion level
	/// (2 sections) and the swap stage (4 sections). [`ParThreshold::Fixed`] restores a fixed
	/// floor, [`ParThreshold::Never`] disables parallelism. The trailing update and the swap
	/// stage keep separate rules. A derived width is also capped at twice the largest width the
	/// host's dispatch row measures (`cost::max_region_width`): a factorization opens hundreds of
	/// sections, and past the row's last anchor a section's cost is an extrapolation that
	/// misses its tail.
	pub par_threshold: ParThreshold,
	/// factor at most this many columns (see
	/// [rank truncation](PartialPivLuParams#rank-truncation))
	pub max_rank: Option<usize>,
	/// absolute pivot tolerance (see [rank truncation](PartialPivLuParams#rank-truncation))
	pub abs_tol: Option<f64>,
	/// pivot tolerance relative to the first pivot (see
	/// [rank truncation](PartialPivLuParams#rank-truncation))
	pub rel_tol: Option<f64>,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
	/// test-only switch and per-call counter of the look-ahead (see [`LookaheadProbe`])
	#[cfg(test)]
	pub(crate) lookahead_probe: LookaheadProbe,
}
/// information about the resulting $LU$ factorization
///
/// The type is `#[non_exhaustive]`, so a later version can add a field without breaking
/// callers that only read the ones they need.
#[derive(Copy, Clone, Debug)]
#[non_exhaustive]
pub struct PartialPivLuInfo {
	/// number of transpositions that were performed, can be used to compute
	/// the determinant of $P$
	pub transposition_count: usize,
	/// number of accepted pivots: `min(m, n)` unless a
	/// [rank truncation](PartialPivLuParams#rank-truncation) option is set
	pub rank: usize,
}
/// error in the $LU$ factorization
#[derive(Copy, Clone, Debug)]
pub enum LdltError {
	ZeroPivot { index: usize },
}
/// Width of the unblocked leaf panel for `f64`. Below it the factorization runs a column at a time,
/// sequentially, so on a team the leaves are the serial part of the call: at n = 512 on 8 threads
/// they were half of it once the `U` solve stopped aliasing (`docs/worklogs/2026-11-05-lu-leaf-width.md`).
/// Median of 31 calls, ms, the widths interleaved; evo2 (Zen 5), `f64`, a team of `T`:
///
/// | n, T    | 4     | 8     | 16    | 32    |
/// |---------|-------|-------|-------|-------|
/// | 256, 1  | 0.308 | 0.304 | 0.327 | 0.453 |
/// | 256, 8  | 0.249 | 0.245 | 0.265 | 0.381 |
/// | 512, 1  | 1.777 | 1.791 | 1.970 | 2.362 |
/// | 512, 8  | 0.915 | 0.930 | 1.104 | 1.490 |
/// | 1024, 1 | 11.01 | 11.07 | 11.53 | 12.56 |
/// | 1024, 8 | 3.425 | 3.486 | 3.931 | 4.985 |
/// | 2048, 1 | 81.66 | 82.05 | 83.23 | 86.26 |
/// | 2048, 8 | 16.96 | 17.19 | 18.57 | 21.79 |
/// | 4096, 1 | 614.7 | 615.3 | 619.9 | 630.2 |
/// | 4096, 8 | 101.7 | 102.6 | 107.6 | 119.5 |
///
/// 8 wins or ties everywhere (4 is within 2 %, ahead at large n and behind at 256).
const F64_RECURSION_THRESHOLD: usize = 8;
/// Width of the unblocked leaf panel for `c64` (tensor4all/colmat-rs#191). The leaves are the serial
/// part of a team call here too, and a complex column costs four times the arithmetic of a real one,
/// so at 16 they were 30 % of an 8-thread factorization at n = 1024 (2.45 of 8.22 ms). Median of 15
/// calls, ms, column-major, a team of `T` on one L3 domain; evo2 (Zen 5):
///
/// | n, T    | 16    | 8     | 4     |
/// |---------|-------|-------|-------|
/// | 512, 1  | 5.298 | 5.292 | 5.327 |
/// | 512, 8  | 1.722 | 1.644 | 1.678 |
/// | 1024, 1 | 37.11 | 36.84 | 36.98 |
/// | 1024, 8 | 8.155 | 7.788 | 7.893 |
///
/// 8 is 4.5 % faster at 8 threads and level at one thread. A different leaf width is a different
/// blocking, so the factors differ from the 16-wide ones by rounding; they stay the same at every team
/// width (`lu::tests::par_identity`). `f32` and `c32` keep 16: they were not scanned.
const C64_RECURSION_THRESHOLD: usize = 8;
impl<T: ComplexField> Auto<T> for PartialPivLuParams {
	#[inline]
	fn auto() -> Self {
		Self {
			recursion_threshold: if const { T::IS_NATIVE_F64 } {
				F64_RECURSION_THRESHOLD
			} else if const { T::IS_NATIVE_C64 } {
				C64_RECURSION_THRESHOLD
			} else {
				16
			},
			block_size: 64,
			par_threshold: ParThreshold::Derived,
			max_rank: None,
			abs_tol: None,
			rel_tol: None,
			non_exhaustive: NonExhaustive(()),
			#[cfg(test)]
			lookahead_probe: LookaheadProbe::default(),
		}
	}
}
#[inline]
pub fn lu_in_place_scratch<I: Index, T: ComplexField>(
	nrows: usize,
	ncols: usize,
	par: ParShape,
	params: Spec<PartialPivLuParams, T>,
) -> StackReq {
	_ = par;
	_ = params;
	StackReq::new::<I>(Ord::min(nrows, ncols))
}
/// `perf-warn`: whether neither stride walks a line, i.e. the input is neither
/// column-major (`row_stride` 1) nor row-major (`col_stride` 1). The predicate
/// this replaced warned on every row-major input.
#[cfg(any(feature = "perf-warn", test))]
#[inline]
pub(crate) fn has_generic_strides(
	row_stride: isize,
	col_stride: isize,
) -> bool {
	row_stride.unsigned_abs() != 1 && col_stride.unsigned_abs() != 1
}
/// Whether [`lu_in_place`] factors an `m x n` view with these strides on `threads` threads
/// through a column-major copy of the whole matrix (tensor4all/faer#314). Column-major input never
/// does. Otherwise the shape has to be tall or square and past [`linalg::row_major_copy_pays`]'s
/// floor, and then:
///
/// - generic strides (neither stride 1) always take the copy;
/// - row-major input (`|col_stride| = 1`) is factored in place on one thread, and takes the copy on
///   more threads once `m * n >= 256 * 256`.
///
/// The in-place path copies each leaf panel (`m x recursion_threshold`) into a column-major
/// buffer and back, one leaf after the other, so it moves the whole matrix twice on one thread;
/// the copy moves it twice on every thread. `lu_in_place` on row-major input, in place over the
/// copy (median time; f64; Apple M5 Max, not pinned, a loaded host, so indicative): one thread
/// 0.65-0.84 on `64`, `128`, `512`, `2048`, `4096 x 256`; eight threads 0.68 at `64`, 0.87-0.97
/// at `128`, `192` and `512 x 64`, 1.00 at `256`, and 1.05-1.16 at `1024 x 64`, `512 x 128`,
/// `384`, `512`, `2048`, 1.42 at `4096 x 256`. Eight threads is the only team width measured.
/// A wide matrix never took the copy; in place it runs at 0.25 (one thread) and 0.33 (eight) of
/// the strided factorization it replaces at `256 x 4096`.
#[inline]
pub(crate) fn takes_the_copy(
	nrows: usize,
	ncols: usize,
	row_stride: isize,
	col_stride: isize,
	threads: usize,
) -> bool {
	let row_major = col_stride.unsigned_abs() == 1;
	row_stride.unsigned_abs() != 1
		&& nrows >= ncols
		&& ncols > 1
		&& linalg::row_major_copy_pays(nrows, ncols)
		&& (!row_major || (threads > 1 && nrows * ncols >= 256 * 256))
}
#[allow(clippy::needless_range_loop)] // index loop kept as written: the body indexes parallel buffers and strided views
pub fn lu_in_place<'out, I: Index, T: ComplexField>(
	A: MatMut<'_, T>,
	perm: &'out mut [I],
	perm_inv: &'out mut [I],
	mut par: Par,
	stack: &mut MemStack,
	params: Spec<PartialPivLuParams, T>,
) -> (PartialPivLuInfo, PermRef<'out, I>) {
	let _ = &params;
	let truncate = I::truncate;
	#[cfg(feature = "perf-warn")]
	if has_generic_strides(A.row_stride(), A.col_stride())
		&& crate::__perf_warn!(LU_WARN)
	{
		log::warn!(
			target : "faer_perf",
			"LU with partial pivoting prefers column-major or row-major matrix. Found matrix with generic strides."
		);
	}
	let mut matrix = A;
	let mut stack = stack;
	let m = matrix.nrows();
	let n = matrix.ncols();
	// Row-major input (`|col_stride| = 1`) is factored in place where `takes_the_copy` says so
	// (tensor4all/faer#314): the recursion copies each leaf panel (`m x recursion_threshold` at
	// most) into a column-major buffer and runs the column-major leaf on it, the row swaps move
	// whole rows, which are contiguous in this layout, and the triangular solves and products take
	// row-major operands as they are. No whole-matrix copy is allocated then, but when
	// `n <= recursion_threshold` the leaf panel is the whole matrix, so its buffer is `m x n`.
	//
	// The copy (generic strides, and row-major input on a team from `256 * 256`): the unblocked core walks each pivot
	// column twice (the search, then the scaling) and the swap stage swaps
	// elements inside a column, which is a cache line per element when the
	// columns are not contiguous -- `size * m` touches that way against `m * n`
	// elements the copy moves contiguously twice. Factor a column-major copy and
	// write the factor back; the arithmetic is the copy's, so the factor and the
	// permutation are the column-major ones. The guard is the panel's own cost
	// model, the same one `qr_in_place` states: a wide matrix has `size == m`
	// over `n` columns, where the copy would cost more than it saved.
	if takes_the_copy(
		matrix.nrows(),
		matrix.ncols(),
		matrix.row_stride(),
		matrix.col_stride(),
		par.degree(),
	) {
		let mut work = linalg::column_major_copy(matrix.rb(), par.reborrow());
		let mut work = MatMut::from_column_major_slice_mut(&mut work, m, n);
		let ret = lu_in_place(
			work.rb_mut(),
			perm,
			perm_inv,
			par.reborrow(),
			stack,
			params,
		);
		linalg::copy_across_layouts(matrix, work.rb(), par);
		return ret;
	}
	let size = Ord::min(n, m);
	let config = params.config;
	let has_tol = config.abs_tol.is_some() || config.rel_tol.is_some();
	// a non-finite input switches the tolerances off (see the params' rank truncation section)
	let reveal = has_tol && matrix.is_all_finite();
	// `max_rank` factors only the leading `r` columns; without it `r = size`, as before
	let r = config.max_rank.map_or(size, |r| Ord::min(r, size));
	for i in 0..m {
		let p = &mut perm[i];
		*p = truncate(i);
	}
	let (mut transpositions, _) =
		stack.rb_mut().make_with(size, |_| truncate(0));
	let transpositions = transpositions.as_mut();
	// the recursion applies its row swaps to the columns past `r` but leaves them otherwise
	// untouched: the Schur complement update of a truncated factorization is never run
	let n_transpositions = lu_in_place_recursion(
		matrix.rb_mut(),
		0,
		r,
		&mut transpositions[..r],
		par.reborrow(),
		params,
	);
	for idx in 0..r {
		let t = transpositions[idx];
		perm.as_mut().swap(idx, idx + t.zx());
	}
	// `U[:r, r:]`: for `r = size` this is the wide matrix's solve (`m < n`) and nothing otherwise
	if r < n {
		let (left, right) = matrix.rb_mut().split_at_col_mut(r);
		linalg::triangular_solve::solve_unit_lower_triangular_in_place(
			left.rb().get(..r, ..),
			right.get_mut(..r, ..),
			par,
		);
	}
	for i in 0..m {
		perm_inv[perm[i].zx()] = truncate(i);
	}
	let mut rank = r;
	if reveal && r > 0 {
		let threshold = linalg::lu::rank_threshold::<T>(
			config.abs_tol,
			config.rel_tol,
			&matrix[(0, 0)].abs(),
		);
		if let Some(k) = (0..r).find(|&k| {
			linalg::lu::rank_rejects::<T>(&matrix[(k, k)].abs(), &threshold)
		}) {
			rank = k;
		}
	}
	(
		PartialPivLuInfo {
			transposition_count: n_transpositions,
			rank,
		},
		unsafe { PermRef::new_unchecked(perm, perm_inv, m) },
	)
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use crate::utils::cost::{rate, serial_time};
	use crate::{Mat, assert, c32, c64};
	use dyn_stack::MemBuffer;
	/// How the panel speed-up behind [`PANEL_SYNC_NS`] was measured (tensor4all/colmat-rs#330): the
	/// 64-column panel of a look-ahead step, `rows x 64`, factored by [`lu_in_place_recursion_imp`]
	/// as the look-ahead runs it (`in_panel`) on a group of `a` members of a team of `TEAM` threads,
	/// against the same `rows x 1024 x 64` product that the step overlaps it with, on the whole team.
	/// Median of `N` timed calls (env), ms; `cargo test --release --lib panel_speedup_probe --
	/// --ignored --nocapture`, with `TEAM`, `N` and `ROWS` (comma separated) set, under `taskset` for
	/// the host's L3 layout. Not a test: it asserts nothing.
	#[test]
	#[ignore = "timing probe: prints the panel speed-up and the product time"]
	fn panel_speedup_probe() {
		let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
		let team: usize = env("TEAM", "8").parse().unwrap();
		let n: usize = env("N", "100").parse().unwrap();
		let rows: alloc::vec::Vec<usize> = env("ROWS", "1024,2048,4096,8192")
			.split(',')
			.map(|v| v.parse().unwrap())
			.collect();
		let median = |mut v: alloc::vec::Vec<f64>| {
			v.sort_by(|a, b| a.partial_cmp(b).unwrap());
			v[v.len() / 2]
		};
		crate::team::with_team(team, |mut par| {
			for &m in &rows {
				let rng = &mut StdRng::seed_from_u64(0);
				let A = CwiseMatDistribution {
					nrows: m,
					ncols: 64,
					dist: StandardNormal,
				}
				.rand::<Mat<f64>>(rng);
				let mut groups = alloc::vec![1usize];
				let mut a = 2;
				while a <= team {
					groups.push(a);
					a *= 2;
				}
				let mut line = alloc::format!("rows {m}: panel ms by group");
				for &a in &groups {
					let mut times = alloc::vec::Vec::new();
					for _ in 0..n + 5 {
						let mut W = A.clone();
						let mut trans = alloc::vec![0usize; 64];
						let t = std::time::Instant::now();
						crate::utils::thread::with_width(
							par.reborrow(),
							a,
							|par| {
								lu_in_place_recursion_imp(
									W.as_mut(),
									0,
									64,
									&mut trans,
									par,
									Spec::<PartialPivLuParams, f64>::new(
										auto!(f64),
									),
									&mut [],
									0,
									true,
								)
							},
						);
						times.push(t.elapsed().as_secs_f64() * 1e3);
					}
					times.drain(..5);
					line += &alloc::format!(" a={a}: {:.4}", median(times));
				}
				// the product the step overlaps it with: rows x far x 64 on the
				// whole team
				let far = 1024;
				let L =
					Mat::<f64>::from_fn(m, 64, |i, j| (i + j) as f64 * 1e-6);
				let U =
					Mat::<f64>::from_fn(64, far, |i, j| (i * j) as f64 * 1e-6);
				let mut C = Mat::<f64>::zeros(m, far);
				let mut times = alloc::vec::Vec::new();
				for _ in 0..n + 5 {
					let t = std::time::Instant::now();
					linalg::matmul::matmul(
						C.as_mut(),
						Accum::Add,
						L.as_ref(),
						U.as_ref(),
						-1.0,
						par.reborrow(),
					);
					times.push(t.elapsed().as_secs_f64() * 1e3);
				}
				times.drain(..5);
				line += &alloc::format!(
					" | product {m}x{far}x64 on {team}: {:.4}",
					median(times)
				);
				std::println!("{line}");
			}
		});
	}
	/// `perf-warn`: contiguous column-major and row-major inputs are the two
	/// recommended layouts, so the warning fires only for a matrix that is
	/// neither. The predicate this replaced warned on every row-major one.
	/// The look-ahead panel is the first node of the right child's leftmost chain that is at most
	/// `LOOKAHEAD_PANEL` columns or a leaf. At the default thresholds that bounds it by 64; a raised
	/// `recursion_threshold` stops the chain at a wider leaf, which is what it must return (the
	/// right child skips exactly that node), not a clamped 64.
	#[test]
	fn lookahead_panel_widths() {
		assert!(all(
			lookahead_panel(64, 8) == 0,
			lookahead_panel(65, 8) == 32,
			lookahead_panel(256, 8) == 64,
			lookahead_panel(448, 8) == 64,
			lookahead_panel(512, 16) == 64,
			lookahead_panel(300, 128) == 80,
			lookahead_panel(128, 128) == 0,
		));
		for right in 0..2048 {
			for threshold in [8usize, 16] {
				let panel = lookahead_panel(right, threshold);
				assert!(panel <= LOOKAHEAD_PANEL);
			}
			let panel = lookahead_panel(right, 128);
			assert!(panel <= Ord::max(LOOKAHEAD_PANEL, 128));
		}
	}
	#[test]
	fn perf_warn_predicate_excludes_both_preferred_layouts() {
		assert!(!has_generic_strides(64, 1)); // contiguous row-major: `row_stride = ncols`
		assert!(!has_generic_strides(1, 5)); // contiguous column-major: `col_stride = nrows`
		assert!(!has_generic_strides(1, 64)); // transposed view: one stride still walks a line
		assert!(has_generic_strides(3, 2)); // neither stride walks a line
		assert!(!has_generic_strides(-64, 1)); // reversed row-major
		assert!(!has_generic_strides(64, -1)); // row-major, reversed columns: |col_stride| is 1
		assert!(!has_generic_strides(-1, 64)); // column-major, reversed rows: |row_stride| is 1
		assert!(has_generic_strides(-2, -130));
	}
	#[cfg(feature = "rayon")]
	#[test]
	fn region_rules_follow_the_serial_time() {
		let seq = Par::Seq;
		// sequential never goes wider than one, whatever the size
		assert_eq!(
			trailing_update_width::<f64>(
				&seq,
				ParThreshold::Derived,
				4096,
				4096,
				256
			),
			1
		);
		assert_eq!(
			swap_stage_width::<f64>(
				&seq,
				ParThreshold::Derived,
				4096,
				256,
				4096,
				false
			),
			1
		);
		crate::team::with_team(6, |par| {
			// tiny regions stay serial, huge ones take the whole team
			assert_eq!(
				trailing_update_width::<f64>(
					&par,
					ParThreshold::Derived,
					16,
					16,
					8
				),
				1
			);
			assert_eq!(
				trailing_update_width::<f64>(
					&par,
					ParThreshold::Derived,
					2048,
					2048,
					128
				),
				6
			);
			assert_eq!(
				swap_stage_width::<f64>(
					&par,
					ParThreshold::Derived,
					64,
					16,
					48,
					false
				),
				1
			);
			assert_eq!(
				swap_stage_width::<f64>(
					&par,
					ParThreshold::Derived,
					4096,
					256,
					4096,
					false
				),
				6
			);
			// a complex trailing update reaches the floor at fewer elements than a real one
			let (r, c) = (160, 160);
			let real = trailing_update_width::<f64>(
				&par,
				ParThreshold::Derived,
				r,
				c,
				32,
			);
			let cplx = trailing_update_width::<c64>(
				&par,
				ParThreshold::Derived,
				r,
				c,
				32,
			);
			assert!(cplx >= real);
			// an explicit floor restores the fixed rule (the whole team) and `usize::MAX` disables
			assert_eq!(
				trailing_update_width::<f64>(
					&par,
					ParThreshold::Fixed(1),
					64,
					64,
					8
				),
				6
			);
			assert_eq!(
				trailing_update_width::<f64>(
					&par,
					ParThreshold::Never,
					4096,
					4096,
					256
				),
				1
			);
			assert_eq!(
				swap_stage_width::<f64>(
					&par,
					ParThreshold::Never,
					4096,
					256,
					4096,
					false
				),
				1
			);
		});
		// the swap stage of a 64 x 1024 matrix (64 swaps over 960 columns, every column on one
		// side: one section) takes the paying width with the lowest predicted parallel cost on the
		// tables of the host class, for both dtypes; the same region counted as the two sided split
		// (four sections) is what kept it serial. The verdict depends on the class, so the test
		// states the rule.
		for w in [4, 8] {
			crate::team::with_team(w, |par| {
				let shape = par.shape();
				let rule = |ns: f64| {
					crate::utils::cost::par_width_by(
						serial_time(64 * 960, ns),
						SWAP_ONE_SIDE_SECTIONS,
						w,
						shape.min_dispatch_cost().as_nanos() as f64,
						|k| shape.dispatch_cost(k),
					)
				};
				assert_eq!(
					swap_stage_width::<f64>(
						&par,
						ParThreshold::Derived,
						64,
						64,
						960,
						true
					),
					rule(rate::lu_swap().of::<f64>()),
					"f64 {w}"
				);
				assert_eq!(
					swap_stage_width::<c64>(
						&par,
						ParThreshold::Derived,
						64,
						64,
						960,
						true
					),
					rule(rate::lu_swap().of::<c64>()),
					"c64 {w}"
				);
			});
		}
	}

	/// The wide shape of the merge gate (`64 x 1024`): every column of the swap stage is on one
	/// side (one section), and the right block goes through the flat split of the triangular
	/// solve, at the widths the caller reserves.
	#[cfg(feature = "rayon")]
	#[test]
	fn wide_matrix_parallel_agrees_with_serial() {
		fn check<T: ComplexField<Real = f64>>(m: usize, n: usize) {
			let a = Mat::<T>::from_fn(m, n, |i, j| {
				let h = (i * 2654435761usize).wrapping_add(j * 40503) % 1009;
				from_f64::<T>(h as f64 / 504.0 - 1.0)
			});
			let run = |mut par: Par| {
				let mut lu = a.clone();
				let mut perm = vec![0usize; m];
				let mut perm_inv = vec![0usize; m];
				let mut mem = MemBuffer::new(lu_in_place_scratch::<usize, T>(
					m,
					n,
					par.shape(),
					default(),
				));
				lu_in_place(
					lu.as_mut(),
					&mut perm,
					&mut perm_inv,
					par.reborrow(),
					MemStack::new(&mut mem),
					default(),
				);
				(lu, perm)
			};
			let (want, perm_want) = run(Par::Seq);
			for threads in [4, 8] {
				{
					let (got, perm_got) = crate::team::with_team(threads, run);
					assert_eq!(
						perm_want, perm_got,
						"{m}x{n} {threads} threads"
					);
					let mut d: f64 = 0.0;
					for j in 0..n {
						for i in 0..m {
							d = d.max(
								(want[(i, j)].clone() - got[(i, j)].clone())
									.abs(),
							);
						}
					}
					assert!(d < 1e-9, "{m}x{n} {threads} threads: {d}");
				}
			}
		}
		check::<f64>(64, 1024);
		check::<c64>(64, 1024);
		check::<f64>(48, 700);
	}

	#[test]
	fn derived_gates_keep_the_factorization() {
		let rng = &mut StdRng::seed_from_u64(7);
		for n in [96, 200, 384] {
			let A = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let mut want = A.clone();
			let mut got = A.clone();
			let mut perm_a = vec![0usize; n];
			let mut perm_ai = vec![0usize; n];
			let mut perm_b = vec![0usize; n];
			let mut perm_bi = vec![0usize; n];
			let mut mem = MemBuffer::new(lu_in_place_scratch::<usize, f64>(
				n,
				n,
				Par::Seq.shape(),
				default(),
			));
			lu_in_place(
				want.as_mut(),
				&mut perm_a,
				&mut perm_ai,
				Par::Seq,
				MemStack::new(&mut mem),
				default(),
			);
			crate::team::with_team(4, |par| {
				lu_in_place(
					got.as_mut(),
					&mut perm_b,
					&mut perm_bi,
					par,
					MemStack::new(&mut mem),
					default(),
				)
			});
			assert_eq!(perm_a, perm_b, "n = {n}");
			let mut d: f64 = 0.0;
			for j in 0..n {
				for i in 0..n {
					d = d.max((want[(i, j)] - got[(i, j)]).abs());
				}
			}
			assert!(d < 1e-9, "n = {n}: {d}");
		}
	}

	#[test]
	fn test_plu() {
		let rng = &mut StdRng::seed_from_u64(0);
		let approx_eq = CwiseMat(ApproxEq {
			abs_tol: 1e-13,
			rel_tol: 1e-13,
		});
		for n in [1, 2, 3, 128, 255, 256, 257] {
			let A = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let A = A.as_ref();
			let mut LU = A.cloned();
			let perm = &mut *vec![0usize; n];
			let perm_inv = &mut *vec![0usize; n];
			let params = PartialPivLuParams {
				recursion_threshold: 2,
				block_size: 2,
				..auto!(f64)
			};
			let p = lu_in_place(
				LU.as_mut(),
				perm,
				perm_inv,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(lu_in_place_scratch::<
					usize,
					f64,
				>(
					n,
					n,
					ParShape::Seq,
					params.into(),
				))),
				params.into(),
			)
			.1;
			let mut L = LU.as_ref().cloned();
			let mut U = LU.as_ref().cloned();
			for j in 0..n {
				for i in 0..j {
					L[(i, j)] = 0.0;
				}
				L[(j, j)] = 1.0;
			}
			for j in 0..n {
				for i in j + 1..n {
					U[(i, j)] = 0.0;
				}
			}
			let L = L.as_ref();
			let U = U.as_ref();
			assert!(p.inverse() * L * U ~ A);
		}
		for m in [8, 128, 255, 256, 257] {
			let n = 8;
			let A = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let A = A.as_ref();
			let mut LU = A.cloned();
			let perm = &mut *vec![0usize; m];
			let perm_inv = &mut *vec![0usize; m];
			let p = lu_in_place(
				LU.as_mut(),
				perm,
				perm_inv,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(lu_in_place_scratch::<
					usize,
					f64,
				>(
					n,
					n,
					ParShape::Seq,
					default(),
				))),
				default(),
			)
			.1;
			let mut L = LU.as_ref().cloned();
			let mut U = LU.as_ref().cloned();
			for j in 0..n {
				for i in 0..j {
					L[(i, j)] = 0.0;
				}
				L[(j, j)] = 1.0;
			}
			for j in 0..n {
				for i in j + 1..m {
					U[(i, j)] = 0.0;
				}
			}
			let L = L.as_ref();
			let U = U.as_ref();
			let U = U.subrows(0, n);
			assert!(p.inverse() * L * U ~ A);
		}
	}
	fn factor_lu(A: &Mat<f64>, par: Par) -> (Mat<f64>, Vec<usize>, usize) {
		let n = A.nrows();
		let mut LU = A.cloned();
		let perm = &mut *vec![0usize; n];
		let perm_inv = &mut *vec![0usize; n];
		let params: Spec<PartialPivLuParams, f64> = default();
		let stack = &mut MemBuffer::new(lu_in_place_scratch::<usize, f64>(
			n,
			n,
			par.shape(),
			params,
		));
		let stack = MemStack::new(stack);
		let (info, _) =
			lu_in_place(LU.as_mut(), perm, perm_inv, par, stack, params);
		(LU, perm.to_vec(), info.transposition_count)
	}
	fn factor_lu_c64(A: &Mat<c64>, par: Par) -> (Mat<c64>, Vec<usize>, usize) {
		let n = A.nrows();
		let mut LU = A.cloned();
		let perm = &mut *vec![0usize; n];
		let perm_inv = &mut *vec![0usize; n];
		let params: Spec<PartialPivLuParams, c64> = default();
		let stack = &mut MemBuffer::new(lu_in_place_scratch::<usize, c64>(
			n,
			n,
			par.shape(),
			params,
		));
		let stack = MemStack::new(stack);
		let (info, _) =
			lu_in_place(LU.as_mut(), perm, perm_inv, par, stack, params);
		(LU, perm.to_vec(), info.transposition_count)
	}
	/// `||a - b||_1 / (||b||_1 * n * eps)` of two `n x n` factors, given `|a - b|` and `|b|` entry
	/// by entry: the LAPACK test ratio of `difference_ratio` in `linalg/tests/lapack_support.rs`.
	fn lu_difference_ratio(
		n: usize,
		diff: impl Fn(usize, usize) -> f64,
		mag: impl Fn(usize, usize) -> f64,
	) -> f64 {
		let norm_one = |f: &dyn Fn(usize, usize) -> f64| {
			(0..n)
				.map(|j| (0..n).map(|i| f(i, j)).sum::<f64>())
				.fold(0.0, f64::max)
		};
		norm_one(&diff) / norm_one(&mag) / (n as f64 * f64::EPSILON)
	}
	/// Bound on [`lu_difference_ratio`] between the team and the sequential factor: LAPACK's usual
	/// threshold of 30, as `SEQ_RATIO_BOUND` in `lu::tests::par_identity`.
	const THREADED_RATIO_BOUND: f64 = 30.0;
	/// The two products at a recursion level take `Par::Seq` while the trailing update's work is
	/// below the floor, instead of the caller's hint. That is a choice of how to schedule the
	/// same arithmetic, so both sides of the floor have to return the same permutation and
	/// transposition count, and factors that differ only by rounding: within
	/// [`THREADED_RATIO_BOUND`], not bit for bit or entry by entry (tensor4all/colmat-rs#150
	/// promises bits only at a fixed thread count; on aarch64 the f64 n = 512 factor differs from
	/// the sequential one by 6.6e-12 ~ 1.06 * n * eps * max|LU|, #326). `96`,
	/// `128` and `192` are below `128 * 128` `f64` elements at the top level, `256` and `512`
	/// above it, and every level in between halves down through it. A `c64` element is four real
	/// MACs, so the same floor is reached at a quarter of the area -- `128` is below it and `256`
	/// above it for `c64` too, which is the case the element-only comparison got wrong.
	#[test]
	fn threaded_lu_matches_the_sequential_one() {
		let rng = &mut StdRng::seed_from_u64(0);
		for n in [96, 128, 192, 256, 512] {
			let A = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let (seq, perm_seq, trans_seq) = factor_lu(&A, Par::Seq);
			let (par, perm_par, trans_par) =
				crate::team::with_team(4, |par| factor_lu(&A, par));
			let ratio = lu_difference_ratio(
				n,
				|i, j| (seq[(i, j)] - par[(i, j)]).abs(),
				|i, j| seq[(i, j)].abs(),
			);
			assert!(
				ratio < THREADED_RATIO_BOUND,
				"f64 n={n}: ratio {ratio} >= {THREADED_RATIO_BOUND}"
			);
			assert!(perm_seq == perm_par);
			assert!(trans_seq == trans_par);
		}
		for n in [96, 128, 192, 256, 512] {
			let real = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let imag = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let A = Mat::<c64>::from_fn(n, n, |i, j| {
				c64::new(real[(i, j)], imag[(i, j)])
			});
			let (seq, perm_seq, trans_seq) = factor_lu_c64(&A, Par::Seq);
			let (par, perm_par, trans_par) =
				crate::team::with_team(4, |par| factor_lu_c64(&A, par));
			let ratio = lu_difference_ratio(
				n,
				|i, j| (seq[(i, j)] - par[(i, j)]).abs(),
				|i, j| seq[(i, j)].abs(),
			);
			assert!(
				ratio < THREADED_RATIO_BOUND,
				"c64 n={n}: ratio {ratio} >= {THREADED_RATIO_BOUND}"
			);
			assert!(perm_seq == perm_par);
			assert!(trans_seq == trans_par);
		}
	}
	/// An exactly zero pivot column is a singular matrix, not a failed factorization: the
	/// factors stay finite and still reconstruct the input, with the singularity left in `U`.
	/// A subnormal pivot must not be scaled by its infinite reciprocal either. OpenBLAS's
	/// `getf2_k` skips the column when the pivot is exactly zero, and reference `dgetf2`
	/// divides elementwise below `SFMIN`.
	#[test]
	fn zero_pivot_column_reconstructs() {
		fn zero_pivot<T: ComplexField>(n: usize) -> Mat<T> {
			Mat::<T>::from_fn(n, n, |i, j| {
				if j > 0 {
					from_f64::<T>((i + 2 * j) as f64)
				} else {
					zero()
				}
			})
		}
		// the pivot is the largest entry of a column, so a subnormal pivot needs a
		// subnormal fixture: `tiny` is the smallest useful one for each dtype
		fn subnormal<T: ComplexField>(tiny: f64) -> Mat<T> {
			let tiny = from_f64::<T>(tiny);
			Mat::<T>::from_fn(2, 2, |i, j| match (i, j) {
				(0, 0) => tiny.copy(),
				(0, 1) => one(),
				(1, 0) => tiny.mul_real(from_f64::<T::Real>(0.5)),
				(1, 1) => from_f64::<T>(2.0),
				_ => zero(),
			})
		}
		for n in [1usize, 2, 3, 128] {
			check_factor::<f32>(zero_pivot::<f32>(n).as_ref(), None);
			check_factor::<c32>(zero_pivot::<c32>(n).as_ref(), None);
			check_factor::<f64>(zero_pivot::<f64>(n).as_ref(), None);
			check_factor::<c64>(zero_pivot::<c64>(n).as_ref(), None);
		}
		// a power of two so that the subnormal and its half are both exact and the
		// expected multiplier is exactly `0.5`
		check_factor::<f32>(
			subnormal::<f32>(2f64.powi(-147)).as_ref(),
			Some(0.5f32),
		);
		check_factor::<c32>(
			subnormal::<c32>(2f64.powi(-147)).as_ref(),
			Some(c32::new(0.5, 0.0)),
		);
		check_factor::<f64>(
			subnormal::<f64>(2f64.powi(-1072)).as_ref(),
			Some(0.5f64),
		);
		check_factor::<c64>(
			subnormal::<c64>(2f64.powi(-1072)).as_ref(),
			Some(c64::new(0.5, 0.0)),
		);
	}
	fn check_factor<T: ComplexField>(a: MatRef<'_, T>, l10: Option<T>) {
		let tol = eps::<T::Real>() * from_f64::<T::Real>(64.0);
		let approx_eq = CwiseMat(ApproxEq {
			abs_tol: tol.copy(),
			rel_tol: tol,
		});
		let n = a.nrows();
		let run = |mut par: Par| {
			let par_shape = par.shape();
			let mut LU = a.cloned();
			let perm = &mut *vec![0usize; n];
			let perm_inv = &mut *vec![0usize; n];
			let params = PartialPivLuParams {
				recursion_threshold: 2,
				block_size: 2,
				..auto!(T)
			};
			let p = lu_in_place(
				LU.as_mut(),
				perm,
				perm_inv,
				par.reborrow(),
				MemStack::new(&mut MemBuffer::new(lu_in_place_scratch::<
					usize,
					T,
				>(
					n,
					n,
					par_shape,
					params.into(),
				))),
				params.into(),
			)
			.1;
			assert!(LU.as_ref().is_all_finite());
			let mut L = LU.as_ref().cloned();
			let mut U = LU.as_ref().cloned();
			for j in 0..n {
				for i in 0..j {
					L[(i, j)] = zero();
				}
				L[(j, j)] = one();
			}
			for j in 0..n {
				for i in j + 1..n {
					U[(i, j)] = zero();
				}
			}
			assert!(p.inverse() * L.as_ref() * U.as_ref() ~ a);
			if let Some(ref x) = l10 {
				assert!(
					(L[(1, 0)].copy() - x.copy()).abs()
						<= eps::<T::Real>() * from_f64::<T::Real>(4.0)
				);
			}
		};
		run(Par::Seq);
		crate::team::with_team(8, run);
	}

	/// The `f64` and `c64` default leaves are 8 columns (`f32` and `c32` keep 16), and they factor
	/// shapes whose width leaves a leaf tail, sequentially and on a team: `P A = L U` to rounding.
	fn simd_leaf_picks_the_scalar_pivots_for<
		T: ComplexField<Real = T> + Copy + PartialEq,
	>(
		from: impl Fn(f64) -> T,
	) {
		// the same panels through both leaves: the transpositions must be identical, ties
		// included (a matrix of small integers ties a lot, and the scalar search takes the
		// first row), and the factor bit for bit (the update is the same fused multiply-add as
		// the scalar leaf's `matmul`); the panel sits between other columns, which the row
		// swaps must reach too
		let rng = &mut StdRng::seed_from_u64(0x5EAF);
		let shapes = [
			(1usize, 1usize),
			(8, 8),
			(9, 8),
			(16, 8),
			(17, 8),
			(33, 5),
			(100, 8),
			(257, 16),
			(64, 3),
		];
		for (m, w) in shapes {
			for ties in [false, true] {
				let ncols = w + 6;
				let R = CwiseMatDistribution {
					nrows: m,
					ncols,
					dist: StandardNormal,
				}
				.rand::<Mat<f64>>(rng);
				let A = Mat::from_fn(m, ncols, |i, j| {
					// small integers: exact ties first, near ties after a step
					from(if ties {
						((i * 7 + j * 3) % 5) as f64 + (R[(i, j)] * 2.0).round()
					} else {
						R[(i, j)]
					})
				});
				let (start, end) = (3, 3 + w);
				let (mut simd, mut scalar) = (A.clone(), A.clone());
				let (mut t_simd, mut t_scalar) =
					(vec![0usize; w], vec![0usize; w]);
				let n_simd = lu_in_place_unblocked_simd(
					simd.as_mut(),
					start,
					end,
					&mut t_simd,
				);
				let n_scalar = lu_in_place_unblocked_scalar(
					scalar.as_mut(),
					start,
					end,
					&mut t_scalar,
				);
				assert!(all(t_simd == t_scalar, n_simd == n_scalar));
				assert!(simd == scalar);
			}
		}
	}
	#[test]
	fn simd_leaf_picks_the_scalar_pivots() {
		simd_leaf_picks_the_scalar_pivots_for::<f64>(|x| x);
		simd_leaf_picks_the_scalar_pivots_for::<f32>(|x| x as f32);
	}

	// Both implementations share row swaps. Replay the pivots independently
	// on the columns outside the panel, and compare the factors bit for bit.
	fn check_short_f64_panel(
		original: MatRef<'_, f64>,
		actual: MatRef<'_, f64>,
		cols: core::ops::Range<usize>,
		trans: &[usize],
		count: usize,
	) {
		let mut expected = original.to_owned();
		let mut pivots = vec![0usize; cols.len()];
		let swaps = factor_panel(
			expected.as_mut(),
			cols.start,
			cols.end,
			&mut pivots,
			leaf_step_simd,
		);
		core::assert_eq!(count, swaps);
		core::assert_eq!(trans, pivots);
		let mut rows = (0..original.nrows()).collect::<Vec<_>>();
		for (i, &offset) in trans.iter().enumerate() {
			rows.swap(i, i + offset);
		}
		for j in 0..original.ncols() {
			for (i, &row) in rows.iter().enumerate() {
				let value = if cols.contains(&j) {
					expected[(i, j)]
				} else {
					original[(row, j)]
				};
				core::assert_eq!(actual[(i, j)].to_bits(), value.to_bits());
			}
		}
	}

	#[test]
	fn short_f64_dispatch_preserves_pivots_and_row_swaps() {
		// Exercise ties across vectors, subnormal pivots, signed zero and
		// exceptional inputs even on hosts without AVX-512F.
		for (m, w) in [
			(16, 16),
			(17, 17),
			(23, 8),
			(23, 23),
			(24, 8),
			(32, 8),
			(32, 12),
			(33, 7),
			(33, 8),
			(41, 9),
			(50, 16),
			(63, 63),
			(64, 64),
			(65, 8),
		] {
			let ld = m + 3;
			let start = 2;
			for special in [0.0, f64::NAN, f64::INFINITY, f64::MAX] {
				let mut a = vec![-73.5; ld * (w + 4)];
				for j in 0..w + 4 {
					for i in 0..m {
						a[i + j * ld] = match j {
							2 if i == 7 => -2.0,
							2 if i == 8 || i == m - 1 => 2.0,
							2 => 0.0,
							3 if i == 1 => f64::from_bits(3),
							3 => f64::from_bits(1),
							4 => -0.0,
							5 if i == m - 1 => special,
							_ => ((i * 31 + j * 23 + i * j) % 97) as f64 / 97.0,
						};
					}
				}
				let mut matrix =
					MatMut::from_column_major_slice_with_stride_mut(
						&mut a,
						m,
						w + 4,
						ld,
					);
				let original = matrix.rb().to_owned();
				let mut trans = vec![0usize; w];
				let count = lu_in_place_unblocked_simd(
					matrix.rb_mut(),
					start,
					start + w,
					&mut trans,
				);
				core::assert_eq!(trans[0], 7);
				check_short_f64_panel(
					original.as_ref(),
					matrix.rb(),
					start..start + w,
					&trans,
					count,
				);
				for col in a.chunks_exact(ld) {
					core::assert_eq!(&col[m..], &[-73.5; 3]);
				}
			}
		}
	}

	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	mod short_f64 {
		use super::*;

		// Choose the active panel's end independently of allocator alignment.
		// None means the kernel must decline without touching data or pivots.
		fn check_kernel(
			input: MatRef<'_, f64>,
			cols: core::ops::Range<usize>,
			gap: usize,
			first_pivot: Option<usize>,
		) {
			let (m, n) = (input.nrows(), input.ncols());
			core::assert!(short::eligible(m, cols.len()));
			const PAGE: usize = 4096;
			let mut storage = vec![0.; m * n + PAGE / size_of::<f64>()];
			let end = storage.as_ptr().wrapping_add(m * cols.end).addr();
			let skip = (end + gap).wrapping_neg() % PAGE / size_of::<f64>();
			let mut a = MatMut::from_column_major_slice_mut(
				&mut storage[skip..skip + m * n],
				m,
				n,
			);
			a.copy_from(input);
			let mut trans = vec![usize::MAX; cols.len()];
			let count =
				short::try_factor(a.rb_mut(), cols.start, cols.end, &mut trans);
			if let Some(first) = first_pivot {
				core::assert_eq!(trans[0], first);
				check_short_f64_panel(
					input,
					a.rb(),
					cols,
					&trans,
					count.unwrap(),
				);
			} else {
				core::assert!(count.is_none());
				core::assert!(trans.iter().all(|&p| p == usize::MAX));
				for j in 0..n {
					for i in 0..m {
						core::assert_eq!(
							a[(i, j)].to_bits(),
							input[(i, j)].to_bits()
						);
					}
				}
			}
		}

		fn available() -> bool {
			let available = std::is_x86_feature_detected!("avx512f");
			if !available {
				std::eprintln!("skipped: AVX-512F is unavailable");
			}
			available
		}

		#[test]
		fn page_edge_fallback_precedes_writes() {
			if !available() {
				return;
			}
			let a = Mat::from_fn(38, 8, |i, j| (1 + i + j) as f64);
			for gap in (0..=72).step_by(8) {
				check_kernel(a.as_ref(), 0..8, gap, (gap >= 56).then_some(37));
			}
		}

		#[test]
		fn avx512_matches_the_generic_leaf() {
			if !available() {
				return;
			}
			for (m, w) in [(17, 16), (33, 8), (50, 16), (63, 63)] {
				// Tie across vectors and put row markers on both sides.
				let a = Mat::from_fn(m, w + 2, |i, j| match j {
					0 => (i + 1) as f64,
					j if j == w + 1 => -((i + 1) as f64),
					1 if i == 7 => -2.0,
					1 if i == 8 => 2.0,
					_ => ((i * 31 + (j - 1) * (23 + i)) % 97) as f64 / 97.0,
				});
				check_kernel(a.as_ref(), 1..w + 1, 56, Some(7));
			}
		}

		#[test]
		fn checks_the_entire_panel_before_writing() {
			if !available() {
				return;
			}
			let cutoff = f64::from_bits((1023 + 896) << 52);
			let below = f64::from_bits(cutoff.to_bits() - 1);
			let mut a = Mat::from_fn(33, 8, |i, j| (1 + i + j) as f64);
			for value in
				[f64::NAN, f64::NEG_INFINITY, f64::MAX, -cutoff, cutoff]
			{
				a[(32, 7)] = value;
				check_kernel(a.as_ref(), 0..8, 56, None);
			}
			for value in [below, 1.0] {
				a[(32, 7)] = value;
				check_kernel(a.as_ref(), 0..8, 56, Some(32));
			}
		}

		#[test]
		fn keeps_small_narrow_leaves_generic() {
			// Default 23x23 splits into a 16-column block and a 7-column
			// tail. Its first 8-column leaf is the only one taller than 16.
			let w =
				<PartialPivLuParams as Auto<f64>>::auto().recursion_threshold;
			core::assert_eq!(left_width(23), 16);
			core::assert_eq!(left_width(16), w);
			for m in 1..=32 {
				core::assert!(!short::eligible(m, w));
			}
			for (m, n) in [
				(17, 15),
				(23, 16),
				(23, 23),
				(24, 16),
				(32, 24),
				(33, 7),
				(65, 16),
			] {
				core::assert!(!short::eligible(m, n));
			}
			for (m, n) in
				[(17, 16), (18, 18), (25, 16), (33, 8), (50, 16), (63, 8)]
			{
				core::assert!(short::eligible(m, n));
			}
		}
	}

	#[test]
	fn f64_default_leaf_factors() {
		let rt_f64 =
			<PartialPivLuParams as Auto<f64>>::auto().recursion_threshold;
		let rt_f32 =
			<PartialPivLuParams as Auto<f32>>::auto().recursion_threshold;
		let rt_c64 =
			<PartialPivLuParams as Auto<c64>>::auto().recursion_threshold;
		assert!(all(
			rt_f64 == F64_RECURSION_THRESHOLD,
			rt_f32 == 16,
			rt_c64 == C64_RECURSION_THRESHOLD,
			C64_RECURSION_THRESHOLD == 8
		));
		let rng = &mut StdRng::seed_from_u64(0x1EAF);
		for n in [7usize, 8, 9, 17, 100, 257] {
			let A = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			for team in [1usize, 4] {
				let mut LU = A.clone();
				let (mut perm, mut inv) = (vec![0usize; n], vec![0usize; n]);
				crate::team::with_team(team, |par| {
					lu_in_place(
						LU.as_mut(),
						&mut perm,
						&mut inv,
						par,
						MemStack::new(&mut MemBuffer::new(
							lu_in_place_scratch::<usize, f64>(
								n,
								n,
								ParShape::Seq,
								default(),
							),
						)),
						default(),
					);
				});
				let L = Mat::<f64>::from_fn(n, n, |i, j| {
					if i > j {
						LU[(i, j)]
					} else if i == j {
						1.0
					} else {
						0.0
					}
				});
				let U = Mat::<f64>::from_fn(n, n, |i, j| {
					if i <= j { LU[(i, j)] } else { 0.0 }
				});
				let PA = Mat::<f64>::from_fn(n, n, |i, j| A[(perm[i], j)]);
				let err = (&PA - &L * &U).norm_max();
				let tol = 64.0 * n as f64 * f64::EPSILON * A.norm_max();
				assert!(
					err <= tol,
					"n={n} team={team}: |PA - LU| = {err:e} > {tol:e}"
				);
			}
		}
	}

	#[test]
	fn c64_default_leaf_factors() {
		let rng = &mut StdRng::seed_from_u64(0xC1EAF);
		for n in [7usize, 8, 9, 15, 16, 17, 100, 257] {
			let re = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let im = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let A = Mat::<c64>::from_fn(n, n, |i, j| {
				c64::new(re[(i, j)], im[(i, j)])
			});
			for team in [1usize, 4] {
				let mut LU = A.clone();
				let (mut perm, mut inv) = (vec![0usize; n], vec![0usize; n]);
				crate::team::with_team(team, |par| {
					lu_in_place(
						LU.as_mut(),
						&mut perm,
						&mut inv,
						par,
						MemStack::new(&mut MemBuffer::new(
							lu_in_place_scratch::<usize, c64>(
								n,
								n,
								ParShape::Seq,
								default(),
							),
						)),
						default(),
					);
				});
				let zero = c64::new(0.0, 0.0);
				let L = Mat::<c64>::from_fn(n, n, |i, j| {
					if i > j {
						LU[(i, j)]
					} else if i == j {
						c64::new(1.0, 0.0)
					} else {
						zero
					}
				});
				let U = Mat::<c64>::from_fn(n, n, |i, j| {
					if i <= j { LU[(i, j)] } else { zero }
				});
				let PA = Mat::<c64>::from_fn(n, n, |i, j| A[(perm[i], j)]);
				let err = (&PA - &L * &U).norm_max();
				let tol = 64.0 * n as f64 * f64::EPSILON * A.norm_max();
				assert!(
					err <= tol,
					"n={n} team={team}: |PA - LU| = {err:e} > {tol:e}"
				);
			}
		}
	}
}

//! computes the $LU$ decomposition of a given sparse matrix. see
//! [`colmat::linalg::lu`](crate::linalg::lu) for more info
//!
//! the entry point in this module is [`SymbolicLu`] and
//! [`factorize_symbolic_lu`]
//!
//! # note
//! the functions in this module accept unsorted inputs, and may produce
//! unsorted decomposition factors.
use crate::assert;
use crate::internal_prelude_sp::*;
use crate::sparse::utils;
use linalg::lu::partial_pivoting::factor::PartialPivLuParams;
use linalg_sp::cholesky::simplicial::EliminationTreeRef;
use linalg_sp::{
	LuError, SupernodalThreshold, SymbolicSupernodalParams, colamd,
};
#[inline(never)]
fn resize_vec<T: Clone>(
	v: &mut alloc::vec::Vec<T>,
	n: usize,
	exact: bool,
	reserve_only: bool,
	value: T,
) -> Result<(), FaerError> {
	let reserve = if exact {
		alloc::vec::Vec::try_reserve_exact
	} else {
		alloc::vec::Vec::try_reserve
	};
	reserve(v, n.saturating_sub(v.len()))
		.map_err(|_| FaerError::OutOfMemory)?;
	if !reserve_only {
		v.resize(Ord::max(n, v.len()), value);
	}
	Ok(())
}
/// supernodal factorization module
///
/// a supernodal factorization is one that processes the elements of the $LU$
/// factors of the input matrix by blocks, rather than by single elements. this
/// is more efficient if the lu factors are somewhat dense
pub mod supernodal {
	use super::*;
	use crate::assert;

	pub fn solve_in_place_scratch<I: Index, T: ComplexField>(
		dim: usize,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq {
		let _ = par;
		crate::perm::permute_rows_in_place_scratch::<I, T>(dim, rhs_ncols)
			.or(temp_mat_scratch::<T>(dim, rhs_ncols))
	}

	pub fn solve_transpose_in_place_scratch<I: Index, T: ComplexField>(
		dim: usize,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq {
		solve_in_place_scratch::<I, T>(dim, rhs_ncols, par)
	}

	/// $LU$ factor structure containing the symbolic structure
	#[derive(Debug, Clone)]
	pub struct SymbolicSupernodalLu<I: Index> {
		pub(super) supernode_ptr: alloc::vec::Vec<I>,
		pub(super) super_etree: alloc::vec::Vec<I>,
		pub(super) nrows: usize,
		pub(super) ncols: usize,
	}
	/// $LU$ factor structure containing the symbolic and numerical
	/// representations
	#[derive(Debug, Clone)]
	pub struct SupernodalLu<I: Index, T> {
		nrows: usize,
		ncols: usize,
		nsupernodes: usize,
		supernode_ptr: alloc::vec::Vec<I>,
		l_col_ptr_for_row_idx: alloc::vec::Vec<I>,
		l_col_ptr_for_val: alloc::vec::Vec<I>,
		l_row_idx: alloc::vec::Vec<I>,
		l_val: alloc::vec::Vec<T>,
		ut_col_ptr_for_row_idx: alloc::vec::Vec<I>,
		ut_col_ptr_for_val: alloc::vec::Vec<I>,
		ut_row_idx: alloc::vec::Vec<I>,
		ut_val: alloc::vec::Vec<T>,

		u_compress_cols: alloc::vec::Vec<alloc::vec::Vec<I>>,
		l_compress_rows: alloc::vec::Vec<alloc::vec::Vec<I>>,
	}
	impl<I: Index, T> Default for SupernodalLu<I, T> {
		fn default() -> Self {
			Self::new()
		}
	}
	impl<I: Index, T> SupernodalLu<I, T> {
		/// creates a new supernodal $LU$ of a $0 \times 0$ matrix
		#[inline]
		pub fn new() -> Self {
			Self {
				nrows: 0,
				ncols: 0,
				nsupernodes: 0,
				supernode_ptr: alloc::vec::Vec::new(),
				l_col_ptr_for_row_idx: alloc::vec::Vec::new(),
				ut_col_ptr_for_row_idx: alloc::vec::Vec::new(),
				l_col_ptr_for_val: alloc::vec::Vec::new(),
				ut_col_ptr_for_val: alloc::vec::Vec::new(),
				l_row_idx: alloc::vec::Vec::new(),
				ut_row_idx: alloc::vec::Vec::new(),
				l_val: alloc::vec::Vec::new(),
				ut_val: alloc::vec::Vec::new(),
				u_compress_cols: alloc::vec::Vec::new(),
				l_compress_rows: alloc::vec::Vec::new(),
			}
		}

		/// returns the number of rows of $A$
		#[inline]
		pub fn nrows(&self) -> usize {
			self.nrows
		}

		/// returns the number of columns of $A$
		#[inline]
		pub fn ncols(&self) -> usize {
			self.ncols
		}

		#[allow(clippy::type_complexity)] // faer signature shape, kept explicit to match upstream
		/// Materializes the saved unit lower and upper factors as CSC matrices.
		///
		/// # Errors
		/// Returns an allocation or sparse index capacity error if the output cannot be built.
		pub(super) fn factors(
			&self,
		) -> Result<
			(SparseColMat<I, T>, SparseColMat<I, T>),
			crate::sparse::CreationError,
		>
		where
			T: ComplexField,
		{
			let mut lower = alloc::vec::Vec::new();
			let mut upper = alloc::vec::Vec::new();
			lower
				.try_reserve(self.l_val.len())
				.map_err(FaerError::from)?;
			upper
				.try_reserve(
					self.l_val
						.len()
						.checked_add(self.ut_val.len())
						.ok_or(FaerError::IndexOverflow)?,
				)
				.map_err(FaerError::from)?;
			for s in 0..self.nsupernodes {
				let begin = self.supernode_ptr[s].zx();
				let width = self.supernode_ptr[s + 1].zx() - begin;
				let rows = &self.l_row_idx[self.l_col_ptr_for_row_idx[s].zx()
					..self.l_col_ptr_for_row_idx[s + 1].zx()];
				let vals = &self.l_val[self.l_col_ptr_for_val[s].zx()
					..self.l_col_ptr_for_val[s + 1].zx()];
				for j in 0..width {
					for (i, &row) in rows.iter().enumerate() {
						let row = if i < width {
							I::truncate(begin + i)
						} else {
							row
						};
						let col = I::truncate(begin + j);
						if i > j {
							lower.push(Triplet {
								row,
								col,
								val: copy(&vals[i + j * rows.len()]),
							});
						} else if i == j {
							lower.push(Triplet {
								row,
								col,
								val: one::<T>(),
							});
						}
						if i <= j {
							upper.push(Triplet {
								row,
								col,
								val: copy(&vals[i + j * rows.len()]),
							});
						}
					}
				}
				let cols = &self.ut_row_idx[self.ut_col_ptr_for_row_idx[s].zx()
					..self.ut_col_ptr_for_row_idx[s + 1].zx()];
				let vals = &self.ut_val[self.ut_col_ptr_for_val[s].zx()
					..self.ut_col_ptr_for_val[s + 1].zx()];
				for j in 0..width {
					for (i, &col) in cols.iter().enumerate() {
						upper.push(Triplet {
							row: I::truncate(begin + j),
							col,
							val: copy(&vals[i + j * cols.len()]),
						});
					}
				}
			}
			Ok((
				SparseColMat::try_new_from_triplets(
					self.nrows, self.ncols, &lower,
				)?,
				SparseColMat::try_new_from_triplets(
					self.nrows, self.ncols, &upper,
				)?,
			))
		}

		/// returns the number of supernodes
		#[inline]
		pub fn n_supernodes(&self) -> usize {
			self.nsupernodes
		}

		/// solves the equation $A x = \text{rhs}$ and stores the result in
		/// `rhs`, implicitly conjugating $A$ if needed
		///
		/// # panics
		/// - panics if `self.nrows() != self.ncols()`
		/// - panics if `rhs.nrows() != self.nrows()`
		#[track_caller]
		pub fn solve_in_place_with_conj(
			&self,
			row_perm: PermRef<'_, I>,
			col_perm: PermRef<'_, I>,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			assert!(all(
				self.nrows() == self.ncols(),
				self.nrows() == rhs.nrows()
			));
			let mut X = rhs;
			crate::perm::permute_rows_in_place(X.rb_mut(), row_perm, stack);
			self.l_solve_in_place_with_conj(
				conj_lhs,
				X.rb_mut(),
				par.reborrow(),
				stack,
			);
			self.u_solve_in_place_with_conj(conj_lhs, X.rb_mut(), par, stack);
			crate::perm::permute_rows_in_place(
				X.rb_mut(),
				col_perm.inverse(),
				stack,
			);
		}

		/// solves the equation $A^\top x = \text{rhs}$ and stores the result in
		/// `rhs`, implicitly conjugating $A$ if needed
		///
		/// # panics
		/// - panics if `self.nrows() != self.ncols()`
		/// - panics if `rhs.nrows() != self.nrows()`
		#[track_caller]
		pub fn solve_transpose_in_place_with_conj(
			&self,
			row_perm: PermRef<'_, I>,
			col_perm: PermRef<'_, I>,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			assert!(all(
				self.nrows() == self.ncols(),
				self.nrows() == rhs.nrows()
			));
			let mut X = rhs;
			crate::perm::permute_rows_in_place(X.rb_mut(), col_perm, stack);
			self.u_solve_transpose_in_place_with_conj(
				conj_lhs,
				X.rb_mut(),
				par.reborrow(),
				stack,
			);
			self.l_solve_transpose_in_place_with_conj(
				conj_lhs,
				X.rb_mut(),
				par,
				stack,
			);
			crate::perm::permute_rows_in_place(
				X.rb_mut(),
				row_perm.inverse(),
				stack,
			);
		}

		#[track_caller]
		pub(crate) fn l_solve_in_place_with_conj(
			&self,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			let lu = self;
			assert!(lu.nrows() == lu.ncols());
			assert!(lu.nrows() == rhs.nrows());
			let mut X = rhs;
			let nrhs = X.ncols();
			let supernode_ptr = &*lu.supernode_ptr;
			alloca!('stack: {
				let mut work =
					unsafe { mat![uninit::<T>, X.nrows(), X.ncols()] };
			});
			for s in 0..lu.nsupernodes {
				let s_begin = supernode_ptr[s].zx();
				let s_end = supernode_ptr[s + 1].zx();
				let s_size = s_end - s_begin;
				let s_row_idx_count = lu.l_col_ptr_for_row_idx[s + 1].zx()
					- lu.l_col_ptr_for_row_idx[s].zx();
				let L = &lu.l_val[lu.l_col_ptr_for_val[s].zx()
					..lu.l_col_ptr_for_val[s + 1].zx()];
				let L =
					MatRef::from_column_major_slice(L, s_row_idx_count, s_size);
				let (L_top, L_bot) = L.split_at_row(s_size);
				linalg::triangular_solve::solve_unit_lower_triangular_in_place_with_conj(
					L_top,
					conj_lhs,
					X.rb_mut().subrows_mut(s_begin, s_size),
					par.reborrow(),
				);
				linalg::matmul::matmul_with_conj(
					work.rb_mut().subrows_mut(0, s_row_idx_count - s_size),
					Accum::Replace,
					L_bot,
					conj_lhs,
					X.rb().subrows(s_begin, s_size),
					Conj::No,
					one::<T>(),
					par.reborrow(),
				);
				for j in 0..nrhs {
					for (idx, &i) in lu.l_row_idx[lu.l_col_ptr_for_row_idx[s]
						.zx()
						..lu.l_col_ptr_for_row_idx[s + 1].zx()][s_size..]
						.iter()
						.enumerate()
					{
						let i = i.zx();
						X[(i, j)] -= &work[(idx, j)];
					}
				}
			}
		}

		#[track_caller]
		pub(crate) fn l_solve_transpose_in_place_with_conj(
			&self,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			let lu = self;
			assert!(lu.nrows() == lu.ncols());
			assert!(lu.nrows() == rhs.nrows());
			let mut X = rhs;
			let nrhs = X.ncols();
			let supernode_ptr = &*lu.supernode_ptr;
			alloca!('stack: {
				let mut work =
					unsafe { mat![uninit::<T>, X.nrows(), X.ncols()] };
			});
			for s in (0..lu.nsupernodes).rev() {
				let s_begin = supernode_ptr[s].zx();
				let s_end = supernode_ptr[s + 1].zx();
				let s_size = s_end - s_begin;
				let s_row_idx_count = lu.l_col_ptr_for_row_idx[s + 1].zx()
					- lu.l_col_ptr_for_row_idx[s].zx();
				let L = &lu.l_val[lu.l_col_ptr_for_val[s].zx()
					..lu.l_col_ptr_for_val[s + 1].zx()];
				let L =
					MatRef::from_column_major_slice(L, s_row_idx_count, s_size);
				let (L_top, L_bot) = L.split_at_row(s_size);
				for j in 0..nrhs {
					for (idx, &i) in lu.l_row_idx[lu.l_col_ptr_for_row_idx[s]
						.zx()
						..lu.l_col_ptr_for_row_idx[s + 1].zx()][s_size..]
						.iter()
						.enumerate()
					{
						let i = i.zx();
						work[(idx, j)] = X[(i, j)].copy();
					}
				}
				linalg::matmul::matmul_with_conj(
					X.rb_mut().subrows_mut(s_begin, s_size),
					Accum::Add,
					L_bot.transpose(),
					conj_lhs,
					work.rb().subrows(0, s_row_idx_count - s_size),
					Conj::No,
					-one::<T>(),
					par.reborrow(),
				);
				linalg::triangular_solve::solve_unit_upper_triangular_in_place_with_conj(
					L_top.transpose(),
					conj_lhs,
					X.rb_mut().subrows_mut(s_begin, s_size),
					par.reborrow(),
				);
			}
		}

		#[track_caller]
		pub(crate) fn u_solve_in_place_with_conj(
			&self,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			let lu = self;
			assert!(lu.nrows() == lu.ncols());
			assert!(lu.nrows() == rhs.nrows());
			let mut X = rhs;
			let nrhs = X.ncols();
			let supernode_ptr = &*lu.supernode_ptr;
			alloca!('stack: {
				let mut work =
					unsafe { mat![uninit::<T>, X.nrows(), X.ncols()] };
			});
			for s in (0..lu.nsupernodes).rev() {
				let s_begin = supernode_ptr[s].zx();
				let s_end = supernode_ptr[s + 1].zx();
				let s_size = s_end - s_begin;
				let s_row_idx_count = lu.l_col_ptr_for_row_idx[s + 1].zx()
					- lu.l_col_ptr_for_row_idx[s].zx();
				let s_col_index_count = lu.ut_col_ptr_for_row_idx[s + 1].zx()
					- lu.ut_col_ptr_for_row_idx[s].zx();
				let L = &lu.l_val[lu.l_col_ptr_for_val[s].zx()
					..lu.l_col_ptr_for_val[s + 1].zx()];
				let L =
					MatRef::from_column_major_slice(L, s_row_idx_count, s_size);
				let U = &lu.ut_val[lu.ut_col_ptr_for_val[s].zx()
					..lu.ut_col_ptr_for_val[s + 1].zx()];
				let U_right = MatRef::from_column_major_slice(
					U,
					s_col_index_count,
					s_size,
				)
				.transpose();
				for j in 0..nrhs {
					for (idx, &i) in lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[s]
						.zx()
						..lu.ut_col_ptr_for_row_idx[s + 1].zx()]
						.iter()
						.enumerate()
					{
						let i = i.zx();
						work[(idx, j)] = X[(i, j)].copy();
					}
				}
				let (U_left, _) = L.split_at_row(s_size);
				linalg::matmul::matmul_with_conj(
					X.rb_mut().subrows_mut(s_begin, s_size),
					Accum::Add,
					U_right,
					conj_lhs,
					work.rb().subrows(0, s_col_index_count),
					Conj::No,
					-one::<T>(),
					par.reborrow(),
				);
				linalg::triangular_solve::solve_upper_triangular_in_place_with_conj(U_left, conj_lhs, X.rb_mut().subrows_mut(s_begin, s_size), par.reborrow());
			}
		}

		#[track_caller]
		pub(crate) fn u_solve_transpose_in_place_with_conj(
			&self,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			let lu = self;
			assert!(lu.nrows() == lu.ncols());
			assert!(lu.nrows() == rhs.nrows());
			let mut X = rhs;
			let nrhs = X.ncols();
			let supernode_ptr = &*lu.supernode_ptr;
			alloca!('stack: {
				let mut work =
					unsafe { mat![uninit::<T>, X.nrows(), X.ncols()] };
			});
			for s in 0..lu.nsupernodes {
				let s_begin = supernode_ptr[s].zx();
				let s_end = supernode_ptr[s + 1].zx();
				let s_size = s_end - s_begin;
				let s_row_idx_count = lu.l_col_ptr_for_row_idx[s + 1].zx()
					- lu.l_col_ptr_for_row_idx[s].zx();
				let s_col_index_count = lu.ut_col_ptr_for_row_idx[s + 1].zx()
					- lu.ut_col_ptr_for_row_idx[s].zx();
				let L = &lu.l_val[lu.l_col_ptr_for_val[s].zx()
					..lu.l_col_ptr_for_val[s + 1].zx()];
				let L =
					MatRef::from_column_major_slice(L, s_row_idx_count, s_size);
				let U = &lu.ut_val[lu.ut_col_ptr_for_val[s].zx()
					..lu.ut_col_ptr_for_val[s + 1].zx()];
				let U_right = MatRef::from_column_major_slice(
					U,
					s_col_index_count,
					s_size,
				)
				.transpose();
				let (U_left, _) = L.split_at_row(s_size);
				linalg::triangular_solve::solve_lower_triangular_in_place_with_conj(
					U_left.transpose(),
					conj_lhs,
					X.rb_mut().subrows_mut(s_begin, s_size),
					par.reborrow(),
				);
				linalg::matmul::matmul_with_conj(
					work.rb_mut().subrows_mut(0, s_col_index_count),
					Accum::Replace,
					U_right.transpose(),
					conj_lhs,
					X.rb().subrows(s_begin, s_size),
					Conj::No,
					one::<T>(),
					par.reborrow(),
				);
				for j in 0..nrhs {
					for (idx, &i) in lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[s]
						.zx()
						..lu.ut_col_ptr_for_row_idx[s + 1].zx()]
						.iter()
						.enumerate()
					{
						let i = i.zx();
						X[(i, j)] -= &work[(idx, j)];
					}
				}
			}
		}
	}
	/// computes the layout of the workspace required to compute the symbolic
	/// $LU$ factorization of a square matrix with size `n`.
	pub fn factorize_supernodal_symbolic_lu_scratch<I: Index>(
		nrows: usize,
		ncols: usize,
	) -> StackReq {
		let _ = nrows;
		linalg_sp::cholesky::supernodal::factorize_supernodal_symbolic_cholesky_scratch::<I>(ncols)
	}
	#[allow(clippy::needless_range_loop)]
	// index loop kept as written: the body indexes parallel buffers and strided views
	/// computes the symbolic structure of the $LU$ factors of the matrix $A$
	#[track_caller]
	pub fn factorize_supernodal_symbolic_lu<I: Index>(
		A: SymbolicSparseColMatRef<'_, I>,
		col_perm: Option<PermRef<'_, I>>,
		min_col: &[I],
		etree: EliminationTreeRef<'_, I>,
		col_counts: &[I],
		stack: &mut MemStack,
		params: SymbolicSupernodalParams<'_>,
	) -> Result<SymbolicSupernodalLu<I>, FaerError> {
		let m = A.nrows();
		let n = A.ncols();
		with_dim!(M, m);
		with_dim!(N, n);
		let I = I::truncate;
		let A = A.as_shape(M, N);
		let min_col = Array::from_ref(
			MaybeIdx::from_slice_ref_checked(bytemuck::cast_slice(min_col), N),
			M,
		);
		let etree = etree.as_bound(N);
		let L = linalg_sp::cholesky::supernodal::ghost_factorize_supernodal_symbolic(
			A,
			col_perm.map(|perm| perm.as_shape(N)),
			Some(min_col),
			linalg_sp::cholesky::supernodal::CholeskyInput::ATA,
			etree,
			Array::from_ref(col_counts, N),
			stack,
			params,
		)?;
		let n_supernodes = L.n_supernodes();
		let mut super_etree = try_zeroed::<I>(n_supernodes)?;
		let (index_to_super, _) = unsafe { stack.make_raw::<I>(*N) };
		for s in 0..n_supernodes {
			index_to_super
				[L.supernode_begin[s].zx()..L.supernode_begin[s + 1].zx()]
				.fill(I(s));
		}
		for s in 0..n_supernodes {
			let last = L.supernode_begin[s + 1].zx() - 1;
			if let Some(parent) = etree[N.check(last)].idx() {
				super_etree[s] = index_to_super[*parent.zx()];
			} else {
				super_etree[s] = I(NONE);
			}
		}
		Ok(SymbolicSupernodalLu {
			supernode_ptr: L.supernode_begin,
			super_etree,
			nrows: *A.nrows(),
			ncols: *A.ncols(),
			// row_major: L.row_major,
			// supernode_postorder: L.supernode_postorder,
			// supernode_postorder_inv: L.supernode_postorder_inv,
			// descendant_count: L.descendant_count,
		})
	}
	struct MatU8 {
		data: alloc::vec::Vec<u8>,
		nrows: usize,
	}
	impl MatU8 {
		fn new() -> Self {
			Self {
				data: alloc::vec::Vec::new(),
				nrows: 0,
			}
		}

		fn with_dims(nrows: usize, ncols: usize) -> Result<Self, FaerError> {
			Ok(Self {
				data: try_collect((0..(nrows * ncols)).map(|_| 1u8))?,
				nrows,
			})
		}
	}
	impl core::ops::Index<(usize, usize)> for MatU8 {
		type Output = u8;

		#[inline(always)]
		fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
			&self.data[row + col * self.nrows]
		}
	}
	impl core::ops::IndexMut<(usize, usize)> for MatU8 {
		#[inline(always)]
		fn index_mut(
			&mut self,
			(row, col): (usize, usize),
		) -> &mut Self::Output {
			&mut self.data[row + col * self.nrows]
		}
	}
	struct Front;
	struct LPanel;
	struct UPanel;
	#[inline(never)]
	fn noinline<T, R>(_: T, f: impl FnOnce() -> R) -> R {
		f()
	}
	/// computes the layout of the workspace required to perform a numeric $LU$
	/// factorization
	pub fn factorize_supernodal_numeric_lu_scratch<
		I: Index,
		T: ComplexField,
	>(
		symbolic: &SymbolicSupernodalLu<I>,
		params: Spec<PartialPivLuParams, T>,
	) -> StackReq {
		let m = StackReq::new::<I>(symbolic.nrows);
		let n = StackReq::new::<I>(symbolic.ncols);
		_ = params;
		StackReq::all_of(&[
			n.array(2),
			m.array(5),
			StackReq::new::<I>(symbolic.supernode_ptr.len()),
		])
	}
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	#[allow(clippy::needless_range_loop)]
	// index loop kept as written: the body indexes parallel buffers and strided views
	/// computes the numeric values of the $LU$ factors of the matrix $A$ as
	/// well as the row pivoting permutation, and stores them in `lu` and
	/// `row_perm`/`row_perm_inv`
	pub fn factorize_supernodal_numeric_lu<I: Index, T: ComplexField>(
		row_perm: &mut [I],
		row_perm_inv: &mut [I],
		lu: &mut SupernodalLu<I, T>,
		A: SparseColMatRef<'_, I, T>,
		AT: SparseColMatRef<'_, I, T>,
		col_perm: PermRef<'_, I>,
		symbolic: &SymbolicSupernodalLu<I>,
		mut par: Par,
		stack: &mut MemStack,
		params: Spec<PartialPivLuParams, T>,
	) -> Result<(), LuError> {
		use linalg_sp::cholesky::supernodal::partition_fn;
		let SymbolicSupernodalLu {
			supernode_ptr,
			super_etree,
			nrows: _,
			ncols: _,
			..
		} = symbolic;

		let I = I::truncate;
		let I_checked = |x: usize| -> Result<I, FaerError> {
			if x > I::Signed::MAX.zx() {
				Err(FaerError::IndexOverflow)
			} else {
				Ok(I(x))
			}
		};
		let to_wide = |x: I| -> u128 { x.zx() as _ };
		let from_wide_checked = |x: u128| -> Result<I, FaerError> {
			if x > I::Signed::MAX.zx() as u128 {
				Err(FaerError::IndexOverflow)
			} else {
				Ok(I(x as _))
			}
		};
		let m = A.nrows();
		let n = A.ncols();
		assert!(m >= n);
		assert!(all(AT.nrows() == n, AT.ncols() == m));
		assert!(all(row_perm.len() == m, row_perm_inv.len() == m));
		let n_supernodes = super_etree.len();
		assert!(supernode_ptr.len() == n_supernodes + 1);
		assert!(supernode_ptr[n_supernodes].zx() == n);
		lu.nrows = 0;
		lu.ncols = 0;
		lu.nsupernodes = 0;
		lu.supernode_ptr.clear();

		let (index_to_super, stack) = unsafe { stack.make_raw::<I>(n) };
		let (supernode_visited, stack) =
			unsafe { stack.make_raw::<I>(n_supernodes) };
		let u_compress_cols = &mut lu.u_compress_cols;
		let l_compress_rows = &mut lu.l_compress_rows;

		supernode_visited.fill(I(0));

		u_compress_cols
			.try_reserve_exact(n_supernodes)
			.map_err(|_| FaerError::OutOfMemory)?;
		l_compress_rows
			.try_reserve_exact(m)
			.map_err(|_| FaerError::OutOfMemory)?;

		for v in u_compress_cols.iter_mut() {
			v.clear();
		}
		for v in l_compress_rows.iter_mut() {
			v.clear();
		}

		u_compress_cols.resize_with(n_supernodes, alloc::vec::Vec::new);
		l_compress_rows.resize_with(m, alloc::vec::Vec::new);

		for s in 0..n_supernodes {
			index_to_super[supernode_ptr[s].zx()..supernode_ptr[s + 1].zx()]
				.fill(I(s));
		}

		let (col_global_to_local, stack) = unsafe { stack.make_raw::<I>(n) };
		let (row_global_to_local, stack) = unsafe { stack.make_raw::<I>(m) };
		let (marked, stack) = unsafe { stack.make_raw::<I>(m) };
		let (indices, stack) = unsafe { stack.make_raw::<I>(m) };
		let (transpositions, stack) = unsafe { stack.make_raw::<I>(m) };
		let (d_active_rows, _) = unsafe { stack.make_raw::<I>(m) };
		col_global_to_local.fill(I(NONE));
		row_global_to_local.fill(I(NONE));
		marked.fill(I(0));
		resize_vec(
			&mut lu.l_col_ptr_for_row_idx,
			n_supernodes + 1,
			true,
			false,
			I(0),
		)?;
		resize_vec(
			&mut lu.ut_col_ptr_for_row_idx,
			n_supernodes + 1,
			true,
			false,
			I(0),
		)?;
		resize_vec(
			&mut lu.l_col_ptr_for_val,
			n_supernodes + 1,
			true,
			false,
			I(0),
		)?;
		resize_vec(
			&mut lu.ut_col_ptr_for_val,
			n_supernodes + 1,
			true,
			false,
			I(0),
		)?;
		lu.l_col_ptr_for_row_idx[0] = I(0);
		lu.ut_col_ptr_for_row_idx[0] = I(0);
		lu.l_col_ptr_for_val[0] = I(0);
		lu.ut_col_ptr_for_val[0] = I(0);
		for i in 0..m {
			row_perm[i] = I(i);
		}
		for i in 0..m {
			row_perm_inv[i] = I(i);
		}
		let (col_perm, col_perm_inv) = col_perm.arrays();
		let mut contrib_work = try_collect((0..n_supernodes).map(|_| {
			(
				alloc::vec::Vec::<T>::new(),
				alloc::vec::Vec::<I>::new(),
				0usize,
				MatU8::new(),
			)
		}))?;
		let work_to_mat_mut =
			|v: &mut alloc::vec::Vec<T>, nrows: usize, ncols: usize| unsafe {
				MatMut::from_raw_parts_mut(
					v.as_mut_ptr(),
					nrows,
					ncols,
					1,
					nrows as isize,
				)
			};
		let mut A_leftover = A.compute_nnz();
		for s in 0..n_supernodes {
			let s_begin = supernode_ptr[s].zx();
			let s_end = supernode_ptr[s + 1].zx();
			let s_size = s_end - s_begin;
			let mut s_row_idx_count = 0usize;
			let (left_contrib, right_contrib) = contrib_work.split_at_mut(s);
			let s_row_idx = &mut *indices;
			for j in s_begin..s_end {
				let pj = col_perm[j].zx();
				let row_idx = A.row_idx_of_col_raw(pj);
				for i in row_idx {
					let i = i.zx();
					let pi = row_perm_inv[i].zx();
					if pi < s_begin {
						continue;
					}
					if marked[i] < I(2 * s + 1) {
						s_row_idx[s_row_idx_count] = I(i);
						s_row_idx_count += 1;
						marked[i] = I(2 * s + 1);
					}
				}
			}

			for d in &u_compress_cols[s] {
				let d = d.zx();
				let d_begin = supernode_ptr[d].zx();
				let d_end = supernode_ptr[d + 1].zx();
				let d_size = d_end - d_begin;
				let d_row_idx = &lu.l_row_idx[lu.l_col_ptr_for_row_idx[d].zx()
					..lu.l_col_ptr_for_row_idx[d + 1].zx()][d_size..];
				let d_col_idx = &lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[d].zx()
					..lu.ut_col_ptr_for_row_idx[d + 1].zx()];
				let d_col_start =
					d_col_idx.partition_point(partition_fn(s_begin));
				if d_col_start < d_col_idx.len()
					&& d_col_idx[d_col_start].zx() < s_end
				{
					for i in d_row_idx.iter() {
						let i = i.zx();
						let pi = row_perm_inv[i].zx();
						if pi < s_begin {
							continue;
						}
						if marked[i] < I(2 * s + 1) {
							s_row_idx[s_row_idx_count] = I(i);
							s_row_idx_count += 1;
							marked[i] = I(2 * s + 1);
						}
					}
				}
			}
			lu.l_col_ptr_for_row_idx[s + 1] =
				I_checked(lu.l_col_ptr_for_row_idx[s].zx() + s_row_idx_count)?;
			lu.l_col_ptr_for_val[s + 1] = from_wide_checked(
				to_wide(lu.l_col_ptr_for_val[s])
					+ (s_row_idx_count as u128 * s_size as u128),
			)?;
			resize_vec(
				&mut lu.l_row_idx,
				lu.l_col_ptr_for_row_idx[s + 1].zx(),
				false,
				false,
				I(0),
			)?;
			resize_vec::<T>(
				&mut lu.l_val,
				lu.l_col_ptr_for_val[s + 1].zx(),
				false,
				false,
				zero::<T>(),
			)?;
			lu.l_row_idx[lu.l_col_ptr_for_row_idx[s].zx()
				..lu.l_col_ptr_for_row_idx[s + 1].zx()]
				.copy_from_slice(&s_row_idx[..s_row_idx_count]);
			lu.l_row_idx[lu.l_col_ptr_for_row_idx[s].zx()
				..lu.l_col_ptr_for_row_idx[s + 1].zx()]
				.sort_unstable();
			let (left_row_idx, right_row_idx) =
				lu.l_row_idx.split_at_mut(lu.l_col_ptr_for_row_idx[s].zx());
			let s_row_idx =
				&mut right_row_idx[0..lu.l_col_ptr_for_row_idx[s + 1].zx()
					- lu.l_col_ptr_for_row_idx[s].zx()];
			for (idx, i) in s_row_idx.iter().enumerate() {
				let i = i.zx();
				row_global_to_local[i] = I(idx);
			}
			let s_L = &mut lu.l_val[lu.l_col_ptr_for_val[s].zx()
				..lu.l_col_ptr_for_val[s + 1].zx()];
			let mut s_L = MatMut::from_column_major_slice_mut(
				s_L,
				s_row_idx_count,
				s_size,
			);
			s_L.fill(zero());
			for j in s_begin..s_end {
				let pj = col_perm[j].zx();
				let row_idx = A.row_idx_of_col(pj);
				let val = A.val_of_col(pj);
				for (i, val) in iter::zip(row_idx, val) {
					let pi = row_perm_inv[i].zx();
					if pi < s_begin {
						continue;
					}
					assert!(A_leftover > 0);
					A_leftover -= 1;
					let ix = row_global_to_local[i].zx();
					let iy = j - s_begin;
					s_L[(ix, iy)] += val;
				}
			}
			noinline(LPanel, || {
				for d in &u_compress_cols[s] {
					let d = d.zx();
					if left_contrib[d].0.is_empty() {
						continue;
					}
					let d_begin = supernode_ptr[d].zx();
					let d_end = supernode_ptr[d + 1].zx();
					let d_size = d_end - d_begin;
					let d_row_idx = &left_row_idx[lu.l_col_ptr_for_row_idx[d]
						.zx()
						..lu.l_col_ptr_for_row_idx[d + 1].zx()][d_size..];
					let d_col_idx = &lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[d]
						.zx()
						..lu.ut_col_ptr_for_row_idx[d + 1].zx()];
					let d_col_start =
						d_col_idx.partition_point(partition_fn(s_begin));
					if d_col_start < d_col_idx.len()
						&& d_col_idx[d_col_start].zx() < s_end
					{
						let d_col_mid = d_col_start
							+ d_col_idx[d_col_start..]
								.partition_point(partition_fn(s_end));
						let mut d_LU_cols = work_to_mat_mut(
							&mut left_contrib[d].0,
							d_row_idx.len(),
							d_col_idx.len(),
						)
						.subcols_mut(d_col_start, d_col_mid - d_col_start);
						let left_contrib = &mut left_contrib[d];
						let d_active = &mut left_contrib.1[d_col_start..];
						let d_active_count = &mut left_contrib.2;
						let d_active_mat = &mut left_contrib.3;
						for (d_j, j) in
							d_col_idx[d_col_start..d_col_mid].iter().enumerate()
						{
							if d_active[d_j] > I(0) {
								let mut taken_rows = 0usize;
								let j = j.zx();
								let s_j = j - s_begin;
								for (d_i, i) in d_row_idx.iter().enumerate() {
									let i = i.zx();
									let pi = row_perm_inv[i].zx();
									if pi < s_begin {
										continue;
									}
									let s_i = row_global_to_local[i].zx();
									s_L[(s_i, s_j)] -= &d_LU_cols[(d_i, d_j)];
									d_LU_cols[(d_i, d_j)] = zero::<T>();
									taken_rows += d_active_mat
										[(d_i, d_j + d_col_start)]
										as usize;
									d_active_mat[(d_i, d_j + d_col_start)] = 0;
								}
								assert!(d_active[d_j] >= I(taken_rows));
								d_active[d_j] -= I(taken_rows);
								if d_active[d_j] == I(0) {
									assert!(*d_active_count > 0);
									*d_active_count -= 1;
								}
							}
						}
						if *d_active_count == 0 {
							left_contrib.0.clear();
							left_contrib.1 = alloc::vec::Vec::new();
							left_contrib.2 = 0;
							left_contrib.3 = MatU8::new();
						}
					}
				}
			});
			if s_L.nrows() < s_L.ncols() {
				return Err(LuError::SymbolicSingular {
					index: s_begin + s_L.nrows(),
				});
			}
			let transpositions = &mut transpositions[s_begin..s_end];
			crate::linalg::lu::partial_pivoting::factor::lu_in_place_recursion(
				s_L.rb_mut(),
				0,
				s_size,
				transpositions,
				par.reborrow(),
				params,
			);
			for i in 0..s_size {
				if s_L[(i, i)].abs1() == zero::<T::Real>() {
					return Err(LuError::NumericSingular {
						index: s_begin + i,
					});
				}
			}
			for (idx, t) in transpositions.iter().enumerate() {
				let i_t = s_row_idx[idx + t.zx()].zx();
				let kk = row_perm_inv[i_t].zx();
				row_perm.swap(s_begin + idx, kk);
				row_perm_inv
					.swap(row_perm[s_begin + idx].zx(), row_perm[kk].zx());
				s_row_idx.swap(idx, idx + t.zx());
			}
			for (idx, t) in transpositions.iter().enumerate().rev() {
				row_global_to_local
					.swap(s_row_idx[idx].zx(), s_row_idx[idx + t.zx()].zx());
			}
			for i in s_row_idx.iter() {
				let i = i.zx();
				let pi = row_perm_inv[i].zx();

				if pi >= s_end {
					l_compress_rows
						.try_reserve(1)
						.ok()
						.ok_or(FaerError::OutOfMemory)?;
					l_compress_rows[i].push(I(s));
				}
			}
			for (idx, i) in s_row_idx.iter().enumerate() {
				assert!(row_global_to_local[i.zx()] == I(idx));
			}
			let s_col_idx = &mut indices[..n];
			let mut s_col_index_count = 0usize;
			for i in s_begin..s_end {
				let pi = row_perm[i].zx();
				for j in AT.row_idx_of_col(pi) {
					let pj = col_perm_inv[j].zx();
					if pj < s_end {
						continue;
					}
					if marked[pj] < I(2 * s + 2) {
						s_col_idx[s_col_index_count] = I(pj);
						s_col_index_count += 1;
						marked[pj] = I(2 * s + 2);
					}
				}
			}

			for i in s_begin..s_end {
				for d in &l_compress_rows[row_perm[i].zx()] {
					let d = d.zx();
					if supernode_visited[d].zx() < 2 * s + 1 {
						supernode_visited[d] = I(2 * s + 1);

						if !left_contrib[d].0.is_empty() {
							let d_col_idx = &lu.ut_row_idx[lu
								.ut_col_ptr_for_row_idx[d]
								.zx()
								..lu.ut_col_ptr_for_row_idx[d + 1].zx()];
							let d_col_start =
								d_col_idx.partition_point(partition_fn(s_end));
							for j in &d_col_idx[d_col_start..] {
								let j = j.zx();
								if marked[j] < I(2 * s + 2) {
									s_col_idx[s_col_index_count] = I(j);
									s_col_index_count += 1;
									marked[j] = I(2 * s + 2);
								}
							}
						}
					}
				}
			}

			lu.ut_col_ptr_for_row_idx[s + 1] = I_checked(
				lu.ut_col_ptr_for_row_idx[s].zx() + s_col_index_count,
			)?;
			lu.ut_col_ptr_for_val[s + 1] = from_wide_checked(
				to_wide(lu.ut_col_ptr_for_val[s])
					+ (s_col_index_count as u128 * s_size as u128),
			)?;
			resize_vec(
				&mut lu.ut_row_idx,
				lu.ut_col_ptr_for_row_idx[s + 1].zx(),
				false,
				false,
				I(0),
			)?;
			resize_vec::<T>(
				&mut lu.ut_val,
				lu.ut_col_ptr_for_val[s + 1].zx(),
				false,
				false,
				zero::<T>(),
			)?;
			lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[s].zx()
				..lu.ut_col_ptr_for_row_idx[s + 1].zx()]
				.copy_from_slice(&s_col_idx[..s_col_index_count]);
			lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[s].zx()
				..lu.ut_col_ptr_for_row_idx[s + 1].zx()]
				.sort_unstable();
			let s_col_idx = &lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[s].zx()
				..lu.ut_col_ptr_for_row_idx[s + 1].zx()];
			for (idx, j) in s_col_idx.iter().enumerate() {
				let j = j.zx();
				col_global_to_local[j] = I(idx);

				let j_node = index_to_super[j].zx();
				if j_node > s
					&& u_compress_cols[j_node].last().copied() != Some(I(s))
				{
					u_compress_cols
						.try_reserve(1)
						.ok()
						.ok_or(FaerError::OutOfMemory)?;
					u_compress_cols[j_node].push(I(s));
				}
			}
			let s_U = &mut lu.ut_val[lu.ut_col_ptr_for_val[s].zx()
				..lu.ut_col_ptr_for_val[s + 1].zx()];
			let mut s_U = MatMut::from_column_major_slice_mut(
				s_U,
				s_col_index_count,
				s_size,
			)
			.transpose_mut();
			s_U.fill(zero());
			for i in s_begin..s_end {
				let pi = row_perm[i].zx();
				for (j, val) in
					iter::zip(AT.row_idx_of_col(pi), AT.val_of_col(pi))
				{
					let pj = col_perm_inv[j].zx();
					if pj < s_end {
						continue;
					}
					assert!(A_leftover > 0);
					A_leftover -= 1;
					let ix = i - s_begin;
					let iy = col_global_to_local[pj].zx();
					s_U[(ix, iy)] += val;
				}
			}
			noinline(UPanel, || {
				for i in s_begin..s_end {
					for d in &l_compress_rows[row_perm[i].zx()] {
						let d = d.zx();
						if supernode_visited[d].zx() < 2 * s + 2 {
							supernode_visited[d] = I(2 * s + 2);

							let d = d.zx();
							if left_contrib[d].0.is_empty() {
								continue;
							}
							let d_begin = supernode_ptr[d].zx();
							let d_end = supernode_ptr[d + 1].zx();
							let d_size = d_end - d_begin;
							let d_row_idx =
								&left_row_idx[lu.l_col_ptr_for_row_idx[d].zx()
									..lu.l_col_ptr_for_row_idx[d + 1].zx()][d_size..];
							let d_col_idx = &lu.ut_row_idx[lu
								.ut_col_ptr_for_row_idx[d]
								.zx()
								..lu.ut_col_ptr_for_row_idx[d + 1].zx()];

							let d_col_start =
								d_col_idx.partition_point(partition_fn(s_end));
							let d_LU = work_to_mat_mut(
								&mut left_contrib[d].0,
								d_row_idx.len(),
								d_col_idx.len(),
							);
							let mut d_LU = d_LU.get_mut(.., d_col_start..);
							let left_contrib = &mut left_contrib[d];
							let d_active = &mut left_contrib.1[d_col_start..];
							let d_active_count = &mut left_contrib.2;
							let d_active_mat = &mut left_contrib.3;
							for (d_j, j) in
								d_col_idx[d_col_start..].iter().enumerate()
							{
								if d_active[d_j] > I(0) {
									let mut taken_rows = 0usize;
									let j = j.zx();
									let s_j = col_global_to_local[j].zx();
									for (d_i, i) in d_row_idx.iter().enumerate()
									{
										let i = i.zx();
										let pi = row_perm_inv[i].zx();
										if pi >= s_begin && pi < s_end {
											let s_i =
												row_global_to_local[i].zx();
											s_U[(s_i, s_j)] -=
												&d_LU[(d_i, d_j)];
											d_LU[(d_i, d_j)] = zero::<T>();
											taken_rows += d_active_mat
												[(d_i, d_j + d_col_start)]
												as usize;
											d_active_mat
												[(d_i, d_j + d_col_start)] = 0;
										}
									}
									assert!(d_active[d_j] >= I(taken_rows));
									d_active[d_j] -= I(taken_rows);
									if d_active[d_j] == I(0) {
										assert!(*d_active_count > 0);
										*d_active_count -= 1;
									}
								}
							}
							if *d_active_count == 0 {
								left_contrib.0.clear();
								left_contrib.1 = alloc::vec::Vec::new();
								left_contrib.2 = 0;
								left_contrib.3 = MatU8::new();
							}
						}
					}
				}
			});
			linalg::triangular_solve::solve_unit_lower_triangular_in_place(
				s_L.rb().subrows(0, s_size),
				s_U.rb_mut(),
				par.reborrow(),
			);
			if s_row_idx_count > s_size && s_col_index_count > 0 {
				resize_vec::<T>(
					&mut right_contrib[0].0,
					from_wide_checked(
						to_wide(I(s_row_idx_count - s_size))
							* to_wide(I(s_col_index_count)),
					)?
					.zx(),
					false,
					false,
					zero::<T>(),
				)?;
				right_contrib[0]
					.1
					.try_reserve_exact(s_col_index_count)
					.ok()
					.ok_or(FaerError::OutOfMemory)?;
				right_contrib[0]
					.1
					.resize(s_col_index_count, I(s_row_idx_count - s_size));
				right_contrib[0].2 = s_col_index_count;
				right_contrib[0].3 = MatU8::with_dims(
					s_row_idx_count - s_size,
					s_col_index_count,
				)?;
				let mut s_LU = work_to_mat_mut(
					&mut right_contrib[0].0,
					s_row_idx_count - s_size,
					s_col_index_count,
				);
				linalg::matmul::matmul(
					s_LU.rb_mut(),
					Accum::Replace,
					s_L.rb().get(s_size.., ..),
					s_U.rb(),
					one::<T>(),
					par.reborrow(),
				);
				noinline(Front, || {
					for d in &u_compress_cols[s] {
						let d = d.zx();
						if left_contrib[d].0.is_empty() {
							continue;
						}
						let d_begin = supernode_ptr[d].zx();
						let d_end = supernode_ptr[d + 1].zx();
						let d_size = d_end - d_begin;
						let d_row_idx =
							&left_row_idx[lu.l_col_ptr_for_row_idx[d].zx()
								..lu.l_col_ptr_for_row_idx[d + 1].zx()][d_size..];
						let d_col_idx =
							&lu.ut_row_idx[lu.ut_col_ptr_for_row_idx[d].zx()
								..lu.ut_col_ptr_for_row_idx[d + 1].zx()];
						let contributes_to_front = d_row_idx
							.iter()
							.any(|&i| row_perm_inv[i.zx()].zx() >= s_end);
						if contributes_to_front {
							let d_col_start =
								d_col_idx.partition_point(partition_fn(s_end));
							let d_LU = work_to_mat_mut(
								&mut left_contrib[d].0,
								d_row_idx.len(),
								d_col_idx.len(),
							);
							let mut d_LU = d_LU.get_mut(.., d_col_start..);
							let left_contrib = &mut left_contrib[d];
							let d_active = &mut left_contrib.1[d_col_start..];
							let d_active_count = &mut left_contrib.2;
							let d_active_mat = &mut left_contrib.3;
							let mut d_active_row_count = 0usize;
							let mut first_iter = true;
							for (d_j, j) in
								d_col_idx[d_col_start..].iter().enumerate()
							{
								if d_active[d_j] > I(0) {
									if first_iter {
										first_iter = false;
										for (d_i, i) in
											d_row_idx.iter().enumerate()
										{
											let i = i.zx();
											let pi = row_perm_inv[i].zx();
											if (pi < s_end)
												|| (row_global_to_local[i]
													== I(NONE))
											{
												continue;
											}
											d_active_rows[d_active_row_count] =
												I(d_i);
											d_active_row_count += 1;
										}
									}
									let j = j.zx();
									let mut taken_rows = 0usize;
									let s_j = col_global_to_local[j];
									if s_j == I(NONE) {
										continue;
									}
									let s_j = s_j.zx();
									let mut dst = s_LU.rb_mut().col_mut(s_j);
									let mut src = d_LU.rb_mut().col_mut(d_j);
									assert!(dst.row_stride() == 1);
									assert!(src.row_stride() == 1);
									for d_i in
										&d_active_rows[..d_active_row_count]
									{
										let d_i = d_i.zx();
										let i = d_row_idx[d_i].zx();
										let d_active_mat = &mut d_active_mat
											[(d_i, d_j + d_col_start)];
										if *d_active_mat == 0 {
											continue;
										}
										let s_i = row_global_to_local[i].zx()
											- s_size;
										dst[s_i] += &src[d_i];
										src[d_i] = zero::<T>();
										taken_rows += 1;
										*d_active_mat = 0;
									}
									d_active[d_j] -= I(taken_rows);
									if d_active[d_j] == I(0) {
										*d_active_count -= 1;
									}
								}
							}
							if *d_active_count == 0 {
								left_contrib.0.clear();
								left_contrib.1 = alloc::vec::Vec::new();
								left_contrib.2 = 0;
								left_contrib.3 = MatU8::new();
							}
						}
					}
				})
			}
			for i in s_row_idx.iter() {
				row_global_to_local[i.zx()] = I(NONE);
			}
			for j in s_col_idx.iter() {
				col_global_to_local[j.zx()] = I(NONE);
			}
		}
		assert!(A_leftover == 0);
		for idx in
			&mut lu.l_row_idx[..lu.l_col_ptr_for_row_idx[n_supernodes].zx()]
		{
			*idx = row_perm_inv[idx.zx()];
		}
		lu.nrows = m;
		lu.ncols = n;
		lu.nsupernodes = n_supernodes;
		lu.supernode_ptr.clone_from(supernode_ptr);
		Ok(())
	}
}

/// simplicial factorization module
///
/// a supernodal factorization is one that processes the elements of the $LU$
/// factors of the input matrix by single elements, rather than by blocks. this
/// is more efficient if the lu factors are very sparse
pub mod simplicial {
	use super::*;
	use crate::assert;

	pub fn solve_in_place_scratch<I: Index, T: ComplexField>(
		dim: usize,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq {
		let _ = par;
		crate::perm::permute_rows_in_place_scratch::<I, T>(dim, rhs_ncols)
	}

	pub fn solve_transpose_in_place_scratch<I: Index, T: ComplexField>(
		dim: usize,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq {
		solve_in_place_scratch::<I, T>(dim, rhs_ncols, par)
	}

	/// $LU$ factor structure containing the symbolic and numerical
	/// representations
	#[derive(Debug, Clone)]
	pub struct SimplicialLu<I, T> {
		nrows: usize,
		ncols: usize,
		l_col_ptr: alloc::vec::Vec<I>,
		l_row_idx: alloc::vec::Vec<I>,
		l_val: alloc::vec::Vec<T>,
		u_col_ptr: alloc::vec::Vec<I>,
		u_row_idx: alloc::vec::Vec<I>,
		u_val: alloc::vec::Vec<T>,
	}
	impl<I: Index, T> Default for SimplicialLu<I, T> {
		fn default() -> Self {
			Self::new()
		}
	}
	impl<I: Index, T> SimplicialLu<I, T> {
		/// creates a new simplicial $LU$ of a $0 \times 0$ matrix
		#[inline]
		pub fn new() -> Self {
			Self {
				nrows: 0,
				ncols: 0,
				l_col_ptr: alloc::vec::Vec::new(),
				u_col_ptr: alloc::vec::Vec::new(),
				l_row_idx: alloc::vec::Vec::new(),
				u_row_idx: alloc::vec::Vec::new(),
				l_val: alloc::vec::Vec::new(),
				u_val: alloc::vec::Vec::new(),
			}
		}

		/// returns the number of rows of $A$
		#[inline]
		pub fn nrows(&self) -> usize {
			self.nrows
		}

		/// returns the number of columns of $A$
		#[inline]
		pub fn ncols(&self) -> usize {
			self.ncols
		}

		/// returns the $L$ factor of the $LU$ factorization. the row indices
		/// may be unsorted
		#[inline]
		pub fn l_factor_unsorted(&self) -> SparseColMatRef<'_, I, T> {
			SparseColMatRef::<'_, I, T>::new(
				unsafe {
					SymbolicSparseColMatRef::new_unchecked(
						self.nrows(),
						self.ncols(),
						&self.l_col_ptr,
						None,
						&self.l_row_idx,
					)
				},
				&self.l_val,
			)
		}

		/// returns the $U$ factor of the $LU$ factorization. the row indices
		/// may be unsorted
		#[inline]
		pub fn u_factor_unsorted(&self) -> SparseColMatRef<'_, I, T> {
			SparseColMatRef::<'_, I, T>::new(
				unsafe {
					SymbolicSparseColMatRef::new_unchecked(
						self.ncols(),
						self.ncols(),
						&self.u_col_ptr,
						None,
						&self.u_row_idx,
					)
				},
				&self.u_val,
			)
		}

		/// solves the equation $A x = \text{rhs}$ and stores the result in
		/// `rhs`, implicitly conjugating $A$ if needed
		///
		/// # panics
		/// - panics if `self.nrows() != self.ncols()`
		/// - panics if `rhs.nrows() != self.nrows()`
		#[track_caller]
		pub fn solve_in_place_with_conj(
			&self,
			row_perm: PermRef<'_, I>,
			col_perm: PermRef<'_, I>,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			assert!(self.nrows() == self.ncols());
			assert!(self.nrows() == rhs.nrows());
			let mut X = rhs;
			let l = self.l_factor_unsorted();
			let u = self.u_factor_unsorted();
			crate::perm::permute_rows_in_place(X.rb_mut(), row_perm, stack);
			linalg_sp::triangular_solve::solve_unit_lower_triangular_in_place(
				l,
				conj_lhs,
				X.rb_mut(),
				par.reborrow(),
			);
			linalg_sp::triangular_solve::solve_upper_triangular_in_place(
				u,
				conj_lhs,
				X.rb_mut(),
				par,
			);
			crate::perm::permute_rows_in_place(
				X.rb_mut(),
				col_perm.inverse(),
				stack,
			);
		}

		/// solves the equation $A^\top x = \text{rhs}$ and stores the result in
		/// `rhs`, implicitly conjugating $A$ if needed
		///
		/// # panics
		/// - panics if `self.nrows() != self.ncols()`
		/// - panics if `rhs.nrows() != self.nrows()`
		#[track_caller]
		pub fn solve_transpose_in_place_with_conj(
			&self,
			row_perm: PermRef<'_, I>,
			col_perm: PermRef<'_, I>,
			conj_lhs: Conj,
			rhs: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) where
			T: ComplexField,
		{
			assert!(all(
				self.nrows() == self.ncols(),
				self.nrows() == rhs.nrows()
			));
			let mut X = rhs;
			let l = self.l_factor_unsorted();
			let u = self.u_factor_unsorted();
			crate::perm::permute_rows_in_place(X.rb_mut(), col_perm, stack);
			linalg_sp::triangular_solve::solve_upper_triangular_transpose_in_place(u, conj_lhs, X.rb_mut(), par.reborrow());
			linalg_sp::triangular_solve::solve_unit_lower_triangular_transpose_in_place(l, conj_lhs, X.rb_mut(), par);
			crate::perm::permute_rows_in_place(
				X.rb_mut(),
				row_perm.inverse(),
				stack,
			);
		}
	}
	#[allow(clippy::needless_range_loop)] // index loop kept as written: the body indexes parallel buffers and strided views
	fn depth_first_search<I: Index>(
		marked: &mut [I],
		mark: I,
		xi: &mut [I],
		l: SymbolicSparseColMatRef<'_, I>,
		row_perm_inv: &[I],
		b: usize,
		stack: &mut [I],
	) -> usize {
		let I = I::truncate;
		let mut tail_start = xi.len();
		let mut head_len = 1usize;
		xi[0] = I(b);
		let li = l.row_idx();
		'dfs_loop: while head_len > 0 {
			let b = xi[head_len - 1].zx().zx();
			let pb = row_perm_inv[b].zx();
			let range = if pb < l.ncols() {
				l.col_range(pb)
			} else {
				0..0
			};
			if marked[b] < mark {
				marked[b] = mark;
				stack[head_len - 1] = I(range.start);
			}
			let start = stack[head_len - 1].zx();
			let end = range.end;
			for ptr in start..end {
				let i = li[ptr].zx();
				if marked[i] == mark {
					continue;
				}
				stack[head_len - 1] = I(ptr);
				xi[head_len] = I(i);
				head_len += 1;
				continue 'dfs_loop;
			}
			head_len -= 1;
			tail_start -= 1;
			xi[tail_start] = I(b);
		}
		tail_start
	}
	fn reach<I: Index>(
		marked: &mut [I],
		mark: I,
		xi: &mut [I],
		l: SymbolicSparseColMatRef<'_, I>,
		row_perm_inv: &[I],
		bi: &[I],
		stack: &mut [I],
	) -> usize {
		let n = l.nrows();
		let mut tail_start = n;
		for b in bi {
			let b = b.zx();
			if marked[b] < mark {
				tail_start = depth_first_search(
					marked,
					mark,
					&mut xi[..tail_start],
					l,
					row_perm_inv,
					b,
					stack,
				);
			}
		}
		tail_start
	}
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	fn l_incomplete_solve_sparse<I: Index, T: ComplexField>(
		marked: &mut [I],
		mark: I,
		xi: &mut [I],
		x: &mut [T],
		l: SparseColMatRef<'_, I, T>,
		row_perm_inv: &[I],
		bi: &[I],
		bx: &[T],
		stack: &mut [I],
	) -> usize {
		let tail_start =
			reach(marked, mark, xi, l.symbolic(), row_perm_inv, bi, stack);
		let xi = &xi[tail_start..];
		for (i, b) in iter::zip(bi, bx) {
			let i = i.zx();
			x[i] += b;
		}
		for i in xi {
			let i = i.zx();
			let pi = row_perm_inv[i].zx();
			if pi >= l.ncols() {
				continue;
			}
			let li = l.row_idx_of_col_raw(pi);
			let lx = l.val_of_col(pi);
			let len = li.len();
			let xi = &x[i].copy();
			for (li, lx) in iter::zip(&li[1..], &lx[1..len]) {
				let li = li.zx();
				x[li] -= lx * xi;
			}
		}
		tail_start
	}
	/// computes the layout of the workspace required to perform a numeric $LU$
	/// factorization
	pub fn factorize_simplicial_numeric_lu_scratch<
		I: Index,
		T: ComplexField,
	>(
		nrows: usize,
		ncols: usize,
	) -> StackReq {
		let idx = StackReq::new::<I>(nrows);
		let val = temp_mat_scratch::<T>(nrows, 1);
		let _ = ncols;
		StackReq::all_of(&[val, idx, idx, idx])
	}
	/// computes the numeric values of the $LU$ factors of the matrix $A$ as
	/// well as the row pivoting permutation, and stores them in `lu` and
	/// `row_perm`/`row_perm_inv`
	pub fn factorize_simplicial_numeric_lu<I: Index, T: ComplexField>(
		row_perm: &mut [I],
		row_perm_inv: &mut [I],
		lu: &mut SimplicialLu<I, T>,
		A: SparseColMatRef<'_, I, T>,
		col_perm: PermRef<'_, I>,
		stack: &mut MemStack,
	) -> Result<(), LuError> {
		let I = I::truncate;
		assert!(all(
			A.nrows() == row_perm.len(),
			A.nrows() == row_perm_inv.len(),
			A.ncols() == col_perm.len(),
			A.nrows() == A.ncols()
		));
		lu.nrows = 0;
		lu.ncols = 0;
		let m = A.nrows();
		let n = A.ncols();
		resize_vec(&mut lu.l_col_ptr, n + 1, true, false, I(0))?;
		resize_vec(&mut lu.u_col_ptr, n + 1, true, false, I(0))?;
		let (mut x, stack) = temp_mat_zeroed::<T, _, _>(m, 1, stack);
		let x = x
			.as_mat_mut()
			.col_mut(0)
			.try_as_col_major_mut()
			.unwrap()
			.as_slice_mut();
		let (marked, stack) = unsafe { stack.make_raw::<I>(m) };
		let (xj, stack) = unsafe { stack.make_raw::<I>(m) };
		let (stack, _) = unsafe { stack.make_raw::<I>(m) };
		marked.fill(I(0));
		row_perm_inv.fill(I(n));
		let mut l_pos = 0usize;
		let mut u_pos = 0usize;
		lu.l_col_ptr[0] = I(0);
		lu.u_col_ptr[0] = I(0);
		for j in 0..n {
			let l = SparseColMatRef::<'_, I, T>::new(
				unsafe {
					SymbolicSparseColMatRef::new_unchecked(
						m,
						j,
						&lu.l_col_ptr[..j + 1],
						None,
						&lu.l_row_idx,
					)
				},
				&lu.l_val,
			);
			let pj = col_perm.arrays().0[j].zx();
			let tail_start = l_incomplete_solve_sparse(
				marked,
				I(j + 1),
				xj,
				x,
				l,
				row_perm_inv,
				A.row_idx_of_col_raw(pj),
				A.val_of_col(pj),
				stack,
			);
			let xj = &xj[tail_start..];
			resize_vec::<T>(
				&mut lu.l_val,
				l_pos + xj.len() + 1,
				false,
				false,
				zero::<T>(),
			)?;
			resize_vec(
				&mut lu.l_row_idx,
				l_pos + xj.len() + 1,
				false,
				false,
				I(0),
			)?;
			resize_vec::<T>(
				&mut lu.u_val,
				u_pos + xj.len() + 1,
				false,
				false,
				zero::<T>(),
			)?;
			resize_vec(
				&mut lu.u_row_idx,
				u_pos + xj.len() + 1,
				false,
				false,
				I(0),
			)?;
			let l_val = &mut *lu.l_val;
			let u_val = &mut *lu.u_val;
			let mut pivot_idx = n;
			let mut pivot_val = -one::<T::Real>();
			for i in xj {
				let i = i.zx();
				let xi = x[i].copy();
				if row_perm_inv[i] == I(n) {
					let val = xi.abs();
					if matches!(
						val.partial_cmp(&pivot_val),
						None | Some(core::cmp::Ordering::Greater)
					) {
						pivot_idx = i;
						pivot_val = val;
					}
				} else {
					lu.u_row_idx[u_pos] = row_perm_inv[i];
					u_val[u_pos] = xi;
					u_pos += 1;
				}
			}
			if pivot_idx == n {
				return Err(LuError::SymbolicSingular { index: j });
			}
			let x_piv = x[pivot_idx].copy();
			// the pivot itself, not `pivot_val`: a complex modulus can
			// underflow to zero for a nonzero subnormal entry
			if x_piv.abs1() == zero::<T::Real>() {
				return Err(LuError::NumericSingular { index: j });
			}
			let x_piv_inv = &x_piv.recip();
			row_perm_inv[pivot_idx] = I(j);
			lu.u_row_idx[u_pos] = I(j);
			u_val[u_pos] = x_piv;
			u_pos += 1;
			lu.u_col_ptr[j + 1] = I(u_pos);
			lu.l_row_idx[l_pos] = I(pivot_idx);
			l_val[l_pos] = one::<T>();
			l_pos += 1;
			for i in xj {
				let i = i.zx();
				let xi = x[i].copy();
				if row_perm_inv[i] == I(n) {
					lu.l_row_idx[l_pos] = I(i);
					l_val[l_pos] = xi * x_piv_inv;
					l_pos += 1;
				}
				x[i] = zero::<T>();
			}
			lu.l_col_ptr[j + 1] = I(l_pos);
		}
		for i in &mut lu.l_row_idx[..l_pos] {
			*i = row_perm_inv[(*i).zx()];
		}
		for (idx, p) in row_perm_inv.iter().enumerate() {
			row_perm[p.zx()] = I(idx);
		}
		lu.nrows = m;
		lu.ncols = n;
		Ok(())
	}
}
/// tuning parameters for the $LU$ symbolic factorization
#[derive(Copy, Clone, Debug, Default)]
pub struct LuSymbolicParams<'a> {
	/// parameters for the fill reducing column permutation
	pub colamd_params: colamd::Control,
	/// threshold for selecting the supernodal factorization
	pub supernodal_flop_ratio_threshold: SupernodalThreshold,
	/// supernodal factorization parameters
	pub supernodal_params: SymbolicSupernodalParams<'a>,
}
/// the inner factorization used for the symbolic $LU$, either simplicial or
/// symbolic
#[derive(Debug, Clone)]
pub enum SymbolicLuRaw<I: Index> {
	/// simplicial structure
	Simplicial {
		/// number of rows of $A$
		nrows: usize,
		/// number of columns of $A$
		ncols: usize,
	},
	/// supernodal structure
	Supernodal(supernodal::SymbolicSupernodalLu<I>),
}
/// the symbolic structure of a sparse $LU$ decomposition
#[derive(Debug, Clone)]
pub struct SymbolicLu<I: Index> {
	raw: SymbolicLuRaw<I>,
	col_perm_fwd: alloc::vec::Vec<I>,
	col_perm_inv: alloc::vec::Vec<I>,
	A_nnz: usize,
}
#[derive(Debug, Clone)]
enum NumericLuRaw<I: Index, T> {
	None,
	Supernodal(supernodal::SupernodalLu<I, T>),
	Simplicial(simplicial::SimplicialLu<I, T>),
}
/// structure that contains the numerical values and row pivoting permutation of
/// the lu decomposition
#[derive(Debug, Clone)]
pub struct NumericLu<I: Index, T> {
	raw: NumericLuRaw<I, T>,
	row_perm_fwd: alloc::vec::Vec<I>,
	row_perm_inv: alloc::vec::Vec<I>,
}
impl<I: Index, T> Default for NumericLu<I, T> {
	fn default() -> Self {
		Self::new()
	}
}
impl<I: Index, T> NumericLu<I, T> {
	/// creates a new $LU$ of a $0\times 0$ matrix
	#[inline]
	pub fn new() -> Self {
		Self {
			raw: NumericLuRaw::None,
			row_perm_fwd: alloc::vec::Vec::new(),
			row_perm_inv: alloc::vec::Vec::new(),
		}
	}
}
/// sparse $LU$ factorization wrapper
#[derive(Debug)]
pub struct LuRef<'a, I: Index, T> {
	symbolic: &'a SymbolicLu<I>,
	numeric: &'a NumericLu<I, T>,
}
impl<I: Index, T> Copy for LuRef<'_, I, T> {}
impl<I: Index, T> Clone for LuRef<'_, I, T> {
	fn clone(&self) -> Self {
		*self
	}
}
impl<'a, I: Index, T> LuRef<'a, I, T> {
	/// creates $LU$ factors from their components
	///
	/// # Safety
	/// the numeric part must be the output of
	/// [`SymbolicLu::factorize_numeric_lu`], called with a matrix having the
	/// same symbolic structure as the one used to create `symbolic`
	#[inline]
	pub fn new_unchecked(
		symbolic: &'a SymbolicLu<I>,
		numeric: &'a NumericLu<I, T>,
	) -> Self {
		match (&symbolic.raw, &numeric.raw) {
			(SymbolicLuRaw::Simplicial { .. }, NumericLuRaw::Simplicial(_)) => {
			},
			(SymbolicLuRaw::Supernodal { .. }, NumericLuRaw::Supernodal(_)) => {
			},
			_ => panic!("incompatible symbolic and numeric variants"),
		}
		Self { symbolic, numeric }
	}

	/// Materializes owned CSC factors satisfying `L * U = A[p, q]`.
	/// `p` and `q` are the forward row and column permutations.
	///
	/// # Errors
	/// Returns an allocation or index capacity error if output construction fails.
	///
	/// # Examples
	/// ```
	/// use colmat::{Par, sparse::{SparseColMat, Triplet}};
	/// let a = SparseColMat::<usize, f64>::try_new_from_triplets(
	///     1, 1, &[Triplet { row: 0, col: 0, val: 2.0 }])?;
	/// let owner = a.sp_lu(Par::Seq)?;
	/// let view = owner.as_ref();
	/// let (l, u) = view.factors()?;
	/// assert_eq!((&l.to_dense() * &u.to_dense())[(0, 0)], 2.0);
	/// # Ok::<(), Box<dyn std::error::Error>>(())
	/// ```
	#[allow(clippy::type_complexity)] // the returned factor pair is spelled out to match the upstream signature
	pub fn factors(
		self,
	) -> Result<
		(SparseColMat<I, T>, SparseColMat<I, T>),
		crate::sparse::CreationError,
	>
	where
		T: ComplexField,
	{
		match &self.numeric.raw {
			NumericLuRaw::Supernodal(f) => f.factors(),
			NumericLuRaw::Simplicial(f) => {
				fn owned<I: Index, T: ComplexField>(
					a: SparseColMatRef<'_, I, T>,
				) -> Result<SparseColMat<I, T>, crate::sparse::CreationError>
				{
					let mut entries = alloc::vec::Vec::new();
					entries
						.try_reserve(a.compute_nnz())
						.map_err(FaerError::from)?;
					entries.extend(a.triplet_iter().map(|e| Triplet {
						row: I::truncate(e.row),
						col: I::truncate(e.col),
						val: copy(e.val),
					}));
					SparseColMat::try_new_from_triplets(
						a.nrows(),
						a.ncols(),
						&entries,
					)
				}
				Ok((
					owned(f.l_factor_unsorted())?,
					owned(f.u_factor_unsorted())?,
				))
			},
			NumericLuRaw::None => unreachable!(),
		}
	}

	/// returns the symbolic structure of the $LU$ factorization
	#[inline]
	pub fn symbolic(self) -> &'a SymbolicLu<I> {
		self.symbolic
	}

	/// returns the row pivoting permutation
	#[inline]
	pub fn row_perm(self) -> PermRef<'a, I> {
		unsafe {
			PermRef::new_unchecked(
				&self.numeric.row_perm_fwd,
				&self.numeric.row_perm_inv,
				self.symbolic.nrows(),
			)
		}
	}

	/// returns the fill reducing column permutation
	#[inline]
	pub fn col_perm(self) -> PermRef<'a, I> {
		self.symbolic.col_perm()
	}

	/// solves the equation $A x = \text{rhs}$ and stores the result in `rhs`,
	/// implicitly conjugating $A$ if needed
	///
	/// # panics
	/// - panics if `self.nrows() != self.ncols()`
	/// - panics if `rhs.nrows() != self.nrows()`
	#[track_caller]
	pub fn solve_in_place_with_conj(
		self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par,
		stack: &mut MemStack,
	) where
		T: ComplexField,
	{
		match (&self.symbolic.raw, &self.numeric.raw) {
			(
				SymbolicLuRaw::Simplicial { .. },
				NumericLuRaw::Simplicial(numeric),
			) => numeric.solve_in_place_with_conj(
				self.row_perm(),
				self.col_perm(),
				conj,
				rhs,
				par,
				stack,
			),
			(
				SymbolicLuRaw::Supernodal(_),
				NumericLuRaw::Supernodal(numeric),
			) => numeric.solve_in_place_with_conj(
				self.row_perm(),
				self.col_perm(),
				conj,
				rhs,
				par,
				stack,
			),
			_ => unreachable!(),
		}
	}

	/// solves the equation $A^\top x = \text{rhs}$ and stores the result in
	/// `rhs`, implicitly conjugating $A$ if needed
	///
	/// # panics
	/// - panics if `self.nrows() != self.ncols()`
	/// - panics if `rhs.nrows() != self.nrows()`
	#[track_caller]
	pub fn solve_transpose_in_place_with_conj(
		self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par,
		stack: &mut MemStack,
	) where
		T: ComplexField,
	{
		match (&self.symbolic.raw, &self.numeric.raw) {
			(
				SymbolicLuRaw::Simplicial { .. },
				NumericLuRaw::Simplicial(numeric),
			) => numeric.solve_transpose_in_place_with_conj(
				self.row_perm(),
				self.col_perm(),
				conj,
				rhs,
				par,
				stack,
			),
			(
				SymbolicLuRaw::Supernodal(_),
				NumericLuRaw::Supernodal(numeric),
			) => numeric.solve_transpose_in_place_with_conj(
				self.row_perm(),
				self.col_perm(),
				conj,
				rhs,
				par,
				stack,
			),
			_ => unreachable!(),
		}
	}
}
impl<'a, I: Index, T: ComplexField> LuRef<'a, I, T> {
	/// estimates the reciprocal condition number of $A$ in the 1-norm,
	/// $1 / (\|A\|_1 \, \|A^{-1}\|_1)$, from these factors
	///
	/// `A` must be the matrix that was factorized: only its values are read, to
	/// compute $\|A\|_1$ (the largest column sum of moduli). $\|A^{-1}\|_1$ is
	/// estimated from the factors with Hager's method as refined by Higham
	/// (LAPACK's `?lacn2`, the estimator behind `?gecon`), so the result is the
	/// sparse counterpart of `?gecon(norm = '1')`.
	///
	/// # interpretation
	/// - the value lies in $[0, 1]$: $1$ for a scaled identity, close to $0$
	///   for a matrix that is numerically singular. A successful factorization
	///   only proves that no pivot was exactly zero; whether a small value
	///   means "singular" is the caller's decision, for example a comparison
	///   with `n * eps`.
	/// - the estimate of $\|A^{-1}\|_1$ is a lower bound in exact arithmetic
	///   (and is exact for many small matrices), so the returned value is at
	///   least the true reciprocal condition number, rarely by more than a
	///   factor of about 3.
	/// - it is invariant, up to rounding, under scaling $A$ by a nonzero scalar.
	/// - it returns $1$ for an empty matrix, $0$ if $\|A\|_1 = 0$ or if the
	///   estimate of $\|A^{-1}\|_1$ overflows, and NaN if either norm is NaN.
	///
	/// # cost
	/// one pass over the values of `A`, and between 4 and 11 solves with a
	/// single right-hand side (with $A$ and $A^H$; one solve for $n = 1$),
	/// typically 4 to 6. it allocates nothing; see
	/// [`SymbolicLu::rcond_estimate_scratch`].
	///
	/// # limitations
	/// an estimate, not a bound: specially constructed matrices can make it
	/// overestimate the reciprocal condition number by a large factor. it does
	/// not reject anything; [`LuError::NumericSingular`] still reports only an
	/// exactly zero pivot.
	///
	/// # panics
	/// - panics if `A` does not have the dimensions of the factorized matrix
	#[track_caller]
	pub fn rcond_estimate(
		self,
		A: SparseColMatRef<'_, I, T>,
		par: Par,
		stack: &mut MemStack,
	) -> T::Real {
		let n = self.symbolic.nrows();
		assert!(all(A.nrows() == n, A.ncols() == n));
		if n == 0 {
			return one::<T::Real>();
		}
		let mut A_norm = zero::<T::Real>();
		for j in 0..n {
			let mut sum = zero::<T::Real>();
			for v in A.val_of_col(j) {
				sum += abs(v);
			}
			if is_nan(&sum) {
				return sum;
			}
			if sum > A_norm {
				A_norm = sum;
			}
		}
		if A_norm == zero::<T::Real>() {
			return zero::<T::Real>();
		}
		let A_inv_norm = self.inv_norm_1_estimate(par, stack);
		if is_nan(&A_inv_norm) {
			return A_inv_norm;
		}
		if A_inv_norm == zero::<T::Real>() {
			// only reachable through an underflowing solve, the factors are
			// nonsingular
			return one::<T::Real>();
		}
		// `?gecon`'s order: `(1 / ainvnm) / anorm`
		let rcond = recip(&A_inv_norm) / A_norm;
		if rcond > one::<T::Real>() {
			// rounding of a perfectly conditioned matrix
			one::<T::Real>()
		} else {
			rcond
		}
	}

	/// Hager-Higham estimate of $\|A^{-1}\|_1$ (LAPACK `?lacn2`, the complex
	/// variant: the moduli, not the signs, decide convergence)
	fn inv_norm_1_estimate(
		self,
		mut par: Par,
		stack: &mut MemStack,
	) -> T::Real {
		const ITMAX: usize = 5;
		let n = self.symbolic.nrows();
		let (mut x, stack) = temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let mut x = x.as_mat_mut();
		let norm_1 = |x: MatRef<'_, T>| {
			let mut s = zero::<T::Real>();
			for i in 0..n {
				s += abs(&x[(i, 0)]);
			}
			s
		};
		// the index of the first largest modulus; a NaN entry wins
		let argmax = |x: MatRef<'_, T>| {
			let mut j = 0;
			let mut best = abs(&x[(0, 0)]);
			for i in 1..n {
				let v = abs(&x[(i, 0)]);
				if v > best || (is_nan(&v) && !is_nan(&best)) {
					j = i;
					best = v;
				}
			}
			j
		};
		// $\xi_i = x_i / |x_i|$, $1$ where $x_i = 0$
		let sign = |mut x: MatMut<'_, T>| {
			for i in 0..n {
				let a = abs(&x[(i, 0)]);
				x[(i, 0)] = if a == zero::<T::Real>() {
					one::<T>()
				} else {
					mul_real(&x[(i, 0)], &recip(&a))
				};
			}
		};
		x.fill(from_real::<T>(&recip(&from_f64::<T::Real>(n as f64))));
		self.solve_in_place_with_conj(
			Conj::No,
			x.rb_mut(),
			par.reborrow(),
			stack,
		);
		if n == 1 {
			return abs(&x[(0, 0)]);
		}
		let mut est = norm_1(x.rb());
		if is_nan(&est) || est == infinity::<T::Real>() {
			return est;
		}
		sign(x.rb_mut());
		self.solve_transpose_in_place_with_conj(
			Conj::Yes,
			x.rb_mut(),
			par.reborrow(),
			stack,
		);
		let mut j = argmax(x.rb());
		let mut iter = 2;
		loop {
			x.fill(zero::<T>());
			x[(j, 0)] = one::<T>();
			self.solve_in_place_with_conj(
				Conj::No,
				x.rb_mut(),
				par.reborrow(),
				stack,
			);
			let est_old = est.clone();
			est = norm_1(x.rb());
			if is_nan(&est) {
				return est;
			}
			if est <= est_old {
				// no growth: keep the earlier estimate
				est = est_old;
				break;
			}
			sign(x.rb_mut());
			self.solve_transpose_in_place_with_conj(
				Conj::Yes,
				x.rb_mut(),
				par.reborrow(),
				stack,
			);
			let j_last = j;
			j = argmax(x.rb());
			if abs(&x[(j_last, 0)]) != abs(&x[(j, 0)]) && iter < ITMAX {
				iter += 1;
			} else {
				break;
			}
		}
		// the alternating-sign test vector catches the cases the power
		// iteration misses: $x_i = (-1)^i (1 + i / (n - 1))$
		let n_1 = from_f64::<T::Real>((n - 1) as f64);
		for i in 0..n {
			let v =
				one::<T::Real>() + from_f64::<T::Real>(i as f64) / n_1.clone();
			x[(i, 0)] = from_real::<T>(&if i % 2 == 0 { v } else { -v });
		}
		self.solve_in_place_with_conj(
			Conj::No,
			x.rb_mut(),
			par.reborrow(),
			stack,
		);
		let alt = from_f64::<T::Real>(2.0) * norm_1(x.rb())
			/ from_f64::<T::Real>((3 * n) as f64);
		if alt > est {
			est = alt;
		}
		est
	}
}
impl<I: Index> SymbolicLu<I> {
	/// returns the number of rows of $A$
	#[inline]
	pub fn nrows(&self) -> usize {
		match &self.raw {
			SymbolicLuRaw::Simplicial { nrows, .. } => *nrows,
			SymbolicLuRaw::Supernodal(this) => this.nrows,
		}
	}

	/// returns the number of columns of $A$
	#[inline]
	pub fn ncols(&self) -> usize {
		match &self.raw {
			SymbolicLuRaw::Simplicial { ncols, .. } => *ncols,
			SymbolicLuRaw::Supernodal(this) => this.ncols,
		}
	}

	/// returns the fill-reducing column permutation that was computed during
	/// symbolic analysis
	#[inline]
	pub fn col_perm(&self) -> PermRef<'_, I> {
		unsafe {
			PermRef::new_unchecked(
				&self.col_perm_fwd,
				&self.col_perm_inv,
				self.ncols(),
			)
		}
	}

	/// computes the layout of the workspace required to compute the numerical
	/// $LU$ factorization
	pub fn factorize_numeric_lu_scratch<T>(
		&self,
		par: ParShape,
		params: Spec<PartialPivLuParams, T>,
	) -> StackReq
	where
		T: ComplexField,
	{
		match &self.raw {
			SymbolicLuRaw::Simplicial { nrows, ncols } => {
				simplicial::factorize_simplicial_numeric_lu_scratch::<I, T>(
					*nrows, *ncols,
				)
			},
			SymbolicLuRaw::Supernodal(symbolic) => {
				let _ = par;
				let m = symbolic.nrows;
				let A_nnz = self.A_nnz;
				let AT_scratch = StackReq::all_of(&[
					temp_mat_scratch::<T>(A_nnz, 1),
					StackReq::new::<I>(m + 1),
					StackReq::new::<I>(A_nnz),
				]);
				StackReq::and(
					AT_scratch,
					supernodal::factorize_supernodal_numeric_lu_scratch::<I, T>(
						symbolic, params,
					),
				)
			},
		}
	}

	/// computes the layout of the workspace required to solve the equation $A x
	/// = b$
	pub fn solve_in_place_scratch<T>(
		&self,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq
	where
		T: ComplexField,
	{
		match &self.raw {
			SymbolicLuRaw::Simplicial { nrows, .. } => {
				simplicial::solve_in_place_scratch::<I, T>(
					*nrows, rhs_ncols, par,
				)
			},
			SymbolicLuRaw::Supernodal(this) => {
				supernodal::solve_in_place_scratch::<I, T>(
					this.nrows, rhs_ncols, par,
				)
			},
		}
	}

	/// computes the layout of the workspace required to solve the equation
	/// $A^\top x = b$
	pub fn solve_transpose_in_place_scratch<T>(
		&self,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq
	where
		T: ComplexField,
	{
		self.solve_in_place_scratch::<T>(rhs_ncols, par)
	}

	/// computes the layout of the workspace required by
	/// [`LuRef::rcond_estimate`]: one column of $n$ values and the scratch of
	/// a single right-hand side solve
	pub fn rcond_estimate_scratch<T>(&self, par: ParShape) -> StackReq
	where
		T: ComplexField,
	{
		StackReq::and(
			temp_mat_scratch::<T>(self.nrows(), 1),
			StackReq::or(
				self.solve_in_place_scratch::<T>(1, par),
				self.solve_transpose_in_place_scratch::<T>(1, par),
			),
		)
	}

	/// computes a numerical $LU$ factorization of $A$
	#[track_caller]
	pub fn factorize_numeric_lu<'out, T: ComplexField>(
		&'out self,
		numeric: &'out mut NumericLu<I, T>,
		A: SparseColMatRef<'_, I, T>,
		par: Par,
		stack: &mut MemStack,
		params: Spec<PartialPivLuParams, T>,
	) -> Result<LuRef<'out, I, T>, LuError> {
		if matches!(self.raw, SymbolicLuRaw::Simplicial { .. })
			&& !matches!(numeric.raw, NumericLuRaw::Simplicial(_))
		{
			numeric.raw =
				NumericLuRaw::Simplicial(simplicial::SimplicialLu::new());
		}
		if matches!(self.raw, SymbolicLuRaw::Supernodal(_))
			&& !matches!(numeric.raw, NumericLuRaw::Supernodal(_))
		{
			numeric.raw =
				NumericLuRaw::Supernodal(supernodal::SupernodalLu::new());
		}
		let nrows = self.nrows();
		numeric
			.row_perm_fwd
			.try_reserve_exact(nrows.saturating_sub(numeric.row_perm_fwd.len()))
			.ok()
			.ok_or(FaerError::OutOfMemory)?;
		numeric
			.row_perm_inv
			.try_reserve_exact(nrows.saturating_sub(numeric.row_perm_inv.len()))
			.ok()
			.ok_or(FaerError::OutOfMemory)?;
		numeric.row_perm_fwd.resize(nrows, I::truncate(0));
		numeric.row_perm_inv.resize(nrows, I::truncate(0));
		match (&self.raw, &mut numeric.raw) {
			(
				SymbolicLuRaw::Simplicial { nrows, ncols },
				NumericLuRaw::Simplicial(lu),
			) => {
				assert!(all(A.nrows() == *nrows, A.ncols() == *ncols));
				simplicial::factorize_simplicial_numeric_lu(
					&mut numeric.row_perm_fwd,
					&mut numeric.row_perm_inv,
					lu,
					A,
					self.col_perm(),
					stack,
				)?;
			},
			(
				SymbolicLuRaw::Supernodal(symbolic),
				NumericLuRaw::Supernodal(lu),
			) => {
				let m = symbolic.nrows;
				let (new_col_ptr, stack) =
					unsafe { stack.make_raw::<I>(m + 1) };
				let (new_row_idx, stack) =
					unsafe { stack.make_raw::<I>(self.A_nnz) };
				let (mut new_values, stack) =
					unsafe { temp_mat_uninit::<T, _, _>(self.A_nnz, 1, stack) };
				let new_values = new_values
					.as_mat_mut()
					.col_mut(0)
					.try_as_col_major_mut()
					.unwrap()
					.as_slice_mut();
				let AT = utils::transpose(
					new_values,
					new_col_ptr,
					new_row_idx,
					A,
					stack,
				)
				.into_const();
				supernodal::factorize_supernodal_numeric_lu(
					&mut numeric.row_perm_fwd,
					&mut numeric.row_perm_inv,
					lu,
					A,
					AT,
					self.col_perm(),
					symbolic,
					par,
					stack,
					params,
				)?;
			},
			_ => unreachable!(),
		}
		Ok(LuRef::new_unchecked(self, numeric))
	}
}
/// computes the symbolic $LU$ factorization of the matrix $A$, or returns an
/// error if the operation could not be completed
#[track_caller]
pub fn factorize_symbolic_lu<I: Index>(
	A: SymbolicSparseColMatRef<'_, I>,
	params: LuSymbolicParams<'_>,
) -> Result<SymbolicLu<I>, FaerError> {
	factorize_symbolic_lu_with_column_ordering(A, params, None)
}
/// Computes symbolic LU with an optional explicit forward column permutation.
/// `None` selects COLAMD. The supplied permutation is copied into the symbolic owner.
///
/// # Errors
/// Returns allocation or index overflow errors from symbolic analysis.
///
/// # Panics
/// Panics when the permutation length differs from the number of columns, or
/// the matrix shape is unsupported by this factorization.
/// # Examples
/// ```
/// use colmat::{perm::Perm, sparse::{SparseColMat, Triplet}};
/// use colmat::sparse::linalg::lu::{factorize_symbolic_lu_with_column_ordering, LuSymbolicParams};
/// let a = SparseColMat::<usize, f64>::try_new_from_triplets(2, 2, &[
///     Triplet { row: 0, col: 0, val: 2.0 }, Triplet { row: 1, col: 1, val: 3.0 }])?;
/// let p = Perm::new_checked(vec![1,0].into_boxed_slice(), vec![1,0].into_boxed_slice(), 2);
/// let s = factorize_symbolic_lu_with_column_ordering(a.symbolic(), LuSymbolicParams::default(), Some(p.as_ref()))?;
/// assert_eq!(s.col_perm().arrays().0, &[1,0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn factorize_symbolic_lu_with_column_ordering<I: Index>(
	A: SymbolicSparseColMatRef<'_, I>,
	params: LuSymbolicParams<'_>,
	column_ordering: Option<PermRef<'_, I>>,
) -> Result<SymbolicLu<I>, FaerError> {
	assert!(A.nrows() == A.ncols());
	let m = A.nrows();
	let n = A.ncols();
	if let Some(p) = column_ordering {
		assert!(p.len() == n);
	}
	let A_nnz = A.compute_nnz();
	with_dim!(M, m);
	with_dim!(N, n);
	let A = A.as_shape(M, N);
	let req = {
		let n_scratch = StackReq::new::<I>(n);
		let m_scratch = StackReq::new::<I>(m);
		let AT_scratch =
			StackReq::and(StackReq::new::<I>(m + 1), StackReq::new::<I>(A_nnz));
		let analysis = StackReq::all_of(&[
			n_scratch,
			n_scratch,
			n_scratch,
			n_scratch,
			AT_scratch,
			StackReq::any_of(&[
				StackReq::and(n_scratch, m_scratch),
				StackReq::all_of(&[n_scratch; 3]),
				StackReq::all_of(&[
					n_scratch, n_scratch, n_scratch, n_scratch, n_scratch,
					m_scratch,
				]),
				supernodal::factorize_supernodal_symbolic_lu_scratch::<I>(m, n),
			]),
		]);
		// COLAMD only runs in the ordering-less branch, so its workspace is
		// not needed when the caller brings the ordering.
		if column_ordering.is_none() {
			StackReq::or(
				linalg_sp::colamd::order_scratch::<I>(m, n, A_nnz),
				analysis,
			)
		} else {
			analysis
		}
	};
	let mut mem = dyn_stack::MemBuffer::try_new(req)
		.ok()
		.ok_or(FaerError::OutOfMemory)?;
	let stack = MemStack::new(&mut mem);
	let mut col_perm_fwd = try_zeroed::<I>(n)?;
	let mut col_perm_inv = try_zeroed::<I>(n)?;
	let mut min_row = try_zeroed::<I>(m)?;
	if let Some(p) = column_ordering {
		let (fwd, inv) = p.arrays();
		col_perm_fwd.copy_from_slice(fwd);
		col_perm_inv.copy_from_slice(inv);
	} else {
		linalg_sp::colamd::order(
			&mut col_perm_fwd,
			&mut col_perm_inv,
			A.as_dyn(),
			params.colamd_params,
			stack,
		)?;
	}

	let col_perm =
		PermRef::new_checked(&col_perm_fwd, &col_perm_inv, n).as_shape(N);
	let (new_col_ptr, stack) = unsafe { stack.make_raw::<I>(m + 1) };
	let (new_row_idx, stack) = unsafe { stack.make_raw::<I>(A_nnz) };
	let AT = utils::adjoint(
		Symbolic::materialize(new_row_idx.len()),
		new_col_ptr,
		new_row_idx,
		SparseColMatRef::new(A, Symbolic::materialize(A.row_idx().len())),
		stack,
	)
	.symbolic();
	let (etree, stack) = unsafe { stack.make_raw::<I::Signed>(n) };
	let (post, stack) = unsafe { stack.make_raw::<I>(n) };
	let (col_counts, stack) = unsafe { stack.make_raw::<I>(n) };
	let (h_col_counts, stack) = unsafe { stack.make_raw::<I>(n) };
	linalg_sp::qr::ghost_col_etree(
		A,
		Some(col_perm),
		Array::from_mut(etree, N),
		stack,
	);
	let etree_ =
		Array::from_ref(MaybeIdx::<'_, I>::from_slice_ref_checked(etree, N), N);
	linalg_sp::cholesky::ghost_postorder(
		Array::from_mut(post, N),
		etree_,
		stack,
	);
	linalg_sp::qr::ghost_column_counts_aat(
		Array::from_mut(col_counts, N),
		Array::from_mut(bytemuck::cast_slice_mut(&mut min_row), M),
		AT,
		Some(col_perm),
		etree_,
		Array::from_ref(Idx::from_slice_ref_checked(post, N), N),
		stack,
	);
	let min_col = min_row;
	let mut threshold = params.supernodal_flop_ratio_threshold;
	if threshold != SupernodalThreshold::FORCE_SIMPLICIAL
		&& threshold != SupernodalThreshold::FORCE_SUPERNODAL
	{
		h_col_counts.fill(I::truncate(0));
		for i in 0..m {
			let min_col = min_col[i];
			if min_col.to_signed() < I::Signed::truncate(0) {
				continue;
			}
			h_col_counts[min_col.zx()] += I::truncate(1);
		}
		for j in 0..n {
			let parent = etree[j];
			if parent < I::Signed::truncate(0) {
				continue;
			}
			h_col_counts[parent.zx()] +=
				I::truncate(h_col_counts[j].zx().saturating_sub(1));
		}
		let mut nnz = 0.0f64;
		let mut flops = 0.0f64;
		for j in 0..n {
			let hj = h_col_counts[j].zx() as f64;
			let rj = col_counts[j].zx() as f64;
			flops += hj + hj * rj;
			nnz += hj + rj;
		}
		if flops / nnz > threshold.0 * linalg_sp::LU_SUPERNODAL_RATIO_FACTOR {
			threshold = SupernodalThreshold::FORCE_SUPERNODAL;
		} else {
			threshold = SupernodalThreshold::FORCE_SIMPLICIAL;
		}
	}
	if threshold == SupernodalThreshold::FORCE_SUPERNODAL {
		let symbolic = supernodal::factorize_supernodal_symbolic_lu::<I>(
			A.as_dyn(),
			Some(col_perm.as_shape(n)),
			&min_col,
			EliminationTreeRef::<'_, I> { inner: etree },
			col_counts,
			stack,
			params.supernodal_params,
		)?;
		Ok(SymbolicLu {
			raw: SymbolicLuRaw::Supernodal(symbolic),
			col_perm_fwd,
			col_perm_inv,
			A_nnz,
		})
	} else {
		Ok(SymbolicLu {
			raw: SymbolicLuRaw::Simplicial { nrows: m, ncols: n },
			col_perm_fwd,
			col_perm_inv,
			A_nnz,
		})
	}
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::assert;
	use crate::stats::prelude::*;
	use dyn_stack::MemBuffer;
	use linalg_sp::cholesky::tests::load_mtx;
	use matrix_market_rs::MtxData;
	use std::path::PathBuf;

	#[test]
	fn test_numeric_lu_multifrontal() {
		type T = c64;
		let (m, n, col_ptr, row_idx, val) = load_mtx::<usize>(
			MtxData::from_file(
				PathBuf::from(env!("CARGO_MANIFEST_DIR"))
					.join("test_data/sparse_lu/YAO.mtx"),
			)
			.unwrap(),
		);
		let mut rng = StdRng::seed_from_u64(0);
		let mut gen = || T::new(rng.random::<f64>(), rng.random::<f64>());
		let val = val.iter().map(|_| gen()).collect::<alloc::vec::Vec<_>>();
		let A = SparseColMatRef::<'_, usize, T>::new(
			SymbolicSparseColMatRef::new_checked(
				m, n, &col_ptr, None, &row_idx,
			),
			&val,
		);
		let mut row_perm = vec![0usize; n];
		let mut row_perm_inv = vec![0usize; n];
		let mut col_perm = vec![0usize; n];
		let mut col_perm_inv = vec![0usize; n];
		for i in 0..n {
			col_perm[i] = i;
			col_perm_inv[i] = i;
		}
		let col_perm =
			PermRef::<'_, usize>::new_checked(&col_perm, &col_perm_inv, n);
		let mut etree = vec![0usize; n];
		let mut min_col = vec![0usize; m];
		let mut col_counts = vec![0usize; n];
		let nnz = A.compute_nnz();
		let mut new_col_ptr = vec![0usize; m + 1];
		let mut new_row_idx = vec![0usize; nnz];
		let mut new_values = vec![zero::<T>(); nnz];
		let AT = utils::transpose(
			&mut new_values,
			&mut new_col_ptr,
			&mut new_row_idx,
			A,
			MemStack::new(&mut MemBuffer::new(StackReq::new::<usize>(m))),
		)
		.into_const();
		let etree = {
			let mut post = vec![0usize; n];
			let etree = linalg_sp::qr::col_etree(
				A.symbolic(),
				Some(col_perm),
				&mut etree,
				MemStack::new(&mut MemBuffer::new(StackReq::new::<usize>(
					m + n,
				))),
			);
			linalg_sp::qr::postorder(
				&mut post,
				etree,
				MemStack::new(&mut MemBuffer::new(StackReq::new::<usize>(
					3 * n,
				))),
			);
			linalg_sp::qr::column_counts_ata(
				&mut col_counts,
				&mut min_col,
				AT.symbolic(),
				Some(col_perm),
				etree,
				&post,
				MemStack::new(&mut MemBuffer::new(StackReq::new::<usize>(
					5 * n + m,
				))),
			);
			etree
		};
		let symbolic = linalg_sp::lu::supernodal::factorize_supernodal_symbolic_lu::<usize>(
			A.symbolic(),
			Some(col_perm),
			&min_col,
			etree,
			&col_counts,
			MemStack::new(&mut MemBuffer::new(super::supernodal::factorize_supernodal_symbolic_lu_scratch::<usize>(
				m, n,
			))),
			linalg_sp::SymbolicSupernodalParams {
				relax: Some(&[(4, 1.0), (16, 0.8), (48, 0.1), (usize::MAX, 0.05)]),
			},
		)
		.unwrap();
		let mut lu = supernodal::SupernodalLu::<usize, T>::new();
		supernodal::factorize_supernodal_numeric_lu(
			&mut row_perm,
			&mut row_perm_inv,
			&mut lu,
			A,
			AT,
			col_perm,
			&symbolic,
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(
				supernodal::factorize_supernodal_numeric_lu_scratch::<usize, T>(
					&symbolic,
					Default::default(),
				),
			)),
			Default::default(),
		)
		.unwrap();
		let k = 2;
		let rhs = Mat::from_fn(n, k, |_, _| gen());
		let A_dense = A.to_dense();
		let row_perm =
			PermRef::<'_, _>::new_checked(&row_perm, &row_perm_inv, m);
		{
			let mut x = rhs.clone();
			lu.solve_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::No,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					supernodal::solve_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((&A_dense * &x - &rhs).norm_max() < 1e-10);
		}
		{
			let mut x = rhs.clone();
			lu.solve_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::Yes,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					supernodal::solve_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((A_dense.conjugate() * &x - &rhs).norm_max() < 1e-10);
		}
		{
			let mut x = rhs.clone();
			lu.solve_transpose_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::No,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					supernodal::solve_transpose_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((A_dense.transpose() * &x - &rhs).norm_max() < 1e-10);
		}
		{
			let mut x = rhs.clone();
			lu.solve_transpose_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::Yes,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					supernodal::solve_transpose_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((A_dense.adjoint() * &x - &rhs).norm_max() < 1e-10);
		}
	}

	#[test]
	fn test_numeric_lu_simplicial() {
		type T = c64;
		let (m, n, col_ptr, row_idx, val) = load_mtx::<usize>(
			MtxData::from_file(
				PathBuf::from(env!("CARGO_MANIFEST_DIR"))
					.join("test_data/sparse_lu/YAO.mtx"),
			)
			.unwrap(),
		);
		let mut rng = StdRng::seed_from_u64(0);
		let mut gen = || T::new(rng.random::<f64>(), rng.random::<f64>());
		let val = val.iter().map(|_| gen()).collect::<alloc::vec::Vec<_>>();
		let A = SparseColMatRef::<'_, usize, T>::new(
			SymbolicSparseColMatRef::new_checked(
				m, n, &col_ptr, None, &row_idx,
			),
			&val,
		);
		let mut row_perm = vec![0usize; n];
		let mut row_perm_inv = vec![0usize; n];
		let mut col_perm = vec![0usize; n];
		let mut col_perm_inv = vec![0usize; n];
		for i in 0..n {
			col_perm[i] = i;
			col_perm_inv[i] = i;
		}
		let col_perm =
			PermRef::<'_, usize>::new_checked(&col_perm, &col_perm_inv, n);
		let mut lu = simplicial::SimplicialLu::<usize, T>::new();
		simplicial::factorize_simplicial_numeric_lu(
			&mut row_perm,
			&mut row_perm_inv,
			&mut lu,
			A,
			col_perm,
			MemStack::new(&mut MemBuffer::new(
				simplicial::factorize_simplicial_numeric_lu_scratch::<usize, T>(
					m, n,
				),
			)),
		)
		.unwrap();
		let k = 1;
		let rhs = Mat::from_fn(n, k, |_, _| gen());
		let A_dense = A.to_dense();
		let row_perm =
			PermRef::<'_, _>::new_checked(&row_perm, &row_perm_inv, m);
		{
			let mut x = rhs.clone();
			lu.solve_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::No,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					simplicial::solve_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((&A_dense * &x - &rhs).norm_max() < 1e-10);
		}
		{
			let mut x = rhs.clone();
			lu.solve_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::Yes,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					simplicial::solve_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((A_dense.conjugate() * &x - &rhs).norm_max() < 1e-10);
		}
		{
			let mut x = rhs.clone();
			lu.solve_transpose_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::No,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					simplicial::solve_transpose_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((A_dense.transpose() * &x - &rhs).norm_max() < 1e-10);
		}
		{
			let mut x = rhs.clone();
			lu.solve_transpose_in_place_with_conj(
				row_perm,
				col_perm,
				Conj::Yes,
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					simplicial::solve_transpose_in_place_scratch::<usize, T>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!((A_dense.adjoint() * &x - &rhs).norm_max() < 1e-10);
		}
	}

	#[test]
	fn test_solver_lu_simplicial() {
		type T = c64;
		let (m, n, col_ptr, row_idx, val) = load_mtx::<usize>(
			MtxData::from_file(
				PathBuf::from(env!("CARGO_MANIFEST_DIR"))
					.join("test_data/sparse_lu/YAO.mtx"),
			)
			.unwrap(),
		);
		let mut rng = StdRng::seed_from_u64(0);
		let mut gen = || T::new(rng.random::<f64>(), rng.random::<f64>());
		let val = val.iter().map(|_| gen()).collect::<alloc::vec::Vec<_>>();
		let A = SparseColMatRef::<'_, usize, T>::new(
			SymbolicSparseColMatRef::new_checked(
				m, n, &col_ptr, None, &row_idx,
			),
			&val,
		);
		let rhs = Mat::<T>::from_fn(m, 6, |_, _| gen());
		for supernodal_flop_ratio_threshold in [
			SupernodalThreshold::AUTO,
			SupernodalThreshold::FORCE_SUPERNODAL,
			SupernodalThreshold::FORCE_SIMPLICIAL,
		] {
			let symbolic = factorize_symbolic_lu(
				A.symbolic(),
				LuSymbolicParams {
					supernodal_flop_ratio_threshold,
					..Default::default()
				},
			)
			.unwrap();
			let mut numeric = NumericLu::<usize, T>::new();
			let lu = symbolic
				.factorize_numeric_lu(
					&mut numeric,
					A,
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						symbolic.factorize_numeric_lu_scratch::<T>(
							ParShape::Seq,
							Default::default(),
						),
					)),
					Default::default(),
				)
				.unwrap();
			{
				let mut x = rhs.clone();
				lu.solve_in_place_with_conj(
					crate::Conj::No,
					x.as_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						symbolic.solve_in_place_scratch::<T>(
							rhs.ncols(),
							ParShape::Seq,
						),
					)),
				);
				let linsolve_diff = A * &x - &rhs;
				assert!(linsolve_diff.norm_max() <= 1e-10);
			}
			{
				let mut x = rhs.clone();
				lu.solve_in_place_with_conj(
					crate::Conj::Yes,
					x.as_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						symbolic.solve_in_place_scratch::<T>(
							rhs.ncols(),
							ParShape::Seq,
						),
					)),
				);
				let linsolve_diff = A.conjugate() * &x - &rhs;
				assert!(linsolve_diff.norm_max() <= 1e-10);
			}
			{
				let mut x = rhs.clone();
				lu.solve_transpose_in_place_with_conj(
					crate::Conj::No,
					x.as_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						symbolic.solve_transpose_in_place_scratch::<T>(
							rhs.ncols(),
							ParShape::Seq,
						),
					)),
				);
				let linsolve_diff = A.transpose() * &x - &rhs;
				assert!(linsolve_diff.norm_max() <= 1e-10);
			}
			{
				let mut x = rhs.clone();
				lu.solve_transpose_in_place_with_conj(
					crate::Conj::Yes,
					x.as_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						symbolic.solve_transpose_in_place_scratch::<T>(
							rhs.ncols(),
							ParShape::Seq,
						),
					)),
				);
				let linsolve_diff = A.adjoint() * &x - &rhs;
				assert!(linsolve_diff.norm_max() <= 1e-10);
			}
		}
	}
	fn factorize_lu_error<T: ComplexField>(
		A: SparseColMatRef<'_, usize, T>,
		supernodal_flop_ratio_threshold: SupernodalThreshold,
	) -> Result<(), LuError> {
		let symbolic = factorize_symbolic_lu(
			A.symbolic(),
			LuSymbolicParams {
				supernodal_flop_ratio_threshold,
				..Default::default()
			},
		)
		.unwrap();
		let mut numeric = NumericLu::<usize, T>::new();
		symbolic
			.factorize_numeric_lu(
				&mut numeric,
				A,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					symbolic.factorize_numeric_lu_scratch::<T>(
						ParShape::Seq,
						Default::default(),
					),
				)),
				Default::default(),
			)
			.map(|_| ())
	}
	fn numeric_singular_index<T: ComplexField>(
		n: usize,
		entries: &[(usize, usize, f64)],
		supernodal_flop_ratio_threshold: SupernodalThreshold,
	) -> Option<usize> {
		let triplets = entries
			.iter()
			.map(|&(i, j, v)| Triplet::new(i, j, from_f64::<T>(v)))
			.collect::<alloc::vec::Vec<_>>();
		let A =
			SparseColMat::<usize, T>::try_new_from_triplets(n, n, &triplets)
				.unwrap();
		match factorize_lu_error(A.as_ref(), supernodal_flop_ratio_threshold) {
			Err(LuError::NumericSingular { index }) => Some(index),
			Ok(()) => None,
			Err(e) => panic!("unexpected error {e:?}"),
		}
	}
	#[test]
	fn codeberg_339() {
		// upstream sarah-quinones/faer#339: `[[1, 1], [1, 1]]` factored as `Ok`
		// and the solve returned NaN; both backends must report the zero pivot,
		// which only the second step can meet
		let A = [(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)];
		for threshold in [
			SupernodalThreshold::FORCE_SIMPLICIAL,
			SupernodalThreshold::FORCE_SUPERNODAL,
		] {
			assert!(numeric_singular_index::<f64>(2, &A, threshold) == Some(1));
			assert!(numeric_singular_index::<f32>(2, &A, threshold) == Some(1));
			assert!(numeric_singular_index::<c64>(2, &A, threshold) == Some(1));
			assert!(numeric_singular_index::<c32>(2, &A, threshold) == Some(1));
		}
	}
	#[test]
	fn numeric_singular_after_an_elimination_step() {
		// the second column is a multiple of the first, so one elimination step
		// meets a zero pivot. `index` counts steps in the fill-reducing column
		// order, as `SymbolicSingular`'s does, so only its range is checked
		let A = [
			(0, 0, 2.0),
			(1, 0, 4.0),
			(0, 1, 1.0),
			(1, 1, 2.0),
			(2, 2, 1.0),
			(0, 3, 1.0),
			(3, 3, 1.0),
			(2, 3, 1.0),
		];
		// a structurally full matrix that is nonsingular still factors
		let B = [
			(0, 0, 2.0),
			(1, 0, 4.0),
			(0, 1, 1.0),
			(1, 1, 3.0),
			(2, 2, 1.0),
			(0, 3, 1.0),
			(3, 3, 1.0),
			(2, 3, 1.0),
		];
		for threshold in [
			SupernodalThreshold::FORCE_SIMPLICIAL,
			SupernodalThreshold::FORCE_SUPERNODAL,
		] {
			assert!(matches!(
				numeric_singular_index::<f64>(4, &A, threshold),
				Some(index) if index < 4
			));
			assert!(numeric_singular_index::<f64>(4, &B, threshold) == None);
		}
	}
	#[test]
	fn nonzero_subnormal_pivot_is_not_singular() {
		// the modulus of `c64(2^-1074, 0)` underflowed to zero until
		// tensor4all/faer#274, the entry itself is not zero
		let tiny = f64::from_bits(1);
		let triplets = [Triplet::new(0, 0, c64::new(tiny, 0.0))];
		let A =
			SparseColMat::<usize, c64>::try_new_from_triplets(1, 1, &triplets)
				.unwrap();
		for threshold in [
			SupernodalThreshold::FORCE_SIMPLICIAL,
			SupernodalThreshold::FORCE_SUPERNODAL,
		] {
			assert!(factorize_lu_error(A.as_ref(), threshold).is_ok());
		}
	}
	/// factors `s * A` and returns its 1-norm reciprocal condition estimate,
	/// or the factorization's error
	fn rcond_estimate_of<T: ComplexField>(
		n: usize,
		entries: &[(usize, usize, f64)],
		s: T,
		supernodal_flop_ratio_threshold: SupernodalThreshold,
	) -> Result<T::Real, LuError> {
		let triplets = entries
			.iter()
			.map(|&(i, j, v)| Triplet::new(i, j, from_f64::<T>(v) * &s))
			.collect::<alloc::vec::Vec<_>>();
		let A =
			SparseColMat::<usize, T>::try_new_from_triplets(n, n, &triplets)
				.unwrap();
		let symbolic = factorize_symbolic_lu(
			A.symbolic(),
			LuSymbolicParams {
				supernodal_flop_ratio_threshold,
				..Default::default()
			},
		)
		.unwrap();
		let mut numeric = NumericLu::<usize, T>::new();
		let lu = symbolic.factorize_numeric_lu(
			&mut numeric,
			A.as_ref(),
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(
				symbolic.factorize_numeric_lu_scratch::<T>(
					ParShape::Seq,
					Default::default(),
				),
			)),
			Default::default(),
		)?;
		Ok(lu.rcond_estimate(
			A.as_ref(),
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(
				symbolic.rcond_estimate_scratch::<T>(ParShape::Seq),
			)),
		))
	}
	/// $1 / (\|A\|_1 \|A^{-1}\|_1)$ from an explicit dense inverse, the
	/// independent reference
	fn dense_rcond(n: usize, entries: &[(usize, usize, f64)]) -> f64 {
		let mut A = Mat::<f64>::zeros(n, n);
		for &(i, j, v) in entries {
			A[(i, j)] += v;
		}
		let inv = linalg::solvers::DenseSolveCore::inverse(
			&A.partial_piv_lu(Par::Seq),
			Par::Seq,
		);
		let norm_1 = |M: MatRef<'_, f64>| {
			(0..n)
				.map(|j| (0..n).map(|i| M[(i, j)].abs()).sum::<f64>())
				.fold(0.0, f64::max)
		};
		1.0 / (norm_1(A.as_ref()) * norm_1(inv.as_ref()))
	}
	const BACKENDS: [SupernodalThreshold; 2] = [
		SupernodalThreshold::FORCE_SIMPLICIAL,
		SupernodalThreshold::FORCE_SUPERNODAL,
	];
	/// a nonsymmetric, diagonally dominant tridiagonal matrix
	fn tridiagonal(n: usize) -> alloc::vec::Vec<(usize, usize, f64)> {
		let mut A = alloc::vec::Vec::new();
		for i in 0..n {
			A.push((i, i, 4.0 + i as f64));
			if i + 1 < n {
				A.push((i + 1, i, -2.0));
				A.push((i, i + 1, 1.0));
			}
		}
		A
	}
	/// a fixed test matrix: its dimension and its `(row, col, value)` entries
	type Case = (usize, alloc::vec::Vec<(usize, usize, f64)>);
	/// fixed well conditioned, graded and nearly singular matrices
	fn rcond_cases() -> alloc::vec::Vec<Case> {
		alloc::vec![
			(6, tridiagonal(6)),
			// graded diagonal: the exact value is 2^-20 / 3
			(
				3,
				alloc::vec![(0, 0, 1.0), (1, 1, 1.0 / 1048576.0), (2, 2, 3.0)]
			),
			// nonsymmetric with fill and a row exchange
			(
				4,
				alloc::vec![
					(0, 0, 1.0),
					(1, 0, 4.0),
					(3, 0, -2.0),
					(1, 1, 2.0),
					(2, 1, 1.0),
					(0, 2, 3.0),
					(2, 2, -5.0),
					(1, 3, 1.0),
					(3, 3, 6.0),
					(0, 3, 0.5),
				]
			),
			// nearly singular: `[[1, 1], [1, 1 + 2^-10]]`, rcond about 2^-12
			(
				2,
				alloc::vec![
					(0, 0, 1.0),
					(1, 0, 1.0),
					(0, 1, 1.0),
					(1, 1, 1.0 + 1.0 / 1024.0),
				]
			),
		]
	}
	fn check_rcond_cases<T: ComplexField>(s: T, tol: f64) {
		for (n, A) in rcond_cases() {
			let expected = dense_rcond(n, &A);
			for threshold in BACKENDS {
				let got =
					rcond_estimate_of::<T>(n, &A, s.copy(), threshold).unwrap();
				// a lower bound on the norm of the inverse is an upper bound
				// on the reciprocal condition number; these small cases are
				// estimated exactly
				assert!(
					abs(&(got.clone() - from_f64::<T::Real>(expected)))
						<= from_f64::<T::Real>(tol * expected),
					"n = {n}: estimate {got:?}, dense reference {expected:e}",
				);
			}
		}
	}
	#[test]
	fn rcond_estimate_matches_dense_reference() {
		check_rcond_cases::<f64>(1.0, 1e-12);
		check_rcond_cases::<f32>(1.0, 1e-4);
		// a unit-modulus complex factor does not change the condition number
		check_rcond_cases::<c64>(c64::new(0.6, 0.8), 1e-12);
		check_rcond_cases::<c32>(c32::new(0.6, 0.8), 1e-4);
	}
	#[test]
	fn rcond_estimate_is_scale_invariant() {
		// powers of two scale exactly; `1e100` checks the non-exact case
		for s in [2f64.powi(60), 2f64.powi(-60), 1e100, 1e-100] {
			check_rcond_cases::<f64>(s, 1e-12);
			check_rcond_cases::<c64>(c64::new(0.6 * s, -0.8 * s), 1e-12);
		}
		for s in [2f32.powi(60), 2f32.powi(-60)] {
			check_rcond_cases::<f32>(s, 1e-4);
			check_rcond_cases::<c32>(c32::new(-0.8 * s, 0.6 * s), 1e-4);
		}
	}
	#[test]
	fn rcond_estimate_trivial_sizes() {
		for threshold in BACKENDS {
			assert!(
				rcond_estimate_of::<f64>(1, &[(0, 0, -4.0)], 1.0, threshold)
					.unwrap() == 1.0
			);
			assert!(
				rcond_estimate_of::<f64>(0, &[], 1.0, threshold).unwrap()
					== 1.0
			);
		}
	}
	#[test]
	fn rank_one_family_is_rejected_or_flagged() {
		// tensor4all/colmat-rs#72: an exactly singular `u v^T` either meets an
		// exactly zero pivot, or (when a fused multiply-add rounds the pivot to
		// a tiny nonzero value, as the supernodal panel does on x86_64 with FMA
		// and on aarch64) factors with a reciprocal condition estimate at
		// rounding level. `[[1, 1], [3, 3]]` is the issue's example
		let mut us: alloc::vec::Vec<alloc::vec::Vec<f64>> = alloc::vec![
			alloc::vec![1.0, 3.0],
			alloc::vec![1.0, 5.0],
			alloc::vec![2.0, 3.0],
			alloc::vec![1.0, 3.0, 9.0],
		];
		for n in 2..=8 {
			us.push((1..=n).map(|i| i as f64).collect());
		}
		fn check<T: ComplexField>(u: &[f64], v: &[f64], s: T, eps: f64) {
			let n = u.len();
			let mut A = alloc::vec::Vec::new();
			for (j, vj) in v.iter().enumerate() {
				for (i, ui) in u.iter().enumerate() {
					A.push((i, j, ui * vj));
				}
			}
			for threshold in BACKENDS {
				match rcond_estimate_of::<T>(n, &A, s.copy(), threshold) {
					Err(LuError::NumericSingular { index }) => {
						assert!(index < n)
					},
					Ok(rcond) => {
						assert!(
							rcond <= from_f64::<T::Real>(4.0 * n as f64 * eps),
							"u = {u:?}: rank one factored with rcond {rcond:?}"
						);
					},
					Err(e) => panic!("unexpected error {e:?}"),
				}
			}
		}
		for u in &us {
			let ones = alloc::vec![1.0; u.len()];
			for v in [&ones, u] {
				check::<f64>(u, v, 1.0, f64::EPSILON);
				check::<f32>(u, v, 1.0, f32::EPSILON as f64);
				check::<c64>(u, v, c64::new(0.6, 0.8), f64::EPSILON);
				check::<c32>(u, v, c32::new(0.6, 0.8), f32::EPSILON as f64);
			}
		}
	}
}

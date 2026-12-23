use crate::assert;
use crate::internal_prelude_sp::*;
use core::cell::UnsafeCell;

/// info about the matrix multiplication operation to help split the workload
/// between multiple threads
pub struct SparseMatMulInfo {
	flops_prefix_sum: alloc::vec::Vec<f64>,
}
/// performs a symbolic matrix multiplication of a sparse matrix `lhs` by a
/// sparse matrix `rhs`, and returns the result.
///
/// # note
/// allows unsorted matrices, and produces a sorted output.
#[track_caller]
pub fn sparse_sparse_matmul_symbolic<I: Index>(
	lhs: SymbolicSparseColMatRef<'_, I>,
	rhs: SymbolicSparseColMatRef<'_, I>,
) -> Result<(SymbolicSparseColMat<I>, SparseMatMulInfo), FaerError> {
	assert!(lhs.ncols() == rhs.nrows());
	let m = lhs.nrows();
	let n = rhs.ncols();
	let mut col_ptr = try_zeroed::<I>(n + 1)?;
	let mut row_idx = alloc::vec::Vec::new();
	let mut work = try_collect(repeat_n!(I::truncate(usize::MAX), m))?;
	let mut info = try_zeroed::<f64>(n + 1)?;
	for j in 0..n {
		let mut count = 0usize;
		let mut flops = 0.0f64;
		for k in rhs.row_idx_of_col(j) {
			for i in lhs.row_idx_of_col(k) {
				if work[i] != I::truncate(j) {
					row_idx
						.try_reserve(1)
						.ok()
						.ok_or(FaerError::OutOfMemory)?;
					row_idx.push(I::truncate(i));
					work[i] = I::truncate(j);
					count += 1;
				}
			}
			flops += lhs.row_idx_of_col_raw(k).len() as f64;
		}
		info[j + 1] = info[j] + flops;
		col_ptr[j + 1] = col_ptr[j] + I::truncate(count);
		if col_ptr[j + 1] > I::from_signed(I::Signed::MAX) {
			return Err(FaerError::IndexOverflow);
		}
		row_idx[col_ptr[j].zx()..col_ptr[j + 1].zx()].sort_unstable();
	}
	unsafe {
		Ok((
			SymbolicSparseColMat::new_unchecked(m, n, col_ptr, None, row_idx),
			SparseMatMulInfo {
				flops_prefix_sum: info,
			},
		))
	}
}
/// computes the layout of the workspace required to perform the numeric matrix
/// multiplication into `dst`: an `m x min(degree, max(ncols, 1))` accumulator
/// matrix (capped to the maximum number of active participants).
pub fn sparse_sparse_matmul_numeric_scratch<I: Index, T: ComplexField>(
	dst: SymbolicSparseColMatRef<'_, I>,
	par: ParShape,
) -> StackReq {
	temp_mat_scratch::<T>(dst.nrows(), par.degree().min(dst.ncols().max(1)))
}

#[cfg_attr(feature = "par-trace", track_caller)]
#[inline]
fn sparse_sparse_matmul_width<T: ComplexField>(
	par: &Par<'_>,
	total_flop_count: f64,
	ncols: usize,
) -> usize {
	if ncols == 0 || total_flop_count.is_nan() || total_flop_count <= 0.0 {
		return 1;
	}
	crate::utils::cost::par_width_upto::<T>(
		par,
		total_flop_count as usize,
		crate::utils::cost::rate::sparse_matmul(),
		1,
		ncols,
	)
}

#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn sparse_sparse_matmul_numeric_with_width<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	dst: SparseColMatMut<'_, I, T>,
	beta: Accum,
	lhs: SparseColMatRef<'_, I, LhsT>,
	rhs: SparseColMatRef<'_, I, RhsT>,
	alpha: T,
	info: &SparseMatMulInfo,
	par: Par,
	nthreads: usize,
	stack: &mut MemStack,
) {
	let m = lhs.nrows();
	let n = rhs.ncols();
	let alpha = &alpha;
	let (c_symbolic, c_values) = dst.parts_mut();
	let total_flop_count = info.flops_prefix_sum[n];
	#[derive(Copy, Clone)]
	struct SyncWrapper<T>(T);
	unsafe impl<T> Sync for SyncWrapper<T> {}
	unsafe impl<T> Send for SyncWrapper<T> {}
	let c_values = SyncWrapper(&*UnsafeCell::from_mut(c_values));
	// Size the accumulator to the width actually dispatched (`1` when sequential).
	// For `!needs_drop::<T>()`, leave the buffer uninitialized and let each active
	// worker zero its own column on entry (#43); for drop-requiring scalars,
	// zero once up front via `temp_mat_zeroed` rather than constructing and
	// replacing `T::nan_impl()` entries.
	let run = |work: MatRef<'_, T>| {
		let job = &|tid: usize| {
			assert!(tid < nthreads);
			fn partition_fn(
				total_flop_count: f64,
				nthreads: usize,
				tid: usize,
			) -> impl FnMut(&f64) -> bool {
				move |&x| x < total_flop_count * (tid as f64 / nthreads as f64)
			}
			let col_start = if tid == 0 {
				0
			} else {
				info.flops_prefix_sum
					.partition_point(partition_fn(
						total_flop_count,
						nthreads,
						tid,
					))
					.min(n)
			};
			let col_end = if tid + 1 == nthreads {
				n
			} else {
				(col_start
					+ info.flops_prefix_sum[col_start..].partition_point(
						partition_fn(total_flop_count, nthreads, tid + 1),
					))
				.min(n)
			};
			if col_start >= col_end {
				return;
			}
			let c_values = unsafe {
				&*({ c_values }.0 as *const UnsafeCell<[T]>
					as *const [UnsafeCell<T>])
			};
			if info.flops_prefix_sum[col_end]
				== info.flops_prefix_sum[col_start]
			{
				if let Accum::Replace = beta {
					for j in col_start..col_end {
						let c_col = unsafe {
							&mut *UnsafeCell::raw_get(
								(&c_values[c_symbolic.col_range(j)])
									as *const [UnsafeCell<T>]
									as *const UnsafeCell<[T]>,
							)
						};
						c_col.fill(zero());
					}
				}
				return;
			}
			// SAFETY: `for_each` (or the sequential `job(0)` path) invokes `job`
			// once per `tid` in `0..nthreads`, so each active worker has exclusive
			// ownership of column `tid`. For `!needs_drop::<T>()`, the loop below
			// writes every entry in `0..m` through raw pointers before any indexed
			// read, avoiding forming `&mut [T]` over uninitialized bytes.
			let mut work = unsafe {
				work.col(tid).const_cast().try_as_col_major_mut().unwrap()
			};
			if const { !core::mem::needs_drop::<T>() } {
				let ptr = work.as_ptr_mut();
				for i in 0..m {
					unsafe { ptr.add(i).write(zero()) };
				}
			}
			for j in col_start..col_end {
				for (k, b_k) in
					iter::zip(rhs.row_idx_of_col(j), rhs.val_of_col(j))
				{
					let b_k = &(Conj::apply(b_k) * alpha);
					for (i, a_i) in
						iter::zip(lhs.row_idx_of_col(k), lhs.val_of_col(k))
					{
						let a_i = Conj::apply(a_i);
						work[i] += a_i * b_k;
					}
				}
				let c_values = unsafe {
					&mut *UnsafeCell::raw_get(
						(&c_values[c_symbolic.col_range(j)])
							as *const [UnsafeCell<T>] as *const UnsafeCell<[T]>,
					)
				};
				match beta {
					Accum::Replace => {
						for (i, c_i) in
							iter::zip(c_symbolic.row_idx_of_col(j), c_values)
						{
							*c_i = work[i].copy();
							work[i] = zero();
						}
					},
					Accum::Add => {
						for (i, c_i) in
							iter::zip(c_symbolic.row_idx_of_col(j), c_values)
						{
							*c_i += &work[i];
							work[i] = zero();
						}
					},
				}
			}
		};
		if nthreads < 2 {
			job(0);
			return;
		}
		#[cfg(feature = "rayon")]
		crate::utils::thread::with_width(par, nthreads, |par| {
			use rayon::prelude::*;
			crate::utils::thread::for_each(
				par,
				nthreads,
				(0..nthreads).into_par_iter(),
				job,
			);
		});
		#[cfg(not(feature = "rayon"))]
		{
			let _ = par;
			unreachable!("no parallel route in this build");
		}
	};
	if const { core::mem::needs_drop::<T>() } {
		let (mut work, _) = temp_mat_zeroed::<T, _, _>(m, nthreads, stack);
		run(work.as_mat_mut().rb());
	} else {
		let (mut work, _) =
			unsafe { temp_mat_uninit::<T, _, _>(m, nthreads, stack) };
		run(work.as_mat_mut().rb());
	}
}

#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// performs a numeric matrix multiplication of a sparse matrix `lhs` by a
/// sparse matrix `rhs` multiplied by `alpha`, and stores or adds the result to
/// `dst`.
///
/// # note
/// `lhs` and `rhs` are allowed to be unsorted matrices.
#[track_caller]
pub fn sparse_sparse_matmul_numeric<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	dst: SparseColMatMut<'_, I, T>,
	beta: Accum,
	lhs: SparseColMatRef<'_, I, LhsT>,
	rhs: SparseColMatRef<'_, I, RhsT>,
	alpha: T,
	info: &SparseMatMulInfo,
	par: Par,
	stack: &mut MemStack,
) {
	assert!(all(
		dst.nrows() == lhs.nrows(),
		dst.ncols() == rhs.ncols(),
		lhs.ncols() == rhs.nrows()
	));
	let n = rhs.ncols();
	let nthreads =
		sparse_sparse_matmul_width::<T>(&par, info.flops_prefix_sum[n], n);
	sparse_sparse_matmul_numeric_with_width(
		dst, beta, lhs, rhs, alpha, info, par, nthreads, stack,
	);
}

/// performs a numeric matrix multiplication of a sparse matrix `lhs` by a
/// sparse matrix `rhs` multiplied by `alpha`, and returns the result.
///
/// # note
/// `lhs` and `rhs` are allowed to be unsorted matrices.
#[track_caller]
pub fn sparse_sparse_matmul<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	lhs: SparseColMatRef<'_, I, LhsT>,
	rhs: SparseColMatRef<'_, I, RhsT>,
	alpha: T,
	par: Par,
) -> Result<SparseColMat<I, T>, FaerError> {
	assert!(lhs.ncols() == rhs.nrows());
	let (symbolic, info) =
		sparse_sparse_matmul_symbolic(lhs.symbolic(), rhs.symbolic())?;
	let mut val = alloc::vec::Vec::new();
	val.try_reserve_exact(symbolic.row_idx().len())
		.ok()
		.ok_or(FaerError::OutOfMemory)?;
	val.resize(symbolic.row_idx().len(), zero());
	let n = rhs.ncols();
	let nthreads =
		sparse_sparse_matmul_width::<T>(&par, info.flops_prefix_sum[n], n);
	sparse_sparse_matmul_numeric_with_width(
		SparseColMatMut::new(symbolic.rb(), &mut val),
		Accum::Add,
		lhs,
		rhs,
		alpha,
		&info,
		par,
		nthreads,
		MemStack::new(&mut MemBuffer::try_new(temp_mat_scratch::<T>(
			symbolic.nrows(),
			nthreads,
		))?),
	);
	Ok(SparseColMat::new(symbolic, val))
}

#[doc(hidden)]
pub trait SparseDenseMatMul<T: ComplexField>: Sized {
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: Self,
		rhs: MatRef<'_, RhsT>,
		alpha: T,
		par: Par,
	);
}

#[doc(hidden)]
pub trait DenseSparseMatMul<T: ComplexField>: Sized {
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: MatRef<'_, RhsT>,
		rhs: Self,
		alpha: T,
		par: Par,
	);
}

/// multiplies a sparse matrix `lhs` by a dense matrix `rhs`, and stores or adds
/// the result to `dst`. see
/// [`colmat::linalg::matmul::matmul`](crate::linalg::matmul::matmul) for more
/// details.
///
/// # note
/// allows unsorted matrices.
#[track_caller]
pub fn sparse_dense_matmul<T: ComplexField, RhsT: Conjugate<Canonical = T>>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: impl SparseDenseMatMul<T>,
	rhs: MatRef<'_, RhsT>,
	alpha: T,
	par: Par,
) {
	SparseDenseMatMul::matmul_impl(dst, beta, lhs, rhs, alpha, par);
}

impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	DenseSparseMatMul<T> for SparseColMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: MatRef<'_, RhsT>,
		rhs: Self,
		alpha: T,
		par: Par,
	) {
		dense_sparse_csc_matmul(dst, beta, lhs, rhs, alpha, par)
	}
}

impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	DenseSparseMatMul<T> for SparseRowMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: MatRef<'_, RhsT>,
		rhs: Self,
		alpha: T,
		par: Par,
	) {
		sparse_dense_csc_matmul(
			dst.transpose_mut(),
			beta,
			rhs.transpose(),
			lhs.transpose(),
			alpha,
			par,
		)
	}
}
impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	SparseDenseMatMul<T> for SparseColMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: Self,
		rhs: MatRef<'_, RhsT>,
		alpha: T,
		par: Par,
	) {
		sparse_dense_csc_matmul(dst, beta, lhs, rhs, alpha, par)
	}
}

impl<I: Index, T: ComplexField, LhsT: Conjugate<Canonical = T>>
	SparseDenseMatMul<T> for SparseRowMatRef<'_, I, LhsT>
{
	#[track_caller]
	fn matmul_impl<RhsT: Conjugate<Canonical = T>>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: Self,
		rhs: MatRef<'_, RhsT>,
		alpha: T,
		par: Par,
	) {
		dense_sparse_csc_matmul(
			dst.transpose_mut(),
			beta,
			rhs.transpose(),
			lhs.transpose(),
			alpha,
			par,
		)
	}
}

#[track_caller]
fn sparse_dense_csc_matmul<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: SparseColMatRef<'_, I, LhsT>,
	rhs: MatRef<'_, RhsT>,
	alpha: T,
	par: Par,
) {
	assert!(all(
		dst.nrows() == lhs.nrows(),
		dst.ncols() == rhs.ncols(),
		lhs.ncols() == rhs.nrows()
	));
	let _ = par;
	let mut dst = dst;
	if let Accum::Replace = beta {
		dst.fill(zero());
	}
	with_dim!(M, dst.nrows());
	with_dim!(N, dst.ncols());
	with_dim!(K, lhs.ncols());
	let mut dst = dst.as_shape_mut(M, N);
	let lhs = lhs.as_shape(M, K);
	let rhs = rhs.as_shape(K, N);
	let alpha = &alpha;
	for j in N.indices() {
		for depth in K.indices() {
			let rhs_kj = &(Conj::apply(&rhs[(depth, j)]) * alpha);
			for (i, lhs_ik) in
				iter::zip(lhs.row_idx_of_col(depth), lhs.val_of_col(depth))
			{
				dst[(i, j)] += Conj::apply(lhs_ik) * rhs_kj;
			}
		}
	}
}

/// multiplies a dense matrix `lhs` by a sparse matrix `rhs`, and stores or adds
/// the result to `dst`. see
/// [`colmat::linalg::matmul::matmul`](crate::linalg::matmul::matmul) for more
/// details.
///
/// # note
/// allows unsorted matrices.
#[track_caller]
pub fn dense_sparse_matmul<T: ComplexField, LhsT: Conjugate<Canonical = T>>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: MatRef<'_, LhsT>,
	rhs: impl DenseSparseMatMul<T>,
	alpha: T,
	par: Par,
) {
	DenseSparseMatMul::matmul_impl(dst, beta, lhs, rhs, alpha, par);
}

fn dense_sparse_csc_matmul<
	I: Index,
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
>(
	dst: MatMut<'_, T>,
	beta: Accum,
	lhs: MatRef<'_, LhsT>,
	rhs: SparseColMatRef<'_, I, RhsT>,
	alpha: T,
	par: Par,
) {
	assert!(all(
		dst.nrows() == lhs.nrows(),
		dst.ncols() == rhs.ncols(),
		lhs.ncols() == rhs.nrows()
	));
	let alpha = &alpha;
	let _ = par;
	with_dim!(M, dst.nrows());
	with_dim!(N, dst.ncols());
	with_dim!(K, lhs.ncols());
	let mut dst = dst.as_shape_mut(M, N);
	let lhs = lhs.as_shape(M, K);
	let rhs = rhs.as_shape(K, N);
	for i in M.indices() {
		for j in N.indices() {
			let mut acc = zero::<T>();
			for (depth, rhs_kj) in
				iter::zip(rhs.row_idx_of_col(j), rhs.val_of_col(j))
			{
				let l = Conj::apply(&lhs[(i, depth)]);
				let r = Conj::apply(rhs_kj);
				acc += l * r;
			}
			match beta {
				Accum::Replace => dst[(i, j)] = alpha * acc,
				Accum::Add => dst[(i, j)] += alpha * acc,
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::assert;
	#[test]
	fn test_sp_matmul() {
		let a = SparseColMat::<usize, f64>::try_new_from_triplets(
			5,
			4,
			&[
				Triplet::new(0, 0, 1.0),
				Triplet::new(1, 0, 2.0),
				Triplet::new(3, 0, 3.0),
				Triplet::new(1, 1, 5.0),
				Triplet::new(4, 1, 6.0),
				Triplet::new(0, 2, 7.0),
				Triplet::new(2, 2, 8.0),
				Triplet::new(0, 3, 9.0),
				Triplet::new(2, 3, 10.0),
				Triplet::new(3, 3, 11.0),
				Triplet::new(4, 3, 12.0),
			],
		)
		.unwrap();
		let b = SparseColMat::<usize, f64>::try_new_from_triplets(
			4,
			6,
			&[
				Triplet::new(0, 0, 1.0),
				Triplet::new(1, 0, 2.0),
				Triplet::new(3, 0, 3.0),
				Triplet::new(1, 1, 5.0),
				Triplet::new(3, 1, 6.0),
				Triplet::new(1, 2, 7.0),
				Triplet::new(3, 2, 8.0),
				Triplet::new(1, 3, 9.0),
				Triplet::new(3, 3, 10.0),
				Triplet::new(1, 4, 11.0),
				Triplet::new(3, 4, 12.0),
				Triplet::new(1, 5, 13.0),
				Triplet::new(3, 5, 14.0),
			],
		)
		.unwrap();
		let c = crate::team::with_team(12, |par| {
			sparse_sparse_matmul(a.rb(), b.rb(), 2.0, par)
		})
		.unwrap();
		assert!(c.to_dense() == Scale(2.0) * a.to_dense() * b.to_dense());
	}

	/// #43: `Par::Seq` and a held team below the parallel floor both use an
	/// `m x 1` workspace instead of `m x par.degree()`, and a wide team on a
	/// narrow RHS (`ncols < degree`) caps its workspace to `ncols`.
	#[test]
	fn sparse_matmul_workspace_matches_dispatched_width() {
		let m = 100_000usize;
		let k = 8usize;
		let n = 8usize;
		let a_triplets: alloc::vec::Vec<_> = (0..k)
			.flat_map(|col| {
				[
					Triplet::new(col * 12_347 % m, col, 1.5 + col as f64),
					Triplet::new((col * 23_561 + 7) % m, col, -0.75),
				]
			})
			.collect();
		let b_triplets: alloc::vec::Vec<_> = (0..n)
			.flat_map(|col| {
				[
					Triplet::new(col % k, col, 2.0 + col as f64),
					Triplet::new((col + 3) % k, col, -1.25),
				]
			})
			.collect();
		let a = SparseColMat::<usize, f64>::try_new_from_triplets(
			m,
			k,
			&a_triplets,
		)
		.unwrap();
		let b = SparseColMat::<usize, f64>::try_new_from_triplets(
			k,
			n,
			&b_triplets,
		)
		.unwrap();
		let (symbolic, info) =
			sparse_sparse_matmul_symbolic(a.symbolic(), b.symbolic()).unwrap();
		let seq_req = sparse_sparse_matmul_numeric_scratch::<usize, f64>(
			symbolic.rb(),
			ParShape::Seq,
		);
		assert!(seq_req == temp_mat_scratch::<f64>(m, 1));

		let mut val_seq = alloc::vec![0.0f64; symbolic.row_idx().len()];
		let mut buf = MemBuffer::new(seq_req);
		let poison = |b: &mut MemBuffer| {
			b.fill(core::mem::MaybeUninit::new(0xFFu8));
		};
		poison(&mut buf);
		sparse_sparse_matmul_numeric(
			SparseColMatMut::new(symbolic.rb(), &mut val_seq),
			Accum::Replace,
			a.rb(),
			b.rb(),
			1.5,
			&info,
			Par::Seq,
			MemStack::new(&mut buf),
		);

		// A team of 8 on a small product below the parallel floor still fits in
		// the exact `m x 1` stack buffer (`m x 8` would panic here).
		let mut val_team = alloc::vec![99.0f64; symbolic.row_idx().len()];
		poison(&mut buf);
		crate::team::with_team(8, |par| {
			assert!(
				sparse_sparse_matmul_width::<f64>(
					&par,
					info.flops_prefix_sum[n],
					n,
				) == 1
			);
			sparse_sparse_matmul_numeric(
				SparseColMatMut::new(symbolic.rb(), &mut val_team),
				Accum::Replace,
				a.rb(),
				b.rb(),
				1.5,
				&info,
				par,
				MemStack::new(&mut buf),
			);
		});
		assert!(val_team == val_seq);

		// Narrow RHS (`n = 2`) with enough flops to pay for parallelism caps at
		// `ncols = 2` workers, so an `m x 2` stack suffices even on a 6-thread team.
		let m_narrow = 4_000usize;
		let k_narrow = 1_000usize;
		let a_wide_triplets: alloc::vec::Vec<_> = (0..k_narrow)
			.flat_map(|col| {
				(0..16).map(move |t| {
					Triplet::new(
						(col * 37 + t * 251) % m_narrow,
						col,
						((col + t) % 13) as f64 - 6.0,
					)
				})
			})
			.collect();
		let b_narrow_triplets: alloc::vec::Vec<_> = (0..2usize)
			.flat_map(|col| {
				(0..k_narrow).map(move |row| {
					Triplet::new(row, col, ((row + 3 * col) % 11) as f64 - 5.0)
				})
			})
			.collect();
		let a_w = SparseColMat::<usize, f64>::try_new_from_triplets(
			m_narrow,
			k_narrow,
			&a_wide_triplets,
		)
		.unwrap();
		let b_n = SparseColMat::<usize, f64>::try_new_from_triplets(
			k_narrow,
			2,
			&b_narrow_triplets,
		)
		.unwrap();
		let (sym_n, info_n) =
			sparse_sparse_matmul_symbolic(a_w.symbolic(), b_n.symbolic())
				.unwrap();
		let mut want_n = alloc::vec![0.0f64; sym_n.row_idx().len()];
		let mut buf_n = MemBuffer::new(temp_mat_scratch::<f64>(m_narrow, 2));
		poison(&mut buf_n);
		sparse_sparse_matmul_numeric(
			SparseColMatMut::new(sym_n.rb(), &mut want_n),
			Accum::Replace,
			a_w.rb(),
			b_n.rb(),
			1.0,
			&info_n,
			Par::Seq,
			MemStack::new(&mut buf_n),
		);
		let mut got_n = alloc::vec![0.0f64; sym_n.row_idx().len()];
		poison(&mut buf_n);
		crate::team::with_team(6, |par| {
			assert!(
				sparse_sparse_matmul_numeric_scratch::<usize, f64>(
					sym_n.rb(),
					par.shape(),
				) == temp_mat_scratch::<f64>(m_narrow, 2)
			);
			assert!(
				sparse_sparse_matmul_width::<f64>(
					&par,
					info_n.flops_prefix_sum[2],
					2,
				) == 2
			);
			sparse_sparse_matmul_numeric(
				SparseColMatMut::new(sym_n.rb(), &mut got_n),
				Accum::Replace,
				a_w.rb(),
				b_n.rb(),
				1.0,
				&info_n,
				par,
				MemStack::new(&mut buf_n),
			);
		});
		// Compare `Par::Seq` vs team within tolerance (`docs/reproducibility.md`:
		// do not assert cross-thread bitwise equality; NaN from poisoned scratch
		// still fails `<=`).
		assert!(got_n.len() == want_n.len());
		for (&g, &w) in got_n.iter().zip(&want_n) {
			assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0));
		}

		// Skewed parallel workload: col 0 holds almost all flops while cols 1..4
		// are tiny, so at least one worker hits the `col_start >= col_end` early
		// return while active workers zero and compute on poisoned memory.
		let mut b_skew_triplets: alloc::vec::Vec<_> = (0..k_narrow)
			.map(|row| Triplet::new(row, 0, (row % 7) as f64 - 3.0))
			.collect();
		b_skew_triplets.push(Triplet::new(0, 3, 2.5));
		let b_skew = SparseColMat::<usize, f64>::try_new_from_triplets(
			k_narrow,
			4,
			&b_skew_triplets,
		)
		.unwrap();
		let (sym_s, info_s) =
			sparse_sparse_matmul_symbolic(a_w.symbolic(), b_skew.symbolic())
				.unwrap();
		let mut want_s = alloc::vec![0.0f64; sym_s.row_idx().len()];
		let mut buf_s = MemBuffer::new(temp_mat_scratch::<f64>(m_narrow, 4));
		poison(&mut buf_s);
		sparse_sparse_matmul_numeric(
			SparseColMatMut::new(sym_s.rb(), &mut want_s),
			Accum::Replace,
			a_w.rb(),
			b_skew.rb(),
			1.0,
			&info_s,
			Par::Seq,
			MemStack::new(&mut buf_s),
		);
		let mut got_s = alloc::vec![0.0f64; sym_s.row_idx().len()];
		poison(&mut buf_s);
		crate::team::with_team(4, |par| {
			assert!(
				sparse_sparse_matmul_width::<f64>(
					&par,
					info_s.flops_prefix_sum[4],
					4,
				) >= 2
			);
			sparse_sparse_matmul_numeric(
				SparseColMatMut::new(sym_s.rb(), &mut got_s),
				Accum::Replace,
				a_w.rb(),
				b_skew.rb(),
				1.0,
				&info_s,
				par,
				MemStack::new(&mut buf_s),
			);
		});
		assert!(got_s.len() == want_s.len());
		for (&g, &w) in got_s.iter().zip(&want_s) {
			assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0));
		}

		// Empty product (`n = 0`) and zero-nnz product (`n > 0`, `flops = 0`)
		// do not touch uninitialized workspace bytes.
		let empty_b =
			SparseColMat::<usize, f64>::try_new_from_triplets(k, 0, &[])
				.unwrap();
		let c_empty = crate::team::with_team(4, |par| {
			sparse_sparse_matmul(a.rb(), empty_b.rb(), 1.0, par)
		})
		.unwrap();
		assert!(c_empty.nrows() == m && c_empty.ncols() == 0);

		let zero_b =
			SparseColMat::<usize, f64>::try_new_from_triplets(k, 4, &[])
				.unwrap();
		let (sym_z, info_z) =
			sparse_sparse_matmul_symbolic(a.symbolic(), zero_b.symbolic())
				.unwrap();
		let mut val_z = alloc::vec![0.0f64; sym_z.row_idx().len()];
		poison(&mut buf);
		crate::team::with_team(4, |par| {
			sparse_sparse_matmul_numeric(
				SparseColMatMut::new(sym_z.rb(), &mut val_z),
				Accum::Replace,
				a.rb(),
				zero_b.rb(),
				1.0,
				&info_z,
				par,
				MemStack::new(&mut buf),
			);
		});
		assert!(val_z.is_empty());
	}

	/// Parallel sparse-sparse product with per-worker zeroing agrees with
	/// sequential within dtype tolerance across all four native scalar types
	/// and both accumulation modes on poisoned scratch buffers, and is
	/// bitwise repeatable at a pinned team width.
	#[test]
	fn sparse_matmul_parallel_matches_sequential_all_dtypes() {
		fn check<T: ComplexField>(
			tol: f64,
			from: impl Fn(f64, f64) -> T + Copy,
		) {
			let n = 2500usize;
			let triplets: alloc::vec::Vec<_> = (0..n)
				.flat_map(|j| {
					(0..6).map(move |t| {
						let i = (j * 11 + t * 97) % n;
						let re = ((i + 3 * j + t) % 19) as f64 / 19.0 - 0.5;
						let im = ((2 * i + j + 5 * t) % 17) as f64 / 17.0 - 0.5;
						Triplet::new(i, j, from(re, im))
					})
				})
				.collect();
			let a = SparseColMat::<usize, T>::try_new_from_triplets(
				n, n, &triplets,
			)
			.unwrap();
			let (sym, info) =
				sparse_sparse_matmul_symbolic(a.symbolic(), a.symbolic())
					.unwrap();
			let alpha = from(1.25, -0.5);
			let tol_r = from_f64::<T::Real>(tol);
			let one_r = one::<T::Real>();
			for beta in [Accum::Replace, Accum::Add] {
				let init: alloc::vec::Vec<T> = (0..sym.row_idx().len())
					.map(|idx| from((idx % 7) as f64 * 0.1, -0.2))
					.collect();
				let mut want = init.clone();
				let mut buf_seq = MemBuffer::new(
					sparse_sparse_matmul_numeric_scratch::<usize, T>(
						sym.rb(),
						ParShape::Seq,
					),
				);
				buf_seq.fill(core::mem::MaybeUninit::new(0xFFu8));
				sparse_sparse_matmul_numeric(
					SparseColMatMut::new(sym.rb(), &mut want),
					beta,
					a.rb(),
					a.rb(),
					alpha.copy(),
					&info,
					Par::Seq,
					MemStack::new(&mut buf_seq),
				);
				for width in [3usize, 4] {
					let mut got = init.clone();
					let mut got_repeat = init.clone();
					let mut buf =
						MemBuffer::new(temp_mat_scratch::<T>(n, width));
					buf.fill(core::mem::MaybeUninit::new(0xFFu8));
					crate::team::with_team(width, |mut par| {
						assert!(
							sparse_sparse_matmul_width::<T>(
								&par,
								info.flops_prefix_sum[n],
								n,
							) >= 2
						);
						sparse_sparse_matmul_numeric(
							SparseColMatMut::new(sym.rb(), &mut got),
							beta,
							a.rb(),
							a.rb(),
							alpha.copy(),
							&info,
							par.reborrow(),
							MemStack::new(&mut buf),
						);
						buf.fill(core::mem::MaybeUninit::new(0xFFu8));
						sparse_sparse_matmul_numeric(
							SparseColMatMut::new(sym.rb(), &mut got_repeat),
							beta,
							a.rb(),
							a.rb(),
							alpha.copy(),
							&info,
							par,
							MemStack::new(&mut buf),
						);
					});
					// Repeatability at the same pinned team width is bitwise exact.
					assert!(got == got_repeat);
					// Agreement with `Par::Seq` uses dtype tolerance (`docs/reproducibility.md`).
					assert!(got.len() == want.len());
					for (g, w) in got.iter().zip(&want) {
						let diff = (g - w).abs();
						let bound = &tol_r * w.abs().fmax(one_r.copy());
						assert!(diff <= bound);
					}
				}
			}
		}
		check::<f32>(1e-5, |re, _| re as f32);
		check::<f64>(1e-12, |re, _| re);
		check::<c32>(1e-5, |re, im| c32::new(re as f32, im as f32));
		check::<c64>(1e-12, c64::new);
	}

	/// Trailing zero-flop columns with stored destination sentinels in a skewed parallel
	/// sparse-sparse product directly exercise the zero-flop worker branch: `Accum::Replace`
	/// clears stored sentinels, `Accum::Add` preserves them verbatim, the result agrees with
	/// `Par::Seq` within tolerance, and repeated runs at a pinned team width are bitwise
	/// identical (colmat-rs#43, `docs/reproducibility.md`).
	#[test]
	fn sparse_matmul_trailing_empty_cols_replace_and_add() {
		let m = 512usize;
		let n = 64usize;
		// Concentrate all product flops in column 0 (`64 * 512 = 32_768` flops, well above
		// the parallel floor on every host class) so columns `1..n` have 0 flops and the
		// trailing worker enters the zero-flop branch.
		let a_triplets: alloc::vec::Vec<_> = (0..n)
			.flat_map(|j| {
				(0..m).map(move |i| {
					Triplet::new(
						i,
						j,
						(((j * 3 + i * 5) % 19) as f64) / 7.0 - 1.25,
					)
				})
			})
			.collect();
		let a = SparseColMat::<usize, f64>::try_new_from_triplets(
			m, n, &a_triplets,
		)
		.unwrap();
		let b_triplets: alloc::vec::Vec<_> = (0..n)
			.map(|k| Triplet::new(k, 0, (((k * 5 + 3) % 13) as f64) / 3.0 + 0.5))
			.collect();
		let b = SparseColMat::<usize, f64>::try_new_from_triplets(
			n, n, &b_triplets,
		)
		.unwrap();
		let (sym, info) =
			sparse_sparse_matmul_symbolic(a.symbolic(), b.symbolic()).unwrap();
		assert!(info.flops_prefix_sum[1] > 0.0);
		assert!(info.flops_prefix_sum[n] == info.flops_prefix_sum[1]);

		// Build a destination pattern that contains the symbolic product in column 0 plus
		// stored sentinel entries in every trailing zero-flop column `1..n`.
		let mut dst_triplets: alloc::vec::Vec<_> = sym
			.row_idx_of_col(0)
			.map(|i| Triplet::new(i, 0usize, 0.0f64))
			.collect();
		for j in 1..n {
			for t in 0..4usize {
				dst_triplets.push(Triplet::new((j * 13 + t * 29) % m, j, 0.0));
			}
		}
		let dst_template =
			SparseColMat::<usize, f64>::try_new_from_triplets(
				m,
				n,
				&dst_triplets,
			)
			.unwrap();
		let dst_sym = dst_template.symbolic();

		for beta in [Accum::Replace, Accum::Add] {
			// Strictly nonzero sentinels everywhere so clearing vs preserving is observable.
			let init: alloc::vec::Vec<f64> = (0..dst_sym.row_idx().len())
				.map(|i| ((i % 11) as f64) + 1.25)
				.collect();
			let mut want = init.clone();
			let mut buf_seq = MemBuffer::new(
				sparse_sparse_matmul_numeric_scratch::<usize, f64>(
					dst_sym,
					ParShape::Seq,
				),
			);
			buf_seq.fill(core::mem::MaybeUninit::new(0xFFu8));
			sparse_sparse_matmul_numeric(
				SparseColMatMut::new(dst_sym, &mut want),
				beta,
				a.rb(),
				b.rb(),
				1.5,
				&info,
				Par::Seq,
				MemStack::new(&mut buf_seq),
			);
			let mut got1 = init.clone();
			let mut got2 = init.clone();
			let mut buf = MemBuffer::new(temp_mat_scratch::<f64>(m, 4));
			crate::team::with_team(4, |mut par| {
				assert!(
					sparse_sparse_matmul_width::<f64>(
						&par,
						info.flops_prefix_sum[n],
						n,
					) >= 2
				);
				buf.fill(core::mem::MaybeUninit::new(0xFFu8));
				sparse_sparse_matmul_numeric(
					SparseColMatMut::new(dst_sym, &mut got1),
					beta,
					a.rb(),
					b.rb(),
					1.5,
					&info,
					par.reborrow(),
					MemStack::new(&mut buf),
				);
				buf.fill(core::mem::MaybeUninit::new(0xFFu8));
				sparse_sparse_matmul_numeric(
					SparseColMatMut::new(dst_sym, &mut got2),
					beta,
					a.rb(),
					b.rb(),
					1.5,
					&info,
					par,
					MemStack::new(&mut buf),
				);
			});
			// Bitwise repeatability at the pinned team width.
			assert!(
				got1.iter()
					.map(|x| x.to_bits())
					.eq(got2.iter().map(|x| x.to_bits())),
				"beta = {beta:?} not bitwise repeatable"
			);
			// Agreement with `Par::Seq` uses tolerance (`docs/reproducibility.md`).
			assert!(got1.len() == want.len());
			for (&g, &w) in got1.iter().zip(&want) {
				assert!(
					(g - w).abs() <= 1e-12 * w.abs().max(1.0),
					"beta = {beta:?}"
				);
			}
			// Direct sentinel verification in the zero-flop columns `1..n`.
			for j in 1..n {
				let range = dst_sym.col_range(j);
				assert!(!range.is_empty());
				for idx in range {
					match beta {
						Accum::Replace => {
							assert!(
								got1[idx].to_bits() == 0.0f64.to_bits(),
								"zero-flop Replace did not clear sentinel in col {j}"
							);
						},
						Accum::Add => {
							assert!(
								got1[idx].to_bits() == init[idx].to_bits(),
								"zero-flop Add did not preserve sentinel in col {j}"
							);
						},
					}
				}
			}
		}
	}
}

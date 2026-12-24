pub use super::super::no_pivoting::factor::recommended_block_size;
use crate::assert;
use crate::internal_prelude::*;
use crate::perm::swap_cols_idx;
use crate::utils::cost::{ParThreshold, rate};
use crate::utils::thread::with_width;
use linalg::householder::{self, HouseholderInfo};
use pulp::Simd;
/// Most columns that one pass of [`update_mat_and_dot_simd`] updates. More columns save loads of
/// the two source vectors but add memory streams. Measured on AVX2 against one column: four are
/// 1.03 to 1.67 times as fast, six are no faster than four for real scalars, and eight fall to
/// half the speed of one when the leading dimension is a multiple of 4096 bytes, where ten
/// streams compete for the eight ways of one L1 set. Not measured with 32 registers, where more
/// would fit. The table is in `docs/worklogs/2026-12-24-colpiv-qr-columns-per-pass-469.md`.
const MAX_COLUMNS: usize = 4;
/// Columns per pass with `registers` SIMD registers: [`MAX_COLUMNS`] when they fit, else one.
///
/// A real pass holds an element of `A10`, of `B10` and of the updated column, and one accumulator
/// per column. A complex multiply-add takes one operand split into real and imaginary parts, so
/// `A10` and `B10` take two registers each. It also takes the updated element with the two parts
/// swapped, and that register becomes the new accumulator while the old one is still read: two
/// per column. The coefficients are not counted: they do not change during the pass, so on x86
/// the multiply-add can read them from memory, and with 32 registers they fit as well.
const fn columns_per_pass(registers: usize, is_real: bool) -> usize {
	let (shared, per_column) = if is_real { (3, 1) } else { (5, 2) };
	if registers >= shared + per_column * MAX_COLUMNS {
		MAX_COLUMNS
	} else {
		1
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn update_mat_and_dot_simd<T: ComplexField>(
	norm: RowMut<'_, T>,
	dot: RowMut<'_, T>,
	B01: RowMut<'_, T>,
	B11: MatMut<'_, T, usize, usize, ContiguousFwd>,
	A10: ColRef<'_, T, usize, ContiguousFwd>,
	B10: ColRef<'_, T, usize, ContiguousFwd>,
	l: T,
	tau_inv: T::Real,
	align: usize,
) {
	struct Impl<'a, 'M, 'N, T: ComplexField> {
		norm: RowMut<'a, T, Dim<'N>>,
		dot: RowMut<'a, T, Dim<'N>>,
		B01: RowMut<'a, T, Dim<'N>>,
		B11: MatMut<'a, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		A10: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		B10: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		l: T,
		tau_inv: T::Real,
		align: usize,
	}
	impl<'M, 'N, T: ComplexField> pulp::WithSimd for Impl<'_, 'M, 'N, T> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
			let Self {
				mut norm,
				mut dot,
				B01: mut u,
				mut B11,
				A10,
				B10,
				l,
				ref tau_inv,
				align,
			} = self;
			let m = B11.nrows();
			let n = B11.ncols();
			let simd =
				SimdCtx::<'_, T, S>::new_align(T::simd_ctx(simd), m, align);
			let indices = simd.indices();
			let indices4 = simd.batch_indices::<4>();

			// Several columns per pass: a pass per column loads `A10` and `B10` again for each.
			let mut start = 0;
			if const {
				columns_per_pass(S::REGISTER_COUNT, T::IS_REAL) == MAX_COLUMNS
			} {
				while start + MAX_COLUMNS <= *n {
					let mut js = [n.idx(start); MAX_COLUMNS];
					let mut rhs = [simd.zero(); MAX_COLUMNS];
					let mut acc = [simd.zero(); MAX_COLUMNS];
					for c in 0..MAX_COLUMNS {
						js[c] = n.idx(start + c);
						rhs[c] = simd.splat(&dot[js[c]]);
					}
					simd_iter!(for i in [indices] {
						let lhs0 = simd.read(A10, i);
						let lhs1 = simd.read(B10, i);
						for c in 0..MAX_COLUMNS {
							let mut dst0 = simd.read(B11.rb().col(js[c]), i);
							dst0 = simd.mul_add(lhs0, rhs[c], dst0);
							acc[c] = simd.conj_mul_add(lhs1, dst0, acc[c]);
							simd.write(B11.rb_mut().col_mut(js[c]), i, dst0);
						}
					});
					for c in 0..MAX_COLUMNS {
						let j = js[c];
						let tmp = &u[j] + &l * &dot[j];
						let d0 =
							(&tmp + simd.reduce_sum(acc[c])).mul_real(-tau_inv);
						u[j] = tmp + &d0;
						dot[j] = d0;
						norm[j] =
							(norm[j].abs2() - u[j].abs2()).sqrt().to_cplx();
					}
					start += MAX_COLUMNS;
				}
			}
			// the columns left over
			for j in n.indices().skip(start) {
				let b0 = dot[j].copy();
				let rhs0 = simd.splat(&b0);
				let mut acc = [simd.zero(); 4];
				simd_iter!(for (IDX, i) in [indices4; 4] {
					let lhs0 = simd.read(A10, i);
					let lhs1 = simd.read(B10, i);
					let mut dst0 = simd.read(B11.rb().col(j), i);
					dst0 = simd.mul_add(lhs0, rhs0, dst0);
					acc[IDX] = simd.conj_mul_add(lhs1, dst0, acc[IDX]);
					simd.write(B11.rb_mut().col_mut(j), i, dst0);
				});
				let acc = simd
					.add(simd.add(acc[0], acc[2]), simd.add(acc[1], acc[3]));
				let tmp = &u[j] + &l * b0;
				let d0 = (&tmp + simd.reduce_sum(acc)).mul_real(-tau_inv);
				u[j] = tmp + &d0;
				dot[j] = d0;
				norm[j] = (norm[j].abs2() - u[j].abs2()).sqrt().to_cplx();
			}
		}
	}
	with_dim!(M, B11.nrows());
	with_dim!(N, B11.ncols());
	dispatch!(
		Impl {
			norm: norm.as_col_shape_mut(N),
			dot: dot.as_col_shape_mut(N),
			B01: B01.as_col_shape_mut(N),
			B11: B11.as_shape_mut(M, N),
			A10: A10.as_row_shape(M),
			B10: B10.as_row_shape(M),
			l,
			tau_inv,
			align
		},
		Impl,
		T
	)
}
/// $QR$ factorization with column pivoting tuning parameters
///
/// # Rank truncation
///
/// `max_rank`, `abs_tol` and `rel_tol` are all `None` by default, and then the
/// factorization runs to `min(m, n)` exactly as without them and reports
/// `rank = min(m, n)`. Setting any of them reports the number of accepted pivots in
/// [`ColPivQrInfo::rank`]:
///
/// - `max_rank = Some(r)`: only the first `r` steps are factored (clamped to `min(m, n)`),
///   and the remaining steps' trailing updates are skipped, so the work is `O(m n r)`
///   instead of `O(m n min(m, n))`. Rows `0..r` of the stored factor are the full
///   factorization's first `r` rows, and the `(m - r) x (n - r)` block below them is the
///   Schur complement after those steps.
/// - `abs_tol`, `rel_tol`: the pivot of step `k` is accepted while
///   `|R[k, k]| > max(abs_tol, rel_tol * |R[0, 0]|)`, where `|.|` is the modulus and an
///   absent tolerance counts as `0`; `rank` is the index of the first rejected diagonal
///   entry. `rel_tol` is measured against the **first** diagonal entry `R[0, 0]`, **not**
///   against the previous one. Column pivoting picks the largest remaining column norm at
///   every step, so this diagonal test is rank-revealing only up to that rule (LAPACK's
///   `xgeqp3` + `xlaic1` estimate is incremental); the tolerance is checked on the computed
///   factor, so it does not shorten the factorization; only `max_rank` does.
/// - Non-finite input: if the matrix holds a NaN or an infinity, the tolerances are
///   ignored and `rank` is `min(m, n)` capped by `max_rank`, so a non-finite entry never
///   shows up as a truncated rank. A NaN diagonal entry is never rejected, and a tolerance
///   is ignored when the threshold itself is not finite.
///
/// On `rank = r`: the first `r` entries of the permutation are the selected columns,
/// `R[:r, :]` (with everything below its diagonal zero) and the first `r` reflectors are
/// the rank-`r` factorization. The solve, inverse and reconstruct routines of this module
/// assume the full factorization and must not be given a truncated one.
#[derive(Copy, Clone, Debug)]
pub struct ColPivQrParams {
	/// threshold at which blocking algorithms should be disabled
	pub blocking_threshold: usize,
	/// floor of the parallel regions: [`ParThreshold::Derived`] (the default) runs a step in
	/// parallel when its serial time pays for one section; [`ParThreshold::Fixed`] counts
	/// elements of the trailing block `(m-k-1)*(n-k-1)`
	pub par_threshold: ParThreshold,
	/// factor at most this many steps (see
	/// [rank truncation](ColPivQrParams#rank-truncation))
	pub max_rank: Option<usize>,
	/// absolute diagonal tolerance (see [rank truncation](ColPivQrParams#rank-truncation))
	pub abs_tol: Option<f64>,
	/// diagonal tolerance relative to the first one (see
	/// [rank truncation](ColPivQrParams#rank-truncation))
	pub rel_tol: Option<f64>,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: ComplexField> Auto<T> for ColPivQrParams {
	#[inline]
	fn auto() -> Self {
		Self {
			blocking_threshold: 48 * 48,
			par_threshold: ParThreshold::Derived,
			max_rank: None,
			abs_tol: None,
			rel_tol: None,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
#[allow(clippy::needless_range_loop)]
// index loop kept as written: the body indexes parallel buffers and strided views
#[track_caller]
fn qr_in_place_unblocked<'out, I: Index, T: ComplexField>(
	A: MatMut<'_, T>,
	H: RowMut<'_, T>,
	col_perm: &'out mut [I],
	col_perm_inv: &'out mut [I],
	par: Par,
	stack: &mut MemStack,
	params: Spec<ColPivQrParams, T>,
) -> (ColPivQrInfo, PermRef<'out, I>) {
	let m = A.nrows();
	let n = A.ncols();
	let size = H.ncols();
	let params = params.config;
	// a non-finite input switches the tolerances off (see the params' rank truncation
	// section), and `max_rank` factors only the leading `r` steps
	let has_tol = params.abs_tol.is_some() || params.rel_tol.is_some();
	let reveal = has_tol && A.rb().is_all_finite();
	let steps = params.max_rank.map_or(size, |r| Ord::min(r, size));
	let mut A = A;
	let mut H = H;
	let mut par = par;
	// `Never` keeps the whole call sequential (the steps decide their own width otherwise)
	if matches!(params.par_threshold, ParThreshold::Never) {
		par = Par::Seq;
	}
	assert!(size == Ord::min(m, n));
	for j in 0..n {
		col_perm[j] = I::truncate(j);
	}
	let mut n_trans = 0;
	'main: {
		if size == 0 {
			break 'main;
		}
		let (mut dot, stack) = temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let (mut norm, stack) = temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let _ = stack;
		let mut dot = dot.as_mat_mut().col_mut(0).transpose_mut();
		let mut norm = norm.as_mat_mut().col_mut(0).transpose_mut();
		let mut best = zero();
		let threshold = &eps::<T::Real>().sqrt();
		for j in 0..n {
			let val = A.rb().col(j).norm_l2();
			norm[j] = val.to_cplx();
			if val > best {
				best = val;
			}
		}
		// scaling by the largest column norm keeps the reduction in range; a zero
		// matrix has nothing to scale, and LAPACK's `dlarfg` makes an all-zero column
		// the identity reflector rather than a division by its norm.
		let scale_fwd = &(if best > zero() { best.copy() } else { one() });
		let scale_bwd = &scale_fwd.recip();
		zip!(A.rb_mut()).for_each(|unzip!(a)| *a = a.mul_real(scale_bwd));
		for j in 0..n {
			norm[j] = (norm[j].real() * scale_bwd).to_cplx();
		}
		best *= scale_bwd;
		let mut best_threshold = best * threshold;
		// the width the previous step's decision chose: it also covers the product that the
		// next step opens with when the update was not delayed
		let mut width = par.degree();
		'unscale: {
			for k in 0..steps {
				let mut new_best = zero::<T::Real>();
				let mut best_col = k;
				for j in k..n {
					let val = norm[j].real();
					if val > new_best {
						new_best = val;
						best_col = j;
					}
				}
				let delayed_update = T::SIMD_CAPABILITIES.is_simd()
					&& A.row_stride() == 1
					&& k > 0 && new_best >= best_threshold;
				if k > 0 && !delayed_update {
					let (_, _, A10, mut A11) = A.rb_mut().split_at_mut(k, k);
					let dot = dot.rb().get(k..);
					let A10 = A10.rb().col(k - 1);
					with_width(par.reborrow(), width, |par| {
						linalg::matmul::matmul(
							A11.rb_mut(),
							Accum::Add,
							A10,
							dot,
							one(),
							par,
						);
					});
					best = zero();
					for j in k..n {
						let val = A11.rb().col(j - k).norm_l2();
						norm[j] = val.to_cplx();
						if val > best {
							best = val;
							best_col = j;
						}
					}
					best_threshold = best * threshold;
				}
				if best_col != k {
					n_trans += 1;
					col_perm.as_mut().swap(best_col, k);
					swap_cols_idx(A.rb_mut(), best_col, k);
					swap_cols_idx(dot.rb_mut().as_mat_mut(), best_col, k);
					swap_cols_idx(norm.rb_mut().as_mat_mut(), best_col, k);
				}
				let (_, _, A10, mut A11) = A.rb_mut().split_at_mut(k, k);
				let A10 = A10.rb();
				let dot0 = dot.rb_mut().get_mut(k..);
				let (mut B00, B01, B10, mut B11) =
					A11.rb_mut().split_at_mut(1, 1);
				let B00 = &mut B00[(0, 0)];
				let mut B01 = B01.row_mut(0);
				let mut B10 = B10.col_mut(0);
				let l = if delayed_update {
					let A10 = A10.col(k - 1);
					A10[0].copy()
				} else {
					zero()
				};
				let r = dot0[0].copy();
				let mut dot = dot.rb_mut().get_mut(k + 1..);
				let mut norm = norm.rb_mut().get_mut(k + 1..);
				if delayed_update {
					let A10 = A10.col(k - 1).get(1..);
					*B00 += &l * &r;
					zip!(B10.rb_mut(), A10).for_each(|unzip!(x, y)| {
						*x += &r * y;
					});
				}
				let HouseholderInfo { tau, .. } =
					householder::make_qr_householder(B00, B10.rb_mut(), None);
				let tau_inv = &tau.recip();
				H[k] = tau.to_cplx();
				// the last step of the full factorization has nothing left to update;
				// a truncated one stops after this step's update instead (below), so
				// its rows are the full factorization's first `steps` rows
				if k + 1 == size {
					if delayed_update {
						zip!(B01.rb_mut(), dot.rb()).for_each(
							|unzip!(x, y)| {
								*x += &l * y;
							},
						);
					}
					break 'unscale;
				}
				// One section per step: the fused update of the trailing block and the
				// norms (or, without the delayed update, the product, which the same
				// decision covers); the unit is an element of the trailing block.
				width = params.par_threshold.region_width::<T>(
					&par,
					(m - k - 1) * (n - k - 1),
					rate::qr_col_pivot(),
					1,
				);
				if delayed_update {
					let A10 = A10.col(k - 1).get(1..);
					with_width(par.reborrow(), width, |par| match par {
						Par::Seq => {
							update_mat_and_dot_simd(
								norm.rb_mut(),
								dot.rb_mut(),
								B01.rb_mut(),
								B11.rb_mut().try_as_col_major_mut().unwrap(),
								A10.try_as_col_major().unwrap(),
								B10.rb().try_as_col_major().unwrap(),
								l.copy(),
								tau_inv.copy(),
								simd_align(k + 1),
							);
						},
						#[cfg(feature = "rayon")]
						_ => {
							use rayon::prelude::*;
							// whole passes for every thread, so that only the last one has
							// columns left over
							let n = B11.ncols();
							let chunk = n
								.msrv_div_ceil(MAX_COLUMNS)
								.msrv_div_ceil(par.degree())
								* MAX_COLUMNS;
							let norm = norm.rb_mut().as_mat_mut();
							let dot = dot.rb_mut().as_mat_mut();
							let B01 = B01.rb_mut().as_mat_mut();
							crate::utils::thread::for_each(
								par,
								n.msrv_div_ceil(chunk),
								norm.par_col_chunks_mut(chunk)
									.zip(dot.par_col_chunks_mut(chunk))
									.zip(B01.par_col_chunks_mut(chunk))
									.zip(
										B11.rb_mut().par_col_chunks_mut(chunk),
									),
								|(((norm, dot), B01), B11)| {
									update_mat_and_dot_simd(
										norm.row_mut(0),
										dot.row_mut(0),
										B01.row_mut(0),
										B11.try_as_col_major_mut().unwrap(),
										A10.try_as_col_major().unwrap(),
										B10.rb().try_as_col_major().unwrap(),
										l.copy(),
										tau_inv.copy(),
										simd_align(k + 1),
									);
								},
							);
						},
					});
				} else {
					dot.copy_from(B01.rb());
					with_width(par.reborrow(), width, |par| {
						linalg::matmul::matmul(
							dot.rb_mut(),
							Accum::Add,
							B10.rb().adjoint(),
							B11.rb(),
							one(),
							par,
						);
					});
					zip!(B01.rb_mut(), dot.rb_mut(), norm.rb_mut()).for_each(
						|unzip!(a, dot, norm)| {
							*dot = -dot.mul_real(tau_inv);
							*a += &*dot;
							*norm = (norm.abs2() - a.abs2()).sqrt().to_cplx();
						},
					);
				}
				// the truncated factorization has factored its last step: the steps
				// below would only update the block this one just wrote
				if k + 1 == steps {
					break 'unscale;
				}
			}
		}
		zip!(A.rb_mut()).for_each_triangular_upper(
			linalg::zip::Diag::Include,
			|unzip!(a)| *a = a.mul_real(scale_fwd),
		);
	}
	for j in 0..n {
		col_perm_inv[col_perm[j].zx()] = I::truncate(j);
	}
	// the diagonal of the unscaled factor, with the tolerances of the first step
	let mut rank = steps;
	if reveal && steps > 0 {
		let threshold = linalg::lu::rank_threshold::<T>(
			params.abs_tol,
			params.rel_tol,
			&A[(0, 0)].abs(),
		);
		if let Some(k) = (0..steps).find(|&k| {
			linalg::lu::rank_rejects::<T>(&A[(k, k)].abs(), &threshold)
		}) {
			rank = k;
		}
	}
	(
		ColPivQrInfo {
			transposition_count: n_trans,
			rank,
		},
		unsafe { PermRef::new_unchecked(col_perm, col_perm_inv, n) },
	)
}
/// computes the layout of required workspace for performing a qr decomposition
/// with column pivoting
pub fn qr_in_place_scratch<I: Index, T: ComplexField>(
	nrows: usize,
	ncols: usize,
	block_size: usize,
	par: ParShape,
	params: Spec<ColPivQrParams, T>,
) -> StackReq {
	let _ = nrows;
	let _ = ncols;
	let _ = par;
	let _ = block_size;
	let _ = &params;
	linalg::temp_mat_scratch::<T>(ncols, 2)
}
/// information about the resulting $QR$ factorization.
///
/// The type is `#[non_exhaustive]`, so a later version can add a field without breaking
/// callers that only read the ones they need.
#[derive(Copy, Clone, Debug)]
#[non_exhaustive]
pub struct ColPivQrInfo {
	/// number of transpositions that were performed, can be used to compute
	/// the determinant of $P$.
	pub transposition_count: usize,
	/// number of accepted steps: `min(m, n)` unless a
	/// [rank truncation](ColPivQrParams#rank-truncation) option is set
	pub rank: usize,
}
#[track_caller]
pub fn qr_in_place<'out, I: Index, T: ComplexField>(
	A: MatMut<'_, T>,
	Q_coeff: MatMut<'_, T>,
	col_perm: &'out mut [I],
	col_perm_inv: &'out mut [I],
	mut par: Par,
	stack: &mut MemStack,
	params: Spec<ColPivQrParams, T>,
) -> (ColPivQrInfo, PermRef<'out, I>) {
	// Row-major input: the pivot search walks every one of the `n` columns of
	// length `m` (`for j in 0..n { A.col(j).norm_l2() }`, and again per step when
	// the incremental-norm path is closed), and that path is column-major only --
	// it is gated on `A.row_stride() == 1` and unwraps a column-major view. So a
	// row-major matrix touches `m * n` cache lines where the copy below moves
	// `m * n` elements contiguously twice, on every shape rather than only on the
	// tall ones. Factor a column-major copy and write the factor back, which is
	// what LAPACK's row-major interface pays internally; the arithmetic is the
	// copy's, so the factor, the `tau` matrix and the permutations are the
	// column-major ones.
	let mut A = A;
	// `Never` keeps the whole call sequential, the compact-factor upgrade included
	if matches!(params.config.par_threshold, ParThreshold::Never) {
		par = Par::Seq;
	}
	if A.row_stride().unsigned_abs() != 1
		&& A.nrows() > 1
		&& A.ncols() > 1
		&& linalg::row_major_copy_pays(A.nrows(), A.ncols())
	{
		let (m, n) = A.shape();
		let mut work = linalg::column_major_copy(A.rb(), par.reborrow());
		let mut work = MatMut::from_column_major_slice_mut(&mut work, m, n);
		let ret = qr_in_place(
			work.rb_mut(),
			Q_coeff,
			col_perm,
			col_perm_inv,
			par.reborrow(),
			stack,
			params,
		);
		linalg::copy_across_layouts(A, work.rb(), par);
		return ret;
	}
	let mut H = Q_coeff;
	let size = H.ncols();
	let block_size = H.nrows();
	let ret = qr_in_place_unblocked(
		A.rb_mut(),
		H.rb_mut().row_mut(0),
		col_perm,
		col_perm_inv,
		par.reborrow(),
		stack,
		params,
	);
	// a truncated factorization computed only the first `steps` reflectors, so the
	// conversion below stops there: the compact form of a reflector that was not
	// computed would read the caller's buffer as if it held one
	let steps = params.config.max_rank.map_or(size, |r| Ord::min(r, size));
	let mut j = 0;
	while j < steps {
		let block_size = Ord::min(block_size, steps - j);
		let mut H = H
			.rb_mut()
			.subcols_mut(j, block_size)
			.subrows_mut(0, block_size);
		for j in 0..block_size {
			H[(j, j)] = H[(0, j)].copy();
		}
		let A = A.rb().get(j.., j..j + block_size);
		householder::upgrade_householder_factor(
			H.rb_mut(),
			A,
			block_size,
			1,
			par.reborrow(),
		);
		j += block_size;
	}
	ret
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use crate::{Mat, assert, c32, c64};
	use dyn_stack::MemBuffer;
	#[test]
	fn test_unblocked_qr() {
		let rng = &mut StdRng::seed_from_u64(0);
		let mut run = |mut par: Par<'_>| {
			let par_shape = par.shape();
			for n in [2, 3, 4, 8, 16, 24, 32, 128, 255] {
				let bs = 15;
				let approx_eq = CwiseMat(ApproxEq {
					abs_tol: 1e-10,
					rel_tol: 1e-10,
				});
				let A = CwiseMatDistribution {
					nrows: n,
					ncols: n,
					dist: ComplexDistribution::new(
						StandardNormal,
						StandardNormal,
					),
				}
				.rand::<Mat<c64>>(rng);
				let A = A.as_ref();
				let mut QR = A.cloned();
				let mut H = Mat::zeros(bs, n);
				let col_perm = &mut *vec![0usize; n];
				let col_perm_inv = &mut *vec![0usize; n];
				let q = qr_in_place(
					QR.as_mut(),
					H.as_mut(),
					col_perm,
					col_perm_inv,
					par.reborrow(),
					MemStack::new(&mut MemBuffer::new(qr_in_place_scratch::<
						usize,
						c64,
					>(
						n,
						n,
						bs,
						par_shape,
						default(),
					))),
					default(),
				)
				.1;
				let mut Q = Mat::<c64, _, _>::zeros(n, n);
				let mut R = QR.as_ref().cloned();
				for j in 0..n {
					Q[(j, j)] = c64::ONE;
				}
				householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
					QR.as_ref(),
					H.as_ref(),
					Conj::No,
					Q.as_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<c64>(n, bs, n),
					)),
				);
				for j in 0..n {
					for i in j + 1..n {
						R[(i, j)] = c64::ZERO;
					}
				}
				assert!(Q * R * q ~ A);
			}
			let n = 20;
			for m in [2, 3, 4, 8, 16, 24, 32, 128, 255] {
				let bs = 15;
				let size = Ord::min(m, n);
				let approx_eq = CwiseMat(ApproxEq {
					abs_tol: 1e-10,
					rel_tol: 1e-10,
				});
				let A = CwiseMatDistribution {
					nrows: m,
					ncols: n,
					dist: ComplexDistribution::new(
						StandardNormal,
						StandardNormal,
					),
				}
				.rand::<Mat<c64>>(rng);
				let A = A.as_ref();
				let mut QR = A.cloned();
				let mut H = Mat::zeros(bs, size);
				let col_perm = &mut *vec![0usize; n];
				let col_perm_inv = &mut *vec![0usize; n];
				let q = qr_in_place(
					QR.as_mut(),
					H.as_mut(),
					col_perm,
					col_perm_inv,
					par.reborrow(),
					MemStack::new(&mut MemBuffer::new(qr_in_place_scratch::<
						usize,
						c64,
					>(
						m,
						n,
						bs,
						par_shape,
						default(),
					))),
					default(),
				)
				.1;
				let mut Q = Mat::<c64, _, _>::zeros(m, m);
				let mut R = QR.as_ref().cloned();
				for j in 0..m {
					Q[(j, j)] = c64::ONE;
				}
				householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
					QR.as_ref().subcols(0, size),
					H.as_ref(),
					Conj::No,
					Q.as_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<c64>(m, bs, m),
					)),
				);
				for j in 0..n {
					for i in j + 1..m {
						R[(i, j)] = c64::ZERO;
					}
				}
				assert!(Q * R * q ~ A);
			}
		};
		run(Par::Seq);
		crate::team::with_team(8, run);
	}
	/// A nonempty zero matrix has a valid factorization -- zero `R` and a unitary `Q` --
	/// so scaling by the largest column norm must not divide by a zero pivot scale.
	#[test]
	fn zero_matrix_reconstructs() {
		// 64x64 crosses the blocking threshold, the rest keep the panel path short
		for (m, n) in [(1, 1), (3, 2), (8, 8), (64, 64)] {
			let run = |mut par: Par<'_>| {
				check_zero_matrix::<f32>(m, n, par.reborrow());
				check_zero_matrix::<c32>(m, n, par.reborrow());
				check_zero_matrix::<f64>(m, n, par.reborrow());
				check_zero_matrix::<c64>(m, n, par);
			};
			run(Par::Seq);
			crate::team::with_team(8, run);
		}
	}
	fn check_zero_matrix<T: ComplexField>(m: usize, n: usize, mut par: Par) {
		let par_shape = par.shape();
		let size = Ord::min(m, n);
		let bs = 15;
		let approx_eq = CwiseMat(ApproxEq {
			abs_tol: from_f64::<T::Real>(1e-10),
			rel_tol: from_f64::<T::Real>(1e-10),
		});
		let a = Mat::<T>::zeros(m, n);
		let a = a.as_ref();
		let mut QR = a.cloned();
		let mut H = Mat::<T>::zeros(bs, size);
		let col_perm = &mut *vec![0usize; n];
		let col_perm_inv = &mut *vec![0usize; n];
		let perm = qr_in_place(
			QR.as_mut(),
			H.as_mut(),
			col_perm,
			col_perm_inv,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				qr_in_place_scratch::<usize, T>(m, n, bs, par_shape, default()),
			)),
			default(),
		)
		.1;
		assert!(QR.as_ref().is_all_finite());
		assert!(QR.as_ref().norm_max() == zero::<T::Real>());
		let mut q = Mat::<T, _, _>::zeros(m, m);
		for j in 0..m {
			q[(j, j)] = one();
		}
		householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
			QR.as_ref().subcols(0, size),
			H.as_ref(),
			Conj::No,
			q.as_mut(),
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(
				householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(m, bs, m),
			)),
		);
		// `R` is exactly zero, so the factor itself stands for it -- which makes the
		// reconstruction true for any finite `Q`, so `Q`'s unitarity is checked separately
		assert!(
			(q.adjoint() * &q - Mat::<T>::identity(m, m)).norm_max()
				<= eps::<T::Real>() * from_f64::<T::Real>(32.0)
		);
		assert!(q * QR.as_ref() * perm ~ a);
	}

	fn random<T: ComplexField>(
		rng: &mut StdRng,
		m: usize,
		n: usize,
		new: fn(f64, f64) -> T,
	) -> Mat<T> {
		Mat::from_fn(m, n, |_, _| {
			new(rng.sample(StandardNormal), rng.sample(StandardNormal))
		})
	}
	#[test]
	fn columns_per_pass_fit_the_registers() {
		// SSE and AVX2 have 16 registers, AVX-512, NEON and wasm 32
		for registers in [16, 32] {
			assert!(columns_per_pass(registers, true) == MAX_COLUMNS);
			assert!(columns_per_pass(registers, false) == MAX_COLUMNS);
		}
		assert!(columns_per_pass(5 + 2 * MAX_COLUMNS - 1, false) == 1);
		assert!(columns_per_pass(3 + MAX_COLUMNS - 1, true) == 1);
	}
	/// One update against the same formulas entry by entry: every number of left over
	/// columns, heads, bodies and tails of every length, and nothing written outside the block.
	fn check_update<T: ComplexField>(new: fn(f64, f64) -> T) {
		let rng = &mut StdRng::seed_from_u64(1);
		let tol = &(eps::<T::Real>() * from_f64::<T::Real>(200.0));
		for n in 0..=2 * MAX_COLUMNS + 1 {
			for m in [1, 2, 3, 4, 7, 8, 15, 16, 17, 33, 70] {
				for first in 0..5 {
					// `A10`, `B10`, the block and a column that must stay as it is
					let mut a = random::<T>(rng, first + m + 1, n + 3, new);
					let before = a.clone();
					let l = new(0.3, -0.7);
					let tau_inv = from_f64::<T::Real>(0.6);
					let mut row = random::<T>(rng, n, 3, new);
					// norms that the downdate cannot make negative
					for j in 0..n {
						row[(j, 2)] = from_f64::<T>(1e3);
					}
					let (dot0, u0) =
						(row.col(0).to_owned(), row.col(1).to_owned());
					{
						let (src, dst) = a.as_mut().split_at_col_mut(2);
						let src = src.into_const().subrows(first, m);
						let block = dst.subrows_mut(first, m).subcols_mut(0, n);
						let (dot, rest) = row.as_mut().split_at_col_mut(1);
						let (u, norm) = rest.split_at_col_mut(1);
						update_mat_and_dot_simd(
							norm.col_mut(0).transpose_mut(),
							dot.col_mut(0).transpose_mut(),
							u.col_mut(0).transpose_mut(),
							block.try_as_col_major_mut().unwrap(),
							src.col(0).try_as_col_major().unwrap(),
							src.col(1).try_as_col_major().unwrap(),
							l.copy(),
							tau_inv.copy(),
							simd_align(first),
						);
					}
					let near = |x: &T, y: &T| {
						assert!(
							(x - y).abs()
								<= tol * &(one::<T::Real>() + y.abs())
						);
					};
					for j in 0..n {
						let mut sum = &u0[j] + &l * &dot0[j];
						let tmp = sum.copy();
						for i in first..first + m {
							let x = &before[(i, j + 2)]
								+ &before[(i, 0)] * &dot0[j];
							sum += before[(i, 1)].conj() * &x;
							near(&a[(i, j + 2)], &x);
							a[(i, j + 2)] = before[(i, j + 2)].copy();
						}
						let d = -sum.mul_real(&tau_inv);
						let u = tmp + &d;
						near(&row[(j, 0)], &d);
						near(&row[(j, 1)], &u);
						let norm = from_f64::<T::Real>(1e6) - u.abs2();
						near(&row[(j, 2)], &norm.sqrt().to_cplx());
					}
					assert!(a == before);
				}
			}
		}
	}
	#[test]
	fn update_matches_the_formulas_for_every_column_count() {
		check_update::<f32>(|x, _| x as f32);
		check_update::<f64>(|x, _| x);
		check_update::<c32>(|x, y| c32::new(x as f32, y as f32));
		check_update::<c64>(c64::new);
	}
	/// Reconstruction, the pivot order, and the `max_rank` prefix at the same thread count.
	fn check_factorization<T: ComplexField>(
		a: MatRef<'_, T>,
		mut par: Par<'_>,
		par_threshold: ParThreshold,
	) {
		let (m, n) = a.shape();
		let size = Ord::min(m, n);
		let bs = 4;
		let mut factor = |max_rank: Option<usize>| {
			let params = ColPivQrParams {
				par_threshold,
				max_rank,
				..<ColPivQrParams as Auto<T>>::auto()
			};
			let mut qr = a.to_owned();
			let mut h = Mat::<T>::zeros(bs, size);
			let (mut p, mut p_inv) = (vec![0usize; n], vec![0usize; n]);
			let scratch = qr_in_place_scratch::<usize, T>(
				m,
				n,
				bs,
				par.shape(),
				params.into(),
			);
			qr_in_place(
				qr.as_mut(),
				h.as_mut(),
				&mut p,
				&mut p_inv,
				par.reborrow(),
				MemStack::new(&mut MemBuffer::new(scratch)),
				params.into(),
			);
			(qr, h, p)
		};
		let (qr, h, p) = factor(None);
		let unit =
			&(eps::<T::Real>() * from_f64::<T::Real>(8.0 * (m + n) as f64));
		let mut r = Mat::<T>::zeros(m, n);
		r.as_mut().copy_from_triangular_upper(qr.as_ref());
		// a column's norm is downdated, so the pivot order is exact up to the rounding of the
		// squared norms, which is relative to the largest one
		let slack = unit * &r[(0, 0)].abs2();
		for k in 0..size {
			for j in k..n {
				let tail = r.col(j).subrows(k, Ord::min(j + 1, m) - k);
				assert!(tail.squared_norm_l2() <= r[(k, k)].abs2() + &slack);
			}
		}
		let scratch = householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(m, bs, n);
		householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
			qr.as_ref().subcols(0, size),
			h.as_ref(),
			Conj::No,
			r.as_mut(),
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(scratch)),
		);
		let permuted = Mat::from_fn(m, n, |i, j| a[(i, p[j])].copy());
		assert!((&r - &permuted).norm_l2() <= unit * &a.norm_l2());

		let steps = size / 2;
		let (cut, _, q) = factor(Some(steps));
		assert!(p[..steps] == q[..steps]);
		for j in 0..n {
			let same = p.iter().position(|&c| c == q[j]).unwrap();
			for i in 0..Ord::min(steps, j + 1) {
				assert!(cut[(i, j)] == qr[(i, same)]);
			}
		}
	}
	fn check_factorizations<T: ComplexField>(new: fn(f64, f64) -> T) {
		let rng = &mut StdRng::seed_from_u64(2);
		let mut inputs = vec![];
		let shapes = (1..=9).flat_map(|n| [(n, n), (40, n), (3, n)]).chain([
			(9, 40),
			(33, 33),
			(70, 50),
			(50, 71),
		]);
		for (m, n) in shapes {
			let a = random(rng, m, n, new);
			let k = Ord::min(m, n);
			let b = random(rng, k, n, new);
			// the singular values fall by 1e-20 over the short side
			let decaying = a.subcols(0, k)
				* Mat::from_fn(k, n, |i, j| {
					let s = 10f64.powf(-20.0 * i as f64 / k as f64);
					b[(i, j)].mul_real(from_f64::<T::Real>(s))
				});
			let rank = k.div_ceil(2);
			let deficient = a.subcols(0, rank) * b.subrows(0, rank);
			let mut holes = a.clone();
			for j in (1..n).step_by(2) {
				holes.col_mut(j).fill(zero());
			}
			inputs.extend([a, decaying, deficient, holes]);
		}
		for a in &inputs {
			check_factorization(a.as_ref(), Par::Seq, ParThreshold::Derived);
		}
		for threads in [2, 3, 8] {
			crate::team::with_team(threads, |mut par| {
				for a in &inputs {
					// every update of the trailing block on the team
					let threshold = ParThreshold::Fixed(0);
					check_factorization(a.as_ref(), par.reborrow(), threshold);
				}
			});
		}
	}
	#[test]
	fn factorizations_with_every_number_of_left_over_columns() {
		check_factorizations::<f32>(|x, _| x as f32);
		check_factorizations::<f64>(|x, _| x);
		check_factorizations::<c32>(|x, y| c32::new(x as f32, y as f32));
		check_factorizations::<c64>(c64::new);
	}
}

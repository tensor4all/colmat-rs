use crate::assert;
use crate::internal_prelude::*;
use crate::utils::cost::{ParThreshold, rate};
use crate::utils::thread::with_width;
use linalg::householder;
use linalg::matmul::triangular::BlockStructure;
use linalg::matmul::{self, dot};
/// tridiagonalization tuning parameters
#[derive(Copy, Clone, Debug)]
pub struct TridiagParams {
	/// floor of the parallel regions: [`ParThreshold::Derived`] (the default) runs a step in
	/// parallel when its serial time pays for two sections; [`ParThreshold::Fixed`] counts
	/// elements `rem*rem/2` of the triangle
	pub par_threshold: ParThreshold,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: ComplexField> Auto<T> for TridiagParams {
	fn auto() -> Self {
		Self {
			par_threshold: ParThreshold::Derived,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
/// computes the layout of the workspace required to compute a self-adjoint
/// matrix's tridiagonalization
pub fn tridiag_in_place_scratch<T: ComplexField>(
	dim: usize,
	par: ParShape,
	params: Spec<TridiagParams, T>,
) -> StackReq {
	_ = params;
	// `y`, `w` and `z` are scoped to the tridiagonal loop and the compact-factor upgrade runs
	// after it, so the two share the stack. The upgrade scratch covers the recommended block
	// size (`householder`'s row count in the callers); a taller `householder` falls back to the
	// upgrade's allocating path.
	let tail = StackReq::all_of(&[
		temp_mat_scratch::<T>(dim, 1).array(2),
		temp_mat_scratch::<T>(dim, par.degree()),
	]);
	let upgrade = householder::upgrade_householder_factor_scratch::<T>(
		linalg::qr::no_pivoting::factor::recommended_block_size::<T>(dim, dim),
		par.degree(),
	);
	StackReq::any_of(&[tail, upgrade])
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn tridiag_fused_op_simd<T: ComplexField>(
	A: MatMut<'_, T, usize, usize, ContiguousFwd>,
	y2: ColMut<'_, T, usize>,
	z2: ColMut<'_, T, usize, ContiguousFwd>,
	ry2: ColRef<'_, T, usize>,
	rz2: ColRef<'_, T, usize, ContiguousFwd>,
	u0: ColRef<'_, T, usize, ContiguousFwd>,
	u1: ColRef<'_, T, usize>,
	u2: ColRef<'_, T, usize>,
	v2: ColRef<'_, T, usize, ContiguousFwd>,
	f: T,
	align: usize,
) {
	struct Impl<'a, 'M, 'N, T: ComplexField> {
		A: MatMut<'a, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		y2: ColMut<'a, T, Dim<'N>>,
		z2: ColMut<'a, T, Dim<'M>, ContiguousFwd>,
		ry2: ColRef<'a, T, Dim<'N>>,
		rz2: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		u0: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		u1: ColRef<'a, T, Dim<'N>>,
		u2: ColRef<'a, T, Dim<'N>>,
		v2: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		f: T,
		align: usize,
	}
	impl<'a, 'M, 'N, T: ComplexField> pulp::WithSimd for Impl<'a, 'M, 'N, T> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				mut A,
				mut y2,
				mut z2,
				ry2,
				rz2,
				u0,
				u1,
				u2,
				v2,
				ref f,
				mut align,
			} = self;
			let simd = T::simd_ctx(simd);
			let (m, n) = A.shape();
			{
				let simd = SimdCtx::<T, S>::new_align(simd, m, align);
				simd_iter!(for i in [simd.indices()] {
					simd.write(z2.rb_mut(), i, simd.zero());
				});
			}
			for j in n.indices() {
				let i = m.idx_inc(*j);
				with_dim!(m, *m - *j);
				let simd = SimdCtx::<T, S>::new_align(simd, m, align);
				align -= 1;
				let mut A = A.rb_mut().col_mut(j).subrows_mut(i, m);
				let mut z = z2.rb_mut().subrows_mut(i, m);
				let rz = rz2.subrows(i, m);
				let ua = u0.subrows(i, m);
				let v = v2.subrows(i, m);
				let y = y2.rb_mut().at_mut(j);
				let ry = simd.splat(&(-&ry2[j]));
				let ub = simd.splat(&(-&u1[j]));
				let uc = simd.splat(&(f * &u2[j]));
				let mut acc = [simd.zero(); 4];
				simd_iter!(for (IDX, i) in [simd.batch_indices(); 4] {
					let mut a = simd.read(A.rb(), i);
					a = simd.conj_mul_add(ry, simd.read(ua, i), a);
					a = simd.conj_mul_add(ub, simd.read(rz, i), a);
					simd.write(A.rb_mut(), i, a);
					let tmp = simd.read(z.rb(), i);
					simd.write(z.rb_mut(), i, simd.mul_add(a, uc, tmp));
					acc[IDX] = simd.conj_mul_add(a, simd.read(v, i), acc[IDX]);
				});
				let acc0 = simd.add(acc[0], acc[1]);
				let acc2 = simd.add(acc[2], acc[3]);
				let acc0 = simd.add(acc0, acc2);
				let acc0 = simd.reduce_sum(acc0);
				let i0 = m.idx(0);
				*y = f * (acc0 - &A[i0] * &v[i0]);
			}
		}
	}
	with_dim!(M, A.nrows());
	with_dim!(N, A.ncols());
	dispatch!(
		Impl {
			A: A.as_shape_mut(M, N),
			y2: y2.as_row_shape_mut(N),
			z2: z2.as_row_shape_mut(M),
			ry2: ry2.as_row_shape(N),
			rz2: rz2.as_row_shape(M),
			u0: u0.as_row_shape(M),
			u1: u1.as_row_shape(N),
			u2: u2.as_row_shape(N),
			v2: v2.as_row_shape(M),
			f,
			align,
		},
		Impl,
		T
	)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn tridiag_fused_op<T: ComplexField>(
	A: MatMut<'_, T>,
	y2: ColMut<'_, T>,
	z2: ColMut<'_, T>,
	ry2: ColRef<'_, T>,
	rz2: ColRef<'_, T>,
	u0: ColRef<'_, T>,
	u1: ColRef<'_, T>,
	u2: ColRef<'_, T>,
	v2: ColRef<'_, T>,
	f: T,
	align: usize,
) {
	let mut A = A;
	let mut z2 = z2;
	if const { T::SIMD_CAPABILITIES.is_simd() } {
		if let (Some(A), Some(z2), Some(rz2), Some(u0), Some(v2)) = (
			A.rb_mut().try_as_col_major_mut(),
			z2.rb_mut().try_as_col_major_mut(),
			rz2.try_as_col_major(),
			u0.try_as_col_major(),
			v2.try_as_col_major(),
		) {
			tridiag_fused_op_simd(
				A, y2, z2, ry2, rz2, u0, u1, u2, v2, f, align,
			);
		} else {
			tridiag_fused_op_fallback(A, y2, z2, ry2, rz2, u0, u1, u2, v2, f);
		}
	} else {
		tridiag_fused_op_fallback(A, y2, z2, ry2, rz2, u0, u1, u2, v2, f);
	}
}
/// Adds each column in `srcs` into `dst` in order, using SIMD over contiguous
/// columns when available so partial reductions avoid per-column scalar traffic.
#[cfg(feature = "rayon")]
fn add_assign_cols<T: ComplexField>(
	mut dst: ColMut<'_, T>,
	srcs: &[ColRef<'_, T>],
) {
	if srcs.is_empty() || dst.nrows() == 0 {
		return;
	}
	if const { T::SIMD_CAPABILITIES.is_simd() } {
		if let Some(dst_cm) = dst.rb_mut().try_as_col_major_mut() {
			if srcs.iter().all(|s| s.row_stride() == 1) {
				struct Impl<'a, 'N, T: ComplexField> {
					dst: ColMut<'a, T, Dim<'N>, ContiguousFwd>,
					srcs: &'a [ColRef<'a, T>],
				}
				impl<T: ComplexField> pulp::WithSimd for Impl<'_, '_, T> {
					type Output = ();

					#[inline(always)]
					fn with_simd<S: pulp::Simd>(self, simd: S) {
						let Self { mut dst, srcs } = self;
						let n = dst.nrows();
						let simd =
							SimdCtx::<T, S>::new(T::simd_ctx(simd), n);
						let indices = simd.indices();
						let mut idx = 0;
						while idx + 4 <= srcs.len() {
							let s0 = srcs[idx]
								.as_row_shape(n)
								.try_as_col_major()
								.unwrap();
							let s1 = srcs[idx + 1]
								.as_row_shape(n)
								.try_as_col_major()
								.unwrap();
							let s2 = srcs[idx + 2]
								.as_row_shape(n)
								.try_as_col_major()
								.unwrap();
							let s3 = srcs[idx + 3]
								.as_row_shape(n)
								.try_as_col_major()
								.unwrap();
							simd_iter!(for i in [indices] {
								let mut y = simd.read(dst.rb(), i);
								y = simd.add(y, simd.read(s0, i));
								y = simd.add(y, simd.read(s1, i));
								y = simd.add(y, simd.read(s2, i));
								y = simd.add(y, simd.read(s3, i));
								simd.write(dst.rb_mut(), i, y);
							});
							idx += 4;
						}
						while idx < srcs.len() {
							let s0 = srcs[idx]
								.as_row_shape(n)
								.try_as_col_major()
								.unwrap();
							simd_iter!(for i in [indices] {
								let y = simd.add(
									simd.read(dst.rb(), i),
									simd.read(s0, i),
								);
								simd.write(dst.rb_mut(), i, y);
							});
							idx += 1;
						}
					}
				}
				with_dim!(N, dst_cm.nrows());
				dispatch!(
					Impl {
						dst: dst_cm.as_row_shape_mut(N),
						srcs,
					},
					Impl,
					T
				);
				return;
			}
		}
	}
	for &src in srcs {
		z!(dst.rb_mut(), src).for_each(|uz!(y, z)| *y += z);
	}
}
/// Test-only bitmask of the participants that executed a non-empty reduction slice, so a
/// regression that moved the reduction onto one participant fails the dispatch test.
#[cfg(test)]
static REDUCTION_PARTICIPANTS: core::sync::atomic::AtomicU64 =
	core::sync::atomic::AtomicU64::new(0);

/// Equal-active-work row boundary for the tridiagonal partial reduction.
///
/// Column `col` of `z2` is only active from row `first(col) = (1 - sqrt(1 - col/p)) * n2`,
/// so row `r = t * n2` has active column fraction `2t - t^2` and cumulative work
/// `W(t) = (3 t^2 - t^3) / 2`. Inverting `W(t) = tid / red` balances the non-zero adds
/// across threads; when `n2` is wide enough, interior boundaries snap to 64-byte cache-line
/// boundaries of `y2` so adjacent threads do not false-share `y2`.
#[cfg(feature = "rayon")]
fn tridiag_reduction_row_bound(
	tid: usize,
	red: usize,
	n2: usize,
	cl_elems: usize,
	align_off: usize,
) -> usize {
	if tid == 0 {
		return 0;
	}
	if tid >= red {
		return n2;
	}
	let target = 2.0 * (tid as f64 / red as f64);
	let mut lo = 0.0f64;
	let mut hi = 1.0f64;
	for _ in 0..24 {
		let mid = 0.5 * (lo + hi);
		if mid * mid * (3.0 - mid) < target {
			lo = mid;
		} else {
			hi = mid;
		}
	}
	let raw = (0.5 * (lo + hi) * n2 as f64) as usize;
	if cl_elems > 1 && n2 >= red.saturating_mul(cl_elems).saturating_mul(2) {
		if raw <= align_off {
			align_off.min(n2)
		} else {
			(align_off + ((raw - align_off) / cl_elems) * cl_elems).min(n2)
		}
	} else {
		raw.min(n2)
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn tridiag_fused_op_fallback<T: ComplexField>(
	A: MatMut<'_, T>,
	y2: ColMut<'_, T>,
	z2: ColMut<'_, T>,
	ry2: ColRef<'_, T>,
	rz2: ColRef<'_, T>,
	u0: ColRef<'_, T>,
	u1: ColRef<'_, T>,
	u2: ColRef<'_, T>,
	v2: ColRef<'_, T>,
	f: T,
) {
	let mut par = Par::Seq;
	let mut A = A;
	let mut y2 = y2;
	let n = A.ncols();
	let (mut A0, mut A1) = A.rb_mut().split_at_row_mut(n);
	let (u00, u01) = u0.split_at_row(n);
	let (v20, v21) = v2.split_at_row(n);
	let (mut z20, mut z21) = z2.split_at_row_mut(n);
	let (rz20, rz21) = rz2.split_at_row(n);
	matmul::triangular::matmul(
		A0.rb_mut(),
		BlockStructure::TriangularLower,
		Accum::Add,
		u00,
		BlockStructure::Rectangular,
		ry2.adjoint(),
		BlockStructure::Rectangular,
		-one::<T>(),
		par.reborrow(),
	);
	matmul::triangular::matmul(
		A0.rb_mut(),
		BlockStructure::TriangularLower,
		Accum::Add,
		rz20,
		BlockStructure::Rectangular,
		u1.adjoint(),
		BlockStructure::Rectangular,
		-one::<T>(),
		par.reborrow(),
	);
	matmul::matmul(
		A1.rb_mut(),
		Accum::Add,
		u01,
		ry2.adjoint(),
		-one::<T>(),
		par.reborrow(),
	);
	matmul::matmul(
		A1.rb_mut(),
		Accum::Add,
		rz21,
		u1.adjoint(),
		-one::<T>(),
		par.reborrow(),
	);
	matmul::triangular::matmul(
		z20.rb_mut(),
		BlockStructure::Rectangular,
		Accum::Replace,
		A0.rb(),
		BlockStructure::TriangularLower,
		u2,
		BlockStructure::Rectangular,
		f.clone(),
		par.reborrow(),
	);
	matmul::triangular::matmul(
		y2.rb_mut(),
		BlockStructure::Rectangular,
		Accum::Replace,
		A0.rb().adjoint(),
		BlockStructure::StrictTriangularUpper,
		v20,
		BlockStructure::Rectangular,
		f.clone(),
		par.reborrow(),
	);
	matmul::matmul(
		z21.rb_mut(),
		Accum::Replace,
		A1.rb(),
		u2,
		f.clone(),
		par.reborrow(),
	);
	matmul::matmul(
		y2.rb_mut(),
		Accum::Add,
		A1.rb().adjoint(),
		v21,
		f.clone(),
		par,
	);
}
/// computes a self-adjoint matrix $A$'s tridiagonalization such that $A = Q T
/// Q^H$
///
/// $T$ is a self-adjoint tridiagonal matrix stored in $A$'s diagonal and
/// subdiagonal
///
/// $Q$ is a sequence of householder reflections stored in the unit lower
/// triangular half of $A$ (excluding the diagonal), with the householder
/// coefficients being stored in `householder`
pub fn tridiag_in_place<T: ComplexField>(
	A: MatMut<'_, T>,
	householder: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<TridiagParams, T>,
) {
	let params = params.config;
	let mut A = A;
	let mut H = householder;
	let mut par = par;
	// `Never` keeps the whole call sequential (the steps decide their own width otherwise)
	if matches!(params.par_threshold, ParThreshold::Never) {
		par = Par::Seq;
	}
	let n = A.nrows();
	let b = H.nrows();
	assert!(H.ncols() == n.saturating_sub(1));
	if n == 0 {
		return;
	}
	{
		let mut H = H.rb_mut().row_mut(0);
		// scope `y`, `w` and `z` to the tridiagonal loop so the upgrade below reuses the stack
		alloca!('stack: {
			let mut y = unsafe { col![uninit::<T>, n] };
			let mut w = unsafe { col![uninit::<T>, n] };
			let mut z = unsafe { mat![uninit::<T>, n, par.degree()] };
		});
		for k in 0..n {
			let (_, A01, A10, A11) = A.rb_mut().split_at_mut(k, k);
			let (_, _) = A01.split_first_col().unwrap();
			let (_, A20) = A10.split_first_row_mut().unwrap();
			let (mut A11, _, A21, mut A22) = A11.split_at_mut(1, 1);
			let mut A21 = A21.col_mut(0);
			let a11 = &mut A11[(0, 0)];
			let (y1, mut y2) =
				y.rb_mut().split_at_row_mut(k).1.split_at_row_mut(1);
			if k > 0 {
				let y1 = y1[0].copy();
				let p = k - 1;
				let u2 = A20.rb().col(p);
				*a11 -= &y1 + y1.conj();
				z!(A21.rb_mut(), u2, y2.rb()).for_each(
					|uz!(a, u, y): Zip!(&mut T, &T, &T)| {
						*a -= y1.conj() * u + y;
					},
				);
			}
			if k + 1 == n {
				break;
			}
			let rem = n - k - 1;
			// One section per step when parallel: the symmetric fused update over column
			// blocks and, after an in-section barrier, the reduction of its partials over row
			// slices; the unit is an element of the triangle. The gate still charges two
			// dispatch costs (the section and the barrier's wait). The step runs at the widest
			// width that pays.
			let width = params.par_threshold.region_width::<T>(
				&par,
				rem * rem / 2,
				rate::tridiag(),
				2,
			);
			let k1 = k + 1;
			let tau_inv;
			{
				let (mut a11, mut x2) = A21.rb_mut().split_at_row_mut(1);
				let a11 = &mut a11[0];
				let householder::HouseholderInfo { tau, .. } =
					householder::make_householder_in_place(a11, x2.rb_mut());
				tau_inv = tau.real().recip();
				H[k] = tau.to_cplx();
				let mut z2 = z.rb_mut().split_at_row_mut(k + 2).1;
				let mut w2 = w.rb_mut().split_at_row_mut(k + 2).1;
				let (mut y1, mut y2) = y2.rb_mut().split_at_row_mut(1);
				let y1 = &mut y1[0];
				let (A1, A2) = A22.rb_mut().split_at_row_mut(1);
				let A1 = A1.row_mut(0);
				let (mut a11, _) = A1.split_at_col_mut(1);
				let a11 = &mut a11[0];
				let (A21, mut A22) = A2.split_at_col_mut(1);
				let mut A21 = A21.col_mut(0);
				if k > 0 {
					let p = k - 1;
					let (u1, u2) = A20.rb().col(p).split_at_row(1);
					let u1 = &u1[0].copy();
					*a11 -= u1 * y1.conj() + &*y1 * u1.conj();
					z!(A21.rb_mut(), u2.rb(), y2.rb()).for_each(
						|uz!(a, u, y): Zip!(&mut T, &T, &T)| {
							*a -= u * y1.conj() + y * u1.conj();
						},
					);
					w2.copy_from(y2.rb());
					with_width(par.reborrow(), width, |par| match par {
						Par::Seq => {
							let mut z2 = z2.rb_mut().col_mut(0);
							tridiag_fused_op(
								A22.rb_mut(),
								y2.rb_mut(),
								z2.rb_mut(),
								w2.rb(),
								w2.rb(),
								u2.rb(),
								u2.rb(),
								x2.rb(),
								x2.rb(),
								tau_inv.to_cplx(),
								simd_align(k1 + 1),
							);
							z!(y2.rb_mut(), z2.rb()).for_each(
								|uz!(y, z): Zip!(&mut T, &T)| *y += z,
							);
						},
						#[cfg(all(feature = "rayon", feature = "threadteam"))]
						_ => {
							let nthreads =
								core::num::NonZeroUsize::new(par.degree())
									.unwrap()
									.get();
							let z2 = z2.rb_mut().subcols_mut(0, nthreads);
							let n2 = A22.ncols();
							assert!((n2 as u64) < (1u64 << 50));
							let idx_to_col_start = |idx: usize| {
								let idx_as_percent =
									idx as f64 / nthreads as f64;
								let col_start_percent = 1.0f64
									- libm::sqrt(1.0f64 - idx_as_percent);
								(col_start_percent * n2 as f64) as usize
							};
							let A22_ref = A22.rb();
							let y2_ref = y2.rb();
							let z2_ref = z2.rb();
							let w2_ref = w2.rb();
							let u2_ref = u2.rb();
							let x2_ref = x2.rb();
							let f_val = tau_inv.to_cplx::<T>();
							let red = nthreads.min(n2).max(1);
							let elem_size = core::mem::size_of::<T>();
							let (cl_elems, align_off) =
								if elem_size > 0
									&& 64 % elem_size == 0
									&& y2_ref.row_stride() == 1
								{
									let cl = 64 / elem_size;
									let off = ((64
										- (y2_ref.as_ptr() as usize % 64))
										% 64) / elem_size;
									(cl, off)
								} else {
									(1, 0)
								};
							// SAFETY: `run_with_barrier` gives each participant one `tid` in
							// `0..nthreads`, so the `A22` column block `[first, last_col)`, the
							// `y2` entries `[first, last_col)` and the `z2` column `tid` written
							// below are disjoint across participants. The barrier orders those
							// writes before any participant reads another participant's column,
							// and the reduction row slices `[row_lo, row_hi)` are disjoint by
							// `tridiag_reduction_row_bound`.
							crate::utils::thread::run_with_barrier(
								par,
								&|tid, size, participant| {
									debug_assert_eq!(size, nthreads);
									let first = idx_to_col_start(tid);
									let last_col = idx_to_col_start(tid + 1);
									let nrows = n2 - first;
									let ncols = last_col - first;
									if ncols > 0 {
										let mut A = unsafe {
											A22_ref
												.subcols(first, ncols)
												.subrows(first, nrows)
												.const_cast()
										};
										let y2 = unsafe {
											y2_ref
												.subrows(first, ncols)
												.const_cast()
										};
										let mut z2 = unsafe {
											z2_ref
												.col(tid)
												.subrows(first, nrows)
												.const_cast()
										};
										let ry2 = w2_ref.subrows(first, ncols);
										let rz2 = w2_ref.subrows(first, nrows);
										let u0 = u2_ref.subrows(first, nrows);
										let u1 = u2_ref.subrows(first, ncols);
										let u2 = x2_ref.subrows(first, ncols);
										let v2 = x2_ref.subrows(first, nrows);
										tridiag_fused_op(
											A.rb_mut(),
											y2,
											z2.rb_mut(),
											ry2,
											rz2,
											u0,
											u1,
											u2,
											v2,
											f_val.copy(),
											n.next_power_of_two()
												- (k1 + 1) - first,
										);
									}
									if n2 == 0 {
										return;
									}
									if participant.barrier().is_err() {
										return;
									}
									if tid >= red {
										return;
									}
									let row_lo =
										tridiag_reduction_row_bound(
											tid, red, n2, cl_elems,
											align_off,
										);
									let row_hi =
										tridiag_reduction_row_bound(
											tid + 1, red, n2, cl_elems,
											align_off,
										);
									if row_lo >= row_hi {
										return;
									}
									#[cfg(test)]
									REDUCTION_PARTICIPANTS.fetch_or(
										1u64 << tid,
										core::sync::atomic::Ordering::Relaxed,
									);
									let slice_len = row_hi - row_lo;
									// SAFETY: `tridiag_reduction_row_bound` is
									// non-decreasing in `tid` from 0 to `n2`, and
									// `run_with_barrier` visits each `tid` in
									// `0..nthreads` once, so each slice is disjoint.
									let mut y_slice = unsafe {
										y2_ref
											.subrows(row_lo, slice_len)
											.const_cast()
									};
									let mut batch = [z2_ref
										.col(0)
										.subrows(row_lo, slice_len);
										4];
									let mut batch_len = 0usize;
									let mut first = 0usize;
									for col in 0..nthreads {
										if first >= row_hi {
											break;
										}
										let last_col =
											idx_to_col_start(col + 1);
										if last_col > first {
											if first <= row_lo {
												batch[batch_len] =
													z2_ref.col(col).subrows(
														row_lo,
														slice_len,
													);
												batch_len += 1;
												if batch_len == 4 {
													add_assign_cols(
														y_slice
															.rb_mut(),
														&batch,
													);
													batch_len = 0;
												}
											} else {
												if batch_len > 0 {
													add_assign_cols(
														y_slice
															.rb_mut(),
														&batch[..batch_len],
													);
													batch_len = 0;
												}
												let off = first - row_lo;
												let len = row_hi - first;
												add_assign_cols(
													y_slice
														.rb_mut()
														.subrows_mut(
															off,
															len,
														),
													&[z2_ref
														.col(col)
														.subrows(
															first,
															len,
														)],
												);
											}
										}
										first = last_col;
									}
									if batch_len > 0 {
										add_assign_cols(
											y_slice.rb_mut(),
											&batch[..batch_len],
										);
									}
								},
							);
						},
						#[cfg(all(feature = "rayon", not(feature = "threadteam")))]
						_ => unreachable!("a parallel token needs the threadteam feature"),
					});
				} else {
					with_width(par.reborrow(), width, |par| {
						matmul::triangular::matmul(
							y2.rb_mut(),
							BlockStructure::Rectangular,
							Accum::Replace,
							A22.rb(),
							BlockStructure::TriangularLower,
							x2.rb(),
							BlockStructure::Rectangular,
							tau_inv.to_cplx(),
							par,
						);
					});
					with_width(par.reborrow(), width, |par| {
						matmul::triangular::matmul(
							y2.rb_mut(),
							BlockStructure::Rectangular,
							Accum::Add,
							A22.rb().adjoint(),
							BlockStructure::StrictTriangularUpper,
							x2.rb(),
							BlockStructure::Rectangular,
							tau_inv.to_cplx(),
							par,
						);
					});
				}
				z!(y2.rb_mut(), A21.rb()).for_each(
					|uz!(y, a): Zip!(&mut T, &T)| {
						*y += a.mul_real(&tau_inv);
					},
				);
				*y1 = (&*a11
					+ dot::inner_prod(
						A21.rb().transpose(),
						Conj::Yes,
						x2.rb(),
						Conj::No,
					))
				.mul_real(&tau_inv);
				let b = &(&*y1
					+ dot::inner_prod(
						x2.rb().transpose(),
						Conj::Yes,
						y2.rb(),
						Conj::No,
					))
				.mul_pow2(from_f64::<T::Real>(0.5))
				.mul_real(&tau_inv);
				*y1 -= b;
				z!(y2.rb_mut(), x2.rb()).for_each(
					|uz!(y, u): Zip!(&mut T, &T)| {
						*y -= b * u;
					},
				);
			}
		}
	}
	if n > 0 {
		let dim = n;
		let upgrade_block_limit =
			linalg::qr::no_pivoting::factor::recommended_block_size::<T>(
				dim, dim,
			);
		let n = n - 1;
		let A = A.rb().submatrix(1, 0, n, n);
		let mut H = H.rb_mut().subcols_mut(0, n);
		let mut j = 0;
		while j < n {
			let b = Ord::min(b, n - j);
			let mut H = H.rb_mut().submatrix_mut(0, j, b, b);
			for k in 0..b {
				H[(k, k)] = H[(0, k)].copy();
			}
			if b <= upgrade_block_limit {
				householder::upgrade_householder_factor_with_scratch(
					H.rb_mut(),
					A.submatrix(j, j, n - j, b),
					b,
					1,
					par.reborrow(),
					stack,
				);
			} else {
				householder::upgrade_householder_factor(
					H.rb_mut(),
					A.submatrix(j, j, n - j, b),
					b,
					1,
					par.reborrow(),
				);
			}
			j += b;
		}
	}
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use crate::{Mat, assert, c64};
	use dyn_stack::MemBuffer;
	#[test]
	fn test_tridiag_real() {
		let rng = &mut StdRng::seed_from_u64(0);
		for n in [2, 3, 4, 8, 16] {
			let A = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let A = A.rb() + A.adjoint();
			let b = 3;
			let mut H = Mat::zeros(b, n - 1);
			let mut V = A.clone();
			let mut V = V.as_mut();
			tridiag_in_place(
				V.rb_mut(),
				H.rb_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(StackReq::all_of(&[
					householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(n - 1, b, n),
					tridiag_in_place_scratch::<f64>(n, ParShape::Seq, default()),
				]))),
				default(),
			);
			let mut A = A.clone();
			let mut A = A.as_mut();
			for iter in 0..2 {
				let mut A = if iter == 0 {
					A.rb_mut()
				} else {
					A.rb_mut().transpose_mut()
				};
				let n = n - 1;
				let V = V.rb().submatrix(1, 0, n, n);
				let mut A = A.rb_mut().subrows_mut(1, n);
				let H = H.as_ref();
				householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
					V,
					H.as_ref(),
					if iter == 0 { Conj::Yes } else { Conj::No },
					A.rb_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(n, b, n + 1),
					)),
				);
			}
			let approx_eq = CwiseMat(ApproxEq::<f64>::eps());
			for j in 0..n {
				for i in 0..n {
					if i > j + 1 || j > i + 1 {
						V[(i, j)] = 0.0;
					}
				}
			}
			for i in 0..n {
				if i + 1 < n {
					V[(i, i + 1)] = V[(i + 1, i)];
				}
			}
			assert!(V ~ A);
		}
	}
	#[test]
	fn test_tridiag_cplx() {
		let rng = &mut StdRng::seed_from_u64(0);
		for n in [2, 3, 4, 8, 16] {
			let A = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			let A = A.rb() + A.adjoint();
			let b = 3;
			let mut H = Mat::zeros(b, n - 1);
			let mut V = A.clone();
			let mut V = V.as_mut();
			tridiag_in_place(
				V.rb_mut(),
				H.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(tridiag_in_place_scratch::<
					c64,
				>(
					n,
					ParShape::Seq,
					default(),
				))),
				default(),
			);
			let mut A = A.clone();
			let mut A = A.as_mut();
			for iter in 0..2 {
				let mut A = if iter == 0 {
					A.rb_mut()
				} else {
					A.rb_mut().transpose_mut()
				};
				let n = n - 1;
				let V = V.rb().submatrix(1, 0, n, n);
				let mut A = A.rb_mut().subrows_mut(1, n);
				let H = H.as_ref();
				householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
					V,
					H.as_ref(),
					if iter == 0 { Conj::Yes } else { Conj::No },
					A.rb_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<c64>(n, b, n + 1),
					)),
				);
			}
			let approx_eq = CwiseMat(ApproxEq::eps());
			for j in 0..n {
				for i in 0..n {
					if i > j + 1 || j > i + 1 {
						V[(i, j)] = c64::ZERO;
					}
				}
			}
			for i in 0..n {
				if i + 1 < n {
					V[(i, i + 1)] = V[(i + 1, i)].conj();
				}
			}
			assert!(V ~ A);
		}
	}
	/// The parallel tridiagonal reduction splits the trailing columns and reduces its partials
	/// over row slices inside the same section; it must agree with the sequential call and
	/// actually dispatch on a team (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn tridiag_parallel_reduction_matches_sequential() {
		use crate::utils::team::stats;
		let _gate = crate::utils::team::team_turn();
		let n = 512usize;
		let b = 8usize;
		let rng = &mut StdRng::seed_from_u64(0);
		let A = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let A = A.rb() + A.adjoint();
		let run = |mut par: Par| {
			let mut H = Mat::zeros(b, n - 1);
			let mut V = A.clone();
			let mut mem = MemBuffer::new(tridiag_in_place_scratch::<f64>(
				n,
				par.shape(),
				default(),
			));
			tridiag_in_place(
				V.as_mut(),
				H.as_mut(),
				par.reborrow(),
				MemStack::new(&mut mem),
				default(),
			);
			(V, H)
		};
		let (want_v, want_h) = run(Par::Seq);
		let ((got_v, got_h), st, par_steps, par_reductions) =
			crate::team::with_team(4, |mut par| {
				let mut par_steps = 0usize;
				let mut par_reductions = 0usize;
				for k in 1..n - 1 {
					let rem = n - k - 1;
					let width = ParThreshold::Derived.region_width::<f64>(
						&par,
						rem * rem / 2,
						crate::utils::cost::rate::tridiag(),
						2,
					);
					if width >= 2 {
						par_steps += 1;
						let n2 = n - k - 2;
						if width.min(n2) >= 2 {
							par_reductions += 1;
						}
					}
				}
				stats::enable(true);
				let _ = stats::take();
				let got = run(par.reborrow());
				stats::enable(false);
				(got, stats::take(), par_steps, par_reductions)
			});
		let run_sections = st.run.iter().skip(2).sum::<usize>();
		assert!(par_reductions > 0, "expected parallel reduction steps");
		assert_eq!(
			run_sections, par_steps,
			"expected one combined section per parallel step ({par_steps}, with {par_reductions} reductions): {st:?}"
		);
		for j in 0..n {
			for i in 0..n {
				assert!(
					(got_v[(i, j)] - want_v[(i, j)]).abs()
						<= 1e-10 * (1.0 + want_v[(i, j)].abs()),
					"V[{i}, {j}]"
				);
			}
		}
		for j in 0..n - 1 {
			for i in 0..b {
				// the last reflector is trivial: its factor is infinite
				let (got, want) = (got_h[(i, j)], want_h[(i, j)]);
				// infinities must match exactly: with one, the tolerance is infinite too
				assert!(
					got == want
						|| (got.is_finite()
							&& want.is_finite()
							&& (got - want).abs()
								<= 1e-10 * (1.0 + want.abs())),
					"H[{i}, {j}]: {got} vs {want}"
				);
			}
		}
	}

	/// Exact section-count check for the combined tridiagonal step: with `b = 1`
	/// (`upgrade_householder_factor` opens no sections) and `n = 16` (the `k == 0` triangular
	/// matvecs stay sequential) under `ParThreshold::Fixed(1)`, steps `k = 1..=13` each open one
	/// width-4 section (`run[4] == 13`) with the fused update and the reduction (`min(4, n2)`
	/// row slices) separated by the in-section barrier, and no split.
	#[cfg(feature = "threadteam")]
	#[test]
	fn tridiag_parallel_reduction_itself_dispatches() {
		use crate::utils::team::stats;
		let _gate = crate::utils::team::team_turn();
		let n = 16usize;
		let b = 1usize;
		let rng = &mut StdRng::seed_from_u64(1);
		let A = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let A = A.rb() + A.adjoint();
		let params = Spec::new(TridiagParams {
			par_threshold: ParThreshold::Fixed(1),
			non_exhaustive: NonExhaustive(()),
		});
		let run = |mut par: Par| {
			let mut H = Mat::zeros(b, n - 1);
			let mut V = A.clone();
			let mut mem = MemBuffer::new(tridiag_in_place_scratch::<f64>(
				n,
				par.shape(),
				params,
			));
			tridiag_in_place(
				V.as_mut(),
				H.as_mut(),
				par.reborrow(),
				MemStack::new(&mut mem),
				params,
			);
			(V, H)
		};
		let (want_v, _want_h) = run(Par::Seq);
		REDUCTION_PARTICIPANTS.store(0, core::sync::atomic::Ordering::Relaxed);
		let ((got_v, _got_h), st) = crate::team::with_team(4, |mut par| {
			stats::enable(true);
			let _ = stats::take();
			let got = run(par.reborrow());
			stats::enable(false);
			(got, stats::take())
		});
		assert_eq!(st.run[4], 13, "{st:?}");
		assert_eq!(st.run.iter().skip(2).sum::<usize>(), 13, "{st:?}");
		assert_eq!(st.split.iter().skip(2).sum::<usize>(), 0, "{st:?}");
		assert_eq!(
			REDUCTION_PARTICIPANTS.load(core::sync::atomic::Ordering::Relaxed)
				.count_ones(),
			4,
			"the reduction slices must run on all four participants"
		);
		for j in 0..n {
			for i in 0..n {
				assert!(
					(got_v[(i, j)] - want_v[(i, j)]).abs()
						<= 1e-10 * (1.0 + want_v[(i, j)].abs()),
					"V[{i}, {j}]"
				);
			}
		}
	}

	/// The balanced, zero-skipping SIMD tridiagonal reduction agrees with `Par::Seq` for
	/// both `f64` and `c64`, handles `n2 < nthreads` (skipping empty column blocks), and is
	/// bitwise repeatable at a pinned team width (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn tridiag_parallel_reduction_is_bitwise_repeatable_and_covers_c64() {
		let _gate = crate::utils::team::team_turn();
		let params_f64 = Spec::<TridiagParams, f64>::new(TridiagParams {
			par_threshold: ParThreshold::Fixed(1),
			non_exhaustive: NonExhaustive(()),
		});
		let params_c64 = Spec::<TridiagParams, c64>::new(TridiagParams {
			par_threshold: ParThreshold::Fixed(1),
			non_exhaustive: NonExhaustive(()),
		});
		let rng = &mut StdRng::seed_from_u64(43);
		// `n = 12` at width 8 exercises `n2 < nthreads` (`ncols == 0` skips);
		// `n = 96` exercises balanced multi-column SIMD batches and partial-coverage tails.
		for n in [12usize, 96] {
			let b = 8usize.min(n - 1);
			// f64
			let a_f64 = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let a_f64 = a_f64.rb() + a_f64.adjoint();
			let run_f64 = |mut par: Par| {
				let mut h = Mat::zeros(b, n - 1);
				let mut v = a_f64.clone();
				let mut mem = MemBuffer::new(tridiag_in_place_scratch::<f64>(
					n,
					par.shape(),
					params_f64,
				));
				tridiag_in_place(
					v.as_mut(),
					h.as_mut(),
					par.reborrow(),
					MemStack::new(&mut mem),
					params_f64,
				);
				(v, h)
			};
			let (want_v, _) = run_f64(Par::Seq);
			let (got1, got2) = crate::team::with_team(8, |mut par| {
				(run_f64(par.reborrow()), run_f64(par))
			});
			let bits_f64 = |a: &Mat<f64>| {
				(0..a.ncols())
					.flat_map(|j| (0..a.nrows()).map(move |i| a[(i, j)].to_bits()))
					.collect::<alloc::vec::Vec<_>>()
			};
			assert_eq!(
				bits_f64(&got1.0),
				bits_f64(&got2.0),
				"f64 n={n} V not bitwise repeatable"
			);
			assert_eq!(
				bits_f64(&got1.1),
				bits_f64(&got2.1),
				"f64 n={n} H not bitwise repeatable"
			);
			for j in 0..n {
				for i in 0..n {
					assert!(
						(got1.0[(i, j)] - want_v[(i, j)]).abs()
							<= 1e-10 * (1.0 + want_v[(i, j)].abs()),
						"f64 n={n} V[{i}, {j}]"
					);
				}
			}

			// c64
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
			let a_c64 =
				Mat::from_fn(n, n, |i, j| c64::new(re[(i, j)], im[(i, j)]));
			let a_c64 = a_c64.rb() + a_c64.adjoint();
			let run_c64 = |mut par: Par| {
				let mut h = Mat::zeros(b, n - 1);
				let mut v = a_c64.clone();
				let mut mem = MemBuffer::new(tridiag_in_place_scratch::<c64>(
					n,
					par.shape(),
					params_c64,
				));
				tridiag_in_place(
					v.as_mut(),
					h.as_mut(),
					par.reborrow(),
					MemStack::new(&mut mem),
					params_c64,
				);
				(v, h)
			};
			let (want_vc, _) = run_c64(Par::Seq);
			let (got1c, got2c) = crate::team::with_team(8, |mut par| {
				(run_c64(par.reborrow()), run_c64(par))
			});
			let bits_c64 = |a: &Mat<c64>| {
				(0..a.ncols())
					.flat_map(|j| {
						(0..a.nrows()).map(move |i| {
							(a[(i, j)].re.to_bits(), a[(i, j)].im.to_bits())
						})
					})
					.collect::<alloc::vec::Vec<_>>()
			};
			assert_eq!(
				bits_c64(&got1c.0),
				bits_c64(&got2c.0),
				"c64 n={n} V not bitwise repeatable"
			);
			assert_eq!(
				bits_c64(&got1c.1),
				bits_c64(&got2c.1),
				"c64 n={n} H not bitwise repeatable"
			);
			for j in 0..n {
				for i in 0..n {
					assert!(
						(got1c.0[(i, j)] - want_vc[(i, j)]).norm()
							<= 1e-10 * (1.0 + want_vc[(i, j)].norm()),
						"c64 n={n} V[{i}, {j}]"
					);
				}
			}
		}
	}
}

//! matrix multiplication
use super::temp_mat_scratch;
use crate::col::ColRef;
use crate::internal_prelude::*;
use crate::mat::{MatMut, MatRef, MatUninitMut};
use crate::row::RowRef;
use crate::utils::bound::Dim;
use crate::utils::simd::SimdCtx;
use crate::{Conj, ContiguousFwd, Par, Shape};
use colmat_traits::{ByRef, ComplexField, Conjugate};
use core::mem::MaybeUninit;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use equator::assert;
pub use gemm::MixedRealGemmToF64;
use pulp::Simd;
use reborrow::*;
const NANO_GEMM_THRESHOLD: usize = 16 * 16 * 16;
/// Minimum column height in bytes for the tall-tiny small-kernel path (`m * size_of::<T>() >= 256`:
/// `m >= 64` for `f32`, `m >= 32` for `f64`/`c32`, `m >= 16` for `c64`).
const TALL_TINY_MIN_COL_BYTES: usize = 256;
/// Maximum total operand footprint (`m * (k + n) * size_of::<T>()`) for the single-pass fused
/// multi-column `tall_tiny` kernel (`64 KiB`). Above this bound, writing `n >= 2` columns
/// simultaneously spills L1D and stalls hardware write-allocate streams (especially on Apple
/// Silicon aarch64, where `m = 4096..30000` regressed 1.7-2.5x against single-column streaming);
/// larger tall-tiny products switch to [`NativeMatmulRoute::TallTinyTiledKernel`], which tiles
/// rows into L1D and writes one destination column per pass.
const TALL_TINY_FUSED_MAX_BYTES: usize = 64 * 1024;
/// Target byte budget per row tile (`(k + 1) * tile_rows * size_of::<T>()`) in
/// [`NativeMatmulRoute::TallTinyTiledKernel`] so the `k` source columns remain hot in L1D/L2
/// across all `n` single-column destination passes while keeping tile loops long enough for
/// hardware stream prefetchers.
const TALL_TINY_TILE_BYTES: usize = 64 * 1024;
const TALL_TINY_MAX_K: usize = 4;
const TALL_TINY_MAX_N: usize = 4;

/// Dispatch target for a native-type (`f32`/`f64`/`c32`/`c64`) product with `m, n, k >= 2`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NativeMatmulRoute {
	/// Single-pass fused contiguous-column SIMD kernel for L1-resident tall products with tiny
	/// `k, n`.
	TallTinySmallKernel,
	/// Row-tiled, single-destination-column SIMD kernel for tall products with tiny `k, n` whose
	/// working set exceeds [`TALL_TINY_FUSED_MAX_BYTES`].
	TallTinyTiledKernel,
	/// `nano_gemm::planless` for small products where microkernel setup pays off.
	NanoGemm,
	/// General blocked GEMM (`gemm_team`, `private_gemm_x86`, or `split_complex::gemm`).
	GeneralGemm,
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
	static LAST_NATIVE_MATMUL_ROUTE: core::cell::Cell<Option<NativeMatmulRoute>> =
		const { core::cell::Cell::new(None) };
}

/// Decides which native kernel handles an `m x n x k` product (`m, n, k >= 2`).
///
/// The gate checks aspect/rows, working-set size, and volume:
/// - Tall products with tiny `k, n` (`k in 2..=TALL_TINY_MAX_K`, `n in 2..=TALL_TINY_MAX_N`,
///   `m * elem_size >= TALL_TINY_MIN_COL_BYTES`) on contiguous columns (`dst_lhs_col_major`)
///   that run sequentially (`is_seq`) without split-complex bypass both `nano_gemm`'s per-strip
///   dispatch overhead and general GEMM's packing overhead (colmat-rs#438):
///   - When all `k + n` columns fit within [`TALL_TINY_FUSED_MAX_BYTES`] (`64 KiB`), they take
///     [`NativeMatmulRoute::TallTinySmallKernel`] (single-pass fused multi-column SIMD).
///   - When `m * (k + n) * elem_size > TALL_TINY_FUSED_MAX_BYTES`, they take
///     [`NativeMatmulRoute::TallTinyTiledKernel`] (L1-tiled single-destination-column SIMD),
///     avoiding multi-stream write-allocate stalls at large `m`.
/// - Other small products within `NANO_GEMM_THRESHOLD` (`16^3`) take
///   [`NativeMatmulRoute::NanoGemm`] unless `split_complex` is active.
/// - Everything else (and any call with `allow_nano == false`) takes
///   [`NativeMatmulRoute::GeneralGemm`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn select_native_matmul_route(
	m: usize,
	n: usize,
	k: usize,
	elem_size: usize,
	allow_nano: bool,
	split_complex_enabled: bool,
	dst_lhs_col_major: bool,
	is_seq: bool,
) -> NativeMatmulRoute {
	if !allow_nano {
		return NativeMatmulRoute::GeneralGemm;
	}
	if dst_lhs_col_major
		&& is_seq
		&& !split_complex_enabled
		&& m.saturating_mul(elem_size) >= TALL_TINY_MIN_COL_BYTES
		&& (2..=TALL_TINY_MAX_K).contains(&k)
		&& (2..=TALL_TINY_MAX_N).contains(&n)
	{
		let working_set = m
			.saturating_mul(k.saturating_add(n))
			.saturating_mul(elem_size);
		return if working_set <= TALL_TINY_FUSED_MAX_BYTES {
			NativeMatmulRoute::TallTinySmallKernel
		} else {
			NativeMatmulRoute::TallTinyTiledKernel
		};
	}
	if !split_complex_enabled
		&& m.saturating_mul(n).saturating_mul(k) <= NANO_GEMM_THRESHOLD
	{
		NativeMatmulRoute::NanoGemm
	} else {
		NativeMatmulRoute::GeneralGemm
	}
}

/// Adjusts a tall-tiny `route` for a host whose general kernel is AVX-512 `private_gemm_x86`
/// (colmat-rs#438, measured on Zen 5); every other route passes through unchanged.
///
/// - Real types always take the fused kernel: above [`TALL_TINY_FUSED_MAX_BYTES`] the tiled kernel
///   is up to 1.4x slower than the general kernel there, while the fused one stays ahead of both.
/// - Complex types keep the fused kernel for `k = n = 2` and for every shape inside
///   [`NANO_GEMM_THRESHOLD`] (where it replaces `nano_gemm`); beyond it the general kernel wins.
#[cfg(any(test, all(target_arch = "x86_64", feature = "std")))]
#[inline]
fn adjust_tall_tiny_route_for_avx512(
	route: NativeMatmulRoute,
	m: usize,
	n: usize,
	k: usize,
	is_real: bool,
) -> NativeMatmulRoute {
	match route {
		NativeMatmulRoute::TallTinySmallKernel
		| NativeMatmulRoute::TallTinyTiledKernel => {
			let volume = m.saturating_mul(n).saturating_mul(k);
			if is_real || (k, n) == (2, 2) || volume <= NANO_GEMM_THRESHOLD {
				NativeMatmulRoute::TallTinySmallKernel
			} else {
				NativeMatmulRoute::GeneralGemm
			}
		},
		route => route,
	}
}

/// [`adjust_tall_tiny_route_for_avx512`] where the general kernel runs AVX-512, else `route`.
/// The instruction set is probed for tall-tiny routes only.
#[inline]
fn adjust_tall_tiny_route_for_host(
	route: NativeMatmulRoute,
	m: usize,
	n: usize,
	k: usize,
	is_real: bool,
) -> NativeMatmulRoute {
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	if matches!(
		route,
		NativeMatmulRoute::TallTinySmallKernel
			| NativeMatmulRoute::TallTinyTiledKernel
	) && matches!(
		crate::utils::x86_gemm_instr_probe(),
		Some(private_gemm_x86::InstrSet::Avx512)
	) {
		return adjust_tall_tiny_route_for_avx512(route, m, n, k, is_real);
	}
	let _ = (m, n, k, is_real);
	route
}
pub(crate) mod internal;
pub(crate) mod split_complex;
/// triangular matrix multiplication module, where some of the operands are
/// treated as triangular matrices
pub mod triangular;
mod matmul_shared {
	use super::*;
	pub const NC: usize = 2048;
	pub const KC: usize = 128;
	pub struct SimdLaneCount<T: ComplexField> {
		pub __marker: core::marker::PhantomData<fn() -> T>,
	}
	impl<T: ComplexField> pulp::WithSimd for SimdLaneCount<T> {
		type Output = usize;

		#[inline(always)]
		fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
			let _ = simd;
			core::mem::size_of::<T::SimdVec<S>>() / core::mem::size_of::<T>()
		}
	}
	pub struct MicroKernelShape<T: ComplexField> {
		pub __marker: core::marker::PhantomData<fn() -> T>,
	}
	impl<T: ComplexField> MicroKernelShape<T> {
		pub const IS_1X1: bool = Self::MAX_MR_DIV_N == 2 && Self::MAX_NR == 1;
		pub const IS_2X1: bool = Self::MAX_MR_DIV_N == 2 && Self::MAX_NR == 1;
		pub const IS_2X2: bool = Self::MAX_MR_DIV_N == 2 && Self::MAX_NR == 2;
		pub const MAX_MR_DIV_N: usize = Self::SHAPE.0;
		pub const MAX_NR: usize = Self::SHAPE.1;
		pub const SHAPE: (usize, usize) = {
			if const { size_of::<T>() / size_of::<T::Unit>() <= 2 } {
				(2, 2)
			} else if const { size_of::<T>() / size_of::<T::Unit>() == 4 } {
				(2, 1)
			} else {
				(1, 1)
			}
		};
	}
}
mod matmul_vertical {
	use super::*;
	use matmul_shared::*;
	struct Ukr<'a, const MR_DIV_N: usize, const NR: usize, T: ComplexField> {
		dst: MatMut<'a, T, usize, usize, ContiguousFwd>,
		a: MatRef<'a, T, usize, usize, ContiguousFwd>,
		b: MatRef<'a, T, usize, usize>,
		conj_lhs: Conj,
		conj_rhs: Conj,
		alpha: &'a T,
		beta: Accum,
	}
	impl<const MR_DIV_N: usize, const NR: usize, T: ComplexField> pulp::WithSimd
		for Ukr<'_, MR_DIV_N, NR, T>
	{
		type Output = ();

		#[inline(always)]
		fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
			let Self {
				dst,
				a,
				b,
				conj_lhs,
				conj_rhs,
				alpha,
				beta,
			} = self;
			// These kernels read and write through `SimdCtx`, whose loads and stores deinterleave
			// and reinterleave a multi-part scalar such as `fx128` (#173), so any SIMD-capable
			// scalar may use them; `matmul_imp` routes only SIMD-capable scalars here (#174).
			if const { !T::SIMD_CAPABILITIES.is_simd() } {
				unreachable!();
			} else {
				with_dim!(M, a.nrows());
				with_dim!(N, b.ncols());
				with_dim!(K, a.ncols());
				let a = a.as_shape(M, K);
				let b = b.as_shape(K, N);
				let mut dst = dst.as_shape_mut(M, N);
				let simd =
					SimdCtx::<T, S>::new_force_mask(T::simd_ctx(simd), M);
				let (_, body, tail) = simd.indices();
				let tail = tail.unwrap();
				let mut local_acc = [[simd.zero(); MR_DIV_N]; NR];
				if conj_lhs == conj_rhs {
					for depth in K.indices() {
						let mut a_uninit =
							[MaybeUninit::<T::SimdVec<S>>::uninit(); MR_DIV_N];
						for (dst, src) in
							core::iter::zip(&mut a_uninit, body.clone())
						{
							*dst =
								MaybeUninit::new(simd.read(a.col(depth), src));
						}
						a_uninit[MR_DIV_N - 1] =
							MaybeUninit::new(simd.read(a.col(depth), tail));
						let a: [T::SimdVec<S>; MR_DIV_N] = unsafe {
							crate::hacks::transmute::<
								[MaybeUninit<T::SimdVec<S>>; MR_DIV_N],
								[T::SimdVec<S>; MR_DIV_N],
							>(a_uninit)
						};
						for j in N.indices() {
							let b = simd.splat(&b[(depth, j)]);
							for i in 0..MR_DIV_N {
								let local_acc = &mut local_acc[*j][i];
								*local_acc = simd.mul_add(b, a[i], *local_acc);
							}
						}
					}
				} else {
					for depth in K.indices() {
						let mut a_uninit: [_; MR_DIV_N] =
							[MaybeUninit::<T::SimdVec<S>>::uninit(); MR_DIV_N];
						for (dst, src) in
							core::iter::zip(&mut a_uninit, body.clone())
						{
							*dst =
								MaybeUninit::new(simd.read(a.col(depth), src));
						}
						a_uninit[MR_DIV_N - 1] =
							MaybeUninit::new(simd.read(a.col(depth), tail));
						let a: [T::SimdVec<S>; MR_DIV_N] = unsafe {
							crate::hacks::transmute::<
								[MaybeUninit<T::SimdVec<S>>; MR_DIV_N],
								[T::SimdVec<S>; MR_DIV_N],
							>(a_uninit)
						};
						for j in N.indices() {
							let b = simd.splat(&b[(depth, j)]);
							for i in 0..MR_DIV_N {
								let local_acc = &mut local_acc[*j][i];
								*local_acc =
									simd.conj_mul_add(b, a[i], *local_acc);
							}
						}
					}
				}
				if conj_lhs.is_conj() {
					for x in &mut local_acc {
						for x in x {
							*x = simd.conj(*x);
						}
					}
				}
				let alpha = simd.splat(alpha);
				match beta {
					Accum::Add => {
						for (result, j) in
							core::iter::zip(&local_acc, N.indices())
						{
							for (result, i) in
								core::iter::zip(result, body.clone())
							{
								let mut val = simd.read(dst.rb().col(j), i);
								val = simd.mul_add(alpha, *result, val);
								simd.write(dst.rb_mut().col_mut(j), i, val);
							}
							let i = tail;
							let result = &result[MR_DIV_N - 1];
							let mut val = simd.read(dst.rb().col(j), i);
							val = simd.mul_add(alpha, *result, val);
							simd.write(dst.rb_mut().col_mut(j), i, val);
						}
					},
					Accum::Replace => {
						for (result, j) in
							core::iter::zip(&local_acc, N.indices())
						{
							for (result, i) in
								core::iter::zip(result, body.clone())
							{
								let val = simd.mul(alpha, *result);
								simd.write(dst.rb_mut().col_mut(j), i, val);
							}
							let i = tail;
							let result = &result[MR_DIV_N - 1];
							let val = simd.mul(alpha, *result);
							simd.write(dst.rb_mut().col_mut(j), i, val);
						}
					},
				}
			}
		}
	}
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	pub fn matmul_simd<'M, 'N, 'K, T: ComplexField>(
		dst: MatMut<'_, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		beta: Accum,
		lhs: MatRef<'_, T, Dim<'M>, Dim<'K>, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, Dim<'K>, Dim<'N>>,
		conj_rhs: Conj,
		alpha: &T,
		mut par: Par,
	) {
		let dst = dst.as_dyn_mut();
		let lhs = lhs.as_dyn();
		let rhs = rhs.as_dyn();
		let (m, n) = dst.shape();
		let k = lhs.ncols();
		let arch = T::Arch::default();
		let lane_count = arch.dispatch(SimdLaneCount::<T> {
			__marker: core::marker::PhantomData,
		});
		let nr = MicroKernelShape::<T>::MAX_NR;
		let mr_div_n = MicroKernelShape::<T>::MAX_MR_DIV_N;
		let mr = mr_div_n * lane_count;
		let mut col_outer = 0;
		while col_outer < n {
			let n_chunk = Ord::min(n - col_outer, NC);
			let mut beta = beta;
			let mut depth = 0;
			while depth < k {
				let k_chunk = Ord::min(k - depth, KC);
				let job = |row: usize, col_inner: usize| {
					let nrows = Ord::min(m - row, mr);
					let ukr_i = nrows.div_ceil(lane_count);
					let ncols = Ord::min(n_chunk - col_inner, nr);
					let ukr_j = ncols;
					let dst = unsafe { dst.rb().const_cast() }.submatrix_mut(
						row,
						col_outer + col_inner,
						nrows,
						ncols,
					);
					let a = lhs.submatrix(row, depth, nrows, k_chunk);
					let b = rhs.submatrix(
						depth,
						col_outer + col_inner,
						k_chunk,
						ncols,
					);
					macro_rules! call {
						($M:expr, $N:expr) => {
							arch.dispatch(Ukr::<'_, $M, $N, T> {
								dst,
								a,
								b,
								conj_lhs,
								conj_rhs,
								alpha,
								beta,
							})
						};
					}
					if const { MicroKernelShape::<T>::IS_2X2 } {
						match (ukr_i, ukr_j) {
							(2, 2) => call!(2, 2),
							(1, 2) => call!(1, 2),
							(2, 1) => call!(2, 1),
							(1, 1) => call!(1, 1),
							_ => unreachable!(),
						}
					} else if const { MicroKernelShape::<T>::IS_2X1 } {
						match (ukr_i, ukr_j) {
							(2, 1) => call!(2, 1),
							(1, 1) => call!(1, 1),
							_ => unreachable!(),
						}
					} else if const { MicroKernelShape::<T>::IS_1X1 } {
						call!(1, 1)
					} else {
						unreachable!()
					}
				};
				let job_count = m.div_ceil(mr) * n_chunk.div_ceil(nr);
				let d = n_chunk.div_ceil(nr);
				match par {
					Par::Seq => {
						for job_idx in 0..job_count {
							let col_inner = nr * (job_idx % d);
							let row = mr * (job_idx / d);
							job(row, col_inner);
						}
					},
					#[cfg(feature = "rayon")]
					_ => {
						let nthreads =
							core::num::NonZeroUsize::new(par.degree()).unwrap();
						let nthreads = nthreads.get();
						use rayon::prelude::*;
						let job_idx = core::sync::atomic::AtomicUsize::new(0);
						crate::utils::thread::for_each(
							par.reborrow(),
							nthreads,
							(0..nthreads).into_par_iter(),
							|_| {
								loop {
									let job_idx = job_idx.fetch_add(
										1,
										core::sync::atomic::Ordering::Relaxed,
									);
									if job_idx < job_count {
										let col_inner = nr * (job_idx % d);
										let row = mr * (job_idx / d);
										job(row, col_inner);
									} else {
										return;
									}
								}
							},
						);
					},
				}
				beta = Accum::Add;
				depth += k_chunk;
			}
			col_outer += n_chunk;
		}
	}
}
mod matmul_horizontal {
	use super::*;
	use matmul_shared::*;
	struct Ukr<'a, const MR: usize, const NR: usize, T: ComplexField> {
		dst: MatMut<'a, T, usize, usize>,
		a: MatRef<'a, T, usize, usize, isize, ContiguousFwd>,
		b: MatRef<'a, T, usize, usize, ContiguousFwd, isize>,
		conj_lhs: Conj,
		conj_rhs: Conj,
		alpha: &'a T,
		beta: Accum,
	}
	impl<const MR: usize, const NR: usize, T: ComplexField> pulp::WithSimd
		for Ukr<'_, MR, NR, T>
	{
		type Output = ();

		#[inline(always)]
		fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
			// These kernels read and write through `SimdCtx`, whose loads and stores deinterleave
			// and reinterleave a multi-part scalar such as `fx128` (#173), so any SIMD-capable
			// scalar may use them; `matmul_imp` routes only SIMD-capable scalars here (#174).
			if const { !T::SIMD_CAPABILITIES.is_simd() } {
				unreachable!();
			} else {
				let Self {
					dst,
					a,
					b,
					conj_lhs,
					conj_rhs,
					alpha,
					beta,
				} = self;
				with_dim!(M, a.nrows());
				with_dim!(N, b.ncols());
				with_dim!(K, a.ncols());
				let a = a.as_shape(M, K);
				let b = b.as_shape(K, N);
				let mut dst = dst.as_shape_mut(M, N);
				let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), K);
				let (_, body, tail) = simd.indices();
				let mut local_acc = [[simd.zero(); MR]; NR];
				let mut is: [_; MR] = [M.idx(0usize); MR];
				let mut js: [_; NR] = [N.idx(0usize); NR];
				for (idx, i) in is.iter_mut().enumerate() {
					*i = M.idx(idx);
				}
				for (idx, j) in js.iter_mut().enumerate() {
					*j = N.idx(idx);
				}
				if conj_lhs == conj_rhs {
					macro_rules! do_it {
						($depth:expr) => {{
							let depth = $depth;
							let a = is.map(
								#[inline(always)]
								|i| simd.read(a.row(i).transpose(), depth),
							);
							let b = js.map(
								#[inline(always)]
								|j| simd.read(b.col(j), depth),
							);
							for i in 0..MR {
								for j in 0..NR {
									local_acc[j][i] = simd.mul_add(
										b[j],
										a[i],
										local_acc[j][i],
									);
								}
							}
						}};
					}
					for depth in body {
						do_it!(depth);
					}
					if let Some(depth) = tail {
						do_it!(depth);
					}
				} else {
					macro_rules! do_it {
						($depth:expr) => {{
							let depth = $depth;
							let a = is.map(
								#[inline(always)]
								|i| simd.read(a.row(i).transpose(), depth),
							);
							let b = js.map(
								#[inline(always)]
								|j| simd.read(b.col(j), depth),
							);
							for i in 0..MR {
								for j in 0..NR {
									local_acc[j][i] = simd.conj_mul_add(
										b[j],
										a[i],
										local_acc[j][i],
									);
								}
							}
						}};
					}
					for depth in body {
						do_it!(depth);
					}
					if let Some(depth) = tail {
						do_it!(depth);
					}
				}
				if conj_lhs.is_conj() {
					for x in &mut local_acc {
						for x in x {
							*x = simd.conj(*x);
						}
					}
				}
				let result = local_acc;
				let result = result.map(
					#[inline(always)]
					|result| {
						result.map(
							#[inline(always)]
							|result| simd.reduce_sum(result),
						)
					},
				);
				match beta {
					Accum::Add => {
						for (result, j) in core::iter::zip(&result, js) {
							for (result, i) in core::iter::zip(result, is) {
								dst[(i, j)] = alpha * result + &dst[(i, j)];
							}
						}
					},
					Accum::Replace => {
						for (result, j) in core::iter::zip(&result, js) {
							for (result, i) in core::iter::zip(result, is) {
								dst[(i, j)] = alpha * result;
							}
						}
					},
				}
			}
		}
	}
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	pub fn matmul_simd<'M, 'N, 'K, T: ComplexField>(
		dst: MatMut<'_, T, Dim<'M>, Dim<'N>>,
		beta: Accum,
		lhs: MatRef<'_, T, Dim<'M>, Dim<'K>, isize, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, Dim<'K>, Dim<'N>, ContiguousFwd, isize>,
		conj_rhs: Conj,
		alpha: &T,
		mut par: Par,
	) {
		let dst = dst.as_dyn_mut();
		let lhs = lhs.as_dyn();
		let rhs = rhs.as_dyn();
		let (m, n) = dst.shape();
		let k = lhs.ncols();
		let nr = MicroKernelShape::<T>::MAX_NR;
		let mr = MicroKernelShape::<T>::MAX_MR_DIV_N;
		let arch = T::Arch::default();
		let lane_count = arch.dispatch(SimdLaneCount::<T> {
			__marker: core::marker::PhantomData,
		});
		let kc = KC * lane_count;
		let mut col_outer = 0;
		while col_outer < n {
			let n_chunk = Ord::min(n - col_outer, NC);
			let mut beta = beta;
			let mut depth = 0;
			while depth < k {
				let k_chunk = Ord::min(k - depth, kc);
				let job = |row: usize, col_inner: usize| {
					let nrows = Ord::min(m - row, mr);
					let ukr_i = nrows;
					let ncols = Ord::min(n_chunk - col_inner, nr);
					let ukr_j = ncols;
					let dst = unsafe { dst.rb().const_cast() }.submatrix_mut(
						row,
						col_outer + col_inner,
						nrows,
						ncols,
					);
					let a = lhs.submatrix(row, depth, nrows, k_chunk);
					let b = rhs.submatrix(
						depth,
						col_outer + col_inner,
						k_chunk,
						ncols,
					);
					macro_rules! call {
						($M:expr, $N:expr) => {
							arch.dispatch(Ukr::<'_, $M, $N, T> {
								dst,
								a,
								b,
								conj_lhs,
								conj_rhs,
								alpha,
								beta,
							})
						};
					}
					if const { MicroKernelShape::<T>::IS_2X2 } {
						match (ukr_i, ukr_j) {
							(2, 2) => call!(2, 2),
							(1, 2) => call!(1, 2),
							(2, 1) => call!(2, 1),
							(1, 1) => call!(1, 1),
							_ => unreachable!(),
						}
					} else if const { MicroKernelShape::<T>::IS_2X1 } {
						match (ukr_i, ukr_j) {
							(2, 1) => call!(2, 1),
							(1, 1) => call!(1, 1),
							_ => unreachable!(),
						}
					} else if const { MicroKernelShape::<T>::IS_1X1 } {
						call!(1, 1)
					} else {
						unreachable!()
					}
				};
				let job_count = m.div_ceil(mr) * n.div_ceil(nr);
				let d = n.div_ceil(nr);
				match par {
					Par::Seq => {
						for job_idx in 0..job_count {
							let col_inner = nr * (job_idx % d);
							let row = mr * (job_idx / d);
							job(row, col_inner);
						}
					},
					#[cfg(feature = "rayon")]
					_ => {
						let nthreads =
							core::num::NonZeroUsize::new(par.degree()).unwrap();
						let nthreads = nthreads.get();
						use rayon::prelude::*;
						let job_idx = core::sync::atomic::AtomicUsize::new(0);
						crate::utils::thread::for_each(
							par.reborrow(),
							nthreads,
							(0..nthreads).into_par_iter(),
							|_| {
								loop {
									let job_idx = job_idx.fetch_add(
										1,
										core::sync::atomic::Ordering::Relaxed,
									);
									if job_idx < job_count {
										let col_inner = nr * (job_idx % d);
										let row = mr * (job_idx / d);
										job(row, col_inner);
									} else {
										return;
									}
								}
							},
						);
					},
				}
				beta = Accum::Add;
				depth += k_chunk;
			}
			col_outer += n_chunk;
		}
	}
}
/// dot product
pub mod dot {
	use super::*;
	use colmat_traits::SimdArch;
	/// returns `lhs * rhs`, implicitly conjugating the operands if needed
	pub fn inner_prod<K: Shape, T: ComplexField>(
		lhs: RowRef<T, K>,
		conj_lhs: Conj,
		rhs: ColRef<T, K>,
		conj_rhs: Conj,
	) -> T {
		pub fn imp<'K, T: ComplexField>(
			lhs: RowRef<T, Dim<'K>>,
			conj_lhs: Conj,
			rhs: ColRef<T, Dim<'K>>,
			conj_rhs: Conj,
		) -> T {
			if const { T::SIMD_CAPABILITIES.is_simd() } {
				if let (Some(lhs), Some(rhs)) =
					(lhs.try_as_row_major(), rhs.try_as_col_major())
				{
					inner_prod_slice::<T>(
						lhs.ncols(),
						lhs.transpose(),
						conj_lhs,
						rhs,
						conj_rhs,
					)
				} else {
					inner_prod_schoolbook(lhs, conj_lhs, rhs, conj_rhs)
				}
			} else {
				inner_prod_schoolbook(lhs, conj_lhs, rhs, conj_rhs)
			}
		}
		with_dim!(K, lhs.ncols().unbound());
		imp(lhs.as_col_shape(K), conj_lhs, rhs.as_row_shape(K), conj_rhs)
	}
	#[inline(always)]
	fn inner_prod_slice<'K, T: ComplexField>(
		len: Dim<'K>,
		lhs: ColRef<'_, T, Dim<'K>, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: ColRef<'_, T, Dim<'K>, ContiguousFwd>,
		conj_rhs: Conj,
	) -> T {
		struct Impl<'a, 'K, T: ComplexField> {
			len: Dim<'K>,
			lhs: ColRef<'a, T, Dim<'K>, ContiguousFwd>,
			conj_lhs: Conj,
			rhs: ColRef<'a, T, Dim<'K>, ContiguousFwd>,
			conj_rhs: Conj,
		}
		#[allow(clippy::extra_unused_lifetimes)] // the lifetimes appear inside `Dim<'K>` field types
		impl<'a, 'K, T: ComplexField> pulp::WithSimd for Impl<'_, '_, T> {
			type Output = T;

			#[inline(always)]
			fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
				let Self {
					len,
					lhs,
					conj_lhs,
					rhs,
					conj_rhs,
				} = self;
				let simd = SimdCtx::new(T::simd_ctx(simd), len);
				let mut tmp = if conj_lhs == conj_rhs {
					inner_prod_no_conj_simd::<T, S>(simd, lhs, rhs)
				} else {
					inner_prod_conj_lhs_simd::<T, S>(simd, lhs, rhs)
				};
				if conj_rhs == Conj::Yes {
					tmp = tmp.conj();
				}
				tmp
			}
		}
		dispatch!(
			Impl {
				len,
				lhs,
				rhs,
				conj_lhs,
				conj_rhs
			},
			Impl,
			T
		)
	}
	#[inline(always)]
	pub(crate) fn inner_prod_no_conj_simd<'K, T: ComplexField, S: Simd>(
		simd: SimdCtx<'K, T, S>,
		lhs: ColRef<'_, T, Dim<'K>, ContiguousFwd>,
		rhs: ColRef<'_, T, Dim<'K>, ContiguousFwd>,
	) -> T {
		let mut acc = [simd.zero(); 4];
		simd_iter!(for (IDX, i) in [simd.batch_indices(); 4] {
			let l = simd.read(lhs, i);
			let r = simd.read(rhs, i);
			acc[IDX] = simd.mul_add(l, r, acc[IDX]);
		});

		let acc0 = simd.add(acc[0], acc[1]);
		let acc2 = simd.add(acc[2], acc[3]);
		let acc0 = simd.add(acc0, acc2);
		simd.reduce_sum(acc0)
	}
	#[inline(always)]
	pub(crate) fn inner_prod_conj_lhs_simd<'K, T: ComplexField, S: Simd>(
		simd: SimdCtx<'K, T, S>,
		lhs: ColRef<'_, T, Dim<'K>, ContiguousFwd>,
		rhs: ColRef<'_, T, Dim<'K>, ContiguousFwd>,
	) -> T {
		let mut acc = [simd.zero(); 4];
		simd_iter!(for (IDX, i) in [simd.batch_indices(); 4] {
			let l = simd.read(lhs, i);
			let r = simd.read(rhs, i);
			acc[IDX] = simd.conj_mul_add(l, r, acc[IDX]);
		});

		let acc0 = simd.add(acc[0], acc[1]);
		let acc2 = simd.add(acc[2], acc[3]);
		let acc0 = simd.add(acc0, acc2);
		simd.reduce_sum(acc0)
	}
	pub(crate) fn inner_prod_schoolbook<'K, T: ComplexField>(
		lhs: RowRef<'_, T, Dim<'K>>,
		conj_lhs: Conj,
		rhs: ColRef<'_, T, Dim<'K>>,
		conj_rhs: Conj,
	) -> T {
		let mut acc = zero();
		for k in lhs.ncols().indices() {
			if const { T::IS_REAL } {
				acc = &lhs[k] * &rhs[k] + acc;
			} else {
				match (conj_lhs, conj_rhs) {
					(Conj::No, Conj::No) => {
						acc = &lhs[k] * &rhs[k] + acc;
					},
					(Conj::No, Conj::Yes) => {
						acc = &lhs[k] * rhs[k].conj() + acc;
					},
					(Conj::Yes, Conj::No) => {
						acc = lhs[k].conj() * &rhs[k] + acc;
					},
					(Conj::Yes, Conj::Yes) => {
						acc = (&lhs[k] * &rhs[k]).conj() + acc;
					},
				}
			}
		}
		acc
	}
}
mod matvec_rowmajor {
	use super::*;
	use crate::col::ColMut;
	use colmat_traits::SimdArch;
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	pub fn matvec<'M, 'K, T: ComplexField>(
		dst: ColMut<'_, T, Dim<'M>>,
		beta: Accum,
		lhs: MatRef<'_, T, Dim<'M>, Dim<'K>, isize, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: ColRef<'_, T, Dim<'K>, ContiguousFwd>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par,
	) {
		core::assert!(const { T::SIMD_CAPABILITIES.is_simd() });
		// One section (a split of the rows or columns); the unit is a matrix element. The
		// product reads each element once, so the rate is the streaming one.
		let size = *lhs.nrows() * *lhs.ncols();
		// a sequential call skips the cost model: it would answer 1, after reading the rate table
		let width = if par.degree() < 2 {
			1
		} else {
			crate::utils::cost::par_width::<T>(
				&par,
				size,
				crate::utils::cost::rate::matvec(),
				1,
			)
		};
		crate::utils::thread::with_width(par, width, |par| match par {
			Par::Seq => {
				pub struct Impl<'a, 'M, 'K, T: ComplexField> {
					dst: ColMut<'a, T, Dim<'M>>,
					beta: Accum,
					lhs: MatRef<'a, T, Dim<'M>, Dim<'K>, isize, ContiguousFwd>,
					conj_lhs: Conj,
					rhs: ColRef<'a, T, Dim<'K>, ContiguousFwd>,
					conj_rhs: Conj,
					alpha: &'a T,
				}
				impl<'a, 'M, 'K, T: ComplexField> pulp::WithSimd for Impl<'a, 'M, 'K, T> {
					type Output = ();

					#[inline(always)]
					fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
						let Self {
							dst,
							beta,
							lhs,
							conj_lhs,
							rhs,
							conj_rhs,
							alpha,
						} = self;
						let simd = T::simd_ctx(simd);
						let mut dst = dst;
						let K = lhs.ncols();
						let simd = SimdCtx::new(simd, K);
						for i in lhs.nrows().indices() {
							let dst = &mut dst[i];
							let lhs = lhs.row(i);
							let mut tmp = if conj_lhs == conj_rhs {
								dot::inner_prod_no_conj_simd::<T, S>(
									simd,
									lhs.transpose(),
									rhs,
								)
							} else {
								dot::inner_prod_conj_lhs_simd::<T, S>(
									simd,
									lhs.transpose(),
									rhs,
								)
							};
							if conj_rhs == Conj::Yes {
								tmp = tmp.conj();
							}
							tmp = alpha * tmp;
							if let Accum::Add = beta {
								tmp = &*dst + tmp;
							}
							*dst = tmp;
						}
					}
				}
				dispatch!(
					Impl {
						dst,
						beta,
						lhs,
						conj_lhs,
						rhs,
						conj_rhs,
						alpha,
					},
					Impl,
					T
				);
			},
			#[cfg(feature = "rayon")]
			_ => {
				let nthreads =
					core::num::NonZeroUsize::new(par.degree()).unwrap();
				let nthreads = nthreads.get();
				use rayon::prelude::*;
				crate::utils::thread::for_each(
					par,
					nthreads,
					dst.par_partition_mut(nthreads)
						.zip_eq(lhs.par_row_partition(nthreads)),
					|(dst, lhs)| {
						make_guard!(M);
						let nrows = dst.nrows().bind(M);
						let dst = dst.as_row_shape_mut(nrows);
						let lhs = lhs.as_row_shape(nrows);
						matvec(
							dst,
							beta,
							lhs,
							conj_lhs,
							rhs,
							conj_rhs,
							alpha,
							Par::Seq,
						);
					},
				)
			},
		});
	}
}
mod matvec_colmajor {
	use super::*;
	use crate::col::ColMut;

	/// From this many rows a square (`m == k`) column-major product streams whole columns in
	/// parallel instead of splitting rows: the row split fragments each participant's columns
	/// into `m / width`-row slices, which stops paying once the block is large (`colmat-rs#512`).
	///
	/// Measured on the `f64` column-major triangular solve (`k = 1`, upper, order F) on Zen 5
	/// (Ryzen AI 9 HX 470), row split / column split medians of 81 calls at 4T and 8T: `n = 512`
	/// (products up to 256): 21.9/23.6 and 22.1/22.8 us; `n = 768` (top product 384, `ld = 768`,
	/// column span 2.25 MiB): 47.5/40.5 and 37.8/38.7 us (row still wins at 8T); `n = 1024`
	/// (top product 512, `ld = 1024`, span 4 MiB): 71.5/59.3 and 54.6/54.0 us; `n = 1536`
	/// (top product 768 and two 384 with `ld = 1536`, span 4.5 MiB): 276.6/208.3 and 218.6/123.2
	/// us. The 384-row child is therefore switched to the column split only when its columns
	/// span at least 4 MiB, which keeps `n = 768` unchanged.
	const SQUARE_COLUMN_SPLIT_MIN: usize = 512;
	/// A 384-row square product takes the column split when `k * col_stride * size_of::<T>()`
	/// reaches this span (see the table above: 2.25 MiB row split won at 8T, 4 MiB and 4.5 MiB
	/// column split won at both 4T and 8T).
	const LARGE_SPAN_SQUARE_COLUMN_SPLIT_MIN: usize = 384;
	const LARGE_SPAN_SQUARE_COLUMN_SPLIT_BYTES: usize = 4 * 1024 * 1024;
	#[cfg(feature = "rayon")]
	use dyn_stack::StackReq;

	/// Runs `f` on a stack that holds `req`: the per-thread partial sums of a parallel
	/// column-major product (`nrows x width`), which are a reduction buffer and not part of any
	/// caller's scratch, since `matmul` takes none.
	///
	/// Under `std` the buffer is the calling thread's, kept between calls and grown to the
	/// largest request it has seen, so a warm product allocates nothing (tensor4all/faer#271,
	/// the per-call allocation rule of #111). It was a `MemBuffer::new` on every call: the
	/// recursive shifted triangular solve of `eigenvectors_from_schur_*` on a team calls this
	/// product once per recursion step. What a thread keeps is `nrows * width` scalars of the
	/// largest such product, less than the matrix it multiplied whenever `ncols >= width`.
	/// A call that finds the buffer lent out (a product nested on the same thread) allocates its
	/// own, as before. The partition and the order of the reduction are unchanged, so the
	/// result is bitwise the same.
	#[cfg(all(feature = "rayon", feature = "std"))]
	fn with_partials<R>(
		req: StackReq,
		f: impl FnOnce(&mut MemStack) -> R,
	) -> R {
		use core::cell::RefCell;
		std::thread_local! {
			static PARTIALS: RefCell<Option<(MemBuffer, StackReq)>> = const { RefCell::new(None) };
		}
		let mut f = Some(f);
		let reused = PARTIALS.try_with(|cell| {
			let Ok(mut slot) = cell.try_borrow_mut() else {
				return None;
			};
			let fits = slot.as_ref().is_some_and(|(_, held)| {
				held.size_bytes() >= req.size_bytes()
					&& held.align_bytes() >= req.align_bytes()
			});
			if !fits {
				let grown = slot.as_ref().map_or(req, |(_, held)| held.or(req));
				// free the old buffer before allocating the larger one
				*slot = None;
				*slot = Some((MemBuffer::new(grown), grown));
			}
			let (buf, _) = slot.as_mut().unwrap();
			Some((f.take().unwrap())(MemStack::new(buf)))
		});
		match reused {
			Ok(Some(r)) => r,
			_ => (f.take().unwrap())(MemStack::new(&mut MemBuffer::new(req))),
		}
	}

	/// Without `std` there is no thread-local storage: one buffer per call, as before.
	#[cfg(all(feature = "rayon", not(feature = "std")))]
	fn with_partials<R>(
		req: StackReq,
		f: impl FnOnce(&mut MemStack) -> R,
	) -> R {
		f(MemStack::new(&mut MemBuffer::new(req)))
	}

	/// The width of the column split of an `m x k` product among at most `width` participants
	/// (1: sequential). The split adds a sequential reduction of up to `cap` partials of `m`
	/// rows, which the sequential product does not do, so it is subtracted from the work the gate
	/// sees.
	pub(super) fn column_split_width<T: ComplexField>(
		par: &Par,
		m: usize,
		k: usize,
		width: usize,
	) -> usize {
		let cap = width.min(k);
		let units = m.saturating_mul(k).saturating_sub(m.saturating_mul(cap));
		crate::utils::cost::par_width_upto::<T>(
			par,
			units,
			crate::utils::cost::rate::matvec(),
			1,
			cap,
		)
	}

	use colmat_traits::SimdArch;

	/// Adds `src` into `dst` using SIMD over contiguous columns.
	#[cfg(feature = "rayon")]
	fn add_assign_col_simd<'M, T: ComplexField>(
		dst: ColMut<'_, T, Dim<'M>, ContiguousFwd>,
		src: ColRef<'_, T, Dim<'M>, ContiguousFwd>,
	) {
		struct Impl<'a, 'M, T: ComplexField> {
			dst: ColMut<'a, T, Dim<'M>, ContiguousFwd>,
			src: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		}
		impl<T: ComplexField> pulp::WithSimd for Impl<'_, '_, T> {
			type Output = ();

			#[inline(always)]
			fn with_simd<S: Simd>(self, simd: S) {
				let Self { mut dst, src } = self;
				let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), dst.nrows());
				let indices = simd.indices();
				simd_iter!(for i in [indices] {
					let y = simd.add(simd.read(dst.rb(), i), simd.read(src, i));
					simd.write(dst.rb_mut(), i, y);
				});
			}
		}
		dispatch!(Impl { dst, src }, Impl, T);
	}

	/// Adds columns `col_start..tmp.ncols()` of `tmp` into `dst` in 4-column SIMD batches.
	#[cfg(feature = "rayon")]
	fn add_assign_mat_cols_simd<T: ComplexField>(
		dst: ColMut<'_, T, usize, ContiguousFwd>,
		tmp: MatRef<'_, T, usize, usize, ContiguousFwd, isize>,
		col_start: usize,
	) {
		struct Impl<'a, 'M, T: ComplexField> {
			dst: ColMut<'a, T, Dim<'M>, ContiguousFwd>,
			tmp: MatRef<'a, T, Dim<'M>, usize, ContiguousFwd, isize>,
			col_start: usize,
		}
		impl<T: ComplexField> pulp::WithSimd for Impl<'_, '_, T> {
			type Output = ();

			#[inline(always)]
			fn with_simd<S: Simd>(self, simd: S) {
				let Self {
					mut dst,
					tmp,
					col_start,
				} = self;
				let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), dst.nrows());
				let indices = simd.indices();
				let ncols = tmp.ncols();
				let mut j = col_start;
				while j + 4 <= ncols {
					let c0 = tmp.col(j);
					let c1 = tmp.col(j + 1);
					let c2 = tmp.col(j + 2);
					let c3 = tmp.col(j + 3);
					simd_iter!(for i in [indices] {
						let mut y = simd.read(dst.rb(), i);
						y = simd.add(y, simd.read(c0, i));
						y = simd.add(y, simd.read(c1, i));
						y = simd.add(y, simd.read(c2, i));
						y = simd.add(y, simd.read(c3, i));
						simd.write(dst.rb_mut(), i, y);
					});
					j += 4;
				}
				while j < ncols {
					let c0 = tmp.col(j);
					simd_iter!(for i in [indices] {
						let y = simd.add(simd.read(dst.rb(), i), simd.read(c0, i));
						simd.write(dst.rb_mut(), i, y);
					});
					j += 1;
				}
			}
		}
		with_dim!(M, dst.nrows());
		dispatch!(
			Impl {
				dst: dst.as_row_shape_mut(M),
				tmp: tmp.as_row_shape(M),
				col_start,
			},
			Impl,
			T
		);
	}

	/// In-place binary-tree (pairwise) reduction over `tmp`'s columns (`O(log p)` rounds),
	/// dispatching each round in parallel when `m * pairs` pays for a section and using SIMD
	/// locally otherwise, then writing or accumulating the root column into `dst`.
	#[cfg(feature = "rayon")]
	pub(super) fn reduce_cols_tree<'M, T: ComplexField>(
		mut dst: ColMut<'_, T, Dim<'M>, ContiguousFwd>,
		beta: Accum,
		mut tmp: MatMut<'_, T, Dim<'M>, usize, ContiguousFwd, isize>,
		mut par: Par,
	) {
		use rayon::prelude::*;
		let m = *dst.nrows();
		let mut active = tmp.ncols();
		while active > 1 {
			let half = active.div_ceil(2);
			let pairs = active - half;
			let (mut left_all, right_all) =
				tmp.rb_mut().subcols_mut(0, active).split_at_col_mut(half);
			let mut left = left_all.rb_mut().subcols_mut(0, pairs);
			let right = right_all.rb();
			let rw = crate::utils::cost::par_width_upto::<T>(
				&par,
				m.saturating_mul(pairs),
				crate::utils::cost::rate::matvec(),
				1,
				pairs,
			);
			if rw >= 2 {
				crate::utils::thread::with_width(par.reborrow(), rw, |par| {
					crate::utils::thread::for_each(
						par,
						rw,
						left.rb_mut()
							.par_col_iter_mut()
							.zip_eq(right.par_col_iter()),
						|(dst_col, src_col)| {
							add_assign_col_simd(dst_col, src_col);
						},
					);
				});
			} else {
				for j in 0..pairs {
					add_assign_col_simd(left.rb_mut().col_mut(j), right.col(j));
				}
			}
			active = half;
		}
		match beta {
			Accum::Replace => dst.copy_from(tmp.rb().col(0)),
			Accum::Add => add_assign_col_simd(dst, tmp.rb().col(0)),
		}
	}

	/// Cache-line-aligned row partition boundary so adjacent threads do not false-share `dst`.
	#[cfg(feature = "rayon")]
	#[inline]
	fn aligned_row_bound(
		tid: usize,
		parts: usize,
		m: usize,
		cl_elems: usize,
		align_off: usize,
	) -> usize {
		if tid == 0 {
			return 0;
		}
		if tid >= parts {
			return m;
		}
		let (raw, _) = crate::utils::thread::par_split_indices(m, tid, parts);
		if cl_elems > 1 && m >= parts.saturating_mul(cl_elems) {
			if raw <= align_off {
				align_off.min(m)
			} else {
				(align_off + ((raw - align_off) / cl_elems) * cl_elems).min(m)
			}
		} else {
			raw.min(m)
		}
	}

	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	pub fn matvec<'M, 'K, T: ComplexField>(
		dst: ColMut<'_, T, Dim<'M>, ContiguousFwd>,
		beta: Accum,
		lhs: MatRef<'_, T, Dim<'M>, Dim<'K>, ContiguousFwd, isize>,
		conj_lhs: Conj,
		rhs: ColRef<'_, T, Dim<'K>>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par,
	) {
		core::assert!(const { T::SIMD_CAPABILITIES.is_simd() });
		// One section (a split of the rows or columns); the unit is a matrix element. The
		// product reads each element once, so the rate is the streaming one.
		let size = *lhs.nrows() * *lhs.ncols();
		// a sequential call skips the cost model: it would answer 1, after reading the rate table
		let width = if par.degree() < 2 {
			1
		} else {
			crate::utils::cost::par_width::<T>(
				&par,
				size,
				crate::utils::cost::rate::matvec(),
				1,
			)
		};
		// Split rows when the destination can give every participant at least four cache lines
		// of rows: each participant then owns disjoint cache lines of `dst` and walks the K
		// columns in order, with no partial buffer and no reduction (colmat-rs#43). Tall and wide
		// products (`m != k`) keep that split. A square product instead streams whole columns
		// from 512 rows, or from 384 rows when its columns span at least 4 MiB, whose row split
		// fragmented each participant's columns into `m / width`-row slices and measured slower
		// than the column split on Zen 5 at 4T and 8T (colmat-rs#512; the scan is beside
		// `SQUARE_COLUMN_SPLIT_MIN`). Below those sizes the square row split still wins, and when
		// the column split does not pay (e.g. `K == 1` or small `K`), fall back to a row split
		// capped at `m`.
		let m = *lhs.nrows();
		let k = *lhs.ncols();
		let elem_size = core::mem::size_of::<T>();
		let cl_elems = if elem_size > 0 && 64 % elem_size == 0 {
			64 / elem_size
		} else {
			1
		};
		let min_row_slice = cl_elems.saturating_mul(4);
		let square_column_split = m == k
			&& (m >= SQUARE_COLUMN_SPLIT_MIN
				|| (m >= LARGE_SPAN_SQUARE_COLUMN_SPLIT_MIN
					&& k.saturating_mul(lhs.col_stride().unsigned_abs())
						.saturating_mul(elem_size)
						>= LARGE_SPAN_SQUARE_COLUMN_SPLIT_BYTES));
		let (width, row_split) = if width < 2 {
			(1, false)
		} else if !(m == k && square_column_split)
			&& m >= min_row_slice.saturating_mul(width)
		{
			(width, true)
		} else {
			match column_split_width::<T>(&par, m, k, width) {
				// no reduction on a row split, so it is charged the whole work
				1 => {
					let rw = crate::utils::cost::par_width_upto::<T>(
						&par,
						size,
						crate::utils::cost::rate::matvec(),
						1,
						m,
					);
					(rw, rw >= 2)
				},
				columns => (columns, false),
			}
		};
		#[cfg(not(feature = "rayon"))]
		let _ = row_split;
		crate::utils::thread::with_width(par, width, |par| match par {
			Par::Seq => {
				pub struct Impl<'a, 'M, 'K, T: ComplexField> {
					dst: ColMut<'a, T, Dim<'M>, ContiguousFwd>,
					beta: Accum,
					lhs: MatRef<'a, T, Dim<'M>, Dim<'K>, ContiguousFwd, isize>,
					conj_lhs: Conj,
					rhs: ColRef<'a, T, Dim<'K>>,
					conj_rhs: Conj,
					alpha: &'a T,
				}
				impl<'a, 'M, 'K, T: ComplexField> pulp::WithSimd for Impl<'a, 'M, 'K, T> {
					type Output = ();

					#[inline(always)]
					fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
						let Self {
							dst,
							beta,
							lhs,
							conj_lhs,
							rhs,
							conj_rhs,
							alpha,
						} = self;
						let simd = T::simd_ctx(simd);
						let M = lhs.nrows();
						let simd = SimdCtx::<T, S>::new(simd, M);
						let indices = simd.indices();
						let mut dst = dst;
						match beta {
							Accum::Add => {},
							Accum::Replace => {
								simd_iter!(for i in [indices] {
									simd.write(dst.rb_mut(), i, simd.zero());
								});
							},
						}
						for j in lhs.ncols().indices() {
							let mut dst = dst.rb_mut();
							let lhs = lhs.col(j);
							let rhs = &rhs[j];
							let rhs = conj_rhs.apply_rt(rhs);
							let rhs = rhs * alpha;
							let vrhs = simd.splat(&rhs);
							if conj_lhs == Conj::Yes {
								simd_iter!(for i in [indices] {
									let y = simd.read(dst.rb(), i);
									let x = simd.read(lhs, i);
									simd.write(
										dst.rb_mut(),
										i,
										simd.conj_mul_add(x, vrhs, y),
									);
								});
							} else {
								simd_iter!(for i in [indices] {
									let y = simd.read(dst.rb(), i);
									let x = simd.read(lhs, i);
									simd.write(
										dst.rb_mut(),
										i,
										simd.mul_add(x, vrhs, y),
									);
								});
							}
						}
					}
				}
				dispatch!(
					Impl {
						dst,
						lhs,
						conj_lhs,
						rhs,
						conj_rhs,
						beta,
						alpha,
					},
					Impl,
					T
				)
			},
			#[cfg(feature = "rayon")]
			_ if row_split => {
				let nthreads =
					core::num::NonZeroUsize::new(par.degree()).unwrap();
				use rayon::prelude::*;
				let nthreads = nthreads.get();
				let align_off = if cl_elems > 1 {
					((64 - (dst.as_ptr() as usize % 64)) % 64) / elem_size
				} else {
					0
				};
				let dst_ref = dst.rb().as_dyn_rows();
				let lhs_dyn = lhs.as_dyn_rows();
				crate::utils::thread::for_each(
					par,
					nthreads,
					(0..nthreads).into_par_iter(),
					|tid| {
						let lo = aligned_row_bound(
							tid, nthreads, m, cl_elems, align_off,
						);
						let hi = aligned_row_bound(
							tid + 1, nthreads, m, cl_elems, align_off,
						);
						if lo >= hi {
							return;
						}
						let len = hi - lo;
						make_guard!(M_SUB);
						let nrows = len.bind(M_SUB);
						// SAFETY: `aligned_row_bound` is non-decreasing in `tid` from 0 to `m`
						// and `for_each` visits each `tid` once, so each `dst` slice is disjoint.
						let dst_sub = unsafe {
							dst_ref
								.subrows(lo, len)
								.const_cast()
								.as_row_shape_mut(nrows)
						};
						let lhs_sub =
							lhs_dyn.subrows(lo, len).as_row_shape(nrows);
						matvec(
							dst_sub,
							beta,
							lhs_sub,
							conj_lhs,
							rhs,
							conj_rhs,
							alpha,
							Par::Seq,
						);
					},
				);
			},
			#[cfg(feature = "rayon")]
			_ => {
				let mut par = par;
				let nthreads =
					core::num::NonZeroUsize::new(par.degree()).unwrap();
				use rayon::prelude::*;
				let nthreads = nthreads.get();
				let req =
					temp_mat_scratch::<T>(dst.nrows().unbound(), nthreads);
				with_partials(req, move |stack| {
					alloca!('stack: {
						let tmp =
							unsafe { mat![uninit::<T>, dst.nrows(), nthreads] };
					});
					let mut tmp = tmp.try_as_col_major_mut().unwrap();
					crate::utils::thread::for_each(
						par.reborrow(),
						nthreads,
						tmp.rb_mut()
							.par_col_iter_mut()
							.zip_eq(lhs.par_col_partition(nthreads))
							.zip_eq(rhs.par_partition(nthreads)),
						|((dst, lhs), rhs)| {
							make_guard!(K);
							let K = lhs.ncols().bind(K);
							let lhs = lhs.as_col_shape(K);
							let rhs = rhs.as_row_shape(K);
							matvec(
								dst,
								Accum::Replace,
								lhs,
								conj_lhs,
								rhs,
								conj_rhs,
								alpha,
								Par::Seq,
							);
						},
					);
					// Reduce the `nthreads` partial columns of `tmp` (`m x nthreads`):
					// when `m` is wide enough to split into cache-line-aligned row chunks
					// and the reduction pays for a section, do one parallel row-chunk pass
					// (`O(m)` per thread); otherwise do an in-place binary-tree (pairwise)
					// reduction over the partial columns (`O(log p)` rounds, parallelized per
					// round whenever `m * pairs` pays for a section).
					let max_row_chunks = nthreads.min(m / cl_elems.max(1));
					let row_red_width = if max_row_chunks >= 2 {
						crate::utils::cost::par_width_upto::<T>(
							&par,
							m.saturating_mul(nthreads),
							crate::utils::cost::rate::matvec(),
							1,
							max_row_chunks,
						)
					} else {
						1
					};
					if row_red_width >= 2 {
						let align_off = if cl_elems > 1 {
							((64 - (dst.as_ptr() as usize % 64)) % 64)
								/ elem_size
						} else {
							0
						};
						let dst_ref = dst.rb().as_dyn_rows();
						let tmp_ref = tmp.rb().as_dyn_rows();
						crate::utils::thread::with_width(
							par.reborrow(),
							row_red_width,
							|par| {
								crate::utils::thread::for_each(
									par,
									row_red_width,
									(0..row_red_width).into_par_iter(),
									|tid| {
										let lo = aligned_row_bound(
											tid,
											row_red_width,
											m,
											cl_elems,
											align_off,
										);
										let hi = aligned_row_bound(
											tid + 1,
											row_red_width,
											m,
											cl_elems,
											align_off,
										);
										if lo >= hi {
											return;
										}
										let len = hi - lo;
										// SAFETY: `aligned_row_bound` is non-decreasing in `tid`
										// from 0 to `m`, so each `dst` slice is disjoint.
										let mut dst_sub = unsafe {
											dst_ref
												.subrows(lo, len)
												.const_cast()
										};
										let tmp_sub = tmp_ref.subrows(lo, len);
										match beta {
											Accum::Replace => {
												dst_sub.copy_from(
													tmp_sub.col(0),
												);
												add_assign_mat_cols_simd(
													dst_sub, tmp_sub, 1,
												);
											},
											Accum::Add => {
												add_assign_mat_cols_simd(
													dst_sub, tmp_sub, 0,
												);
											},
										}
									},
								);
							},
						);
					} else {
						reduce_cols_tree(dst, beta, tmp, par);
					}
				});
			},
		});
	}
}
mod rank_update {
	use super::*;
	use crate::assert;
	fn rank_update_imp<'M, 'N, T: ComplexField>(
		dst: MatMut<'_, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		beta: Accum,
		lhs: ColRef<'_, T, Dim<'M>, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: RowRef<'_, T, Dim<'N>>,
		conj_rhs: Conj,
		alpha: &T,
	) {
		assert!(T::SIMD_CAPABILITIES.is_simd());
		struct Impl<'a, 'M, 'N, T: ComplexField> {
			dst: MatMut<'a, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
			beta: Accum,
			lhs: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
			conj_lhs: Conj,
			rhs: RowRef<'a, T, Dim<'N>>,
			conj_rhs: Conj,
			alpha: &'a T,
		}
		impl<T: ComplexField> pulp::WithSimd for Impl<'_, '_, '_, T> {
			type Output = ();

			#[inline(always)]
			fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
				let Self {
					mut dst,
					beta,
					lhs,
					conj_lhs,
					rhs,
					conj_rhs,
					alpha,
				} = self;
				let (m, n) = dst.shape();
				let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), m);
				let indices = simd.indices();
				for j in n.indices() {
					let mut dst = dst.rb_mut().col_mut(j);
					let rhs = alpha * conj_rhs.apply_rt(&rhs[j]);
					let rhs = simd.splat(&rhs);
					if conj_lhs.is_conj() {
						match beta {
							Accum::Add => {
								simd_iter!(for i in [indices] {
									let mut acc = simd.read(dst.rb(), i);
									acc = simd.conj_mul_add(
										simd.read(lhs, i),
										rhs,
										acc,
									);
									simd.write(dst.rb_mut(), i, acc);
								});
							},
							Accum::Replace => {
								simd_iter!(for i in [indices] {
									let acc =
										simd.conj_mul(simd.read(lhs, i), rhs);
									simd.write(dst.rb_mut(), i, acc);
								});
							},
						}
					} else {
						match beta {
							Accum::Add => {
								simd_iter!(for i in [indices] {
									let mut acc = simd.read(dst.rb(), i);
									acc = simd.mul_add(
										simd.read(lhs, i),
										rhs,
										acc,
									);
									simd.write(dst.rb_mut(), i, acc);
								});
							},
							Accum::Replace => {
								simd_iter!(for i in [indices] {
									let acc = simd.mul(simd.read(lhs, i), rhs);
									simd.write(dst.rb_mut(), i, acc);
								});
							},
						}
					}
				}
			}
		}
		dispatch!(
			Impl {
				dst,
				lhs,
				conj_lhs,
				rhs,
				conj_rhs,
				beta,
				alpha,
			},
			Impl,
			T
		)
	}
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	pub fn rank_update<'M, 'N, T: ComplexField>(
		dst: MatMut<'_, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		beta: Accum,
		lhs: ColRef<'_, T, Dim<'M>, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: RowRef<'_, T, Dim<'N>>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par,
	) {
		// One section (a split of the columns); the unit is a destination element. Each element
		// takes one multiply-add on a streamed column, so the matrix-vector rate stands in for
		// it. It does not count the write-back, so it underestimates the time and the region
		// stays serial a little longer rather than dispatching too early (colmat-rs#44).
		let size = (*dst.nrows()).saturating_mul(*dst.ncols());
		let width = crate::utils::cost::par_width::<T>(
			&par,
			size,
			crate::utils::cost::rate::matvec(),
			1,
		);
		crate::utils::thread::with_width(par, width, |par| match par {
			Par::Seq => {
				rank_update_imp(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha);
			},
			#[cfg(feature = "rayon")]
			_ => {
				let nthreads =
					core::num::NonZeroUsize::new(par.degree()).unwrap();
				let nthreads = nthreads.get();
				use rayon::prelude::*;
				crate::utils::thread::for_each(
					par,
					nthreads,
					dst.par_col_partition_mut(nthreads)
						.zip(rhs.par_partition(nthreads)),
					|(dst, rhs)| {
						with_dim!(N, dst.ncols());
						rank_update_imp(
							dst.as_col_shape_mut(N),
							beta,
							lhs,
							conj_lhs,
							rhs.as_col_shape(N),
							conj_rhs,
							alpha,
						);
					},
				);
			},
		})
	}
}
mod tall_tiny {
	use super::*;
	use crate::assert;

	macro_rules! define_tall_tiny_kn {
		($name:ident, $K:expr, $N:expr) => {
			#[allow(clippy::too_many_arguments)]
			fn $name<'M, T: ComplexField>(
				dst: MatMut<'_, T, Dim<'M>, usize, ContiguousFwd>,
				beta: Accum,
				lhs: MatRef<'_, T, Dim<'M>, usize, ContiguousFwd>,
				conj_lhs: Conj,
				rhs: MatRef<'_, T>,
				conj_rhs: Conj,
				alpha: &T,
			) {
				assert!(T::SIMD_CAPABILITIES.is_simd());
				const K: usize = $K;
				const N: usize = $N;
				let rhs = core::array::from_fn(|j| {
					core::array::from_fn(|p| conj_rhs.apply_rt(&rhs[(p, j)]))
				});
				struct Impl<'a, 'M, T: ComplexField> {
					dst: MatMut<'a, T, Dim<'M>, usize, ContiguousFwd>,
					beta: Accum,
					lhs: MatRef<'a, T, Dim<'M>, usize, ContiguousFwd>,
					conj_lhs: Conj,
					rhs: [[T; K]; N],
					alpha: &'a T,
				}
				impl<'M, T: ComplexField> pulp::WithSimd for Impl<'_, 'M, T> {
					type Output = ();

					#[inline(always)]
					fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
						let Self {
							dst,
							beta,
							lhs,
							conj_lhs,
							rhs,
							alpha,
						} = self;
						let m = dst.nrows();
						let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), m);
						let unit_alpha = *alpha == one::<T>();
						let alpha = simd.splat(alpha);
						let indices = simd.indices();
						let lhs_cols: [ColRef<'_, T, Dim<'M>, ContiguousFwd>;
							K] = core::array::from_fn(|p| lhs.col(p));
						let mut dst_iter = dst.col_iter_mut();
						let mut dst_cols: [ColMut<
							'_,
							T,
							Dim<'M>,
							ContiguousFwd,
						>; N] = core::array::from_fn(|_| {
							dst_iter.next().unwrap()
						});
						let r: [[T::SimdVec<S>; K]; N] =
							core::array::from_fn(|j| {
								core::array::from_fn(|p| simd.splat(&rhs[j][p]))
							});
						macro_rules! run_loop {
							($mul:ident, $mul_add:ident, $add_dst:expr, $unit_alpha:expr) => {{
								simd_iter!(for i in [indices] {
									let a0 = simd.read(lhs_cols[0], i);
									let mut acc: [T::SimdVec<S>; N] =
										core::array::from_fn(|j| {
											simd.$mul(a0, r[j][0])
										});
									for p in 1..K {
										let ap = simd.read(lhs_cols[p], i);
										for j in 0..N {
											acc[j] = simd.$mul_add(
												ap, r[j][p], acc[j],
											);
										}
									}
									for j in 0..N {
										let scaled = if $unit_alpha {
											acc[j]
										} else {
											simd.mul(acc[j], alpha)
										};
										let out = if $add_dst {
											simd.add(
												simd.read(
													dst_cols[j].rb(),
													i,
												),
												scaled,
											)
										} else {
											scaled
										};
										simd.write(
											dst_cols[j].rb_mut(),
											i,
											out,
										);
									}
								});
							}};
						}
						if const { !T::IS_REAL } && conj_lhs.is_conj() {
							match (beta, unit_alpha) {
								(Accum::Replace, true) => {
									run_loop!(
										conj_mul,
										conj_mul_add,
										false,
										true
									)
								},
								(Accum::Replace, false) => {
									run_loop!(
										conj_mul,
										conj_mul_add,
										false,
										false
									)
								},
								(Accum::Add, true) => {
									run_loop!(
										conj_mul,
										conj_mul_add,
										true,
										true
									)
								},
								(Accum::Add, false) => {
									run_loop!(
										conj_mul,
										conj_mul_add,
										true,
										false
									)
								},
							}
						} else {
							match (beta, unit_alpha) {
								(Accum::Replace, true) => {
									run_loop!(mul, mul_add, false, true)
								},
								(Accum::Replace, false) => {
									run_loop!(mul, mul_add, false, false)
								},
								(Accum::Add, true) => {
									run_loop!(mul, mul_add, true, true)
								},
								(Accum::Add, false) => {
									run_loop!(mul, mul_add, true, false)
								},
							}
						}
					}
				}
				dispatch!(
					Impl {
						dst,
						beta,
						lhs,
						conj_lhs,
						rhs,
						alpha,
					},
					Impl,
					T
				);
			}
		};
	}

	define_tall_tiny_kn!(tall_tiny_2x2, 2, 2);
	define_tall_tiny_kn!(tall_tiny_2x3, 2, 3);
	define_tall_tiny_kn!(tall_tiny_2x4, 2, 4);
	define_tall_tiny_kn!(tall_tiny_3x2, 3, 2);
	define_tall_tiny_kn!(tall_tiny_3x3, 3, 3);
	define_tall_tiny_kn!(tall_tiny_3x4, 3, 4);
	define_tall_tiny_kn!(tall_tiny_4x2, 4, 2);
	define_tall_tiny_kn!(tall_tiny_4x3, 4, 3);
	define_tall_tiny_kn!(tall_tiny_4x4, 4, 4);

	#[allow(clippy::too_many_arguments)]
	pub fn matmul<'M, 'N, 'K, T: ComplexField>(
		dst: MatMut<'_, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		beta: Accum,
		lhs: MatRef<'_, T, Dim<'M>, Dim<'K>, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, Dim<'K>, Dim<'N>>,
		conj_rhs: Conj,
		alpha: &T,
	) {
		let k = *lhs.ncols();
		let n = *dst.ncols();
		let dst = dst.as_dyn_cols_mut();
		let lhs = lhs.as_dyn_cols();
		let rhs = rhs.as_dyn();
		match (k, n) {
			(2, 2) => {
				tall_tiny_2x2(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(2, 3) => {
				tall_tiny_2x3(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(2, 4) => {
				tall_tiny_2x4(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(3, 2) => {
				tall_tiny_3x2(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(3, 3) => {
				tall_tiny_3x3(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(3, 4) => {
				tall_tiny_3x4(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(4, 2) => {
				tall_tiny_4x2(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(4, 3) => {
				tall_tiny_4x3(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			(4, 4) => {
				tall_tiny_4x4(dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha)
			},
			_ => unreachable!(
				"tall_tiny::matmul called with unsupported (k={k}, n={n})"
			),
		}
	}

	macro_rules! define_tall_tiny_tiled_k {
		($name:ident, $K:expr) => {
			#[allow(clippy::too_many_arguments)]
			fn $name<'M, T: ComplexField>(
				dst: MatMut<'_, T, Dim<'M>, usize, ContiguousFwd>,
				beta: Accum,
				lhs: MatRef<'_, T, Dim<'M>, usize, ContiguousFwd>,
				conj_lhs: Conj,
				rhs: MatRef<'_, T>,
				conj_rhs: Conj,
				alpha: &T,
			) {
				assert!(T::SIMD_CAPABILITIES.is_simd());
				const K: usize = $K;
				struct Impl<'a, 'M, T: ComplexField> {
					dst: MatMut<'a, T, Dim<'M>, usize, ContiguousFwd>,
					beta: Accum,
					lhs: MatRef<'a, T, Dim<'M>, usize, ContiguousFwd>,
					conj_lhs: Conj,
					rhs: MatRef<'a, T>,
					conj_rhs: Conj,
					alpha: &'a T,
				}
				impl<'M, T: ComplexField> pulp::WithSimd for Impl<'_, 'M, T> {
					type Output = ();

					#[inline(always)]
					fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
						let Self {
							mut dst,
							beta,
							lhs,
							conj_lhs,
							rhs,
							conj_rhs,
							alpha,
						} = self;
						let m_total = *dst.nrows();
						let n = dst.ncols();
						let unit_alpha = *alpha == one::<T>();
						let elem_size = core::mem::size_of::<T>().max(1);
						let raw_tile =
							TALL_TINY_TILE_BYTES / ((K + 1) * elem_size);
						let tile_rows = (raw_tile & !63).max(64);
						let mut row = 0;
						while row < m_total {
							let len = Ord::min(tile_rows, m_total - row);
							with_dim!(TILE, len);
							let mut dst_tile = dst
								.rb_mut()
								.as_dyn_rows_mut()
								.subrows_mut(row, len)
								.as_row_shape_mut(TILE);
							let lhs_tile = lhs
								.as_dyn_rows()
								.subrows(row, len)
								.as_row_shape(TILE);
							let simd =
								SimdCtx::<T, S>::new(T::simd_ctx(simd), TILE);
							let alpha_v = simd.splat(alpha);
							let lhs_cols: [ColRef<
								'_,
								T,
								Dim<'_>,
								ContiguousFwd,
							>; K] = core::array::from_fn(|p| lhs_tile.col(p));
							let indices = simd.batch_indices::<4>();
							for j in 0..n {
								let rj: [T::SimdVec<S>; K] =
									core::array::from_fn(|p| {
										let v =
											conj_rhs.apply_rt(&rhs[(p, j)]);
										simd.splat(&v)
									});
								let mut dst_col =
									dst_tile.rb_mut().col_mut(j);
								macro_rules! run_col {
									($mul:ident, $mul_add:ident, $add_dst:expr, $unit_alpha:expr) => {{
										let (
											head,
											body_batch,
											body_item,
											tail,
										) = &indices;
										macro_rules! step_one {
											($idx:expr) => {{
												let i = $idx;
												let mut acc = simd.$mul(
													simd.read(lhs_cols[0], i),
													rj[0],
												);
												for p in 1..K {
													acc = simd.$mul_add(
														simd.read(
															lhs_cols[p],
															i,
														),
														rj[p],
														acc,
													);
												}
												let scaled = if $unit_alpha {
													acc
												} else {
													simd.mul(acc, alpha_v)
												};
												let out = if $add_dst {
													simd.add(
														simd.read(
															dst_col.rb(),
															i,
														),
														scaled,
													)
												} else {
													scaled
												};
												simd.write(
													dst_col.rb_mut(),
													i,
													out,
												);
											}};
										}
										if let &Some(i) = head {
											step_one!(i);
										}
										for [i0, i1, i2, i3] in
											body_batch.clone()
										{
											let mut acc0 = simd.$mul(
												simd.read(lhs_cols[0], i0),
												rj[0],
											);
											let mut acc1 = simd.$mul(
												simd.read(lhs_cols[0], i1),
												rj[0],
											);
											let mut acc2 = simd.$mul(
												simd.read(lhs_cols[0], i2),
												rj[0],
											);
											let mut acc3 = simd.$mul(
												simd.read(lhs_cols[0], i3),
												rj[0],
											);
											for p in 1..K {
												let a0 =
													simd.read(lhs_cols[p], i0);
												let a1 =
													simd.read(lhs_cols[p], i1);
												let a2 =
													simd.read(lhs_cols[p], i2);
												let a3 =
													simd.read(lhs_cols[p], i3);
												acc0 = simd.$mul_add(
													a0, rj[p], acc0,
												);
												acc1 = simd.$mul_add(
													a1, rj[p], acc1,
												);
												acc2 = simd.$mul_add(
													a2, rj[p], acc2,
												);
												acc3 = simd.$mul_add(
													a3, rj[p], acc3,
												);
											}
											if !$unit_alpha {
												acc0 = simd.mul(acc0, alpha_v);
												acc1 = simd.mul(acc1, alpha_v);
												acc2 = simd.mul(acc2, alpha_v);
												acc3 = simd.mul(acc3, alpha_v);
											}
											if $add_dst {
												let d0 =
													simd.read(dst_col.rb(), i0);
												let d1 =
													simd.read(dst_col.rb(), i1);
												let d2 =
													simd.read(dst_col.rb(), i2);
												let d3 =
													simd.read(dst_col.rb(), i3);
												acc0 = simd.add(d0, acc0);
												acc1 = simd.add(d1, acc1);
												acc2 = simd.add(d2, acc2);
												acc3 = simd.add(d3, acc3);
											}
											simd.write(
												dst_col.rb_mut(),
												i0,
												acc0,
											);
											simd.write(
												dst_col.rb_mut(),
												i1,
												acc1,
											);
											simd.write(
												dst_col.rb_mut(),
												i2,
												acc2,
											);
											simd.write(
												dst_col.rb_mut(),
												i3,
												acc3,
											);
										}
										for i in body_item.clone() {
											step_one!(i);
										}
										if let &Some(i) = tail {
											step_one!(i);
										}
									}};
								}
								if const { !T::IS_REAL } && conj_lhs.is_conj() {
									match (beta, unit_alpha) {
										(Accum::Replace, true) => {
											run_col!(
												conj_mul,
												conj_mul_add,
												false,
												true
											)
										},
										(Accum::Replace, false) => {
											run_col!(
												conj_mul,
												conj_mul_add,
												false,
												false
											)
										},
										(Accum::Add, true) => {
											run_col!(
												conj_mul,
												conj_mul_add,
												true,
												true
											)
										},
										(Accum::Add, false) => {
											run_col!(
												conj_mul,
												conj_mul_add,
												true,
												false
											)
										},
									}
								} else {
									match (beta, unit_alpha) {
										(Accum::Replace, true) => {
											run_col!(mul, mul_add, false, true)
										},
										(Accum::Replace, false) => {
											run_col!(mul, mul_add, false, false)
										},
										(Accum::Add, true) => {
											run_col!(mul, mul_add, true, true)
										},
										(Accum::Add, false) => {
											run_col!(mul, mul_add, true, false)
										},
									}
								}
							}
							row += len;
						}
					}
				}
				dispatch!(
					Impl {
						dst,
						beta,
						lhs,
						conj_lhs,
						rhs,
						conj_rhs,
						alpha,
					},
					Impl,
					T
				);
			}
		};
	}

	define_tall_tiny_tiled_k!(tall_tiny_tiled_k2, 2);
	define_tall_tiny_tiled_k!(tall_tiny_tiled_k3, 3);
	define_tall_tiny_tiled_k!(tall_tiny_tiled_k4, 4);

	#[allow(clippy::too_many_arguments)]
	pub fn matmul_tiled<'M, 'N, 'K, T: ComplexField>(
		dst: MatMut<'_, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		beta: Accum,
		lhs: MatRef<'_, T, Dim<'M>, Dim<'K>, ContiguousFwd>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, Dim<'K>, Dim<'N>>,
		conj_rhs: Conj,
		alpha: &T,
	) {
		let k = *lhs.ncols();
		let dst = dst.as_dyn_cols_mut();
		let lhs = lhs.as_dyn_cols();
		let rhs = rhs.as_dyn();
		match k {
			2 => tall_tiny_tiled_k2(
				dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha,
			),
			3 => tall_tiny_tiled_k3(
				dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha,
			),
			4 => tall_tiny_tiled_k4(
				dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha,
			),
			_ => unreachable!(
				"tall_tiny::matmul_tiled called with unsupported k={k}"
			),
		}
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn matmul_imp<'M, 'N, 'K, T: ComplexField>(
	dst: MatMut<'_, T, Dim<'M>, Dim<'N>>,
	beta: Accum,
	lhs: MatRef<'_, T, Dim<'M>, Dim<'K>>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, Dim<'K>, Dim<'N>>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par,
	allow_nano: bool,
) {
	let mut dst = dst;
	let M = dst.nrows();
	let N = dst.ncols();
	let K = lhs.ncols();
	if *M == 0 || *N == 0 {
		return;
	}
	if *K == 0 {
		if beta == Accum::Replace {
			dst.fill(zero());
		}
		return;
	}
	let mut lhs = lhs;
	let mut rhs = rhs;
	if const { T::SIMD_CAPABILITIES.is_simd() } {
		if dst.row_stride() < 0 {
			dst = dst.reverse_rows_mut();
			lhs = lhs.reverse_rows();
		}
		if dst.col_stride() < 0 {
			dst = dst.reverse_cols_mut();
			rhs = rhs.reverse_cols();
		}
		if lhs.col_stride() < 0 {
			lhs = lhs.reverse_cols();
			rhs = rhs.reverse_rows();
		}
		if dst.ncols().unbound() == 1 {
			let first = dst.ncols().check(0);
			if let (Some(dst), Some(lhs)) =
				(dst.rb_mut().try_as_col_major_mut(), lhs.try_as_col_major())
			{
				matvec_colmajor::matvec(
					dst.col_mut(first),
					beta,
					lhs,
					conj_lhs,
					rhs.col(first),
					conj_rhs,
					alpha,
					par,
				);
				return;
			}
			if let (Some(rhs), Some(lhs)) =
				(rhs.try_as_col_major(), lhs.try_as_row_major())
			{
				matvec_rowmajor::matvec(
					dst.col_mut(first),
					beta,
					lhs,
					conj_lhs,
					rhs.col(first),
					conj_rhs,
					alpha,
					par,
				);
				return;
			}
		}
		if dst.nrows().unbound() == 1 {
			let mut dst = dst.rb_mut().transpose_mut();
			let (rhs, lhs) = (lhs.transpose(), rhs.transpose());
			let (conj_rhs, conj_lhs) = (conj_lhs, conj_rhs);
			let first = dst.ncols().check(0);
			if let (Some(dst), Some(lhs)) =
				(dst.rb_mut().try_as_col_major_mut(), lhs.try_as_col_major())
			{
				matvec_colmajor::matvec(
					dst.col_mut(first),
					beta,
					lhs,
					conj_lhs,
					rhs.col(first),
					conj_rhs,
					alpha,
					par,
				);
				return;
			}
			if let (Some(rhs), Some(lhs)) =
				(rhs.try_as_col_major(), lhs.try_as_row_major())
			{
				matvec_rowmajor::matvec(
					dst.col_mut(first),
					beta,
					lhs,
					conj_lhs,
					rhs.col(first),
					conj_rhs,
					alpha,
					par,
				);
				return;
			}
		}
		if *K == 1 {
			let z = K.idx(0);
			if let (Some(dst), Some(lhs)) =
				(dst.rb_mut().try_as_col_major_mut(), lhs.try_as_col_major())
			{
				rank_update::rank_update(
					dst,
					beta,
					lhs.col(z),
					conj_lhs,
					rhs.row(z),
					conj_rhs,
					alpha,
					par,
				);
				return;
			}
			if let (Some(dst), Some(rhs)) =
				(dst.rb_mut().try_as_row_major_mut(), rhs.try_as_row_major())
			{
				let dst = dst.transpose_mut();
				let rhs = rhs.row(z).transpose();
				let lhs = lhs.col(z).transpose();
				rank_update::rank_update(
					dst, beta, rhs, conj_rhs, lhs, conj_lhs, alpha, par,
				);
				return;
			}
		}
		macro_rules! gemm_call {
			($kind:ident, $ty:ty, $nanogemm:ident) => {
				unsafe {
					let dst = core::mem::transmute_copy::<
						MatMut<'_, T, Dim<'M>, Dim<'N>>,
						MatMut<'_, $ty, Dim<'M>, Dim<'N>>,
					>(&dst);
					let lhs = core::mem::transmute_copy::<
						MatRef<'_, T, Dim<'M>, Dim<'K>>,
						MatRef<'_, $ty, Dim<'M>, Dim<'K>>,
					>(&lhs);
					let rhs = core::mem::transmute_copy::<
						MatRef<'_, T, Dim<'K>, Dim<'N>>,
						MatRef<'_, $ty, Dim<'K>, Dim<'N>>,
					>(&rhs);
					let alpha_val =
						*core::mem::transmute_copy::<&T, &$ty>(&alpha);
					let dst_lhs_col_major =
						dst.row_stride() == 1 && lhs.row_stride() == 1;
					let is_seq = matches!(par, Par::Seq)
						|| crate::utils::cost::par_width::<T>(
							&par,
							(*M).saturating_mul(*N).saturating_mul(*K),
							crate::utils::cost::rate::gemm_mac(),
							1,
						) <= 1;
					let route = select_native_matmul_route(
						*M,
						*N,
						*K,
						core::mem::size_of::<$ty>(),
						allow_nano,
						split_complex::enabled::<$ty>(),
						dst_lhs_col_major,
						is_seq,
					);
					let route = adjust_tall_tiny_route_for_host(
						route,
						*M,
						*N,
						*K,
						<$ty as ComplexField>::IS_REAL,
					);
					#[cfg(all(test, feature = "std"))]
					LAST_NATIVE_MATMUL_ROUTE
						.with(|slot| slot.set(Some(route)));
					match route {
						NativeMatmulRoute::TallTinySmallKernel => {
							let dst = dst.try_as_col_major_mut().unwrap();
							let lhs = lhs.try_as_col_major().unwrap();
							tall_tiny::matmul(
								dst, beta, lhs, conj_lhs, rhs, conj_rhs,
								&alpha_val,
							);
							return;
						},
						NativeMatmulRoute::TallTinyTiledKernel => {
							let dst = dst.try_as_col_major_mut().unwrap();
							let lhs = lhs.try_as_col_major().unwrap();
							tall_tiny::matmul_tiled(
								dst, beta, lhs, conj_lhs, rhs, conj_rhs,
								&alpha_val,
							);
							return;
						},
						NativeMatmulRoute::NanoGemm => {
							nano_gemm::planless::$nanogemm(
								*M,
								*N,
								*K,
								dst.as_ptr_mut(),
								dst.row_stride(),
								dst.col_stride(),
								lhs.as_ptr(),
								lhs.row_stride(),
								lhs.col_stride(),
								rhs.as_ptr(),
								rhs.row_stride(),
								rhs.col_stride(),
								match beta {
									Accum::Replace => core::mem::zeroed(),
									Accum::Add => {
										<$ty as ComplexFieldExt>::from_f64(1.0)
									},
								},
								alpha_val,
								conj_lhs == Conj::Yes,
								conj_rhs == Conj::Yes,
							);
							return;
						},
						NativeMatmulRoute::GeneralGemm => {
							let _ = match par {
								#[cfg(feature = "threadteam")]
								Par::Team(team) => {
									// the team path runs both kernels below on the team. On
									// x86_64 the `private_gemm_x86` kernel runs on the team's own members
									// (its packing and job queue, gated by `pays(.., 2 sections)`); elsewhere
									// one sequential gemm per member on its own tile of the output
									crate::utils::team::gemm_team::<$ty>(
										team,
										M.unbound(),
										N.unbound(),
										K.unbound(),
										$crate::utils::cost::gemm_ns_per_mac::<T>(),
										dst.as_ptr_mut(),
										dst.col_stride(),
										dst.row_stride(),
										beta != Accum::Replace,
										lhs.as_ptr(),
										lhs.col_stride(),
										lhs.row_stride(),
										rhs.as_ptr(),
										rhs.col_stride(),
										rhs.row_stride(),
										match beta {
											Accum::Replace => {
												core::mem::zeroed()
											},
											Accum::Add => {
												<$ty as ComplexFieldExt>::from_f64(
													1.0,
												)
											},
										},
										alpha_val,
										conj_lhs == Conj::Yes,
										conj_rhs == Conj::Yes,
									);
									return;
								},
								other => other,
							};
							#[cfg(all(
								target_arch = "x86_64",
								feature = "std"
							))]
							{
								use private_gemm_x86::*;
								let feat = crate::utils::x86_gemm_instr();
								if let Some(feat) = feat {
									gemm(
										DType::$kind,
										IType::U64,
										feat,
										*M,
										*N,
										*K,
										dst.as_ptr_mut() as *mut (),
										dst.row_stride(),
										dst.col_stride(),
										core::ptr::null(),
										core::ptr::null(),
										DstKind::Full,
										match beta {
											$crate::Accum::Replace => {
												Accum::Replace
											},
											$crate::Accum::Add => Accum::Add,
										},
										lhs.as_ptr() as *const (),
										lhs.row_stride(),
										lhs.col_stride(),
										conj_lhs == Conj::Yes,
										core::ptr::null(),
										0,
										rhs.as_ptr() as *const (),
										rhs.row_stride(),
										rhs.col_stride(),
										conj_rhs == Conj::Yes,
										&raw const alpha_val as *const (),
										// one thread: a team returned above (`gemm_team`), so `par`
										// is sequential here
										1,
										// a team is the only parallel route: the `gemm` crate's own
										// parallelism is never handed a thread (the team runs the
										// kernel on its members instead, or the kernel stays serial)
									);
									return;
								}
							}
							{
								split_complex::gemm(
									M.unbound(),
									N.unbound(),
									K.unbound(),
									dst.as_ptr_mut(),
									dst.col_stride(),
									dst.row_stride(),
									beta != Accum::Replace,
									lhs.as_ptr(),
									lhs.col_stride(),
									lhs.row_stride(),
									rhs.as_ptr(),
									rhs.col_stride(),
									rhs.row_stride(),
									match beta {
										Accum::Replace => core::mem::zeroed(),
										Accum::Add => {
											<$ty as ComplexFieldExt>::from_f64(
												1.0,
											)
										},
									},
									alpha_val,
									conj_lhs == Conj::Yes,
									conj_rhs == Conj::Yes,
								);
								return;
							}
						},
					}
				};
			};
		}
		if const { T::IS_NATIVE_F64 } {
			gemm_call!(F64, f64, execute_f64);
		}
		if const { T::IS_NATIVE_C64 } {
			gemm_call!(C64, num_complex::Complex<f64>, execute_c64);
		}
		if const { T::IS_NATIVE_F32 } {
			gemm_call!(F32, f32, execute_f32);
		}
		if const { T::IS_NATIVE_C32 } {
			gemm_call!(C32, num_complex::Complex<f32>, execute_c32);
		}
		if const {
			!(T::IS_NATIVE_F64
				|| T::IS_NATIVE_F32
				|| T::IS_NATIVE_C64
				|| T::IS_NATIVE_C32)
		} {
			if let (Some(dst), Some(lhs)) =
				(dst.rb_mut().try_as_col_major_mut(), lhs.try_as_col_major())
			{
				matmul_vertical::matmul_simd(
					dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
				);
				return;
			}
			if let (Some(dst), Some(rhs)) =
				(dst.rb_mut().try_as_row_major_mut(), rhs.try_as_row_major())
			{
				matmul_vertical::matmul_simd(
					dst.transpose_mut(),
					beta,
					rhs.transpose(),
					conj_rhs,
					lhs.transpose(),
					conj_lhs,
					alpha,
					par,
				);
				return;
			}
			if let (Some(lhs), Some(rhs)) =
				(lhs.try_as_row_major(), rhs.try_as_col_major())
			{
				matmul_horizontal::matmul_simd(
					dst, beta, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
				);
				return;
			}
		}
	}
	match par {
		Par::Seq => {
			for j in dst.ncols().indices() {
				for i in dst.nrows().indices() {
					let dst = &mut dst[(i, j)];
					let mut acc = dot::inner_prod_schoolbook(
						lhs.row(i),
						conj_lhs,
						rhs.col(j),
						conj_rhs,
					);
					acc = alpha * acc;
					if let Accum::Add = beta {
						acc = &*dst + acc;
					}
					*dst = acc;
				}
			}
		},
		#[cfg(feature = "rayon")]
		_ => {
			let nthreads = core::num::NonZeroUsize::new(par.degree()).unwrap();
			use rayon::prelude::*;
			let nthreads = nthreads.get();
			let m = *dst.nrows();
			let n = *dst.ncols();
			let task_count = m * n;
			let task_per_thread = task_count.msrv_div_ceil(nthreads);
			let dst = dst.rb();
			crate::utils::thread::for_each(
				par,
				nthreads,
				(0..nthreads).into_par_iter(),
				|tid| {
					let task_idx = tid * task_per_thread;
					if task_idx >= task_count {
						return;
					}
					let ntasks =
						Ord::min(task_per_thread, task_count - task_idx);
					for ij in 0..ntasks {
						let ij = task_idx + ij;
						let i = dst.nrows().check(ij % m);
						let j = dst.ncols().check(ij / m);
						let mut dst = unsafe { dst.const_cast() };
						let dst = &mut dst[(i, j)];
						let mut acc = dot::inner_prod_schoolbook(
							lhs.row(i),
							conj_lhs,
							rhs.col(j),
							conj_rhs,
						);
						acc = alpha * acc;
						if let Accum::Add = beta {
							acc = &*dst + acc;
						}
						*dst = acc;
					}
				},
			);
		},
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// `alpha * sum_p op(lhs[i, p]) * op(rhs[p, j])` written into the uninitialized slot `(i, j)` of
/// `dst`: read through raw pointers, written with `ptr::write`, no reference to the slot.
///
/// # Safety
/// The pointers and strides describe valid `m x k`, `k x n` and `m x n` matrices with `i < m`,
/// `j < n`; `dst` does not overlap the operands.
#[inline(always)]
unsafe fn matmul_uninit_one<T: ComplexField>(
	dst: *mut MaybeUninit<T>,
	(dst_rs, dst_cs): (isize, isize),
	lhs: *const T,
	(lhs_rs, lhs_cs): (isize, isize),
	rhs: *const T,
	(rhs_rs, rhs_cs): (isize, isize),
	k: usize,
	(i, j): (usize, usize),
	(conj_lhs, conj_rhs): (Conj, Conj),
	alpha: &T,
) {
	let mut acc: T = zero();
	for p in 0..k {
		let l =
			unsafe { &*lhs.offset(i as isize * lhs_rs + p as isize * lhs_cs) };
		let r =
			unsafe { &*rhs.offset(p as isize * rhs_rs + j as isize * rhs_cs) };
		acc = &conj_lhs.apply_rt(l) * &conj_rhs.apply_rt(r) + acc;
	}
	unsafe {
		dst.offset(i as isize * dst_rs + j as isize * dst_cs)
			.write(MaybeUninit::new(alpha * &acc));
	}
}

/// The body of [`matmul_with_conj_uninit`], on dynamic shapes: every logical element of `dst` is
/// written through raw pointers before it returns, and its prior contents are never read.
fn matmul_uninit_imp<T: ComplexField>(
	dst: MatUninitMut<'_, T>,
	lhs: MatRef<'_, T>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
) {
	let m = dst.nrows();
	let n = dst.ncols();
	let k = lhs.ncols();
	precondition(m, n, lhs.nrows(), k, rhs.nrows(), rhs.ncols());
	if m == 0 || n == 0 {
		return;
	}
	let ptr = dst.as_ptr_mut();
	let (dst_rs, dst_cs) = (dst.row_stride(), dst.col_stride());
	// zeros through raw writes, after which the destination is initialized
	let fill_zero = || {
		for j in 0..n {
			for i in 0..m {
				unsafe {
					ptr.offset(i as isize * dst_rs + j as isize * dst_cs)
						.write(MaybeUninit::new(zero()));
				}
			}
		}
	};
	if k == 0 {
		// an empty product is zero; the kernels below write nothing when the depth is empty
		fill_zero();
		return;
	}
	// Route a one-column product whose lhs is row-major (column stride +-1, row stride not +-1)
	// and whose rhs is contiguous in the matching direction to `matmul_imp`'s `matvec_rowmajor`
	// kernel (tensor4all/tenferro-rs#3039). The x86 native block below would run its full GEMM
	// kernel instead, which is 2-3x slower and accumulates in a different order than the
	// transposed `m == 1` path. Column-major `n == 1` (`lhs.row_stride()` in `{1, -1}`) stays
	// on `private_gemm_x86`, as decided in tensor4all/faer#200.
	let rowmajor_matvec = n == 1
		&& !matches!(lhs.row_stride(), 1 | -1)
		&& matches!(lhs.col_stride(), 1 | -1)
		&& rhs.row_stride() == lhs.col_stride();
	if m == 1 || rowmajor_matvec {
		// `matmul_imp` sends a one-row product (and a row-major one-column product) to its
		// `matvec_*` kernels. The x86 native block below would run its full GEMM kernel instead,
		// which is 2-3x slower and accumulates in a different order (tensor4all/faer#200,
		// tensor4all/tenferro-rs#3039). Initialize the O(m + n) destination and take the same
		// route; its prior contents are still never read, and a non-x86 target already reaches
		// this path through the native fallback below.
		fill_zero();
		// SAFETY: `fill_zero` wrote every logical element, so the destination is initialized.
		let dst = unsafe {
			MatMut::from_raw_parts_mut(ptr as *mut T, m, n, dst_rs, dst_cs)
		};
		matmul_with_conj(
			dst,
			Accum::Replace,
			lhs,
			conj_lhs,
			rhs,
			conj_rhs,
			alpha,
			par,
		);
		return;
	}
	// The native types on x86_64 with AVX2 or AVX-512: `t4a-private-gemm-x86` with
	// `Accum::Replace`, which writes every element in its first depth block and never loads the
	// destination before that (on a `Par::Team`, `gemm_team` takes the same kernel). The `gemm`
	// and `nano-gemm` crates are not given uninitialized storage: `gemm`'s GEMV forms a
	// `&mut [T]` of the destination and its Apple AMX kernel copies partial tiles of it before
	// checking `alpha`, and `nano-gemm` scales it by `beta`.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	{
		macro_rules! gemm_call {
			($kind:ident, $ty:ty) => {
				unsafe {
					use private_gemm_x86::*;
					let feat = crate::utils::x86_gemm_instr();
					if let Some(feat) = feat {
						let alpha: $ty = core::mem::transmute_copy(&alpha);
						let dst = ptr as *mut $ty;
						let (lhs_p, rhs_p) = (lhs.as_ptr() as *const $ty, rhs.as_ptr() as *const $ty);
						#[cfg(feature = "threadteam")]
						if let Par::Team(team) = par {
							// the same instruction set test as `gemm_team`'s, so it takes the kernel
							crate::utils::team::gemm_team::<$ty>(
								team,
								m,
								n,
								k,
								crate::utils::cost::gemm_ns_per_mac::<T>(),
								dst,
								dst_cs,
								dst_rs,
								false,
								lhs_p,
								lhs.col_stride(),
								lhs.row_stride(),
								rhs_p,
								rhs.col_stride(),
								rhs.row_stride(),
								core::mem::zeroed(),
								alpha,
								conj_lhs == Conj::Yes,
								conj_rhs == Conj::Yes,
							);
							return;
						}
						gemm(
							DType::$kind,
							IType::U64,
							feat,
							m,
							n,
							k,
							dst as *mut (),
							dst_rs,
							dst_cs,
							core::ptr::null(),
							core::ptr::null(),
							DstKind::Full,
							Accum::Replace,
							lhs_p as *const (),
							lhs.row_stride(),
							lhs.col_stride(),
							conj_lhs == Conj::Yes,
							core::ptr::null(),
							0,
							rhs_p as *const (),
							rhs.row_stride(),
							rhs.col_stride(),
							conj_rhs == Conj::Yes,
							&raw const alpha as *const (),
							1,
						);
						return;
					}
				}
			};
		}
		if const { T::IS_NATIVE_F64 } {
			gemm_call!(F64, f64);
		}
		if const { T::IS_NATIVE_C64 } {
			gemm_call!(C64, num_complex::Complex<f64>);
		}
		if const { T::IS_NATIVE_F32 } {
			gemm_call!(F32, f32);
		}
		if const { T::IS_NATIVE_C32 } {
			gemm_call!(C32, num_complex::Complex<f32>);
		}
	}
	if const {
		T::IS_NATIVE_F64
			|| T::IS_NATIVE_C64
			|| T::IS_NATIVE_F32
			|| T::IS_NATIVE_C32
	} {
		// a native type without that kernel: initialize, then the ordinary product, which
		// overwrites the zeros without reading them (the zero pass is the cost the kernel route
		// avoids)
		fill_zero();
		let dst = unsafe {
			MatMut::from_raw_parts_mut(ptr as *mut T, m, n, dst_rs, dst_cs)
		};
		matmul_with_conj(
			dst,
			Accum::Replace,
			lhs,
			conj_lhs,
			rhs,
			conj_rhs,
			alpha,
			par,
		);
		return;
	}
	// any other scalar: one dot product per element, by columns (a column per task on a team)
	let (dst_w, lhs_w, rhs_w) = (
		crate::utils::thread::Ptr(ptr),
		crate::utils::thread::Ptr(lhs.as_ptr() as *mut T),
		crate::utils::thread::Ptr(rhs.as_ptr() as *mut T),
	);
	let lhs_s = (lhs.row_stride(), lhs.col_stride());
	let rhs_s = (rhs.row_stride(), rhs.col_stride());
	let alpha = &alpha;
	let column = move |j: usize| {
		let (dst_w, lhs_w, rhs_w) = (dst_w, lhs_w, rhs_w);
		for i in 0..m {
			// SAFETY: the shapes were checked by `precondition`; `dst` is exclusive and does not
			// overlap the operands (the caller's contract); each column is written by one task
			unsafe {
				matmul_uninit_one(
					dst_w.0,
					(dst_rs, dst_cs),
					lhs_w.0,
					lhs_s,
					rhs_w.0,
					rhs_s,
					k,
					(i, j),
					(conj_lhs, conj_rhs),
					alpha,
				)
			}
		}
	};
	match par {
		Par::Seq => (0..n).for_each(column),
		#[cfg(feature = "threadteam")]
		par => {
			use rayon::prelude::*;
			let degree = par.degree();
			crate::utils::thread::for_each(
				par,
				degree,
				(0..n).into_par_iter(),
				column,
			);
		},
		#[cfg(not(feature = "threadteam"))]
		_ => (0..n).for_each(column),
	}
}

/// computes `alpha * op(lhs) * op(rhs)` into a destination whose elements may be uninitialized,
/// and returns it as an initialized [`MatMut`].
///
/// This is the overwrite-only entry for callers that hold `MaybeUninit<T>` storage and do not
/// want an output-sized initialization pass before the product (upstream request
/// sarah-quinones/faer-rs#269). The destination's prior contents are never read, no `&T` or
/// `&mut T` to one of its elements is formed before the element is written, and every logical
/// element is written before the function returns. Only then is the returned [`MatMut`] formed.
/// If the call panics, the storage stays `MaybeUninit<T>` (some elements may have been written)
/// and nothing is exposed as initialized.
///
/// The output-sized initialization pass is skipped for the native types on x86_64 with AVX2 or
/// AVX-512, and for other scalar types. On other targets the native types are zero-filled first
/// and then multiplied as by [`matmul_with_conj`].
///
/// The parallelism is the explicit `par`. The operands must not overlap the destination, and the
/// destination's elements must not overlap each other: the safe slice constructors of
/// [`MatUninitMut`] check this, and the raw constructor requires it.
///
/// # example
///
/// ```
/// use core::mem::MaybeUninit;
/// use colmat::linalg::matmul::matmul_with_conj_uninit;
/// use colmat::{mat, Conj, MatUninitMut, Par};
///
/// let lhs = mat![[1.0_f64, 2.0], [3.0, 4.0]];
/// let rhs = mat![[5.0_f64, 6.0], [7.0, 8.0]];
/// let mut storage = [MaybeUninit::<f64>::uninit(); 4];
/// let dst = MatUninitMut::from_column_major_slice_mut(&mut storage, 2, 2);
/// let result = matmul_with_conj_uninit(dst, lhs.as_ref(), Conj::No, rhs.as_ref(), Conj::No, 1.0, Par::Seq);
/// assert_eq!(result[(0, 0)], 19.0);
/// ```
#[track_caller]
#[inline]
pub fn matmul_with_conj_uninit<
	'a,
	T: ComplexField,
	M: Shape,
	N: Shape,
	K: Shape,
	RStride: Stride,
	CStride: Stride,
>(
	dst: MatUninitMut<'a, T, M, N, RStride, CStride>,
	lhs: impl AsMatRef<T = T, Rows = M, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
) -> MatMut<'a, T, M, N, RStride, CStride> {
	let ptr = dst.as_ptr_mut();
	let (nrows, ncols) = (dst.nrows(), dst.ncols());
	let (row_stride, col_stride) = (dst.row_stride(), dst.col_stride());
	matmul_uninit_imp(
		dst.as_dyn(),
		lhs.as_mat_ref().as_dyn(),
		conj_lhs,
		rhs.as_mat_ref().as_dyn(),
		conj_rhs,
		alpha,
		par,
	);
	// SAFETY: `matmul_uninit_imp` returned, so every logical element has been written; the view
	// keeps the destination's exclusive borrow `'a`
	unsafe {
		MatMut::from_raw_parts_mut(
			ptr.cast(),
			nrows,
			ncols,
			row_stride,
			col_stride,
		)
	}
}

#[track_caller]
fn precondition<M: Shape, N: Shape, K: Shape>(
	dst_nrows: M,
	dst_ncols: N,
	lhs_nrows: M,
	lhs_ncols: K,
	rhs_nrows: K,
	rhs_ncols: N,
) {
	assert!(all(
		dst_nrows == lhs_nrows,
		dst_ncols == rhs_ncols,
		lhs_ncols == rhs_nrows,
	));
}
/// computes the matrix product `[beta * acc] + alpha * lhs * rhs` and stores
/// the result in `acc`
///
/// performs the operation:
/// - `acc = alpha * lhs * rhs` if `beta` is `Accum::Replace` (in this case, the
///   preexisting
///   values in `acc` are not read)
/// - `acc = acc + alpha * lhs * rhs` if `beta` is `Accum::Add`
///
/// # Choosing the width
/// An explicitly requested [`Par::Team`] is not downgraded: when no width pays, the product
/// runs sequentially on the caller, but only after the team section has been entered and its
/// dispatch paid. For a small product, passing [`Par::Seq`] yourself is cheaper.
/// [tensor4all/colmat-rs#324](https://github.com/tensor4all/colmat-rs/issues/324) measured f64
/// square column-major products with 8 unpinned participants and one section per call on three
/// hosts (Zen 4, Zen 5, Coffee Lake). The team was slower below about `2mnk = 2e5` flops
/// (`n` about 48) and faster above about `5e5` flops (`n >= 64`) on all three. With pinned
/// participants the section costs more and the crossover moved to about `1e6` flops. The
/// floor recorded there for callers: choose [`Par::Seq`] below `2e5` flops with unpinned
/// participants, and below `1e6` flops with pinned ones. These are measurements on shared
/// hosts, not a guarantee; measure your own shape on your own host where it matters.
///
/// # panics
///
/// panics if the matrix dimensions are not compatible for matrix
/// multiplication. i.e.
///  - `acc.nrows() == lhs.nrows()`
///  - `acc.ncols() == rhs.ncols()`
///  - `lhs.ncols() == rhs.nrows()`
///
/// # Example
///
/// ```
/// use colmat::linalg::matmul::matmul;
/// use colmat::{Accum, Conj, Mat, Par, mat, unzip, zip};
/// let lhs = mat![[0.0, 2.0], [1.0, 3.0]];
/// let rhs = mat![[4.0, 6.0], [5.0, 7.0]];
/// let mut acc = Mat::<f64>::zeros(2, 2);
/// let target = mat![
///     [
///         2.5 * (lhs[(0, 0)] * rhs[(0, 0)] + lhs[(0, 1)] * rhs[(1, 0)]),
///         2.5 * (lhs[(0, 0)] * rhs[(0, 1)] + lhs[(0, 1)] * rhs[(1, 1)]),
///     ],
///     [
///         2.5 * (lhs[(1, 0)] * rhs[(0, 0)] + lhs[(1, 1)] * rhs[(1, 0)]),
///         2.5 * (lhs[(1, 0)] * rhs[(0, 1)] + lhs[(1, 1)] * rhs[(1, 1)]),
///     ],
/// ];
/// matmul(&mut acc, Accum::Replace, &lhs, &rhs, 2.5, Par::Seq);
/// zip!(&acc, &target)
///     .for_each(|unzip!(acc, target)| assert!((acc - target).abs() < 1e-10));
/// ```
#[track_caller]
#[inline]
pub fn matmul<
	T: ComplexField,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
	M: Shape,
	N: Shape,
	K: Shape,
>(
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	beta: Accum,
	lhs: impl AsMatRef<T = LhsT, Rows = M, Cols = K>,
	rhs: impl AsMatRef<T = RhsT, Rows = K, Cols = N>,
	alpha: T,
	par: Par,
) {
	let mut dst = dst;
	let dst = dst.as_mat_mut();
	let lhs = lhs.as_mat_ref();
	let rhs = rhs.as_mat_ref();
	precondition(
		dst.nrows(),
		dst.ncols(),
		lhs.nrows(),
		lhs.ncols(),
		rhs.nrows(),
		rhs.ncols(),
	);
	make_guard!(M);
	make_guard!(N);
	make_guard!(K);
	let M = dst.nrows().bind(M);
	let N = dst.ncols().bind(N);
	let K = lhs.ncols().bind(K);
	matmul_imp(
		dst.as_dyn_stride_mut().as_shape_mut(M, N),
		beta,
		lhs.as_dyn_stride().canonical().as_shape(M, K),
		const { Conj::get::<LhsT>() },
		rhs.as_dyn_stride().canonical().as_shape(K, N),
		const { Conj::get::<RhsT>() },
		&alpha,
		par,
		true,
	);
}

/// Destination types and operand pairs supported by [`mixed_matmul`].
///
/// This sealed trait is implemented by `colmat` for:
///
/// * `f64` destination with `f32 × f32` or `f32 × f64`, through [`MixedRealGemmToF64`];
/// * `c64` destination with `c64 × f64` or `Conjugate<c64> × f64` (the conjugated view of the
///   complex operand), through `t4a-gemm`'s `gemm_mixed_c64` driver.
///
/// Unsupported combinations fail during type checking.
pub trait MixedGemmDestination<LhsT, RhsT>:
	mixed_destination_sealed::Sealed<LhsT, RhsT> + Copy + 'static
{
}

mod mixed_destination_sealed {
	use super::{Accum, Par};

	pub trait Sealed<Lhs, Rhs>: Copy + 'static {
		#[allow(clippy::too_many_arguments)]
		unsafe fn mixed_gemm_run(
			dst: *mut Self,
			dst_cs: isize,
			dst_rs: isize,
			m: usize,
			n: usize,
			k: usize,
			accum: crate::Accum,
			lhs: *const Lhs,
			lhs_cs: isize,
			lhs_rs: isize,
			rhs: *const Rhs,
			rhs_cs: isize,
			rhs_rs: isize,
			alpha: Self,
			par: crate::Par,
		);
	}

	impl<Lhs, Rhs> Sealed<Lhs, Rhs> for f64
	where
		(Lhs, Rhs): gemm::MixedRealGemmToF64,
		Lhs: 'static + Copy + Send + Sync,
		Rhs: 'static + Copy + Send + Sync,
	{
		unsafe fn mixed_gemm_run(
		dst: *mut f64,
		dst_cs: isize,
		dst_rs: isize,
		m: usize,
		n: usize,
		k: usize,
		accum: Accum,
		lhs: *const Lhs,
		lhs_cs: isize,
		lhs_rs: isize,
		rhs: *const Rhs,
		rhs_cs: isize,
		rhs_rs: isize,
		alpha: f64,
		par: Par,
	) {
		if m == 0 || n == 0 {
			return;
		}
		if k == 0 {
			if accum == Accum::Replace {
				for j in 0..n {
					for i in 0..m {
						let out = dst.wrapping_offset(
							(i as isize).wrapping_mul(dst_rs)
								.wrapping_add((j as isize).wrapping_mul(dst_cs)),
						);
						*out = 0.0;
					}
				}
			}
			return;
		}
		let read_dst = accum != Accum::Replace;
		let _ = match par {
			#[cfg(feature = "threadteam")]
			Par::Team(team) => {
				crate::utils::team::mixed_gemm_tiled(
					team,
					m,
					n,
					k,
					crate::utils::cost::gemm_ns_per_mac::<f64>(),
					dst,
					dst_cs,
					dst_rs,
					read_dst,
					lhs,
					lhs_cs,
					lhs_rs,
					rhs,
					rhs_cs,
					rhs_rs,
					alpha,
				);
				return;
			},
			other => other,
		};
		gemm::gemm_mixed(
			m,
			n,
			k,
			dst,
			dst_cs,
			dst_rs,
			read_dst,
			lhs,
			lhs_cs,
			lhs_rs,
			rhs,
			rhs_cs,
			rhs_rs,
			if read_dst { 1.0 } else { 0.0 },
			alpha,
			gemm::Parallelism::None,
		);
		}
	}
}

impl<LhsT, RhsT> MixedGemmDestination<LhsT, RhsT> for f64
where
	(LhsT, RhsT): MixedRealGemmToF64,
	LhsT: 'static + Copy + Send + Sync,
	RhsT: 'static + Copy + Send + Sync,
{
}

/// Side of an output tile processed by [`mixed_c64_product`].
const MIXED_C64_BLOCK: usize = 16;

/// Runs `f` with one buffer sized for `req` (a packing buffer, or the block apply's row-split
/// partials), reusing this thread's buffer under `std`
/// (so a warm call allocates nothing) and allocating one per call without `std`. A nested use on
/// the same thread allocates its own. In a product call the buffer is
/// shared by every output tile of one product call.
pub(crate) fn with_thread_panel<R>(
	req: StackReq,
	f: impl FnOnce(&mut [MaybeUninit<u8>]) -> R,
) -> R {
	#[cfg(feature = "std")]
	{
		use core::cell::RefCell;
		std::thread_local! {
			static PANEL: RefCell<Option<(MemBuffer, StackReq)>> =
				const { RefCell::new(None) };
		}
		PANEL.with(|cell| {
			let Ok(mut slot) = cell.try_borrow_mut() else {
				let mut buf = MemBuffer::new(req);
				return f(&mut buf);
			};
			let fits = slot.as_ref().is_some_and(|(_, held)| {
				held.size_bytes() >= req.size_bytes()
					&& held.align_bytes() >= req.align_bytes()
			});
			if !fits {
				let grown = slot.as_ref().map_or(req, |(_, held)| held.or(req));
				*slot = None;
				*slot = Some((MemBuffer::new(grown), grown));
			}
			let (buf, _) = slot.as_mut().unwrap();
			f(buf)
		})
	}
	#[cfg(not(feature = "std"))]
	{
		let mut buf = MemBuffer::new(req);
		f(&mut buf)
	}
}

/// `dst = [old_dst] + alpha * (conj^conj_lhs(lhs) * rhs)` for `c64 × f64 → c64`.
///
/// `gemm_mixed_c64` promotes the real RHS while packing, computes in `c64`, and reduces depth
/// blocks in `c64`; it exposes only real scales and no conjugation flag, so the product is formed
/// in bounded `16 x 16` output tiles into a stack buffer, with one reusable packing buffer for the
/// whole call, and `alpha` (a `c64`) and conjugation are applied once per output element here. No
/// whole-matrix conversion is made.
///
/// # Safety
///
/// `dst`, `lhs` and `rhs` address `m x n`, `m x k` and `k x n` matrices at the given signed
/// strides; the destination elements are disjoint and do not alias either input.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mixed_c64_product(
	m: usize,
	n: usize,
	k: usize,
	dst: *mut crate::c64,
	dst_cs: isize,
	dst_rs: isize,
	read_dst: bool,
	lhs: *const crate::c64,
	lhs_cs: isize,
	lhs_rs: isize,
	rhs: *const f64,
	rhs_cs: isize,
	rhs_rs: isize,
	alpha: crate::c64,
	conj_lhs: bool,
) {
	use crate::c64;
	core::debug_assert!(m > 0 && n > 0 && k > 0);
	let zero = c64::new(0.0, 0.0);
	let req = gemm::gemm_mixed_c64_scratch::<c64, f64>(
		MIXED_C64_BLOCK,
		MIXED_C64_BLOCK,
		k,
		gemm::Parallelism::None,
	);
	let mut product = [zero; MIXED_C64_BLOCK * MIXED_C64_BLOCK];
	with_thread_panel(req, |buf| {
		let mut j0 = 0;
		while j0 < n {
			let nc = (n - j0).min(MIXED_C64_BLOCK);
			let mut i0 = 0;
			while i0 < m {
				let mc = (m - i0).min(MIXED_C64_BLOCK);
				let lhs_block = lhs.wrapping_offset((i0 as isize).wrapping_mul(lhs_rs));
				let rhs_block = rhs.wrapping_offset((j0 as isize).wrapping_mul(rhs_cs));
				let stack = MemStack::new(buf);
				gemm::gemm_mixed_c64_with_stack(
					mc,
					nc,
					k,
					product.as_mut_ptr(),
					MIXED_C64_BLOCK as isize,
					1,
					false,
					lhs_block,
					lhs_cs,
					lhs_rs,
					rhs_block,
					rhs_cs,
					rhs_rs,
					0.0,
					1.0,
					gemm::Parallelism::None,
					stack,
				);
				for jj in 0..nc {
					for ii in 0..mc {
						let mut value = product[jj * MIXED_C64_BLOCK + ii];
						if conj_lhs {
							value = value.conj();
						}
						let contribution = alpha * value;
						let out = dst.wrapping_offset(
							((i0 + ii) as isize).wrapping_mul(dst_rs).wrapping_add(
								((j0 + jj) as isize).wrapping_mul(dst_cs),
							),
						);
						if read_dst {
							*out += contribution;
						} else {
							*out = contribution;
						}
					}
				}
				i0 += mc;
			}
			j0 += nc;
		}
	});
}

macro_rules! impl_mixed_c64_destination {
	($lhs:ty, $conj:expr) => {
		impl mixed_destination_sealed::Sealed<$lhs, f64> for crate::c64 {
			unsafe fn mixed_gemm_run(
				dst: *mut crate::c64,
				dst_cs: isize,
				dst_rs: isize,
				m: usize,
				n: usize,
				k: usize,
				accum: Accum,
				lhs: *const $lhs,
				lhs_cs: isize,
				lhs_rs: isize,
				rhs: *const f64,
				rhs_cs: isize,
				rhs_rs: isize,
				alpha: crate::c64,
				par: Par,
			) {
				let conj_lhs: bool = $conj;
				if m == 0 || n == 0 {
					return;
				}
				if k == 0 {
					if accum == Accum::Replace {
						for j in 0..n {
							for i in 0..m {
								let out = dst.wrapping_offset(
									(i as isize).wrapping_mul(dst_rs)
										.wrapping_add((j as isize).wrapping_mul(dst_cs)),
								);
								*out = crate::c64::new(0.0, 0.0);
							}
						}
					}
					return;
				}
				let read_dst = accum != Accum::Replace;
				let _ = match par {
					#[cfg(feature = "threadteam")]
					Par::Team(team) => {
						crate::utils::team::mixed_c64_gemm_tiled(
							team,
							m,
							n,
							k,
							crate::utils::cost::gemm_ns_per_mac::<crate::c64>(),
							dst,
							dst_cs,
							dst_rs,
							read_dst,
							lhs.cast(),
							lhs_cs,
							lhs_rs,
							rhs,
							rhs_cs,
							rhs_rs,
							alpha,
							conj_lhs,
						);
						return;
					},
					other => other,
				};
				mixed_c64_product(
					m, n, k, dst, dst_cs, dst_rs, read_dst, lhs.cast(), lhs_cs,
					lhs_rs, rhs, rhs_cs, rhs_rs, alpha, conj_lhs,
				);
			}
		}

		impl MixedGemmDestination<$lhs, f64> for crate::c64 {}
	};
}

impl_mixed_c64_destination!(crate::c64, false);
impl_mixed_c64_destination!(colmat_traits::ComplexConj<f64>, true);

/// Computes a mixed-precision matrix product into the destination's scalar type.
///
/// The supported triples are exactly:
///
/// * `f32 × f32 → f64`, `f32 × f64 → f64` (destination and accumulation in `f64`);
/// * `c64 × f64 → c64` (destination and accumulation in `c64`), where the complex operand may be
///   a conjugated view (`Conjugate<Canonical = c64>`); the real operand is never conjugated.
///
/// Other combinations fail at compile time through the sealed [`MixedGemmDestination`] trait.
/// The existing homogeneous [`matmul`] API is unchanged.
///
/// Each input is converted exactly while packing: `f32` to `f64` and `f64` to `c64` as `(x, 0)`.
/// Every product and partial sum is computed in the destination type (`f64` or `c64`), including
/// across `K` blocks. `alpha` has the destination type and is applied once per output; for
/// `c64 × f64 → c64` it is a `c64`, as in [`matmul`]. `Accum::Replace` computes
/// `dst = alpha * lhs * rhs` without reading old output, and `Accum::Add` computes
/// `dst = dst + alpha * lhs * rhs`, reading and adding old output exactly once. Empty output
/// returns without access. Zero depth writes zero for Replace and leaves Add unchanged.
///
/// For explicit turbofish calls, the destination type is the first generic parameter (`f64` for the
/// real pairs, `c64` for the complex pair).
///
/// `K` blocking can change summation order, so results are **not** block-size independent. Bitwise
/// equality across execution routes or thread counts is not promised. Fused multiply-add and
/// route-dependent summation order are allowed. Packing uses reusable per-thread buffers; no
/// whole-matrix conversion copies or per-combination microkernels are created. `Par::Team`
/// partitions only disjoint output tiles and never splits `K`.
///
/// # Panics
///
/// Panics if the matrix dimensions are incompatible for multiplication, before output is written:
/// `dst.nrows() == lhs.nrows()`, `dst.ncols() == rhs.ncols()`, and
/// `lhs.ncols() == rhs.nrows()` must hold.
///
/// # Examples
///
/// ```
/// use colmat::linalg::matmul::mixed_matmul;
/// use colmat::{Accum, Mat, Par};
/// let lhs = Mat::from_fn(1, 1, |_, _| 1.0_f32 + f32::EPSILON);
/// let rhs = Mat::from_fn(1, 1, |_, _| lhs[(0, 0)]);
/// let mut dst = Mat::<f64>::zeros(1, 1);
/// mixed_matmul(&mut dst, Accum::Replace, &lhs, &rhs, 1.0, Par::Seq);
/// assert_eq!(dst[(0, 0)], f64::from(lhs[(0, 0)]).powi(2));
/// ```
///
/// A complex matrix times a real one into `c64`, with the complex operand conjugated:
///
/// ```
/// use colmat::linalg::matmul::mixed_matmul;
/// use colmat::{Accum, Mat, Par, c64};
/// let lhs = Mat::from_fn(1, 1, |_, _| c64::new(1.0, 2.0));
/// let rhs = Mat::from_fn(1, 1, |_, _| 3.0_f64);
/// let mut dst = Mat::<c64>::zeros(1, 1);
/// mixed_matmul(
///     &mut dst,
///     Accum::Replace,
///     lhs.as_ref().conjugate(),
///     &rhs,
///     c64::new(1.0, 0.0),
///     Par::Seq,
/// );
/// assert_eq!(dst[(0, 0)], c64::new(3.0, -6.0));
/// ```
///
/// An unsupported left-operand precision is rejected during type checking:
///
/// ```compile_fail
/// use colmat::linalg::matmul::mixed_matmul;
/// use colmat::{Accum, Mat, Par};
/// let lhs = Mat::<f64>::zeros(2, 3);
/// let rhs = Mat::<f32>::zeros(3, 4);
/// let mut dst = Mat::<f64>::zeros(2, 4);
/// mixed_matmul(&mut dst, Accum::Replace, &lhs, &rhs, 1.0, Par::Seq);
/// ```
///
/// A complex left operand needs a complex destination:
///
/// ```compile_fail
/// use colmat::linalg::matmul::mixed_matmul;
/// use colmat::{Accum, Mat, Par, c64};
/// let lhs = Mat::<c64>::zeros(2, 3);
/// let rhs = Mat::<f64>::zeros(3, 4);
/// let mut dst = Mat::<f64>::zeros(2, 4);
/// mixed_matmul(&mut dst, Accum::Replace, &lhs, &rhs, 1.0, Par::Seq);
/// ```
///
/// The mirror pair `f64 × c64 → c64` is not supported:
///
/// ```compile_fail
/// use colmat::linalg::matmul::mixed_matmul;
/// use colmat::{Accum, Mat, Par, c64};
/// let lhs = Mat::<f64>::zeros(2, 3);
/// let rhs = Mat::<c64>::zeros(3, 4);
/// let mut dst = Mat::<c64>::zeros(2, 4);
/// mixed_matmul(&mut dst, Accum::Replace, &lhs, &rhs, c64::new(1.0, 0.0), Par::Seq);
/// ```
#[track_caller]
#[inline]
pub fn mixed_matmul<
	DstT: MixedGemmDestination<LhsT, RhsT>,
	LhsT: 'static + Copy + Send + Sync,
	RhsT: 'static + Copy + Send + Sync,
	M: Shape,
	N: Shape,
	K: Shape,
>(
	mut dst: impl AsMatMut<T = DstT, Rows = M, Cols = N>,
	accum: Accum,
	lhs: impl AsMatRef<T = LhsT, Rows = M, Cols = K>,
	rhs: impl AsMatRef<T = RhsT, Rows = K, Cols = N>,
	alpha: DstT,
	par: Par,
) {
	let dst = dst.as_mat_mut();
	let lhs = lhs.as_mat_ref();
	let rhs = rhs.as_mat_ref();
	precondition(
		dst.nrows(),
		dst.ncols(),
		lhs.nrows(),
		lhs.ncols(),
		rhs.nrows(),
		rhs.ncols(),
	);
	let m = dst.nrows().unbound();
	let n = dst.ncols().unbound();
	let k = lhs.ncols().unbound();
	let (dst_cs, dst_rs) = (dst.col_stride(), dst.row_stride());
	let (lhs_cs, lhs_rs) = (lhs.col_stride(), lhs.row_stride());
	let (rhs_cs, rhs_rs) = (rhs.col_stride(), rhs.row_stride());
	let dst_ptr = dst.as_ptr_mut();
	let lhs_ptr = lhs.as_ptr();
	let rhs_ptr = rhs.as_ptr();
	unsafe {
		<DstT as mixed_destination_sealed::Sealed<LhsT, RhsT>>::mixed_gemm_run(
			dst_ptr, dst_cs, dst_rs, m, n, k, accum, lhs_ptr, lhs_cs, lhs_rs,
			rhs_ptr, rhs_cs, rhs_rs, alpha, par,
		);
	}
}

#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// computes the matrix product `[beta * acc] + alpha * lhs * rhs` (implicitly
/// conjugating the operands if needed) and stores the result in `acc`
///
/// performs the operation:
/// - `acc = alpha * lhs * rhs` if `beta` is `Accum::Replace` (in this case, the
///   preexisting
///   values in `acc` are not read)
/// - `acc = acc + alpha * lhs * rhs` if `beta` is `Accum::Add`
///
/// # Choosing the width
/// An explicitly requested [`Par::Team`] is not downgraded: when no width pays, the product
/// runs sequentially on the caller, but only after the team section has been entered and its
/// dispatch paid. For a small product, passing [`Par::Seq`] yourself is cheaper.
/// [tensor4all/colmat-rs#324](https://github.com/tensor4all/colmat-rs/issues/324) measured f64
/// square column-major products with 8 unpinned participants and one section per call on three
/// hosts (Zen 4, Zen 5, Coffee Lake). The team was slower below about `2mnk = 2e5` flops
/// (`n` about 48) and faster above about `5e5` flops (`n >= 64`) on all three. With pinned
/// participants the section costs more and the crossover moved to about `1e6` flops. The
/// floor recorded there for callers: choose [`Par::Seq`] below `2e5` flops with unpinned
/// participants, and below `1e6` flops with pinned ones. These are measurements on shared
/// hosts, not a guarantee; measure your own shape on your own host where it matters.
///
/// # panics
///
/// panics if the matrix dimensions are not compatible for matrix
/// multiplication. i.e.
///  - `acc.nrows() == lhs.nrows()`
///  - `acc.ncols() == rhs.ncols()`
///  - `lhs.ncols() == rhs.nrows()`
///
/// # example
///
/// ```
/// use colmat::linalg::matmul::matmul_with_conj;
/// use colmat::{Accum, Conj, Mat, Par, mat, unzip, zip};
/// let lhs = mat![[0.0, 2.0], [1.0, 3.0]];
/// let rhs = mat![[4.0, 6.0], [5.0, 7.0]];
/// let mut acc = Mat::<f64>::zeros(2, 2);
/// let target = mat![
///     [
///         2.5 * (lhs[(0, 0)] * rhs[(0, 0)] + lhs[(0, 1)] * rhs[(1, 0)]),
///         2.5 * (lhs[(0, 0)] * rhs[(0, 1)] + lhs[(0, 1)] * rhs[(1, 1)]),
///     ],
///     [
///         2.5 * (lhs[(1, 0)] * rhs[(0, 0)] + lhs[(1, 1)] * rhs[(1, 0)]),
///         2.5 * (lhs[(1, 0)] * rhs[(0, 1)] + lhs[(1, 1)] * rhs[(1, 1)]),
///     ],
/// ];
/// matmul_with_conj(
///     &mut acc,
///     Accum::Replace,
///     &lhs,
///     Conj::No,
///     &rhs,
///     Conj::No,
///     2.5,
///     Par::Seq,
/// );
/// zip!(&acc, &target)
///     .for_each(|unzip!(acc, target)| assert!((acc - target).abs() < 1e-10));
/// ```
#[track_caller]
#[inline]
pub fn matmul_with_conj<T: ComplexField, M: Shape, N: Shape, K: Shape>(
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	beta: Accum,
	lhs: impl AsMatRef<T = T, Rows = M, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
) {
	let mut dst = dst;
	let dst = dst.as_mat_mut();
	let lhs = lhs.as_mat_ref();
	let rhs = rhs.as_mat_ref();
	precondition(
		dst.nrows(),
		dst.ncols(),
		lhs.nrows(),
		lhs.ncols(),
		rhs.nrows(),
		rhs.ncols(),
	);
	make_guard!(M);
	make_guard!(N);
	make_guard!(K);
	let M = dst.nrows().bind(M);
	let N = dst.ncols().bind(N);
	let K = lhs.ncols().bind(K);
	matmul_imp(
		dst.as_dyn_stride_mut().as_shape_mut(M, N),
		beta,
		lhs.as_dyn_stride().canonical().as_shape(M, K),
		conj_lhs,
		rhs.as_dyn_stride().canonical().as_shape(K, N),
		conj_rhs,
		&alpha,
		par,
		true,
	);
}
#[cfg(test)]
#[path = "tests/mod.rs"]
mod blas;

#[cfg(test)]
mod tests {
	use super::triangular::{BlockStructure, DiagonalKind};
	use super::*;
	use crate::mat::{Mat, MatMut, MatRef};
	use crate::stats::prelude::*;
	use crate::{assert, c32, c64, fx128};
	use core::mem::MaybeUninit;
	/// A `K == 1` product (the rank-one update) goes through the same width rule as the other
	/// regions: a small one stays on the caller, a large one still dispatches, and both agree
	/// with `Par::Seq` (colmat-rs#44).
	#[cfg(feature = "threadteam")]
	#[test]
	fn rank_one_product_runs_at_the_width_that_pays() {
		use crate::utils::team::stats;
		let _gate = crate::utils::team::team_turn();
		crate::team::with_team(4, |mut team| {
			for (n, dispatches) in [(8usize, false), (64, false), (2048, true)] {
				let lhs = Mat::<f64>::from_fn(n, 1, |i, _| 1.0 + i as f64 * 1e-3);
				let rhs = Mat::<f64>::from_fn(1, n, |_, j| 2.0 - j as f64 * 1e-3);
				let mut seq = Mat::<f64>::zeros(n, n);
				let mut par = Mat::<f64>::zeros(n, n);
				matmul(&mut seq, Accum::Replace, &lhs, &rhs, 1.0, Par::Seq);
				stats::enable(true);
				let _ = stats::take();
				matmul(&mut par, Accum::Replace, &lhs, &rhs, 1.0, team.reborrow());
				stats::enable(false);
				let s = stats::take();
				let regions = s.run[2..].iter().sum::<usize>()
					+ s.split[2..].iter().sum::<usize>()
					+ s.width[2..].iter().sum::<usize>();
				assert!((regions > 0) == dispatches, "n={n}: {s:?}");
				assert!(seq == par, "n={n}: the team changed the product");
			}
		});
	}
	/// A small product into a lower triangle on a team stays on the caller: the x86 kernel
	/// route asks the same cost gate as the plain product (colmat-rs#44).
	#[cfg(feature = "threadteam")]
	#[test]
	fn triangular_lower_product_gate_keeps_small_work_on_the_caller() {
		use crate::utils::team::stats;
		let _gate = crate::utils::team::team_turn();
		let n = 32usize;
		let a = Mat::<f64>::from_fn(n, n, |i, j| {
			((i * 7 + j * 3) % 11) as f64 * 0.25 - 1.0
		});
		let b = Mat::<f64>::from_fn(n, n, |i, j| {
			((i * 5 + j * 2) % 7) as f64 * 0.5 - 1.0
		});
		let run = |mut par: Par| {
			let mut c = Mat::<f64>::zeros(n, n);
			crate::linalg::matmul::triangular::matmul(
				c.as_mut(),
				BlockStructure::TriangularLower,
				Accum::Replace,
				a.as_ref(),
				BlockStructure::Rectangular,
				b.as_ref(),
				BlockStructure::Rectangular,
				1.0,
				par.reborrow(),
			);
			c
		};
		let want = run(Par::Seq);
		let (got, st) = crate::team::with_team(4, |mut par| {
			stats::enable(true);
			let _ = stats::take();
			let got = run(par.reborrow());
			stats::enable(false);
			(got, stats::take())
		});
		assert_eq!(got, want);
		let sections = st.run.iter().skip(2).sum::<usize>()
			+ st.split.iter().skip(2).sum::<usize>()
			+ st.width.iter().skip(2).sum::<usize>();
		assert_eq!(sections, 0, "{st:?}");
		assert_eq!(
			st.gemm_team_kernel + st.gemm_lower_by_area,
			0,
			"{st:?}"
		);
	}

	/// A `K == 1` column-major product large enough to dispatch splits the destination rows,
	/// so it agrees with `Par::Seq` and still engages the team (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn matvec_colmajor_k1_splits_rows_and_matches_sequential() {
		use crate::utils::team::stats;
		let _gate = crate::utils::team::team_turn();
		let m = 1usize << 18;
		let lhs = Mat::<f64>::from_fn(m, 1, |i, _| {
			((i % 13) as f64 - 6.0) * 0.25
		});
		let rhs = Mat::<f64>::from_fn(1, 1, |_, _| 1.5);
		let run = |mut par: Par| {
			let mut dst = Mat::<f64>::zeros(m, 1);
			matmul(
				dst.as_mut(),
				Accum::Replace,
				lhs.as_ref(),
				rhs.as_ref(),
				2.0,
				par.reborrow(),
			);
			dst
		};
		let want = run(Par::Seq);
		let (got, st) = crate::team::with_team(4, |mut par| {
			stats::enable(true);
			let _ = stats::take();
			let got = run(par.reborrow());
			stats::enable(false);
			(got, stats::take())
		});
		assert_eq!(got, want);
		let sections = st.run.iter().skip(2).sum::<usize>()
			+ st.split.iter().skip(2).sum::<usize>()
			+ st.width.iter().skip(2).sum::<usize>();
		assert!(sections > 0, "{st:?}");
	}

	/// A deep product with a small lower-triangular output is charged the one section its
	/// equal-area route opens, not two per 512 of depth, and dispatches (colmat-rs#44).
	#[cfg(all(feature = "threadteam", target_arch = "x86_64", feature = "std"))]
	#[test]
	fn deep_lower_product_with_a_small_output_dispatches() {
		use crate::utils::team::stats;
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, Pool, WidthCosts};
		if crate::utils::team::kernel::available::<f64>().is_none() {
			return;
		}
		let _gate = crate::utils::team::team_turn();
		let (n, k) = (16usize, 1usize << 16);
		let a = Mat::<f64>::from_fn(n, k, |i, j| {
			((i + 3 * j) % 11) as f64 - 5.0
		});
		let b = Mat::<f64>::from_fn(k, n, |i, j| {
			((5 * i + j) % 7) as f64 - 3.0
		});
		let run = |mut par: Par| {
			let mut c = Mat::<f64>::zeros(n, n);
			crate::linalg::matmul::triangular::matmul(
				c.as_mut(),
				BlockStructure::TriangularLower,
				Accum::Replace,
				a.as_ref(),
				BlockStructure::Rectangular,
				b.as_ref(),
				BlockStructure::Rectangular,
				1.0,
				par.reborrow(),
			);
			c
		};
		let want = run(Par::Seq);
		// A section cost at which the region pays for one section and not for two: restoring
		// the fixed two-section gate keeps this product on the caller.
		let estimate = crate::utils::cost::serial_time(
			n * n * k / 2,
			crate::utils::cost::rate::gemm_mac().of::<f64>(),
		);
		let d = Duration::from_secs_f64(
			estimate.as_secs_f64() / (1.5 * crate::utils::cost::PAYS),
		);
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(DispatchKind::Team, WidthCosts::new([d, d, d]));
		let team = Pool::builder()
			.threads(4)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(4)
			.expect("an idle pool");
		let mut exec = team.exec(4);
		let (got, st) = exec
			.team(|team| {
				stats::enable(true);
				let _ = stats::take();
				let got = run(Par::Team(team));
				stats::enable(false);
				(got, stats::take())
			})
			.expect("a team token");
		// integer data: every partial sum is exact
		assert_eq!(got, want);
		assert_eq!(st.gemm_lower_by_area, 1, "{st:?}");
	}

	/// The reduction of the column split counts against dispatching: a product whose gross work
	/// pays for the section, but not once the reduction is taken off, stays on the caller.
	#[cfg(feature = "threadteam")]
	#[test]
	fn matvec_column_split_charges_its_reduction_against_the_gate() {
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, Pool, WidthCosts};
		let _gate = crate::utils::team::team_turn();
		let (m, k, width) = (15usize, 8192usize, 16usize);
		let ns = crate::utils::cost::rate::matvec().of::<f64>();
		// the section cost at which `units` of work are exactly at the paying floor
		let floor = |units: usize| {
			Duration::from_nanos(
				(units as f64 * ns / crate::utils::cost::PAYS) as u64,
			)
		};
		let pick = |d: Duration| {
			let costs =
				DispatchCosts::for_class(threadteam::HostClass::Generic)
					.with(DispatchKind::Team, WidthCosts::new([d, d, d]));
			let team = Pool::builder()
				.threads(width)
				.acquire_timeout(std::time::Duration::from_secs(30))
				.dispatch_costs(costs)
				.build()
				.unwrap()
				.into_team(width)
				.expect("an idle pool");
			let mut exec = team.exec(width);
			exec.team(|team| {
				super::matvec_colmajor::column_split_width::<f64>(
					&Par::Team(team),
					m,
					k,
					width,
				)
			})
			.expect("a team token")
		};
		// the gross work is `m * k`, the reduction `m * width`
		assert_eq!(pick(floor(m * k - m * width / 2)), 1);
		assert!(pick(floor(m * k - 2 * m * width)) >= 2);
	}

	/// Runs a `15 x 8192` column-major matvec on a team of 16 whose sections cost `row`, after
	/// checking it against `Par::Seq`. Returns the team regions opened, one entry per region
	/// with its width, the width the gross work picks, and the width the column split would
	/// take of the whole team.
	#[cfg(feature = "threadteam")]
	fn short_matvec_on_16(
		row: impl FnOnce(f64, f64) -> threadteam::WidthCosts,
	) -> (Vec<usize>, usize, usize) {
		use crate::utils::team::stats;
		use threadteam::{DispatchCosts, DispatchKind, Pool};
		let _gate = crate::utils::team::team_turn();
		let (m, k, width) = (15usize, 8192usize, 16usize);
		let ns = crate::utils::cost::rate::matvec().of::<f64>();
		// the section costs at which the gross work `m * k`, and a work half a reduction
		// below it, are exactly at the paying floor
		let gross = (m * k) as f64 * ns / crate::utils::cost::PAYS;
		let between =
			(m * k - m * width / 2) as f64 * ns / crate::utils::cost::PAYS;
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(DispatchKind::Team, row(gross, between));
		let team = Pool::builder()
			.threads(width)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(width)
			.expect("an idle pool");
		let mut exec = team.exec(width);
		let lhs = Mat::<f64>::from_fn(m, k, |i, j| {
			((i + 3 * j) % 17) as f64 - 8.0
		});
		let rhs = Mat::<f64>::from_fn(k, 1, |j, _| (j % 5) as f64 - 2.0);
		let run = |par: Par| {
			let mut dst = Mat::<f64>::from_fn(m, 1, |i, _| i as f64);
			matmul(
				dst.as_mut(),
				Accum::Add,
				lhs.as_ref(),
				rhs.as_ref(),
				2.0,
				par,
			);
			dst
		};
		let want = run(Par::Seq);
		let (got, st, gross_width, column_width) = exec
			.team(|team| {
				let par = Par::Team(team);
				let gross_width = crate::utils::cost::par_width::<f64>(
					&par,
					m * k,
					crate::utils::cost::rate::matvec(),
					1,
				);
				let column_width = super::matvec_colmajor::column_split_width::<
					f64,
				>(&par, m, k, width);
				stats::enable(true);
				let _ = stats::take();
				let got = run(par);
				stats::enable(false);
				(got, stats::take(), gross_width, column_width)
			})
			.expect("a team token");
		// integer data: every partial sum is exact
		assert_eq!(got, want);
		let regions = [&st.run[..], &st.split[..], &st.width[..]]
			.iter()
			.flat_map(|hist| {
				hist.iter()
					.enumerate()
					.skip(2)
					.flat_map(|(w, &count)| core::iter::repeat_n(w, count))
			})
			.collect();
		(regions, gross_width, column_width)
	}

	/// The production product takes the reduction off the gated work: the gross work of this
	/// one picks a width above its row count, the net work does not pay, and no narrower
	/// width pays either, so it stays on the caller. Using the gross width for the column
	/// split would dispatch (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn matvec_colmajor_reduction_charge_keeps_the_product_on_the_caller() {
		use core::time::Duration;
		use threadteam::WidthCosts;
		// only the full width is cheap enough to pay
		let (regions, gross_width, column_width) =
			short_matvec_on_16(|gross, between| {
				let narrow = Duration::from_nanos(2 * gross as u64);
				WidthCosts::from_anchors(&[
					(2, narrow),
					(15, narrow),
					(16, Duration::from_nanos(between as u64)),
				])
				.expect("increasing widths")
			});
		assert_eq!((gross_width, column_width), (16, 1));
		assert!(regions.is_empty(), "{regions:?}");
	}

	/// With one cost at every width the gross work already picks fewer participants than
	/// rows, so the rows are split although the column split of the whole team does not pay.
	#[cfg(feature = "threadteam")]
	#[test]
	fn matvec_colmajor_uniform_costs_split_rows_narrower_than_the_team() {
		use core::time::Duration;
		use threadteam::WidthCosts;
		let (regions, gross_width, column_width) =
			short_matvec_on_16(|_, between| {
				let d = Duration::from_nanos(between as u64);
				WidthCosts::new([d, d, d])
			});
		assert_eq!((gross_width, column_width), (2, 1));
		// the sub-team and the one section of the row split
		assert_eq!(regions, [2, 2]);
	}

	/// The gross work picks a width above the row count and the column split does not pay for
	/// its reduction: a row split no wider than the rows, which has none, still runs
	/// (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn matvec_colmajor_falls_back_to_a_narrower_row_split() {
		use core::time::Duration;
		use threadteam::WidthCosts;
		// The anchor past the team makes a further participant nearly free in the cost
		// model, so the gross work picks the widest section; every section of the team
		// still costs more than the net work pays.
		let (regions, gross_width, column_width) =
			short_matvec_on_16(|_, between| {
				let d = Duration::from_nanos(between as u64);
				WidthCosts::from_anchors(&[
					(2, d),
					(16, d),
					(32, Duration::from_nanos(1)),
				])
				.expect("increasing widths")
			});
		assert_eq!((gross_width, column_width), (16, 1));
		// the sub-team and the one section of the row split
		assert_eq!(regions, [15, 15]);
	}

	/// With fewer rows than participants the column-major product splits the columns when there
	/// are several, and stays on the caller when `K == 1` (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn matvec_colmajor_with_fewer_rows_than_width_matches_sequential() {
		use crate::utils::team::stats;
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, Pool, WidthCosts};
		let _gate = crate::utils::team::team_turn();
		let (m, team_width) = (3usize, 8usize);
		let large_k = 1usize << 18;
		let ns = crate::utils::cost::rate::matvec().of::<f64>();
		// Controlled uniform dispatch cost well below the large-K serial work so the cost model
		// picks `team_width` (> m, exercising the column split) regardless of host class.
		let d = Duration::from_nanos(
			(((m * large_k) as f64 * ns / 100.0) as u64).max(600),
		);
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(DispatchKind::Team, WidthCosts::new([d, d, d]));
		let team = Pool::builder()
			.threads(team_width)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(team_width)
			.expect("an idle pool");
		let mut exec = team.exec(team_width);
		for k in [1usize, large_k] {
			let lhs = Mat::<f64>::from_fn(m, k, |i, j| {
				((i + 3 * j) % 17) as f64 - 8.0
			});
			let rhs = Mat::<f64>::from_fn(k, 1, |j, _| (j % 5) as f64 - 2.0);
			let run = |mut par: Par| {
				let mut dst = Mat::<f64>::from_fn(m, 1, |i, _| i as f64);
				matmul(
					dst.as_mut(),
					Accum::Add,
					lhs.as_ref(),
					rhs.as_ref(),
					2.0,
					par.reborrow(),
				);
				dst
			};
			let want = run(Par::Seq);
			let (got, st, col_w) = exec
				.team(|team| {
					let mut par = Par::Team(team);
					let col_w =
						super::matvec_colmajor::column_split_width::<f64>(
							&par, m, k, team_width,
						);
					stats::enable(true);
					let _ = stats::take();
					let got = run(par.reborrow());
					stats::enable(false);
					(got, stats::take(), col_w)
				})
				.expect("a team token");
			assert_eq!(got, want, "K = {k}");
			let sections = st.run.iter().skip(2).sum::<usize>()
				+ st.split.iter().skip(2).sum::<usize>();
			if k == 1 {
				assert_eq!(col_w, 1, "K = 1 must not choose a column split");
				assert_eq!(sections, 0, "K = 1 dispatched: {st:?}");
				assert_eq!(
					st.width.iter().skip(2).sum::<usize>(),
					0,
					"K = 1 narrowed a sub-team: {st:?}"
				);
			} else {
				// Width exceeds `m` (`team_width = 8 > m = 3`), which only the column split
				// can run; a row split is bounded by `m`.
				assert_eq!(col_w, team_width);
				assert_eq!(
					st.split[team_width], 1,
					"K = {k} did not run the column split at width {team_width}: {st:?}"
				);
			}
		}
	}

	/// The order of `reduce_cols_tree`: adjacent halves folded until one value is left.
	#[cfg(feature = "threadteam")]
	fn pairwise<T: Copy>(mut v: alloc::vec::Vec<T>, add: fn(T, T) -> T) -> T {
		let mut active = v.len();
		while active > 1 {
			let half = active.div_ceil(2);
			for j in 0..active - half {
				v[j] = add(v[j], v[j + half]);
			}
			active = half;
		}
		v[0]
	}

	/// Exercises the column-split parallel binary-tree reduction, the column-split parallel
	/// row-chunk reduction, and the cache-line-aligned row split (including an unaligned
	/// destination subslice), plus the square size/span gates and wide products, across
	/// `f64`/`f32`/`c64` and `Accum::Replace`/`Accum::Add`, checking agreement with `Par::Seq`
	/// and bitwise repeatability at a pinned width (colmat-rs#43, #512).
	#[cfg(feature = "threadteam")]
	#[test]
	fn matvec_colmajor_parallel_tree_and_row_chunk_reductions() {
		use crate::utils::team::stats;
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, Pool, WidthCosts};
		let _gate = crate::utils::team::team_turn();
		let team_width = 7usize; // odd width to test uneven tree halves
		// Tiny synthetic dispatch cost so both tree rounds (`rw >= 2`) and row-chunk
		// reductions (`row_red_width >= 2`) actually dispatch in parallel.
		let d = Duration::from_nanos(1);
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(DispatchKind::Team, WidthCosts::new([d, d, d]));
		let make_team = |width: usize| {
			Pool::builder()
				.threads(width)
				.acquire_timeout(std::time::Duration::from_secs(30))
				.dispatch_costs(costs)
				.build()
				.unwrap()
				.into_team(width)
				.expect("an idle pool")
		};

		#[derive(Copy, Clone, Debug, PartialEq, Eq)]
		enum Path {
			Tree,
			RowChunk,
			RowSplit,
		}

		// Each scalar type uses shapes that deterministically hit every regime on every host
		// class (including Generic / AVX2 where `matvec` is 0.1 ns/elem for f64, 0.05 for f32,
		// and 0.34 ns/elem for c64, and `PAYS * min_team_section_ns()` is 1800 ns):
		// 1. Small `m = 4, k = 16384` at width 7: column split + binary-tree reduction.
		// 2. Medium `m = 64, k = 1024` at width 7: column split (`m < min_row_slice * 7`);
		//    `64 * 7` elements are below the section floor on every host, so the tree again.
		// 3. Column split + parallel row-chunk reduction at width 32:
		//    - f64 (`min_row_slice = 32`, `32 * 32 = 1024`): `m = 700` (`700 < 1024`,
		//      `700 * 32 * 0.1 = 2240 ns >= 1800 ns`).
		//    - c64 (`min_row_slice = 16`, `16 * 32 = 512`): `m = 450` (`450 < 512`,
		//      `450 * 32 * 0.34 = 4896 ns >= 1800 ns`).
		// 4. Small square `m = 256, k = 256` at width 7: cache-line-aligned row split.
		// 5. Large square `m = 512, k = 512` at width 7: column split + binary-tree reduction.
		// 6. Tall `m = 300, k = 128` at width 7: cache-line-aligned row split.
		// 7. Wide `m = 300, k = 1024` at width 7: cache-line-aligned row split.
		// 8. Square `m = 384, k = 384` with `col_stride = 768` (span 2.25 MiB < 4 MiB):
		//    cache-line-aligned row split.
		// 9. Square `m = 384, k = 384` with `col_stride = 1536` (span 4.5 MiB >= 4 MiB):
		//    column split + binary-tree reduction.
		for (m, k, stride, width, path) in [
			(4usize, 16384usize, 4, team_width, Path::Tree),
			(64, 1024, 64, team_width, Path::Tree),
			(700, 1024, 700, 32, Path::RowChunk),
			(256, 256, 256, team_width, Path::RowSplit),
			(512, 512, 512, team_width, Path::Tree),
			(300, 128, 300, team_width, Path::RowSplit),
			(300, 1024, 300, team_width, Path::RowSplit),
			(384, 384, 768, team_width, Path::RowSplit),
			(384, 384, 1536, team_width, Path::Tree),
		] {
			let team = make_team(width);
			let mut exec = team.exec(width);
			// non-dyadic values of mixed magnitude: every change of summation order rounds
			// differently somewhere
			let lhs_parent_f64 = Mat::<f64>::from_fn(stride, k, |i, j| {
				(((i * 7 + j * 13) % 29) as f64 - 14.0) / 7.0
			});
			let lhs_f64 = lhs_parent_f64.as_ref().subrows(0, m);
			let rhs_f64 = Mat::<f64>::from_fn(k, 1, |j, _| {
				(((j * 5 + 3) % 19) as f64 - 9.0) / 3.0
					* [1.0, 1.0e3, 1.0e-3][(j * 7 / k) % 3]
			});
			for beta in [Accum::Replace, Accum::Add] {
				let init = Mat::<f64>::from_fn(m + 1, 1, |i, _| {
					(i as f64) * 0.5 - 3.0
				});
				let run_f64 = |par: Par| {
					let mut buf = init.clone();
					// Start at row 1 to exercise non-zero cache-line alignment offset.
					let dst = buf.as_mut().subrows_mut(1, m);
					matmul(dst, beta, lhs_f64, rhs_f64.as_ref(), 1.75, par);
					buf
				};
				let want = run_f64(Par::Seq);
				let (got1, got2, st) = exec
					.team(|team| {
						let mut par = Par::Team(team);
						stats::enable(true);
						let _ = stats::take();
						let g1 = run_f64(par.reborrow());
						stats::enable(false);
						let st = stats::take();
						let g2 = run_f64(par);
						(g1, g2, st)
					})
					.expect("a team token");
				let bits = |a: &Mat<f64>| {
					(0..a.nrows())
						.map(|i| a[(i, 0)].to_bits())
						.collect::<alloc::vec::Vec<_>>()
				};
				assert_eq!(
					bits(&got1),
					bits(&got2),
					"f64 m={m} k={k} not bitwise repeatable"
				);
				// the pinned summation order: `Par::Seq` for the row split, otherwise the
				// column partials added left to right (row chunks) or pairwise (tree)
				let expected = if path == Path::RowSplit {
					want.clone()
				} else {
					let partials = (0..width)
						.map(|t| {
							let (lo, len) =
								crate::utils::thread::par_split_indices(
									k, t, width,
								);
							let mut part = Mat::<f64>::zeros(m, 1);
							matmul(
								part.as_mut(),
								Accum::Replace,
								lhs_f64.subcols(lo, len),
								rhs_f64.as_ref().subrows(lo, len),
								1.75,
								Par::Seq,
							);
							(0..m).map(|i| part[(i, 0)]).collect()
						})
						.collect::<alloc::vec::Vec<alloc::vec::Vec<f64>>>();
					let mut expected = init.clone();
					for i in 0..m {
						let column = partials.iter().map(|p| p[i]);
						let old =
							(beta == Accum::Add).then(|| init[(i + 1, 0)]);
						expected[(i + 1, 0)] = match path {
							Path::Tree => {
								let root =
									pairwise(column.collect(), |a, b| a + b);
								old.map_or(root, |old| old + root)
							},
							Path::RowChunk => old
								.into_iter()
								.chain(column)
								.reduce(|a, b| a + b)
								.unwrap(),
							Path::RowSplit => unreachable!(),
						};
					}
					expected
				};
				assert_eq!(
					bits(&got1),
					bits(&expected),
					"f64 m={m} k={k} ({path:?}) order"
				);
				// the last bin of the counters collects every width from 16 up;
				// row-chunk reduction opens a second parallel section at `width`.
				let expected_sections = match path {
					Path::RowChunk => 2,
					Path::Tree | Path::RowSplit => 1,
				};
				assert_eq!(
					st.split[width.min(16)],
					expected_sections,
					"expected {expected_sections} team dispatches at width {width} for f64 m={m} k={k} ({path:?}): {st:?}"
				);
				assert_eq!(
					st.split.iter().skip(2).sum::<usize>(),
					expected_sections,
					"unexpected extra parallel sections for f64 m={m} k={k} ({path:?}): {st:?}"
				);
			}
		}

		// Complex64 checks for each regime with its own qualifying row-chunk shape.
		for (m, k, stride, width, path) in [
			(4usize, 16384usize, 4, team_width, Path::Tree),
			(64, 1024, 64, team_width, Path::Tree),
			(450, 1024, 450, 32, Path::RowChunk),
			(256, 256, 256, team_width, Path::RowSplit),
			(512, 512, 512, team_width, Path::Tree),
			(300, 128, 300, team_width, Path::RowSplit),
			(300, 1024, 300, team_width, Path::RowSplit),
			(384, 384, 384, team_width, Path::RowSplit),
			(384, 384, 768, team_width, Path::Tree),
		] {
			let team = make_team(width);
			let mut exec = team.exec(width);
			let lhs_parent_c64 = Mat::<c64>::from_fn(stride, k, |i, j| {
				c64::new(
					(((i * 3 + j * 11) % 23) as f64 - 11.0) / 7.0,
					(((i * 5 + j * 7) % 17) as f64 - 8.0) / 9.0,
				)
			});
			let lhs_c64 = lhs_parent_c64.as_ref().subrows(0, m);
			let rhs_c64 = Mat::<c64>::from_fn(k, 1, |j, _| {
				c64::new(
					(((j * 7 + 1) % 13) as f64 - 6.0) / 3.0,
					(((j * 3 + 2) % 11) as f64 - 5.0) / 11.0,
				) * [1.0, 1.0e3, 1.0e-3][(j * 7 / k) % 3]
			});
			let init_c = Mat::<c64>::from_fn(m, 1, |i, _| {
				c64::new(i as f64 * 0.25, -(i as f64) * 0.125)
			});
			for beta in [Accum::Replace, Accum::Add] {
				let run_c64 = |par: Par| {
					let mut dst = init_c.clone();
					matmul(
						dst.as_mut(),
						beta,
						lhs_c64,
						rhs_c64.as_ref(),
						c64::new(1.5, -0.5),
						par,
					);
					dst
				};
				let want = run_c64(Par::Seq);
				let (got1, got2, st) = exec
					.team(|team| {
						let mut par = Par::Team(team);
						stats::enable(true);
						let _ = stats::take();
						let g1 = run_c64(par.reborrow());
						stats::enable(false);
						let st = stats::take();
						let g2 = run_c64(par);
						(g1, g2, st)
					})
					.expect("a team token");
				let bits = |a: &Mat<c64>| {
					(0..a.nrows())
						.map(|i| {
							(a[(i, 0)].re.to_bits(), a[(i, 0)].im.to_bits())
						})
						.collect::<alloc::vec::Vec<_>>()
				};
				assert_eq!(
					bits(&got1),
					bits(&got2),
					"c64 m={m} k={k} not bitwise repeatable"
				);
				let expected = if path == Path::RowSplit {
					want
				} else {
					let partials = (0..width)
						.map(|t| {
							let (lo, len) =
								crate::utils::thread::par_split_indices(
									k, t, width,
								);
							let mut part = Mat::<c64>::zeros(m, 1);
							matmul(
								part.as_mut(),
								Accum::Replace,
								lhs_c64.subcols(lo, len),
								rhs_c64.as_ref().subrows(lo, len),
								c64::new(1.5, -0.5),
								Par::Seq,
							);
							(0..m).map(|i| part[(i, 0)]).collect()
						})
						.collect::<alloc::vec::Vec<alloc::vec::Vec<c64>>>();
					Mat::<c64>::from_fn(m, 1, |i, _| {
						let column = partials.iter().map(|p| p[i]);
						let old = (beta == Accum::Add).then(|| init_c[(i, 0)]);
						match path {
							Path::Tree => {
								let root =
									pairwise(column.collect(), |a, b| a + b);
								old.map_or(root, |old| old + root)
							},
							Path::RowChunk => old
								.into_iter()
								.chain(column)
								.reduce(|a, b| a + b)
								.unwrap(),
							Path::RowSplit => unreachable!(),
						}
					})
				};
				assert_eq!(
					bits(&got1),
					bits(&expected),
					"c64 m={m} k={k} ({path:?}) order"
				);
				let expected_sections = match path {
					Path::RowChunk => 2,
					Path::Tree | Path::RowSplit => 1,
				};
				assert_eq!(
					st.split[width.min(16)],
					expected_sections,
					"expected {expected_sections} team dispatches at width {width} for c64 m={m} k={k} ({path:?}): {st:?}"
				);
				assert_eq!(
					st.split.iter().skip(2).sum::<usize>(),
					expected_sections,
					"unexpected extra parallel sections for c64 m={m} k={k} ({path:?}): {st:?}"
				);
			}
		}

		// Single-precision coverage of the new dispatch branches (square gate, wide row
		// split, and the 4 MiB span boundary with its element-width scaling). `f32` has
		// `min_row_slice = 64`, so the row-split cases use `m = 448` at width 7 and the
		// 384-row span boundary at width 5; its 4-byte elements double the span strides.
		for (m, k, stride, width, path) in [
			(448usize, 448usize, 448, team_width, Path::RowSplit),
			(512, 512, 512, team_width, Path::Tree),
			(448, 1024, 448, team_width, Path::RowSplit),
			(384, 384, 1536, 5, Path::RowSplit),
			(384, 384, 3072, 5, Path::Tree),
		] {
			let team = make_team(width);
			let mut exec = team.exec(width);
			let lhs_parent_f32 = Mat::<f32>::from_fn(stride, k, |i, j| {
				(((i * 7 + j * 13) % 29) as f32 - 14.0) / 7.0
			});
			let lhs_f32 = lhs_parent_f32.as_ref().subrows(0, m);
			let rhs_f32 = Mat::<f32>::from_fn(k, 1, |j, _| {
				(((j * 5 + 3) % 19) as f32 - 9.0) / 3.0
					* [1.0, 1.0e3, 1.0e-3][(j * 7 / k) % 3]
			});
			for beta in [Accum::Replace, Accum::Add] {
				let init = Mat::<f32>::from_fn(m + 1, 1, |i, _| {
					(i as f32) * 0.5 - 3.0
				});
				let run_f32 = |par: Par| {
					let mut buf = init.clone();
					let dst = buf.as_mut().subrows_mut(1, m);
					matmul(dst, beta, lhs_f32, rhs_f32.as_ref(), 1.75, par);
					buf
				};
				let want = run_f32(Par::Seq);
				let (got1, got2, st) = exec
					.team(|team| {
						let mut par = Par::Team(team);
						stats::enable(true);
						let _ = stats::take();
						let g1 = run_f32(par.reborrow());
						stats::enable(false);
						let st = stats::take();
						let g2 = run_f32(par);
						(g1, g2, st)
					})
					.expect("a team token");
				let bits = |a: &Mat<f32>| {
					(0..a.nrows())
						.map(|i| a[(i, 0)].to_bits())
						.collect::<alloc::vec::Vec<_>>()
				};
				assert_eq!(
					bits(&got1),
					bits(&got2),
					"f32 m={m} k={k} not bitwise repeatable"
				);
				let expected = if path == Path::RowSplit {
					want.clone()
				} else {
					let partials = (0..width)
						.map(|t| {
							let (lo, len) =
								crate::utils::thread::par_split_indices(
									k, t, width,
								);
							let mut part = Mat::<f32>::zeros(m, 1);
							matmul(
								part.as_mut(),
								Accum::Replace,
								lhs_f32.subcols(lo, len),
								rhs_f32.as_ref().subrows(lo, len),
								1.75,
								Par::Seq,
							);
							(0..m).map(|i| part[(i, 0)]).collect()
						})
						.collect::<alloc::vec::Vec<alloc::vec::Vec<f32>>>();
					let mut expected = init.clone();
					for i in 0..m {
						let column = partials.iter().map(|p| p[i]);
						let old =
							(beta == Accum::Add).then(|| init[(i + 1, 0)]);
						expected[(i + 1, 0)] = match path {
							Path::Tree => {
								let root =
									pairwise(column.collect(), |a, b| a + b);
								old.map_or(root, |old| old + root)
							},
							Path::RowChunk => old
								.into_iter()
								.chain(column)
								.reduce(|a, b| a + b)
								.unwrap(),
							Path::RowSplit => unreachable!(),
						};
					}
					expected
				};
				assert_eq!(
					bits(&got1),
					bits(&expected),
					"f32 m={m} k={k} ({path:?}) order"
				);
				let expected_sections = match path {
					Path::RowChunk => 2,
					Path::Tree | Path::RowSplit => 1,
				};
				assert_eq!(
					st.split[width.min(16)],
					expected_sections,
					"expected {expected_sections} team dispatches at width {width} for f32 m={m} k={k} ({path:?}): {st:?}"
				);
				assert_eq!(
					st.split.iter().skip(2).sum::<usize>(),
					expected_sections,
					"unexpected extra parallel sections for f32 m={m} k={k} ({path:?}): {st:?}"
				);
			}
		}

		let team = make_team(team_width);
		let mut exec = team.exec(team_width);

		// Directly exercise parallel binary-tree rounds (`rw >= 2`) above `min_team_section_ns`:
		// 7 columns x 16384 rows -> rounds of 3 pairs (width 3) and 2 pairs (width 2) dispatch.
		let tree_m = 16384usize;
		// row 0 is all `-0.0`: the tree copies its root, so `Replace` must keep the sign (a sum
		// started from `+0.0` would lose it)
		let tmp_init = Mat::<f64>::from_fn(tree_m, team_width, |i, j| {
			if i == 0 {
				-0.0
			} else {
				(((i * 5 + j * 11) % 23) as f64 - 11.0) / 7.0
					* [1.0, 1.0e3, 1.0e-3][j % 3]
			}
		});
		let dst_init = Mat::<f64>::from_fn(tree_m, 1, |i, _| {
			if i == 0 { -0.0 } else { (i % 7) as f64 / 3.0 }
		});
		for beta in [Accum::Replace, Accum::Add] {
			let want = Mat::<f64>::from_fn(tree_m, 1, |i, _| {
				let root = pairwise(
					(0..team_width).map(|j| tmp_init[(i, j)]).collect(),
					|a, b| a + b,
				);
				match beta {
					Accum::Replace => root,
					Accum::Add => dst_init[(i, 0)] + root,
				}
			});
			let (got, st) = exec
				.team(|team| {
					let mut dst = dst_init.clone();
					let mut tmp = tmp_init.clone();
					with_dim!(M, tree_m);
					stats::enable(true);
					let _ = stats::take();
					super::matvec_colmajor::reduce_cols_tree(
						dst.as_mut()
							.col_mut(0)
							.as_row_shape_mut(M)
							.try_as_col_major_mut()
							.unwrap(),
						beta,
						tmp.as_mut()
							.as_row_shape_mut(M)
							.try_as_col_major_mut()
							.unwrap(),
						Par::Team(team),
					);
					stats::enable(false);
					(dst, stats::take())
				})
				.expect("a team token");
			for i in 0..tree_m {
				assert_eq!(
					got[(i, 0)].to_bits(),
					want[(i, 0)].to_bits(),
					"parallel tree reduction mismatch for {beta:?}, row {i}"
				);
			}
			assert!(
				st.split[3] >= 1 && st.split[2] >= 1,
				"expected parallel tree rounds at widths 3 and 2: {st:?}"
			);
		}
	}

	/// Below the flop floor `matmul` runs the sequential kernel whatever budget
	/// the caller passes, above it the team splits the product into tiles, and above
	/// `cost::TILED_CEILING` it hands it to the kernel's own job grid: all three must compute
	/// the same product, at a size in each regime.
	#[test]
	fn thread_budget_does_not_change_the_product() {
		// the last shape is the one above the tile ceiling: if it ever falls below, the
		// kernel's own grid loses its only coverage
		assert!(
			crate::utils::cost::serial_time(
				640 * 640 * 640,
				crate::utils::cost::gemm_ns_per_mac::<f64>(),
			) > crate::utils::cost::TILED_CEILING
		);
		for (m, k, n) in [
			(32, 32, 32),
			(64, 64, 64),
			(17, 23, 31),
			(128, 128, 128),
			(640, 640, 640),
		] {
			let lhs = Mat::<f64>::from_fn(m, k, |i, j| {
				((i * 7 + j * 13) % 11) as f64 * 0.5 - 2.5
			});
			let rhs = Mat::<f64>::from_fn(k, n, |i, j| {
				((i * 5 + j * 3) % 7) as f64 * 0.25 - 1.0
			});
			let mut sequential = Mat::<f64>::zeros(m, n);
			matmul(
				sequential.as_mut(),
				Accum::Replace,
				lhs.as_ref(),
				rhs.as_ref(),
				1.0,
				Par::Seq,
			);
			let mut threaded = Mat::<f64>::zeros(m, n);
			crate::team::with_team(8, |par| {
				matmul(
					threaded.as_mut(),
					Accum::Replace,
					lhs.as_ref(),
					rhs.as_ref(),
					1.0,
					par,
				)
			});
			for i in 0..m {
				for j in 0..n {
					let d = (sequential[(i, j)] - threaded[(i, j)]).abs();
					assert!(d < 1e-12, "({i}, {j}): {d}");
				}
			}
		}
	}
	#[test]
	#[ignore = "takes too long"]
	fn test_matmul() {
		let rng = &mut StdRng::seed_from_u64(0);
		if option_env!("CI") == Some("true") {
			return;
		}
		/// the sequential arm, then the parallel one on a team of four
		fn for_each_par(mut f: impl FnMut(Par<'_>)) {
			f(Par::Seq);
			crate::team::with_team(4, f);
		}
		let betas = [Accum::Replace, Accum::Add];
		#[cfg(not(miri))]
		let bools = [false, true];
		#[cfg(not(miri))]
		let alphas = [c32::ONE, c32::ZERO, c32::new(21.04, -12.13)];
		#[cfg(not(miri))]
		let conjs = [Conj::Yes, Conj::No];
		#[cfg(miri)]
		let bools = [true];
		#[cfg(miri)]
		let alphas = [c32::new(0.3218, -1.217489)];
		#[cfg(miri)]
		let par = [Par::Seq];
		#[cfg(miri)]
		let conjs = [Conj::Yes];
		let big0 = 127;
		let big1 = 128;
		let big2 = 129;
		let mid0 = 15;
		let mid1 = 16;
		let mid2 = 17;
		for (m, n, k) in [
			(big0, big1, 5),
			(big1, big0, 5),
			(big0, big2, 5),
			(big2, big0, 5),
			(mid0, mid0, 5),
			(mid1, mid1, 5),
			(mid2, mid2, 5),
			(mid0, mid1, 5),
			(mid1, mid0, 5),
			(mid0, mid2, 5),
			(mid2, mid0, 5),
			(mid0, 1, 1),
			(1, mid0, 1),
			(1, 1, mid0),
			(1, mid0, mid0),
			(mid0, 1, mid0),
			(mid0, mid0, 1),
			(1, 1, 1),
		] {
			let distribution =
				ComplexDistribution::new(StandardNormal, StandardNormal);
			let a = CwiseMatDistribution {
				nrows: m,
				ncols: k,
				dist: distribution,
			}
			.rand::<Mat<c32>>(rng);
			let b = CwiseMatDistribution {
				nrows: k,
				ncols: n,
				dist: distribution,
			}
			.rand::<Mat<c32>>(rng);
			let mut acc_init = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: distribution,
			}
			.rand::<Mat<c32>>(rng);
			let a = a.as_ref();
			let b = b.as_ref();
			for reverse_acc_cols in bools {
				for reverse_acc_rows in bools {
					for reverse_b_cols in bools {
						for reverse_b_rows in bools {
							for reverse_a_cols in bools {
								for reverse_a_rows in bools {
									for a_colmajor in bools {
										for b_colmajor in bools {
											for acc_colmajor in bools {
												let a = if a_colmajor {
													a
												} else {
													a.transpose()
												};
												let mut a = if a_colmajor {
													a
												} else {
													a.transpose()
												};
												let b = if b_colmajor {
													b
												} else {
													b.transpose()
												};
												let mut b = if b_colmajor {
													b
												} else {
													b.transpose()
												};
												if reverse_a_rows {
													a = a.reverse_rows();
												}
												if reverse_a_cols {
													a = a.reverse_cols();
												}
												if reverse_b_rows {
													b = b.reverse_rows();
												}
												if reverse_b_cols {
													b = b.reverse_cols();
												}
												for conj_a in conjs {
													for conj_b in conjs {
														for_each_par(
															|mut par| {
																for beta in
																	betas
																{
																	for alpha in
																		alphas
																	{
																		test_matmul_impl(
																		reverse_acc_cols,
																		reverse_acc_rows,
																		acc_colmajor,
																		m,
																		n,
																		conj_a,
																		conj_b,
																		par.reborrow(),
																		beta,
																		alpha,
																		acc_init.as_mut(),
																		a,
																		b,
																	);
																	}
																}
															},
														);
													}
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	#[test]
	fn test_matmul_with_conj_uninit() {
		let lhs = mat![[1.0_f64, 2.0], [3.0, 4.0]];
		let rhs = mat![[5.0_f64, 6.0], [7.0, 8.0]];
		let mut data = [MaybeUninit::<f64>::uninit(); 4];
		let dst = MatUninitMut::from_column_major_slice_mut(&mut data, 2, 2);
		let result = matmul_with_conj_uninit(
			dst,
			lhs.as_ref(),
			Conj::No,
			rhs.as_ref(),
			Conj::No,
			1.0,
			Par::Seq,
		);
		assert!(result[(0, 0)] == 19.0);
		assert!(result[(1, 0)] == 43.0);
		assert!(result[(0, 1)] == 22.0);
		assert!(result[(1, 1)] == 50.0);
	}

	/// A matrix-vector product into uninitialized storage: the shape for which the `gemm` crate
	/// would take its GEMV path, which forms a slice of the destination (run it under Miri).
	#[test]
	fn test_matmul_with_conj_uninit_matrix_vector() {
		let lhs = mat![[1.0_f64, 2.0, 3.0], [4.0, 5.0, 6.0]];
		let rhs = mat![[1.0_f64], [-1.0], [2.0]];
		let mut data = [MaybeUninit::<f64>::uninit(); 2];
		let dst = MatUninitMut::from_column_major_slice_mut(&mut data, 2, 1);
		let result = matmul_with_conj_uninit(
			dst,
			lhs.as_ref(),
			Conj::No,
			rhs.as_ref(),
			Conj::No,
			1.0,
			Par::Seq,
		);
		assert!(result[(0, 0)] == 5.0);
		assert!(result[(1, 0)] == 11.0);
	}

	/// A one-row destination must take the same `matvec` route as the replace entry and
	/// produce its bits. The x86 AVX2 native block used to run the full GEMM kernel for one
	/// row, which is 2.2x slower and accumulates in a different order (tensor4all/faer#200).
	#[test]
	fn test_matmul_with_conj_uninit_thin_matches_replace_bits() {
		let value = |i: usize, j: usize| {
			let x =
				(i.wrapping_mul(2_654_435_761).wrapping_add(j * 40_503)) % 1009;
			x as f64 / 503.0 - 1.0
		};
		for (m, k, n) in [(1usize, 141, 282), (1, 141, 141)] {
			let lhs = Mat::<f64>::from_fn(m, k, &value);
			let rhs = Mat::<f64>::from_fn(k, n, |i, j| value(i + 17, j + 31));
			let mut expected = Mat::<f64>::zeros(m, n);
			matmul_with_conj(
				expected.as_mut(),
				Accum::Replace,
				lhs.as_ref(),
				Conj::No,
				rhs.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			let mut data = alloc::vec![MaybeUninit::<f64>::uninit(); m * n];
			let dst =
				MatUninitMut::from_column_major_slice_mut(&mut data, m, n);
			let result = matmul_with_conj_uninit(
				dst,
				lhs.as_ref(),
				Conj::No,
				rhs.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			for j in 0..n {
				for i in 0..m {
					::core::assert_eq!(
						result[(i, j)].to_bits(),
						expected[(i, j)].to_bits(),
						"{m}x{k}x{n} f64 ({i}, {j})"
					);
				}
			}
		}
		let value = |i: usize, j: usize| {
			let x =
				(i.wrapping_mul(2_654_435_761).wrapping_add(j * 40_503)) % 1009;
			c64::new(
				x as f64 / 503.0 - 1.0,
				((x * 7 + i) % 211) as f64 / 105.0 - 1.0,
			)
		};
		for (m, k, n) in [(1usize, 141, 282), (1, 141, 141)] {
			let lhs = Mat::<c64>::from_fn(m, k, &value);
			let rhs = Mat::<c64>::from_fn(k, n, |i, j| value(i + 17, j + 31));
			let mut expected = Mat::<c64>::zeros(m, n);
			matmul_with_conj(
				expected.as_mut(),
				Accum::Replace,
				lhs.as_ref(),
				Conj::No,
				rhs.as_ref(),
				Conj::No,
				c64::new(1.0, 0.0),
				Par::Seq,
			);
			let mut data = alloc::vec![MaybeUninit::<c64>::uninit(); m * n];
			let dst =
				MatUninitMut::from_column_major_slice_mut(&mut data, m, n);
			let result = matmul_with_conj_uninit(
				dst,
				lhs.as_ref(),
				Conj::No,
				rhs.as_ref(),
				Conj::No,
				c64::new(1.0, 0.0),
				Par::Seq,
			);
			for j in 0..n {
				for i in 0..m {
					::core::assert_eq!(
						result[(i, j)].re.to_bits(),
						expected[(i, j)].re.to_bits(),
						"{m}x{k}x{n} c64 ({i}, {j}) re"
					);
					::core::assert_eq!(
						result[(i, j)].im.to_bits(),
						expected[(i, j)].im.to_bits(),
						"{m}x{k}x{n} c64 ({i}, {j}) im"
					);
				}
			}
		}
	}

	/// A row-major-lhs `n == 1` product (`O^T x`) must route through `matvec_rowmajor` and be
	/// bitwise identical to both the vector-first `m == 1` path (`x^T O`) and the `Accum::Replace`
	/// entry (tensor4all/tenferro-rs#3039).
	#[test]
	fn test_matmul_with_conj_uninit_rowmajor_matvec_matches_vector_first_bits()
	{
		let val_f64 = |i: usize, j: usize| {
			let x =
				(i.wrapping_mul(2_654_435_761).wrapping_add(j * 40_503)) % 1009;
			x as f64 / 503.0 - 1.0
		};
		for &(c, s) in &[(141usize, 73usize), (64, 37)] {
			let o = Mat::<f64>::from_fn(c, s, &val_f64);
			let x = Mat::<f64>::from_fn(c, 1, |i, _| val_f64(i + 17, 31));
			let ot = o.as_ref().transpose();
			let xt = x.as_ref().transpose();
			let mut replace = Mat::<f64>::zeros(s, 1);
			matmul_with_conj(
				replace.as_mut(),
				Accum::Replace,
				ot,
				Conj::No,
				x.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			let mut mat_first_buf = alloc::vec![MaybeUninit::<f64>::uninit(); s];
			let mat_first = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(
					&mut mat_first_buf,
					s,
					1,
				),
				ot,
				Conj::No,
				x.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			let mut vec_first_buf = alloc::vec![MaybeUninit::<f64>::uninit(); s];
			let vec_first = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(
					&mut vec_first_buf,
					1,
					s,
				),
				xt,
				Conj::No,
				o.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			for i in 0..s {
				::core::assert_eq!(
					mat_first[(i, 0)].to_bits(),
					vec_first[(0, i)].to_bits(),
					"f64 ({c}, {s}) O^T x vs x^T O at {i}"
				);
				::core::assert_eq!(
					mat_first[(i, 0)].to_bits(),
					replace[(i, 0)].to_bits(),
					"f64 ({c}, {s}) uninit vs replace at {i}"
				);
			}
			// Negative stride pair (`lhs.col_stride() == -1`, `rhs.row_stride() == -1`)
			// also routes to `matvec_rowmajor` and matches `Accum::Replace` bit-for-bit.
			let mut rev_replace = Mat::<f64>::zeros(s, 1);
			matmul_with_conj(
				rev_replace.as_mut(),
				Accum::Replace,
				ot.reverse_cols(),
				Conj::No,
				x.as_ref().reverse_rows(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			let mut rev_buf = alloc::vec![MaybeUninit::<f64>::uninit(); s];
			let rev_uninit = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(&mut rev_buf, s, 1),
				ot.reverse_cols(),
				Conj::No,
				x.as_ref().reverse_rows(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			for i in 0..s {
				::core::assert_eq!(
					rev_uninit[(i, 0)].to_bits(),
					rev_replace[(i, 0)].to_bits(),
					"f64 ({c}, {s}) reversed strides at {i}"
				);
			}
			// Column-major `n == 1` (`O y`) remains accurate.
			let y = Mat::<f64>::from_fn(s, 1, |j, _| val_f64(j + 23, 41));
			let mut oy_buf = alloc::vec![MaybeUninit::<f64>::uninit(); c];
			let oy = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(&mut oy_buf, c, 1),
				o.as_ref(),
				Conj::No,
				y.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			for i in 0..c {
				let mut ref_sum = 0.0f64;
				for j in 0..s {
					ref_sum += o[(i, j)] * y[(j, 0)];
				}
				::core::assert!(
					(oy[(i, 0)] - ref_sum).abs() < 1e-12,
					"f64 ({c}, {s}) col-major O y mismatch at {i}: {} vs {ref_sum}",
					oy[(i, 0)]
				);
			}
		}
		for &(c, s) in &[(141usize, 73usize), (64, 37)] {
			let o = Mat::<f32>::from_fn(c, s, |i, j| val_f64(i, j) as f32);
			let x = Mat::<f32>::from_fn(c, 1, |i, _| val_f64(i + 17, 31) as f32);
			let mut mat_first_buf = alloc::vec![MaybeUninit::<f32>::uninit(); s];
			let mat_first = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(
					&mut mat_first_buf,
					s,
					1,
				),
				o.as_ref().transpose(),
				Conj::No,
				x.as_ref(),
				Conj::No,
				1.0f32,
				Par::Seq,
			);
			let mut vec_first_buf = alloc::vec![MaybeUninit::<f32>::uninit(); s];
			let vec_first = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(
					&mut vec_first_buf,
					1,
					s,
				),
				x.as_ref().transpose(),
				Conj::No,
				o.as_ref(),
				Conj::No,
				1.0f32,
				Par::Seq,
			);
			for i in 0..s {
				::core::assert_eq!(
					mat_first[(i, 0)].to_bits(),
					vec_first[(0, i)].to_bits(),
					"f32 ({c}, {s}) O^T x vs x^T O at {i}"
				);
			}
		}
		let val_c64 = |i: usize, j: usize| {
			let x =
				(i.wrapping_mul(2_654_435_761).wrapping_add(j * 40_503)) % 1009;
			c64::new(
				x as f64 / 503.0 - 1.0,
				((x * 7 + i) % 211) as f64 / 105.0 - 1.0,
			)
		};
		for &(c, s) in &[(141usize, 73usize), (64, 37)] {
			let o = Mat::<c64>::from_fn(c, s, &val_c64);
			let x = Mat::<c64>::from_fn(c, 1, |i, _| val_c64(i + 17, 31));
			for conj_o in [Conj::No, Conj::Yes] {
				let mut mat_first_buf =
					alloc::vec![MaybeUninit::<c64>::uninit(); s];
				let mat_first = matmul_with_conj_uninit(
					MatUninitMut::from_column_major_slice_mut(
						&mut mat_first_buf,
						s,
						1,
					),
					o.as_ref().transpose(),
					conj_o,
					x.as_ref(),
					Conj::No,
					c64::new(1.0, 0.0),
					Par::Seq,
				);
				let mut vec_first_buf =
					alloc::vec![MaybeUninit::<c64>::uninit(); s];
				let vec_first = matmul_with_conj_uninit(
					MatUninitMut::from_column_major_slice_mut(
						&mut vec_first_buf,
						1,
						s,
					),
					x.as_ref().transpose(),
					Conj::No,
					o.as_ref(),
					conj_o,
					c64::new(1.0, 0.0),
					Par::Seq,
				);
				for i in 0..s {
					::core::assert_eq!(
						mat_first[(i, 0)].re.to_bits(),
						vec_first[(0, i)].re.to_bits(),
						"c64 ({c}, {s}) conj={conj_o:?} re at {i}"
					);
					::core::assert_eq!(
						mat_first[(i, 0)].im.to_bits(),
						vec_first[(0, i)].im.to_bits(),
						"c64 ({c}, {s}) conj={conj_o:?} im at {i}"
					);
				}
			}
		}
		for &(c, s) in &[(141usize, 73usize), (64, 37)] {
			let o = Mat::<c32>::from_fn(c, s, |i, j| {
				let v = val_c64(i, j);
				c32::new(v.re as f32, v.im as f32)
			});
			let x = Mat::<c32>::from_fn(c, 1, |i, _| {
				let v = val_c64(i + 17, 31);
				c32::new(v.re as f32, v.im as f32)
			});
			let mut mat_first_buf = alloc::vec![MaybeUninit::<c32>::uninit(); s];
			let mat_first = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(
					&mut mat_first_buf,
					s,
					1,
				),
				o.as_ref().transpose(),
				Conj::Yes,
				x.as_ref(),
				Conj::No,
				c32::new(1.0, 0.0),
				Par::Seq,
			);
			let mut vec_first_buf = alloc::vec![MaybeUninit::<c32>::uninit(); s];
			let vec_first = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(
					&mut vec_first_buf,
					1,
					s,
				),
				x.as_ref().transpose(),
				Conj::No,
				o.as_ref(),
				Conj::Yes,
				c32::new(1.0, 0.0),
				Par::Seq,
			);
			for i in 0..s {
				::core::assert_eq!(
					mat_first[(i, 0)].re.to_bits(),
					vec_first[(0, i)].re.to_bits(),
					"c32 ({c}, {s}) re at {i}"
				);
				::core::assert_eq!(
					mat_first[(i, 0)].im.to_bits(),
					vec_first[(0, i)].im.to_bits(),
					"c32 ({c}, {s}) im at {i}"
				);
			}
		}
	}

	/// The route of the two one-column `matmul_uninit_imp` products on a team, read from the
	/// dispatch counters rather than from a time: the column-major `O y` takes the packed
	/// `private_gemm_x86` product and the row-major-lhs `O^T x` does not. The gate sits above the
	/// `Par` match, so pinning the branch on a team pins the sequential call as well
	/// (tensor4all/tenferro-rs#3039, colmat-rs#388).
	#[cfg(all(target_arch = "x86_64", feature = "std", feature = "threadteam"))]
	#[test]
	fn rowmajor_matvec_uninit_leaves_the_packed_gemm_kernel_alone() {
		use crate::utils::team::{kernel, stats};
		if kernel::available::<f64>().is_none() {
			// no packed kernel on this host: both shapes take the fallback
			return;
		}
		let (c, s) = (2048usize, 512usize);
		let o = Mat::<f64>::from_fn(c, s, |i, j| {
			let v =
				(i.wrapping_mul(2_654_435_761).wrapping_add(j * 40_503)) % 1009;
			v as f64 / 503.0 - 1.0
		});
		let x = Mat::<f64>::from_fn(c, 1, |i, _| (i % 13) as f64 * 0.1);
		let y = Mat::<f64>::from_fn(s, 1, |j, _| (j % 11) as f64 * 0.1);
		// one one-column product through the uninit entry, into a fresh buffer
		let mul = |par: Par<'_>, lhs: MatRef<'_, f64>, rows: usize, rhs| {
			let mut buf = alloc::vec![MaybeUninit::<f64>::uninit(); rows];
			let dst = matmul_with_conj_uninit(
				MatUninitMut::from_column_major_slice_mut(&mut buf, rows, 1),
				lhs,
				Conj::No,
				rhs,
				Conj::No,
				1.0,
				par,
			);
			(0..rows)
				.map(|i| dst[(i, 0)])
				.collect::<alloc::vec::Vec<f64>>()
		};
		let mut par = Par::Seq;
		let packed_seq = mul(par.reborrow(), o.as_ref(), c, y.as_ref());
		let matvec_seq =
			mul(par.reborrow(), o.as_ref().transpose(), s, x.as_ref());
		let (packed_team, matvec_team, packed, matvec) =
			crate::team::with_team(4, |mut par| {
				stats::enable(true);
				let _ = stats::take();
				let cm = mul(par.reborrow(), o.as_ref(), c, y.as_ref());
				let packed = stats::take();
				let rm =
					mul(par.reborrow(), o.as_ref().transpose(), s, x.as_ref());
				let matvec = stats::take();
				stats::enable(false);
				(cm, rm, packed, matvec)
			});
		// the probe sees the packed kernel at this shape (otherwise the assertion below
		// would hold for the wrong reason)
		crate::assert!(
			packed.gemm_tiled + packed.gemm_team_kernel > 0,
			"column-major n == 1 must run the packed product on the team: {packed:?}"
		);
		::core::assert_eq!(
			matvec.gemm_tiled
				+ matvec.gemm_team_kernel
				+ matvec.gemm_below_floor,
			0,
			"row-major-lhs n == 1 must take the matvec route: {matvec:?}"
		);
		// and the route computes the same product: rows are independent reductions, so the
		// team's row split of `matvec_rowmajor` is bit-identical to the sequential call
		for i in 0..s {
			::core::assert_eq!(
				matvec_team[i].to_bits(),
				matvec_seq[i].to_bits(),
				"O^T x row {i} differs between 4T and 1T"
			);
		}
		for (i, (a, b)) in packed_team.iter().zip(&packed_seq).enumerate() {
			crate::assert!(
				(a - b).abs() <= 1e-12 * (1.0 + b.abs()),
				"O y row {i}: {a} vs {b}"
			);
		}
	}

	/// Packed x86_64 products through `matmul_with_conj_uninit` (both column-major `n == 1`
	/// `O y` and two-dimensional `n >= 2`) must return with the upper vector state
	/// (`XSTATE_BV` bits 2 and 6, `YMM_Hi128 | ZMM_Hi256`) clean, as guaranteed by
	/// `t4a-private-gemm-x86 >= 0.1.31` (tensor4all/tenferro-rs#3042,
	/// t4a-private-gemm-x86#32).
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn matmul_with_conj_uninit_leaves_clean_upper_vector_state() {
		use core::arch::x86_64::{__cpuid_count, _xgetbv};
		let has_packed_kernel = std::arch::is_x86_feature_detected!("avx512f")
			|| (std::arch::is_x86_feature_detected!("avx2")
				&& std::arch::is_x86_feature_detected!("fma"));
		// XGETBV with ECX = 1 needs CPUID.(EAX = 0DH, ECX = 1):EAX[2]
		let xgetbv1 = (__cpuid_count(0xd, 1).eax & (1 << 2)) != 0;
		if !has_packed_kernel || !xgetbv1 {
			return;
		}
		#[target_feature(enable = "xsave")]
		unsafe fn in_use() -> u64 {
			// SAFETY: `xgetbv1` was checked above, and it implies XSAVE.
			unsafe { _xgetbv(1) }
		}
		const UPPER: u64 = (1 << 2) | (1 << 6);

		let check =
			|label: &str, lhs: MatRef<'_, f64>, rhs: MatRef<'_, f64>| {
				let (m, n) = (lhs.nrows(), rhs.ncols());
				let mut buf = alloc::vec![MaybeUninit::<f64>::uninit(); m * n];
				crate::utils::simd::clear_upper_vector_state();
				// SAFETY: `xgetbv1` was checked above.
				let before = unsafe { in_use() } & UPPER;
				::core::assert_eq!(
					before, 0,
					"{label}: upper vector state not clean before call ({before:#04x})"
				);
				let dst = matmul_with_conj_uninit(
					MatUninitMut::from_column_major_slice_mut(&mut buf, m, n),
					lhs,
					Conj::No,
					rhs,
					Conj::No,
					1.0,
					Par::Seq,
				);
				// SAFETY: `xgetbv1` was checked above.
				let after = unsafe { in_use() } & UPPER;
				core::hint::black_box(&dst);
				::core::assert_eq!(
					after, 0,
					"{label}: upper vector state dirty after call ({after:#04x})"
				);
			};

		// Column-major n == 1 (`O y`, shape of tensor4all/tenferro-rs#3042)
		let o = Mat::<f64>::from_fn(47, 8, |i, j| ((i * 3 + j) % 7) as f64 * 0.1);
		let y = Mat::<f64>::from_fn(8, 1, |j, _| (j % 11) as f64 * 0.1);
		check("O y (47x8x1)", o.as_ref(), y.as_ref());

		// Two-dimensional packed product (n >= 2)
		let a = Mat::<f64>::from_fn(64, 64, |i, j| {
			((i + 3 * j) % 13) as f64 * 0.01
		});
		let b = Mat::<f64>::from_fn(64, 64, |i, j| {
			((2 * i + j) % 11) as f64 * 0.01
		});
		check("A B (64x64x64)", a.as_ref(), b.as_ref());
	}

	#[test]
	fn test_matmul_with_conj_uninit_strided_and_conjugated() {
		let lhs = mat![
			[c64::new(1.0, 2.0), c64::new(2.0, -1.0)],
			[c64::new(3.0, 1.0), c64::new(-2.0, 4.0)],
		];
		let rhs = mat![
			[c64::new(5.0, -1.0), c64::new(1.0, 3.0)],
			[c64::new(2.0, 2.0), c64::new(-4.0, 1.0)],
		];
		let mut expected = Mat::<c64>::zeros(2, 2);
		matmul_with_conj(
			expected.as_mut(),
			Accum::Replace,
			lhs.as_ref(),
			Conj::Yes,
			rhs.as_ref(),
			Conj::No,
			c64::new(2.0, 0.0),
			Par::Seq,
		);
		let mut data = [MaybeUninit::<c64>::uninit(); 7];
		let dst = unsafe {
			MatUninitMut::from_raw_parts_mut(data.as_mut_ptr(), 2, 2, 3, 1)
		};
		let result = matmul_with_conj_uninit(
			dst,
			lhs.as_ref(),
			Conj::Yes,
			rhs.as_ref(),
			Conj::No,
			c64::new(2.0, 0.0),
			Par::Seq,
		);
		for j in 0..2 {
			for i in 0..2 {
				assert!((result[(i, j)] - expected[(i, j)]).norm() < 1e-12);
			}
		}
	}

	#[test]
	fn test_matmul_with_conj_uninit_negative_destination_stride() {
		let lhs = mat![[1.0_f64, 2.0], [3.0, 4.0]];
		let rhs = mat![[5.0_f64, 6.0], [7.0, 8.0]];
		let mut data = [MaybeUninit::<f64>::uninit(); 4];
		let dst = unsafe {
			MatUninitMut::from_raw_parts_mut(
				data.as_mut_ptr().add(1),
				2,
				2,
				-1,
				2,
			)
		};
		let result = matmul_with_conj_uninit(
			dst,
			lhs.as_ref(),
			Conj::No,
			rhs.as_ref(),
			Conj::No,
			1.0,
			Par::Seq,
		);
		assert!(result[(0, 0)] == 19.0);
		assert!(result[(1, 0)] == 43.0);
		assert!(result[(0, 1)] == 22.0);
		assert!(result[(1, 1)] == 50.0);
	}

	#[test]
	fn test_matmul_with_conj_uninit_empty_inner_dimension() {
		let lhs = Mat::<f64>::zeros(2, 0);
		let rhs = Mat::<f64>::zeros(0, 3);
		let mut data = [MaybeUninit::<f64>::uninit(); 6];
		let dst = MatUninitMut::from_row_major_slice_mut(&mut data, 2, 3);
		let result = matmul_with_conj_uninit(
			dst,
			lhs.as_ref(),
			Conj::No,
			rhs.as_ref(),
			Conj::No,
			2.0,
			Par::Seq,
		);
		for i in 0..2 {
			for j in 0..3 {
				assert!(result[(i, j)] == 0.0);
			}
		}
	}

	#[test]
	fn test_matmul_with_conj_uninit_generic_scalar() {
		let from = |x: f64| <fx128 as ComplexFieldExt>::from_f64(x);
		let lhs =
			Mat::<fx128>::from_fn(2, 2, |i, j| from((i + 2 * j + 1) as f64));
		let rhs =
			Mat::<fx128>::from_fn(2, 2, |i, j| from((3 * i + j + 1) as f64));
		let mut data = [MaybeUninit::<fx128>::uninit(); 4];
		let dst = MatUninitMut::from_column_major_slice_mut(&mut data, 2, 2);
		let result = matmul_with_conj_uninit(
			dst,
			lhs.as_ref(),
			Conj::No,
			rhs.as_ref(),
			Conj::No,
			from(2.0),
			Par::Seq,
		);
		assert!(result[(0, 0)] == from(26.0));
		assert!(result[(1, 0)] == from(36.0));
		assert!(result[(0, 1)] == from(34.0));
		assert!(result[(1, 1)] == from(48.0));
	}

	/// The native kernels at sizes below and above the small-matrix and tiling thresholds: the destination starts as NaN, which a kernel that
	/// read it would carry into the product, and its padding rows must be left untouched.
	fn check_uninit_native<T: ComplexField + Copy + core::fmt::Debug>(
		from: impl Fn(f64, f64) -> T,
		dist: impl Fn(T, T) -> f64,
		tol: f64,
	) {
		let nan = <T as ComplexFieldExt>::from_f64(f64::NAN);
		for (m, k, n) in [
			(1, 1, 1),
			(3, 4, 5),
			(17, 23, 31),
			(64, 64, 64),
			(130, 70, 90),
			(5, 300, 7),
			(9, 600, 7),
		] {
			for (conj_lhs, conj_rhs) in [
				(Conj::No, Conj::No),
				(Conj::Yes, Conj::No),
				(Conj::No, Conj::Yes),
			] {
				for row_major in [false, true] {
					let lhs = Mat::<T>::from_fn(m, k, |i, j| {
						from(
							((i * 7 + j * 3) % 11) as f64 - 5.0,
							((i + 2 * j) % 5) as f64 - 2.0,
						)
					});
					let rhs = Mat::<T>::from_fn(k, n, |i, j| {
						from(
							((i * 5 + j) % 13) as f64 - 6.0,
							((3 * i + j) % 7) as f64 - 3.0,
						)
					});
					let alpha = from(0.5, -1.5);
					let mut expected = Mat::<T>::zeros(m, n);
					matmul_with_conj(
						expected.as_mut(),
						Accum::Replace,
						lhs.as_ref(),
						conj_lhs,
						rhs.as_ref(),
						conj_rhs,
						alpha,
						Par::Seq,
					);
					// a padded leading dimension: three NaN elements between columns (or rows)
					let (rs, cs, len) = if row_major {
						(n as isize + 3, 1, m * (n + 3))
					} else {
						(1, m as isize + 3, n * (m + 3))
					};
					let mut data = alloc::vec![MaybeUninit::new(nan); len];
					let dst = unsafe {
						MatUninitMut::<T>::from_raw_parts_mut(
							data.as_mut_ptr(),
							m,
							n,
							rs,
							cs,
						)
					};
					let result = matmul_with_conj_uninit(
						dst,
						lhs.as_ref(),
						conj_lhs,
						rhs.as_ref(),
						conj_rhs,
						alpha,
						Par::Seq,
					);
					for j in 0..n {
						for i in 0..m {
							let err = dist(result[(i, j)], expected[(i, j)]);
							::core::assert!(
								err <= tol * k as f64 * 200.0,
								"{m}x{k}x{n} ({i}, {j}): {:?} vs {:?}",
								result[(i, j)],
								expected[(i, j)]
							);
						}
					}
					let inner = if row_major { n } else { m };
					for (p, x) in data.iter().enumerate() {
						if p % (inner + 3) >= inner {
							let x = unsafe { x.assume_init() };
							::core::assert!(
								is_nan(&x),
								"{m}x{k}x{n}: padding element {p} was written"
							);
						}
					}
				}
			}
		}
	}

	#[test]
	fn test_matmul_with_conj_uninit_native_never_reads_destination() {
		check_uninit_native(
			|x, _| x as f32,
			|a: f32, b| (a - b).abs() as f64,
			1e-6,
		);
		check_uninit_native(|x, _| x, |a: f64, b| (a - b).abs(), 1e-14);
		check_uninit_native(
			|x, y| c32::new(x as f32, y as f32),
			|a: c32, b| (a - b).norm() as f64,
			1e-6,
		);
		check_uninit_native(c64::new, |a: c64, b| (a - b).norm(), 1e-14);
	}

	/// The uninitialized entry matches the replace entry on a team: the reference is built with
	/// the same team and compared with `==`, which treats `+0.0` and `-0.0` as equal, so this is
	/// representation equality at one width rather than a bitwise claim (bitwise agreement is
	/// promised at a fixed thread count only, `docs/reproducibility.md`, tensor4all/faer#327).
	/// The serial product is compared within a relative tolerance.
	#[cfg(feature = "threadteam")]
	#[test]
	fn test_matmul_with_conj_uninit_team() {
		crate::utils::team::with_team(3, |mut par| {
			{
				let lhs = Mat::<f64>::from_fn(130, 70, |i, j| {
					((i * 7 + j * 3) % 11) as f64 - 5.0
				});
				let rhs = Mat::<f64>::from_fn(70, 90, |i, j| {
					((i * 5 + j) % 13) as f64 - 6.0
				});
				let mut expected = Mat::<f64>::zeros(130, 90);
				matmul_with_conj(
					expected.as_mut(),
					Accum::Replace,
					lhs.as_ref(),
					Conj::No,
					rhs.as_ref(),
					Conj::No,
					1.0,
					par.reborrow(),
				);
				let mut data =
					alloc::vec![MaybeUninit::new(f64::NAN); 130 * 90];
				let dst = MatUninitMut::from_column_major_slice_mut(
					&mut data, 130, 90,
				);
				let result = matmul_with_conj_uninit(
					dst,
					lhs.as_ref(),
					Conj::No,
					rhs.as_ref(),
					Conj::No,
					1.0,
					par.reborrow(),
				);
				assert!(result == expected);
				let mut sequential = Mat::<f64>::zeros(130, 90);
				matmul_with_conj(
					sequential.as_mut(),
					Accum::Replace,
					lhs.as_ref(),
					Conj::No,
					rhs.as_ref(),
					Conj::No,
					1.0,
					Par::Seq,
				);
				// Scaled by the product itself, so the bound states a relative error: a
				// near-zero entry is compared against the scale of the whole matrix rather
				// than against a floor that would admit a much larger relative error. An
				// all-zero reference has no scale to be relative to; it is outside this test,
				// and the assert below rejects it before any comparison.
				let bound_of = |m: MatRef<'_, f64>| {
					let scale = (0..90)
						.flat_map(|j| (0..130).map(move |i| (i, j)))
						.fold(0.0f64, |scale, (i, j)| {
							scale.max(m[(i, j)].abs())
						});
					assert!(
						scale > 0.0,
						"a reference of zeros is outside this test"
					);
					1e-12 * scale
				};
				let bound = bound_of(sequential.as_ref());
				for j in 0..90 {
					for i in 0..130 {
						let diff = (result[(i, j)] - sequential[(i, j)]).abs();
						::core::assert!(
							diff <= bound,
							"{i}, {j}: {diff} against {bound}"
						);
					}
				}
				// The same product shrunk by 1e-20, where the largest entry is 1.01e-18:
				// an all-zero result must exceed the bound, which it cannot do under a
				// `max(1, ...)` floor (that bound is 1e-12 whatever the entries are).
				let tiny = Mat::<f64>::from_fn(130, 90, |i, j| {
					1e-20 * sequential[(i, j)]
				});
				let tiny_bound = bound_of(tiny.as_ref());
				let zeros = (0..90)
					.flat_map(|j| (0..130).map(move |i| (i, j)))
					.fold(0.0f64, |d, (i, j)| d.max(tiny[(i, j)].abs()));
				::core::assert!(
					zeros > tiny_bound,
					"{zeros} against {tiny_bound}: the bound admits an all-zero product"
				);
			}
			{
				let from = |x: f64| <fx128 as ComplexFieldExt>::from_f64(x);
				let lhs = Mat::<fx128>::from_fn(9, 6, |i, j| {
					from((i + 2 * j) as f64)
				});
				let rhs = Mat::<fx128>::from_fn(6, 11, |i, j| {
					from((3 * i + j) as f64)
				});
				let mut expected = Mat::<fx128>::zeros(9, 11);
				matmul_with_conj(
					expected.as_mut(),
					Accum::Replace,
					lhs.as_ref(),
					Conj::No,
					rhs.as_ref(),
					Conj::No,
					from(1.0),
					par.reborrow(),
				);
				let mut data =
					alloc::vec![MaybeUninit::<fx128>::uninit(); 9 * 11];
				let dst =
					MatUninitMut::from_column_major_slice_mut(&mut data, 9, 11);
				let result = matmul_with_conj_uninit(
					dst,
					lhs.as_ref(),
					Conj::No,
					rhs.as_ref(),
					Conj::No,
					from(1.0),
					par.reborrow(),
				);
				assert!(result == expected);
			}
		});
	}

	/// A batched destination: one buffer holding `batch` matrices at a batch stride, each filled
	/// through its own strided view.
	#[test]
	fn test_matmul_with_conj_uninit_batched() {
		let (batch, m, k, n) = (3, 5, 4, 6);
		let batch_stride = m * n + 2;
		let mut data =
			alloc::vec![MaybeUninit::new(f64::NAN); batch * batch_stride];
		for b in 0..batch {
			let lhs = Mat::<f64>::from_fn(m, k, |i, j| (i + j + b) as f64);
			let rhs =
				Mat::<f64>::from_fn(k, n, |i, j| (i * j + b) as f64 - 2.0);
			let mut expected = Mat::<f64>::zeros(m, n);
			matmul_with_conj(
				expected.as_mut(),
				Accum::Replace,
				lhs.as_ref(),
				Conj::No,
				rhs.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			// row major inside each batch slot
			let dst = unsafe {
				MatUninitMut::<f64>::from_raw_parts_mut(
					data.as_mut_ptr().add(b * batch_stride),
					m,
					n,
					n as isize,
					1,
				)
			};
			let result = matmul_with_conj_uninit(
				dst,
				lhs.as_ref(),
				Conj::No,
				rhs.as_ref(),
				Conj::No,
				1.0,
				Par::Seq,
			);
			assert!(result == expected);
		}
		for b in 0..batch {
			for p in m * n..batch_stride {
				assert!(
					unsafe { data[b * batch_stride + p].assume_init() }
						.is_nan()
				);
			}
		}
	}

	fn matmul_with_conj_fallback<T: Copy + ComplexField>(
		acc: MatMut<'_, T>,
		a: MatRef<'_, T>,
		conj_a: Conj,
		b: MatRef<'_, T>,
		conj_b: Conj,
		beta: Accum,
		alpha: T,
	) {
		let m = acc.nrows();
		let n = acc.ncols();
		let k = a.ncols();
		let job = |idx: usize| {
			let i = idx % m;
			let j = idx / m;
			let acc = acc.rb().submatrix(i, j, 1, 1);
			let mut acc = unsafe { acc.const_cast() };
			let mut local_acc = zero::<T>();
			for depth in 0..k {
				let a = &a[(i, depth)];
				let b = &b[(depth, j)];
				local_acc += match conj_a {
					Conj::Yes => a.conj(),
					Conj::No => a.copy(),
				} * match conj_b {
					Conj::Yes => b.conj(),
					Conj::No => b.copy(),
				};
			}
			match beta {
				Accum::Add => acc[(0, 0)] += local_acc * alpha,
				Accum::Replace => acc[(0, 0)] = local_acc * alpha,
			}
		};
		for i in 0..m * n {
			job(i);
		}
	}
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	fn test_matmul_impl(
		reverse_acc_cols: bool,
		reverse_acc_rows: bool,
		acc_colmajor: bool,
		m: usize,
		n: usize,
		conj_a: Conj,
		conj_b: Conj,
		mut par: Par,
		beta: Accum,
		alpha: c32,
		acc_init: MatMut<c32>,
		a: MatRef<c32>,
		b: MatRef<c32>,
	) {
		let acc = if acc_colmajor {
			acc_init
		} else {
			acc_init.transpose_mut()
		};
		let mut acc = if acc_colmajor {
			acc
		} else {
			acc.transpose_mut()
		};
		if reverse_acc_rows {
			acc = acc.reverse_rows_mut();
		}
		if reverse_acc_cols {
			acc = acc.reverse_cols_mut();
		}
		let mut target = acc.rb().to_owned();
		matmul_with_conj_fallback(
			target.as_mut(),
			a,
			conj_a,
			b,
			conj_b,
			beta,
			alpha,
		);
		let target = target.rb();
		{
			let mut acc = acc.cloned();
			let a = a.cloned();
			{
				with_dim!(M, a.nrows());
				with_dim!(N, b.ncols());
				with_dim!(K, a.ncols());
				let mut acc = acc.rb_mut().as_shape_mut(M, N);
				let a = a.as_shape(M, K);
				let b = b.as_shape(K, N);
				matmul_vertical::matmul_simd(
					acc.rb_mut().try_as_col_major_mut().unwrap(),
					beta,
					a.try_as_col_major().unwrap(),
					conj_a,
					b,
					conj_b,
					&alpha,
					par.reborrow(),
				);
			}
			for j in 0..n {
				for i in 0..m {
					let acc = acc[(i, j)];
					let target = target[(i, j)];
					assert!((acc.re - target.re).abs() < 1e-3);
					assert!((acc.im - target.im).abs() < 1e-3);
				}
			}
		}
		{
			let mut acc = acc.cloned();
			let a = a.transpose().cloned();
			let a = a.transpose();
			let b = b.cloned();
			{
				with_dim!(M, a.nrows());
				with_dim!(N, b.ncols());
				with_dim!(K, a.ncols());
				let mut acc = acc.rb_mut().as_shape_mut(M, N);
				let a = a.as_shape(M, K);
				let b = b.as_shape(K, N);
				matmul_horizontal::matmul_simd(
					acc.rb_mut(),
					beta,
					a.try_as_row_major().unwrap(),
					conj_a,
					b.try_as_col_major().unwrap(),
					conj_b,
					&alpha,
					par.reborrow(),
				);
			}
			for j in 0..n {
				for i in 0..m {
					let acc = acc[(i, j)];
					let target = target[(i, j)];
					assert!((acc.re - target.re).abs() < 1e-3);
					assert!((acc.im - target.im).abs() < 1e-3);
				}
			}
		}
		matmul_with_conj(acc.rb_mut(), beta, a, conj_a, b, conj_b, alpha, par);
		for j in 0..n {
			for i in 0..m {
				let acc = acc[(i, j)];
				let target = target[(i, j)];
				assert!((acc.re - target.re).abs() < 1e-3);
				assert!((acc.im - target.im).abs() < 1e-3);
			}
		}
	}
	fn generate_structured_matrix(
		is_dst: bool,
		nrows: usize,
		ncols: usize,
		structure: BlockStructure,
	) -> Mat<f64> {
		let rng = &mut StdRng::seed_from_u64(0);
		let mut mat = CwiseMatDistribution {
			nrows,
			ncols,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		if !is_dst {
			let kind = structure.diag_kind();
			if structure.is_lower() {
				for j in 0..ncols {
					for i in 0..j {
						mat[(i, j)] = 0.0;
					}
				}
			} else if structure.is_upper() {
				for j in 0..ncols {
					for i in j + 1..nrows {
						mat[(i, j)] = 0.0;
					}
				}
			}
			match kind {
				triangular::DiagonalKind::Zero => {
					for i in 0..nrows {
						mat[(i, i)] = 0.0;
					}
				},
				triangular::DiagonalKind::Unit => {
					for i in 0..nrows {
						mat[(i, i)] = 1.0;
					}
				},
				triangular::DiagonalKind::Generic => {},
			}
		}
		mat
	}
	fn run_test_problem(
		m: usize,
		n: usize,
		k: usize,
		dst_structure: BlockStructure,
		lhs_structure: BlockStructure,
		rhs_structure: BlockStructure,
	) {
		let mut dst = generate_structured_matrix(true, m, n, dst_structure);
		let mut dst_target = dst.as_ref().to_owned();
		let dst_orig = dst.as_ref().to_owned();
		let lhs = generate_structured_matrix(false, m, k, lhs_structure);
		let rhs = generate_structured_matrix(false, k, n, rhs_structure);
		let mut run = |mut par: Par| {
			triangular::matmul_with_conj(
				dst.as_mut(),
				dst_structure,
				Accum::Replace,
				lhs.as_ref(),
				lhs_structure,
				Conj::No,
				rhs.as_ref(),
				rhs_structure,
				Conj::No,
				2.5,
				par.reborrow(),
			);
			matmul_with_conj(
				dst_target.as_mut(),
				Accum::Replace,
				lhs.as_ref(),
				Conj::No,
				rhs.as_ref(),
				Conj::No,
				2.5,
				par,
			);
			if dst_structure.is_dense() {
				for j in 0..n {
					for i in 0..m {
						assert!(
							(dst[(i, j)] - dst_target[(i, j)]).abs() < 1e-10
						);
					}
				}
			} else if dst_structure.is_lower() {
				for j in 0..n {
					if matches!(
						dst_structure.diag_kind(),
						DiagonalKind::Generic
					) {
						for i in 0..j {
							assert!(
								(dst[(i, j)] - dst_orig[(i, j)]).abs() < 1e-10
							);
						}
						for i in j..n {
							assert!(
								(dst[(i, j)] - dst_target[(i, j)]).abs()
									< 1e-10
							);
						}
					} else {
						for i in 0..=j {
							assert!(
								(dst[(i, j)] - dst_orig[(i, j)]).abs() < 1e-10
							);
						}
						for i in j + 1..n {
							assert!(
								(dst[(i, j)] - dst_target[(i, j)]).abs()
									< 1e-10
							);
						}
					}
				}
			} else {
				for j in 0..n {
					if matches!(
						dst_structure.diag_kind(),
						DiagonalKind::Generic
					) {
						for i in 0..=j {
							assert!(
								(dst[(i, j)] - dst_target[(i, j)]).abs()
									< 1e-10
							);
						}
						for i in j + 1..n {
							assert!(
								(dst[(i, j)] - dst_orig[(i, j)]).abs() < 1e-10
							);
						}
					} else {
						for i in 0..j {
							assert!(
								(dst[(i, j)] - dst_target[(i, j)]).abs()
									< 1e-10
							);
						}
						for i in j..n {
							assert!(
								(dst[(i, j)] - dst_orig[(i, j)]).abs() < 1e-10
							);
						}
					}
				}
			}
		};
		run(Par::Seq);
		crate::team::with_team(8, run);
	}
	#[test]
	fn test_triangular() {
		use BlockStructure::*;
		let structures = [
			Rectangular,
			TriangularLower,
			TriangularUpper,
			StrictTriangularLower,
			StrictTriangularUpper,
			UnitTriangularLower,
			UnitTriangularUpper,
		];
		for dst in structures {
			for lhs in structures {
				for rhs in structures {
					#[cfg(not(miri))]
					let big = 100;
					#[cfg(miri)]
					let big = 31;
					for _ in 0..3 {
						let m = rand::random::<u32>() as usize % big;
						let mut n = rand::random::<u32>() as usize % big;
						let mut k = rand::random::<u32>() as usize % big;
						match (
							!dst.is_dense(),
							!lhs.is_dense(),
							!rhs.is_dense(),
						) {
							(true, true, _)
							| (true, _, true)
							| (_, true, true) => {
								n = m;
								k = m;
							},
							_ => {},
						}
						if !dst.is_dense() {
							n = m;
						}
						if !lhs.is_dense() {
							k = m;
						}
						if !rhs.is_dense() {
							k = n;
						}
						run_test_problem(m, n, k, dst, lhs, rhs);
					}
				}
			}
		}
	}

	/// Regression test for colmat-rs#438: tall products with tiny `k, n` that previously fell
	/// inside the volume-only `nano_gemm` gate (`m * n * k <= 16^3`) now dispatch to the
	/// contiguous-column small-kernel path, while near-cubic / small-QR / wide / deep shapes
	/// stay on `nano_gemm` and large / non-allow_nano products stay on the general kernel.
	#[test]
	fn tall_tiny_gate_preserves_split_complex() {
		assert_eq!(
			select_native_matmul_route(128, 2, 2, size_of::<c64>(), true, true, true, true),
			NativeMatmulRoute::GeneralGemm,
		);
	}

	/// Regression test for colmat-rs#438: with an AVX-512 general kernel, tall products that ran on
	/// it before the tall-tiny routes must not move to a slower small kernel.
	#[test]
	fn tall_tiny_avx512_routes_keep_the_faster_kernel() {
		use NativeMatmulRoute::*;
		for tall_tiny in [TallTinySmallKernel, TallTinyTiledKernel] {
			// (m, n, k, route for real types, route for complex types)
			for (m, n, k, real, complex) in [
				(128, 2, 2, TallTinySmallKernel, TallTinySmallKernel),
				(4096, 2, 2, TallTinySmallKernel, TallTinySmallKernel),
				(30000, 2, 2, TallTinySmallKernel, TallTinySmallKernel),
				(682, 3, 2, TallTinySmallKernel, TallTinySmallKernel),
				(683, 3, 2, TallTinySmallKernel, GeneralGemm),
				(682, 2, 3, TallTinySmallKernel, TallTinySmallKernel),
				(683, 2, 3, TallTinySmallKernel, GeneralGemm),
				(455, 3, 3, TallTinySmallKernel, TallTinySmallKernel),
				(456, 3, 3, TallTinySmallKernel, GeneralGemm),
				(256, 4, 4, TallTinySmallKernel, TallTinySmallKernel),
				(257, 4, 4, TallTinySmallKernel, GeneralGemm),
				(4096, 4, 4, TallTinySmallKernel, GeneralGemm),
			] {
				for (is_real, expected) in [(true, real), (false, complex)] {
					assert_eq!(
						adjust_tall_tiny_route_for_avx512(
							tall_tiny, m, n, k, is_real,
						),
						expected,
						"shape=({m},{n},{k}) is_real={is_real}"
					);
				}
			}
		}
		for route in [NanoGemm, GeneralGemm] {
			for is_real in [true, false] {
				assert_eq!(
					adjust_tall_tiny_route_for_avx512(
						route, 1024, 2, 2, is_real,
					),
					route
				);
			}
		}
	}

	#[test]
	fn tall_tiny_gate_routes_affected_shapes_to_small_kernel_and_keeps_cubic_on_nano()
	{
		assert_eq!(NANO_GEMM_THRESHOLD, 16 * 16 * 16);
		// Exact gate boundaries across all four native element sizes.
		for (elem_size, min_rows) in [
			(core::mem::size_of::<f32>(), 64usize),
			(core::mem::size_of::<f64>(), 32),
			(core::mem::size_of::<c32>(), 32),
			(core::mem::size_of::<c64>(), 16),
		] {
			// One row below the byte-height floor stays on `nano_gemm`.
			assert_eq!(
				select_native_matmul_route(
					min_rows - 1,
					2,
					2,
					elem_size,
					true,
					false,
					true,
					true,
				),
				NativeMatmulRoute::NanoGemm
			);
			// At and above the floor with `k, n in 2..=4` takes the tall-tiny kernel,
			// selecting `TallTinySmallKernel` when `m * (k + n) * elem_size <= TALL_TINY_FUSED_MAX_BYTES`
			// and `TallTinyTiledKernel` above it (including the exact old 16^3 cutoff
			// boundaries `m = 1024/1025` for `k = n = 2` and `m = 682/683` for `k = 2, n = 3`).
			for k in 2..=TALL_TINY_MAX_K {
				for n in 2..=TALL_TINY_MAX_N {
					for m in [min_rows, 682, 683, 1024, 1025] {
						let expected_route = if m * (k + n) * elem_size
							<= TALL_TINY_FUSED_MAX_BYTES
						{
							NativeMatmulRoute::TallTinySmallKernel
						} else {
							NativeMatmulRoute::TallTinyTiledKernel
						};
						assert_eq!(
							select_native_matmul_route(
								m, n, k, elem_size, true, false, true, true,
							),
							expected_route,
							"elem_size={elem_size} shape=({m},{n},{k})"
						);
					}
				}
			}
			// Wider `k` or `n` (`> 4`) keeps the existing volume gate, including
			// the shapes just below and above the old `16^3` boundary.
			assert_eq!(
				select_native_matmul_route(
					128, 5, 2, elem_size, true, false, true, true,
				),
				NativeMatmulRoute::NanoGemm
			);
			assert_eq!(
				select_native_matmul_route(
					128, 2, 5, elem_size, true, false, true, true,
				),
				NativeMatmulRoute::NanoGemm
			);
			for (m, n, k, expected) in [
				// m * 5 * 2 <= 4096 < (m + 1) * 5 * 2
				(409, 5, 2, NativeMatmulRoute::NanoGemm),
				(410, 5, 2, NativeMatmulRoute::GeneralGemm),
				(409, 2, 5, NativeMatmulRoute::NanoGemm),
				(410, 2, 5, NativeMatmulRoute::GeneralGemm),
				// m * 5 * 3 <= 4096 < (m + 1) * 5 * 3
				(273, 5, 3, NativeMatmulRoute::NanoGemm),
				(274, 5, 3, NativeMatmulRoute::GeneralGemm),
				// m * 5 * 5 <= 4096 < (m + 1) * 5 * 5
				(163, 5, 5, NativeMatmulRoute::NanoGemm),
				(164, 5, 5, NativeMatmulRoute::GeneralGemm),
			] {
				assert_eq!(
					select_native_matmul_route(
						m, n, k, elem_size, true, false, true, true,
					),
					expected,
					"elem_size={elem_size} shape=({m},{n},{k})"
				);
			}
			// `allow_nano == false` always keeps the general kernel (triangular leaves).
			assert_eq!(
				select_native_matmul_route(
					1024, 2, 2, elem_size, false, false, true, true,
				),
				NativeMatmulRoute::GeneralGemm
			);
			// Non-contiguous columns keep `nano_gemm` / `GeneralGemm` across both 16^3 boundaries.
			assert_eq!(
				select_native_matmul_route(
					1024, 2, 2, elem_size, true, false, false, true,
				),
				NativeMatmulRoute::NanoGemm
			);
			assert_eq!(
				select_native_matmul_route(
					1025, 2, 2, elem_size, true, false, false, true,
				),
				NativeMatmulRoute::GeneralGemm
			);
			assert_eq!(
				select_native_matmul_route(
					682, 3, 2, elem_size, true, false, false, true,
				),
				NativeMatmulRoute::NanoGemm
			);
			assert_eq!(
				select_native_matmul_route(
					683, 3, 2, elem_size, true, false, false, true,
				),
				NativeMatmulRoute::GeneralGemm
			);
			// Parallel dispatch (`is_seq == false`) defers to `GeneralGemm` (`gemm_team`).
			assert_eq!(
				select_native_matmul_route(
					1025, 2, 2, elem_size, true, false, true, false,
				),
				NativeMatmulRoute::GeneralGemm
			);
			// Well-behaved small cubic / small-QR / wide / deep shapes stay on `nano_gemm`.
			for (m, n, k) in [
				(4, 4, 4),
				(8, 8, 8),
				(12, 12, 12),
				(16, 16, 16),
				(4, 28, 28),
				(28, 28, 4),
				(2, 1024, 2),
				(2, 2, 1024),
			] {
				assert_eq!(
					select_native_matmul_route(
						m, n, k, elem_size, true, false, true, true,
					),
					NativeMatmulRoute::NanoGemm,
					"elem_size={elem_size} shape=({m},{n},{k})"
				);
			}
		}

		// End-to-end dispatch check through the public `matmul` entry point for all four
		// native scalar types.
		#[cfg(feature = "std")]
		{
			fn take_route() -> Option<NativeMatmulRoute> {
				LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take())
			}
			macro_rules! check_dispatch {
				($ty:ty, $one:expr, $min_rows:expr) => {{
					let run = |m: usize, n: usize, k: usize, row_major: bool| {
						let a = Mat::<$ty>::from_fn(m, k, |_, _| $one);
						let b = Mat::<$ty>::from_fn(k, n, |_, _| $one);
						let _ = take_route();
						let (rows, cols) = if row_major { (n, m) } else { (m, n) };
						let mut d = Mat::<$ty>::zeros(rows, cols);
						let dst = if row_major {
							d.as_mut().transpose_mut()
						} else {
							d.as_mut()
						};
						matmul(dst, Accum::Replace, a.as_ref(), b.as_ref(), $one, Par::Seq);
						let expected = <$ty as ComplexFieldExt>::from_f64(k as f64);
						for j in 0..cols {
							for i in 0..rows {
								assert_eq!(
									d[(i, j)], expected,
									"shape=({m},{n},{k}) row_major={row_major} storage entry=({i},{j})"
								);
							}
						}
						take_route()
					};
					// Affected tall-tiny shapes (previously `NanoGemm` for `m*n*k <= 4096`
					// and `GeneralGemm` above it) now take `TallTinySmallKernel` within
					// `TALL_TINY_FUSED_MAX_BYTES` and `TallTinyTiledKernel` above it.
					for (m, n, k) in [
						($min_rows, 2, 2),
						(128, 2, 2),
						(256, 2, 3),
						(682, 3, 2),
						(683, 3, 2),
						(1024, 2, 2),
						(1025, 2, 2),
						(455, 3, 3),
						(256, 4, 4),
						(4096, 2, 2),
						(4096, 3, 2),
					] {
						let expected_tall_tiny =
							if m * (k + n) * core::mem::size_of::<$ty>()
								<= TALL_TINY_FUSED_MAX_BYTES
							{
								NativeMatmulRoute::TallTinySmallKernel
							} else {
								NativeMatmulRoute::TallTinyTiledKernel
							};
						assert_eq!(
							run(m, n, k, false),
							Some(if split_complex::enabled::<$ty>() {
								NativeMatmulRoute::GeneralGemm
							} else {
								adjust_tall_tiny_route_for_host(
									expected_tall_tiny,
									m,
									n,
									k,
									<$ty as ComplexField>::IS_REAL,
								)
							}),
							"shape=({m},{n},{k})"
						);
					}
					let expected_small = if split_complex::enabled::<$ty>() {
						NativeMatmulRoute::GeneralGemm
					} else {
						NativeMatmulRoute::NanoGemm
					};
					// Shapes below the byte-height floor, near-cubic, small-QR, wide/deep,
					// and non-contiguous tall-tiny keep their existing route.
					for (m, n, k, row_major) in [
						($min_rows - 1, 2, 2, false),
						(4, 4, 4, false),
						(8, 8, 8, false),
						(16, 16, 16, false),
						(4, 28, 28, false),
						(2, 1024, 2, false),
						(2, 2, 1024, false),
						(128, 2, 2, true),
					] {
						assert_eq!(
							run(m, n, k, row_major),
							Some(expected_small),
							"shape=({m},{n},{k}) row_major={row_major}"
						);
					}
					// Unaffected contiguous shapes keep the old volume gate at
					// both sides of `16^3`.
					for (m, n, k, expected) in [
						(409, 5, 2, expected_small),
						(410, 5, 2, NativeMatmulRoute::GeneralGemm),
						(409, 2, 5, expected_small),
						(410, 2, 5, NativeMatmulRoute::GeneralGemm),
						(273, 5, 3, expected_small),
						(274, 5, 3, NativeMatmulRoute::GeneralGemm),
						(163, 5, 5, expected_small),
						(164, 5, 5, NativeMatmulRoute::GeneralGemm),
					] {
						assert_eq!(
							run(m, n, k, false),
							Some(expected),
							"shape=({m},{n},{k})"
						);
					}
					assert_eq!(
						run(32, 32, 32, false),
						Some(NativeMatmulRoute::GeneralGemm),
					);
				}};
			}
			check_dispatch!(f64, 1.0_f64, 32);
			check_dispatch!(f32, 1.0_f32, 64);
			check_dispatch!(c64, c64::new(1.0, 0.0), 16);
			check_dispatch!(c32, c32::new(1.0, 0.0), 32);
		}
	}

	#[cfg(all(feature = "std", feature = "threadteam"))]
	#[test]
	fn tall_tiny_width_one_team_dispatches_to_small_kernel() {
		let a = Mat::from_fn(64, 2, |_, _| 2.0_f64);
		let b = Mat::from_fn(2, 2, |_, _| 3.0_f64);
		let mut dst = Mat::zeros(64, 2);
		crate::team::with_team(2, |par| {
			assert!(matches!(par, Par::Team(_)));
			assert!(crate::utils::cost::par_width::<f64>(
				&par, 64 * 2 * 2, crate::utils::cost::rate::gemm_mac(), 1,
			) <= 1);
			LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take());
			matmul(dst.as_mut(), Accum::Replace, a.as_ref(), b.as_ref(), 1.0, par);
			assert_eq!(
				LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take()),
				Some(NativeMatmulRoute::TallTinySmallKernel),
			);
		});
		assert_eq!(dst, Mat::from_fn(64, 2, |_, _| 12.0));
	}

	#[test]
	fn tall_tiny_scales_after_dot_product() {
		let lhs = Mat::from_fn(32, 2, |_, _| f64::MIN_POSITIVE);
		let rhs =
			Mat::from_fn(2, 2, |_, _| f64::from_bits(0x7fd0_0000_0000_0000));
		let mut dst = Mat::zeros(32, 2);
		matmul(
			dst.as_mut(),
			Accum::Replace,
			lhs.as_ref(),
			rhs.as_ref(),
			4.0,
			Par::Seq,
		);
		#[cfg(feature = "std")]
		assert_eq!(
			LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take()),
			Some(NativeMatmulRoute::TallTinySmallKernel),
		);
		assert_eq!(dst, Mat::from_fn(32, 2, |_, _| 8.0));

		// Also cover large finite RHS with small LHS where pre-scaling RHS by `alpha`
		// would overflow to `+inf` before contracting.
		let lhs_small = Mat::from_fn(32, 2, |_, _| 0.125_f64);
		let rhs_large = Mat::from_fn(2, 2, |_, _| f64::MAX / 2.0);
		let mut dst_large = Mat::zeros(32, 2);
		matmul(
			dst_large.as_mut(),
			Accum::Replace,
			lhs_small.as_ref(),
			rhs_large.as_ref(),
			4.0,
			Par::Seq,
		);
		#[cfg(feature = "std")]
		assert_eq!(
			LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take()),
			Some(NativeMatmulRoute::TallTinySmallKernel),
		);
		assert_eq!(dst_large, Mat::from_fn(32, 2, |_, _| f64::MAX / 2.0));
	}

	/// Numerical contract of the tall-tiny small-kernel path across all four native scalar
	/// types, all supported `(k, n)` pairs in `2..=4 x 2..=4`, non-SIMD-aligned heights,
	/// `Accum::Replace` (with `NaN`-poisoned destination) and `Accum::Add`, conjugation,
	/// and row-major `rhs` (colmat-rs#438).
	#[test]
	fn tall_tiny_small_kernel_matches_fallback_across_dtypes_and_conj() {
		macro_rules! check_dtype {
			($ty:ty, $tol:expr, $make:expr, $nan:expr, $alphas:expr) => {{
				for m in [65usize, 131] {
					for k in 2..=TALL_TINY_MAX_K {
						for n in 2..=TALL_TINY_MAX_N {
							let a = Mat::<$ty>::from_fn(m, k, |i, p| {
								$make(
									((i * 5 + p * 7) % 13) as f64 * 0.25 - 1.5,
									((i * 3 + p * 11) % 9) as f64 * 0.25 - 1.0,
								)
							});
							let b_col = Mat::<$ty>::from_fn(k, n, |p, j| {
								$make(
									((p * 7 + j * 3) % 11) as f64 * 0.25 - 1.25,
									((p * 5 + j * 13) % 7) as f64 * 0.25 - 0.75,
								)
							});
							let b_row_backing = b_col.transpose().to_owned();
							let b_row = b_row_backing.transpose();
							let init = Mat::<$ty>::from_fn(m, n, |i, j| {
								$make(
									((i + 3 * j) % 17) as f64 * 0.125 - 1.0,
									((2 * i + j) % 11) as f64 * 0.125 - 0.5,
								)
							});
							for b in [b_col.as_ref(), b_row] {
								for conj_lhs in [Conj::No, Conj::Yes] {
									for conj_rhs in [Conj::No, Conj::Yes] {
										for beta in [Accum::Replace, Accum::Add]
										{
											for alpha in $alphas {
												let mut got = match beta {
													Accum::Replace => {
														Mat::<$ty>::from_fn(
															m,
															n,
															|_, _| $nan,
														)
													},
													Accum::Add => init.clone(),
												};
												let mut expected = init.clone();
												matmul_with_conj_fallback(
													expected.as_mut(),
													a.as_ref(),
													conj_lhs,
													b,
													conj_rhs,
													beta,
													alpha,
												);
												matmul_with_conj(
													got.as_mut(),
													beta,
													a.as_ref(),
													conj_lhs,
													b,
													conj_rhs,
													alpha,
													Par::Seq,
												);
												for j in 0..n {
													for i in 0..m {
														let diff = (got[(i, j)]
															- expected[(i, j)])
															.abs();
														assert!(
															diff <= $tol,
															"m={m} n={n} k={k} beta={beta:?} conj=({conj_lhs:?},{conj_rhs:?}) at ({i},{j}): diff={diff}"
														);
													}
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}};
		}
		check_dtype!(
			f64,
			1e-12_f64,
			|re: f64, _im: f64| re,
			f64::NAN,
			[0.0_f64, 1.0, -2.25]
		);
		check_dtype!(
			f32,
			1e-5_f32,
			|re: f64, _im: f64| re as f32,
			f32::NAN,
			[0.0_f32, 1.0, -2.25]
		);
		check_dtype!(
			c64,
			1e-12_f64,
			|re: f64, im: f64| c64::new(re, im),
			c64::new(f64::NAN, f64::NAN),
			[c64::new(0.0, 0.0), c64::new(1.0, 0.0), c64::new(1.5, -0.75)]
		);
		check_dtype!(
			c32,
			1e-4_f32,
			|re: f64, im: f64| c32::new(re as f32, im as f32),
			c32::new(f32::NAN, f32::NAN),
			[c32::new(0.0, 0.0), c32::new(1.0, 0.0), c32::new(1.5, -0.75)]
		);
	}

	/// Calls the tiled tall-tiny kernel directly: on AVX-512 hosts the public route never picks it.
	fn call_tall_tiny_tiled<T: ComplexField>(
		dst: MatMut<'_, T>,
		beta: Accum,
		lhs: MatRef<'_, T>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T>,
		conj_rhs: Conj,
		alpha: T,
	) {
		with_dim!(M, dst.nrows());
		with_dim!(N, dst.ncols());
		with_dim!(K, lhs.ncols());
		tall_tiny::matmul_tiled(
			dst.as_shape_mut(M, N).try_as_col_major_mut().unwrap(),
			beta,
			lhs.as_shape(M, K).try_as_col_major().unwrap(),
			conj_lhs,
			rhs.as_shape(K, N),
			conj_rhs,
			&alpha,
		);
	}

	/// Regression test for colmat-rs#438: the `c64`/`c32` shapes that AVX-512 hosts send back from a
	/// tall-tiny kernel (old route) to the general kernel (new route) change by at most `1.9 eps`,
	/// relative to the modulus of the old entry.
	///
	/// The limit is the one recorded for #438 and holds for the fixed inputs below; it is not a
	/// worst-case bound (other random inputs of the same shapes reached 1.98 eps).
	///
	/// Both kernels are called directly, so the comparison also runs on AVX2 hosts, where the general
	/// kernel is the AVX2 one. The public result is compared as well, whatever its route.
	#[test]
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	fn tall_tiny_rerouted_complex_products_stay_within_1_9_eps_of_old_route() {
		if crate::utils::x86_gemm_instr_probe().is_none() {
			return;
		}
		macro_rules! check {
			($ty:ty, $real:ty) => {{
				let mut state = 0x9e37_79b9_7f4a_7c15_u64;
				// Uniform in [0, 1), with a full mantissa so that the products round.
				let mut uniform = || {
					state ^= state << 13;
					state ^= state >> 7;
					state ^= state << 17;
					(state >> 11) as f64 / (1u64 << 53) as f64
				};
				// The phases stay within about 0.25 rad of the real axis: the terms of an entry
				// do not cancel, so its relative error is meaningful.
				let mut entry = || {
					<$ty>::new(
						(0.5 + uniform()) as $real,
						(0.25 * (uniform() - 0.5)) as $real,
					)
				};
				let elem_size = core::mem::size_of::<$ty>();
				let limit = 1.9 * <$real>::EPSILON as f64;
				let mut differing = 0usize;
				let mut seen = [false; 2];
				for (m, n, k) in [
					(683, 3, 2),
					(683, 2, 3),
					(456, 3, 3),
					(257, 4, 4),
					(1025, 4, 2),
					(1025, 2, 4),
					(1411, 3, 3),
					(2755, 3, 4),
					(4096, 4, 4),
					(4099, 4, 3),
				] {
					let old_route = select_native_matmul_route(
						m, n, k, elem_size, true, false, true, true,
					);
					assert_eq!(
						adjust_tall_tiny_route_for_avx512(
							old_route, m, n, k, false,
						),
						NativeMatmulRoute::GeneralGemm,
						"m={m} n={n} k={k}: not a rerouted shape"
					);
					let a = Mat::<$ty>::from_fn(m, k, |_, _| entry());
					let b = Mat::<$ty>::from_fn(k, n, |_, _| entry());
					for conj_lhs in [Conj::No, Conj::Yes] {
						for conj_rhs in [Conj::No, Conj::Yes] {
							let nan = <$ty>::new(<$real>::NAN, <$real>::NAN);
							let one = <$ty>::new(1.0, 0.0);
							let mut old = Mat::from_fn(m, n, |_, _| nan);
							let mut general = old.clone();
							let mut public = old.clone();
							match old_route {
								NativeMatmulRoute::TallTinySmallKernel => {
									seen[0] = true;
									with_dim!(M, m);
									with_dim!(N, n);
									with_dim!(K, k);
									tall_tiny::matmul(
										old.as_mut()
											.as_shape_mut(M, N)
											.try_as_col_major_mut()
											.unwrap(),
										Accum::Replace,
										a.as_ref()
											.as_shape(M, K)
											.try_as_col_major()
											.unwrap(),
										conj_lhs,
										b.as_ref().as_shape(K, N),
										conj_rhs,
										&one,
									);
								},
								NativeMatmulRoute::TallTinyTiledKernel => {
									seen[1] = true;
									call_tall_tiny_tiled(
										old.as_mut(),
										Accum::Replace,
										a.as_ref(),
										conj_lhs,
										b.as_ref(),
										conj_rhs,
										one,
									);
								},
								route => panic!("unexpected {route:?}"),
							}
							{
								with_dim!(M, m);
								with_dim!(N, n);
								with_dim!(K, k);
								LAST_NATIVE_MATMUL_ROUTE
									.with(|slot| slot.take());
								// `allow_nano == false` always runs the general kernel.
								matmul_imp(
									general
										.as_mut()
										.as_dyn_stride_mut()
										.as_shape_mut(M, N),
									Accum::Replace,
									a.as_ref().as_dyn_stride().as_shape(M, K),
									conj_lhs,
									b.as_ref().as_dyn_stride().as_shape(K, N),
									conj_rhs,
									&one,
									Par::Seq,
									false,
								);
								assert_eq!(
									LAST_NATIVE_MATMUL_ROUTE
										.with(|slot| slot.take()),
									Some(NativeMatmulRoute::GeneralGemm),
								);
							}
							matmul_with_conj(
								public.as_mut(),
								Accum::Replace,
								a.as_ref(),
								conj_lhs,
								b.as_ref(),
								conj_rhs,
								one,
								Par::Seq,
							);
							for (name, new) in
								[("general", &general), ("public", &public)]
							{
								for j in 0..n {
									for i in 0..m {
										let (x, y) = (new[(i, j)], old[(i, j)]);
										let diff = f64::hypot(
											x.re as f64 - y.re as f64,
											x.im as f64 - y.im as f64,
										);
										let rel = diff
											/ f64::hypot(
												y.re as f64,
												y.im as f64,
											);
										differing += usize::from(diff != 0.0);
										assert!(
											rel <= limit,
											"{name} vs {old_route:?} m={m} n={n} k={k} conj=({conj_lhs:?},{conj_rhs:?}) at ({i},{j}): {} eps",
											rel / <$real>::EPSILON as f64
										);
									}
								}
							}
						}
					}
				}
				// Both old kernels were compared, on inputs that tell the kernels apart.
				assert_eq!(seen, [true; 2]);
				assert!(differing > 0);
			}};
		}
		check!(c64, f64);
		check!(c32, f32);
	}

	/// Regression test for colmat-rs#438: pins the exact `TALL_TINY_FUSED_MAX_BYTES` (64 KiB)
	/// routing boundary between `TallTinySmallKernel` (single-pass fused multi-column SIMD) and
	/// `TallTinyTiledKernel` (L1-tiled single-destination-column SIMD), and verifies numerical
	/// agreement and post-accumulation `alpha` scaling on the tiled route across all four native
	/// scalar types and multi-tile non-SIMD-aligned row counts.
	#[test]
	fn tall_tiny_tiled_route_boundary_and_numerical_contract() {
		assert_eq!(TALL_TINY_FUSED_MAX_BYTES, 64 * 1024);
		let f64_size = core::mem::size_of::<f64>();
		// Exact `f64` fused-vs-tiled boundary for `(k, n) = (2, 2)` (`2048 * 4 * 8 == 64 KiB`)
		// and `(k, n) = (2, 3)` (`1638 * 5 * 8 == 65520 <= 64 KiB`, `1639 * 5 * 8 == 65560 > 64 KiB`).
		assert_eq!(
			select_native_matmul_route(
				2048, 2, 2, f64_size, true, false, true, true,
			),
			NativeMatmulRoute::TallTinySmallKernel,
		);
		assert_eq!(
			select_native_matmul_route(
				2049, 2, 2, f64_size, true, false, true, true,
			),
			NativeMatmulRoute::TallTinyTiledKernel,
		);
		assert_eq!(
			select_native_matmul_route(
				1638, 3, 2, f64_size, true, false, true, true,
			),
			NativeMatmulRoute::TallTinySmallKernel,
		);
		assert_eq!(
			select_native_matmul_route(
				1639, 3, 2, f64_size, true, false, true, true,
			),
			NativeMatmulRoute::TallTinyTiledKernel,
		);
		// Non-contiguous columns or `allow_nano == false` above the boundary still route to
		// `GeneralGemm`, never `TallTinyTiledKernel`.
		assert_eq!(
			select_native_matmul_route(
				4096, 3, 2, f64_size, true, false, false, true,
			),
			NativeMatmulRoute::GeneralGemm,
		);
		assert_eq!(
			select_native_matmul_route(
				4096, 3, 2, f64_size, false, false, true, true,
			),
			NativeMatmulRoute::GeneralGemm,
		);

		// Post-accumulation `alpha` scaling on the tiled route (m = 2053 > 2048 for f64 (2, 2)).
		let lhs_small = Mat::from_fn(2053, 2, |_, _| 0.125_f64);
		let rhs_large = Mat::from_fn(2, 2, |_, _| f64::MAX / 2.0);
		let mut dst_large = Mat::zeros(2053, 2);
		matmul(
			dst_large.as_mut(),
			Accum::Replace,
			lhs_small.as_ref(),
			rhs_large.as_ref(),
			4.0,
			Par::Seq,
		);
		#[cfg(feature = "std")]
		assert_eq!(
			LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take()),
			Some(adjust_tall_tiny_route_for_host(
				NativeMatmulRoute::TallTinyTiledKernel,
				2053,
				2,
				2,
				true,
			)),
		);
		assert_eq!(dst_large, Mat::from_fn(2053, 2, |_, _| f64::MAX / 2.0));
		let mut dst_tiled = Mat::from_fn(2053, 2, |_, _| f64::NAN);
		call_tall_tiny_tiled(
			dst_tiled.as_mut(),
			Accum::Replace,
			lhs_small.as_ref(),
			Conj::No,
			rhs_large.as_ref(),
			Conj::No,
			4.0,
		);
		assert_eq!(dst_tiled, Mat::from_fn(2053, 2, |_, _| f64::MAX / 2.0));

		// Padded column strides (`row_stride() == 1`, `col_stride() > m`) on `dst`/`lhs`
		// still take the tiled route and read/write the correct elements.
		let m_pad = 2053usize;
		let lhs_full = Mat::<f64>::from_fn(m_pad + 5, 5, |i, j| {
			((i * 7 + j * 13) % 17) as f64 * 0.25 - 1.5
		});
		let rhs_full = Mat::<f64>::from_fn(2, 4, |i, j| {
			((i * 5 + j * 11) % 13) as f64 * 0.25 - 1.0
		});
		let mut dst_full = Mat::<f64>::from_fn(m_pad + 7, 4, |_, _| f64::NAN);
		let mut dst_full_tiled = dst_full.clone();
		{
			let lhs_pad = lhs_full.as_ref().subrows(0, m_pad).subcols(0, 2);
			let rhs = rhs_full.as_ref().subcols(0, 2);
			let dst_pad =
				dst_full.as_mut().subrows_mut(0, m_pad).subcols_mut(0, 2);
			assert_eq!(lhs_pad.row_stride(), 1);
			assert!(lhs_pad.col_stride() > m_pad as isize);
			LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take());
			matmul(dst_pad, Accum::Replace, lhs_pad, rhs, 1.0, Par::Seq);
			#[cfg(feature = "std")]
			assert_eq!(
				LAST_NATIVE_MATMUL_ROUTE.with(|slot| slot.take()),
				Some(adjust_tall_tiny_route_for_host(
				NativeMatmulRoute::TallTinyTiledKernel,
				2053,
				2,
				2,
				true,
			)),
			);
		}
		{
			let dst_pad = dst_full_tiled
				.as_mut()
				.subrows_mut(0, m_pad)
				.subcols_mut(0, 2);
			assert!(dst_pad.col_stride() > m_pad as isize);
			call_tall_tiny_tiled(
				dst_pad,
				Accum::Replace,
				lhs_full.as_ref().subrows(0, m_pad).subcols(0, 2),
				Conj::No,
				rhs_full.as_ref().subcols(0, 2),
				Conj::No,
				1.0,
			);
		}
		let mut expected_pad = Mat::<f64>::zeros(m_pad, 2);
		let a_contig = Mat::<f64>::from_fn(m_pad, 2, |i, j| lhs_full[(i, j)]);
		let b_contig = Mat::<f64>::from_fn(2, 2, |i, j| rhs_full[(i, j)]);
		matmul(
			expected_pad.as_mut(),
			Accum::Replace,
			a_contig.as_ref(),
			b_contig.as_ref(),
			1.0,
			Par::Seq,
		);
		for dst_full in [&dst_full, &dst_full_tiled] {
			for j in 0..4 {
				for i in 0..m_pad + 7 {
					if i < m_pad && j < 2 {
						assert_eq!(dst_full[(i, j)], expected_pad[(i, j)]);
					} else {
						// The padding is not written.
						assert!(dst_full[(i, j)].is_nan());
					}
				}
			}
		}

		// Multi-tile numerical check across all four dtypes (each `m` exceeds both
		// `TALL_TINY_FUSED_MAX_BYTES` and at least one `tile_rows` strip, with non-aligned tail).
		macro_rules! check_tiled_dtype {
			($ty:ty, $m:expr, $tol:expr, $make:expr, $nan:expr, $alphas:expr) => {{
				let m: usize = $m;
				for k in 2..=TALL_TINY_MAX_K {
					let n = if k == 2 { 3 } else { k };
					let a = Mat::<$ty>::from_fn(m, k, |i, p| {
						$make(
							((i * 5 + p * 7) % 13) as f64 * 0.25 - 1.5,
							((i * 3 + p * 11) % 9) as f64 * 0.25 - 1.0,
						)
					});
					let b = Mat::<$ty>::from_fn(k, n, |p, j| {
						$make(
							((p * 7 + j * 3) % 11) as f64 * 0.25 - 1.25,
							((p * 5 + j * 13) % 7) as f64 * 0.25 - 0.75,
						)
					});
					let init = Mat::<$ty>::from_fn(m, n, |i, j| {
						$make(
							((i + 3 * j) % 17) as f64 * 0.125 - 1.0,
							((2 * i + j) % 11) as f64 * 0.125 - 0.5,
						)
					});
					for conj_lhs in [Conj::No, Conj::Yes] {
						for conj_rhs in [Conj::No, Conj::Yes] {
							for beta in [Accum::Replace, Accum::Add] {
								for alpha in $alphas {
									let mut got = match beta {
										Accum::Replace => {
											Mat::<$ty>::from_fn(m, n, |_, _| {
												$nan
											})
										},
										Accum::Add => init.clone(),
									};
									let mut expected = init.clone();
									matmul_with_conj_fallback(
										expected.as_mut(),
										a.as_ref(),
										conj_lhs,
										b.as_ref(),
										conj_rhs,
										beta,
										alpha,
									);
									#[cfg(feature = "std")]
									LAST_NATIVE_MATMUL_ROUTE
										.with(|slot| slot.take());
									matmul_with_conj(
										got.as_mut(),
										beta,
										a.as_ref(),
										conj_lhs,
										b.as_ref(),
										conj_rhs,
										alpha,
										Par::Seq,
									);
									#[cfg(feature = "std")]
									assert_eq!(
										LAST_NATIVE_MATMUL_ROUTE
											.with(|slot| slot.take()),
										Some(if split_complex::enabled::<$ty>() {
											NativeMatmulRoute::GeneralGemm
										} else {
											adjust_tall_tiny_route_for_host(
												NativeMatmulRoute::TallTinyTiledKernel,
												m,
												n,
												k,
												<$ty as ComplexField>::IS_REAL,
											)
										}),
										"m={m} n={n} k={k}"
									);
									// The public route may be another kernel on this host, so
									// the tiled kernel is also called directly.
									let mut tiled = match beta {
										Accum::Replace => {
											Mat::<$ty>::from_fn(m, n, |_, _| {
												$nan
											})
										},
										Accum::Add => init.clone(),
									};
									call_tall_tiny_tiled(
										tiled.as_mut(),
										beta,
										a.as_ref(),
										conj_lhs,
										b.as_ref(),
										conj_rhs,
										alpha,
									);
									for (name, out) in
										[("public", &got), ("tiled", &tiled)]
									{
										for j in 0..n {
											for i in 0..m {
												let diff = (out[(i, j)]
													- expected[(i, j)])
													.abs();
												assert!(
													diff <= $tol,
													"{name} m={m} n={n} k={k} beta={beta:?} conj=({conj_lhs:?},{conj_rhs:?}) at ({i},{j}): diff={diff}"
												);
											}
										}
									}
								}
							}
						}
					}
				}
			}};
		}
		check_tiled_dtype!(
			f64,
			2755,
			1e-12_f64,
			|re: f64, _im: f64| re,
			f64::NAN,
			[0.0_f64, 1.0, -2.25]
		);
		check_tiled_dtype!(
			f32,
			5507,
			1e-5_f32,
			|re: f64, _im: f64| re as f32,
			f32::NAN,
			[0.0_f32, 1.0, -2.25]
		);
		check_tiled_dtype!(
			c64,
			1411,
			1e-12_f64,
			|re: f64, im: f64| c64::new(re, im),
			c64::new(f64::NAN, f64::NAN),
			[c64::new(0.0, 0.0), c64::new(1.0, 0.0), c64::new(1.5, -0.75)]
		);
		check_tiled_dtype!(
			c32,
			2755,
			1e-4_f32,
			|re: f64, im: f64| c32::new(re as f32, im as f32),
			c32::new(f32::NAN, f32::NAN),
			[c32::new(0.0, 0.0), c32::new(1.0, 0.0), c32::new(1.5, -0.75)]
		);
	}
}

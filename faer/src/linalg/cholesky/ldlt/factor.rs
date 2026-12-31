use crate::assert;
use crate::internal_prelude::*;
use crate::linalg::matmul::internal::*;
use linalg::matmul::triangular::BlockStructure;
use pulp::Simd;
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[allow(clippy::neg_cmp_op_on_partial_ord)]
// a negated ordered comparison is the unordered-aware test the code wants; swapping it changes NaN behaviour
#[inline(always)]
fn simd_cholesky_row_batch<'N, T: ComplexField, S: Simd>(
	simd: T::SimdCtx<S>,
	A: MatMut<'_, T, Dim<'N>, Dim<'N>, ContiguousFwd>,
	D: RowMut<'_, T, Dim<'N>>,
	start: IdxInc<'N>,
	is_llt: bool,
	regularize: bool,
	eps: T::Real,
	delta: T::Real,
	signs: Option<&Array<'N, i8>>,
) -> Result<usize, usize> {
	let mut A = A;
	let mut D = D;
	let n = A.ncols();
	with_dim!(TAIL, *n - *start);
	let simd = SimdCtx::<T, S>::new_force_mask(simd, TAIL);
	let (idx_head, indices, idx_tail) = simd.indices();
	assert!(idx_head.is_none());
	let Some(idx_tail) = idx_tail else { panic!() };
	let mut count = 0usize;
	for j in n.indices() {
		with_dim!(LEFT, *j);
		let (A_0, Aj) = A.rb_mut().split_at_col_mut(j.into());
		let A_0 = A_0.as_col_shape(LEFT);
		let A10 = A_0.subrows(start, TAIL);
		let mut Aj = Aj.col_mut(0).subrows_mut(start, TAIL);
		{
			let D = D.rb().subcols(IdxInc::ZERO, LEFT);
			let mut Aj = Aj.rb_mut();
			let mut iter = indices.clone();
			let i0 = iter.next();
			let i1 = iter.next();
			let i2 = iter.next();
			match (i0, i1, i2) {
				(None, None, None) => {
					let mut Aij = simd.read(Aj.rb(), idx_tail);
					for k in LEFT.indices() {
						let Ak = A10.col(k);
						let D = D[k].real();
						let D = if is_llt { one() } else { D };
						let Ajk = simd.splat(A_0[(j, k)].conj().mul_real(-D));
						let Aik = simd.read(Ak, idx_tail);
						Aij = simd.mul_add(Ajk, Aik, Aij);
					}
					simd.write(Aj.rb_mut(), idx_tail, Aij);
				},
				(Some(i0), None, None) => {
					let mut A0j = simd.read(Aj.rb(), i0);
					let mut Aij = simd.read(Aj.rb(), idx_tail);
					for k in LEFT.indices() {
						let Ak = A10.col(k);
						let D = D[k].real();
						let D = if is_llt { one() } else { D };
						let Ajk = simd.splat(A_0[(j, k)].conj().mul_real(-D));
						let A0k = simd.read(Ak, i0);
						let Aik = simd.read(Ak, idx_tail);
						A0j = simd.mul_add(Ajk, A0k, A0j);
						Aij = simd.mul_add(Ajk, Aik, Aij);
					}
					simd.write(Aj.rb_mut(), i0, A0j);
					simd.write(Aj.rb_mut(), idx_tail, Aij);
				},
				(Some(i0), Some(i1), None) => {
					let mut A0j = simd.read(Aj.rb(), i0);
					let mut A1j = simd.read(Aj.rb(), i1);
					let mut Aij = simd.read(Aj.rb(), idx_tail);
					for k in LEFT.indices() {
						let Ak = A10.col(k);
						let D = D[k].real();
						let D = if is_llt { one() } else { D };
						let Ajk = simd.splat(A_0[(j, k)].conj().mul_real(-D));
						let A0k = simd.read(Ak, i0);
						let A1k = simd.read(Ak, i1);
						let Aik = simd.read(Ak, idx_tail);
						A0j = simd.mul_add(Ajk, A0k, A0j);
						A1j = simd.mul_add(Ajk, A1k, A1j);
						Aij = simd.mul_add(Ajk, Aik, Aij);
					}
					simd.write(Aj.rb_mut(), i0, A0j);
					simd.write(Aj.rb_mut(), i1, A1j);
					simd.write(Aj.rb_mut(), idx_tail, Aij);
				},
				(Some(i0), Some(i1), Some(i2)) => {
					let mut A0j = simd.read(Aj.rb(), i0);
					let mut A1j = simd.read(Aj.rb(), i1);
					let mut A2j = simd.read(Aj.rb(), i2);
					let mut Aij = simd.read(Aj.rb(), idx_tail);
					for k in LEFT.indices() {
						let Ak = A10.col(k);
						let D = D[k].real();
						let D = if is_llt { one() } else { D };
						let Ajk = simd.splat(A_0[(j, k)].conj().mul_real(-D));
						let A0k = simd.read(Ak, i0);
						let A1k = simd.read(Ak, i1);
						let A2k = simd.read(Ak, i2);
						let Aik = simd.read(Ak, idx_tail);
						A0j = simd.mul_add(Ajk, A0k, A0j);
						A1j = simd.mul_add(Ajk, A1k, A1j);
						A2j = simd.mul_add(Ajk, A2k, A2j);
						Aij = simd.mul_add(Ajk, Aik, Aij);
					}
					simd.write(Aj.rb_mut(), i0, A0j);
					simd.write(Aj.rb_mut(), i1, A1j);
					simd.write(Aj.rb_mut(), i2, A2j);
					simd.write(Aj.rb_mut(), idx_tail, Aij);
				},
				_ => {
					unreachable!();
				},
			}
		}
		let D = D.rb_mut().at_mut(j);
		let mut regularized = false;
		if *j >= *start {
			let j_row = TAIL.idx(*j - *start);
			let mut diag = Aj[j_row].real();
			if regularize {
				let sign = if is_llt {
					1
				} else {
					if let Some(signs) = signs { signs[j] } else { 0 }
				};
				let small_or_negative = diag <= eps;
				let minus_small_or_positive = diag >= -&eps;
				if sign == 1 && small_or_negative {
					diag = delta.copy();
					regularized = true;
					count += 1;
				} else if sign == -1i8 && minus_small_or_positive {
					diag = -&delta;
					count += 1;
				} else {
					if small_or_negative && minus_small_or_positive {
						if diag < zero() {
							diag = -&delta;
						} else {
							diag = delta.copy();
						}
						count += 1;
					}
				}
			}
			let diag = if is_llt {
				if !(diag > zero()) {
					*D = diag.to_cplx();
					return Err(*j);
				}
				diag.sqrt()
			} else {
				diag.copy()
			};
			*D = diag.to_cplx();
			if diag == zero() || !diag.is_finite() {
				return Err(*j);
			}
		}
		let diag = D.real();
		{
			let mut Aj = Aj.rb_mut();
			let inv = simd.splat_real(diag.recip());
			for i in indices.clone() {
				let mut Aij = simd.read(Aj.rb(), i);
				Aij = simd.mul_real(Aij, inv);
				simd.write(Aj.rb_mut(), i, Aij);
			}
			{
				let mut Aij = simd.read(Aj.rb(), idx_tail);
				Aij = simd.mul_real(Aij, inv);
				simd.write(Aj.rb_mut(), idx_tail, Aij);
			}
		}
		if is_llt && regularized {
			// The leaf stores the regularized pivot in `D` but the column
			// scaling above reads `A[j, j]`, which still holds the raw pivot.
			// A zero pivot would then stay zero (and a positive one would be
			// divided by `sqrt(delta)`), so write the factor's diagonal back
			// explicitly: `L L^H = A + E` with `E` nonzero at these pivots.
			let j_row = TAIL.idx(*j - *start);
			Aj[j_row] = diag.to_cplx();
		}
	}
	Ok(count)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[inline(always)]
fn simd_cholesky_matrix<T: ComplexField, S: Simd>(
	simd: T::SimdCtx<S>,
	A: MatMut<'_, T, usize, usize, ContiguousFwd>,
	D: RowMut<'_, T, usize>,
	is_llt: bool,
	regularize: bool,
	eps: T::Real,
	delta: T::Real,
	signs: Option<&[i8]>,
) -> Result<usize, usize> {
	let N = A.ncols();
	let block_size =
		4 * (core::mem::size_of::<T::SimdVec<S>>() / core::mem::size_of::<T>());
	let mut A = A;
	let mut D = D;
	let mut count = 0;
	let mut j = 0;
	while j < N {
		let block_size = Ord::min(block_size, N - j);
		let j_next = j + block_size;
		with_dim!(HEAD, j_next);
		let A = A.rb_mut().submatrix_mut(0, 0, HEAD, HEAD);
		let D = D.rb_mut().subcols_mut(0, HEAD);
		let signs = signs.map(|signs| Array::from_ref(&signs[..*HEAD], HEAD));
		count += simd_cholesky_row_batch(
			simd,
			A,
			D,
			HEAD.idx_inc(j),
			is_llt,
			regularize,
			eps.clone(),
			delta.clone(),
			signs,
		)?;
		j += block_size;
	}
	Ok(count)
}
fn simd_cholesky<T: ComplexField>(
	A: MatMut<'_, T>,
	D: RowMut<'_, T>,
	is_llt: bool,
	regularize: bool,
	eps: T::Real,
	delta: T::Real,
	signs: Option<&[i8]>,
) -> Result<usize, usize> {
	struct Impl<'a, T: ComplexField> {
		A: MatMut<'a, T, usize, usize, ContiguousFwd>,
		D: RowMut<'a, T>,
		is_llt: bool,
		regularize: bool,
		eps: T::Real,
		delta: T::Real,
		signs: Option<&'a [i8]>,
	}
	impl<'a, T: ComplexField> pulp::WithSimd for Impl<'a, T> {
		type Output = Result<usize, usize>;

		#[inline(always)]
		fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
			let Self {
				A,
				D,
				is_llt,
				regularize,
				eps,
				delta,
				signs,
			} = self;
			let simd = T::simd_ctx(simd);
			if A.nrows() > 0 {
				simd_cholesky_matrix(
					simd, A, D, is_llt, regularize, eps, delta, signs,
				)
			} else {
				Ok(0)
			}
		}
	}
	let mut A = A;
	let mut D = D;
	if const { T::SIMD_CAPABILITIES.is_simd() } {
		if let Some(A) = A.rb_mut().try_as_col_major_mut() {
			dispatch!(
				Impl {
					A,
					D,
					is_llt,
					regularize,
					eps,
					delta,
					signs,
				},
				Impl,
				T
			)
		} else {
			// A leaf that is not column-major contiguous (a row-major input) runs the SIMD kernel on
			// a column-major copy of its lower triangle instead of the scalar fallback (#192).
			#[cfg(feature = "std")]
			if leaf_stage::applies(A.rb()) {
				if let Some(r) = leaf_stage::with_staged(A.rb_mut(), |S| {
					simd_cholesky(
						S,
						D.rb_mut(),
						is_llt,
						regularize,
						eps.clone(),
						delta.clone(),
						signs,
					)
				}) {
					return r;
				}
			}
			cholesky_fallback(
				A,
				D,
				is_llt,
				regularize,
				eps.clone(),
				delta.clone(),
				signs,
			)
		}
	} else {
		cholesky_fallback(
			A,
			D,
			is_llt,
			regularize,
			eps.clone(),
			delta.clone(),
			signs,
		)
	}
}
/// The diagonal leaf of a matrix that is not column-major contiguous -- a row-major input, whose
/// leaves are row-major blocks -- used to run the scalar [`cholesky_fallback`], a dependent chain
/// of generic operations per entry: at n = 512, `f64`, the row-major factorization spent 0.71 of
/// 2.08 ms (1T) and 0.71 of 1.17 ms (8T) in its eight 64-wide leaves against 0.11 ms for the same
/// leaves column-major, and the leaves are the serial part of a team call (evo2, Zen 5). The leaf is
/// now copied into a column-major buffer (lower triangle only: the kernels neither read nor write
/// the strict upper one), factored there by the SIMD leaf that column-major input uses, and copied
/// back. So a row-major leaf is computed exactly as the column-major leaf of the same values; its
/// bits differ from the scalar fallback's by rounding (a different summation order). The rest of a
/// row-major factorization (its solves and products) keeps its own layout's bits. The buffer
/// belongs to the thread, grows once to at most `MAX_DIM x MAX_DIM` and is reused, so a
/// steady-state call allocates nothing (#111).
#[cfg(feature = "std")]
mod leaf_stage {
	use crate::internal_prelude::*;
	use core::cell::RefCell;
	std::thread_local! {
		static BUF: RefCell<alloc::vec::Vec<u64>> = const { RefCell::new(alloc::vec::Vec::new()) };
	}
	/// the widest leaf staged: the default recursion threshold of the LLT/LDLT recursion; a caller
	/// that sets a wider one keeps the fallback above it
	pub(super) const MAX_DIM: usize = 64;
	/// staged nodes, for the tests that assert the path ran
	#[cfg(test)]
	pub(super) static STAGED: core::sync::atomic::AtomicUsize =
		core::sync::atomic::AtomicUsize::new(0);
	/// a native scalar the buffer of `u64` words can hold, a leaf of `1..=MAX_DIM` rows
	#[inline]
	pub(super) fn applies<T: ComplexField>(A: MatRef<'_, T>) -> bool {
		(const {
			T::IS_NATIVE_F32
				|| T::IS_NATIVE_F64
				|| T::IS_NATIVE_C32
				|| T::IS_NATIVE_C64
		}) && core::mem::align_of::<T>() <= core::mem::align_of::<u64>()
			&& A.nrows() >= 1
			&& A.nrows() <= MAX_DIM
	}
	/// Runs `f` on a column-major copy of the lower triangle of `A` and copies the lower triangle
	/// back. The copy's column stride is `n`, or `n` plus 64 bytes when `n` elements are a multiple
	/// of 1 KiB (the aliasing stride, as in `triangular_solve::stage`). Returns `None` without
	/// running `f` when this thread's buffer is already in use.
	pub(super) fn with_staged<T: ComplexField, R>(
		A: MatMut<'_, T>,
		f: impl FnOnce(MatMut<'_, T>) -> R,
	) -> Option<R> {
		let mut A = A;
		let n = A.nrows();
		let size = core::mem::size_of::<T>();
		let ld = if (n * size).is_multiple_of(1024) {
			n + 64usize.div_ceil(size)
		} else {
			n
		};
		let words = (ld * n * size).div_ceil(8);
		BUF.with(|buf| {
			let Ok(mut buf) = buf.try_borrow_mut() else {
				return None;
			};
			if buf.len() < words {
				buf.resize(words, 0);
			}
			// SAFETY: `T` is a native scalar (plain data, alignment at most 8, checked by `applies`),
			// the buffer holds `ld * n` of them and is borrowed exclusively until the end of this
			// closure; the view is `n x n` with column stride `ld >= n`.
			let mut S = unsafe {
				MatMut::from_raw_parts_mut(
					buf.as_mut_ptr() as *mut T,
					n,
					n,
					1isize,
					ld as isize,
				)
			};
			for j in 0..n {
				for i in j..n {
					S[(i, j)] = A[(i, j)].copy();
				}
			}
			#[cfg(test)]
			STAGED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
			let r = f(S.rb_mut());
			for j in 0..n {
				for i in j..n {
					A[(i, j)] = S[(i, j)].copy();
				}
			}
			Some(r)
		})
	}
}
#[allow(clippy::neg_cmp_op_on_partial_ord)] // a negated ordered comparison is the unordered-aware test the code wants; swapping it changes NaN behaviour
fn cholesky_fallback<T: ComplexField>(
	A: MatMut<'_, T>,
	D: RowMut<'_, T>,
	is_llt: bool,
	regularize: bool,
	eps: T::Real,
	delta: T::Real,
	signs: Option<&[i8]>,
) -> Result<usize, usize> {
	let n = A.nrows();
	let mut count = 0;
	let mut A = A;
	let mut D = D;
	for j in 0..n {
		for i in j..n {
			let mut sum = zero::<T>();
			for k in 0..j {
				let D = D[k].real();
				let D = if is_llt { one() } else { D };
				sum += A[(j, k)].conj() * A[(i, k)].mul_real(D);
			}
			A[(i, j)] = &A[(i, j)] - sum;
		}
		let D = D.rb_mut().at_mut(j);
		let mut diag = A[(j, j)].real();
		let mut regularized = false;
		if regularize {
			let sign = if is_llt {
				1
			} else {
				if let Some(signs) = signs { signs[j] } else { 0 }
			};
			let small_or_negative = diag <= eps;
			let minus_small_or_positive = diag >= -&eps;
			if sign == 1 && small_or_negative {
				diag = delta.copy();
				regularized = true;
				count += 1;
			} else if sign == -1i8 && minus_small_or_positive {
				diag = -&delta;
				count += 1;
			} else {
				if small_or_negative && minus_small_or_positive {
					if diag < zero() {
						diag = -&delta;
					} else {
						diag = delta.copy();
					}
					count += 1;
				}
			}
		}
		let diag = if is_llt {
			if !(diag > zero()) {
				*D = diag.to_cplx();
				return Err(j);
			}
			diag.sqrt()
		} else {
			diag.copy()
		};
		*D = diag.to_cplx();
		if diag == zero() || !diag.is_finite() {
			return Err(j);
		}
		let inv = &diag.recip();
		for i in j..n {
			A[(i, j)] = A[(i, j)].mul_real(inv);
		}
		if is_llt && regularized {
			// Same contract as the SIMD leaf: the scaling above leaves the raw
			// pivot on the diagonal, so write the factor's `sqrt(delta)` back.
			A[(j, j)] = diag.to_cplx();
		}
	}
	Ok(count)
}
/// The LLT trailing update `C -= L L^H` on the lower triangle of `C` (`L` is `n2 x k`, `C` is
/// `n2 x n2`).
///
/// On the CPUs `t4a-private-gemm-x86` admits to its packed 8x6 AVX2 driver (Intel Haswell and
/// Skylake/Coffee Lake client cores), a native `f64` update goes to its lower-triangular rank-`k`
/// kernel `syrk_lower_block` (#257); everything else keeps the generic triangular product.
///
/// Returns the number of packed row blocks, `0` when the generic product ran.
///
/// The type check and the row floor are made here, inline, and the packed path itself is never
/// inlined, so a type or a size the route never takes compiles to the generic product alone, the
/// same code as before the route existed.
#[inline(always)]
pub(crate) fn llt_trailing_update<T: ComplexField>(
	l: MatRef<'_, T>,
	mut c: MatMut<'_, T>,
	mut par: Par,
) -> usize {
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	if const { T::IS_NATIVE_F64 } && l.nrows() >= packed_syrk::MIN_ROWS {
		if let Some(blocks) = packed_syrk::update(l, c.rb_mut(), par.reborrow()) {
			return blocks;
		}
	}
	#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
	if const { T::IS_NATIVE_F64 } {
		packed_syrk::bench::GENERIC_UPDATES
			.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
	}
	linalg::matmul::triangular::matmul(
		c,
		BlockStructure::TriangularLower,
		Accum::Add,
		l,
		BlockStructure::Rectangular,
		l.adjoint(),
		BlockStructure::Rectangular,
		-one::<T>(),
		par,
	);
	0
}
/// Whether a native `f64` LLT trailing update of at least `packed_syrk::MIN_ROWS` rows takes the
/// packed 8x6 kernel on this host (the kernel crate's CPU gate). `false` wherever the route is not
/// compiled. The LLT blocking default reads it (#257): the measured best block depends on which
/// update runs.
pub(crate) fn llt_packed_syrk_admitted() -> bool {
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	{
		packed_syrk::admitted()
	}
	#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
	{
		false
	}
}

#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
pub(crate) use packed_syrk::bench as packed_syrk_bench;

/// The packed route of [`llt_trailing_update`].
///
/// The route is chosen from the CPU and the shape only, never from `par`: a sequential call is one
/// `syrk_lower_block` over all rows, and a team call hands disjoint row blocks of the same kernel to
/// its participants. The kernel computes every entry's depth sum the same way whatever the row
/// block, so the update itself does not depend on the team width. That is a property of this update
/// only: whether a whole team factor matches the sequential one also depends on the generic parts of
/// the recursion (the panel solve, the diagonal blocks).
///
/// Each block packs the right-hand panel from row zero to its own last row, so a team of `p` packs
/// `O(p n k)` instead of `O(n k)`; next to the `O(n^2 k / p)` update per participant this is small
/// for the widths the cost model picks, and sharing one packed panel needs a kernel entry point
/// that does not exist in 0.1.30.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod packed_syrk {
	use crate::internal_prelude::*;
	use private_gemm_x86::Accum as KernelAccum;

	/// The kernel's depth limit (`SYRK_DEPTH_PANEL` in `t4a-private-gemm-x86` 0.1.30): it
	/// rejects a deeper update, so the route checks it here before any block is handed out.
	pub(super) const MAX_DEPTH: usize = 192;
	/// Row blocks start on the kernel's 8-row tile.
	const ROW_ALIGN: usize = 8;
	/// Below this many rows the generic product (its small-matrix kernels) is faster than packing
	/// for the 8x6 tile (#257, measured on the i9-9900K).
	pub(super) const MIN_ROWS: usize = 128;

	/// Whether the kernel admits this CPU. `syrk_lower_block` returns `false` before touching
	/// anything when it does not, so a 1x1 update of a private buffer is a side-effect-free probe;
	/// the answer is a property of the process and is asked once.
	pub(super) fn admitted() -> bool {
		static ADMITTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		*ADMITTED.get_or_init(|| {
			let l = [0.0f64];
			let mut c = [0.0f64];
			// SAFETY: `l` and `c` are distinct 1x1 column-major buffers with leading dimension 1.
			unsafe {
				private_gemm_x86::syrk_lower_block(
					1,
					1,
					l.as_ptr(),
					1,
					c.as_mut_ptr(),
					1,
					-1.0,
					KernelAccum::Add,
					0,
					1,
				)
			}
		})
	}

	/// The first row of part `i` of `parts` when the rows of an `n x n` lower triangle are cut
	/// into ranges of equal area. The rows above `r` hold `r (r + 1) / 2` entries, so the
	/// boundary is about `n sqrt(i / parts)`, rounded up to the kernel's row tile. Integer only:
	/// every host cuts the same way.
	#[cfg_attr(not(feature = "threadteam"), allow(dead_code))]
	pub(super) fn row_split(n: usize, i: usize, parts: usize) -> usize {
		if i == 0 {
			return 0;
		}
		if i >= parts {
			return n;
		}
		let (n128, i128, p128) = (n as u128, i as u128, parts as u128);
		let r = (n128 * n128 * i128 / p128).isqrt() as usize;
		r.next_multiple_of(ROW_ALIGN).min(n)
	}

	/// Whether the packed route may run in this process: the kernel's CPU gate, or, with
	/// `bench-internals`, the route the benchmark forced (#281).
	#[inline]
	fn take_packed() -> bool {
		#[cfg(feature = "bench-internals")]
		match bench::route() {
			bench::Route::Production => {},
			bench::Route::Packed => return bench::packed_runs_here(),
			bench::Route::Generic => return false,
		}
		admitted()
	}

	/// One row block `C[i0..i0 + rows] -= (L L^T)[i0..i0 + rows]` (lower part only, `alpha = -1`,
	/// added): the kernel's gated entry, or with `bench-internals` on a CPU the gate refuses, the
	/// same driver loop composed from the kernel's ungated benchmark wrappers.
	///
	/// # Safety
	/// As `private_gemm_x86::syrk_lower_block`.
	#[allow(clippy::too_many_arguments)]
	#[inline]
	unsafe fn syrk_lower_block(
		n: usize,
		k: usize,
		l: *const f64,
		lda: usize,
		c: *mut f64,
		ldc: usize,
		i0: usize,
		rows: usize,
	) -> bool {
		#[cfg(feature = "bench-internals")]
		if !admitted() {
			return unsafe { bench::ungated_syrk_lower_block(n, k, l, lda, c, ldc, i0, rows) };
		}
		unsafe {
			private_gemm_x86::syrk_lower_block(
				n,
				k,
				l,
				lda,
				c,
				ldc,
				-1.0,
				KernelAccum::Add,
				i0,
				rows,
			)
		}
	}

	/// Benchmark-only control of the packed route (feature `bench-internals`,
	/// tensor4all/colmat-rs#281): force it on a CPU the kernel's gate refuses (AMD Zen 5) or force
	/// the generic product, and count which one ran. Production dispatch is unchanged while the
	/// route is [`Route::Production`], the initial value.
	#[cfg(feature = "bench-internals")]
	pub(crate) mod bench {
		use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
		use private_gemm_x86::bench_internals as kb;

		#[derive(Copy, Clone, Debug, PartialEq, Eq)]
		pub(crate) enum Route {
			Production,
			Packed,
			Generic,
		}

		static ROUTE: AtomicU8 = AtomicU8::new(0);
		/// packed row blocks run since the process started (every route)
		pub(crate) static PACKED_BLOCKS: AtomicUsize = AtomicUsize::new(0);
		/// native `f64` trailing updates that ran the generic product
		pub(crate) static GENERIC_UPDATES: AtomicUsize = AtomicUsize::new(0);

		pub(crate) fn route() -> Route {
			match ROUTE.load(Ordering::Relaxed) {
				1 => Route::Packed,
				2 => Route::Generic,
				_ => Route::Production,
			}
		}

		pub(crate) fn set_route(route: Route) {
			ROUTE.store(
				match route {
					Route::Production => 0,
					Route::Packed => 1,
					Route::Generic => 2,
				},
				Ordering::Relaxed,
			);
		}

		/// The packed 8x6 kernel needs AVX2 and FMA, nothing else.
		pub(crate) fn packed_runs_here() -> bool {
			std::arch::is_x86_feature_detected!("avx2")
				&& std::arch::is_x86_feature_detected!("fma")
		}

		std::thread_local! {
			static SCRATCH: core::cell::RefCell<alloc::vec::Vec<f64>> =
				const { core::cell::RefCell::new(alloc::vec::Vec::new()) };
		}

		/// The driver loop of `t4a-private-gemm-x86` 0.1.33's `packed_avx2::syrk_lower_block`
		/// with `alpha = -1` and `Accum::Add`, step for step, over the kernel's ungated
		/// `bench_internals` wrappers (`pack_lhs_f64`, `pack_rhs_t_f64`, `tile_packed`): pack the
		/// block's rows once, then per 6-column panel skip the tiles above the diagonal, run full
		/// tiles below it in place and the others through an 8x6 edge buffer of which only the
		/// lower entries are read and written. On an admitted CPU it gives the gated entry's bits
		/// (tested), so a Zen 5 run of this path measures the kernel the gate would admit.
		///
		/// # Safety
		/// As `private_gemm_x86::syrk_lower_block`; the CPU must have AVX2 and FMA.
		#[allow(clippy::too_many_arguments)]
		pub(crate) unsafe fn ungated_syrk_lower_block(
			n: usize,
			k: usize,
			l: *const f64,
			lda: usize,
			c: *mut f64,
			ldc: usize,
			i0: usize,
			rows: usize,
		) -> bool {
			const MR: usize = kb::TILE_MR;
			const NR: usize = kb::TILE_NR;
			if !packed_runs_here()
				|| k == 0 || k > super::MAX_DEPTH
				|| lda == 0 || ldc == 0
				|| rows == 0 || i0 > n
				|| rows > n - i0
			{
				return false;
			}
			let flags = kb::F_ADD | kb::F_FINISH;
			let pa_len = rows.div_ceil(MR) * MR * k;
			SCRATCH.with(|mem| {
				let mut mem = mem.borrow_mut();
				if mem.len() < pa_len + NR * k {
					mem.resize(pa_len + NR * k, 0.0);
				}
				let (pa, pb) = mem.split_at_mut(pa_len);
				let (pa, pb) = (pa.as_mut_ptr(), pb.as_mut_ptr());
				// SAFETY: the caller's contract on `l` and `c`; `pa` holds whole 8-row tiles
				// of depth `k` and `pb` one 6-column panel of depth `k`.
				unsafe {
					kb::pack_lhs_f64(l.add(i0), lda, pa, rows, k);
					for j0 in (0..Ord::min(n, i0 + rows)).step_by(NR) {
						let cols = (n - j0).min(NR);
						kb::pack_rhs_t_f64(l.add(j0), lda, pb, cols, k);
						for i in (0..rows).step_by(MR) {
							let height = (rows - i).min(MR);
							let r0 = i0 + i;
							if r0 + height <= j0 {
								continue;
							}
							let ap = pa.add(i * k);
							if r0 >= j0 + cols && height == MR && cols == NR {
								kb::tile_packed(
									ap,
									pb,
									c.add(r0 + j0 * ldc),
									8 * ldc,
									k,
									-1.0,
									core::ptr::null_mut(),
									flags,
								);
							} else {
								let mut edge = [0.0f64; MR * NR];
								for col in 0..cols {
									for row in 0..height {
										if r0 + row >= j0 + col {
											edge[col * MR + row] =
												*c.add(r0 + row + (j0 + col) * ldc);
										}
									}
								}
								kb::tile_packed(
									ap,
									pb,
									edge.as_mut_ptr(),
									8 * MR,
									k,
									-1.0,
									core::ptr::null_mut(),
									flags,
								);
								for col in 0..cols {
									for row in 0..height {
										if r0 + row >= j0 + col {
											*c.add(r0 + row + (j0 + col) * ldc) =
												edge[col * MR + row];
										}
									}
								}
							}
						}
					}
				}
			});
			true
		}
	}

	/// `C -= L L^T` through the packed kernel, returning the number of row blocks it was cut into,
	/// or `None`, with `c` untouched, when the route does not apply (the caller then runs the
	/// generic product).
	#[inline(never)]
	pub(super) fn update<T: ComplexField>(
		l: MatRef<'_, T>,
		c: MatMut<'_, T>,
		par: Par<'_>,
	) -> Option<usize> {
		if const { !T::IS_NATIVE_F64 } {
			return None;
		}
		let n = l.nrows();
		let k = l.ncols();
		// Every argument check the kernel makes is repeated here, so once the route is taken no
		// block can be refused after another one has written (asserted below).
		if n < MIN_ROWS
			|| k == 0 || k > MAX_DEPTH
			|| c.nrows() != n
			|| c.ncols() != n
			|| l.row_stride() != 1
			|| c.row_stride() != 1
			|| (k > 1 && l.col_stride() <= 0)
			|| (n > 1 && c.col_stride() <= 0)
			|| !take_packed()
		{
			return None;
		}
		// a column stride is unused (and may be anything) for a single column
		let lda = if k > 1 { l.col_stride() as usize } else { n };
		let ldc = if n > 1 { c.col_stride() as usize } else { 1 };
		let lp = crate::utils::thread::Ptr(l.as_ptr() as *mut f64);
		let cp = crate::utils::thread::Ptr(c.as_ptr_mut() as *mut f64);
		// SAFETY (for both calls below): `T` is `f64` (`IS_NATIVE_F64`); `l` is `n x k` with row
		// stride 1 and leading dimension `lda`, `c` is `n x n` with row stride 1 and leading
		// dimension `ldc`, both views of live memory. `l` (the panel `A10`) and `c` (the trailing
		// block `A11`) are disjoint parts of the factored matrix. Each call only touches the rows
		// `[i0, i0 + rows)` of `c`, which no other call of this update touches.
		let blocks = core::sync::atomic::AtomicUsize::new(0);
		let block = |i0: usize, rows: usize| {
			let (lp, cp) = (lp, cp);
			let ok = unsafe {
				syrk_lower_block(n, k, lp.0, lda, cp.0, ldc, i0, rows)
			};
			// The CPU was admitted and every shape condition was checked above: a refusal here
			// would leave the update half done with no way back to the generic product.
			core::assert!(ok);
			blocks.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
			#[cfg(feature = "bench-internals")]
			bench::PACKED_BLOCKS
				.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
		};
		#[cfg(feature = "threadteam")]
		if let Par::Team(team) = par {
			// At most the parts that each hold `ROW_ALIGN` full rows of area, so no rounded cut
			// collapses and no participant is woken for an empty block (faer#168).
			let max_parts =
				crate::utils::partition::lower_area_parts(n, n, ROW_ALIGN);
			let estimate = crate::utils::cost::serial_time(
				n.saturating_mul(n).saturating_mul(k) / 2,
				crate::utils::cost::gemm_ns_per_mac::<T>(),
			);
			let width = crate::utils::cost::par_width_team_region(
				&team, estimate, 1, max_parts,
			);
			if width < 2 {
				block(0, n);
				return Some(1);
			}
			if width < team.size().get() {
				crate::utils::team::note_width(width);
			}
			crate::utils::team::run(team, width, &|i, parts| {
				let (r0, r1) =
					(row_split(n, i, parts), row_split(n, i + 1, parts));
				if r0 < r1 {
					block(r0, r1 - r0);
				}
			});
			return Some(blocks.into_inner());
		}
		let _ = par;
		block(0, n);
		Some(1)
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
pub(crate) fn cholesky_recursion_right_looking<T: ComplexField>(
	A: MatMut<'_, T>,
	D: RowMut<'_, T>,
	recursion_threshold: usize,
	block_size: usize,
	is_llt: bool,
	regularize: bool,
	eps: &T::Real,
	delta: &T::Real,
	signs: Option<&[i8]>,
	mut par: Par,
) -> Result<usize, usize> {
	let n = A.ncols();
	if n <= recursion_threshold {
		simd_cholesky(
			A,
			D,
			is_llt,
			regularize,
			eps.clone(),
			delta.clone(),
			signs,
		)
	} else {
		let mut count = 0;
		let block_size = Ord::min(n.next_power_of_two() / 2, block_size);
		let mut A = A;
		let mut D = D;
		let mut j = 0;
		while j < n {
			let block_size = Ord::min(block_size, n - j);
			let (mut A00, A01, mut A10, mut A11) = A
				.rb_mut()
				.get_mut(j.., j..)
				.split_at_mut(block_size, block_size);
			let mut D0 = D.rb_mut().subcols_mut(j, block_size);
			let mut L10xD0 = A01.transpose_mut();
			let signs = signs.map(|signs| &signs[j..][..block_size]);
			match cholesky_recursion_right_looking(
				A00.rb_mut(),
				D0.rb_mut(),
				recursion_threshold,
				block_size,
				is_llt,
				regularize,
				eps,
				delta,
				signs,
				par.reborrow(),
			) {
				Ok(local_count) => count += local_count,
				Err(fail_idx) => return Err(j + fail_idx),
			}
			let A00 = A00.rb();
			if is_llt {
				linalg::triangular_solve::solve_lower_triangular_in_place(
					A00.conjugate(),
					A10.rb_mut().transpose_mut(),
					par.reborrow(),
				)
			} else {
				linalg::triangular_solve::solve_unit_lower_triangular_in_place(
					A00.conjugate(),
					A10.rb_mut().transpose_mut(),
					par.reborrow(),
				)
			}
			let mut A10 = A10.rb_mut();
			if is_llt {
				llt_trailing_update(A10.rb(), A11.rb_mut(), par.reborrow());
			} else {
				if has_spicy_matmul::<T>() {
					for k in 0..block_size {
						let d = &D0[k].real().recip();
						for i in j + block_size..n {
							let i = i - (j + block_size);
							A10[(i, k)] = A10[(i, k)].mul_real(d);
						}
					}
					spicy_matmul::<usize, T>(
						A11.rb_mut(),
						BlockStructure::TriangularLower,
						None,
						None,
						Accum::Add,
						A10.rb(),
						Conj::No,
						A10.rb().transpose(),
						Conj::Yes,
						Some(D0.rb().transpose().as_diagonal()),
						-one::<T>(),
						par.reborrow(),
						MemStack::new(&mut []),
					);
				} else {
					for k in 0..block_size {
						let d = &D0[k].real().recip();
						for i in j + block_size..n {
							let i = i - (j + block_size);
							let a = A10[(i, k)].copy();
							A10[(i, k)] = A10[(i, k)].mul_real(d);
							L10xD0[(i, k)] = a;
						}
					}
					linalg::matmul::triangular::matmul(
						A11.rb_mut(),
						BlockStructure::TriangularLower,
						Accum::Add,
						A10,
						BlockStructure::Rectangular,
						L10xD0.adjoint(),
						BlockStructure::Rectangular,
						-one::<T>(),
						par.reborrow(),
					);
				}
			};
			j += block_size;
		}
		Ok(count)
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
pub(crate) fn cholesky_block_left_looking<T: ComplexField>(
	A: MatMut<'_, T>,
	D: RowMut<'_, T>,
	right_looking_threshold: usize,
	recursion_threshold: usize,
	block_size: usize,
	is_llt: bool,
	regularize: bool,
	eps: &T::Real,
	delta: &T::Real,
	signs: Option<&[i8]>,
	mut par: Par,
) -> Result<usize, usize> {
	let n = A.nrows();
	let cholesky =
		|A: MatMut<'_, T>, D: RowMut<'_, T>, signs: Option<&[i8]>, par: Par| {
			cholesky_recursion_right_looking(
				A,
				D,
				recursion_threshold,
				block_size,
				is_llt,
				regularize,
				eps,
				delta,
				signs,
				par,
			)
		};
	// The left-looking driver below is switched off on purpose, not by an oversight: it arrived
	// with this file's blocked driver in sarah-quinones/faer-rs#253 (`009d916`), already written
	// as `true || ..`, and upstream has shipped it that way since. Measured on this fork's M5 Max
	// (f64, 2048, median of seven calls of each, interleaved; `true ||` against
	// `n < right_looking_threshold`) the left-looking path is never the faster one: LLT 8T
	// 14.4 -> 17.1 ms and 1T 67.2 -> 71.1 ms, LDLT 8T 24.3 -> 26.3 ms, LDLT 1T unchanged within
	// noise; both reconstruct to the same relative residual (1.6e-15). Nothing in the suite covers
	// it either: the only test that reaches a factorization of `n >= block_size` compares a team
	// against `Par::Seq` through this same driver, so no test would notice a broken left-looking
	// branch. Keep the right-looking recursion until someone has both a reason and numbers.
	// The dead branch is the point, so the constant condition is allowed here rather than removed.
	#[allow(clippy::overly_complex_bool_expr)]
	// both operands are kept as written: the constant records an upstream construction that is under review
	// both operands are kept as written: the constant records an upstream construction that is under review
	if true || n < right_looking_threshold {
		cholesky(A, D, signs, par)
	} else {
		let mut A = A;
		let mut D = D;
		let mut count = 0;
		let mut j = 0;
		while j < n {
			let bj = Ord::min(n - j, right_looking_threshold);
			let (_, A01, AL, mut AR) = A.rb_mut().split_at_mut(j, j);
			let AL = AL.rb();
			let mut AL0xD0 = A01.get_mut(.., ..bj).transpose_mut();
			let (AL0, AL1) = AL.split_at_row(bj);
			let (mut AR0, mut AR1) =
				AR.rb_mut().get_mut(.., ..bj).split_at_row_mut(bj);
			let (D0, D1) = D.rb_mut().split_at_col_mut(j);
			let D0 = D0.rb();
			let mut D1 = D1.get_mut(..bj);
			if is_llt {
				linalg::matmul::triangular::matmul(
					AR0.rb_mut(),
					BlockStructure::TriangularLower,
					Accum::Add,
					AL0.rb(),
					BlockStructure::Rectangular,
					AL0.rb().adjoint(),
					BlockStructure::Rectangular,
					-one::<T>(),
					par.reborrow(),
				);
				linalg::matmul::matmul(
					AR1.rb_mut(),
					Accum::Add,
					AL1.rb(),
					AL0.rb().adjoint(),
					-one::<T>(),
					par.reborrow(),
				);
			} else {
				if has_spicy_matmul::<T>() {
					spicy_matmul::<usize, T>(
						AR0.rb_mut(),
						BlockStructure::TriangularLower,
						None,
						None,
						Accum::Add,
						AL0.rb(),
						Conj::No,
						AL0.rb().transpose(),
						Conj::Yes,
						Some(D0.rb().transpose().as_diagonal()),
						-one::<T>(),
						par.reborrow(),
						MemStack::new(&mut []),
					);
					spicy_matmul::<usize, T>(
						AR1.rb_mut(),
						BlockStructure::Rectangular,
						None,
						None,
						Accum::Add,
						AL1.rb(),
						Conj::No,
						AL0.rb().transpose(),
						Conj::Yes,
						Some(D0.rb().transpose().as_diagonal()),
						-one::<T>(),
						par.reborrow(),
						MemStack::new(&mut []),
					);
				} else {
					for i in 0..j {
						let d = &D0[i].real();
						for k in 0..bj {
							AL0xD0[(k, i)] = AL0[(k, i)].mul_real(d);
						}
					}
					let AL0xD0 = AL0xD0.rb();
					linalg::matmul::triangular::matmul(
						AR0.rb_mut(),
						BlockStructure::TriangularLower,
						Accum::Add,
						AL0,
						BlockStructure::Rectangular,
						AL0xD0.adjoint(),
						BlockStructure::Rectangular,
						-one::<T>(),
						par.reborrow(),
					);
					linalg::matmul::matmul(
						AR1.rb_mut(),
						Accum::Add,
						AL1,
						AL0xD0.adjoint(),
						-one::<T>(),
						par.reborrow(),
					);
				}
			};
			match cholesky(
				AR0.rb_mut(),
				D1.rb_mut(),
				signs.map(|signs| &signs[j..][..bj]),
				par.reborrow(),
			) {
				Ok(local_count) => count += local_count,
				Err(fail_idx) => return Err(j + fail_idx),
			}
			if is_llt {
				linalg::triangular_solve::solve_lower_triangular_in_place(
					AR0.conjugate(),
					AR1.rb_mut().transpose_mut(),
					par.reborrow(),
				);
			} else {
				linalg::triangular_solve::solve_unit_lower_triangular_in_place(
					AR0.conjugate(),
					AR1.rb_mut().transpose_mut(),
					par.reborrow(),
				);
				for k in 0..bj {
					let d = &D1[k].real().recip();
					for i in j + bj..n {
						let i = i - (j + bj);
						AR1[(i, k)] = AR1[(i, k)].mul_real(d);
					}
				}
			}
			j += bj;
		}
		Ok(count)
	}
}
/// dynamic $LDL^\top$ regularization.
/// values below `epsilon` in absolute value, or with the wrong sign are set to
/// `delta` with their corrected sign.
#[derive(Copy, Clone, Debug)]
pub struct LdltRegularization<'a, T> {
	/// expected signs for the diagonal at each step of the decomposition.
	pub dynamic_regularization_signs: Option<&'a [i8]>,
	/// regularized value.
	pub dynamic_regularization_delta: T,
	/// regularization threshold.
	pub dynamic_regularization_epsilon: T,
}
/// info about the result of the $LDL^\top$ factorization.
#[derive(Copy, Clone, Debug)]
pub struct LdltInfo {
	/// number of pivots whose value or sign had to be corrected.
	pub dynamic_regularization_count: usize,
}
/// error in the $LDL^\top$ factorization.
#[derive(Copy, Clone, Debug)]
pub enum LdltError {
	/// a pivot was zero
	ZeroPivot {
		/// zero-based index of the pivot
		index: usize,
	},
}
impl core::fmt::Display for LdltError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::ZeroPivot { index } => write!(
				f,
				"LDLT factorization has a zero pivot at index {index}"
			),
		}
	}
}
impl core::error::Error for LdltError {}
impl<T: RealField> Default for LdltRegularization<'_, T> {
	fn default() -> Self {
		Self {
			dynamic_regularization_signs: None,
			dynamic_regularization_delta: zero(),
			dynamic_regularization_epsilon: zero(),
		}
	}
}
#[derive(Copy, Clone, Debug)]
pub struct LdltParams {
	pub recursion_threshold: usize,
	pub block_size: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: ComplexField> Auto<T> for LdltParams {
	#[inline]
	fn auto() -> Self {
		Self {
			recursion_threshold: 64,
			block_size: 128,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
#[inline]
pub fn cholesky_in_place_scratch<T: ComplexField>(
	dim: usize,
	par: ParShape,
	params: Spec<LdltParams, T>,
) -> StackReq {
	_ = par;
	_ = params;
	temp_mat_scratch::<T>(dim, 1)
}
pub fn cholesky_in_place<T: ComplexField>(
	A: MatMut<'_, T>,
	regularization: LdltRegularization<'_, T::Real>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<LdltParams, T>,
) -> Result<LdltInfo, LdltError> {
	let params = params.config;
	let n = A.nrows();
	let mut D = unsafe { temp_mat_uninit(n, 1, stack).0 };
	let D = D.as_mat_mut();
	let mut D = D.col_mut(0).transpose_mut();
	let mut A = A;
	let ret = match cholesky_block_left_looking(
		A.rb_mut(),
		D.rb_mut(),
		params.block_size,
		params.recursion_threshold,
		params.block_size,
		false,
		regularization.dynamic_regularization_delta > zero()
			&& regularization.dynamic_regularization_epsilon > zero(),
		&regularization.dynamic_regularization_epsilon,
		&regularization.dynamic_regularization_delta,
		regularization.dynamic_regularization_signs,
		par,
	) {
		Ok(count) => Ok(LdltInfo {
			dynamic_regularization_count: count,
		}),
		Err(index) => Err(LdltError::ZeroPivot { index }),
	};
	let init = if let Err(LdltError::ZeroPivot { index }) = ret {
		index + 1
	} else {
		n
	};
	for i in 0..init {
		A[(i, i)] = D[i].copy();
	}
	ret
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use crate::{Mat, Row, assert, c64};
	#[test]
	fn test_ldlt_regularization_count() {
		for signs in [Some(&[1i8, -1, 1][..]), None] {
			let mut a =
				mat![[0.25, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, 2.0]];
			let mut d = Row::zeros(3);
			let count = cholesky_fallback(
				a.as_mut(),
				d.as_mut(),
				false,
				true,
				1.0,
				1.0,
				signs,
			)
			.unwrap();
			assert_eq!(d, row![1.0, -1.0, 2.0]);
			assert_eq!(count, 2);

			let mut a =
				mat![[0.25, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, 2.0]];
			let mut d = Row::zeros(3);
			let count = simd_cholesky::<f64>(
				a.as_mut(),
				d.as_mut(),
				false,
				true,
				1.0,
				1.0,
				signs,
			)
			.unwrap();
			assert_eq!(d, row![1.0, -1.0, 2.0]);
			assert_eq!(count, 2);
		}
	}
	#[test]
	fn test_simd_cholesky() {
		let rng = &mut StdRng::seed_from_u64(0);
		type T = c64;
		for n in 0..=64 {
			for f in [cholesky_fallback::<T>, simd_cholesky::<T>] {
				for llt in [true, false] {
					let approx_eq = CwiseMat(ApproxEq {
						abs_tol: 1e-12,
						rel_tol: 1e-12,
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
					let A = &A * A.adjoint();
					let A = A.as_ref().as_shape(n, n);
					let mut L = A.cloned();
					let mut L = L.as_mut();
					let mut D = Row::zeros(n);
					let mut D = D.as_mut();
					f(L.rb_mut(), D.rb_mut(), llt, false, 0.0, 0.0, None)
						.unwrap();
					for j in 0..n {
						for i in 0..j {
							L[(i, j)] = c64::ZERO;
						}
					}
					let L = L.rb().as_dyn_stride();
					if llt {
						assert!(L * L.adjoint() ~ A);
					} else {
						assert!(L * D.as_diagonal() * L.adjoint() ~ A);
					};
				}
			}
		}
	}
	#[test]
	fn test_cholesky() {
		let rng = &mut StdRng::seed_from_u64(0);
		for n in [2, 4, 8, 31, 127, 240] {
			for llt in [false, true] {
				let approx_eq = CwiseMat(ApproxEq {
					abs_tol: 1e-12,
					rel_tol: 1e-12,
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
				let A = &A * A.adjoint();
				let A = A.as_ref();
				let mut L = A.cloned();
				let mut L = L.as_mut();
				let mut D = Row::zeros(n);
				let mut D = D.as_mut();
				cholesky_recursion_right_looking(
					L.rb_mut(),
					D.rb_mut(),
					32,
					32,
					llt,
					false,
					&0.0,
					&0.0,
					None,
					Par::Seq,
				)
				.unwrap();
				for j in 0..n {
					for i in 0..j {
						L[(i, j)] = c64::ZERO;
					}
				}
				let L = L.rb().as_dyn_stride();
				if llt {
					assert!(L * L.adjoint() ~ A);
				} else {
					assert!(L * D.as_diagonal() * L.adjoint() ~ A);
				};
			}
		}
	}
}

#[cfg(test)]
mod llt_layout_tests {
	use super::*;
	use crate::linalg::cholesky::llt::factor::{
		LltParams, cholesky_in_place, cholesky_in_place_scratch,
	};
	use crate::{Mat, assert, c32, c64};
	use dyn_stack::MemBuffer;

	/// A Hermitian positive definite `B B^H + n I`, from a fixed seed.
	fn hpd<T: ComplexField>(n: usize, from: impl Fn(f64, f64) -> T) -> Mat<T> {
		let mut seed = 0x9e3779b97f4a7c15u64 ^ n as u64;
		let mut next = || {
			seed = seed
				.wrapping_mul(6364136223846793005)
				.wrapping_add(1442695040888963407);
			((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
		};
		let B = Mat::<T>::from_fn(n, n, |_, _| from(next(), next()));
		let mut A = Mat::<T>::zeros(n, n);
		crate::linalg::matmul::matmul(
			A.as_mut(),
			Accum::Replace,
			B.as_ref(),
			B.adjoint(),
			one::<T>(),
			Par::Seq,
		);
		for i in 0..n {
			A[(i, i)] = A[(i, i)].copy() + from(n as f64, 0.0);
		}
		A
	}

	/// The lower triangle of `A` factored by the default LLT, column-major or row-major, on `par`,
	/// as raw bits in column order.
	fn llt_bits<T: ComplexField>(
		A: &Mat<T>,
		row_major: bool,
		par: Par,
		bits: &impl Fn(&T) -> (u64, u64),
	) -> alloc::vec::Vec<(u64, u64)> {
		let n = A.nrows();
		let mut storage = if row_major {
			A.transpose().to_owned()
		} else {
			A.clone()
		};
		let L = if row_major {
			storage.as_mut().transpose_mut()
		} else {
			storage.as_mut()
		};
		let mut L = L;
		let mut mem = MemBuffer::new(cholesky_in_place_scratch::<T>(
			n,
			par.shape(),
			default(),
		));
		cholesky_in_place(
			L.rb_mut(),
			default(),
			par,
			MemStack::new(&mut mem),
			default(),
		)
		.unwrap();
		(0..n)
			.flat_map(|j| (j..n).map(move |i| (i, j)))
			.map(|(i, j)| bits(&L[(i, j)]))
			.collect()
	}

	/// The LLT default blocking per host class (#192, #257): 32/64 for `f64`/`c64` and the LDLT
	/// defaults for `f32`/`c32` everywhere except AVX2-only `x86_64` with a small L2, which gets
	/// 32/32 for all four types, unless the `f64` update takes the packed kernel there (then
	/// 32/64). `auto` is the table's row for this process.
	#[test]
	fn llt_default_blocking() {
		use crate::linalg::cholesky::llt::factor::{
			LltDtype, llt_blocking, llt_small_l2,
		};
		use crate::utils::cost::HostClass;
		let ldlt = <LdltParams as Auto<f32>>::auto();
		let ldlt = (ldlt.recursion_threshold, ldlt.block_size);
		assert!(ldlt == (64, 128));
		for host in HostClass::ALL {
			for packed in [false, true] {
				for small in [false, true] {
					let get = |d| llt_blocking(host, d, packed, small, ldlt);
					let at = (host, packed, small);
					assert!(get(LltDtype::Other) == ldlt, "{at:?}");
					if host == HostClass::X86_64Avx2 && small {
						let f64_want = if packed { (32, 64) } else { (32, 32) };
						assert!(get(LltDtype::F64) == f64_want, "{at:?}");
						for d in [LltDtype::C64, LltDtype::F32, LltDtype::C32] {
							assert!(get(d) == (32, 32), "{at:?} {d:?}");
						}
					} else {
						assert!(get(LltDtype::F64) == (32, 64), "{at:?}");
						assert!(get(LltDtype::C64) == (32, 64), "{at:?}");
						assert!(get(LltDtype::F32) == ldlt, "{at:?}");
						assert!(get(LltDtype::C32) == ldlt, "{at:?}");
					}
				}
			}
		}
		let host = HostClass::detect();
		let small = host == HostClass::X86_64Avx2 && llt_small_l2();
		let packed = super::llt_packed_syrk_admitted();
		let auto = |p: LltParams| (p.recursion_threshold, p.block_size);
		assert!(
			auto(<LltParams as Auto<f64>>::auto())
				== llt_blocking(host, LltDtype::F64, packed, small, ldlt)
		);
		assert!(
			auto(<LltParams as Auto<c64>>::auto())
				== llt_blocking(host, LltDtype::C64, false, small, ldlt)
		);
		assert!(
			auto(<LltParams as Auto<f32>>::auto())
				== llt_blocking(host, LltDtype::F32, false, small, ldlt)
		);
		assert!(
			auto(<LltParams as Auto<c32>>::auto())
				== llt_blocking(host, LltDtype::C32, false, small, ldlt)
		);
	}

	/// The L2 probe reads this machine's CPUID: a reported size is a plausible L2 (64 KiB to
	/// 64 MiB), and on Linux it is the L2 size sysfs gives for one of the CPUs (on a hybrid part
	/// the core types differ, and the probe reads whichever core ran it).
	#[cfg(target_arch = "x86_64")]
	#[test]
	fn llt_l2_probe() {
		let got = crate::linalg::cholesky::llt::factor::l2_bytes_for_test();
		if let Some(b) = got {
			assert!((64 << 10..=64 << 20).contains(&b), "{b}");
		}
		#[cfg(all(target_os = "linux", feature = "std"))]
		if let Some(b) = got {
			let mut sizes = alloc::vec::Vec::new();
			for cpu in 0..1024 {
				let path =
					std::format!("/sys/devices/system/cpu/cpu{cpu}/cache/index2/size");
				let Ok(s) = std::fs::read_to_string(path) else {
					continue;
				};
				if let Some(k) =
					s.trim().strip_suffix('K').and_then(|k| k.parse::<usize>().ok())
				{
					sizes.push(k * 1024);
				}
			}
			assert!(sizes.is_empty() || sizes.contains(&b), "cpuid {b} vs sysfs {sizes:?}");
		}
	}

	/// Asserts that every entry of a packed lower-triangular `n x n` factor (raw `(re, im)` `f64`
	/// bit pairs in column order) is finite.
	fn assert_finite_lower(n: usize, factor: &[(u64, u64)], label: &str) {
		let expected = n * (n + 1) / 2;
		assert!(
			factor.len() == expected,
			"lower_diff_ratio: {label} factor length mismatch (n={n}, len={}, expected={expected})",
			factor.len()
		);
		let mut idx = 0usize;
		for j in 0..n {
			for i in j..n {
				let (re, im) = (
					f64::from_bits(factor[idx].0),
					f64::from_bits(factor[idx].1),
				);
				assert!(
					re.is_finite() && im.is_finite(),
					"lower_diff_ratio: {label} factor must be finite at ({i}, {j}): ({re}, {im})"
				);
				idx += 1;
			}
		}
	}

	/// 1-norm relative difference `||got - want||_1 / (||want||_1 * n * eps)` over the lower
	/// triangle of two `n x n` factors encoded as raw `(re, im)` `f64` bit pairs in column order.
	///
	/// Asserts that every entry of both factors is finite, that each column norm is finite, and
	/// that the denominator `||want||_1 * n * eps` is finite and strictly positive before dividing,
	/// so `f64::max` cannot silently discard a `NaN` column sum.
	fn lower_diff_ratio(
		n: usize,
		got: &[(u64, u64)],
		want: &[(u64, u64)],
	) -> f64 {
		assert_finite_lower(n, got, "got");
		assert_finite_lower(n, want, "want");
		let mut idx = 0usize;
		let mut diff_norm1 = 0.0f64;
		let mut want_norm1 = 0.0f64;
		for j in 0..n {
			let mut col_diff = 0.0f64;
			let mut col_want = 0.0f64;
			for _ in j..n {
				let (gr, gi) =
					(f64::from_bits(got[idx].0), f64::from_bits(got[idx].1));
				let (wr, wi) =
					(f64::from_bits(want[idx].0), f64::from_bits(want[idx].1));
				col_diff += libm::hypot(gr - wr, gi - wi);
				col_want += libm::hypot(wr, wi);
				idx += 1;
			}
			assert!(
				col_diff.is_finite(),
				"lower_diff_ratio: difference column norm must be finite at col {j}: {col_diff}"
			);
			assert!(
				col_want.is_finite(),
				"lower_diff_ratio: reference column norm must be finite at col {j}: {col_want}"
			);
			diff_norm1 = diff_norm1.max(col_diff);
			want_norm1 = want_norm1.max(col_want);
		}
		let denom = want_norm1 * (n as f64) * f64::EPSILON;
		assert!(
			denom.is_finite() && denom > 0.0,
			"lower_diff_ratio: denominator must be finite and positive (n={n}, want_norm1={want_norm1}, denom={denom})"
		);
		let ratio = diff_norm1 / denom;
		assert!(
			ratio.is_finite(),
			"lower_diff_ratio: ratio must be finite (diff_norm1={diff_norm1}, denom={denom}, ratio={ratio})"
		);
		ratio
	}

	/// The default LLT on a team against `Par::Seq`, column-major and row-major, at sizes around
	/// the 32-wide leaf and the 64-wide block.
	///
	/// On Apple Silicon with SME (`gemm/apple-sme`), `t4a-gemm-c64` routes each sequential GEMM
	/// call through `sme_thresholds::C64` (`m * n >= 2048`, `k >= 64`, `m * n * k >= 131_072`):
	/// at `n = 257` the `193 x 193 x 64` Hermitian trailing update `A11 -= A10 * A10^H`
	/// (`conj_rhs = true`) is partitioned differently by `Par::Seq` (`mat_x_mat_into_lower_rec`)
	/// and `Par::Team` (`mat_x_mat_into_lower_by_area`), so some tiles select different kernels
	/// (SME vs NEON FCMA). For `conj_rhs = true`, `neonfcma::c64` (`fcmla` 0 then 270)
	/// accumulates `Im += Li * Rr` before `Im += Lr * (-Ri)` while `sme::c64` (`fmopa`)
	/// accumulates `Im += Lr * (-Ri)` before `Im += Li * Rr`, differing by rounding in the
	/// imaginary part (observed on Apple M5 Max: `||L_team - L_seq||_1 / (||L_seq||_1 * n * eps)
	/// <= 1.2e-4`).
	///
	/// What this test checks:
	/// - On every target and dtype (`f64` and `c64`): all lower-triangular factor entries are
	///   finite, and repeating a call at a fixed team width reproduces the exact same bits
	///   (`docs/reproducibility.md`, #150).
	/// - For `f64` on every target, and for `c64` off `aarch64` Apple Silicon: bit-for-bit
	///   equality against `Par::Seq`.
	/// - For `c64` on `aarch64` Apple Silicon: finite factors, finite positive denominator, and
	///   `||L_team - L_seq||_1 / (||L_seq||_1 * n * eps) < 1.0` against `Par::Seq` (relative
	///   1-norm difference below `n * eps`, about `5.7e-14` at `n = 257`).
	///
	/// What this test does not check:
	/// - Bit-for-bit equality across different team widths or against `Par::Seq` for `c64` on
	///   `aarch64` Apple Silicon (cross-width bit identity is not promised, #150).
	/// - Runtime SME hardware detection: the `c64` relaxation is compile-time gated on
	///   `cfg(all(target_arch = "aarch64", target_vendor = "apple"))`, so non-SME Apple Silicon
	///   also uses the 1-norm bound rather than cross-width bit identity for `c64`.
	#[test]
	fn llt_team_matches_sequential_bits() {
		fn run<T: ComplexField>(
			from: impl Fn(f64, f64) -> T + Copy,
			bits: impl Fn(&T) -> (u64, u64) + Copy,
			bit_exact_with_seq: bool,
		) {
			for n in [31usize, 32, 33, 63, 64, 65, 100, 257] {
				let A = hpd::<T>(n, from);
				for row_major in [false, true] {
					let want = llt_bits(&A, row_major, Par::Seq, &bits);
					assert_finite_lower(n, &want, "want");
					for width in [2usize, 3, 8] {
						crate::team::with_team(width, |mut par| {
							let got =
								llt_bits(&A, row_major, par.reborrow(), &bits);
							let again = llt_bits(&A, row_major, par, &bits);
							assert!(
								again == got,
								"repeat: n={n} row_major={row_major} width={width}"
							);
							if bit_exact_with_seq {
								assert!(
									got == want,
									"n={n} row_major={row_major} width={width}"
								);
							} else {
								const RATIO_BOUND: f64 = 1.0;
								let ratio = lower_diff_ratio(n, &got, &want);
								assert!(
									ratio < RATIO_BOUND,
									"n={n} row_major={row_major} width={width} ratio={ratio}"
								);
							}
						});
					}
				}
			}
		}
		run::<f64>(|re, _| re, |x| (x.to_bits(), 0), true);
		run::<c64>(
			c64::new,
			|x| (x.re.to_bits(), x.im.to_bits()),
			!cfg!(all(target_arch = "aarch64", target_vendor = "apple")),
		);
	}

	/// A finite `c64` matrix whose LLT scaling overflows an imaginary entry to `+inf` (producing
	/// `inf - inf = NaN` in `gr - wr` / `gi - wi` when comparing two runs) must trigger the
	/// explicit finiteness assertion in `lower_diff_ratio`, rather than having `f64::max` silently
	/// discard the `NaN` column sum.
	#[test]
	#[should_panic(expected = "lower_diff_ratio: got factor must be finite")]
	fn llt_lower_diff_ratio_rejects_matrix_with_inf_nan_intermediate() {
		let mut A = Mat::<c64>::zeros(2, 2);
		A[(0, 0)] = c64::new(1e-200, 1e250);
		A[(1, 1)] = c64::new(4.0, 0.0);
		let bits = |x: &c64| (x.re.to_bits(), x.im.to_bits());
		let want = llt_bits(&A, false, Par::Seq, &bits);
		let got =
			crate::team::with_team(2, |par| llt_bits(&A, false, par, &bits));
		assert!(
			got == want
				&& f64::from_bits(got[0].1).is_infinite()
				&& (f64::from_bits(got[0].1) - f64::from_bits(want[0].1))
					.is_nan()
		);
		let _ = lower_diff_ratio(2, &got, &want);
	}

	/// A `NaN` entry in `got` (even when `want` is finite and another column has a valid norm)
	/// must trigger the explicit finiteness assertion instead of being dropped by `f64::max`.
	#[test]
	#[should_panic(expected = "lower_diff_ratio: got factor must be finite")]
	fn llt_lower_diff_ratio_rejects_nan_in_got_factor() {
		let A = hpd::<c64>(2, c64::new);
		let bits = |x: &c64| (x.re.to_bits(), x.im.to_bits());
		let want = llt_bits(&A, false, Par::Seq, &bits);
		let mut got = want.clone();
		got[0] = (f64::NAN.to_bits(), 0.0f64.to_bits());
		let _ = lower_diff_ratio(2, &got, &want);
	}

	/// A `NaN` entry in `want` must trigger the explicit finiteness assertion.
	#[test]
	#[should_panic(expected = "lower_diff_ratio: want factor must be finite")]
	fn llt_lower_diff_ratio_rejects_nan_in_want_factor() {
		let A = hpd::<c64>(2, c64::new);
		let bits = |x: &c64| (x.re.to_bits(), x.im.to_bits());
		let got = llt_bits(&A, false, Par::Seq, &bits);
		let mut want = got.clone();
		want[0] = (0.0f64.to_bits(), f64::NAN.to_bits());
		let _ = lower_diff_ratio(2, &got, &want);
	}

	/// A zero reference factor produces a zero denominator and must panic explicitly.
	#[test]
	#[should_panic(
		expected = "lower_diff_ratio: denominator must be finite and positive"
	)]
	fn llt_lower_diff_ratio_rejects_nonpositive_denominator() {
		let zero_bits = (0.0f64.to_bits(), 0.0f64.to_bits());
		let got = alloc::vec![zero_bits; 3];
		let want = alloc::vec![zero_bits; 3];
		let _ = lower_diff_ratio(2, &got, &want);
	}

	/// Finite entries whose column sum overflows to `+inf` must fail the explicit column-norm
	/// finiteness assertion before division.
	#[test]
	#[should_panic(
		expected = "lower_diff_ratio: reference column norm must be finite"
	)]
	fn llt_lower_diff_ratio_rejects_overflowing_column_norm() {
		let big = (f64::MAX.to_bits(), 0.0f64.to_bits());
		let one_bits = (1.0f64.to_bits(), 0.0f64.to_bits());
		let got = alloc::vec![big, big, one_bits];
		let want = alloc::vec![big, big, one_bits];
		let _ = lower_diff_ratio(2, &got, &want);
	}

	/// The row blocks of the packed trailing update (#257) start on the 8-row tile, are
	/// nondecreasing, cover `0..n`, hold about equal parts of the triangle, and are all nonempty up
	/// to the width the route caps a team at.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn packed_syrk_row_blocks() {
		use super::packed_syrk::row_split;
		for n in [1usize, 7, 8, 9, 64, 128, 200, 517, 960, 2047] {
			let cap = crate::utils::partition::lower_area_parts(n, n, 8);
			for parts in 1..=64usize {
				let cuts: alloc::vec::Vec<usize> =
					(0..=parts).map(|i| row_split(n, i, parts)).collect();
				assert!(
					cuts[0] == 0 && cuts[parts] == n,
					"n={n} parts={parts}"
				);
				for w in cuts.windows(2) {
					assert!(w[0] <= w[1], "n={n} parts={parts} {cuts:?}");
					if parts <= cap {
						assert!(
							w[0] < w[1],
							"empty part: n={n} parts={parts} {cuts:?}"
						);
					}
				}
				for &r in &cuts[..parts] {
					assert!(
						r % 8 == 0 || r == n,
						"n={n} parts={parts} {cuts:?}"
					);
				}
				if n >= 64 * parts {
					// each part within one 8-row band of the equal share
					let area = |r: usize| r * (r + 1) / 2;
					let share = area(n) / parts;
					for w in cuts.windows(2) {
						let got = area(w[1]) - area(w[0]);
						assert!(
							got.abs_diff(share) <= 8 * n,
							"n={n} parts={parts} {cuts:?}"
						);
					}
				}
			}
		}
	}

	/// The benchmark-only ungated packed SYRK (#281) on fixed inputs: within `4 k eps sum |l||l|`
	/// of a scalar reference on every lower entry, the strict upper triangle (a NaN sentinel)
	/// untouched, partial 8-row and 6-column tiles, row blocks that start mid-matrix, `k` = 1 and
	/// the depth limit 192, and refusals (depth 193, an empty or out-of-range block) that write
	/// nothing. Where the kernel's gate admits the CPU, the result is also bitwise the gated entry's.
	#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
	#[test]
	fn ungated_packed_syrk_matches_reference() {
		use super::packed_syrk_bench as b;
		if !b::packed_runs_here() {
			return;
		}
		let sentinel = f64::from_bits(0x7ff8_dead_beef_0002);
		let (lda, ldc) = (523usize, 521usize);
		let l: alloc::vec::Vec<f64> = (0..lda * 193)
			.map(|i| ((i * 7 + 3) % 17) as f64 / 20.0 - 0.4)
			.collect();
		let c0 = |n: usize| -> alloc::vec::Vec<f64> {
			(0..ldc * n)
				.map(|idx| {
					let (i, j) = (idx % ldc, idx / ldc);
					if i < j || i >= n {
						sentinel
					} else {
						((i * 3 + j * 5) % 11) as f64 / 8.0
					}
				})
				.collect()
		};
		for (n, k, i0, rows) in [
			(1usize, 1usize, 0usize, 1usize),
			(13, 5, 0, 13),
			(131, 1, 0, 131),
			(200, 64, 0, 200),
			(200, 64, 56, 77),
			(517, 192, 0, 517),
			(517, 32, 264, 253),
		] {
			let mut c = c0(n);
			let ok = unsafe {
				b::ungated_syrk_lower_block(
					n,
					k,
					l.as_ptr(),
					lda,
					c.as_mut_ptr(),
					ldc,
					i0,
					rows,
				)
			};
			assert!(ok, "n={n} k={k}");
			let want = c0(n);
			for j in 0..n {
				for i in 0..ldc {
					let idx = i + j * ldc;
					if i < j || i >= n || i < i0 || i >= i0 + rows {
						assert!(
							c[idx].to_bits() == want[idx].to_bits(),
							"untouched entry written: n={n} k={k} ({i}, {j})"
						);
						continue;
					}
					let mut exact = want[idx];
					let mut bound = 0.0f64;
					for p in 0..k {
						let (a, bb) = (l[i + p * lda], l[j + p * lda]);
						exact -= a * bb;
						bound += (a * bb).abs();
					}
					let tol = 4.0 * (k as f64) * f64::EPSILON * bound
						+ f64::EPSILON * want[idx].abs();
					assert!(
						(c[idx] - exact).abs() <= tol,
						"n={n} k={k} ({i}, {j}): {} vs {exact}",
						c[idx]
					);
				}
			}
			if super::llt_packed_syrk_admitted() {
				let mut g = c0(n);
				let ran = unsafe {
					private_gemm_x86::syrk_lower_block(
						n,
						k,
						l.as_ptr(),
						lda,
						g.as_mut_ptr(),
						ldc,
						-1.0,
						private_gemm_x86::Accum::Add,
						i0,
						rows,
					)
				};
				assert!(ran);
				assert!(
					c.iter().zip(&g).all(|(x, y)| x.to_bits() == y.to_bits()),
					"not bitwise the gated entry: n={n} k={k}"
				);
			}
		}
		for (n, k, i0, rows) in
			[(200usize, 193usize, 0usize, 200usize), (200, 64, 0, 0), (200, 64, 150, 51)]
		{
			let mut c = c0(n);
			let ok = unsafe {
				b::ungated_syrk_lower_block(
					n,
					k,
					l.as_ptr(),
					lda,
					c.as_mut_ptr(),
					ldc,
					i0,
					rows,
				)
			};
			assert!(!ok, "n={n} k={k} i0={i0} rows={rows}");
			let want = c0(n);
			assert!(c.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()));
		}
	}

	/// The LLT trailing update (packed on an admitted CPU, generic elsewhere) against the generic
	/// triangular product: within a tolerance on `Par::Seq` and on teams of 2, 3 and 8, the strict
	/// upper triangle untouched after every call, and the same bits when a call is repeated at a
	/// fixed width. On an admitted CPU it also checks the dispatch boundaries: a 128-row update with
	/// depth 192 takes the route (and a team cuts a large one into several blocks), 127 rows or
	/// depth 193 do not. The shapes cover a partial 8-row tile and `k = 1`.
	#[test]
	fn llt_trailing_update_matches_generic() {
		use linalg::matmul::triangular::BlockStructure;
		fn run(l: MatRef<'_, f64>, c: MatMut<'_, f64>, par: Par) -> usize {
			super::llt_trailing_update(l, c, par)
		}
		// whether this process takes the packed route at all (the kernel's CPU gate)
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		let admitted = super::packed_syrk::admitted();
		#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
		let admitted = false;
		// the route each shape is expected to take on an admitted CPU, spelled out: the 128-row
		// floor and the depth limit 192 are part of the contract under test
		let expect_packed = |n: usize, k: usize| -> bool {
			admitted
				&& match (n, k) {
					(127, 192) | (128, 193) => false,
					(128, 192) | (131, 1) | (200, 64) | (517, 192) => true,
					_ => false,
				}
		};
		let sentinel = f64::from_bits(0x7ff8_dead_beef_0001);
		for (n, k) in [
			(1usize, 1usize),
			(9, 64),
			(127, 192),
			(128, 192),
			(128, 193),
			(131, 1),
			(200, 64),
			(517, 192),
		] {
			let routed = expect_packed(n, k);
			let l = Mat::<f64>::from_fn(n, k, |i, j| {
				((i * 7 + j * 13) % 17) as f64 / 20.0 - 0.4
			});
			let c0 = Mat::<f64>::from_fn(n, n, |i, j| {
				if i >= j {
					((i * 3 + j * 5) % 11) as f64 + 1.0
				} else {
					sentinel
				}
			});
			let mut want = c0.clone();
			linalg::matmul::triangular::matmul(
				want.as_mut(),
				BlockStructure::TriangularLower,
				Accum::Add,
				l.as_ref(),
				BlockStructure::Rectangular,
				l.as_ref().adjoint(),
				BlockStructure::Rectangular,
				-1.0,
				Par::Seq,
			);
			let check = |got: &Mat<f64>, what: &str| {
				for j in 0..n {
					for i in 0..n {
						if i < j {
							assert!(
								got[(i, j)].to_bits() == sentinel.to_bits(),
								"{what}: upper touched at ({i}, {j}), n={n} k={k}"
							);
						} else {
							let tol = 1e-13 * (1.0 + want[(i, j)].abs());
							assert!(
								(got[(i, j)] - want[(i, j)]).abs() <= tol,
								"{what}: n={n} k={k} ({i}, {j}): {} vs {}",
								got[(i, j)],
								want[(i, j)]
							);
						}
					}
				}
			};
			let mut seq = c0.clone();
			let used = run(l.as_ref(), seq.as_mut(), Par::Seq);
			assert!(
				used == usize::from(routed),
				"seq: n={n} k={k} blocks={used}"
			);
			check(&seq, "seq");
			for width in [2usize, 3, 8] {
				crate::team::with_team(width, |mut par| {
					let mut first = c0.clone();
					let used = run(l.as_ref(), first.as_mut(), par.reborrow());
					assert!(
						(used >= 1) == routed,
						"team: n={n} k={k} width={width} blocks={used}"
					);
					if routed && n >= 512 {
						assert!(
							used >= 2,
							"n={n} k={k} width={width}: one block"
						);
					}
					check(&first, "team");
					let mut again = c0.clone();
					run(l.as_ref(), again.as_mut(), par);
					for j in 0..n {
						for i in j..n {
							assert!(
								again[(i, j)].to_bits()
									== first[(i, j)].to_bits(),
								"repeat: n={n} k={k} width={width} ({i}, {j})"
							);
						}
					}
				});
			}
		}
	}

	/// A row-major leaf runs the column-major SIMD leaf on a staged copy (#192): a matrix that is a
	/// single leaf (at most the 32-wide default) factors to the column-major bits exactly. Larger
	/// matrices are not compared: the recursion's triangular solves and products on row-major
	/// operands are not the column-major ones bit for bit (a one-column right-hand side takes a
	/// different product path per layout), so only the leaves are layout independent.
	#[test]
	fn row_major_llt_runs_the_simd_leaf() {
		let before =
			leaf_stage::STAGED.load(core::sync::atomic::Ordering::Relaxed);
		for n in [1usize, 2, 17, 31, 32] {
			let A = hpd::<f64>(n, |re, _| re);
			let bits = |x: &f64| (x.to_bits(), 0);
			assert!(
				llt_bits(&A, true, Par::Seq, &bits)
					== llt_bits(&A, false, Par::Seq, &bits),
				"f64 n={n}"
			);
		}
		for n in [1usize, 2, 17, 31, 32] {
			let A = hpd::<c64>(n, c64::new);
			let bits = |x: &c64| (x.re.to_bits(), x.im.to_bits());
			assert!(
				llt_bits(&A, true, Par::Seq, &bits)
					== llt_bits(&A, false, Par::Seq, &bits),
				"c64 n={n}"
			);
		}
		assert!(
			leaf_stage::STAGED.load(core::sync::atomic::Ordering::Relaxed)
				> before
		);
	}
}

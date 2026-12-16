use crate::internal_prelude::*;
use crate::linalg::cholesky::ldlt::factor::LdltParams;
/// dynamic $LL^\top$ regularization.
///
/// values below `epsilon` in absolute value, or with the wrong sign are set to
/// `delta` with their corrected sign
#[derive(Copy, Clone, Debug)]
pub struct LltRegularization<T> {
	/// regularized value
	pub dynamic_regularization_delta: T,
	/// regularization threshold
	pub dynamic_regularization_epsilon: T,
}
/// info about the result of the $LL^\top$ factorization
#[derive(Copy, Clone, Debug)]
pub struct LltInfo {
	/// number of pivots whose value or sign had to be corrected
	pub dynamic_regularization_count: usize,
}
/// error in the $LL^\top$ factorization
#[derive(Copy, Clone, Debug)]
pub enum LltError {
	/// a pivot was not strictly positive
	NonPositivePivot {
		/// zero-based index of the pivot
		index: usize,
	},
}
impl core::fmt::Display for LltError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NonPositivePivot { index } => write!(
				f,
				"LLT factorization has a non-positive pivot at index {index}"
			),
		}
	}
}
impl core::error::Error for LltError {}
impl<T: RealField> Default for LltRegularization<T> {
	fn default() -> Self {
		Self {
			dynamic_regularization_delta: zero(),
			dynamic_regularization_epsilon: zero(),
		}
	}
}
#[derive(Copy, Clone, Debug)]
pub struct LltParams {
	pub recursion_threshold: usize,
	pub block_size: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
/// Zen 5 tuned blocking of the `f64`/`c64` LLT (evo2; tensor4all/colmat-rs#192/#199):
/// `LLT_BLOCK_SIZE`-wide steps of the
/// right-looking recursion and `LLT_RECURSION_THRESHOLD`-wide SIMD leaves, against the 128/64 the
/// LDLT defaults give. Each step's diagonal block is factored before its panel solve and its
/// trailing update can start, so it is the serial part of a team call: at n = 512 on 8 threads the
/// 128-wide diagonal blocks were 46 % (`f64`) and 39 % (`c64`) of the factorization and did not
/// shrink with the team. Median ms, column-major, a team of `T` on one L3 domain; evo2 (Zen 5),
/// 128/64 -> 64/32:
///
/// | dtype, n, T  | 128/64 | 64/32 |
/// |--------------|--------|-------|
/// | f64, 511, 1  | 0.863  | 0.872 |
/// | f64, 511, 8  | 0.355  | 0.291 |
/// | f64, 1024, 1 | 5.652  | 5.603 |
/// | f64, 1024, 8 | 1.301  | 1.110 |
/// | c64, 256, 1  | 0.497  | 0.466 |
/// | c64, 256, 8  | 0.286  | 0.224 |
/// | c64, 511, 1  | 2.902  | 2.897 |
/// | c64, 511, 8  | 0.891  | 0.731 |
/// | c64, 1024, 1 | 19.60  | 19.89 |
/// | c64, 1024, 8 | 3.598  | 3.295 |
///
/// A different blocking is a different summation order: the factor differs from the 128/64 one by
/// rounding, and it is the same at every team width. These values are not universal host optima;
/// [`llt_blocking`] says which host gets which pair.
const LLT_BLOCK_SIZE: usize = 64;
/// Zen 5 tuned recursion threshold (evo2; #192/#199); see [`LLT_BLOCK_SIZE`].
const LLT_RECURSION_THRESHOLD: usize = 32;
/// The 32-wide blocking of an AVX2-only `x86_64` host (#257): block size and recursion threshold
/// both 32.
const LLT_AVX2_BLOCK: usize = 32;

/// The scalar type an LLT default is chosen for.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LltDtype {
	F64,
	C64,
	F32,
	C32,
	/// any other scalar: the LDLT defaults
	Other,
}

impl LltDtype {
	#[inline]
	fn of<T: ComplexField>() -> Self {
		if const { T::IS_NATIVE_F64 } {
			Self::F64
		} else if const { T::IS_NATIVE_C64 } {
			Self::C64
		} else if const { T::IS_NATIVE_F32 } {
			Self::F32
		} else if const { T::IS_NATIVE_C32 } {
			Self::C32
		} else {
			Self::Other
		}
	}
}

/// The default `(recursion_threshold, block_size)` of the LLT, per host class, scalar type, and
/// whether the native `f64` trailing update takes the packed 8x6 kernel on this host
/// (`packed_syrk`, tensor4all/colmat-rs#257).
///
/// * `x86_64` with AVX2 + FMA and without AVX-512 (`HostClass::X86_64Avx2`): 32/32 for `f64`,
///   `c64`, `f32` and `c32`. On the i9-9900K (Coffee Lake, 1 thread, generic trailing update) the
///   32-wide block beat the other defaults at n = 512 and 1024: `f64` 11.23 against 13.57 ms
///   (auto 64) at n = 1024, `c64` 4.56 against 5.96 ms at n = 512, `f32` 5.26 against 6.89 ms and
///   `c32` 18.45 against 23.51 ms (auto 128) at n = 1024 (#257, maintainer decision in
///   the issue). The one exception is `f64` when the packed update runs: with it the same host
///   measured 64 fastest (6.77 ms at 64, 7.09 at 48, 7.07 at 96, n = 1024), because the 32-wide
///   win was a property of the generic update. That cell keeps 32/64.
/// * Every other host (AVX-512 `x86_64`, `aarch64`, the rest): 32/64 for `f64`/`c64`
///   ([`LLT_BLOCK_SIZE`]; Zen 5 tuned, and the fastest of 16..128 on a Cortex-A76 at n = 512) and
///   the LDLT defaults for `f32`/`c32`, which were not scanned on those hosts.
///
/// Like every blocking change this changes rounding, never the result's accuracy class, and the
/// pair is a property of the process: one host gives the same factor at every team width.
#[inline]
pub(crate) fn llt_blocking(
	host: crate::utils::cost::HostClass,
	dtype: LltDtype,
	packed_syrk: bool,
	ldlt: (usize, usize),
) -> (usize, usize) {
	use crate::utils::cost::HostClass;
	match (host, dtype) {
		(_, LltDtype::Other) => ldlt,
		(HostClass::X86_64Avx2, LltDtype::F64) if packed_syrk => {
			(LLT_RECURSION_THRESHOLD, LLT_BLOCK_SIZE)
		},
		(HostClass::X86_64Avx2, _) => (LLT_AVX2_BLOCK, LLT_AVX2_BLOCK),
		(_, LltDtype::F64 | LltDtype::C64) => {
			(LLT_RECURSION_THRESHOLD, LLT_BLOCK_SIZE)
		},
		(_, LltDtype::F32 | LltDtype::C32) => ldlt,
	}
}

impl<T: ComplexField> Auto<T> for LltParams {
	#[inline]
	fn auto() -> Self {
		let ldlt = <LdltParams as Auto<T>>::auto();
		let dtype = LltDtype::of::<T>();
		let (recursion_threshold, block_size) = llt_blocking(
			crate::utils::cost::HostClass::detect(),
			dtype,
			dtype == LltDtype::F64
				&& crate::linalg::cholesky::ldlt::factor::llt_packed_syrk_admitted(),
			(ldlt.recursion_threshold, ldlt.block_size),
		);
		Self {
			recursion_threshold,
			block_size,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
#[inline]
pub fn cholesky_in_place_scratch<T: ComplexField>(
	dim: usize,
	par: ParShape,
	params: Spec<LltParams, T>,
) -> StackReq {
	_ = par;
	_ = params;
	temp_mat_scratch::<T>(dim, 1)
}
pub fn cholesky_in_place<T: ComplexField>(
	A: MatMut<'_, T>,
	regularization: LltRegularization<T::Real>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<LltParams, T>,
) -> Result<LltInfo, LltError> {
	let params = params.config;
	let N = A.nrows();
	let mut D = unsafe { temp_mat_uninit(N, 1, stack).0 };
	let D = D.as_mat_mut();
	match linalg::cholesky::ldlt::factor::cholesky_block_left_looking(
		A,
		D.col_mut(0).transpose_mut(),
		params.block_size,
		params.recursion_threshold,
		params.block_size,
		true,
		regularization.dynamic_regularization_delta > zero()
			&& regularization.dynamic_regularization_epsilon > zero(),
		&regularization.dynamic_regularization_epsilon,
		&regularization.dynamic_regularization_delta,
		None,
		par,
	) {
		Ok(count) => Ok(LltInfo {
			dynamic_regularization_count: count,
		}),
		Err(index) => Err(LltError::NonPositivePivot { index }),
	}
}

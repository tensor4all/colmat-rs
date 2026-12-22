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
/// Blocking parameters for LLT factorization.
///
/// The default [`Spec`] selects blocking by host and scalar type. The `f64`/`c64`
/// baseline uses a block size of 64 tuned on Zen 5. On a small-L2 AVX2 Core i9-9900K
/// (Skylake-family), [#257](https://github.com/tensor4all/colmat-rs/issues/257) reported 11.02 ms
/// at 32 versus 13.69 ms at 64 (about 19% less time) for `f64` at `n = 1024`, with one thread
/// and the generic trailing update. The default uses 32 on that host for the generic update,
/// but keeps 64 for `f64` when the packed update is used. See the
/// [LLT tuning notes][llt-tuning] for the full default table and measurement conditions.
///
/// [llt-tuning]: https://github.com/tensor4all/colmat-rs/blob/main/docs/worklogs/2026-12-16-x86-gemm-llt-host-tuning.md#llt-defaults-and-the-skylake-measurement
#[derive(Copy, Clone, Debug)]
pub struct LltParams {
	/// Size threshold for the recursive factorization.
	pub recursion_threshold: usize,
	/// Width of a block in the right-looking factorization.
	///
	/// Setting this field on a `Spec<LltParams, T>` passed to [`cholesky_in_place`]
	/// takes precedence over the host- and scalar-specific default for that call.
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
///
/// The block size of 64 is tuned for Zen 5. [#257](https://github.com/tensor4all/colmat-rs/issues/257)
/// reports that 32 was faster on a small-L2 AVX2 CPU (Skylake-class) for single-threaded `f64`
/// factorization with the generic trailing update. To override the default for one factorization,
/// set [`LltParams::block_size`] in `Spec<LltParams, T>::config` and pass the spec to
/// [`cholesky_in_place`].
const LLT_BLOCK_SIZE: usize = 64;
/// Zen 5 tuned recursion threshold (evo2; #192/#199); see [`LLT_BLOCK_SIZE`].
const LLT_RECURSION_THRESHOLD: usize = 32;
/// The 32-wide blocking of an AVX2-only `x86_64` host with a small L2 (#257): block size and
/// recursion threshold both 32.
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

/// The largest per-core L2 that counts as small for [`llt_blocking`]: 512 KiB. The #257 host
/// (i9-9900K) has 256 KiB, as every Haswell to Coffee Lake client core does; the AVX2 Raptor Lake
/// P-core (2 MiB) measured the 32-wide block slowest for every dtype at 1 thread, n = 512 and
/// 1024.
const LLT_SMALL_L2_BYTES: usize = 512 * 1024;

/// The size in bytes of the L2 cache of the core running the caller, from CPUID (Intel leaf 4,
/// AMD leaf `0x8000_0006`), or `None` when the CPU does not report it. The size is per cache
/// instance, so SMT siblings sharing an L2 do not halve it. Read once per process.
#[cfg(target_arch = "x86_64")]
fn l2_bytes() -> Option<usize> {
	use core::sync::atomic::{AtomicUsize, Ordering};
	// 0: not read yet, 1: not reported, otherwise the size
	static L2: AtomicUsize = AtomicUsize::new(0);
	let cached = L2.load(Ordering::Relaxed);
	if cached != 0 {
		return (cached != 1).then_some(cached);
	}
	#[allow(unused_unsafe)]
	// SAFETY: CPUID exists on every x86_64 CPU
	let cpuid = |leaf: u32, sub: u32| unsafe {
		core::arch::x86_64::__cpuid_count(leaf, sub)
	};
	let vendor = cpuid(0, 0);
	let max_leaf = vendor.eax;
	let is = |name: &[u8; 12]| {
		let mut v = [0u8; 12];
		v[..4].copy_from_slice(&vendor.ebx.to_le_bytes());
		v[4..8].copy_from_slice(&vendor.edx.to_le_bytes());
		v[8..].copy_from_slice(&vendor.ecx.to_le_bytes());
		&v == name
	};
	let mut size = None;
	if is(b"GenuineIntel") && max_leaf >= 4 {
		for sub in 0..16 {
			let r = cpuid(4, sub);
			let kind = r.eax & 0x1F;
			if kind == 0 {
				break;
			}
			// data (1) or unified (3) cache of level 2
			if (r.eax >> 5) & 0x7 == 2 && (kind == 1 || kind == 3) {
				let ways = ((r.ebx >> 22) & 0x3FF) as usize + 1;
				let parts = ((r.ebx >> 12) & 0x3FF) as usize + 1;
				let line = (r.ebx & 0xFFF) as usize + 1;
				let sets = r.ecx as usize + 1;
				size = Some(ways * parts * line * sets);
				break;
			}
		}
	} else if (is(b"AuthenticAMD") || is(b"HygonGenuine"))
		&& cpuid(0x8000_0000, 0).eax >= 0x8000_0006
	{
		let kib = (cpuid(0x8000_0006, 0).ecx >> 16) as usize;
		size = (kib != 0).then_some(kib * 1024);
	}
	L2.store(size.filter(|&s| s > 1).unwrap_or(1), Ordering::Relaxed);
	size
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn l2_bytes_for_test() -> Option<usize> {
	l2_bytes()
}

/// The default `(recursion_threshold, block_size)` of the LLT, per host class, scalar type,
/// whether the native `f64` trailing update takes the packed 8x6 kernel on this host
/// (`packed_syrk`), and whether the per-core L2 is at most [`LLT_SMALL_L2_BYTES`] (`small_l2`;
/// tensor4all/colmat-rs#257).
///
/// * `x86_64` with AVX2 + FMA and without AVX-512 (`HostClass::X86_64Avx2`) and a small L2:
///   32/32 for `f64`, `c64`, `f32` and `c32`. On the i9-9900K (Coffee Lake, 256 KiB L2, 1
///   thread, generic trailing update) the 32-wide block beat the defaults: `f64` 11.23 against
///   13.57 ms (auto 64) at n = 1024, `c64` 4.56 against 5.96 ms at n = 512, `f32` 5.26 against
///   6.89 ms and `c32` 18.45 against 23.51 ms (auto 128) at n = 1024. The one exception is `f64`
///   when the packed update runs: with it the same host measured 64 fastest (6.77 ms at 64, 7.09
///   at 48, 7.07 at 96, n = 1024), because the 32-wide win was a property of the generic update.
///   That cell keeps 32/64.
/// * Every other host, AVX2 with a large L2 included: 32/64 for `f64`/`c64` ([`LLT_BLOCK_SIZE`];
///   Zen 5 tuned, and the fastest of 16..128 on a Cortex-A76 at n = 512) and the LDLT defaults for
///   `f32`/`c32`. On the AVX2 i9-13900HX P-core (2 MiB L2), 32 was the slowest of 32/64/128 for
///   all four types at 1 thread, n = 512 and 1024 (a short unpinned-quiet scan, not a campaign
///   cell).
///
/// Like every blocking change this changes rounding, never the result's accuracy class, and the
/// pair is a property of the process: one host gives the same factor at every team width.
#[inline]
pub(crate) fn llt_blocking(
	host: crate::utils::cost::HostClass,
	dtype: LltDtype,
	packed_syrk: bool,
	small_l2: bool,
	ldlt: (usize, usize),
) -> (usize, usize) {
	use crate::utils::cost::HostClass;
	match (host, dtype) {
		(_, LltDtype::Other) => ldlt,
		(HostClass::X86_64Avx2, LltDtype::F64) if packed_syrk => {
			(LLT_RECURSION_THRESHOLD, LLT_BLOCK_SIZE)
		},
		(HostClass::X86_64Avx2, _) if small_l2 => {
			(LLT_AVX2_BLOCK, LLT_AVX2_BLOCK)
		},
		(_, LltDtype::F64 | LltDtype::C64) => {
			(LLT_RECURSION_THRESHOLD, LLT_BLOCK_SIZE)
		},
		(_, LltDtype::F32 | LltDtype::C32) => ldlt,
	}
}

/// Whether this host's per-core L2 is small for [`llt_blocking`]. Only asked on AVX2-only
/// `x86_64`; a CPU that does not report its L2 counts as large (the defaults stay).
#[inline]
pub(crate) fn llt_small_l2() -> bool {
	#[cfg(target_arch = "x86_64")]
	{
		l2_bytes().is_some_and(|b| b <= LLT_SMALL_L2_BYTES)
	}
	#[cfg(not(target_arch = "x86_64"))]
	{
		false
	}
}

impl<T: ComplexField> Auto<T> for LltParams {
	#[inline]
	fn auto() -> Self {
		use crate::utils::cost::HostClass;
		let ldlt = <LdltParams as Auto<T>>::auto();
		let dtype = LltDtype::of::<T>();
		let host = HostClass::detect();
		let (recursion_threshold, block_size) = llt_blocking(
			host,
			dtype,
			dtype == LltDtype::F64
				&& crate::linalg::cholesky::ldlt::factor::llt_packed_syrk_admitted(),
			host == HostClass::X86_64Avx2 && llt_small_l2(),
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

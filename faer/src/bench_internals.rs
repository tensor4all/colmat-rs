//! Benchmark-only controls (feature `bench-internals`). Nothing here is part of the API, and
//! nothing changes production dispatch until a benchmark calls a setter.
//!
//! The instruction-set knob of the packed `x86_64` products is described at
//! [`set_x86_gemm_force_avx2`].
//!
//! # LLT trailing update route (tensor4all/colmat-rs#281)
//!
//! The `f64` LLT trailing update `C -= L L^T` takes the packed 8x6 lower SYRK kernel of
//! `t4a-private-gemm-x86` only on the CPUs that crate's gate admits (Intel Haswell to Coffee Lake
//! client cores), and the generic triangular product everywhere else. To compare the two on a
//! CPU the gate refuses (AMD Zen 5), a benchmark sets [`LltUpdateRoute::Packed`], which runs the
//! same kernel through the crate's ungated `bench_internals` wrappers, or
//! [`LltUpdateRoute::Generic`] for the control, and asserts with [`llt_update_counts`] that the
//! route it timed is the one that ran.
use crate::{MatMut, MatRef, Par};

/// Which product the `f64` LLT trailing update runs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LltUpdateRoute {
	/// what the library does: the packed kernel where its CPU gate admits it, generic elsewhere
	Production,
	/// the packed kernel on any CPU with AVX2 and FMA (`x86_64` only), within the shape limits
	/// production applies (at least 128 rows, depth at most 192, unit row stride)
	Packed,
	/// the generic triangular product
	Generic,
}

/// Packed row blocks and generic `f64` updates run since the process started.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct LltUpdateCounts {
	/// row blocks the packed kernel ran (a team call counts one per participant's block)
	pub packed_blocks: usize,
	/// native `f64` trailing updates that ran the generic product
	pub generic_updates: usize,
}

/// Sets the route for the whole process. Returns `false`, and leaves the route as it was, when
/// [`LltUpdateRoute::Packed`] is asked for on a CPU without AVX2 and FMA or a target that has no
/// packed kernel.
pub fn set_llt_update_route(route: LltUpdateRoute) -> bool {
	#[cfg(target_arch = "x86_64")]
	{
		use crate::linalg::cholesky::ldlt::factor::packed_syrk_bench as b;
		let r = match route {
			LltUpdateRoute::Production => b::Route::Production,
			LltUpdateRoute::Packed => {
				if !b::packed_runs_here() {
					return false;
				}
				b::Route::Packed
			},
			LltUpdateRoute::Generic => b::Route::Generic,
		};
		b::set_route(r);
		true
	}
	#[cfg(not(target_arch = "x86_64"))]
	{
		route != LltUpdateRoute::Packed
	}
}

/// The counts so far; take a difference around the timed region.
pub fn llt_update_counts() -> LltUpdateCounts {
	#[cfg(target_arch = "x86_64")]
	{
		use crate::linalg::cholesky::ldlt::factor::packed_syrk_bench as b;
		use core::sync::atomic::Ordering::Relaxed;
		LltUpdateCounts {
			packed_blocks: b::PACKED_BLOCKS.load(Relaxed),
			generic_updates: b::GENERIC_UPDATES.load(Relaxed),
		}
	}
	#[cfg(not(target_arch = "x86_64"))]
	{
		LltUpdateCounts::default()
	}
}

/// Whether production (the kernel's own CPU gate) admits this CPU to the packed route.
pub fn llt_packed_admitted_by_production() -> bool {
	crate::linalg::cholesky::ldlt::factor::llt_packed_syrk_admitted()
}

/// One LLT trailing update `C -= L L^T` on the lower triangle of `c` (`l` is `n x k`, `c` is
/// `n x n`), exactly as the factorization runs it under the current route. Returns the number of
/// packed row blocks, `0` when the generic product ran.
pub fn llt_trailing_update(
	l: MatRef<'_, f64>,
	c: MatMut<'_, f64>,
	par: Par,
) -> usize {
	crate::linalg::cholesky::ldlt::factor::llt_trailing_update(l, c, par)
}

// Instruction set of the packed `x86_64` products (tensor4all/colmat-rs#253 E5, #208)
//
// Every `t4a-private-gemm-x86` call (`matmul`, the triangular products, the team route) takes
// its instruction set from one place. [`set_x86_gemm_force_avx2`] makes it the AVX2 kernels
// even where AVX-512 is detected, so the AVX2 kernels and blocking can be compared with the
// AVX-512 ones on the same host (a Zen 5 stands in for the missing Haswell box), and
// [`x86_gemm_dispatch_counts`] says which ran.
mod x86_isa {
	use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
	pub(super) static FORCE_AVX2: AtomicBool = AtomicBool::new(false);
	pub(super) static AVX512: AtomicUsize = AtomicUsize::new(0);
	pub(super) static AVX2: AtomicUsize = AtomicUsize::new(0);
	pub(super) fn bump(avx512: bool) {
		if avx512 { &AVX512 } else { &AVX2 }.fetch_add(1, Ordering::Relaxed);
	}
}

/// Forces (`true`) or releases (`false`) the AVX2 kernels for every packed `x86_64` product of
/// the process. Returns `false`, and changes nothing, when forcing is asked for on a CPU
/// without AVX2 and FMA (or off `x86_64`).
pub fn set_x86_gemm_force_avx2(force: bool) -> bool {
	#[cfg(target_arch = "x86_64")]
	let ok = !force
		|| (std::arch::is_x86_feature_detected!("avx2")
			&& std::arch::is_x86_feature_detected!("fma"));
	#[cfg(not(target_arch = "x86_64"))]
	let ok = !force;
	if ok {
		x86_isa::FORCE_AVX2.store(force, core::sync::atomic::Ordering::Relaxed);
	}
	ok
}

/// Packed `x86_64` product dispatches so far, as `(avx512, avx2)`; take a difference around a
/// region.
pub fn x86_gemm_dispatch_counts() -> (usize, usize) {
	use core::sync::atomic::Ordering::Relaxed;
	(x86_isa::AVX512.load(Relaxed), x86_isa::AVX2.load(Relaxed))
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn x86_gemm_forced_avx2() -> bool {
	x86_isa::FORCE_AVX2.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn count_x86_gemm(avx512: bool) {
	x86_isa::bump(avx512)
}

/// Block Householder apply route counts on the calling thread (`tensor4all/colmat-rs#40`),
/// for non-timed route probes such as `examples/householder_route_probe.rs`.
///
/// Returns `(row_splits, col_splits, last_row_tasks)`: cumulative row-split and column-split
/// apply counts on this thread, plus the `row_tasks` used by the most recent row-split apply
/// (or `0` after [`reset_block_apply_last_row_tasks`]).
#[cfg(all(feature = "rayon", feature = "std"))]
pub fn block_apply_route_counts() -> (usize, usize, usize) {
	crate::linalg::householder::block_apply_route_counts()
}

/// Clears the calling thread's `last_row_tasks` counter before measuring one block Householder
/// apply in a route probe (`tensor4all/colmat-rs#40`).
#[cfg(all(feature = "rayon", feature = "std"))]
pub fn reset_block_apply_last_row_tasks() {
	crate::linalg::householder::reset_block_apply_last_row_tasks()
}

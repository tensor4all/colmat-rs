//! Benchmark-only controls (feature `bench-internals`). Nothing here is part of the API, and
//! nothing changes production dispatch until a benchmark calls a setter.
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
pub fn llt_trailing_update(l: MatRef<'_, f64>, c: MatMut<'_, f64>, par: Par) -> usize {
	crate::linalg::cholesky::ldlt::factor::llt_trailing_update(l, c, par)
}

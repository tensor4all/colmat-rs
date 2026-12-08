# Sparse matrix-matrix product workspace sizing and per-worker zeroing (`#43`)

## Decisions

- Compute the dispatched participant width `nthreads = par_width_upto(&par, flops, rate::sparse_matmul(), 1, ncols)` once before taking the dense accumulator workspace in `sparse_sparse_matmul_numeric` and `sparse_sparse_matmul`.
- Size the accumulator slice taken from `MemStack` to `m x nthreads` instead of `m x par.degree()`, and size the allocating wrapper `sparse_sparse_matmul`'s `MemBuffer` to `temp_mat_scratch::<T>(m, nthreads)`. Previously, a small or narrow sparse product on a wide team allocated and sequentially zeroed `m x par.degree()` elements on thread 0 even when `nthreads == 1` (sequential) or `nthreads <= ncols < par.degree()`.
- Keep `sparse_sparse_matmul_numeric_scratch`'s signature unchanged (taking `SymbolicSparseColMatRef` and `ParShape`, without `SparseMatMulInfo`), returning the tight static upper bound `temp_mat_scratch::<T>(dst.nrows(), par.degree().min(dst.ncols().max(1)))`. Because `nthreads <= par.degree().min(ncols.max(1))` whenever `nthreads` is computed, any caller-allocated scratch buffer from `sparse_sparse_matmul_numeric_scratch` always covers `m x nthreads`.
- Separate `!core::mem::needs_drop::<T>()` from `core::mem::needs_drop::<T>()` when initializing the accumulator:
  - For `!needs_drop::<T>()` (all native real/complex scalars and `Copy` types), allocate via `temp_mat_uninit::<T, _, _>(m, nthreads, stack)` and have each active worker zero its own column `tid` via raw pointer writes (`ptr.add(i).write(zero())`) before any indexed read. This avoids forming `&mut [T]` over uninitialized bytes and moves zeroing off thread 0 into the active workers.
  - For `needs_drop::<T>()`, keep `temp_mat_zeroed::<T, _, _>(m, nthreads, stack)` up front. Rejected using `temp_mat_uninit` plus per-worker `work.fill(zero())` for drop-requiring scalars, because `temp_mat_uninit` initializes `needs_drop` entries with `T::nan_impl()` only for workers to overwrite and drop every `T` immediately.
- Skip zeroing idle columns when the flop-balanced prefix split assigns an empty column range (`col_start >= col_end`) to a worker, returning before touching column `tid`.
- Rejected changing the numeric accumulation order or introducing a new scratch query API requiring `SparseMatMulInfo`: keeping the public API additive-free avoids breaking downstream callers while still capturing the full workspace reduction in `sparse_sparse_matmul` and the exact active-width zeroing in `sparse_sparse_matmul_numeric`.

## Verification conclusions and constraints

- Allocation behavior (`faer/tests/no_step_alloc.rs`, widths 4, 8, and 70): `sparse_sparse_matmul_numeric` performs 0 heap allocations while dispatching in parallel, and `sparse_sparse_matmul` on a tiny `100_000 x 2` product runs sequentially (`parallel == 0`) with largest allocation `< 2 * m * size_of::<f64>()` (`~800 KiB`, matching one `m x 1` column rather than `m x degree` = `3.2-56 MiB`).
- Correctness and scratch safety (`faer/src/sparse/linalg/matmul.rs`):
  - `sparse_matmul_workspace_matches_dispatched_width` verifies poisoned (`0xFF`) scratch buffers across below-floor `m = 100_000` on an 8-thread team (fits in an exact `m x 1` buffer), narrow `ncols = 2` on a 6-thread team (caps scratch and width at 2), skewed flop splits where at least one worker takes `col_start >= col_end`, empty `n = 0`, and zero-nnz `n = 4`.
  - `sparse_matmul_parallel_matches_sequential_all_dtypes` verifies `f32`, `f64`, `c32`, and `c64` in both `Accum::Replace` and `Accum::Add` modes at widths 3 and 4 on poisoned scratch buffers: results agree with `Par::Seq` within dtype tolerance (`1e-5` / `1e-12` relative, rejecting `NaN`) and are bitwise repeatable across runs at the same pinned team width.
- No timing claim is made for this change; arithmetic is unchanged, and this worklog records allocation and zeroing behavior only. Upstream `faer` was not measured.
- Scope limit: this change addresses only the sparse-matmul workspace item of `tensor4all/colmat-rs#43`; the remaining `#43` items (`tridiag` symv partials, `matvec_colmajor` scratch, and the measurement plan) remain open.

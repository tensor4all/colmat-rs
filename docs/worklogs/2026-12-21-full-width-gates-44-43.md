# Full-width cost gates and parallel partial reductions (`#44`, `#43`)

## Decisions

- **GEMM kernel sections follow the route.** `kernel_width` takes the section count. The kernel's
  job grid (`grid_sections`) forks once per `DEPTH_BLOCK` for the job queue, and once more to pack
  the right-hand side only when the kernel's `tall` predicate (`m >= 3n/2` and `m` at least the L3
  row block for that block's depth) holds. The equal-area lower-triangular route opens one flat
  section at any depth. The x86 triangular product's non-team route asks a two-section gate. The `K == 1`
  rank update was already on `cost::par_width` on main (`#417`). The counts come from reading
  `t4a-private-gemm-x86` 0.1.33; on x86_64 a test counts the running kernel's forks on both sides
  of the threshold and compares (the fork counts are checked, no timing).
- **`matvec_colmajor` splits rows only with cache-line-disjoint slices, and reduces column-split
  partials in parallel or by binary tree.** Choosing `row_split` whenever `rows >= width` caused
  heavy false sharing on `dst` and bandwidth amplification on short-wide shapes (e.g. `16 x 100000`
  was 3x slower at 24T than at 1T on i9-13900HX). `row_split` now requires at least four 64-byte
  cache lines of rows per thread and aligns interior partition boundaries to 64-byte cache lines of
  `dst`. Below that threshold the column split runs when it pays (falling back to a narrower row
  split when `K == 1` or the reduction charge rejects it), and replaces the sequential
  `for j in 0..nthreads` tail with a cache-line-aligned parallel row-chunk 4-column SIMD reduction
  (when `m` is wide enough and pays for a section) or an in-place `O(log p)` binary-tree SIMD
  reduction over `tmp`'s columns (`reduce_cols_tree`, parallelizing each tree level when
  `m * pairs` pays). Summation order in the binary-tree arm changes from left-to-right to balanced
  pairwise; results stay bitwise repeatable at a pinned thread count.
- **Tridiagonal reduction and the compact-WY upgrade balance non-zero work and remove `O(p)`
  tails.** `tridiag_in_place` skips empty column blocks (`ncols == 0`) and drops the upper-triangle
  zero-fill of `z2` in phase 1, then partitions `0..n2` by equal active work
  (`W(t) = (3t^2 - t^3)/2`, snapped to 64-byte cache lines of `y2`) and accumulates active columns
  in 4-column SIMD batches while preserving `0..nthreads` order. The compact-WY deep branch
  partitions the `n * (n - 1) / 2` strict-upper entries evenly across all `threads` (removing the
  triangular column imbalance and activating all threads even when `n < threads`), and falls back
  to an `O(log p)` parallel binary tree (`reduce_strict_upper_tree`) if `threads > n * (n - 1) / 2`.
- **Sparse-sparse product** keeps the `#367` dispatched-width workspace with per-worker zeroing and
  removes the sequential `for j in 0..n { dst.val_of_col_mut(j).fill(zero()); }` pass on
  `Accum::Replace` by partitioning `0..n` completely across workers and writing `*c_i = work[i]`
  directly (still skipping `work` zeroing on zero-flop worker slices).

## Verification conclusions and constraints

- The new parallel reductions add no heap allocations (pre-existing `matvec_colmajor` thread-local
  partials growth/re-entry/`no_std` paths and scratchless Householder paths retain their existing
  allocation behavior).
- Focused tests cover: a small lower-triangular product on a team opening no section; a large
  `K == 1` column-major matvec matching `Par::Seq` and allocating nothing on a fresh thread;
  column-split binary-tree and row-chunk reductions (with per-scalar qualifying shapes and explicit
  dispatch counts) and unaligned `row_split` in `matvec_colmajor` (`f64`/`c64`,
  `Accum::Replace`/`Add`); the balanced zero-skipping tridiagonal reduction (`f64`/`c64`, including
  `n2 < nthreads`) and bitwise repeatability at a pinned width; the section count with and without
  rhs packing and a deep, small lower-triangular product dispatching (x86_64); the compact-WY
  upgrade balanced reduction, `reduce_strict_upper_tree` fallback, and 36/37-worker dispatch
  boundary; and the sparse workspace and skewed zero-flop sentinel `Accum::Replace`/`Add` tests.
- On the revised test head, the focused `#43` unit tests (`cargo test --profile ci -p colmat
  --features=unstable --lib`) pass locally on `x86_64-avx2` (`minisforum-w1`); full CI suite
  verification runs on GitHub Actions.
- The section count does not include the extra forks of the kernel's spatial leaf blocks at very
  large shapes. L3 is read from the kernel's own `bench_internals::cache_elems` (feature
  `bench-internals` of the kernel crate). `gemm-common` was tried first and detects another size on
  multi-domain hosts, where the gate and the kernel then disagreed about `tall`.
- A paired before/after (`main` `6f64b00c` vs branch) release scan on the worker host
  (Intel i9-13900HX, 24 cores = 8P+16E, `powersave` governor, load avg ~2.7; 32T oversubscribes 24
  hardware threads) is recorded in the `#43` PR body: `matvec_colmajor` `16x100000` f64 drops 6–7.6x
  at 8/24/32T, `sparse_sparse_matmul` drops 1.6–2.3x at 8/24/32T, `tridiag_in_place` improves 0–6%
  at 8/24T, and `upgrade_householder_factor` improves up to 15% at 32T (`32768x64`). Quiet-host
  64-core acceptance cells (`#44` and `#43` on EPYC with boost off and performance governor) remain
  open for the bench lead; `#43` stays open pending those measurements. Upstream `faer` was not
  measured.

# The block apply reads the basis once on deep targets (#40)

## Decisions

- **The column split's basis traffic grows with the task count.** Each column task runs both
  products against the whole `M x N` basis. A row task runs them against its own `M / tasks` rows,
  so each element of `V` is read by one task per product, whatever the task count. The row split
  instead pays one `N x K` partial of `V^H C` per task, summed before the triangular solve, and a
  `N x K` temporary that every task reads in the update.
- **Initial selector (superseded 2027-01-03): chosen by shape, with one size floor.** Initially
  (`should_split_rows`), rows were split whenever multiple tasks were used (`n_tasks > 1`), the
  `M x N` basis was at least 1 MiB, the `M x K` target was deep (`M >= 4K`), and the cost model
  said three sections paid (`par_width_time_upto_region > 1`); it reused `cost::par_width_time_upto`'s
  column-split `n_tasks` directly with no row-height floor and no comparison against the column
  split. The floor's table stays beside `ROW_SPLIT_MIN_BASIS_BYTES`. The current selector is
  `row_split_tasks` below.
- **Top-triangle slicing removes the `M / n_tasks >= N` fallback cliff (2026-12-23).** Initially
  (#454) `split_rows` required `M / n_tasks >= N` so task 0 held the entire `N x N` unit-triangular
  `essentials_top` block; at 32T/64T that sent `4096x256/256`, `4096x96/160` (64T), and `4032x64`
  (64T) back to the column split. Any row slice `[lo, hi)` intersecting `0..N` now splits
  `essentials_top` into its strictly lower rectangular subblock (`lo..top_end`, `0..lo`), its
  unit-lower-triangular diagonal subblock (`lo..top_end`, `lo..top_end`), zeroed rows `top_end..N`
  in the reduction partial, and any trailing `essentials_bot` rows `N..hi`. The partials buffer
  is now zero-initialized with `temp_mat_zeroed`, including when `M / n_tasks >= N`.
  The partial-sum rounding contract (row-split
  results differ from the column split by rounding) is unchanged. Out of scope: wide/square
  `M < 4K` targets and any packed-panel GEMM API across `t4a-private-gemm-x86`/`t4a-gemm`.
- **Unlike the row split dropped on 2026-10-28**
  ([record](2026-10-28-householder-apply-dispatch-and-row-split.md)), both products are split by
  rows (that one split the reduction only, and capped the column split at four tasks), and the
  partials are summed by the region that also solves, not by the caller alone.
- **Partials live in the calling thread's reusable panel**, so the public scratch functions are
  unchanged and a warm call allocates nothing.
- **Row-task floor and row-vs-column cost comparison (2027-01-03).** On keyaki (EPYC 7702P,
  `x86_64-avx2`, F order, campaign `p463.1`), `main` against column-only won at `16384x256`
  (0.50–0.66 at 16–60T, `m / row_tasks = 1024 / 512 / 273`), but lost where rows per task got
  few: `4096x256` f64 1.22 (32T) / 1.93 (60T), c64 1.05 / 1.42; `4096x96` f64 1.08 / 1.39, c64
  1.26 (60T) (`m / row_tasks = 128` at 32T, `68–95` at 60T). Two causes compounded:
  1. `should_split_rows` returned a boolean using `n_tasks` from the 1-section column split with
     no minimum rows per row task, so 32T/60T ran shallow 68–128-row GEMMs and wrote `row_tasks *
     N * K` partials (up to 3.75× the size of `V` itself at `4096x256` 60T).
  2. `apply_row_split` called `temp_mat_zeroed` for the entire `n_tasks * N * K` partials buffer
     serially on the calling thread (30 MiB f64 / 60 MiB c64 at 60T) even though every `lo >= n`
     task overwrites its entire partial via `Accum::Replace`.
  `should_split_rows` is replaced by `row_split_tasks -> Option<usize>` (current selector, for an
  `M x N` basis with unit-triangular top `N` rows and an `M x K` target with `M >= 4K`):
  - Each row task must own at least `max(ROW_SPLIT_MIN_ROWS, K)` rows. `ROW_SPLIT_MIN_ROWS = 256`
    is a conservative, host-independent heuristic bracketed by keyaki's losing 68–128-row chunks
    and winning 273+-row chunks — not a general GEMM kernel panel invariant (shared GEMM defines
    `KC = 128`, `faer/src/linalg/matmul/mod.rs:175`). Combining it as `.max(K)` gives the exact
    partial-volume bound `row_tasks * N * K <= M * N`, bounding
    `max_row_tasks = (M / min_rows).min(col_tasks)`.
  - `par_width_time_upto_region(par, est, 3, max_row_tasks)` chooses `row_tasks` for 3 sections.
  - Using `cost::par_predicted_cost_ns` (the same `sections * D(w) + est / w + (w - 1) * min_cost`
    objective as `par_width_by`) plus per-task `V` and partial/tmp streaming priced at
    `cost::rate::matvec()`, the row split runs (with `row_tasks` tasks and `row_tasks` width) only
    when `row_cost < col_cost`:
    - `col_cost = par_predicted_cost_ns(par, est, 1, col_tasks) + 2 * M * N * matvec_ns`
    - `row_cost = par_predicted_cost_ns(par, est, 3, row_tasks) + (2 * ceil(M / row_tasks) * N + 3 * N * K) * matvec_ns`
    Otherwise the apply returns to the column split. The model does not separately price the
    `with_width` subteam split when the selected width is narrower than the caller's team.
  - **Safe uninitialized-partials contract (`apply_row_split`).** `partials` is allocated with
    `temp_mat_uninit` (which leaves elements uninitialized when `!needs_drop::<T>()`, and still
    initializes the full buffer with `T::nan_impl` for types that need drop). Neither
    `as_mat_mut`, `par_col_partition_mut`, nor `transpose_mut` forms `&T`/`&mut T` element
    references. Inside section 1, each task owns a disjoint `N x K` partial and initializes every
    logical element before any element reference is formed and before section 2 reads it:
    1. `lo >= N`, native scalars (`f32`/`f64`/`c32`/`c64`, all `Copy` / `!needs_drop`): converts
       the task's `part` pointer into `MatUninitMut` and calls `matmul_with_conj_uninit`. Per
       `matmul_uninit_imp` (`faer/src/linalg/matmul/mod.rs`), on `x86_64` with AVX2/AVX-512 this
       dispatches directly to `private_gemm_x86::gemm` (or `gemm_team`) with `Accum::Replace`,
       writing every element through raw pointers without loading `dst` or forming `&mut T` (and
       raw-zero-filling first for `k == 0`, `m == 1`, or row-major `n == 1`). On non-x86 or
       scalar x86 targets (where `gemm` / `nano-gemm` do not have an uninitialized-output
       contract), `matmul_uninit_imp` raw-zero-fills only this task's `N x K` partial in parallel
       before calling `matmul_with_conj`.
    2. `lo >= N`, non-native scalars (`fx128`, `cx128`, custom non-SIMD or `needs_drop` types):
       `matmul_horizontal::matmul_simd` and the schoolbook fallback form `&mut dst[(i, j)]` even on
       `Accum::Replace`, so each task zero-initializes its own `N x K` partial in parallel via
       `zero_partial` (raw `ptr.write(zero())` when `!needs_drop::<T>()`, `fill(zero())` when
       `needs_drop::<T>()`) before calling `matmul_with_conj`.
    3. `lo < N` (all scalar types — typically only task 0, or 1–2 tasks when `N > 256`): calls
       `zero_partial` on its own `N x K` partial in parallel before `matmul_with_conj`,
       `triangular::matmul_with_conj`, and `Accum::Add`.
    Every logical element of every partial is therefore initialized before section 1's barrier
    completes, eliminating the serial 30/60 MiB calling-thread zero pass on the `x86_64` AVX2/AVX-512
    packed GEMM route and parallelizing per-task zeroing everywhere else without violating
    `temp_mat_uninit`'s reference-formation rule.
- **Rejected: no column split, team GEMM inside each product** (the GEMM shares its packed operand).
  On the issue's grid at 8T it gained up to 22% on `4096x256` and lost up to 15% on `c64` row-major
  `4096x64`, short of the row split in most cells.

## Verification conclusions and constraints

- `linalg::householder::gate_tests::block_apply_row_split_agrees_with_serial`,
  `block_apply_row_split_splits_top_triangle_agrees_with_serial` (`M / row_tasks < N` with at
  least 256 rows per task, including interior top-triangle slices, straddling slices, and `M == N`),
  `block_apply_row_split_high_task_count_grid` (selector check on `4096x96`, `4096x256`,
  `16384x256`, `16384x384` — noting that `DispatchCosts::for_class(HostClass::X86_64Avx2)` pins
  only the high-width dispatch costs, not the host-dependent serial kernel rates in
  `utils::cost::rates()`), `block_apply_row_split_end_to_end_routes` (lightweight 4T end-to-end
  route check covering row split, `ROW_SPLIT_MIN_ROWS` fallback, and basis-floor fallback),
  `block_apply_row_split_non_native_scalar_agrees_with_serial` (`fx128` column-major `lo >= N`
  hitting `matmul_horizontal`, row-major, strided `row_stride = 2` hitting schoolbook, and
  end-to-end `4096x16/16` with 0xFF-poisoned panel), and
  `utils::cost::tests::par_predicted_cost_ns_matches_par_width_by_objective`.
  The full-size keyaki-curve route-count table (`4096x96`, `4096x256`, `16384x256` at 4T/8T/16T/32T/60T)
  lives in the non-timed probe `faer/examples/householder_route_probe.rs`
  (`cargo run --release -p colmat --features bench-internals --example householder_route_probe`).
- Local indicative rehearsal on `evo` (`Ryzen AI 9 HX 470`, boost on, shared host, interleaved
  median of 9, column-major block apply, branch default vs column-only): `4096x96` 0.71/0.68/0.67
  (`f64`), 0.77/0.86/0.82 (`c64`) at 4T/8T/12T; `4096x256` 0.87/0.59/0.57 (`f64`), 0.93/0.65/0.67
  (`c64`); `16384x256` 0.80/0.52/0.49 (`f64`), 0.86/0.59/0.57 (`c64`). Not a campaign measurement;
  quiet-host keyaki rows decide and evo2 guards remain pending.
- The earlier desktop microbenchmark (i9-13900HX, P-cores only, turbo off, `powersave` governor)
  is separate from the [#468 Evo microbenchmark](https://github.com/tensor4all/colmat-rs/pull/468)
  (`evo-w2`, eight Zen 5c cores, boost on, `performance` governor, `ebac4406` vs `0117c1ea`, before
  the partials zero-init fix). Neither is a campaign measurement: the boost-off Evo regression gate,
  the 64-core scaling curve, the OpenBLAS comparison and the `householder_apply` / tall `qr` /
  `svd` guard cells remain unverified.
- The basis traffic is computed from the schedule, not read from hardware counters.
- **What remains.** Targets with fewer than four rows per column, and bases under 1 MiB, still use
  the column split, so their `V` traffic still grows with the task count. A 2-D split would be the
  candidate there; unmeasured.
- **Forcing the row split on those shapes did not pay on an Apple M5 Max** (6 + 12 cores, loaded
  host, a scan and not a paired campaign comparison). This was a forced-route comparison over 20
  cells, and the route the default dispatch takes at each width was not recorded. 16 cells are on
  the column split by default because of their shape (fewer than four target rows per column, or a
  basis under 1 MiB): geometric mean of column / row time 0.97 at 2T, 0.98 at 8T, 0.91 at 16T. The
  other four (`c64`, both storage orders, of `1024x64/256` and `4096x16/240`, written
  basis/target columns) have a basis of exactly 1 MiB and meet the shape conditions at every width
  measured, so the cost estimate decides their route and they are not counted as column-split
  shapes. Over all 20 cells the means are 1.02, 0.99 and 0.84. The floors stay. Numbers are in the
  pull request that added this line.
- The row-split code is this fork's own. Upstream was not measured.

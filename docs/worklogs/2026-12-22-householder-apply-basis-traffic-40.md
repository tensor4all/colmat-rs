# The block apply reads the basis once on deep targets (#40)

## Decisions

- **The column split's basis traffic grows with the task count.** Each column task runs both
  products against the whole `M x N` basis. A row task runs them against its own `M / tasks` rows,
  so each element of `V` is read by one task per product, whatever the task count. The row split
  instead pays one `N x K` partial of `V^H C` per task, summed before the triangular solve, and a
  `N x K` temporary that every task reads in the update.
- **Chosen by shape, with one size floor.** Rows are split when multiple tasks are used
  (`n_tasks > 1`), the basis is at least 1 MiB, the target has at least four rows per column, and
  the cost model says three sections pay. Otherwise the column split stays. The width is still
  `cost::par_width_time_upto`'s choice for the column split. The floor's table is beside
  `ROW_SPLIT_MIN_BASIS_BYTES`.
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
- **Rejected: no column split, team GEMM inside each product** (the GEMM shares its packed operand).
  On the issue's grid at 8T it gained up to 22% on `4096x256` and lost up to 15% on `c64` row-major
  `4096x64`, short of the row split in most cells.
- **Two-dimensional split for wide and square targets (2026-12-27).** For `M < 4K` the row split's
  partials cost more than the column split's repeated reads of `V`, so the row split does not
  cover those shapes. When the basis is at least 1 MiB, the existing three-section cost gate pays,
  and the task count exceeds the shape's column blocks `c`, the target is split into `r x c`
  row/column blocks. `c` is the smallest number of blocks whose width is at most `M / 4` (the row
  split's own four-rows-per-column depth floor), capped at `K`; `r = ceil(n_tasks / c)`. Each task
  computes its `N x (K / c)` partial for one row block and column block, the partials are summed
  over the row blocks and solved column by column, and each task updates its target block. Every
  element of `V` is read once per column block in each product, so `V` reads are bounded by `c`
  times the basis size per product (`2 * c` per call), independent of the task count; per-task `V`
  reads do not grow with the task count. At most `c` tasks keep the column split (where `c` covers the task count), and
  bases under 1 MiB stay on the column split because they remain cache-resident. The dispatch and
  cost model are the existing `cost::par_width_time_upto` and team tokens; no per-host constant
  was added. Rejected: packing `V` once into a plain contiguous shared buffer, which changes
  layout but leaves every column task reading the whole buffer; and a packed-panel GEMM API across
  `t4a-private-gemm-x86`/`t4a-gemm`, which is out of scope here.

## Verification conclusions and constraints

- `linalg::householder::gate_tests::block_apply_row_split_agrees_with_serial`,
  `block_apply_row_split_splits_top_triangle_agrees_with_serial` (`M / n_tasks < N`, including
  interior top-triangle slices, straddling slices, and `M == N`), and
  `block_apply_row_split_high_task_count_grid` check row-split results against the sequential
  result (both directions, both conjugations, both operand and temporary layouts, extents that do
  not divide evenly). The high-task-count test checks the predicate on issue #40's grid and calls
  `apply_row_split` directly at 32 and 64 tasks on smaller stand-in shapes with a four-thread team.
  This is route coverage, not 32T/64T runtime dispatch evidence.
- The earlier desktop microbenchmark (i9-13900HX, P-cores only, turbo off, `powersave` governor)
  is separate from the [#468 Evo microbenchmark](https://github.com/tensor4all/colmat-rs/pull/468)
  (`evo-w2`, eight Zen 5c cores, boost on, `performance` governor, `ebac4406` vs `0117c1ea`, before
  the partials zero-init fix). Neither is a campaign measurement: the boost-off Evo regression gate,
  the 64-core scaling curve, the OpenBLAS comparison and the `householder_apply` / tall `qr` /
  `svd` guard cells remain unverified.
- `linalg::householder::gate_tests::grid_split_bounds_basis_reads_by_shape` checks the schedule
  helper's column blocks and that `V` bytes read per call are bounded by the shape's column blocks
  (constant across task counts for a two-block shape) and per-task `V` bytes do not grow with the
  task count. `block_apply_grid_split_agrees_with_serial` checks the two-dimensional route against
  `Par::Seq` in both directions, both conjugations, both operand layouts and the row-major
  temporary on a four-thread team, and asserts the route counter was taken.
- The basis traffic is computed from the schedule, not read from hardware counters.
- **What remains.** Bases under 1 MiB still use the column split (they remain cache-resident),
  and wide/square targets at or below their shape's `c` tasks keep the column split. The
  two-dimensional split's speed on a quiet host, the 64-core scaling curve, the OpenBLAS comparison
  and the `householder_apply` / tall `qr` / `svd` guard cells remain unverified; no timing is
  claimed.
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

# The block apply reads the basis once on deep targets (#40)

## Decisions

- **The column split's basis traffic grows with the task count.** Each column task runs both
  products against the whole `M x N` basis. A row task runs them against its own `M / tasks` rows,
  so each element of `V` is read by one task per product, whatever the task count. The row split
  instead pays one `N x K` partial of `V^H C` per task, summed before the triangular solve, and a
  `N x K` temporary that every task reads in the update.
- **Chosen by shape, with one size floor.** Rows are split when the basis is at least 1 MiB, the
  target has at least four rows per column, every row task holds the `N` rows of the unit triangle,
  and the cost model says three sections pay. Otherwise the column split stays. The width is still
  `cost::par_width_time_upto`'s choice for the column split. The floor's table is beside
  `ROW_SPLIT_MIN_BASIS_BYTES`.
- **Unlike the row split dropped on 2026-10-28**
  ([record](2026-10-28-householder-apply-dispatch-and-row-split.md)), both products are split by
  rows (that one split the reduction only, and capped the column split at four tasks), and the
  partials are summed by the region that also solves, not by the caller alone.
- **Partials live in the calling thread's reusable panel**, so the public scratch functions are
  unchanged and a warm call allocates nothing.
- **Rejected: no column split, team GEMM inside each product** (the GEMM shares its packed operand).
  On the issue's grid at 8T it gained up to 22% on `4096x256` and lost up to 15% on `c64` row-major
  `4096x64`, short of the row split in most cells.

## Verification conclusions and constraints

- `linalg::householder::gate_tests::block_apply_row_split_agrees_with_serial` checks that the route
  is taken and matches the sequential result (both directions, both conjugations, both operand and
  temporary layouts, extents that do not divide evenly).
- Timings are a microbenchmark on one desktop host (i9-13900HX, P-cores only, turbo off, `powersave`
  governor), reported in the pull request. They are not a campaign measurement: the evo regression
  gate, the 64-core scaling curve, the OpenBLAS comparison and the `householder_apply` / tall
  `qr` / `svd` guard cells of the issue were not run.
- The basis traffic is computed from the schedule, not read from hardware counters.
- **What remains.** Targets with fewer than four rows per column, and bases under 1 MiB, still use
  the column split, so their `V` traffic still grows with the task count. A 2-D split would be the
  candidate there; unmeasured.
- **Forcing the row split on those shapes did not pay on an Apple M5 Max** (6 + 12 cores, loaded
  host, a scan and not a paired campaign comparison). Geometric mean of column / row time over 20
  cells: 1.02 at 2T, 0.99 at 8T, 0.84 at 16T. The floors stay. Numbers are in the pull request that
  added this line.
- The row-split code is this fork's own. Upstream was not measured.

# Region width cap at the measured dispatch anchor and cached cost scan (#513)

## Decisions

- **Cap repeated-section regions explicitly, not `par_width_time_upto`.** On
  `x86_64-avx512` the threadteam dispatch row is measured only through width 8;
  widths above it are a linear extrapolation. At 16 participants the cost model
  chose widths 13-16 for factorization, Householder and EVD regions, and the
  16-thread timings were slower than 4T and 8T. `max_region_width` stops at the
  measured width 8 for `x86_64-avx512`; the other host classes keep their
  previous one-doubling cap (`max_region_width` returns 12 on
  `aarch64-apple`/generic/scalar and 128 on `x86_64-avx2`, as on `main`).
  The cap is applied only by explicit region helpers:
  `par_width_time_upto_region`, `par_width_upto_region`, `par_width_region`,
  `par_width_team_region`, and `ParThreshold::Derived` (`region_width`). The
  call sites are the repeated-section factorization, Householder and EVD
  regions: partial-pivoting LU (already explicit on `main`), full-pivoting LU,
  column-pivoted QR, SVD bidiagonalisation, EVD tridiagonal/Hessenberg/
  divide-and-conquer secular roots and repairs, Cholesky Bunch-Kaufman/LDLT
  direct sites, Pfaffian, and the Householder factor upgrade, block apply and
  row-split gate. `par_width_time_upto`, `par_width_upto`, `par_width`,
  `par_width_team`, matvec/rank-update (`linalg/matmul`), `triangular_solve`,
  sparse matmul, triangular matmul and the GEMM kernel/tile routes stay
  uncapped as on `main`. This is the smallest blast radius that matches #513:
  the global `par_width_time_upto` cap of the previous head changed every
  caller and every host class and clamped custom dispatch rows on AVX-512.
- **Cap only the host class's default dispatch row.** The region helpers apply
  `max_region_width` only when the team's `DispatchCosts` equals
  `threadteam::DispatchCosts::host_default()`; a caller-supplied dispatch row
  (measured or synthetic) keeps its own pricing. This preserves the #497
  extreme-scale row-split guard and the dispatch-boundary tests, including
  flat custom rows that the earlier falling-row (`d(capped + 1) < d(capped)`)
  exemption still clamped.
- **Read the team dispatch row once per width decision.** `par_width_team`
  already copies `DispatchCosts` once for the pay-floor check; the width scan
  now prices widths from that copy when the team has no multi-node term instead
  of calling `team.dispatch_cost` per candidate width. This cuts the fixed cost
  of every gate on a 16-participant team and leaves the chosen widths unchanged
  (verified against threadteam 0.7.3 `DispatchCosts`/`Exec::dispatch_cost` by
  the cross-provider review).
- **Let a large block Householder apply pass the cap** (`cost::block_apply_width`,
  added after the evo2 rows of `335fb5f7`). The apply opens one section, not
  repeated ones, so what decides its width is the work and the memory each task
  gets. The uncapped width is allowed while every task keeps 32 us of estimated
  work (`BLOCK_APPLY_WIDE_SHARE_NS`) and, when the target's columns are not
  contiguous, 128 bytes of each row (`BLOCK_APPLY_ROW_CHUNK_BYTES`). See "The
  `householder_apply` loss at 16 threads" below.
- Rejected: capping all callers in `par_width_time_upto`; capping only when the
  row falls at `capped + 1` (still clamps flat custom rows such as the
  Householder boundary test); raising the per-task constant or changing the
  objective (#280 showed a fixed 1.5 us per-task term over-narrows 4T/8T and
  regresses `lu c64 512` and `gemm f64 128`).

## The `householder_apply` loss at 16 threads

evo2 (quiet host, `460d103b` before, `335fb5f7` after) measured the column-major
`householder_apply f64 1024x64` at 0.0670 -> 0.0739 ms (+10.4 %, job 10454, six
rounds per side, ranges disjoint; +8.8 % in the first campaign). The row-major
cell of the same shape went the other way, 0.0918 -> 0.0651 ms (-29 %), and
row-major `qr f64 1024x64` 0.744 -> 0.555 ms (-25 %)
([rows](https://github.com/tensor4all/faer-benchmark/tree/main/data/probes/p371.1-colmat518)).

The gate trace (`par-trace`, 16-member team, `x86_64-avx512`) gives the width of
the column split, for a target of 64 columns:

| apply (basis, order) | estimate | `460d103b` | `335fb5f7` | repaired |
| --- | --- | --- | --- | --- |
| 1024x64, column-major | 598 us | 16 | 8 | 16 |
| 1024x64, row-major | 598 us | 16 | 8 | 8 |
| 1024x16 (a thin-`Q` block), column-major | 173 us | 15 | 8 | 8 |
| 1024x16 (a thin-`Q` block), row-major | 173 us | 15 | 8 | 8 |

The cached dispatch scan is not the cause: it does not change a width, and at 4
and 8 threads, where the cap cannot bind, the three revisions choose the same
widths.

Doubling the tasks at the same work and the same columns per task as 8 -> 16 has
in the real cell (a target of 32 columns, 4 -> 8 threads, Ryzen AI 9 HX 470,
CPUs 4-11, shared host, boost on, median of the five per-process medians, a scan
and not a campaign):

| basis, order | 4 tasks | 8 tasks | ratio |
| --- | --- | --- | --- |
| 1024x64, column-major | 73.9 us | 54.5 us | 0.74 |
| 1024x64, row-major | 48.8 us | 37.8 us | 0.77 |
| 1024x16, column-major | 16.7 us | 11.7 us | 0.70 |
| 1024x16, row-major | 23.9 us | 31.4 us | 1.31 |

What this supports, and what it does not:

- A task of the row-major target owns 4 columns, 32 bytes of each row, so two
  tasks write every cache line. That the row-major losses come from this sharing
  is a hypothesis; no cache counter was read.
- The 32 us share is a choice between the two evo2 cases (37 us per task lost
  under the cap, 11 us in a thin `Q` gained), not a measured crossover. The
  thin-`Q` gain is inferred from the whole `qr` cell, which also contains the
  factorization; the local scan does not show a column-major loss at 11 us.
- Removing the cap from the block apply altogether was rejected: it would give
  back the row-major gain above.

## Blast radius

- On `x86_64-avx512` default-row teams, repeated-section regions above width 8
  are capped to 8. This includes full-pivoting LU, column-pivoted QR, SVD
  bidiagonalisation, EVD, Cholesky direct sites, Pfaffian and Householder
  regions that were uncapped on `main` (partial-pivoting LU was already capped
  by `max_region_width`, at 16 before and 8 now).
- On the other host classes the `max_region_width` values are unchanged from
  `main` (12 on `aarch64-apple`/generic/scalar, 128 on `x86_64-avx2`); the new
  explicit call sites apply that same cap to the repeated-section regions,
  which can bind on `aarch64-apple` teams wider than 12. Teams with custom
  dispatch rows are not capped.
- Non-factorization callers (`matvec_rowmajor`/`matvec_colmajor`, `rank_update`,
  `triangular_solve`, sparse matmul, triangular matmul, GEMM) keep their
  previous widths on every host class.

## Verification conclusions and constraints

- Tested on an `x86_64-avx512` host (`evo-w12`, AMD Ryzen AI 9 HX 470, 12
  CPUs, rustc 1.99.0):
  - `cargo test --profile ci -p colmat --lib`: 1200 passed, 0 failed, 207
    ignored, including the four tests that failed at the previous head
    (`linalg::householder::gate_tests::upgrade_factor_deep_reduction_dispatch_boundary`,
    `linalg::matmul::tests::matvec_colmajor_reduction_charge_keeps_the_product_on_the_caller`,
    `linalg::matmul::tests::matvec_colmajor_falls_back_to_a_narrower_row_split`,
    `linalg::matmul::tests::matvec_colmajor_parallel_tree_and_row_chunk_reductions`)
    and `utils::cost::tests` (33 passed).
  - `cargo clippy --profile ci -p colmat --lib -- -D warnings`: clean.
  - `rustfmt --check` on the changed hunks: clean (the files have pre-existing
    stable-vs-nightly formatting drift on `main`).
- The new unit test `par_width_region_caps_the_default_row_only` asserts that a
  default-row team chooses exactly `max_region_width`, that
  `par_width_time_upto` and `par_width_team` stay uncapped, and that a custom
  row falling past the cap stays uncapped.
- Earlier simulation on `minisforum-w5` (Intel i9-13900HX, AVX2 host class,
  shared host, pinned to CPUs 0-15, 15 repetitions after 3 warmups, medians):
  a temporary probe from the previous head used the `x86_64-avx512` rates and
  dispatch row as a width-model simulation; the absolute times are not evo2 or
  AVX-512 hardware numbers and do not exercise the new default-row-scoped cap
  on an AVX-512 host. Its recorded 16T vs 4T before -> after values were:
  `householder_apply f64 1024x64` 0.318 -> 0.167 ms (4T 0.237),
  `qr f64 1024x64` 1.466 -> 1.225 ms (4T 1.275),
  `lu c64 1024x64` 0.816 -> 0.784 ms (4T 0.814),
  `lu f64 64x1024` 0.182 -> 0.144 ms (4T 0.164),
  `svd_values c64 512` 45.1 -> 45.0 ms (4T 50.5),
  `eigh f64 64` 0.271 -> 0.256 ms (4T 0.231; still 1.11x, the D&C join widths
  are not region-width gated); row-major `qr_factor f64 1024x64`
  0.730 -> 0.735 ms (copy-bound, unchanged), `qr f64 1024x64`
  1.080 -> 0.927 ms, `lu c64 1024x64` 0.957 -> 0.930 ms,
  `lu f64 64x1024` 0.204 -> 0.159 ms, `householder_apply f64 1024x64`
  0.199 -> 0.143 ms. Tiny GEMM (`64x64x64 f64`, `32x32x32 c64`) used width 4
  at both 4T and 16T with a residual ~9 % 16T overhead on that shared host.
  No timing claim is made for the revised cap here.
- Repair of the block apply (`evo-w9`, Ryzen AI 9 HX 470, rustc 1.96.0):
  `cargo test --profile ci -p colmat --lib` 1202 passed, 0 failed, 207 ignored;
  clippy with `-D warnings` clean. `block_apply_width_of_the_evo2_cells` pins the
  widths of the table above on an `x86_64-avx512` host, and
  `block_apply_width_passes_the_cap_for_large_shares_only` the rule on every
  class. **The 16-thread time of the repair is not measured**: the slot is bound
  to 8 CPUs, where 16 members only measure the scheduler. Pending on `evo2`:
  `householder_apply f64 1024x64`, 16 threads, `460d103b` against the new head,
  with the row-major cell and `qr f64 1024x64` in both orders as guards.
- Not examined: the cap also holds large regions at 8 (at `335fb5f7` a
  `4096x256` block apply was 8 wide at 16 threads, 16 on `main`; the repair
  returns it to 16). The LU trailing update went from 16 to 8 by the same cap,
  and the evo2 grid of this PR has no LU above `1024x64`.
- Quiet-host `evo2` before/after rows of the repair remain pending from the bench lead;
  upstream faer was not measured. Full workspace integration tests and
  doctests were not run.

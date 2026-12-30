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
- Rejected: capping all callers in `par_width_time_upto`; capping only when the
  row falls at `capped + 1` (still clamps flat custom rows such as the
  Householder boundary test); raising the per-task constant or changing the
  objective (#280 showed a fixed 1.5 us per-task term over-narrows 4T/8T and
  regresses `lu c64 512` and `gemm f64 128`).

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
- Quiet-host `evo2` before/after rows remain pending from the bench lead;
  upstream faer was not measured. Full workspace integration tests and
  doctests were not run.

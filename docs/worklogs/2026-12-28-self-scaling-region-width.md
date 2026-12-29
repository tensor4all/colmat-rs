# Region width cap at the measured dispatch anchor and cached cost scan (#513)

## Decisions

- **Cap `par_width_time_upto` at `max_region_width`.** On `x86_64-avx512` the
  threadteam dispatch row is measured only through width 8; widths above it are
  a linear extrapolation. At 16 participants the cost model chose widths 13-16
  for factorization, Householder and EVD regions, and the 16-thread timings were
  slower than 4T and 8T. `max_region_width` now stops at the measured width 8
  for `x86_64-avx512`; the other host classes keep their previous one-doubling
  cap. `par_width_time_upto` (which also backs `par_width_time`, `par_width`,
  `par_width_upto` and `ParThreshold::Derived`) applies the cap, while the
  direct `par_width_team` calls of the GEMM kernel and tile routes stay uncapped
  as before.
- **Read the team dispatch row once per width decision.** `par_width_team`
  already copies `DispatchCosts` once for the pay-floor check; the width scan
  now prices widths from that copy when the team has no multi-node term instead
  of calling `team.dispatch_cost` per candidate width. This cuts the fixed cost
  of every gate on a 16-participant team and leaves the chosen widths unchanged.
- Rejected: raising the per-task constant or changing the objective. The #280
  record already showed a fixed 1.5 us per-task term over-narrows 4T/8T and
  regresses `lu c64 512` and `gemm f64 128`; this change leaves every width at
  or below the measured anchor, and therefore 4T/8T, unchanged.

## Verification conclusions and constraints

- Local host: minisforum-w5, Intel i9-13900HX, 24 logical CPUs, AVX2 host class
  (no AVX-512), shared host, process pinned to CPUs 0-15, 15 repetitions after
  3 warmups, medians. A temporary probe ran the affected kernels on a held
  team at 4T and 16T. Because the host is AVX2, the comparison used the
  `x86_64-avx512` rates and dispatch row (the evo2 host class) as a width-model
  simulation; the absolute times are not evo2 numbers.
  - `x86_64-avx512` model, 16T vs 4T before -> after:
    `householder_apply f64 1024x64` 0.318 -> 0.167 ms (4T 0.237),
    `qr f64 1024x64` 1.466 -> 1.225 ms (4T 1.275),
    `lu c64 1024x64` 0.816 -> 0.784 ms (4T 0.814),
    `lu f64 64x1024` 0.182 -> 0.144 ms (4T 0.164),
    `svd_values c64 512` 45.1 -> 45.0 ms (4T 50.5),
    `eigh f64 64` 0.271 -> 0.256 ms (4T 0.231; still 1.11x, the D&C join
    widths are not region-width gated).
    The 4T medians are unchanged within noise by the cap.
  - Row-major (`c`) variants improved at 16T with the same cap:
    `qr_factor f64 1024x64` 0.730 -> 0.735 ms (copy-bound, unchanged),
    `qr f64 1024x64` 1.080 -> 0.927 ms,
    `lu c64 1024x64` 0.957 -> 0.930 ms,
    `lu f64 64x1024` 0.204 -> 0.159 ms,
    `householder_apply f64 1024x64` 0.199 -> 0.143 ms.
  - Tiny GEMM (`64x64x64 f64`, `32x32x32 c64`) uses width 4 at both 4T and 16T;
    the scan caching reduced the gate cost, but a residual ~9 % 16T overhead
    on this shared host remains. The evo2 rows are pending from the bench lead.
- The new unit test `par_width_time_upto_stays_within_max_region_width` checks
  the cap with a custom dispatch row that makes a width past the cap cheapest;
  `utils::cost::tests` (33 tests) passes. The repository's evo2 quiet-host
  before/after rows remain unverified here; upstream faer was not measured.

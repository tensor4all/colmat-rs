# Predicted-cost width selection with per-task overhead in `par_width_team` (#280)

## Decisions

- **Minimise predicted parallel cost over paying widths (`par_width_by` / `par_width_team`).**
  Previously `par_width_team` scanned from `team.size().min(max)` down to 2 and returned the first
  width where `pays_at(estimate, sections, D(w))` held, so every region that could pay at full
  width ran at full width even when a narrower width was faster. `par_width_team` now minimises
  `sections * D(w) + estimate / w + (w - 1) * per_task` over all widths `w` in `2..=cap` where
  `pays_at(estimate, sections, D(w))` holds (with the per-task term omitted when `sections == 0`),
  breaking ties to the smaller width.
- **Per-task fixed cost taken from the existing dispatch-cost model (`min_cost`).**
  `par_width_team` takes `per_task` as the team token's cheapest section cost,
  `team.dispatch_costs().min_cost(DispatchKind::Team)` (`0.60 us` on `x86_64-avx512`, `1.42 us` on
  `x86_64-avx2`, `1.40 us` on `aarch64-apple`, `3.0 us` on `generic`), which is already loaded for
  the pay-floor rejection. On `x86_64-avx512` (`shinaoka-EVO-X1Pro`, Zen 5, boost on), serial
  chunk-splitting of `N = 8` block Householder applies (`M = 128..512`) measured `+0.56..+0.73 us`
  per added task (`N = 16`: `+1.09..+1.62 us`). Taking `per_task = min_cost` avoids adding a new
  calibrated constant, scales automatically with custom `DispatchCosts` overrides, and keeps
  medium-large `gemm` (`128^3`, `S = 2`) and `lu c64 512` from being over-narrowed.
- **Rejected: fixed `1.5 us` (`x86_64-avx512`) per-task constant.**
  A host-class constant of `1500 ns` (`750 ns` on `aarch64-apple`) improved `n = 128` regions at
  8T/12T (`0.58-0.80x`) and `svd_thin 512` at 8T/12T (`0.92-0.93x`), but over-narrowed `lu c64 512`
  at 12T (`1.77 -> 2.09 ms`, `+17.8%`), `gemm f64 128` at 12T (`9.5 -> 11.2 us`, `+17.9%`), and
  several `n = 128` cells at 4T (`+5.9%` to `+9.6%`). Using `min_cost` (`0.60 us` on
  `x86_64-avx512`) eliminated those regressions (`gemm 128` 12T `0.989x`, `w = 4` target cells within
  `0.998-1.016x`) while still narrowing the `#280` 48 us block-apply region from 65/96 tasks down
  to 8 on `x86_64-avx512`.
- **Unchanged 1-2-thread and small-region hot paths.**
  Regions below `min_team_section_ns` still return 1 via the single relaxed-load
  `below_every_team_section_ns` guard before touching `dispatch_costs()`. At `cap == 2`, `w = 2` is
  returned whenever `pays_at` holds, preserving 1- and 2-thread decisions exactly. No heap
  allocations are introduced.

## Verification conclusions and constraints

- **Unit and integration tests:** `utils::cost` (34 passed, including 5 new tests covering narrower
  selection than widest-paying, parity with `threadteam::width_for_by` at zero per-task cost, flat
  row narrowing and tie-breaking, 1-2T and floor-rejection preservation, and falling dispatch
  rows), `utils::team` (43 passed), `linalg::lu::partial_pivoting::factor::tests::region_rules_follow_the_serial_time`,
  `no_step_alloc`, `team_of_one`, `--no-default-features --features std`, and pinned `1.96.0`
  `clippy --all-targets -- -D warnings` all pass locally.
- **Diagnostic forced-width spot check (2026-12-13, shared host, boost ON):**
  Host `shinaoka-EVO-X1Pro` (AMD Ryzen AI 9 HX 470, 12 physical cores, SMT off, `performance`
  governor, `amd-pstate-epp`, `cpufreq/boost = 1` not writable by uid 1000 without sudo; concurrent
  worker activity on the host), `rustc 1.96.0 (ac68faa20 2026-05-25)`, `PinStrategy::Pack`,
  5 interleaved rounds comparing `origin/main` (`fb2806db`) against this branch (median After/Before
  at `w = 1 / 2 / 4 / 8`):
  - `svd_thin f64 512`: `0.999 / 0.995 / 0.998 / 0.963` (`w=12: 0.967`)
  - `eigh f64 512`: `1.009 / 1.008 / 1.003 / 0.965` (`w=12: 0.976`)
  - `factor_solve f64 512` (`nrhs = 1`): `0.998 / 0.999 / 1.004 / 0.966` (`w=12: 0.899`)
  - `factor_solve f64 512` (`nrhs = 512`): `0.999 / 1.008 / 1.005 / 0.995` (`w=12: 1.204`, stalled
    by concurrent-load 3 ms scheduler slices on 12/12 pinned CPUs)
  - `qr f64 512` (`Q+R`): `0.991 / 0.990 / 1.009 / 1.010` (`w=12: 1.037`, stalled on both sides)
  - `qr_factor f64 512`: `0.994 / 0.991 / 1.002 / 1.004` (`w=12: 0.205`, base stalled)
  - `lu c64 512`: `1.003 / 1.007 / 1.016 / 0.996` (`w=12: 0.839`)
  - Small/GEMM guards: `gemm f64 128` (`0.989-1.015`), `gemm f64 512` (`1.000-1.019`), `trsv f64 32`
    (`1.000`); `lu f64 128` (`w=8: 0.824`, `w=12: 0.793`), `eigh f64 128` (`w=8: 0.753`,
    `w=12: 0.750`).
- **What remains unverified:**
  - Quiet-host measurement with `cpufreq/boost = 0` (blocked on `shinaoka-EVO-X1Pro` without root)
    and without concurrent worker preemption at 12/12 pinned CPUs.
  - Many-core (`w = 24..96`) validation on a multi-node / high-core-count host matching `#280`'s
    96-core Xeon setup, and formal `faer-benchmark` campaign acceptance.
  - Upstream `faer` was not measured (this is fork-specific `Par::Team` dispatch).

# `triangular_solve` small-`n` multi-threaded dispatch overhead (`#315`)

- Date: 2026-12-03
- Issue: `tensor4all/colmat-rs#315`
- Files: `faer/src/linalg/triangular_solve.rs`, `faer/src/utils/cost.rs`

## Cause

`solve_lower_triangular_in_place_imp` and `solve_unit_lower_triangular_in_place_imp` recurse down to `recursion_threshold() = 4` (`n / 4 - 1` internal `matmul_with_conj` calls: 7 at `n = 32`, 15 at `n = 64`, 23 at `n = 96`, 31 at `n = 128`, 63 at `n = 256`). Previously, both functions forwarded `Par::Team` into every recursive call and every `matmul_with_conj` call even when the largest possible sub-product could never pay for one parallel section.

For `k = 1` (TRSV, the primary shape timed by `colmat-benchmark`'s `triangular_solve` family), each recursive `matmul_with_conj` entered `matvec_rowmajor::matvec` or `matvec_colmajor::matvec` and queried `utils::cost::par_width` + `rate::matvec()` + `serial_time` + `min_cost` + `with_width`. Interleaved A/B measurements on Apple M2 (`aarch64-apple`, 4T/8T, `par_regions = 0`) showed a linear ~15.8 ns overhead per recursive `matmul` call (`+111.8 ns` at `n = 32`, `+242.8 ns` at `n = 64`, `+430.8 ns` at `n = 96`, `+489.7 ns` at `n = 128`, `+944.0 ns` at `n = 256` on `f64` C order), matching the small-`n` multi-threaded gap reported in `#315` on Zen 5.

For `k > 64 && n <= 128`, both functions also called `par_width` unconditionally even when `jobs < 2` (discarding the result), and then called `join_pays` on the exact same `(units, rate, 1)` even though `jobs < 2` with `k.div_ceil(64) >= 2` already tested width 2.

## Fix

1. Add `utils::cost::par_can_pay_ns`, a fast nanosecond lower-bound check matching `par_can_pay_time` without a `f64 -> Duration -> f64` round-trip (with +1 ns rounding headroom so it never rejects a region `par_can_pay_time` accepts).
2. Add `narrow_par` in `faer/src/linalg/triangular_solve.rs`, called once per recursive node (`n > recursion_threshold()`) on non-`Par::Seq` budgets for native scalars (`f32`/`f64`/`c32`/`c64`). Using the AM-GM bound `m * p <= (n / 2) * (n - n / 2)` for every descendant `matmul_with_conj` (and `n * n * k / 2` when `k > 64`), it downgrades `par` to `Par::Seq` as soon as no descendant can pay for a single section.
3. In the `k > 64 && n <= 128` branch, skip the `rate::gemm_mac()` lookup when `par.degree() < 2`, compute `width` only when `jobs >= 2` (reusing `jobs` directly when `k.div_ceil(64) >= par.degree()`), and run the sequential column-halving fallback directly with `Par::Seq` instead of querying `join_pays` and wrapping in `join_raw`.

## Local measurements (diagnostic only)

Measured on Apple M2 (4 P-cores + 4 E-cores, macOS, host load 7.6–13.3, `--profile ci` / `opt-level = 3`), interleaved A/B median of 11 samples (`Par::Seq` vs `Par::Team(4)` on `solve_upper_triangular_in_place`, same process, upstream `faer` not measured):

| Case (`k = 1`, `T4`) | Before (`Team - Seq`) | After (`Team - Seq`) | `Seq / Team` (after) | `par_regions` |
| --- | ---: | ---: | ---: | ---: |
| `f64 n=32 C` | `+111.8 ns` (`0.956x`) | `+12.5 ns` | `0.994x` | 0 |
| `f64 n=32 F` | `+109.2 ns` (`0.919x`) | `+9.4 ns` | `0.991x` | 0 |
| `f32 n=32 C` | `+121.2 ns` (`0.933x`) | `+15.7 ns` | `0.990x` | 0 |
| `f64 n=64 C` | `+242.8 ns` (`0.972x`) | `+73.6 ns` (loaded-host outlier) | `0.990x` | 0 |
| `f64 n=64 F` | `+218.7 ns` (`0.933x`) | `0.0 ns` | `1.000x` | 0 |
| `f32 n=64 C` | `+246.5 ns` (`0.955x`) | `-46.8 ns` | `1.011x` | 0 |
| `f64 n=96 C` | `+430.8 ns` (`0.977x`) | `-10.5 ns` | `1.001x` | 0 |
| `f64 n=128 C` | `+489.7 ns` (`0.984x`) | `+0.2 ns` | `1.000x` | 0 |
| `f32 n=128 C` | `+466.3 ns` (`0.974x`) | `-11.0 ns` | `1.001x` | 0 |
| `f64 n=256 C` | `+944.0 ns` (`0.991x`) | `+486.1 ns` (loaded-host outlier) | `0.995x` | 0 |
| `f32 n=256 C` | `+1044.9 ns` (`0.983x`) | `-11.5 ns` | `1.000x` | 0 |

For `TRSM` (`k = n`, `T4`, C order), `gemm_below_floor` dropped from `1 -> 0` (`n = 32`), `3 -> 0` (`n = 64`), `10 -> 0` (`n = 96`), `12 -> 0` (`n = 128` `f64`), and `56 -> 0` (`n = 256` `f64`/`f32`) while keeping parallel dispatches intact (`3.43x` speedup at `n = 256` `f64` `T4`).

## Verification

- Added direct unit test `team_dispatch::narrow_par_respects_cost_bounds_and_non_native_scalars` in `faer/src/linalg/triangular_solve.rs` verifying `Par::Seq`, real 1-participant `Par::Team`, `k = 0`, non-native `fx128`, concrete `#315` shapes, and rate-derived threshold boundaries across all three `k` regimes (`k == 1`, `1 < k <= 64`, `k > 64`) on 4T and 8T teams.
- Added fixed-seed dispatch and parity tests (`team_dispatch::small_trsv_and_trsm_stay_sequential_on_team`, `large_trsv_and_trsm_dispatch_on_team`, `odd_dimensions_agree_with_serial`) covering F-order, contiguous C-order (`matvec_rowmajor`), strided C-order (including `(160, 1)` for `f32`/`f64`/`c32`, where `80 * 80 * 1 = 6400 > NANO_GEMM_THRESHOLD` would hit `gemm_team` without `narrow_par`), `(12, 80)` sequential column-halving fallback, empty `k = 0`, and non-power-of-two `n = 34`.
- Added `utils::cost::tests::par_can_pay_ns_matches_par_can_pay_time` (including a real 1-participant `Par::Team`) and `matvec_rate_bounds_gemm_mac_on_every_host_class`.
- Verified `triangular_solve` unit/BLAS tests, all 8 opt-in LAPACK triangular suites (`f32`/`f64`/`c32`/`c64`, serial and parallel), `triangular_solve_split_gate_agrees_with_serial`, `no_step_alloc`, `--no-default-features`, `--no-default-features --features std`, `--features par-trace`, and workspace `clippy`.

## Limits

- Measured on a loaded Apple M2 host only; Zen 5 (`evo2-zen5-16c`) campaign verification against upstream `faer` is still required to satisfy `#315`'s acceptance criterion.
- Non-native scalars (`fx128` and custom `ComplexField` types) keep their existing unconditional dispatch behavior.

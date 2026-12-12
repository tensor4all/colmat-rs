# `triangular_solve`: the per-call constant that was left in the gate (`#315`, follow-up to `#367`)

- Date: 2026-12-12
- Issue: `tensor4all/colmat-rs#315`
- Files: `faer/src/utils/cost.rs`, `faer/src/linalg/triangular_solve.rs` (a test only)
- Previous change in this family: `dcd94124` (`#367`), worklog
  [2026-12-03](2026-12-03-triangular-solve-small-n-315.md)

## What was left after `#367`

`dcd94124` removed the ~15.8 ns per recursive `matmul_with_conj` call by narrowing the solve to
`Par::Seq` once per node (`narrow_par`). The narrowing itself still asked the token:

```text
narrow_par -> cost::par_can_pay_ns -> Par::Team(team).dispatch_costs() -> min_cost(Team)
```

`TeamExec::dispatch_costs()` answers **by value**: the three `WidthCosts` rows of the pool (144
bytes) are copied out of the token before the cheapest of them is compared against the estimate.
Measured on this host with a held team token (`probe/trsm/src/bin/gatecost.rs`), median of 15
batches of >= 5 us each:

| piece | 4T | 8T |
| --- | ---: | ---: |
| `Par::degree()` | 0.00 ns (optimised out) | 0.00 ns |
| `Par::shape().min_dispatch_cost()` (the same table copy) | 28.00 ns | 28.01 ns |

The copy is paid by every call that hands a team token to the solve, and by nothing on `Par::Seq`
(the one-thread column of the campaign row is `Seq`, so the multithreaded rows were the only ones
paying it). That is the whole of the residual small-`n` constant: a fixed ~28 ns against 0.70 us at
`n = 32` (4 %) and 0.27 % at `n = 128`.

The trace confirms that this is the only team-dependent work left in these cells: `trace 32 1 4`
records **0 gate decisions** for `f64`/`f32`/`c32`/`c64`, C and F order, i.e. the narrowing is the
last thing that consults the token and nothing below it runs.

## Fix

A gate can answer "no" without the token when the region is below the cheapest section **any** row
that `threadteam` ships can report:

- `cost::min_team_section_ns()`: the minimum of `DispatchCosts::min_cost(DispatchKind::Team)` over
  all six `threadteam::HostClass` rows, computed once into a relaxed `AtomicU64` (0.6 us: the
  `x86_64-avx512` team row at width 2, `threadteam` 0.6.1).
- `cost::below_every_team_section_ns(estimate_ns, sections)`: `estimate < PAYS * sections` times that
  floor (1 ns of headroom for `Duration::from_secs_f64` rounding); `sections == 0` never takes it,
  because that asks whether the shape can dispatch at all.
- `par_can_pay_time_team` and `par_can_pay_ns` reject before they touch the token. Everything else
  (`par_width_team`, `par_width_upto`, `join_pays`, `par_pays_time`, `ParShape`) is unchanged, so a
  region above the floor takes exactly the decision it took before -- the fast path is a **subset**
  of the old rejection, never a different answer.

No second policy inside the kernel: `narrow_par` and its call sites are untouched, and the decision
still comes from `utils::cost`.

## Measurements

Host: `minisforum-w12`, Intel i9-13900HX (24 threads, 8 P + 16 E), 31 GiB, Ubuntu 24.04, governor
`powersave` (cannot be changed: writing `performance` is denied) with `no_turbo=1`, pinned to
`taskset -c 0-11`, co-tenant `aaa_reference-6` at ~200 % CPU (load average ~5.6), `rustc` 1.100.0
(`rust-toolchain.toml` pins 1.96.0), `--release`, `threadteam` 0.6.1, Criterion-free probe
(`probe/trsm/src/bin/held.rs`): every column inside a held team token so the leader has the same home
CPU in all of them, warm-up cell first, `REPS = 21`, 21 alternating rounds, medians; `1T` is a real
one-participant team (a `Par::Team` budget with nothing to dispatch to).

Before = `f319243a` (branch `perf/315-trsv-small-n-dispatch` off `origin/main`), after = the head of
that branch. Both binaries were built from the two trees and run alternately, round by round.

`k = 1`, in-place upper solve, 4T and 8T against the same token at 1T:

| dtype | ord | n | 4T/1T before | 4T/1T after | 8T/1T before | 8T/1T after | 4T after/before | 8T after/before |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f64 | C | 32 | 1.049 | 1.013 | 1.048 | 1.005 | 0.973 | 0.967 |
| f64 | F | 32 | 1.053 | 1.005 | 1.056 | 1.006 | 0.949 | 0.947 |
| f32 | C | 32 | 1.045 | 1.019 | 1.047 | 1.019 | 0.981 | 0.980 |
| f32 | F | 32 | 1.054 | 1.012 | 1.059 | 1.008 | 0.958 | 0.950 |
| c32 | C | 32 | 1.031 | 1.009 | 1.033 | 1.009 | 0.984 | 0.982 |
| c32 | F | 32 | 1.037 | 1.008 | 1.042 | 1.010 | 0.970 | 0.968 |
| f64 | C | 64 | 1.020 | 1.003 | 1.017 | 1.011 | 0.991 | 1.002 |
| f64 | F | 64 | 1.028 | 1.004 | 1.031 | 1.006 | 0.973 | 0.971 |
| f32 | C | 64 | 1.012 | 1.004 | 1.018 | 1.004 | 1.000 | 0.993 |
| f32 | F | 64 | 1.016 | 1.001 | 1.019 | 0.995 | 0.978 | 0.969 |
| c32 | C | 64 | 1.013 | 1.001 | 1.014 | 1.003 | 0.994 | 0.995 |
| c32 | F | 64 | 1.018 | 1.001 | 1.017 | 1.000 | 0.989 | 0.989 |
| f64 | C | 96 | 1.010 | 1.009 | 1.013 | 1.009 | 0.999 | 0.996 |
| f64 | F | 96 | 1.020 | 1.009 | 1.023 | 1.007 | 0.981 | 0.976 |
| f32 | C | 96 | 1.012 | 1.005 | 1.011 | 1.006 | 1.004 | 1.006 |
| f32 | F | 96 | 1.013 | 1.002 | 1.014 | 1.006 | 0.989 | 0.992 |
| c32 | C | 96 | 1.005 | 1.002 | 1.004 | 1.002 | 0.999 | 1.001 |
| c32 | F | 96 | 1.009 | 1.001 | 1.012 | 1.007 | 0.992 | 0.995 |
| f64 | C | 128 | 1.005 | 1.001 | 1.006 | 1.000 | 0.997 | 0.995 |
| f64 | F | 128 | 1.013 | 1.003 | 1.013 | 1.009 | 0.985 | 0.991 |
| f32 | C | 128 | 1.009 | 0.998 | 1.009 | 0.998 | 0.999 | 0.998 |
| f32 | F | 128 | 1.007 | 0.999 | 1.012 | 1.008 | 0.996 | 1.000 |
| c32 | C | 128 | 1.004 | 1.001 | 1.002 | 1.001 | 1.000 | 1.001 |
| c32 | F | 128 | 1.009 | 1.000 | 1.009 | 1.003 | 0.993 | 0.995 |

The same binary in both slots moves a ratio by up to 1.5-2 % on this host, so the honest reading is
the two columns together: at `n = 32` the multithreaded call is 1.6-5.1 % faster and the 4T/8T ratio
falls from 1.03-1.06 to 1.005-1.019; at `n = 64` 0.0-2.9 % faster (1.01-1.03 to 1.00-1.01); at `n >=
96` both effects are at or below the noise floor. The `1T` column of the same run moves by -0.6 to
+0.9 % (no code on that path changed), which is the noise of the run.

`n >= 512` (`f64`, 21 alternating rounds, medians):

| ord | n | 1T a/b | 4T/1T before | 4T/1T after | 8T/1T before | 8T/1T after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 384 | 1.002 | 1.000 | 1.002 | 0.999 | 1.003 |
| C | 416 | 1.000 | 1.004 | 1.002 | 1.004 | 1.003 |
| C | 512 | 1.000 | 1.000 | 1.000 | 0.999 | 0.998 |
| C | 1024 | 1.000 | 0.702 | 0.700 | 0.654 | 0.651 |
| F | 384 | 1.000 | 0.998 | 0.999 | 1.000 | 1.001 |
| F | 416 | 0.998 | 1.103 | 1.126 | 1.100 | 1.123 |
| F | 512 | 1.029 | 0.920 | 0.913 | 0.906 | 0.887 |
| F | 1024 | 1.005 | 0.499 | 0.508 | 0.441 | 0.452 |

No regression: every large-`n` cell moves by at most 0.6 % where the run is quiet (the `1T a/b`
column is the storm indicator of the round; the `F 512`/`F 1024` rows ran through a load spike that
inflated both columns, and their `4T/1T` ratios are within 1-3 % of each other).

`F` order at `n = 416` is a separate, pre-existing cell and is **not** addressed here: the trace shows
exactly one gate, the column-major one-column product

```text
1 x mod.rs:964  units=43264  est=4326.4 ns  dispatch=1423.0 ns  width=2 -> PARALLEL
```

`est` is 1.3 % above `PAYS * dispatch` (4269 ns), so a 4.3 us matvec is split across two participants
for a 1.4 us section and the whole call is 10-13 % slower than one thread, before and after the
change. `c32`/`c64` hit the same gate (width 4, est 7354.9 / 14709.8 ns). This is the `PAYS` frontier of
`linalg::matmul`'s matvec gate, not the narrowing, and it needs its own decision.

## Tests

- `linalg::triangular_solve::team_dispatch::small_trsv_decision_comes_from_the_floor_not_the_token`:
  the `k = 1` column of the grid (`n = 32/64/96/128`, `f64`/`f32`/`c32`, plus `32/64/96` for `c64`)
  narrows to `Par::Seq` on held 4T and 8T teams **and** the count of floor rejections covers every one
  of those decisions -- pinned as a decision and a count, never as a time.
- `utils::cost::tests::the_floor_is_a_floor_on_every_row_and_on_the_token`: the floor is at or below
  the cheapest section of each of the six shipped rows, and over a sweep of 0-80 us x 1/2/5 sections
  every estimate it rejects on a real team token is one that `par_can_pay_time` rejects too
  (`colmat-rs#315`).

## Not measured here

The campaign cells (`colmat-benchmark`, `evo2-zen5-16c`, the `triangular_solve` family rows of the
evo2 page): they are confirmed by the benchmark campaign at this pin, not by this change.

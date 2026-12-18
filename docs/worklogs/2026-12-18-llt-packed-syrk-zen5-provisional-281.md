# Packed f64 SYRK on a Zen 5 host: route assertions pass, timings are provisional (#281)

Follows [`2026-12-16-x86-gemm-llt-host-tuning.md`](2026-12-16-x86-gemm-llt-host-tuning.md) (#281's
benchmark-only route, PR #425). Nothing in the library changes here.

**These timings are not acceptance data.** They were taken with `cpufreq/boost = 1`, which a worker
cannot change on this host, so they cannot support the Zen 5 production decision #281 asks for. They
are recorded because the run was made, so that the next attempt starts from what this one
established.

## Host state

| item | value |
| --- | --- |
| host | AMD Ryzen AI 9 HX 470 w/ Radeon 890M, 12 CPUs, SMT off |
| affinity | inherited mask **4-11** (cgroup `cpuset.cpus.effective` is `0-11`) |
| cache | `cpu0-3` index3 = **16 MiB**, shared `0-3` (full Zen 5 cores) · `cpu4-11` index3 = **8 MiB**, shared `4-11` (Zen 5c cores) |
| governor / EPP | `performance` / `performance` |
| `cpufreq/boost` | **1**; writing `0` to `/sys/devices/system/cpu/cpufreq/boost` gives `Permission denied` |
| other load | other worker slots share the same mask (`4-11`); loadavg 1.0-1.8 |

Two separate problems, either of which disqualifies the numbers:

1. **Boost is on and cannot be turned off by a worker.** The 2026-11-24 run on this host had
   `cpufreq/boost = 0`; it is `1` now. This boot's `journalctl` has no `store_boost` line, so whether
   root can still disable it on this kernel is unverified (an earlier boot refused the write).
2. **The slot's own L3 domain has no observer outside it.** Both L3 domains on this part are exactly
   the size of the cells being measured or of the slot: measuring on `cpu0-3` fills the 16 MiB
   domain (observer then has to be on `4-11`, which is legal — that is what the primary table below
   does), but `cpu4-11` is one 8 MiB domain, so 4 threads on `4-7` leave `8-11` sharing the *measured*
   cache and no observing side exists inside that mask. The only conforming configuration on this
   host is therefore measuring on `cpu0-3`, which is outside this slot's inherited mask.

`cpu0-3` was idle and no worker-slot process can be scheduled there (every other slot's affinity is
`4-11`), so the primary table was taken on `cpu0-3` with the observer (the agent and its shells)
pinned to `8-11`, a different L3 domain. It is still **out of this slot's allocation**, and it is
still boost-on.

## What was verified (independent of clock state)

`cargo build --release -p colmat --features bench-internals --example llt_route_bench`, then

```sh
taskset -c 0     target/release/examples/llt_route_bench check 1
taskset -c 0-3   target/release/examples/llt_route_bench check 4
```

All checks passed for the six shapes at each thread count
(`evidence/2026-12-18-llt-packed-syrk-281-provisional/`, also run on `4-11`):

- The production gate refuses this CPU (`llt_packed_admitted_by_production() == false`) while
  `avx512f = true`; `production` therefore runs **0** packed blocks and is **bitwise equal to
  `generic`** in every cell, at 1T and 4T. That is exactly the #281 premise: on an AMD Zen 5 the
  feature toggle alone would time the fallback twice.
- `packed` runs the planned number of row blocks (12/6, 28/14, 60/30 at n = 512/1024/2048, bs =
  32/64 at 1T; 4x the planned count on a 4-wide team), and `generic` runs none.
- `max |L_packed - L_generic| / max |L| = 0` — bitwise identical factors — residual
  `3.5e-16 … 6.2e-16`, strict upper triangle (NaN sentinel) untouched.

So the route assertion #281 asks for works on this CPU; the defect the issue describes does not
reproduce with the #425 tooling.

## Provisional timings

Primary: `cpu0-3` (16 MiB domain), observer on `8-11`, boost on.

```sh
taskset -c 0     target/release/examples/llt_route_bench route 1 --reps 15 --warmup 3
taskset -c 0-3   target/release/examples/llt_route_bench route 4 --reps 15 --warmup 3
```

Three arms interleaved with a rotating order, median of 15 after 3 warm-up rounds. The ratio column
is packed/generic. `production` is timed as its own arm, not derived from `generic`: its factors
are bitwise equal to `generic`'s, but a bitwise-equal factor does not imply equal timings, and the
captures show different `generic` and `production` medians (e.g. n = 2048, bs = 32, 4T: 13.0983
against 13.1976 ms for the update).
`update` aggregates the trailing updates of a factorization (including packing), `factor` the whole
`cholesky_in_place`.
Two identical 1T processes are shown to give the run-to-run spread.

| threads | n | bs | update packed/generic | factor packed/generic | factor, 2nd process |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 32 | 1.027 | 1.015 | 1.014 |
| 1 | 512 | 64 | 1.014 | 1.008 | 1.009 |
| 1 | 1024 | 32 | 1.018 | 1.013 | 1.012 |
| 1 | 1024 | 64 | 1.013 | 1.004 | 1.006 |
| 1 | 2048 | 32 | **0.889** | **0.910** | **0.893** |
| 1 | 2048 | 64 | **0.939** | **0.940** | **0.944** |
| 4 | 512 | 32 | 1.062 | 1.037 | — |
| 4 | 512 | 64 | 1.046 | 1.030 | — |
| 4 | 1024 | 32 | 1.032 | 1.027 | — |
| 4 | 1024 | 64 | 1.019 | 1.019 | — |
| 4 | 2048 | 32 | **0.895** | **0.915** | — |
| 4 | 2048 | 64 | **0.910** | **0.944** | — |

Secondary, for the record: one 1T and one 4T capture under the slot's own mask (`taskset -c 4` and
`-c 4-7`, the 8 MiB Zen 5c domain, other slots sharing the cache). Only one capture exists per
thread count, so its run-to-run spread is not known. Its n = 512 cells and its 4T n = 1024 cells
agree in sign with the primary table (packed slower); only the 1T n = 1024 cells reverse sign
(packed is faster there in the secondary mask). It is recorded, not used for a conclusion.

In the primary table, the packed 8x6 AVX2 kernel is **neutral to slower at every tested shape with
n = 512 and n = 1024** (factor 1.004-1.037, update 1.013-1.062), and wins only at n = 2048. For the
first capture per thread count the win is **6-11 %** (0.889-0.944 across update and factor); the
second 1T process records 12.7 % on the n = 2048, bs = 32 update (0.8733; its factor ratios at
bs = 32/64 are 0.893/0.944). The n = 2048 top-level trailing blocks are ~2000 rows and no longer
fit the 16 MiB L3. This is the shape of the earlier boost-on run in #281 (0.915-0.918 full Cholesky
at n = 2048, bs = 64) and it is also what the boost-off 2.0 GHz run found (0.951-0.977 at
n = 2048). The boost-on ratios here come from one capture per 4T cell and two consecutive processes
for 1T, under a clock state the measurement rule excludes, so they are neither a decision nor an
upper bound on one.

Nothing here justifies a production change on its own. A shape-gated route — a row floor near the
top-level block size instead of the current `MIN_ROWS = 128` — is a hypothesis, not a conclusion:
it might take the n = 2048 win and skip the small-shape losses, but the floor would have to be
chosen from decision-grade numbers, and the gate itself lives in `t4a-private-gemm-x86`, not here.

## What is open

- The conforming run needs `cpufreq/boost = 0` (root) and a quiet host, on `cpu0-3` (the only L3
  domain here that admits an observer outside it), i.e. a slot mask that contains `0-3`.
- No library code is changed; the numbers above are recorded in this PR's worklog and evidence only.

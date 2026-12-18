# Packed f64 SYRK on evo: route assertions pass, timings are provisional (#281)

Follows [`2026-12-16-x86-gemm-llt-host-tuning.md`](2026-12-16-x86-gemm-llt-host-tuning.md) (#281's
benchmark-only route, PR #425). Nothing in the library changes here.

**These timings are not acceptance data.** They were taken in a state this project forbids for a
measurement (boost on, host not quiet, and the measured cores are the Zen 5c half of the part), so
they cannot support the Zen 5 production decision #281 asks for. They are recorded because the run
was made, so that the next attempt starts from what this one established.

## Host state, and why the run is non-conforming

| item | value |
| --- | --- |
| host | `shinaoka-EVO-X1Pro` (`evo`), AMD Ryzen AI 9 HX 470 w/ Radeon 890M, 12 CPUs, SMT off |
| slot affinity | worker `evo-w5`, inherited mask **4-11** (cgroup `cpuset.cpus.effective` is `0-11`) |
| cache | `cpu0-3` index3 = **16 MiB**, shared `0-3` (full Zen 5) · `cpu4-11` index3 = **8 MiB**, shared `4-11` (Zen 5c) |
| governor / EPP | `performance` / `performance` |
| `cpufreq/boost` | **1**, and not writable by uid 1000 (`Permission denied`; no passwordless sudo) |
| other load | other worker slots live in the same mask (`pi`, `claude`, `node`, `kache-engine`); loadavg 1.0 at start |

Two independent reasons, either of which disqualifies the numbers:

1. **The measured L3 domain has no observer outside it.** The whole slot (4-11) is one 8 MiB L3
   domain, so the rule in the repository's agent instructions — the threads of a cell pinned to one
   last-level cache and the observing side on CPUs outside that cache — cannot be satisfied for any
   cell in this slot. The same blocker was recorded for `minisforum`.
2. **Boost is on and cannot be turned off here.** The 2026-11-24 run on this host had
   `cpufreq/boost = 0`; it is `1` now, and a worker cannot change it. `journalctl` for this boot
   does not carry a `store_boost` line, so whether root can disable it on this kernel is unverified.

Also, the 4 full Zen 5 cores of `cpu0-3` (16 MiB L3) that the earlier `evo` measurements used are
outside this slot's mask, so the cells below are **Zen 5c** cells: 8 MiB L3 and a lower clock than
the cores #281's earlier runs used. The packed/generic split depends on the L3 size, which is the
one property that differs, so these ratios do not transfer to the full-core cells.

## What was verified (independent of clock state)

`cargo build --release -p colmat --features bench-internals --example llt_route_bench`, then

```sh
taskset -c 4     target/release/examples/llt_route_bench check 1
taskset -c 4-7   target/release/examples/llt_route_bench check 4
```

All 24 assertions per thread count pass (`evidence/2026-12-18-llt-packed-syrk-281-provisional/`):

- The production gate refuses this CPU (`llt_packed_admitted_by_production() == false`) while
  `avx512f = true`; `production` therefore runs **0** packed blocks and is **bitwise equal to
  `generic`** in every cell at 1T and 4T. That is exactly the #281 premise: on an AMD Zen 5 the
  feature toggle alone would time the fallback twice.
- `packed` runs the planned number of row blocks (12/6, 28/14, 60/30 at n = 512/1024/2048, bs =
  32/64 at 1T; 4x the planned count on a 4-wide team), and `generic` runs none.
- `max |L_packed - L_generic| / max |L| = 0` — bitwise identical factors — residual
  `3.5e-16 … 6.2e-16`, strict upper triangle (NaN sentinel) untouched.

So the route assertion #281 asks for is working on this CPU; the defect the issue describes does not
reproduce with the #425 tooling.

## Provisional timings

```sh
taskset -c 4     target/release/examples/llt_route_bench route 1 --reps 11 --warmup 2
taskset -c 4-7   target/release/examples/llt_route_bench route 4 --reps 11 --warmup 2
```

Three arms interleaved with a rotating order, median of 11 after 2 warm-up rounds, ratio to
`generic` (which `production` equals bitwise here). `update` is the trailing update including
packing, `factor` the whole `cholesky_in_place`.

| threads | n | bs | update packed/generic | factor packed/generic |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 32 | 1.028 | 1.028 |
| 1 | 512 | 64 | 1.017 | 1.011 |
| 1 | 1024 | 32 | 0.957 | 0.970 |
| 1 | 1024 | 64 | 0.934 | 0.945 |
| 1 | 2048 | 32 | **0.841** | **0.828** |
| 1 | 2048 | 64 | **0.922** | **0.917** |
| 4 | 512 | 32 | 1.075 | 1.039 |
| 4 | 512 | 64 | 1.059 | 1.032 |
| 4 | 1024 | 32 | 1.035 | 1.026 |
| 4 | 1024 | 64 | 1.012 | 1.010 |
| 4 | 2048 | 32 | **0.865** | **0.880** |
| 4 | 2048 | 64 | **0.920** | **0.918** |

**The spread of two identical consecutive 1T runs is up to 5 %** (n = 1024, bs = 32, generic:
8.43 vs 7.96 ms; factor 8.76 vs 8.45 ms), and the n = 1024 sign flipped between them (packed
0.99 and 0.93). That is the size of the effect being decided on at n <= 1024, which is one more
reason these numbers settle nothing.

What they are consistent with: the earlier `evo` boost-on run in #281 (0.915-0.918 full Cholesky at
n = 2048, bs = 64; 1.02-1.03 at n = 512). The pattern is shape-driven, not core-driven — the packed
route wins only where the trailing blocks are large (n = 2048, i.e. ~2000-row blocks, past the
8 MiB L3) and loses for the small trailing blocks of n <= 1024. A shape-gated route (a row floor
near the top-level block size rather than the current 128 rows) would take the win and skip the
loss, but that needs decision-grade numbers first, and the row floor belongs to the route's own
measurement.

## What is open

- The conforming run: `cpufreq/boost = 0` (root) plus a quiet host, on the full Zen 5 cores
  `cpu0-3` if the slot can be moved there, or on `cpu4-11` with an observer outside that L3
  domain (i.e. a slot mask wider than one domain). No PR is opened on the numbers above.

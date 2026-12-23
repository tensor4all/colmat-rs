# Pfaffian team scaling and x86_64 AVX-512 dispatch validation (#80)

## Decisions

- **No library dispatch change is justified.** Auditing `faer/src/linalg/pfaffian/mod.rs`,
  `faer/src/linalg/matmul/mod.rs`, and `faer/src/utils/mod.rs` on `evo` (AMD Ryzen AI 9 HX 470,
  Zen 5, `avx512f`) shows that both SIMD/kernel layers already dispatch as designed:
  1. **Trailing-update GEMM (`update_trailing` -> `linalg::matmul::matmul`)**: tiles with
     `rows * cols * 12 > NANO_GEMM_THRESHOLD = 4096` enter `t4a-private-gemm-x86`, including
     full `24 x 24 x 12` tiles and `16 x 24 x 12 = 4608` edge tiles (two of four dispatches
     at `n = 64`). Dispatch goes via
     `crate::utils::x86_gemm_instr()`, which detects `avx512f` at runtime and selects
     `InstrSet::Avx512` (`F64_SIMD512x8` 24x8 and `C64_SIMD512x4` 24x4 microkernels) in **both**
     the default build and the `--features x86-v4` build (`0` AVX2 dispatches on this host).
  2. **Panel recurrence (`update_column`), pivot product (`utu2pfa`), and edge tiles
     (`rows * cols * 12 <= 4096` -> `nano-gemm`)**: dispatch through `pulp::Arch::new()` and
     `nano-gemm`. In the default build, `pulp` selects `pulp::x86::v3::V3` (4 `f64` / 2 `c64`
     lanes) because `x86-v4` is intentionally opt-in in `faer/Cargo.toml` (tracked separately in
     #297 / #298; #80 explicitly forbids changing feature defaults or adding `target-cpu=native`).
     With `--features x86-v4`, `pulp` selects `pulp::x86::v4::V4` (8 `f64` / 4 `c64` lanes) and
     `nano-gemm` enables AVX-512.
- **Dispatch tests instead of a speculative fix.** `faer/tests/pfaffian.rs` checks `pulp`
  lane selection; the single-test `faer/tests/pfaffian_dispatch_avx512.rs` checks exact GEMM
  dispatch deltas and compares the Pfaffian against forced AVX2.
- **Contended host numbers are labeled `contended`, never presented as quiet-host acceptance.**
  This worker slot ran with `boost = 1` and concurrent host load (`load1m = 1.13..5.58`) on
  8 allowed CPUs (`4-11`) of a 12-core (SMT off) machine.

## Historical measurement provenance

These tables are historical context, not a reproducible performance baseline. The measured
library source is traceable to colmat-rs main revision
`889242e0c92ade0b66e7329f413c2d76038a51a6` plus the temporary probe on the PR branch; the
exact measurement checkout was not recorded. The probe was removed, not migrated; a reusable
replacement belongs in `faer-benchmark`.

The probe's source documented these exact example commands (not a preserved shell transcript):

```sh
cargo run --release -p colmat --features bench-internals --example pfaffian_scaling_probe -- --mode both
cargo run --release -p colmat --features bench-internals,x86-v4 --example pfaffian_scaling_probe -- --mode both
```

The recoverable build settings are `--release`, default features plus `bench-internals` for
counter access, with `x86-v4` added only for the V4 comparison. The original environment and
any additional compiler flags were not logged. The probe defaults were `--n 64,128,256,512,1024`,
`--threads 1,2,4,8,16,32`, `--warmup 2`, `--reps 9`, and `--min-sample-ms 40`.
Scaling did two warmup calls by default, then nine samples per configuration. ISA comparison
interleaved both arms (two warmup batches and nine recorded batches per arm by default).
A timed sample repeated calls until its minimum duration was reached; the number of calls per
sample varied and was not retained. Exact CLI overrides and per-run invocations (including
scaling Runs A and B) could not be recovered, so defaults are not asserted as measured counts.
No measurements were repeated for this update.

## Verification conclusions and constraints

### Host and runtime dispatch

| field | value |
| --- | --- |
| CPU model | AMD Ryzen AI 9 HX 470 w/ Radeon 890M (Zen 5, family 26, model 36) |
| Online CPUs / cores | `0-11` (12 physical cores, 1 thread/core, SMT off) |
| Worker affinity / `nproc` | `Cpus_allowed_list = 4-11`, `nproc = 8` (single 8 MiB L3 domain) |
| Scaling governor / driver | `performance` (`amd-pstate-epp`), `boost = 1` |
| `lscpu` AVX-512 flags | `avx512f avx512dq avx512ifma avx512cd avx512bw avx512vl avx512_bf16 avx512vbmi avx512_vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq avx512_vp2intersect` |
| `HostClass::detect()` | `x86_64-avx512` |
| Default build (`feature_x86_v4=false`) | `pulp::x86::v3::V3` (4 `f64` / 2 `c64` lanes); `t4a-private-gemm-x86` -> `InstrSet::Avx512` |
| `x86-v4` build (`feature_x86_v4=true`) | `pulp::x86::v4::V4` (8 `f64` / 4 `c64` lanes); `t4a-private-gemm-x86` -> `InstrSet::Avx512` |

### AVX-512 path verification and separation (`Par::Seq`, interleaved, contended)

Same-binary, interleaved comparison of shipped `detected` (`InstrSet::Avx512`) versus
`set_x86_gemm_force_avx2(true)` (`InstrSet::Avx256`) on fixed deterministic skew-symmetric
matrices (seeds 171 / 242, scaled by `1 / sqrt(n)`). All cells verified numerically across arms.
Every row below is **`contended`** (`boost = 1`, `governor = performance`, `nproc = 8`).

**Default build (`pulp::x86::v3::V3`, `load1m = 1.13–1.16`):**

| dtype | n | `detected` ms [IQR] | GEMM (512 / 256) | `forced_avx2` ms [IQR] | GEMM (512 / 256) | `avx2 / detected` | freq (max / mean / min MHz) | status |
| --- | ---: | ---: | --- | ---: | --- | ---: | --- | --- |
| `f64` | 64 | 0.0123 [0.0123, 0.0123] | 4 / 0 | 0.0127 [0.0127, 0.0127] | 0 / 4 | 1.0306x | 3319 / 2056 / 622 | contended |
| `f64` | 128 | 0.0699 [0.0699, 0.0699] | 40 / 0 | 0.0708 [0.0707, 0.0709] | 0 / 40 | 1.0129x | 3304 / 1365 / 622 | contended |
| `f64` | 256 | 0.4566 [0.4564, 0.4569] | 420 / 0 | 0.4704 [0.4703, 0.4705] | 0 / 420 | 1.0302x | 3303 / 1535 / 622 | contended |
| `f64` | 512 | 3.3590 [3.3553, 3.3639] | 3080 / 0 | 3.4305 [3.4288, 3.4339] | 0 / 3080 | 1.0213x | 3304 / 1613 / 622 | contended |
| `f64` | 1024 | 33.7424 [33.4918, 33.8901] | 26404 / 0 | 34.5027 [34.4728, 34.6224] | 0 / 26404 | 1.0225x | 3304 / 1286 / 622 | contended |
| `c64` | 64 | 0.0266 [0.0266, 0.0267] | 4 / 0 | 0.0268 [0.0268, 0.0269] | 0 / 4 | 1.0069x | 3304 / 1285 / 622 | contended |
| `c64` | 128 | 0.1551 [0.1551, 0.1552] | 40 / 0 | 0.1557 [0.1557, 0.1558] | 0 / 40 | 1.0040x | 3304 / 1407 / 622 | contended |
| `c64` | 256 | 1.0116 [1.0087, 1.0127] | 420 / 0 | 1.0150 [1.0141, 1.0199] | 0 / 420 | 1.0034x | 3324 / 1675 / 622 | contended |
| `c64` | 512 | 8.3805 [8.1393, 8.4987] | 3080 / 0 | 8.5275 [8.4475, 8.8377] | 0 / 3080 | 1.0175x | 3302 / 2543 / 622 | contended |
| `c64` | 1024 | 95.7019 [95.4082, 96.2640] | 26404 / 0 | 97.2987 [96.8017, 97.6897] | 0 / 26404 | 1.0167x | 3301 / 2346 / 1874 | contended |

**`--features x86-v4` build (`pulp::x86::v4::V4`, `load1m = 3.87–4.21`):**

| dtype | n | `detected` ms [IQR] | GEMM (512 / 256) | `forced_avx2` ms [IQR] | GEMM (512 / 256) | `avx2 / detected` | freq (max / mean / min MHz) | status |
| --- | ---: | ---: | --- | ---: | --- | ---: | --- | --- |
| `f64` | 64 | 0.0120 [0.0120, 0.0120] | 4 / 0 | 0.0123 [0.0122, 0.0123] | 0 / 4 | 1.0242x | 3315 / 2710 / 622 | contended |
| `f64` | 128 | 0.0679 [0.0676, 0.0680] | 40 / 0 | 0.0688 [0.0687, 0.0688] | 0 / 40 | 1.0121x | 3294 / 2133 / 622 | contended |
| `f64` | 256 | 0.4537 [0.4535, 0.4543] | 420 / 0 | 0.4682 [0.4678, 0.4689] | 0 / 420 | 1.0319x | 3309 / 2053 / 622 | contended |
| `f64` | 512 | 3.4129 [3.4125, 3.4146] | 3080 / 0 | 3.4816 [3.4768, 3.4824] | 0 / 3080 | 1.0201x | 3306 / 1962 / 622 | contended |
| `f64` | 1024 | 37.4464 [37.4275, 37.5312] | 26404 / 0 | 38.1176 [37.8316, 38.4803] | 0 / 26404 | 1.0179x | 3319 / 1707 / 622 | contended |
| `c64` | 64 | 0.0244 [0.0244, 0.0244] | 4 / 0 | 0.0246 [0.0246, 0.0246] | 0 / 4 | 1.0079x | 3316 / 1960 / 622 | contended |
| `c64` | 128 | 0.1432 [0.1431, 0.1432] | 40 / 0 | 0.1443 [0.1441, 0.1443] | 0 / 40 | 1.0077x | 3318 / 2185 / 622 | contended |
| `c64` | 256 | 0.9633 [0.9627, 0.9643] | 420 / 0 | 0.9818 [0.9785, 0.9829] | 0 / 420 | 1.0192x | 3327 / 1787 / 622 | contended |
| `c64` | 512 | 7.3468 [7.3008, 7.3748] | 3080 / 0 | 7.4381 [7.4343, 7.4463] | 0 / 3080 | 1.0124x | 3326 / 1787 / 622 | contended |
| `c64` | 1024 | 86.7910 [86.5542, 87.4061] | 26404 / 0 | 88.5598 [88.2248, 89.4504] | 0 / 26404 | 1.0204x | unrecoverable | contended |

The `x86-v4` `c64` `n = 1024` frequency summary was internally inconsistent (mean below minimum).
The raw `evo-w1` output was not preserved, so the triplet is omitted; the timing row is unchanged.

Across all 20 cells, `t4a-private-gemm-x86` dispatches exclusively to AVX-512 by default (`0` AVX2
dispatches), and every `detected` median is lower than the forced-AVX2 median. The
`avx2 / detected` ratio is 1.0121x–1.0319x for `f64` and 1.0034x–1.0204x for `c64`.
19 of 20 rows have separated IQRs. The one overlapping row is the default-build `c64` cell at
`n = 512`, where the `detected` IQR `[8.1393, 8.4987]` ms and the `forced_avx2` IQR
`[8.4475, 8.8377]` ms overlap over `8.4475–8.4987` ms. In the default-build `c64` `n = 128` row,
the `forced_avx2` median and lower quartile are both 0.1557 ms at the printed precision, and the
`detected` IQR ends at 0.1552 ms.

Across builds, the `c64` `Par::Seq` `detected` medians at `n = 64–256` were 4.8–8.3% lower in the
`x86-v4` run than in the default run, while the `f64` medians at `n = 512` and `1024` were higher
in the `x86-v4` run (3.4129 vs 3.3590 ms and 37.4464 vs 33.7424 ms). The two runs were under
different load (`load1m = 1.13–1.16` for default, `3.87–4.21` for `x86-v4`), so none of these
differences is attributable to `x86-v4`.

### Team/thread scaling (default build, contended)

Fixed seeded matrices, `Par::Seq` and held `Par::Team` at `1, 2, 4, 8, 16, 32` threads on
`evo-w1` (`AMD Ryzen AI 9 HX 470`, `nproc = 8`, `cpus_allowed = 4-11`, `governor = performance`,
`boost = 1`). All rows are **`contended`**; `16` and `32` threads are additionally
**`oversubscribed`** (`threads > nproc = 8`).

Two runs of the default build are summarized to show the effect of concurrent host load:
- **Run A** (steady host load `load1m = 2.33–3.29`, active core max frequency `3286–3326 MHz`):
  median time decreased from `Team1` through `Team8` for `n >= 128` (`f64`) and all tested `c64` sizes (`f64`:
  1.17x at `Team4` / 1.15x at `Team8` for `n=64`, 1.59x at `n=128`, 2.57x at `n=256`, 3.69x at
  `n=512`, **6.41x** at `n=1024`; `c64`: 1.23x at `n=64`, 1.70x at `n=128`, 2.74x at `n=256`,
  **4.03x** at `n=512`, **6.30x** at `n=1024`), then degradation under oversubscription at `16`
  and `32` threads.
- **Run B** (rising host load `load1m = 1.13 -> 4.55` during the run, active core max frequency
  `3292–3327 MHz`): `Team8` slowed under external load on CPUs `4-11`, consistent with
  preemption at spinning barriers (`f64 n=1024 Team8`: 15.24 ms vs 5.3348 ms in Run A;
  `c64 n=1024 Team8`: 23.97 ms vs 13.6771 ms in Run A).

**Run A median times (ms, `speedup vs Seq`, all rows `contended`; `16`/`32` `contended+oversubscribed`):**

| dtype | n | Seq (1T) | Team1 | Team2 | Team4 | Team8 | Team16* | Team32* | obs. freq max (MHz) | load1m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f64` | 64 | 0.0123 | 0.0123 (1.00x) | 0.0116 (1.06x) | 0.0105 (1.17x) | 0.0107 (1.15x) | 0.0172 (0.72x) | 0.0298 (0.41x) | 3296–3323 | 2.33 |
| `f64` | 128 | 0.0709 | 0.0700 (1.01x) | 0.0566 (1.25x) | 0.0491 (1.44x) | 0.0447 (1.59x) | 0.0665 (1.07x) | 0.0840 (0.84x) | 3299–3323 | 2.33–2.70 |
| `f64` | 256 | 0.4825 | 0.4832 (1.00x) | 0.3216 (1.50x) | 0.2324 (2.08x) | 0.1874 (2.57x) | 0.2682 (1.80x) | 0.3173 (1.52x) | 3295–3300 | 2.70 |
| `f64` | 512 | 3.3364 | 3.4148 (0.98x) | 2.1303 (1.57x) | 1.3540 (2.46x) | 0.9047 (3.69x) | 1.2751 (2.62x) | 1.3279 (2.51x) | 3295–3324 | 2.70–3.29 |
| `f64` | 1024 | 34.1740 | 34.2656 (1.00x) | 18.1318 (1.88x) | 10.4121 (3.28x) | 5.3348 (6.41x) | 7.8481 (4.35x) | 7.5445 (4.53x) | 3301–3326 | 3.29 |
| `c64` | 64 | 0.0265 | 0.0265 (1.00x) | 0.0236 (1.12x) | 0.0220 (1.21x) | 0.0215 (1.23x) | 0.0351 (0.75x) | 0.0388 (0.68x) | 3296–3324 | 3.26–3.29 |
| `c64` | 128 | 0.1550 | 0.1552 (1.00x) | 0.1223 (1.27x) | 0.1027 (1.51x) | 0.0912 (1.70x) | 0.1181 (1.31x) | 0.1459 (1.06x) | 3296–3319 | 3.26 |
| `c64` | 256 | 1.0085 | 1.0186 (0.99x) | 0.6616 (1.52x) | 0.4701 (2.15x) | 0.3687 (2.74x) | 0.4985 (2.02x) | 0.5400 (1.87x) | 3306–3322 | 3.16–3.26 |
| `c64` | 512 | 7.5097 | 7.5283 (1.00x) | 4.4819 (1.68x) | 2.7372 (2.74x) | 1.8657 (4.03x) | 2.4467 (3.07x) | 2.5090 (2.99x) | 3296–3323 | 3.16 |
| `c64` | 1024 | 86.1519 | 85.7781 (1.00x) | 46.1828 (1.87x) | 24.7648 (3.48x) | 13.6771 (6.30x) | 17.0449 (5.05x) | 17.9719 (4.79x) | 3286–3324 | 2.99 |

\*`Team16` and `Team32` oversubscribe `nproc = 8` on this slot (`cpus_allowed = 4-11`).

Note also a structural width cap in `update_trailing`: `tiles.ncols() / PANEL = n.div_ceil(24)`
caps active trailing-update parallelism to 3 (`n=64`), 6 (`n=128`), 11 (`n=256`), 22 (`n=512`),
and 43 (`n=1024`), so a 32-thread team can use all 32 workers only at `n >= 746` for valid even dimensions (745 hits the tile count but returns
`PfaffianError::OddDimension`; in the measured
sizes, only `n = 1024`).

### What remains unverified / open in #80

- **Team32 scaling on a quiet host with >= 32 physical cores.** `evo` has 12 physical cores
  (SMT off, 12 online CPUs; slot `evo-w1` has `nproc = 8`), so 16 and 32 threads here are
  oversubscribed and cannot answer the 32-core scaling question.
- **Quiet-host (`boost = 0`, idle-guarded) Team8 >= 4x bar at `n = 256` and Seq-vs-Fortran
  PFAPACK comparison at current `main`.** All timings here were taken with `boost = 1` under
  active host contention (`contended`), and Fortran PFAPACK / `mvmc-rs` baselines were not run.
- **Flipping `x86-v4` into `default` features** remains tracked separately under #297 / #298
  (outside the scope of #80).
- No upstream (non-fork) faer revision was measured.

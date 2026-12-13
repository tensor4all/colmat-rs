# Values-only 1T SVD: pipelined fused bidiag panel pass and branchless `dqds::sweep` (#259)

## Decisions

- **Fuse the two level-2 trailing-block products of `bidiag_blocked_panel` into one memory pass on the sequential values-only path.**
  At `n = 1024`, `f64`, `Par::Seq`, `bidiag_in_place` was ~94% of values-only `svd` time (`332 ms` of `351 ms` on `main` `7f7b50ab`), because each panel step streamed the trailing block `A[i.., i+1..]` from L3 twice: once for `Y[i+1.., i] = A^H u / tl` and once for `X[i+1.., i] = A r^H / tr`. Because the right-reflector vector `w_j` only depends on `y_j` of the same column `j`, a single pass (`bidiag_panel_fused_pass`) computes `y_j`, finishes `w_j` (absorbing the strided row gather `A[i, i+1+j]` directly from `B[0, j]`), and accumulates `A[.., j] conj(w_j)` into `X` while the column is hot in L1/L2, then applies the right reflector's tail scaling `w_scale` afterwards. The vectors route (`compute_householder_factors = true`) and multi-threaded calls keep the existing two-pass path unchanged.
- **Pipeline two columns at a time in `bidiag_panel_fused_pass`.**
  A stage breakdown of the 1-column fused pass (`9e81d1e`) at `n = 1024` showed `bidiag_panel_fused_pass` still took `188.3 ms` of `261.0 ms` (`15.2 GB/s`, against a `111.8 ms` single-pass dot-only L3 bandwidth floor), because each column reread `u`, read and wrote `acc`, and stalled between Pass 1 (L3-bound dot) and Pass 2 (L1-bound axpy). Pipelining two columns per iteration — running the dot products of `(j, j + 1)` in the same `SimdCtx` loop as the `acc` updates of `(j - 2, j - 1)` — halves `u` and `acc` traffic, overlaps the L1 axpy work with L3 miss latency, and keeps the working set inside 48 KiB L1d (`2 + 2` columns + `u` + `acc`) with zero AVX2 register spills across `f32`/`f64`/`c32`/`c64`. Absorbing `A[i, i+1..]` into the pass also eliminates the separate strided row gather (`row+corr` `3.31 -> 1.86 ms` at `n = 1024`).
- **Remove per-entry validity branches and bounds checks from `dqds::sweep`.**
  Because `b[i] >= 0`, `ahat_i = delta_i + b[i] >= delta_i`, and any interior `delta_i <= 0` with positive `ahat_k` thereafter forces `delta_{k+1} = delta_k * t_k - tau <= 0` all the way to the bottom. Tracking `dmin1 = min(delta_0..delta_{n-2})` branchlessly inside the pre-sliced recurrence and checking `dmin1 > 0 && dn > 0` (plus finiteness) once after the loop is equivalent to the per-entry `ahat` checks while trimming per-entry latency from `11.1 ns` (~24.4 cycles) to `~10.3 ns` (~22.7 cycles) and preserving exact `all_but_last_positive` overshoot classification.
- **Rejected candidates (measured and dropped):**
  - *Larger `BLOCK_SIZE` (`ib = 32` vs `16`):* at `n = 1024`, trailing GEMM (`53.5 ms`, `26.7 GFLOP/s` at 2.2 GHz) already sits at ~76% of AVX2 FMA peak while the short correction recurrences cost `16.1 ms`; doubling `ib` doubles the recurrences (+16 ms) for a smaller GEMM saving, matching the earlier `ib = 16` scan in `docs/worklogs/2026-10-23-blocked-bidiag.md`.
  - *4-column pipelined fused pass:* on the `n = 1024` probe, pipelined `k = 4` (`141.5 ms`, 80 KiB working set) was slower than pipelined `k = 2` (`139.0 ms`, 48 KiB working set); non-pipelined `k = 4` (`150.5 ms`) and `k = 8` (`155.5 ms`) were slower still.
  - *Aggressive dqds shifts (harmonic continued-fraction bound / `0.75-0.85 * dmin` interior shift):* cut accepted sweeps slightly (`3.39 -> 3.12/val`) at the cost of a 10x–20x jump in rejected sweeps (`0.11 -> 1.83–2.67/val`), making `dqds` slower (`20.2 -> 28.4–32.9 ms` at `n = 1024`). The existing `2x` second-order back-off shift stayed.

## Verification conclusions and constraints

- **Correctness and local gates:**
  - `cargo test --profile ci -p colmat --lib`: `1118 passed; 0 failed; 207 ignored`, including `bidiag_panel_fused_pass_matches_direct` (direct scalar oracle across `f32`/`f64`/`c32`/`c64`, `ncols = 0..=8, 13`, `nrows = 1, 3, 5, 17, 32`), `values_only_panel_matches_two_pass` (`f64`/`c64`/`f32`/`c32`, square/rectangular/zero-trailing-column identity reflectors), and `dqds::tests::sweep_classifies_ok_last_and_interior_overshoot`.
  - `cargo test --profile ci -p colmat --test no_step_alloc`: passed (1/1).
  - `cargo test --profile ci -p colmat --no-default-features --features std,linalg --test public_bidiag_sequential`: passed (2/2).
  - `cargo check -p colmat --no-default-features --features std`: passed.
  - `cargo clippy --workspace --all-targets -- -D warnings` on pinned `rustc 1.96.0`: passed with 0 warnings.
- **Local diagnostic measurements (2026-12-13, Intel Core i9-13900HX, Ubuntu 24.04, P-core 0 pinned via `taskset -c 0`, `intel_pstate/no_turbo = 1` (2.20 GHz fixed), `powersave` governor, `OPENBLAS_NUM_THREADS=1`, OpenBLAS 0.3.26, `rustc 1.100.0` release, median of 5 calls after warmup, dense `ld = n`):**
  - `random f64 n = 1024`: `main` (`7f7b50ab`) `351.42 ms` (`bidiag 332.07`, `dqds 21.82`) -> 1-col fused (`9e81d1e`) `283.81 ms` -> final (`f55b451`) **`236.41 ms`** (`bidiag 215.90`, `dqds 20.53`, **-32.7%** vs `main`, **0.625x** of OpenBLAS `dgesdd('N')` `378.10 ms`; max rel err `6.36e-15`).
  - `issue259 f64 n = 1024` (periodic reproducer matrix): `main` `339.66 ms` -> final **`221.09 ms`** (`bidiag 215.98`, `dqds 4.72`, **-34.9%** vs `main`, **0.621x** of OpenBLAS `355.80 ms`; max rel err `4.01e-15`).
  - `random f64 n = 1000` (non-power-of-two, avoiding OpenBLAS L1 aliasing at `ld = 1024`): `main` `322.87 ms` -> final **`215.61 ms`** (`bidiag 195.75`, `dqds 19.63`, **-33.2%** vs `main`, **0.655x** of OpenBLAS `329.22 ms`; max rel err `3.91e-15`).
  - `random f64 n = 512`: `main` `37.24 ms` -> final **`29.57 ms`** (`bidiag 24.25`, `dqds 5.45`, **-20.6%** vs `main`, **0.723x** of OpenBLAS `40.92 ms`).
  - `random c64 n = 512`: `main` `105.76 ms` -> final **`75.87 ms`** (**-28.3%** vs `main`).
- **What remains unverified:**
  - Measurement on the original issue #259 Skylake macOS host (Core i9-9900K, OpenBLAS 0.3.30 through `Colmat.jl`) and formal `faer-benchmark` acceptance campaign with `performance` governor.
  - Upstream `faer` was not measured.

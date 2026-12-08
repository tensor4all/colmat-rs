# Tridiagonal divide-and-conquer EVD: SIMD 2-pole rational secular solver and SIMD repair (colmat-rs#165)

## Decisions

- **Chosen approach:** Keep `AUTO_RECURSION_THRESHOLD = 128` on `1T` and `TEAM_RECURSION_THRESHOLD = 16` on teams unchanged, and replace the two scalar $O(k^2)$ hot loops inside tridiagonal divide-and-conquer merges for native `f64`/`f32`:
  1. `faer/src/linalg/evd/tridiag_evd/secular.rs` (wired from `tridiag_evd::compute_eigenvalues`): hoists `<f64/f32 as ComplexField>::Arch::default().dispatch(...)` once per serial call or per worker chunk (`par_chunks_mut`), evaluates `(psi, dpsi)` and `(phi, dphi)` in one 2x-unrolled `pulp::Simd` pass (`div_f64s`/`div_f32s` + `mul_add_e_f64s`/`mul_add_e_f32s`, preserving `(d - shift) - mu` and `z * (z / denom)`), and solves interior and last roots with pole-shifted 2-pole rational Hermite interpolation (cancellation-free sum-of-squares discriminant `s^2 + 4 a1 a2`, `f64` scalar quadratic math for `f32`, scaling outside `[1e-100, 1e100]`, strict `(lo, hi)` bracketing, non-finite guards, and geometric/bisection stagnation fallback). The algorithm follows Li (1994) / Gu & Eisenstat (1994) rather than vendor source. Non-native `RealField` types (`fx128`, etc.) keep `secular_eq_root_finder`.
  2. `faer/src/linalg/evd/tridiag_evd/repair.rs`: vectorizes `repair::weights` (`mul_ratio_range_f64`/`f32` with `bytemuck::cast_slice` lane reduction and scalar fallback on non-finite/zero intermediate products) and `repair::vectors` (2x-unrolled SIMD division with fused squared-norm accumulation and SIMD column scaling, falling back to Blue-scaled `norm_l2` outside safe squared-norm bounds).
- **Rejected / deferred alternatives:**
  - *Blocked Stage 1 (`tridiag_in_place`)*: dropped before coding after reviewing `docs/worklogs/2026-11-10-eigh-vs-mkl-small-sizes.md`, which showed colmat's fused single-pass `tridiag_fused_op_simd` already beats MKL `?sytrd`/`?hetrd` by 1.2x-2.4x at `n = 256..512`, whereas Stage 2 secular root finding + repair carried 75-86% of Stage 2 (`docs/worklogs/2026-11-11-eigh-dc-merge-phases.md`).
  - *Lowering `AUTO_RECURSION_THRESHOLD` on `1T` from `128` to `16`*: deferred until Zen 5 MKL comparison, even though Apple M2 `--release` already shows 1.78x-2.50x full-`eigh` speedup at `n = 64..128` (`0.286 -> 0.161 ms`, `0.883 -> 0.373 ms`, `1.804 -> 0.723 ms`).
  - *Recalibrating `cost.rs` `rate::secular_roots()` and `repair.rs` `WEIGHT_NS`/`VECTOR_NS`*: deferred to canonical Zen 5 / M5 campaign calibration; Apple M2 `4T` scaling remains strong (2.42x-3.66x across `n = 64..512`).
  - *`mul_add_f64s`/`mul_add_f32s`*: rejected during review in favor of `mul_add_e_f64s`/`mul_add_e_f32s` so non-FMA / `pulp::Scalar` targets avoid software `libm::fma` overhead.

## Verification conclusions and constraints

- **Upstream baseline:** Upstream `sarah-quinones/faer` was **not** measured in this session; all timing comparisons are against this fork's `origin/main` (`3dd35fe`).
- **Local Apple M2 measurements (`--release`, aarch64 128-bit NEON, loaded workstation, unpinned, no MKL):**
  - Back-to-back 3-way run (`uptime` load averages `3.46 -> 3.46 -> 3.58`), median of `15/11/11/7/5` reps (`n = 64/96/128/256/512`):
    - Stage 2 `f64` `1T thr=16`: **2.10x-2.84x faster** (`n=64` `0.183 -> 0.087 ms`, `n=96` `0.469 -> 0.172 ms`, `n=128` `0.851 -> 0.300 ms`, `n=256` `3.426 -> 1.273 ms`, `n=512` `14.670 -> 6.629 ms`); full `eigh`: **1.32x-1.81x faster**.
    - Stage 2 `f64` `4T thr=def`: **1.67x-2.90x faster** (`n=64` `0.060 -> 0.036 ms`, `n=96` `0.124 -> 0.053 ms`, `n=128` `0.255 -> 0.088 ms`, `n=256` `0.913 -> 0.350 ms`, `n=512` `4.053 -> 1.809 ms`); full `eigh`: **1.20x-1.32x faster**.
    - Stage 2 `f32`: **2.44x-3.23x faster** (`n=128 1T` `0.539 -> 0.191 ms`, `n=256 1T` `2.393 -> 0.758 ms`, `n=256 4T` `0.616 -> 0.191 ms`, `n=512 1T` `10.341 -> 3.546 ms`); full `eigh`: **1.34x-1.70x faster**.
    - Stage 2 `c64` `4T thr=def`: `n=128` `0.210 -> 0.092 ms` (**2.28x**), full `eigh` `1.024 -> 0.839 ms` (**1.22x**).
  - Small-size and special-spectrum back-to-back audit (`n = 16, 20, 24, 32, 48, 64, 128, 256` at `1T/2T/4T/8T`, plus Wilkinson, glued Wilkinson, clustered `1e-12`, and graded `1e-6..1e6` spectra for `f64`/`f32`): zero slowdowns observed; max relative residual and orthogonality matched or improved on every case (`<= 3.55e-15` in `f64`, `<= 3.29e-6` in `f32`).
- **Correctness, allocation, and build gates verified locally:**
  - `tridiag_evd` unit tests (including `n = 0, 1, 2, 37` SIMD/tail coverage, tiny pole weights, extreme scales, degenerate/subnormal/`NaN` edges, `f32`/`f64` bitwise thread-count reproducibility, and SIMD-vs-scalar `repair` + extreme-scale fallback parity).
  - Full `linalg::evd` unit suite + ignored LAPACK validation suites (`lapack_tridiagonal_evd` and `lapack_self_adjoint_evd` across `f32`/`f64`/`c32`/`c64`, cases/range/parallel).
  - `no_step_alloc` (0 heap allocations in parallel regions), `--no-default-features` (`no_std`), `--no-default-features --features std`, `--features par-trace`, and `clippy`.
- **What remains unverified / limited:**
  - Paired `faer-benchmark` acceptance campaign (`fbench verify` and `candidate_compare.py` on the pinned Zen 5 Linux host against MKL `?stedc` / `dsyevd`, plus AVX2/AVX-512 `scripts/check-isa-gate.sh` and `scripts/check-nostd-isa-refusal.sh` on x86_64) was not run on this macOS arm64 host; x86_64 CI jobs (`isa-gate`, `nostd-isa-refusal`, `msrv-1.89.0`, `nostd-nightly`, `testing-stable`, `build`) cover build/ISA/test verification on GitHub Actions, while the pinned acceptance campaign remains pending before promotion to `KEEP`.

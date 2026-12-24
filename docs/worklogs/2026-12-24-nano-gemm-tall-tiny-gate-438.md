# Tall tiny-`k, n` matmul dispatch past the volume-only `nano_gemm` gate (#438)

Issue: [colmat-rs#438](https://github.com/tensor4all/colmat-rs/issues/438).

## Problem and local baseline (x86_64 i9-13900HX, AVX2+FMA)

On `origin/main` (`64de0de3`), `matmul_imp` routes native `f32`/`f64`/`c32`/`c64` products with
`m, n, k >= 2` to `nano_gemm::planless` whenever `m * n * k <= NANO_GEMM_THRESHOLD` (`16^3 = 4096`),
and otherwise to `private_gemm_x86::gemm` (x86_64 with AVX2/AVX-512) or `split_complex::gemm` ->
`gemm::gemm` (aarch64 / fallback).

Local release scan on `minisforum` (Intel Core i9-13900HX, x86_64 AVX2+FMA, `no_turbo = 1`,
`powersave`, pinned `taskset -c 0`, best of 7 loops, `Par::Seq`, `Accum::Replace`, `alpha = 1.0`,
column-major `Mat<f64>`):

- On aarch64 (issue #438 report), `gemm::gemm` takes its `gevv::gevv` fast path for `k <= 2`, so
  crossing `m * n * k = 4096` dropped `ns/row` by 2-3x for `k = 2, n in 2..=3` while `k = n = 3, 4`
  stayed flat.
- On x86_64 AVX2, `private_gemm_x86::gemm` has no `k <= 2` fast path and is *slower* than
  `nano_gemm` on tall tiny shapes (`f64` `1024 x 2 x 2`: `nano` 1.00 ns/row vs `private_gemm_x86`
  1.45 ns/row vs `gemm::gevv` 0.59 ns/row; `1025 x 2 x 2`: `colmat` jumps up to 1.58 ns/row).
- Merely bypassing `nano_gemm` into `private_gemm_x86::gemm` would regress x86_64 tall-tiny shapes
  by 1.4-2.2x (`f64`/`f32`).
- A contiguous-column fused SIMD small-`k, n` kernel (loading the `k` columns of `lhs` once per
  SIMD vector and updating the `n` columns of `dst` in registers) runs `f64` `k = 2, n = 2` at
  ~0.24-0.31 ns/row (`m = 64..1025`, 4.0-6.0x faster than current `colmat`), `k = 2, n = 3` at
  ~0.36-0.47 ns/row (3.2-4.8x faster), `k = 3, n = 2` at ~0.35-0.40 ns/row (3.2-5.1x faster), and
  `k = 3, n = 3` at ~0.52-0.59 ns/row (2.5-3.3x faster), with zero heap allocation.

## Decisions

(Work in progress: measuring all four scalar types `f64`/`f32`/`c64`/`c32`, `Accum::Add`, and
finalizing the aspect/row-aware dispatch gate.)

## Verification conclusions and constraints

- Local scan on a shared worker host (`no_turbo = 1`, `powersave`, non-zero background load);
  quiet-host campaign acceptance and aarch64 re-measurement remain open.
- Upstream faer was not measured separately (`NANO_GEMM_THRESHOLD = 16^3` is inherited from
  upstream).

# Tall tiny-`k, n` matmul dispatch past the volume-only `nano_gemm` gate (#438)

Issue: [colmat-rs#438](https://github.com/tensor4all/colmat-rs/issues/438).

## Decisions

- **Why bypassing `nano_gemm` to the existing general kernel was rejected on x86_64:**
  On aarch64 (the reporter's Apple M-series table), `gemm::gemm` (`t4a-gemm`) takes `gevv::gevv`
  for `k <= 2` (`!conj_*`), so crossing `m * n * k = 4096` dropped `ns/row` by 2-3x for `k = 2,
  n in 2..=3` while `k = n = 3, 4` stayed flat. On x86_64 AVX2+FMA (`i9-13900HX`), the general
  route is `private_gemm_x86::gemm`, which has no `k <= 2` fast path and is *slower* than
  `nano_gemm` for tall tiny `f64`/`f32` shapes (`f64` `1024 x 2 x 2`: `nano` 1.00 ns/row vs
  `private_gemm_x86` 1.45 ns/row; `1025 x 2 x 2`: `colmat` jumped up from 1.01 to 1.58 ns/row).
  Routing those shapes to `private_gemm_x86::gemm` would have regressed x86_64 by 1.4-2.2x.
- **Chosen approach — aspect/row-aware gate (`select_native_matmul_route`) + zero-allocation
  fused SIMD small-kernel (`tall_tiny`):**
  - `matmul_imp` decides between `TallTinySmallKernel`, `NanoGemm`, and `GeneralGemm` via
    `select_native_matmul_route(m, n, k, elem_size, allow_nano, split_complex_enabled,
    dst_lhs_col_major, is_seq)`.
  - Sequential (`Par::Seq`, or `Par::Team` whose `par_width <= 1`) column-major products
    (`dst.row_stride() == 1 && lhs.row_stride() == 1`) with `allow_nano == true`,
    `k in 2..=4`, `n in 2..=4`, and `m * size_of::<T>() >= 256` bytes (`m >= 64` for `f32`,
    `m >= 32` for `f64`/`c32`, `m >= 16` for `c64`) take `tall_tiny::matmul`.
  - The 256-byte column-height floor (8 AVX2 vectors / 16 NEON vectors) matches the measured
    crossover across all four native scalar types: `f32` at `m = 32` (4 AVX2 vectors) was 3-9%
    slower than `nano_gemm` on `(2, 3)` and `(3, 3)`, whereas from `m * size_of::<T>() >= 256`
    every `(k, n)` in `2..=4 x 2..=4` across `f64`/`f32`/`c64`/`c32` wins decisively.
  - `tall_tiny::matmul` loads each of the `k` source columns once per SIMD vector via `SimdCtx`
    and accumulates all `n` destination columns in registers using fused `mul_add` before adding
    `dst` on `Accum::Add` (zero heap allocation, supports `no_std`, all `Conj` combinations,
    and preserves LU/LLT bit-identity on x86_64). Real types skip dead conjugation loops via
    `const { !T::IS_REAL }`.
  - Near-cubic (`4^3..16^3`), small-QR (`4x28x28`, `28x28x4`, `28x4x28`), wide/deep tiny-`m`,
    below-floor, and non-contiguous products stay on `NanoGemm` (`<= 16^3`); `allow_nano == false`
    (diagonal leaves of large triangular products) and parallel team calls (`par_width >= 2`)
    stay on `GeneralGemm`. Split-complex calls also stay on `GeneralGemm`, even when the
    shape and strides would otherwise qualify for tall-tiny.

## Local measurements (x86_64 i9-13900HX, AVX2+FMA)

Release build (`--release`), `minisforum` (Intel Core i9-13900HX, `no_turbo = 1`, `powersave`,
pinned `taskset -c 0`, best of 7 timed loops, `Par::Seq`, `Accum::Replace`, `alpha = 1.0`,
column-major `Mat<T>`):

### Affected tall-tiny shapes (`f64`, ns/row)

| shape `(m, k, n)` | before (`colmat`) | after (`colmat`) | ratio (before/after) |
|---|---:|---:|---:|
| `(31, 2, 2)` (below floor) | 1.96 | 1.96 | 1.00x (stays `nano`) |
| `(32, 2, 2)` | 1.85 | 1.03 | 1.80x |
| `(64, 2, 2)` | 1.36 | 0.63 | 2.17x |
| `(128, 2, 2)` | 1.16 | 0.43 | 2.72x |
| `(256, 2, 2)` | 1.06 | 0.33 | 3.24x |
| `(640, 2, 2)` | 1.04 | 0.27 | 3.87x |
| `(1024, 2, 2)` | 1.01 | 0.25 | 3.97x |
| `(1025, 2, 2)` | 1.58 | 0.25 | 6.23x |
| `(1638, 2, 2)` | 1.49 | 0.75 | 1.99x |
| `(4096, 2, 2)` | 1.47 | 0.99 | 1.48x |
| `(30000, 2, 2)` | 1.41 | 0.80 | 1.76x |
| `(64, 2, 3)` | 1.49 | 0.93 | 1.60x |
| `(128, 2, 3)` | 1.29 | 0.64 | 2.03x |
| `(256, 2, 3)` | 1.20 | 0.49 | 2.46x |
| `(682, 2, 3)` | 1.15 | 0.40 | 2.89x |
| `(683, 2, 3)` | 1.59 | 0.40 | 4.00x |
| `(1024, 2, 3)` | 1.53 | 0.38 | 4.05x |
| `(30000, 2, 3)` | 1.68 | 1.17 | 1.44x |
| `(455, 3, 3)` | 1.34 | 0.56 | 2.39x |
| `(456, 3, 3)` | 1.77 | 0.55 | 3.21x |
| `(256, 4, 4)` | 1.76 | 1.01 | 1.75x |
| `(257, 4, 4)` | 2.29 | 1.03 | 2.22x |

### Other scalar types (`f32`, `c64`, `c32`, ns/row)

| dtype | shape `(m, k, n)` | before (`colmat`) | after (`colmat`) | ratio |
|---|---|---:|---:|---:|
| `f32` | `(64, 2, 2)` | 0.90 | 0.53 | 1.70x |
| `f32` | `(1024, 2, 2)` | 0.52 | 0.14 | 3.75x |
| `f32` | `(1025, 2, 2)` | 0.79 | 0.14 | 5.65x |
| `f32` | `(682, 2, 3)` | 0.58 | 0.23 | 2.50x |
| `f32` | `(683, 2, 3)` | 0.90 | 0.23 | 3.87x |
| `c64` | `(16, 2, 2)` | 5.62 | 2.96 | 1.90x |
| `c64` | `(256, 2, 2)` | 3.61 | 1.06 | 3.40x |
| `c64` | `(1024, 2, 2)` | 3.49 | 1.94 | 1.80x |
| `c64` | `(682, 2, 3)` | 5.61 | 2.22 | 2.52x |
| `c64` | `(455, 3, 3)` | 6.45 | 2.23 | 2.89x |
| `c32` | `(32, 2, 2)` | 2.77 | 1.48 | 1.87x |
| `c32` | `(512, 2, 2)` | 1.74 | 0.53 | 3.30x |
| `c32` | `(1025, 2, 2)` | 1.90 | 0.52 | 3.67x |
| `c32` | `(682, 2, 3)` | 2.78 | 0.74 | 3.75x |
| `c32` | `(455, 3, 3)` | 3.14 | 1.16 | 2.70x |

### Well-behaved shapes (`f64`, ns/call, unchanged on `nano_gemm`)

| shape `(m, k, n)` | before (`colmat`) | after (`colmat`) |
|---|---:|---:|
| `(4, 4, 4)` | 44.0 ns | 45.7 ns |
| `(8, 8, 8)` | 68.4 ns | 68.5 ns |
| `(16, 16, 16)` | 324.3 ns | 325.4 ns |
| `(4, 28, 28)` | 326.4 ns | 327.0 ns |
| `(28, 28, 4)` | 264.1 ns | 260.3 ns |
| `(2, 2, 1024)` | 2827.5 ns | 2774.6 ns |
| `(2, 1024, 2)` | 1930.6 ns | 1888.1 ns |

## Verification conclusions and constraints

- Verified locally on x86_64 (i9-13900HX): dispatch-choice regression test
  (`tall_tiny_gate_routes_affected_shapes_to_small_kernel_and_keeps_cubic_on_nano`), full
  4-dtype numerical & conjugation test
  (`tall_tiny_small_kernel_matches_fallback_across_dtypes_and_conj`), `linalg::matmul` + BLAS
  sweep, `linalg::lu` (including bit-identity checks), `no_step_alloc`, `no_std` build, and
  ISA gate (`scripts/check-isa-gate.sh`).
- Local timings were taken on a shared worker host (`no_turbo = 1`, `powersave`, background
  load > 0). Quiet-host campaign acceptance and aarch64 (Apple M-series / NEON) re-measurement
  remain open; upstream faer was not measured separately (`NANO_GEMM_THRESHOLD = 16^3` is
  inherited from upstream).
- PR #472 follow-up: the separated f64/c64 sweep was not run. On `minisforum`, all
  available CPUs (`0-23`) share one L3 domain, so no CPU is available for the required
  out-of-domain observer (`powersave`, `no_turbo=1`). The earlier guard table is not a
  fresh 3% acceptance check: `(4, 4, 4)` was 45.7 vs 44.0 ns/call (+3.9%).

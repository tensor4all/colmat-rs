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
  - `matmul_imp` decides between `TallTinySmallKernel`, `TallTinyTiledKernel`, `NanoGemm`, and
    `GeneralGemm` via `select_native_matmul_route(m, n, k, elem_size, allow_nano,
    split_complex_enabled, dst_lhs_col_major, is_seq)`.
  - Sequential (`Par::Seq`, or `Par::Team` whose `par_width <= 1`) column-major products
    (`dst.row_stride() == 1 && lhs.row_stride() == 1`) with `allow_nano == true`,
    `k in 2..=4`, `n in 2..=4`, and `m * size_of::<T>() >= 256` bytes (`m >= 64` for `f32`,
    `m >= 32` for `f64`/`c32`, `m >= 16` for `c64`) take `tall_tiny`:
    - When the total operand footprint fits in L1D (`m * (k + n) * size_of::<T>() <= 64 KiB`,
      `TALL_TINY_FUSED_MAX_BYTES`), they take `TallTinySmallKernel` (`tall_tiny::matmul`:
      single-pass fused multi-column SIMD).
    - Above `64 KiB`, they take `TallTinyTiledKernel` (`tall_tiny::matmul_tiled`: row-tiled
      with `64 KiB` `(k + 1) * tile_rows * size_of::<T>()` strips, writing one destination column
      per pass with 4-way pipelined `SimdCtx::batch_indices::<4>()`). On Apple M5 Max (`aarch64`),
      writing `n >= 2` destination columns simultaneously once the working set exceeds L1D
      stalled hardware write-allocate streams and regressed `m = 4096..30000` by 1.7-2.3x against
      `t4a-gemm::gevv`; switching to single-destination-column tiled SIMD eliminates the cliff on
      Apple Silicon while keeping `k` source columns hot in L1D/L2 across all `n` passes.
  - The 256-byte column-height floor (8 AVX2 vectors / 16 NEON vectors) matches the measured
    crossover in the local non-campaign scans: `f32` at `m = 32` (4 AVX2 vectors) was 3-9%
    slower than `nano_gemm` on `(2, 3)` and `(3, 3)` on `i9-13900HX`, whereas at and above
    `m * size_of::<T>() >= 256` every measured cell in the local `i9-13900HX` and Zen 5
    (`Ryzen AI 9 HX 470`) probes below beats `nano_gemm` inside `16^3` and `private_gemm_x86`
    above `16^3` (including all nine `(k, n)` pairs in `2..=4 x 2..=4` at `m = 256` across
    `f64`/`f32`/`c64`/`c32` on Zen 5).
  - `tall_tiny::matmul` loads each of the `k` source columns once per SIMD vector via `SimdCtx`,
    accumulates all `n` destination columns in registers using fused `mul_add`, applies `alpha`
    after dot-product accumulation (skipping the trailing multiply when `alpha == 1`), and adds
    `dst` on `Accum::Add` (zero heap allocation, supports `no_std`, all `Conj` combinations,
    and preserves LU/LLT bit-identity on x86_64). Real types skip dead conjugation loops via
    `const { !T::IS_REAL }`. Skipping the redundant `alpha == 1` multiply is material on
    complex types (`c64`/`c32`): on Zen 5 AVX-512, scaling unconditionally after accumulation
    made `tall_tiny` (AVX2 `pulp`) 6-14% slower than AVX-512 `private_gemm_x86` at
    `(683..4096, 2, 3)`. With the unit multiply skipped, the displayed Zen 5 `c64` cells
    at `(683, 2, 3)` and `(4096, 2, 3)` show 1.60-1.74x speedups over `private_gemm_x86`.
  - Near-cubic (`4^3..16^3`), small-QR (`4x28x28`, `28x28x4`, `28x4x28`), wide/deep tiny-`m`,
    below-floor, and non-contiguous products that don't qualify for tall-tiny still use
    `NanoGemm` within `16^3` when nano is allowed and split-complex is off. An effective
    team width greater than one excludes the tall-tiny kernel but does not exclude `NanoGemm`.
    When `allow_nano == false` (diagonal leaves of large triangular products) or split-complex
    is enabled, the route is `GeneralGemm`.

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

## Local non-campaign measurements (x86_64 Zen 5, Ryzen AI 9 HX 470, AVX-512 `private_gemm_x86`)

Release build (`--release`), shared worker host `evo` (AMD Ryzen AI 9 HX 470, `performance`
governor, `boost = 1`, loadavg ~3.5, best of 7 timed loops, `Par::Seq`, `Accum::Replace`,
`alpha = 1`, column-major `Mat<T>`). Separate-route local probe comparing `nano_gemm::planless`,
`private_gemm_x86::gemm` (runtime AVX-512), and `colmat::linalg::matmul::matmul` (`tall_tiny`
at/above the 256-byte floor via AVX2 `pulp`). All numbers below are local, non-campaign probes:

| dtype | shape `(m, k, n)` | `nano` (ns/row) | `general` AVX-512 (ns/row) | `colmat` after (ns/row) | before route | before/after |
|---|---|---:|---:|---:|---|---:|
| `f64` | `(256, 2, 2)` | 0.632 | 0.524 | 0.229 | `nano` | 2.77x |
| `f64` | `(1024, 2, 2)` | 0.606 | 0.319 | 0.171 | `nano` | 3.55x |
| `f64` | `(1025, 2, 2)` | 0.611 | 0.329 | 0.177 | `general` | 1.86x |
| `f64` | `(4096, 2, 2)` | 0.600 | 0.362 | 0.213 | `general` | 1.70x |
| `f64` | `(256, 2, 3)` | 0.802 | 0.626 | 0.305 | `nano` | 2.63x |
| `f64` | `(682, 2, 3)` | 0.782 | 0.469 | 0.274 | `nano` | 2.86x |
| `f64` | `(683, 2, 3)` | 0.785 | 0.467 | 0.278 | `general` | 1.68x |
| `f64` | `(1024, 2, 3)` | 0.783 | 0.433 | 0.255 | `general` | 1.70x |
| `f64` | `(1025, 2, 3)` | 0.786 | 0.430 | 0.267 | `general` | 1.61x |
| `f64` | `(4096, 2, 3)` | 0.757 | 0.453 | 0.247 | `general` | 1.84x |
| `f32` | `(256, 2, 2)` | 0.340 | 0.394 | 0.200 | `nano` | 1.70x |
| `f32` | `(1024, 2, 2)` | 0.323 | 0.197 | 0.106 | `nano` | 3.03x |
| `f32` | `(1025, 2, 2)` | 0.318 | 0.203 | 0.108 | `general` | 1.87x |
| `f32` | `(4096, 2, 2)` | 0.312 | 0.215 | 0.088 | `general` | 2.43x |
| `f32` | `(682, 2, 3)` | 0.414 | 0.283 | 0.175 | `nano` | 2.36x |
| `f32` | `(683, 2, 3)` | 0.413 | 0.282 | 0.174 | `general` | 1.62x |
| `f32` | `(4096, 2, 3)` | 0.371 | 0.247 | 0.159 | `general` | 1.55x |
| `c64` | `(256, 2, 2)` | 2.215 | 1.270 | 0.727 | `nano` | 3.05x |
| `c64` | `(1024, 2, 2)` | 2.105 | 1.274 | 0.654 | `nano` | 3.22x |
| `c64` | `(1025, 2, 2)` | 2.086 | 1.331 | 0.650 | `general` | 2.05x |
| `c64` | `(4096, 2, 2)` | 2.063 | 1.139 | 0.621 | `general` | 1.83x |
| `c64` | `(682, 2, 3)` | 3.487 | 1.584 | 0.980 | `nano` | 3.56x |
| `c64` | `(683, 2, 3)` | 3.469 | 1.582 | 0.992 | `general` | 1.60x |
| `c64` | `(4096, 2, 3)` | 3.477 | 1.606 | 0.922 | `general` | 1.74x |
| `c32` | `(256, 2, 2)` | 1.081 | 0.779 | 0.427 | `nano` | 2.53x |
| `c32` | `(1024, 2, 2)` | 1.023 | 0.569 | 0.334 | `nano` | 3.07x |
| `c32` | `(1025, 2, 2)` | 1.019 | 0.572 | 0.349 | `general` | 1.64x |
| `c32` | `(4096, 2, 2)` | 0.998 | 0.613 | 0.311 | `general` | 1.97x |
| `c32` | `(682, 2, 3)` | 1.788 | 0.847 | 0.522 | `nano` | 3.43x |
| `c32` | `(683, 2, 3)` | 1.783 | 0.844 | 0.526 | `general` | 1.61x |
| `c32` | `(4096, 2, 3)` | 1.748 | 0.825 | 0.463 | `general` | 1.78x |

At `m = 256`, all nine `(k, n)` pairs in `2..=4 x 2..=4` across all four dtypes beat `nano_gemm`
in this local probe (`f64`: 1.56-2.77x; `f32`: 1.36-1.95x; `c64`: 1.82-3.36x; `c32`: 1.35-3.09x).

## Local non-campaign measurements (aarch64 Apple M5 Max, `MacBook-Pro-9.local`, 18 CPUs: 6P + 12E)

Release build (`--release`, `rustc 1.100.0`), 1 thread (`Par::Seq`, `QOS_CLASS_USER_INTERACTIVE`
P-core QoS, `Accum::Replace`, `alpha = 1.0`, column-major `Mat<f64>`, best of 7 timed loops,
shared host under load). Compares pre-PR #472 (`317f20f7`: volume-only `nano_gemm` ->
`t4a-gemm::gevv`), PR #472 fused-only `tall_tiny` (`0730beee`), and fused (`<= 64 KiB`) +
L1-tiled single-destination-column (`> 64 KiB`) `tall_tiny`:

| `m` | `317f20f7` `(2,2)` ns/call (ns/row) | `0730beee` fused `(2,2)` ns/call (ns/row) | **after** `(2,2)` ns/call (ns/row) | `317f20f7` `(2,3)` ns/call (ns/row) | `0730beee` fused `(2,3)` ns/call (ns/row) | **after** `(2,3)` ns/call (ns/row) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 82.0 (0.641) | 34.9 (0.272) | 32.6 (0.255) | 95.2 (0.744) | 42.7 (0.333) | 40.8 (0.319) |
| 256 | 152.1 (0.594) | 53.2 (0.208) | 51.7 (0.202) | 176.8 (0.691) | 69.5 (0.271) | 68.6 (0.268) |
| 418 | 241.2 (0.577) | 75.5 (0.181) | 74.7 (0.179) | 283.0 (0.677) | 96.5 (0.231) | 95.5 (0.228) |
| 640 | 357.3 (0.558) | 110.5 (0.173) | 108.8 (0.170) | 421.8 (0.659) | 152.8 (0.239) | 151.9 (0.237) |
| 1024 | 563.6 (0.550) | 162.4 (0.159) | 160.7 (0.157) | 300.6 (0.294) | 235.9 (0.230) | 235.4 (0.230) |
| 1638 | 318.9 (0.195) | 244.4 (0.149) | 243.6 (0.149) | 467.0 (0.285) | 319.3 (0.195) | 320.7 (0.196) |
| 4096 | 759.4 (0.185) | 1345.8 (0.329) | 762.2 (0.186) | 1130.2 (0.276) | 2672.1 (0.652) | 1135.2 (0.277) |
| 30000 | 10112.4 (0.337) | 20769.6 (0.692) | 7767.6 (0.259) | 16284.4 (0.543) | 22751.4 (0.758) | 11096.9 (0.370) |

Spot checks on `f64` `(3, 3)`, `f32`, `c64`, and `c32` on Apple M5 Max:
- `f64 (4096, 3, 3)`: `317f20f7` 3620 ns (0.884) -> `0730beee` 2978 ns (0.727) -> **after 1882 ns (0.459)**.
- `f64 (30000, 3, 3)`: `317f20f7` 24100 ns (0.803) -> `0730beee` 22524 ns (0.751) -> **after 15055 ns (0.502)**.
- `c64 (4096, 2, 3)`: `317f20f7` 7198 ns (1.757) -> **after 5777 ns (1.410)**; `(30000, 2, 3)`: 52592 ns -> **42216 ns**.
- `f32 (4096, 2, 2)`: `317f20f7` 393 ns (0.096) -> **after 304 ns (0.074)**; `(30000, 2, 3)`: 7968 ns -> **6054 ns**.
- Guard shapes (`f64` `(4,4,4)`, `(8,8,8)`, `(16,16,16)`, `(4,28,28)`, `(28,28,4)`) remain on `NanoGemm`.

## Re-measurement at `3b350093` (x86_64 i9-13900HX)

Release build (`--release`, `rustc 1.96.0`), `minisforum` (Intel Core i9-13900HX, `x86_64`,
24 logical CPUs, single 36 MiB L3 domain, `powersave`, `no_turbo = 1`, reported CPU frequency up
to 2200 MHz and `CPU(s) scaling MHz` 74%, pinned `taskset -c 0`, `Par::Seq`, `Accum::Replace`,
`alpha = 1.0`, `f64`, column-major `Mat<f64>`, best of 7 timed loops). Before = `317f20f7`
(volume-only gate), after = `3b350093` (branch head; release code same as `54ab1f08`).

| shape `(m, k, n)` | before ns/call | ns/row | after ns/call | ns/row | before/after |
|---|---:|---:|---:|---:|---:|
| `(128, 2, 2)` | 151.71 | 1.1853 | 56.67 | 0.4428 | 2.68x |
| `(1024, 2, 2)` | 1035.43 | 1.0112 | 261.72 | 0.2556 | 3.96x |
| `(1025, 2, 2)` | 1526.96 | 1.4897 | 263.15 | 0.2567 | 5.80x |
| `(4096, 2, 2)` | 6165.71 | 1.5053 | 2501.56 | 0.6107 | 2.46x |
| `(30000, 2, 2)` | 42797.16 | 1.4266 | 19557.53 | 0.6519 | 2.19x |
| `(682, 2, 3)` | 790.60 | 1.1592 | 273.43 | 0.4009 | 2.89x |
| `(683, 2, 3)` | 1092.90 | 1.6001 | 273.41 | 0.4003 | 4.00x |
| `(4096, 2, 3)` | 7761.35 | 1.8949 | 3659.78 | 0.8935 | 2.12x |
| `(30000, 2, 3)` | 50520.74 | 1.6840 | 28850.71 | 0.9617 | 1.75x |
| `(409, 5, 2)` (unchanged route) | 587.42 | 1.4362 | 589.30 | 1.4408 | 1.00x |
| `(410, 5, 2)` (unchanged route) | 845.20 | 2.0615 | 814.23 | 1.9859 | 1.04x |
| `(4, 4, 4)` guard | 47.93 | 11.9817 | 48.06 | 12.0154 | 1.00x |
| `(8, 8, 8)` guard | 71.42 | 8.9277 | 72.08 | 9.0106 | 0.99x |
| `(16, 16, 16)` guard | 327.91 | 20.4942 | 328.83 | 20.5519 | 1.00x |
| `(4, 28, 28)` guard | 329.43 | 82.3580 | 328.55 | 82.1378 | 1.00x |
| `(28, 28, 4)` guard | 259.97 | 9.2847 | 260.73 | 9.3118 | 1.00x |

## AVX-512 adjustment: the controls above 64 KiB (Zen 5, Ryzen AI 9 HX 470)

The x86_64 tables above have no `k = n = 3, 4` cell beyond 64 KiB, and the Zen 5 table predates the
tiled route. Re-measuring those controls showed that the tall-tiny routes had slowed them down.
Local non-campaign scan on the shared host `evo` (`performance` governor, boost **on**, one pinned
core, load average about 2, best of 9 loops, `Par::Seq`, `Accum::Replace`, `alpha = 1`): all nine
`(k, n)` pairs, four dtypes, footprints `m * (k + n) * size_of::<T>()` from 48 KiB to 1600 KiB.
The routes were compared as whole builds through the public `matmul`: `317f20f7` (`nano_gemm` up to
`16^3`, then AVX-512 `private_gemm_x86`), `0730beee` (fused at every size), `bd9a9b2c` (fused, then
tiled). Ratios are `317f20f7` time over the other build's time, so below 1 is a regression:

| cells | tiled (`bd9a9b2c`) | fused (`0730beee`) |
|---|---|---|
| `f64`/`f32`, above 64 KiB | 0.72-1.69 | 1.17-2.11 |
| `c64`/`c32`, `k = n = 2`, above 64 KiB | 0.89-1.15 | 0.97-1.24 |
| `c64`/`c32`, other `(k, n)`, `m * n * k > 16^3` | 0.75-1.04 | 0.72-1.06 |

Rule chosen from it (`adjust_tall_tiny_route_for_avx512`, applied to tall-tiny routes only):

- `f64`/`f32`: always the fused kernel. It won every cell, so the 64 KiB bound has no use here.
- `c64`/`c32`: the fused kernel for `k = n = 2` or `m * n * k <= 16^3` (there it replaces the much
  slower `nano_gemm`), the general kernel otherwise.

The condition is "the general kernel runs AVX-512", the instruction set `private_gemm_x86` itself
is given. Zen 5 is the only AVX-512 host measured; Intel AVX-512 is not. AVX2-only hosts keep the
tiled route: on the i9-13900HX `(4096, 2, 2)` went from 0.99 (fused) to 0.61 ns/row (tiled). aarch64
is untouched. The Zen 5 `c64` `(683, 2, 3)` general figure in the older table (1.58 ns/row, called
directly) is not reproduced through the public `matmul` of `317f20f7` (1.03 ns/row at `m = 816`);
the difference was not investigated. The `x86-v4` feature build was not measured.

After the change, against `317f20f7`, best of two alternating passes, footprints 48 KiB to 40 MB:

| dtype | geometric mean per footprint | slowest cell |
|---|---|---|
| `f64` | 1.25-1.70 | 1.12 |
| `f32` | 1.25-1.71 | 1.12 |
| `c64` | 1.00-1.33 | 0.92 (`(512000, 3, 2)`, same general route in both builds) |
| `c32` | 0.99-1.01 | 0.95 (`(1536, 2, 2)`, 0.348 -> 0.367 ns/row) |

`f64` cells of the issue, controls and guards at `d2ba3898` (ns/row; best of two alternating passes
of 15 loops, load average 4.9 falling to 2.5 with the CPU 94% idle at the start; before #438 =
`317f20f7`, `main` = `bd9a9b2c`):

| `(m, k, n)` | before #438 | `main` | this PR | before/PR | main/PR |
|---|---:|---:|---:|---:|---:|
| `(128, 2, 2)` | 0.481 | 0.191 | 0.188 | 2.56x | 1.01x |
| `(256, 2, 2)` | 0.442 | 0.142 | 0.141 | 3.14x | 1.01x |
| `(512, 2, 2)` | 0.429 | 0.123 | 0.123 | 3.49x | 1.00x |
| `(1024, 2, 2)` | 0.406 | 0.115 | 0.112 | 3.64x | 1.03x |
| `(1025, 2, 2)` | 0.220 | 0.115 | 0.112 | 1.96x | 1.02x |
| `(1638, 2, 2)` | 0.234 | 0.139 | 0.141 | 1.67x | 0.99x |
| `(4096, 2, 2)` | 0.248 | 0.186 | 0.137 | 1.82x | 1.36x |
| `(128, 2, 3)` | 0.600 | 0.236 | 0.234 | 2.56x | 1.01x |
| `(256, 2, 3)` | 0.547 | 0.195 | 0.194 | 2.82x | 1.00x |
| `(512, 2, 3)` | 0.525 | 0.173 | 0.172 | 3.05x | 1.00x |
| `(1024, 2, 3)` | 0.288 | 0.164 | 0.162 | 1.77x | 1.01x |
| `(1025, 2, 3)` | 0.288 | 0.171 | 0.168 | 1.71x | 1.02x |
| `(1638, 2, 3)` | 0.281 | 0.185 | 0.184 | 1.53x | 1.00x |
| `(4096, 2, 3)` | 0.301 | 0.272 | 0.169 | 1.79x | 1.61x |
| `(128, 3, 3)` | 0.639 | 0.309 | 0.306 | 2.09x | 1.01x |
| `(256, 3, 3)` | 0.597 | 0.266 | 0.264 | 2.26x | 1.01x |
| `(512, 3, 3)` | 0.401 | 0.247 | 0.246 | 1.63x | 1.00x |
| `(1024, 3, 3)` | 0.356 | 0.240 | 0.239 | 1.49x | 1.00x |
| `(1025, 3, 3)` | 0.359 | 0.252 | 0.253 | 1.42x | 0.99x |
| `(1638, 3, 3)` | 0.350 | 0.344 | 0.243 | 1.44x | 1.41x |
| `(4096, 3, 3)` | 0.385 | 0.421 | 0.230 | 1.68x | 1.83x |
| `(128, 4, 4)` | 0.816 | 0.533 | 0.514 | 1.59x | 1.04x |
| `(256, 4, 4)` | 0.752 | 0.472 | 0.457 | 1.64x | 1.03x |
| `(512, 4, 4)` | 0.591 | 0.459 | 0.430 | 1.37x | 1.07x |
| `(1024, 4, 4)` | 0.548 | 0.457 | 0.420 | 1.31x | 1.09x |
| `(1025, 4, 4)` | 0.555 | 0.482 | 0.436 | 1.27x | 1.11x |
| `(1638, 4, 4)` | 0.532 | 0.730 | 0.424 | 1.26x | 1.72x |
| `(4096, 4, 4)` | 0.555 | 0.656 | 0.405 | 1.37x | 1.62x |
| `(4, 4, 4)` | 5.264 | 5.435 | 5.409 | 0.97x | 1.00x |
| `(8, 8, 8)` | 3.950 | 4.019 | 3.985 | 0.99x | 1.01x |
| `(16, 16, 16)` | 8.860 | 8.973 | 8.935 | 0.99x | 1.00x |
| `(4, 28, 28)` | 37.582 | 37.957 | 37.735 | 1.00x | 1.01x |
| `(28, 28, 4)` | 4.284 | 4.325 | 4.314 | 0.99x | 1.00x |
| `(28, 4, 28)` | 5.033 | 5.053 | 5.093 | 0.99x | 0.99x |
| `(409, 5, 2)` | 0.635 | 0.653 | 0.644 | 0.99x | 1.01x |
| `(410, 5, 2)` | 0.436 | 0.435 | 0.434 | 1.00x | 1.00x |

Results: `f64` and `f32` outputs are bit-identical across the three builds on every cell compared.
`c64`/`c32` cells that return to the general kernel differ from `bd9a9b2c` by at most 1.9 eps
(relative, complex modulus) in about a third of the entries, and equal `317f20f7` bit for bit.
The 1.9 eps is the largest value observed, not a worst-case bound: on an AVX2 host (i9-13900HX) the
general kernel against the old small kernel gave up to 1.98 eps over 40 random input sets. The test
`tall_tiny_rerouted_complex_products_stay_within_1_9_eps_of_old_route` checks 1.9 eps on fixed inputs.
## Verification conclusions and constraints

- Verified locally on x86_64 and aarch64 (Apple M5 Max): route-level and end-to-end dispatch
  regression tests (`tall_tiny_gate_routes_affected_shapes_to_small_kernel_and_keeps_cubic_on_nano`,
  `tall_tiny_tiled_route_boundary_and_numerical_contract`,
  `tall_tiny_gate_preserves_split_complex`,
  `tall_tiny_width_one_team_dispatches_to_small_kernel`), post-accumulation scaling test
  (`tall_tiny_scales_after_dot_product`), 4-dtype numerical & conjugation tests
  (`tall_tiny_small_kernel_matches_fallback_across_dtypes_and_conj`,
  `tall_tiny_tiled_route_boundary_and_numerical_contract`), `linalg::matmul`, `linalg::lu`,
  `no_step_alloc`, `no_std` build, and ISA gate (`scripts/check-isa-gate.sh` on x86_64).
- All timings in this record are local, non-campaign probes on shared worker hosts (`minisforum`:
  `no_turbo = 1`, `powersave`, single L3 domain so no out-of-domain observer; `evo`: `boost = 1`,
  loadavg > 0). The earlier `minisforum` guard table is not a fresh 3% acceptance check
  (`(4, 4, 4)` was 45.7 vs 44.0 ns/call, +3.9%).
- This test-only PR adds exact old-`16^3` boundary assertions for unaffected
  contiguous shapes (`(409/410, 5, 2)`, `(409/410, 2, 5)`, `(273/274, 5, 3)`, `(163/164, 5, 5)`)
  at both route-selector and public-`matmul` dispatch levels.
- Quiet-host `faer-benchmark` campaign acceptance (x86-64 `evo2` and AArch64 Apple M-series,
  including affected guard cells) and adding the `m x 2 x 2` / `m x 2 x 3` (`m in
  {256, 1024, 1025, 4096}`) cells to `faer-benchmark` remain open with the bench lead; `#438`
  stays open until that campaign acceptance lands. Upstream faer was not measured separately
  (`NANO_GEMM_THRESHOLD = 16^3` is inherited from upstream).

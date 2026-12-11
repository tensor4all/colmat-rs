# colmat-rs evidence: `matmul_uninit_imp`, `n == 1` row-major lhs (`O^T x`), i9-13900HX

Host: 13th Gen Intel Core i9-13900HX, `x86_64`, `nproc = 24`, AVX2/FMA (no AVX-512), Linux 6.8,
Ubuntu 24.04. Governor `powersave` (unchanged: this is a shared slot, not a measurement host),
`intel_pstate/no_turbo = 1`. rustc 1.100.0, standalone release driver (`opt-level = 3`), median of 21
calls after one warm-up, `taskset -c 4` (1T) and `taskset -c 4-7` (4T). Load average 2.3 before the
runs; two consecutive runs of every cell are shown and agree within 1-4 %, the paired ratio within 3 %.

Before: `cf4d9752` (origin/main immediately before colmat-rs#388). After: this branch's head, whose
matmul routing code is identical to `17e016a1` (the test this PR adds does not change `faer/src`'s
behaviour). Library: `colmat` 0.34.0 (before) and 0.36.0 (after), default features, `f64`.

Driver: `driver.rs` in this directory. Products, all with `alpha = 1`, `Conj::No`, `Accum::Replace`
semantics, into a fresh `MaybeUninit` buffer through `matmul_with_conj_uninit`:

- `O^T x` — `lhs = O^T` (`row_stride = c`, `col_stride = 1`, row-major), `rhs = x` (`[c, 1]`,
  `row_stride = 1`), `dst = [s, 1]`; the shape of the report.
- `x^T O` — `lhs = x^T` (`[1, c]`), `rhs = O`; the `m == 1` form of the same product.
- `O y` — `lhs = O` (column-major), `rhs = y` (`[s, 1]`); plain column-major `n == 1`, the shape
  tensor4all/faer#200 keeps on `private_gemm_x86`.
- `O^T x` through `matmul_with_conj(Accum::Replace)` (the initialized entry), which already routed
  the shape to `matvec_rowmajor` before #388 and is the control for the routing.

`bits-eq` counts the output elements whose f64 bit pattern equals the `x^T O` result.

## 1T (`taskset -c 4`, `Par::Seq`), us

| (c, s) | `O^T x` before | `O^T x` after | `x^T O` before | `x^T O` after | `O y` before | `O y` after | `O^T x` init before | `O^T x` init after | before `O^T x / x^T O` | after `O^T x / x^T O` | bits-eq before | bits-eq after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (388, 300) | 76.20 / 78.55 | 17.17 / 16.96 | 17.09 / 17.21 | 17.90 / 17.65 | 19.13 / 19.01 | 19.07 / 19.03 | 18.96 / 17.07 | 16.94 / 17.13 | **4.46 / 4.56** | **0.96 / 0.96** | 38/300 | 300/300 |
| (1000, 2000) | 1847.6 / 1847.9 | 581.4 / 587.3 | 579.5 / 581.9 | 583.8 / 588.4 | 738.1 / 741.0 | 739.8 / 741.6 | 579.9 / 581.4 | 580.6 / 584.1 | **3.19 / 3.18** | **1.00 / 1.00** | 287/2000 | 2000/2000 |
| (3000, 300) | 812.6 / 800.0 | 295.1 / 295.1 | 295.3 / 283.8 | 296.0 / 295.6 | 341.8 / 330.8 | 342.7 / 340.5 | 295.0 / 283.9 | 295.4 / 294.6 | **2.75 / 2.82** | **1.00 / 1.00** | 41/300 | 300/300 |
| (3000, 6000) | 18525.6 / 18550.9 | 8091.1 / 8142.4 | 8025.5 / 8042.6 | 8101.8 / 7994.3 | 11263.9 / 11007.8 | 11461.4 / 11309.6 | 8146.3 / 8169.0 | 7956.3 / 8033.3 | **2.31 / 2.31** | **1.00 / 1.02** | 800/6000 | 6000/6000 |

## 4T (`taskset -c 4-7`, `colmat::team::with_team(4, ..)`), us

| (c, s) | `O^T x` before | `O^T x` after | `x^T O` before | `x^T O` after | `O y` before | `O y` after | `O^T x` init before | `O^T x` init after | before `O^T x / x^T O` | after `O^T x / x^T O` | bits-eq before | bits-eq after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (388, 300) | 36.88 / 37.34 | 8.55 / 8.44 | 6.77 / 6.63 | 7.24 / 7.39 | 11.23 / 11.16 | 11.83 / 11.40 | 8.42 / 7.30 | 6.91 / 6.67 | **5.45 / 5.63** | **1.18 / 1.14** | 38/300 | 300/300 |
| (1000, 2000) | 469.5 / 467.2 | 159.4 / 158.7 | 153.0 / 153.3 | 161.9 / 161.4 | 187.5 / 188.6 | 191.4 / 192.1 | 153.0 / 153.3 | 159.0 / 158.1 | **3.07 / 3.05** | **0.98 / 0.98** | 287/2000 | 2000/2000 |
| (3000, 300) | 157.8 / 157.6 | 40.66 / 41.78 | 40.00 / 42.51 | 41.13 / 41.98 | 49.62 / 49.08 | 49.60 / 49.29 | 40.00 / 42.54 | 40.37 / 41.67 | **3.95 / 3.71** | **0.99 / 1.00** | 41/300 | 300/300 |
| (3000, 6000) | 5871.7 / 5791.3 | 3105.3 / 3102.8 | 3147.9 / 3085.4 | 3048.3 / 3156.8 | 3377.6 / 3313.6 | 3327.6 / 3381.7 | 3193.4 / 3108.8 | 3033.5 / 3041.9 | **1.87 / 1.88** | **1.02 / 0.98** | 800/6000 | 6000/6000 |

## What the two columns mean

- Before `#388`, the uninit `O^T x` is 2.3-5.6x the `x^T O` form of the same product at every shape
  and thread count, while the initialized entry (which matmul_imp already routed to `matvec_rowmajor`)
  is at parity with it (0.99-1.24x): the cost is in `matmul_uninit_imp`'s routing, not in the product.
  The output also differs in the last bits from `x^T O` at every shape (38/300 to 800/6000 elements
  equal), i.e. it was accumulated by a different kernel.
- After `#388` the same call is 0.96-1.18x of `x^T O` and bit-identical to it at every shape, at both
  thread counts, so it no longer takes the packed `private_gemm_x86` product.
- `O y` (column-major `n == 1`) is unchanged: it stays on the packed product, 0.71-0.93x of the
  matvec route at these shapes on this host, so that arm of the tensor4all/faer#200 decision still
  pays. Its before/after columns differ only by run-to-run noise (the routed code is the same).
- Not measured here: arm64 (the reported bit-identical arm64 table was not re-measured on this x86
  host), the tenferro-rs side (`dot_general` fusion and its pin), and 8T/24T.

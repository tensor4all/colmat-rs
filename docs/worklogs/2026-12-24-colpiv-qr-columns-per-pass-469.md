# Column-pivoted QR: four columns per pass of the trailing update (colmat-rs#469)

## Decisions

- Every step of the factorization applies the previous reflector to the trailing block and, in the
  same pass, forms the products with the next one (`update_mat_and_dot_simd`). `main` does this one
  column at a time, so each element of the block costs one load of `A10` and one of `B10` besides
  its own load and store. The kernel now takes four columns per pass, and the last `n % 4` columns
  go through the previous loop.
- #469 blamed the missing blocking (level 2 against LAPACK's `laqps`). That was wrong. A `laqps`
  panel version was written and dropped: `c64` 1656x772 at one thread was level with `main`, and
  8 threads were much slower. Half of its work is still a matrix-vector product, and that product
  has the same one-column pass (233 ms through `matmul`, 115 ms with four columns per pass).
- The width follows from the registers of the target and has a measured cap. A pass needs one
  accumulator per column next to an element of `A10`, of `B10` and of the updated column (three
  registers, or six for complex scalars, whose multiply-add takes each operand in two forms). The
  coefficients stay constant during a pass, so AVX2 multiply-adds can take them from memory. That
  allows more than four columns with 16 registers. The cap of four is the measurement below.
- The columns are divided between threads at multiples of four. Otherwise every thread has columns
  left over, and which columns share a pass depends on the thread count. With whole passes a
  column's result does not depend on the partition, which the existing test of `max_rank` on a team
  against a sequential run needs.

## The width

Speed relative to one column per pass, one thread, `rand` input, two runs of the sweep; Zen 3+
(Ryzen 9 6900HX), AVX2, 32 KiB 8-way L1. At 1024 rows the leading dimension is a multiple of 4096
bytes for every scalar, at 936 rows for none.

| size | scalar | one column, ms | 2 | 3 | 4 | 6 | 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | `f32` | 0.037 | 1.06/1.06 | 1.06/1.09 | 1.03/1.06 | 1.00/1.03 | 0.95/0.95 |
| 64 | `f64` | 0.040 | 1.08/1.08 | 1.14/1.14 | 1.14/1.14 | 1.11/1.14 | 1.03/1.05 |
| 64 | `c32` | 0.058 | 1.20/1.21 | 1.31/1.29 | 1.28/1.29 | 1.26/1.23 | 1.16/1.16 |
| 64 | `c64` | 0.082 | 1.19/1.21 | 1.37/1.37 | 1.39/1.39 | 1.39/1.34 | 1.01/1.00 |
| 72 | `f32` | 0.046 | - | 1.12/1.12 | 1.10/1.10 | 1.07/1.07 | 1.00/1.00 |
| 72 | `f64` | 0.051 | - | 1.16/1.16 | 1.19/1.16 | 1.11/1.13 | 1.04/1.06 |
| 72 | `c32` | 0.076 | - | 1.33/1.32 | 1.31/1.32 | 1.29/1.28 | 1.17/1.15 |
| 72 | `c64` | 0.108 | - | 1.38/1.37 | 1.38/1.38 | 1.38/1.37 | 0.94/0.98 |
| 232 | `f32` | 0.560 | - | 1.22/1.21 | 1.25/1.24 | 1.16/1.15 | 1.09/1.09 |
| 232 | `f64` | 0.820 | - | 1.21/1.22 | 1.20/1.20 | 1.10/1.10 | 1.05/1.05 |
| 232 | `c32` | 1.421 | - | 1.40/1.40 | 1.38/1.41 | 1.36/1.40 | 1.21/1.20 |
| 232 | `c64` | 2.447 | - | 1.35/1.37 | 1.35/1.39 | 1.38/1.35 | 0.79/0.86 |
| 256 | `f32` | 0.710 | 1.09/1.09 | 1.21/1.21 | 1.23/1.23 | 1.13/1.12 | 1.07/1.07 |
| 256 | `f64` | 1.100 | 1.08/1.06 | 1.12/1.07 | 1.13/1.08 | 1.04/1.01 | 0.96/0.97 |
| 256 | `c32` | 1.879 | 1.13/1.13 | 1.32/1.35 | 1.36/1.38 | 1.35/1.33 | 1.14/1.18 |
| 256 | `c64` | 3.263 | 1.05/1.06 | 1.25/1.27 | 1.27/1.25 | 1.22/1.08 | 0.62/0.49 |
| 936 | `f32` | 24.879 | - | 1.28/1.28 | 1.31/1.30 | 1.22/1.24 | 1.20/1.21 |
| 936 | `f64` | 45.404 | - | 1.27/1.24 | 1.26/1.24 | 1.19/1.17 | 1.16/1.14 |
| 936 | `c32` | 71.187 | - | 1.32/1.31 | 1.35/1.32 | 1.41/1.35 | 1.10/1.07 |
| 936 | `c64` | 175.751 | - | 1.45/1.48 | 1.57/1.59 | 1.66/1.68 | 1.02/1.06 |
| 1024 | `f32` | 32.858 | 0.99/0.97 | 1.07/1.05 | 1.07/1.04 | 0.96/0.93 | 0.51/0.49 |
| 1024 | `f64` | 63.945 | 1.04/1.01 | 1.12/1.09 | 1.13/1.09 | 0.98/1.00 | 0.52/0.51 |
| 1024 | `c32` | 94.511 | 1.01/1.01 | 1.22/1.23 | 1.24/1.25 | 1.21/1.20 | 0.54/0.54 |
| 1024 | `c64` | 263.330 | 1.25/1.21 | 1.57/1.49 | 1.67/1.57 | 1.66/1.46 | 0.82/0.67 |

- Four is best or within 3% of the best width, except for complex 936x936, where six is up to 6%
  faster. For real scalars six is never faster than four and up to 11% slower, although its registers fit.
- Eight columns lose half the speed at 1024x1024 but not at 936x936: ten streams at the same
  offset in the page do not fit the eight ways of an L1 set. Six columns and the two sources fill
  the eight ways exactly.
- At 8 threads (four cores with two threads each) three and four are within 7% of each other.
- The assembly of the four-column loops has no vector stores to the stack; the complex ones read
  their coefficients from there.

## Verification conclusions and constraints

`main` (`6e53d244`) against the branch, calls interleaved in one process, medians in ms and speedup;
4 and 8 threads share the four cores (eight hardware threads) reserved for measurements. Input `rand`:

| shape | threads | `f32` | `f64` | `c32` | `c64` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32x32 | 1 | 0.0108 → 0.0098 (1.10) | 0.0107 → 0.0095 (1.14) | 0.0133 → 0.012 (1.10) | 0.0167 → 0.0136 (1.23) |
| 32x32 | 4 | 0.0112 → 0.0112 (0.99) | 0.0115 → 0.0111 (1.04) | 0.0144 → 0.0135 (1.07) | 0.0179 → 0.0147 (1.22) |
| 32x32 | 8 | 0.0117 → 0.0118 (0.99) | 0.012 → 0.0114 (1.05) | 0.0154 → 0.0147 (1.04) | 0.0186 → 0.0155 (1.21) |
| 48x48 | 1 | 0.0213 → 0.0192 (1.11) | 0.0214 → 0.0188 (1.14) | 0.0293 → 0.0258 (1.14) | 0.0408 → 0.0304 (1.34) |
| 48x48 | 4 | 0.0218 → 0.021 (1.04) | 0.023 → 0.021 (1.09) | 0.0316 → 0.0273 (1.16) | 0.0431 → 0.0355 (1.21) |
| 48x48 | 8 | 0.0221 → 0.022 (1.00) | 0.0235 → 0.0217 (1.08) | 0.033 → 0.0286 (1.15) | 0.0446 → 0.0335 (1.33) |
| 64x64 | 1 | 0.0343 → 0.0311 (1.10) | 0.0371 → 0.0324 (1.15) | 0.0572 → 0.0443 (1.29) | 0.0786 → 0.0574 (1.37) |
| 64x64 | 4 | 0.0351 → 0.0337 (1.04) | 0.0394 → 0.0351 (1.12) | 0.0606 → 0.0471 (1.29) | 0.0848 → 0.0615 (1.38) |
| 64x64 | 8 | 0.0362 → 0.0353 (1.03) | 0.0408 → 0.0366 (1.11) | 0.0629 → 0.0492 (1.28) | 0.0878 → 0.0633 (1.39) |
| 96x96 | 1 | 0.0745 → 0.0656 (1.14) | 0.0895 → 0.0746 (1.20) | 0.15 → 0.108 (1.39) | 0.216 → 0.154 (1.40) |
| 96x96 | 4 | 0.0763 → 0.0697 (1.09) | 0.0938 → 0.0798 (1.18) | 0.16 → 0.115 (1.40) | 0.21 → 0.159 (1.32) |
| 96x96 | 8 | 0.0794 → 0.0724 (1.10) | 0.0977 → 0.0831 (1.18) | 0.165 → 0.118 (1.39) | 0.218 → 0.166 (1.31) |
| 128x128 | 1 | 0.138 → 0.116 (1.20) | 0.173 → 0.145 (1.20) | 0.304 → 0.217 (1.40) | 0.462 → 0.343 (1.35) |
| 128x128 | 4 | 0.144 → 0.122 (1.18) | 0.182 → 0.153 (1.19) | 0.296 → 0.218 (1.35) | 0.384 → 0.31 (1.24) |
| 128x128 | 8 | 0.148 → 0.127 (1.17) | 0.189 → 0.159 (1.19) | 0.312 → 0.229 (1.36) | 0.407 → 0.325 (1.25) |
| 256x256 | 1 | 0.703 → 0.575 (1.22) | 1.11 → 0.98 (1.13) | 1.84 → 1.37 (1.34) | 3.2 → 2.6 (1.23) |
| 256x256 | 4 | 0.678 → 0.572 (1.19) | 0.874 → 0.809 (1.08) | 1.19 → 0.966 (1.23) | 1.61 → 1.45 (1.11) |
| 256x256 | 8 | 0.705 → 0.604 (1.17) | 0.912 → 0.833 (1.09) | 1.27 → 1.04 (1.22) | 1.6 → 1.45 (1.10) |
| 512x512 | 1 | 4.47 → 3.94 (1.13) | 7.82 → 7.31 (1.07) | 12.5 → 10.2 (1.23) | 23.2 → 19 (1.22) |
| 512x512 | 4 | 2.65 → 2.41 (1.10) | 3.66 → 3.76 (0.97) | 5.28 → 4.6 (1.15) | 8.78 → 7.58 (1.16) |
| 512x512 | 8 | 2.77 → 2.54 (1.09) | 3.76 → 3.77 (1.00) | 6.33 → 4.86 (1.30) | 6.64 → 6.67 (1.00) |
| 2000x3 | 1 | 0.0067 → 0.0067 (1.00) | 0.0086 → 0.0086 (1.00) | 0.0134 → 0.0133 (1.00) | 0.0159 → 0.0159 (1.00) |
| 2000x3 | 4 | 0.007 → 0.007 (0.99) | 0.009 → 0.009 (1.00) | 0.014 → 0.0139 (1.00) | 0.0165 → 0.0165 (1.00) |
| 2000x3 | 8 | 0.0072 → 0.0072 (1.00) | 0.0092 → 0.0093 (1.00) | 0.0142 → 0.0142 (1.00) | 0.0169 → 0.0168 (1.00) |
| 40x7 | 1 | 0.0016 → 0.0015 (1.04) | 0.0017 → 0.0017 (1.01) | 0.0021 → 0.0022 (0.96) | 0.0026 → 0.0025 (1.07) |
| 40x7 | 4 | 0.0019 → 0.0019 (1.00) | 0.002 → 0.0019 (1.01) | 0.0024 → 0.0024 (0.99) | 0.0028 → 0.0027 (1.02) |
| 40x7 | 8 | 0.002 → 0.002 (1.02) | 0.002 → 0.0021 (0.99) | 0.0026 → 0.0026 (0.98) | 0.0029 → 0.0029 (1.00) |
| 1024x1024 | 1 | 31.2 → 29.2 (1.07) | 61.1 → 52.4 (1.17) | 93.4 → 73.2 (1.28) | 245 → 161 (1.52) |
| 1024x1024 | 4 | 13.2 → 12.8 (1.04) | 22.6 → 21.7 (1.04) | 33.1 → 28.3 (1.17) | 82.1 → 60.4 (1.36) |
| 1024x1024 | 8 | 11.2 → 11.3 (0.99) | 18.3 → 16.2 (1.14) | 33 → 23.5 (1.40) | 66.8 → 58.1 (1.15) |
| 1656x772 | 1 | 32.5 → 26.7 (1.22) | 72.7 → 55.4 (1.31) | 109 → 80.1 (1.36) | 301 → 191 (1.58) |
| 1656x772 | 4 | 13.9 → 12.2 (1.15) | 27.2 → 21.5 (1.27) | 37.5 → 29.6 (1.26) | 109 → 77.3 (1.42) |
| 1656x772 | 8 | 10.9 → 10 (1.08) | 18.7 → 15.9 (1.17) | 31.4 → 26.7 (1.18) | 90 → 69.3 (1.30) |
| 512x2048 | 1 | 25.5 → 20.7 (1.23) | 45.5 → 40.8 (1.12) | 70.3 → 54.9 (1.28) | 221 → 129 (1.71) |
| 512x2048 | 4 | 10.6 → 9.23 (1.15) | 17.5 → 16.8 (1.04) | 24.8 → 21 (1.18) | 68.9 → 50.1 (1.38) |
| 512x2048 | 8 | 9.12 → 7.93 (1.15) | 16.1 → 13.1 (1.23) | 18.4 → 19.1 (0.96) | 54.8 → 38 (1.44) |
| 2048x512 | 1 | 20.4 → 18.9 (1.08) | 49 → 34.2 (1.43) | 63.2 → 49.1 (1.29) | 158 → 111 (1.42) |
| 2048x512 | 4 | 8.94 → 8.56 (1.04) | 18.2 → 15 (1.21) | 23.4 → 19.5 (1.20) | 52.8 → 41 (1.29) |
| 2048x512 | 8 | 7.32 → 7.46 (0.98) | 16.1 → 12.2 (1.32) | 17 → 14.9 (1.14) | 42 → 40.9 (1.03) |
| 2048x2048 | 1 | 526 → 374 (1.41) | 1383 → 969 (1.43) | 1699 → 1018 (1.67) | 3960 → 2541 (1.56) |
| 2048x2048 | 4 | 123 → 105 (1.18) | 572 → 456 (1.25) | 703 → 477 (1.47) | 1764 → 1377 (1.28) |
| 2048x2048 | 8 | 93.2 → 87 (1.07) | 479 → 437 (1.09) | 516 → 448 (1.15) | 1456 → 1370 (1.06) |

- One shape is slower: `f64` 512x512 on 4 threads by 1 to 4% (about 90 samples; 8 threads level).
  Its leading dimension is exactly 4096 bytes; 488x488 and 536x536 gain 11 to 12% at both thread
  counts. The other cells at 0.97 or less were level or faster with more samples.
- Decaying and rank-deficient input (128x128, 512x512) gains as much as `rand`. With the thin `Q`
  formed the gain is 1.03 to 1.51. The QR without pivoting, which does not use the kernel, is level
  (0.99 to 1.03, except one noisy 8-thread cell at 1.10).
- Residuals stay at the level of `main`. Independently of this change, pivoted QR on this machine
  sometimes returns a wrong factorization: a sequential `c64` 2048x2048 run ended with residual
  1.9e-3 for `main` and 1.4e-3 for the branch, and in six further calls of each one of the branch
  was wrong (8.8e-4) and the others were at 2e-15. One `c32` 512x512 call of `main` was wrong as
  well (4.2e-3). The cause is not known.
- Not measured: any other host, targets with 32 registers (AVX-512, NEON), where the cap of four is
  carried over and not tuned, the certified campaign of the adoption protocol, and upstream faer
  (its kernel has the same one-column loop as `main`).
- `rate::qr_col_pivot` still holds the throughput of the one-column kernel on the two calibration
  hosts, so the parallel gate opens somewhat early. It has to be measured again on those hosts.
- `matvec_rowmajor` has the same one-column weakness and is unchanged.
- The code of the column-pivoted QR grows by 36 KB for the four native scalars in a release binary.

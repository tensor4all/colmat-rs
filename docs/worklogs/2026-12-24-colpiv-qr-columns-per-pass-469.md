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
- The width follows from the registers of the target and has a measured cap. A real
  pass needs an element of `A10`, of `B10` and of the updated column, and one accumulator per column
  (7 registers for four columns). A complex pass needs `A10` and `B10` split into real and imaginary
  parts, the updated element, and two registers per column: its swapped copy, which becomes the new
  accumulator, and the old accumulator (13 for four columns). The coefficients stay constant during
  a pass, so AVX2 multiply-adds can take them from memory. The cap of four is the measurement below.
- The columns are divided between threads at multiples of four. Otherwise every thread has columns
  left over, and which columns share a pass depends on the thread count. With whole passes a
  column's result does not depend on the partition, which the existing test of `max_rank` on a team
  against a sequential run needs.
- The price is fewer tasks on narrow blocks: `n` columns make at most `ceil(n / 4)` tasks, so a block
  narrower than four columns per thread does not use every thread. In the tall-skinny cells below
  this costs nothing measurable against `main`, so it was kept.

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

**Status: development evidence from one WSL2 host, not acceptance.** The certified acceptance of
`docs/adoption-protocol.md` is pending. Missing are `fbench verify`, `candidate_compare.py`, the guard
cells on a measurement host (boost off, idle machine) and any target with 32 registers. The
maintainers have offered to run it on evo2; there is no result yet. The change is an EXPERIMENT until
then, and #469 stays open for it.

`main` (`64de0de3`) against the code of commit `3afe58dd`. The branch was rebased onto `main` at
`9ed2c94a` afterwards; `factor.rs` is the same file as in `3afe58dd`, and the timings were not taken
again on the new base. Calls interleaved in one process, medians in ms and speedup; 4 and 8 threads share the four
cores (eight hardware threads) reserved for measurements. Every timed output was compared bit for bit
with the first call of its configuration, and the residual of the last one was computed. Input `rand`:

| shape | threads | `f32` | `f64` | `c32` | `c64` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32x32 | 1 | 0.0107 → 0.01 (1.07) | 0.0106 → 0.0095 (1.11) | 0.0132 → 0.0122 (1.08) | 0.0168 → 0.0138 (1.21) |
| 32x32 | 4 | 0.0115 → 0.0118 (0.97) | 0.0117 → 0.0114 (1.03) | 0.0146 → 0.0134 (1.09) | 0.0184 → 0.0153 (1.20) |
| 32x32 | 8 | 0.0119 → 0.0124 (0.96) | 0.0123 → 0.0119 (1.03) | 0.0154 → 0.0142 (1.09) | 0.019 → 0.016 (1.19) |
| 48x48 | 1 | 0.0211 → 0.0198 (1.06) | 0.0213 → 0.0188 (1.13) | 0.0298 → 0.0256 (1.16) | 0.041 → 0.031 (1.32) |
| 48x48 | 4 | 0.0229 → 0.0218 (1.05) | 0.0233 → 0.0214 (1.09) | 0.0319 → 0.0273 (1.17) | 0.0442 → 0.034 (1.30) |
| 48x48 | 8 | 0.0226 → 0.0229 (0.99) | 0.0242 → 0.0224 (1.08) | 0.0337 → 0.0285 (1.18) | 0.0458 → 0.035 (1.31) |
| 64x64 | 1 | 0.0354 → 0.0326 (1.09) | 0.0376 → 0.0326 (1.16) | 0.0579 → 0.0462 (1.25) | 0.0799 → 0.0585 (1.37) |
| 64x64 | 4 | 0.0367 → 0.0356 (1.03) | 0.0399 → 0.0364 (1.10) | 0.0617 → 0.0474 (1.30) | 0.0857 → 0.0639 (1.34) |
| 64x64 | 8 | 0.0371 → 0.0364 (1.02) | 0.0412 → 0.0373 (1.10) | 0.0636 → 0.0491 (1.30) | 0.0885 → 0.0662 (1.33) |
| 96x96 | 1 | 0.0766 → 0.067 (1.14) | 0.0912 → 0.0753 (1.21) | 0.154 → 0.114 (1.35) | 0.216 → 0.158 (1.37) |
| 96x96 | 4 | 0.0799 → 0.0723 (1.10) | 0.0974 → 0.0823 (1.18) | 0.164 → 0.117 (1.39) | 0.217 → 0.167 (1.30) |
| 96x96 | 8 | 0.0812 → 0.0739 (1.10) | 0.1 → 0.0849 (1.18) | 0.167 → 0.12 (1.39) | 0.221 → 0.169 (1.31) |
| 128x128 | 1 | 0.138 → 0.116 (1.19) | 0.176 → 0.147 (1.20) | 0.303 → 0.225 (1.35) | 0.451 → 0.334 (1.35) |
| 128x128 | 4 | 0.145 → 0.126 (1.15) | 0.188 → 0.157 (1.20) | 0.307 → 0.227 (1.36) | 0.4 → 0.318 (1.26) |
| 128x128 | 8 | 0.151 → 0.129 (1.17) | 0.196 → 0.162 (1.21) | 0.324 → 0.234 (1.39) | 0.405 → 0.329 (1.23) |
| 256x256 | 1 | 0.694 → 0.562 (1.24) | 1.09 → 0.93 (1.17) | 1.84 → 1.43 (1.29) | 3.14 → 2.56 (1.23) |
| 256x256 | 4 | 0.707 → 0.594 (1.19) | 0.922 → 0.828 (1.11) | 1.28 → 1.03 (1.24) | 1.65 → 1.49 (1.11) |
| 256x256 | 8 | 0.747 → 0.636 (1.17) | 0.928 → 0.861 (1.08) | 1.36 → 1.08 (1.26) | 1.6 → 1.59 (1.00) |
| 512x512 | 1 | 4.43 → 3.78 (1.17) | 7.83 → 7.59 (1.03) | 12.6 → 10.5 (1.20) | 22.9 → 18.9 (1.21) |
| 512x512 | 4 | 2.71 → 2.54 (1.06) | 3.97 → 4.08 (0.97) | 5.32 → 4.88 (1.09) | 9.23 → 7.86 (1.17) |
| 512x512 | 8 | 2.89 → 2.53 (1.14) | 3.81 → 3.8 (1.00) | 6.8 → 6.36 (1.07) | 10.2 → 8.53 (1.19) |
| 2000x3 | 1 | 0.0067 → 0.0067 (1.00) | 0.0087 → 0.0086 (1.00) | 0.0135 → 0.0134 (1.00) | 0.0162 → 0.0162 (1.00) |
| 2000x3 | 4 | 0.007 → 0.0071 (1.00) | 0.009 → 0.009 (1.00) | 0.0142 → 0.0141 (1.00) | 0.0171 → 0.0171 (1.00) |
| 2000x3 | 8 | 0.0078 → 0.0078 (1.00) | 0.0099 → 0.0101 (0.98) | 0.0146 → 0.0147 (1.00) | 0.0173 → 0.0173 (1.00) |
| 40x7 | 1 | 0.0015 → 0.0015 (1.00) | 0.0017 → 0.0016 (1.02) | 0.0022 → 0.0021 (1.05) | 0.0025 → 0.0025 (1.02) |
| 40x7 | 4 | 0.0019 → 0.0019 (0.98) | 0.002 → 0.002 (1.01) | 0.0026 → 0.0026 (1.00) | 0.0029 → 0.0028 (1.01) |
| 40x7 | 8 | 0.0021 → 0.0021 (0.97) | 0.0021 → 0.0021 (0.99) | 0.0026 → 0.0026 (0.98) | 0.003 → 0.003 (0.99) |
| 1024x1024 | 1 | 31.9 → 30.1 (1.06) | 62.2 → 54.1 (1.15) | 94 → 74.7 (1.26) | 249 → 162 (1.54) |
| 1024x1024 | 4 | 13 → 12.9 (1.00) | 22.5 → 20.8 (1.08) | 32.7 → 27.8 (1.17) | 77.9 → 59.3 (1.31) |
| 1024x1024 | 8 | 11.6 → 11.9 (0.97) | 21.9 → 20.5 (1.07) | 34.6 → 22.5 (1.53) | 71.6 → 60.4 (1.19) |
| 1656x772 | 1 | 33.2 → 27.5 (1.21) | 72.3 → 53.1 (1.36) | 107 → 76.9 (1.40) | 310 → 190 (1.63) |
| 1656x772 | 4 | 13.5 → 12.1 (1.12) | 26.5 → 20.5 (1.29) | 37.5 → 29.6 (1.26) | 110 → 79.8 (1.38) |
| 1656x772 | 8 | 13.9 → 11 (1.27) | 25.1 → 17.8 (1.42) | 38.6 → 31 (1.25) | 93.8 → 70.3 (1.33) |
| 512x2048 | 1 | 25.9 → 21.2 (1.22) | 44.3 → 44.4 (1.00) | 72.3 → 52.9 (1.37) | 207 → 143 (1.45) |
| 512x2048 | 4 | 10.6 → 9.16 (1.16) | 16.8 → 16.6 (1.02) | 24.5 → 20.8 (1.18) | 63.6 → 52 (1.22) |
| 512x2048 | 8 | 9.27 → 8.45 (1.10) | 15.4 → 14 (1.10) | 21.1 → 17 (1.24) | 56.2 → 45 (1.25) |
| 2048x512 | 1 | 20.9 → 19 (1.09) | 48.6 → 34.6 (1.41) | 63.2 → 46.4 (1.36) | 154 → 114 (1.35) |
| 2048x512 | 4 | 8.64 → 8.66 (1.00) | 18.2 → 14.4 (1.27) | 23.2 → 19.6 (1.19) | 52.4 → 40.3 (1.30) |
| 2048x512 | 8 | 9.91 → 9.85 (1.01) | 13.9 → 11.7 (1.18) | 22.4 → 20.6 (1.09) | 33.8 → 42 (0.81) |
| 2048x2048 | 1 | 444 → 320 (1.39) | 1412 → 981 (1.44) | 1714 → 1024 (1.67) | 4089 → 2464 (1.66) |
| 2048x2048 | 4 | 124 → 106 (1.17) | 601 → 445 (1.35) | 684 → 511 (1.34) | 1657 → 1381 (1.20) |
| 2048x2048 | 8 | 99.1 → 81 (1.22) | 495 → 459 (1.08) | 528 → 484 (1.09) | 1478 → 1595 (0.93) |

- Two shapes are slower. `f32` 32x32 loses 3 to 4% at 8 threads in five process starts, and 3% at 4
  threads in the one start above. `f64` 512x512 loses up to 6% at 8 threads in six starts, 1 to 2% in
  the median. At 4 threads it is level over eight starts (0.97 to 1.03); a run before the rebase had
  shown a loss of 1 to 4% there. Its leading dimension is exactly 4096 bytes; 488x488 and 536x536 gain
  10 to 14% at 4 and 8 threads.
- `f32` 40x7 on a team is 2 to 3% slower in one start (0.05 us), not repeated. `f32` 1024x1024 at 8
  threads (0.97) was 0.97 to 1.10 in four more starts.
- The `c64` 8-thread cells of 2048x512 (0.81) and 2048x2048 (0.93) have five samples each and did not
  repeat: 1.05 to 1.22 in four more starts, and 1.03 to 1.06 in three.
- Decaying and rank-deficient input (128x128, 512x512) gains as much as `rand`. With the thin `Q`
  formed the gain is 1.01 to 1.40.

Tall-skinny input, where the rounding to four columns limits the number of tasks:

| shape | scalar | 1 thread | 4 threads | 8 threads |
| --- | --- | ---: | ---: | ---: |
| 4096x16 | `f64` | 0.21 → 0.192 (1.10) | 0.188 → 0.182 (1.03) | 0.196 → 0.192 (1.02) |
| 4096x16 | `c64` | 0.454 → 0.416 (1.09) | 0.331 → 0.33 (1.00) | 0.338 → 0.343 (0.98) |
| 4096x32 | `f64` | 0.641 → 0.548 (1.17) | 0.471 → 0.438 (1.07) | 0.461 → 0.431 (1.07) |
| 4096x32 | `c64` | 1.54 → 1.35 (1.14) | 0.918 → 0.903 (1.02) | 0.79 → 0.78 (1.01) |
| 4096x64 | `f64` | 2.05 → 1.61 (1.27) | 1.25 → 1.07 (1.17) | 1.15 → 1.09 (1.06) |
| 4096x64 | `c64` | 4.75 → 3.98 (1.19) | 2.29 → 2.18 (1.05) | 1.83 → 1.83 (1.00) |

Guard cells: families that this change does not touch, speedup of the branch over `main`:

| operation | shape | scalar | 1 thread | 4 threads | 8 threads |
| --- | --- | --- | ---: | ---: | ---: |
| QR without pivoting | 64x64 | `f64` | 1.01 | 1.03 | 0.99 |
| QR without pivoting | 64x64 | `c64` | 1.01 | 0.93 | 1.00 |
| QR without pivoting | 256x256 | `f64` | 0.99 | 0.99 | 0.99 |
| QR without pivoting | 256x256 | `c64` | 1.00 | 0.99 | 1.00 |
| QR without pivoting | 512x512 | `f64` | 1.01 | 0.99 | 0.98 |
| QR without pivoting | 512x512 | `c64` | 1.00 | 1.00 | 1.03 |
| QR without pivoting | 1656x772 | `f64` | 1.00 | 1.01 | 1.00 |
| QR without pivoting | 1656x772 | `c64` | 1.02 | 1.01 | 1.00 |
| LU, partial pivoting | 64x64 | `f64` | 0.99 | 1.00 | 0.99 |
| LU, partial pivoting | 64x64 | `c64` | 1.00 | 1.00 | 1.00 |
| LU, partial pivoting | 256x256 | `f64` | 0.99 | 0.99 | 1.00 |
| LU, partial pivoting | 256x256 | `c64` | 0.99 | 1.01 | 0.99 |
| LU, partial pivoting | 512x512 | `f64` | 0.99 | 1.01 | 1.01 |
| LU, partial pivoting | 512x512 | `c64` | 1.00 | 1.01 | 1.00 |
| LU, partial pivoting | 1656x772 | `f64` | 1.01 | 0.99 | 1.01 |
| LU, partial pivoting | 1656x772 | `c64` | 0.96 | 1.00 | 1.03 |
| matrix product | 64x64 | `f64` | 1.00 | 0.99 | 1.00 |
| matrix product | 64x64 | `c64` | 1.01 | 1.00 | 1.00 |
| matrix product | 256x256 | `f64` | 1.00 | 1.00 | 0.99 |
| matrix product | 256x256 | `c64` | 1.00 | 1.00 | 1.01 |
| matrix product | 512x512 | `f64` | 1.00 | 1.01 | 0.99 |
| matrix product | 512x512 | `c64` | 1.00 | 1.00 | 1.00 |
| matrix product | 1656x772 | `f64` | 1.00 | 1.00 | 1.01 |
| matrix product | 1656x772 | `c64` | 1.00 | 1.01 | 1.08 |

- The guard cells show what this host can resolve. `c64` 64x64 QR without pivoting at 4 threads was 0.93
  in one process and 0.96 to 1.01 in eight more; its source is the same in both.
- Residuals stay at the level of `main` in every configuration but one: one timed call of `main`
  (`f64` 2048x2048, one thread) was wrong, with residual 8.7e-11 instead of 1.6e-15. Such sporadic wrong
  results on this machine are tracked in tensor4all/colmat-rs#471.
- Not measured: any other host, targets with 32 registers (AVX-512, NEON), where the cap of four is
  carried over and not tuned, more than eight threads, and upstream faer (its kernel has the same
  one-column loop as `main`).
- `rate::qr_col_pivot` still holds the throughput of the one-column kernel on the two calibration
  hosts, so the parallel gate opens somewhat early. It has to be measured again on those hosts.
- `matvec_rowmajor` has the same one-column weakness and is unchanged.
- The code of the column-pivoted QR grows by 36 KB for the four native scalars in a release binary.

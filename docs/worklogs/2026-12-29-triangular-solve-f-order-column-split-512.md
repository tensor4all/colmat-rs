# `triangular_solve`: column-major square products stream columns (`#512`)

## Cause

The `f64` column-major (`order f`) `triangular_solve` at `k = 1` and large `n` calls
`matmul_with_conj` on square `m x m` subblocks (`m = 512` at `n = 1024`; `m = 768` and two `384`
at `n = 1536`). `matvec_colmajor` preferred its cache-line-aligned row split whenever
`m >= 4 cache lines * width`, so every participant read `m / width`-row slices of every column,
separated by the parent leading dimension. The row split was introduced for short-wide products
(`#43`) and still wins for small square blocks and tall products, but for the large square blocks
of a column-major solve it fragments each participant's stream and loses to the column split:
at `n = 1536` the full solve was 276 us / 219 us (4T / 8T) against 201 us / 124 us with the
column split on the local Zen 5 host. The row-major (`order c`) solve does not use this kernel
and was unchanged.

## Decision

Keep the row split for tall and wide (`m != k`) products, for square products below 512 rows,
and for the existing fallbacks where the column split does not pay. Use the column split for a
square product from 512 rows, or from 384 rows when the product's column span
(`k * col_stride * size_of::<T>()`) is at least 4 MiB. The span condition keeps `n = 768`'s
384-row top product on the row split, where the 8T full solve was 37.8 us with the row split and
38.7 us with the column split, while `n = 1536`'s 384-row children (`ld = 1536`, span 4.5 MiB)
take the column split, where the 8T full solve gains 23 us.

Rejected alternatives:

- Switching every square product to the column split regressed `n = 512` (4T 21.9 -> 23.9 us,
  8T 22.1 -> 23.4 us) and `n = 768` 8T (37.7 -> 40.6 us).
- A 512-row threshold without the span condition left `n = 1536` 4T at 248 us and 8T at 146 us,
  against 201 us / 124 us with the 384-row children included.
- A 384-row threshold without the span condition regressed `n = 768` 8T by 2.4%.

The focused test extends
`linalg::matmul::tests::matvec_colmajor_parallel_tree_and_row_chunk_reductions` with the wide
row-split (`300 x 1024`), small square row-split (`256 x 256`) and large square column-split
(`512 x 512`) paths, and pins both sides of the 4 MiB span boundary at `384 x 384` (for `f64`,
`col_stride` 768 gives 2.25 MiB and the row split, 1536 gives 4.5 MiB and the column split; for
`c64`, `col_stride` 384 and 768 respectively). It checks the pinned summation order bit for bit
for `f64` and `c64`, and covers the new dispatch branches for `f32`.

## Measurements (local host, diagnostic)

Host: evo slot `evo-w13`, AMD Ryzen AI 9 HX 470, 12 cores (8 available, CPUs 4-11), boost on,
governor `performance`; `rustc` 1.99.0, release build, `--profile release`. The matrix is
column-major `n x n`, upper triangular, `f64`, `k = 1`, `solve_upper_triangular_in_place` on a
held threadteam team, median of 81 calls, alternating before/after runs; the host was shared
(load average about 1.5-3.5) and boost was not off. Before = `main` `f62ce33d`; after = the
measured perf commit `11e70abe` (the later fix round keeps these square paths unchanged).

| `n` | 4T before | 4T after | 8T before | 8T after |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 21.9 us | 22.0 us | 22.1 us | 22.2 us |
| 768 | 47.9 us | 47.9 us | 37.7 us | 37.7 us |
| 1024 | 71.3 us | 59.7 us | 54.9 us | 55.0 us |
| 1536 | 274.7 us | 200.8 us | 219.5 us | 124.2 us |

`n = 1024` 8T was level in the final paired run; in a quieter run on the same host the top
512-row product's switch was 7% faster (52.4 -> 48.9 us). `order c`, `1T` and the other `n` values
were unchanged within the run spread. Local upstream `faer` at `0539947f` measured on the same
host with the same probe: `n = 1024` F 4T 62.0 us, 8T 54.2 us (not the campaign arm).

## Verification conclusions and constraints

`cargo test --profile ci -p colmat --lib` passed (1199 passed, 207 ignored), including the
extended `matvec_colmajor` test and all `triangular_solve` unit/BLAS/LAPACK-checker tests;
`cargo clippy --workspace --all-targets -- -D warnings` and the `--no-default-features --features
std` build passed. `cargo fmt --all -- --check` has pre-existing diffs from stable rustfmt ignoring
the repo's nightly-only options; the changed hunk has no diff.

The evo2 quiet-host before/after campaign rows (`colmat-kernels` / `colmat-kernels-large`,
`triangular_solve`, `f64`, order `f`, 4T and 8T, `n = 1024` and `1536`) are still pending with
the bench lead; the numbers above are diagnostic on a shared boost-on host and do not replace
the campaign acceptance rows.

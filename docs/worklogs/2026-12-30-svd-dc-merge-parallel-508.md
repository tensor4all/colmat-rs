# Parallel divide-and-conquer bidiagonal-SVD merge loops (#508)

## Decisions

- **Scope.** Only the three independent loops of the divide-and-conquer merge in
  `faer/src/linalg/svd/bidiag_svd.rs`: the secular-equation roots
  (`compute_singular_values`), the weight repair (`perturb_col0`) and the singular-vector
  columns (`compute_singular_vectors`). `compute_svd_of_m` now receives the merge's `Par`
  and passes it to those three loops. The vector updates in `bidiag_in_place` and the
  matrix-vector products of the reduction are unchanged, as the owner's comment on the
  issue requires.
- **One section per loop, width from the cost model.** Each loop chooses its width with
  `cost::par_width_upto::<T>`, one section, at most `m` participants (`m` is the number of
  nonzero entries of `col0`): `m^2` units at the new rate `bidiag_svd_roots` for the roots,
  `m^2` at `bidiag_svd_weights` for the weights, and `m (n + m)` at `bidiag_svd_vectors`
  for the vectors. The widths are functions of `(n, m, par.degree(), host class)` only.
  `Par::Seq` and a one-thread team return 1 and run the serial loops. A width of two or
  more uses `utils::thread::with_width` and `for_each` over contiguous chunks; the vector
  loop splits the output columns with `par_col_chunks_mut` so each chunk owns disjoint
  columns of `um` and `vm`. The serial and parallel paths call the same per-item helpers.
- **Why the split is bitwise neutral.** Each root, weight or output column is computed from
  read-only merge inputs and writes only its own output; no arithmetic is shared between
  items and no summation order changes. The vector loop now iterates output columns `j` and
  maps back with `col_perm` (the previous `col_perm_inv` lookup is removed), so the column
  split is over the actual disjoint outputs. The later matrix products of the merge are
  unchanged and remain outside any across-thread-count bitwise claim
  (`docs/reproducibility.md`).
- **Rates.** The Zen 5 row uses stage totals from an `evo-w7` slot (Ryzen AI 9 HX 470,
  boost on, observed about 3.3 GHz, scaled to the table's 2.0 GHz clock): `15.0` ns per
  `m^2` for roots, `3.4` for weights and `4.2` ns per `m (n + m)` for vectors, from the
  n = 1024 f64 one-thread breakdown. The M5 values (`5.2`, `1.2`, `1.5`) are derived by the
  `bidiag_svd_dc` ratio `53.0 / 152.9`, not measured. This is a shared-slot calibration, not
  a quiet-host one; a quiet-host recalibration remains open.
- **Rejected:** splitting the vector loop by the source index `k` and writing permuted
  columns into a shared matrix (it needs unsafe aliasing or a temporary copy); reusing
  `secular_roots` (the EVD solver has a different cost per unit); parallelizing the
  merge's update products (already threaded and outside this issue's scope).

## Verification conclusions and constraints

- The focused test `linalg::svd::bidiag_svd::tests::merge_loops_are_bitwise_identical_f64`
  and `_f32` runs all three loops at n = 256 with no trailing deflation and with an
  eight-entry deflated tail, comparing every output bit at `Par::Seq` and on teams of 2, 3
  and 8; each team run also asserts that all three width gates choose at least 2. The
  library test suite (`cargo test --profile ci -p colmat --lib`) passed: 1201 passed, 207
  ignored. Clippy (`cargo clippy --workspace --all-targets -- -D warnings`), the
  `--no-default-features --features std` build, and the SVD no-allocation and public
  bidiagonal-SVD integration tests also pass.
- Local paired release scan on `evo-w7` (AMD Ryzen AI 9 HX 470, 12 CPUs, slot CPUs 4-11 in
  one L3, `performance` governor, boost enabled, observed about 3.3 GHz of 5.30 GHz
  maximum; shared with other worker builds, load average reached about 21 during the run):
  `main` `f62ce33d` before vs this branch `59f3ca8c`, f64 thin SVD with U and V, paired
  alternating runs, three rounds, median whole-call time and minimum per-stage totals in ms.
  The output digest was identical before and after in every cell.

  | n | T | whole median | whole min | roots | weights | vectors |
  |---:|---:|---:|---:|---:|---:|---:|
  | 512 | 1 | 48.071 -> 47.802 | 47.655 -> 47.502 | 4.139 -> 4.128 | 0.707 -> 0.700 | 2.354 -> 2.347 |
  | 512 | 2 | 28.795 -> 27.478 | 28.669 -> 27.181 | 4.125 -> 3.339 | 0.715 -> 0.574 | 2.346 -> 1.849 |
  | 512 | 3 | 25.354 -> 23.230 | 25.196 -> 23.046 | 4.140 -> 2.718 | 0.705 -> 0.468 | 2.349 -> 1.473 |
  | 512 | 4 | 21.184 -> 18.320 | 21.051 -> 18.137 | 4.120 -> 2.294 | 0.708 -> 0.395 | 2.354 -> 1.229 |
  | 1024 | 1 | 396.778 -> 383.100 | 368.235 -> 369.135 | 15.340 -> 15.295 | 2.739 -> 2.725 | 9.453 -> 9.309 |
  | 1024 | 2 | 210.641 -> 212.718 | 207.144 -> 206.457 | 15.284 -> 12.565 | 2.726 -> 2.272 | 9.437 -> 7.481 |
  | 1024 | 3 | 170.243 -> 162.766 | 167.226 -> 161.010 | 15.299 -> 10.685 | 2.733 -> 1.985 | 9.484 -> 6.029 |
  | 1024 | 4 | 130.455 -> 120.694 | 127.777 -> 118.918 | 15.317 -> 8.904 | 2.735 -> 1.597 | 9.427 -> 5.107 |
  | 2048 | 1 | 3812.343 -> 3870.124 | 3567.224 -> 3815.433 | 58.052 -> 57.932 | 10.868 -> 10.885 | 37.367 -> 37.190 |
  | 2048 | 2 | 2185.746 -> 2122.846 | 2160.111 -> 2113.756 | 58.001 -> 47.717 | 10.882 -> 8.925 | 37.488 -> 30.111 |
  | 2048 | 3 | 1770.357 -> 1720.696 | 1731.360 -> 1694.501 | 58.007 -> 39.467 | 10.947 -> 7.505 | 37.358 -> 24.544 |
  | 2048 | 4 | 1645.239 -> 1567.134 | 1542.637 -> 1487.329 | 58.165 -> 34.060 | 10.975 -> 7.083 | 37.500 -> 21.207 |

  At 1T the three stage totals are unchanged within the shared-host spread; the n = 2048
  whole-call median (3812.343 -> 3870.124 ms) and whole-call min moved in the opposite
  direction from its stage totals and the host load, so they are not attributed to this
  change. At 2-4T the stage minima and whole-call minima improved; the n = 1024 2T
  whole-call median moved slightly upward within shared-host noise (210.641 -> 212.718 ms),
  so whole-call medians are not claimed to improve in every 2-4T cell. The 8T cells were
  also measured: n = 512 stage minima 4.128/0.708/2.353 -> 1.406/0.249/0.719 ms, n = 1024
  15.360/2.729/9.503 -> 5.784/1.090/3.182 ms; the n = 2048 8T whole-call cell was dominated
  by contention and is not kept. Upstream `faer`, MKL/OpenBLAS, more than 8 threads and the
  M5 rate values were not measured.

- **Quiet-host acceptance (`evo2`, accepted).** `colmat-benchmark` `evo2` (EVO-X2, 16 CPUs,
  boost off, `performance` governor), `f62ce33d` before against `2b202216` after, thin SVD
  f64 F, 3 ABBA rounds per arm, 15 cells complete, output digest match in every cell. The
  rows are recorded in [colmat-benchmark#442](https://github.com/tensor4all/colmat-benchmark/pull/442).
  Whole-call after/before ratios (below 1 is faster):

  | n | 1T | 2T | 3T | 4T | 8T |
  |---:|---:|---:|---:|---:|---:|
  | 512 | 1.000 | 0.938 | 0.897 | 0.841 | 0.739 |
  | 1024 | 1.000 | 0.965 | 0.938 | 0.897 | 0.820 |
  | 2048 | 1.000 | 0.981 | 0.964 | 0.950 | 0.885 |

  No case is slower; the owner accepted the result.

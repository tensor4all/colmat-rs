# Upstream reports

This list is updated over time. Last updated: 2026-12-31.

This directory lists defects that we found while working on a port of `faer` and that also occur in the published upstream crates.
Each entry was reproduced by running its program against the upstream release named in the table.
faer-028 was first reported upstream (sarah-quinones/faer#339, simplicial backend only). It is listed because the supernodal backend has the same defect.
Defects that exist only in this fork are not listed here.
Slow paths, whose symptom is a time rather than a wrong value, are listed separately in [`performance/`](performance/README.md).

Each subdirectory is a standalone Cargo project.
It depends only on the upstream crate from crates.io, pinned to the version in the table.
Run it with `cargo run` inside the subdirectory.
The program prints the expected and the actual value, and exits with status 1 when the defect shows.

| # | Title | Upstream crate, version confirmed | Kind of symptom | Fix in this fork | Fixed upstream | Added |
|---|---|---|---|---|---|---|
| [faer-001](faer-001-full-piv-lu-lane-tie/) | Full pivoting LU picks a different pivot depending on the SIMD width | `faer` 0.24.4 | result depends on the CPU | tensor4all/faer#105 (`efaa5de`) | not yet | 2026-10-29 |
| [faer-002](faer-002-partial-svd-residual/) | Partial SVD reports a pair as converged when it is not | `faer` 0.24.4 | wrong value | tensor4all/faer#108 (`1ac38c6`) | not yet | 2026-10-29 |
| [faer-003](faer-003-evd-clamp-grows-with-n/) | The eigenvector residual of the nonsymmetric EVD grows with n | `faer` 0.24.4 | inaccurate value | tensor4all/faer#121 (`0c806f1`) | not yet | 2026-10-29 |
| [faer-004](faer-004-svd-dc-secular-stagnation/) | The divide and conquer SVD returns wrong factors for a 128 x 128 bidiagonal matrix | `faer` 0.24.4 | wrong value | tensor4all/faer#29 (`65dd42f`) | not yet | 2026-10-29 |
| [faer-005](faer-005-svd-values-only-zero-subproblem/) | The values only SVD loses a nonzero singular value | `faer` 0.24.4 | wrong value | tensor4all/faer#39 (`ccfaa56`) | not yet | 2026-10-29 |
| [faer-006](faer-006-lblt-reconstruct-diag/) | `Lblt::reconstruct` ignores the block diagonal | `faer` 0.24.4 | wrong value | tensor4all/faer#46 (`4e2c241`) | not yet | 2026-10-29 |
| [faer-007](faer-007-col-piv-qr-zero-nan/) | Column pivoted QR of a zero matrix returns NaN | `faer` 0.24.4 | NaN | tensor4all/faer#46 (`2c5d45a`) | not yet | 2026-10-29 |
| [faer-008](faer-008-norm-l2-strided-range/) | `norm_l2` of a strided vector overflows or underflows | `faer` 0.24.4 | overflow or underflow | tensor4all/faer#46 (`4e2c241`) | not yet | 2026-10-29 |
| [faer-009](faer-009-gevd-reused-output-buffer/) | Generalized eigenvectors depend on the old contents of the output buffer | `faer` 0.24.4 | wrong value | tensor4all/faer#46 (`4e2c241`) | not yet | 2026-10-29 |
| [faer-010](faer-010-partial-piv-lu-zero-column-nan/) | Partial pivoted LU returns NaN factors when a pivot column is zero | `faer` 0.24.4 | NaN | tensor4all/faer#46 (`2c5d45a`) | not yet | 2026-10-29 |
| [faer-011](faer-011-svd-lstsq-zero-singular-value-nan/) | The SVD least squares solve returns NaN for a rank deficient matrix | `faer` 0.24.4 | NaN | tensor4all/faer#47 (`ee70868`) | not yet | 2026-10-29 |
| [faer-012](faer-012-svd-full-u-stale-buffer/) | The full U of a tall SVD keeps old entries of the output buffer | `faer` 0.24.4 | wrong value | tensor4all/faer#47 (`ee70868`) | not yet | 2026-10-29 |
| [faer-013](faer-013-evd-2x2-overflow/) | 2 x 2 self adjoint eigenvalues overflow for a finite spectrum | `faer` 0.24.4 | overflow | tensor4all/faer#47 (`946ac9f`) | not yet | 2026-10-29 |
| [faer-014](faer-014-trsv-subnormal-pivot/) | Triangular solve returns inf or NaN for a subnormal pivot | `faer` 0.24.4 | inf or NaN | tensor4all/faer#47 (`946ac9f`), tensor4all/faer#83 (`017d504`) | not yet | 2026-10-29 |
| [faer-015](faer-015-evd-empty-scratch/) | Self adjoint EVD of a 0 x 0 matrix panics in a debug build | `faer` 0.24.4 | panic | tensor4all/faer#47 (`946ac9f`) | not yet | 2026-10-29 |
| [faer-016](faer-016-pivoted-llt-rank-exit/) | Pivoted Cholesky leaves input entries in the factor after a rank stop | `faer` 0.24.4 | wrong value | tensor4all/faer#47 (`946ac9f`) | not yet | 2026-10-29 |
| [faer-017](faer-017-tridiag-evd-range/) | Tridiagonal EVD fails for finite spectra near the ends of the `f64` range | `faer` 0.24.4 | overflow or no convergence | tensor4all/faer#62 (`f59395a`) | not yet | 2026-10-29 |
| [faer-018](faer-018-lblt-stale-subdiag/) | LBL^T factorization leaves old values in the caller's `subdiag` buffer | `faer` 0.24.4 | wrong value | tensor4all/faer#67 (`ff1df37`) | not yet | 2026-10-29 |
| [faer-019](faer-019-pivoted-llt-zero-matrix/) | Pivoted Cholesky of the zero matrix does not report rank 0 | `faer` 0.24.4 | wrong rank or error | tensor4all/faer#65 (`cdb56da`) | not yet | 2026-10-29 |
| [faer-020](faer-020-complex-recip-subnormal/) | Complex reciprocal of a subnormal value is `NaN - inf i` | `faer` 0.24.4 | NaN | tensor4all/faer#68 (`57a06de`) | not yet | 2026-10-29 |
| [faer-021](faer-021-tridiag-evd-empty-complex/) | Complex tridiagonal EVD of a 0 x 0 matrix panics | `faer` 0.24.4 | panic | tensor4all/faer#69 (`8a199b0`) | not yet | 2026-10-29 |
| [faer-022](faer-022-svd-scratch-too-small/) | `svd` panics inside the workspace that `svd_scratch` sized | `faer` 0.24.4 | panic | tensor4all/faer#80 (`36b787c`) | not yet | 2026-10-29 |
| [faer-023](faer-023-svd-merge-rotation-nonorthogonal-v/) | The divide and conquer SVD returns a non orthogonal V | `faer` 0.24.4 | inaccurate value | tensor4all/faer#87 (`b1ceefe`) | not yet | 2026-10-29 |
| [faer-024](faer-024-tridiag-qr-spectrum-accuracy/) | The tridiagonal QR eigenvalues are less accurate than LAPACK's test bound | `faer` 0.24.4 | inaccurate value | tensor4all/faer#87 (`2d00c64`) | not yet | 2026-10-29 |
| [faer-025](faer-025-evd-norm-sum-overflow/) | Nonsymmetric EVD returns a wrong eigenvector when the Schur norm sum overflows | `faer` 0.24.4 | wrong value | tensor4all/faer#121 (`0c806f1`) | not yet | 2026-10-29 |
| [faer-026](faer-026-svd-qr-two-by-two-no-convergence/) | The SVD returns `NoConvergence` on a 12 x 10 complex matrix | `faer` 0.24.4 | no convergence | tensor4all/faer#84 (`f83ffb0`) | not yet | 2026-10-29 |
| [faer-027](faer-027-qr-near-dependent-column-skip/) | Unpivoted QR skips a nearly dependent column of a tall matrix | `faer` 0.24.4 | inaccurate value | tensor4all/faer#1 (`2e6ea52`, `d16929b`) | not yet | 2026-10-29 |
| [faer-028](faer-028-sparse-lu-numeric-singular/) | Sparse LU factors a numerically singular matrix without an error | `faer` 0.24.4 | NaN | tensor4all/faer#132 | not yet | 2026-10-29 |
| [faer-029](faer-029-evd-input-not-scaled/) | The nonsymmetric EVD loses every eigenvector digit when the entries are tiny | `faer` 0.24.4 | inaccurate value | tensor4all/faer#112 | not yet | 2026-10-29 |
| [faer-030](faer-030-real-schur-aed-sort-hang/) | Real Schur QR does not return when the deflation-window sort cannot swap a pair | `faer` 0.24.4 | hang | tensor4all/faer#144 | not yet | 2026-10-29 |
| [faer-031](faer-031-real-evd-pair-clamp/) | The real nonsymmetric EVD returns a wrong eigenvector for a complex pair | `faer` 0.24.4 | wrong value | fix for tensor4all/faer#145 | not yet | 2026-10-29 |
| [faer-032](faer-032-real-evd-defective-double-eigenvalue/) | The real nonsymmetric EVD returns a wrong eigenvector for a defective double eigenvalue | `faer` 0.24.4 | wrong value | fix for tensor4all/faer#31 (`dget34`) | not yet | 2026-10-30 |
| [faer-033](faer-033-complex-jacobi-rotg-zero-q/) | Complex `JacobiRotation::rotg(p, 0)` returns `r = 1` instead of `p` | `faer` 0.24.4 | wrong value | tensor4all/faer#208 (`7cdf90f`) | not yet | 2026-11-03 |
| [faer-034](faer-034-jacobi-right-2x2-conjugate/) | `JacobiRotation::apply_on_the_right_2x2` applies `conj(J)`, not `J` | `faer` 0.24.4 | wrong value | tensor4all/faer#208 (`7cdf90f`) | not yet | 2026-11-03 |
| [faer-035](faer-035-lsmr-abs-tolerance-ignored/) | LSMR never reads `abs_tolerance` | `faer` 0.24.4 | no convergence | tensor4all/faer#208 (`7cdf90f`) | not yet | 2026-11-03 |
| [faer-036](faer-036-gevd-hessenberg-clear-wrong-rectangle/) | The generalized Hessenberg reduction clears the reduced columns when no right transformation is requested | `faer` 0.24.4 | NaN | tensor4all/faer#219 (`8d8b648`) | not yet | 2026-11-03 |
| [faer-037](faer-037-partial-svd-small-shape/) | `partial_svd` panics for small matrices and for a full projection | `faer` 0.24.4 | panic | tensor4all/faer#216 (`ea09256`) | not yet | 2026-11-04 |
| [faer-038](faer-038-gevd-repeated-complex-pair-nan/) | Generalized eigenvectors are NaN for a repeated complex-conjugate pair | `faer` 0.24.4 | NaN | fix for tensor4all/faer#220 | not yet | 2026-11-04 |
| [faer-039](faer-039-norm-max-ignores-nan/) | `norm_max` ignores NaN entries | `faer` 0.24.4 | wrong value | tensor4all/faer#319 (`c911ff3`) | not yet | 2026-11-09 |
| [faer-040](faer-040-stats-negative-output-stride/) | The `stats` reductions write their output in reverse when the output axis has a negative stride | `faer` 0.24.4 | wrong value | tensor4all/faer#319 (`c911ff3`) | not yet | 2026-11-09 |
| [faer-041](faer-041-zst-capacity-panic/) | `Mat::<()>::with_capacity(1, 1)` panics with a division by zero | `faer` 0.24.4 | panic | tensor4all/faer#288 (`a977480`) | not yet | 2026-11-09 |
| [faer-042](faer-042-lu-perf-warn-row-major/) | Partial pivoting LU warns "generic strides" on contiguous row-major input | `faer` 0.24.4 | spurious `perf-warn` message | fix for tensor4all/faer#345 | not yet | 2026-11-09 |
| [faer-043](faer-043-fx128-simd-lanes-mix-elements/) | The `fx128` SIMD hooks mix the high and low parts of different elements | `faer` 0.24.4 | wrong value | no defect on the path the library uses (tensor4all/colmat-rs#173, closed) | not yet | 2026-11-13 |
| [faer-044](faer-044-fx128-matmul-panics/) | The dense product of `fx128` matrices panics outside `cfg(test)` | `faer` 0.24.4 | panic | tensor4all/colmat-rs#177 (`9f874b4c`) | not yet | 2026-11-13 |
| [faer-045](faer-045-self-adjoint-evd-subnormal-range/) | The dense self-adjoint EVD loses a subnormal spectrum and returns `Ok` | `faer` 0.24.4 | wrong value | tensor4all/faer#358 (`58c764d7`) | not yet | 2026-11-16 |
| [faer-046](faer-046-norm-l2-contiguous-range/) | `norm_l2` of a contiguous vector returns inf or 0 at the ends of the `f64` range | `faer` 0.24.4 | overflow or underflow | tensor4all/colmat-rs#230 (`195e625a`) | not yet | 2026-11-23 |
| [faer-047](faer-047-qr-underflow-reflector/) | Unpivoted QR returns a wrong factorization for input scaled to `MIN_POSITIVE` | `faer` 0.24.4 | wrong value | tensor4all/colmat-rs#231 (`02fe96cb`) | not yet | 2026-11-23 |
| [faer-048](faer-048-thin-svd-input-range/) | `thin_svd` returns `NoConvergence` near overflow and wrong factors near underflow | `faer` 0.24.4 | no convergence or wrong value | tensor4all/colmat-rs#232 (`2f764d2a`) | not yet | 2026-11-23 |
| [faer-049](faer-049-gevd-1x1-pair-normalization/) | Generalized eigenvectors are NaN for a 1 x 1 block at extreme scale | `faer` 0.24.4 | NaN | tensor4all/colmat-rs#224 (`ba864a24`) | not yet | 2026-11-23 |
| [faer-050](faer-050-qr-half-max-overflow/) | Unpivoted QR returns `R = -inf` and `Q = e_0` for a finite column at half `MAX` | `faer` 0.24.4 | inf or wrong value | tensor4all/colmat-rs#303 (`9cac6b56`) | not yet | 2026-11-30 |
| [faer-051](faer-051-mat-resize-panic-double-drop/) | `Mat::resize_with` and `Mat::truncate` drop elements twice when a callback panics | `faer` 0.24.4 | double drop | tensor4all/colmat-rs#302 (`94bcfab0`) | not yet | 2026-11-30 |
| [faer-052](faer-052-zip-triangular-underflow/) | The upper-triangle iterator subtracts below zero on a transposed, reversed view | `faer` 0.24.4 | panic or out-of-bounds read | tensor4all/colmat-rs#305 (`a3fc06a0`) | not yet | 2026-11-30 |
| [faer-053](faer-053-llt-dynamic-regularization/) | LLT dynamic regularization counts a regularized pivot but leaves it out of the factor | `faer` 0.24.4 | wrong value, NaN | tensor4all/colmat-rs#333 (`55bf149f`) | not yet | 2026-12-14 |
| [faer-054](faer-054-ldlt-dynamic-regularization-count/) | The LDL^T dynamic regularization count misses sign-corrected pivots | `faer` 0.24.4 | wrong value | tensor4all/colmat-rs#422 (`5ec74509`) | not yet | 2026-12-21 |
| [faer-055](faer-055-sparse-cholesky-pivot-index/) | Sparse Cholesky reports the pivot index with a different base on its two backends | `faer` 0.24.4 | inconsistent error index | tensor4all/colmat-rs#452 | not yet | 2026-12-22 |
| [faer-056](faer-056-gevd-real-qz-bulge/) | Real QZ returns success with wrong eigenvalues even for an identity second matrix | `faer` 0.24.4 | inaccurate value | [tensor4all/colmat-rs#482](https://github.com/tensor4all/colmat-rs/pull/482) (`d2053f32`) | not yet | 2026-12-26 |
| [faer-057](faer-057-krylov-noconvergence-residual/) | `bicgstab` and `conjugate_gradient` return the initial residual with `NoConvergence` | `faer` 0.24.4 | wrong value | tensor4all/faer#137 (`5d7a94b9`) | not yet | 2026-12-26 |
| [faer-058](faer-058-bicgstab-breakdown-nan/) | BiCGSTAB returns a NaN iterate after a breakdown | `faer` 0.24.4 | NaN | tensor4all/faer#137 (`5d7a94b9`) | not yet | 2026-12-26 |
| [faer-059](faer-059-partial-self-adjoint-eigen-small-shape/) | `partial_self_adjoint_eigen` panics for every small matrix | `faer` 0.24.4 | panic | tensor4all/faer#214 (`d4958e3a`) | not yet | 2026-12-26 |
| [faer-060](faer-060-npy-foreign-endian/) | `Npy::to_mat` ignores the byte order of the file | `faer` 0.24.4 | wrong value | tensor4all/faer#215 (`f817d003`) | not yet | 2026-12-26 |
| [faer-061](faer-061-npy-to-mat-unaligned/) | `Npy::to_mat` panics when the source bytes are not aligned | `faer` 0.24.4 | panic | tensor4all/faer#215 (`f817d003`) | not yet | 2026-12-26 |
| [faer-062](faer-062-gevd-repeated-real-eigenvalue-nan/) | Generalized eigenvectors are NaN for a repeated real eigenvalue | `faer` 0.24.4 | NaN | tensor4all/faer#221 (`9629c3fa`) | not yet | 2026-12-26 |
| [faer-063](faer-063-lsmr-initial-convergence-residual/) | LSMR reports a zero residual when the initial guess already converges | `faer` 0.24.4 | wrong value | tensor4all/faer#249 (`106d870f`) | not yet | 2026-12-26 |
| [faer-064](faer-064-qz-real-aed-window-scratch/) | The real QZ workspace query uses the unrounded deflation window | `faer` 0.24.4 | panic | tensor4all/faer#253 (`3cc63cdb`) | not yet | 2026-12-26 |
| [faer-065](faer-065-qz-real-aed-sentinel-overflow/) | The real QZ subtracts past a `usize` sentinel when a window at row 0 deflates | `faer` 0.24.4 | panic | tensor4all/faer#255 (`e6bb7bee`) | not yet | 2026-12-26 |
| [faer-066](faer-066-qz-real-aed-index-scratch/) | The real QZ workspace query leaves out index arrays of the deflation step | `faer` 0.24.4 | panic | tensor4all/faer#258 (`263899a1`) | not yet | 2026-12-26 |
| [faer-067](faer-067-gen-hessenberg-rotation-range/) | The generalized Hessenberg reduction returns inf when a column starts with a subnormal entry | `faer` 0.24.4 | inf | tensor4all/faer#258 (`263899a1`) | not yet | 2026-12-26 |
| [faer-068](faer-068-complex-abs-range/) | The complex modulus is 0 for a deep subnormal and inf near the largest value | `faer` 0.24.4 | overflow or underflow | tensor4all/faer#275 (`1621d94b`) | not yet | 2026-12-26 |
| [faer-069](faer-069-mat-drop-element-stride/) | `Mat` drops the wrong elements after `truncate` or a panic in `from_fn` | `faer` 0.24.4 | double drop | tensor4all/faer#288 (`a9774809`) | not yet | 2026-12-26 |
| [faer-070](faer-070-pivoted-llt-zero-block-size-hang/) | Pivoted Cholesky does not return when `block_size` is zero | `faer` 0.24.4 | hang | tensor4all/faer#318 (`81ec055c`) | not yet | 2026-12-26 |
| [faer-071](faer-071-lsmr-range/) | LSMR returns inf or 0 with `Ok` at the ends of the range | `faer` 0.24.4 | overflow or underflow | tensor4all/faer#318 (`81ec055c`) | not yet | 2026-12-26 |
| [faer-072](faer-072-qz-complex-zero-chase-q/) | The complex QZ rotates rows of Q instead of columns when it chases a zero down B | `faer` 0.24.4 | wrong value | tensor4all/faer#338 (`028affec`) | not yet | 2026-12-26 |
| [faer-073](faer-073-householder-factor-upgrade-split/) | `upgrade_householder_factor` splits a block factor inside a block | `faer` 0.24.4 | wrong value | tensor4all/faer#343 (`4ccd69b3`) | not yet | 2026-12-26 |
| [faer-074](faer-074-gevd-tiny-pencil-range/) | Generalized eigenvalues of a tiny regular pencil are inaccurate, then infinite | `faer` 0.24.4 | wrong value | tensor4all/faer#378 (`78a251af`) | not yet | 2026-12-26 |
| [faer-075](faer-075-self-adjoint-evd-merge-absolute-tolerance/) | The divide and conquer self-adjoint EVD is wrong for a matrix with small entries | `faer` 0.24.4 | wrong value | tensor4all/faer#401 (`0c104928`) | not yet | 2026-12-26 |
| [faer-076](faer-076-qz-aed-clamped-window-accuracy/) | The blocked QZ clamps a whole-block deflation window and loses accuracy | `faer` 0.24.4 | inaccurate value | tensor4all/colmat-rs#179 (`71a03747`) | not yet | 2026-12-26 |
| [faer-077](faer-077-qz-sweep-scratch/) | The QZ workspace query is too small for the multishift sweep | `faer` 0.24.4 | panic | tensor4all/colmat-rs#179 (`71a03747`) | not yet | 2026-12-26 |
| [faer-078](faer-078-lblt-subnormal-block/) | LBL^T returns inf or NaN for a nonsingular matrix with subnormal entries | `faer` 0.24.4 | inf or NaN | tensor4all/colmat-rs#215 (`0733d8dc`) | not yet | 2026-12-26 |
| [faer-079](faer-079-complex-sqrt-recip-accuracy/) | The complex square root loses its small component, and the reciprocal flushes to zero | `faer` 0.24.4 | inaccurate value or underflow | tensor4all/colmat-rs#252 (`b1a27ef3`) | not yet | 2026-12-26 |
| [faer-080](faer-080-index-soundness/) | Three safe index APIs break the aliasing or bounds rules | `faer` 0.24.4 | undefined behaviour | tensor4all/colmat-rs#284 (`8d504cc8`) | not yet | 2026-12-26 |
| [faer-081](faer-081-zip-new-unchecked-shape/) | The safe `ZipEq::new_unchecked` reads out of bounds when the shapes differ | `faer` 0.24.4 | out-of-bounds read | tensor4all/colmat-rs#305 (`a3fc06a0`) | not yet | 2026-12-26 |
| [faer-082](faer-082-qz-complex-global-deflation-tolerance/) | The unblocked complex QZ does not deflate a block just above its global tolerance | `faer` 0.24.4 | wrong value | tensor4all/colmat-rs#350 (`6c29f31c`) | not yet | 2026-12-26 |
| [faer-083](faer-083-qz-complex-silent-nonconvergence/) | The complex QZ runs out of iterations and still returns `Ok` | `faer` 0.24.4 | missing error | tensor4all/colmat-rs#356 (`b506a7e7`), tensor4all/colmat-rs#358 (`1a309858`) | not yet | 2026-12-26 |
| [faer-084](faer-084-qz-real-silent-nonconvergence/) | The real QZ runs out of iterations and still returns `Ok` | `faer` 0.24.4 | missing error | tensor4all/colmat-rs#357 (`8b5d55ed`) | not yet | 2026-12-26 |
| [faer-085](faer-085-cg-preconditioner-error-variant/) | Conjugate gradient blames the operator when the preconditioner is indefinite | `faer` 0.24.4 | wrong error | tensor4all/colmat-rs#376 (`cab88695`) | not yet | 2026-12-26 |
| [faer-086](faer-086-full-piv-lu-accumulator-tie/) | Full pivoting LU keeps the larger row when equal entries fall into different accumulators | `faer` 0.24.4 | wrong tie-break | tensor4all/faer#342 (`828fd9e4`) | not yet | 2026-12-26 |
| [faer-087](faer-087-complex-mask-load-address/) | The complex SIMD load forms an address outside the allocation for a short tail | `faer-traits` 0.24.0 | undefined behaviour (Miri) | tensor4all/colmat-rs#250 (`3b52f381`) | not yet | 2026-12-26 |
| [faer-088](faer-088-qz-complex-repeated-shift/) | The complex QZ returns wrong eigenvalues for pencils with repeated eigenvalues | `faer` 0.24.4 | wrong value | [tensor4all/colmat-rs#521](https://github.com/tensor4all/colmat-rs/pull/521) (`382a7d6d`) | not yet | 2026-12-31 |
| [gemm-001](gemm-001-per-call-allocation/) | Every matrix product allocates on the heap | `gemm` 0.19.0 | heap allocation per call | partly: tensor4all/faer#306 (`fd573f6c`) | not yet | 2026-10-30 |
| [gemm-x86-001](gemm-x86-001-diag-negative-stride/) | A product with a diagonal gives a wrong value when the left matrix is stored backwards | `private-gemm-x86` 0.1.22 | wrong value | tensor4all/t4a-private-gemm-x86#5 (`84ca6db`) | not yet | 2026-10-29 |

"Fixed upstream" was checked against each crate's upstream `main` and its latest release on 2026-12-21: `faer` at `0ecd846` (2026-10-22) and its 0.24.4 release (the latest on crates.io), `gemm` at `86102c5`, which is its 0.19.0 release, `private-gemm-x86` at `71872b9`, which is its 0.1.22 release. No newer release existed for any row, so no pin was raised this week. The previous update was 2026-12-14; no update was recorded on 2026-12-07.
The 44 entries that predate the `fx128` additions (`faer-001` to `faer-042`, plus `gemm-001` and `gemm-x86-001`) were last re-run on 2026-11-09 on the aarch64 host where this list is recorded, and they behave as their sections state (on aarch64 `faer-001` and `faer-026` do not trigger, as their sections say); `gemm`'s and `private-gemm-x86`'s `main` are their release commits, so only `faer` needed a build from `main`.
The three entries added on 2026-11-09 (`faer-039`, `faer-040`, `faer-041`) were run from their own directories on both hosts and then against `faer`'s `main` at `0ecd846` as a path dependency, where they exit 1 with the same numbers; the one row where the two hosts disagree is marked in the `faer-039` table.
The `perf-warn` entry (`faer-042`) was added on 2026-11-09 and run on its own, `cd upstream-reports/faer-042-* && cargo run --locked`, which exits 1 on its contiguous row-major input and 0 with `-- column-major`.
`gemm-x86-001` needs an x86 CPU and does not build on aarch64; it was run on x86_64 on 2026-11-09, where it builds and exits 1 as its section states.
The two `fx128` entries (`faer-043`, `faer-044`) were added on 2026-11-13 and run on the aarch64 host only, each from its own directory with `cargo run --locked`. Both exit 1 against the 0.24.4 release, and again against `faer`'s `main` at `0ecd846` as a path dependency, with the same output. They were not run on x86_64.
The entry added on 2026-11-16 (`faer-045`) was run from its own directory on 2026-11-16, `cd upstream-reports/faer-045-* && cargo run --locked`, which exits 1, and then against `faer`'s `main` at `0ecd846` as a path dependency, where it exits 1 with the same numbers.
The four entries added on 2026-11-23 (`faer-046` to `faer-049`) were run from their own directories on 2026-11-23, `cd upstream-reports/faer-04[6-9]-* && cargo run --locked`, and each exits 1. They were then run as the same programs against `faer`'s `main` at `0ecd846` as a path dependency, where each exits 1 with the same rows. They were run on the aarch64 macOS host only; `faer-048`'s `6 x 4` row at `0.25 * MAX` fails there but was accurate in the x86_64 Linux run that first reported the case, and its README marks the difference.
The 55 entries that predate this week were not re-run on 2026-12-21 because no pin changed and no released code behind them changed. That is 56 programs in total: the 55 prior entries (44 last executed on 2026-11-09, the two `fx128` entries on 2026-11-13, `faer-045` on 2026-11-16, the four added on 2026-11-23, the three added on 2026-11-30, and the one added on 2026-12-14) and the one added on 2026-12-21.
The sweep of the 39 is `cd upstream-reports && for d in faer-0[01][0-9]-* faer-02[0-9]-* faer-03[0-8]-* gemm-001-*; do (cd "$d" && timeout 600 cargo run --locked); echo "$d exit=$?"; done`, which selects 39 directories.
The sweep of the three is `cd upstream-reports && for d in faer-039-* faer-040-* faer-041-*; do (cd "$d" && timeout 600 cargo run --locked); echo "$d exit=$?"; done`, which selects 3, and the x86 entry is `cd upstream-reports/gemm-x86-001-* && cargo run --locked`.
`faer`'s `main` is the 0.24.4 release plus eleven commits, and only the `gevd` scratch layout and conjugate-pair slots among them touch the code behind an entry: `faer-009` and the four entries added on 2026-11-23 were re-run there, and all five still fail; the subnormal dense reduction is unchanged there, and `faer-045` fails on it as well.
The three entries added on 2026-11-30 (`faer-050` to `faer-052`) were run from their own directories on 2026-11-30, `cd upstream-reports/faer-05[0-2]-* && cargo run`, and each exits 1. They were then run as the same programs against `faer`'s `main` at `0ecd846` as a path dependency, where each exits 1 with the same output. That `main` leaves `householder.rs`, `matown.rs` and `zip.rs` untouched, so the three fail there exactly as they do on 0.24.4. They were run on the aarch64 macOS host only.
The entry added on 2026-12-14 (`faer-053`) was run from its own directory on 2026-12-14, `cd upstream-reports/faer-053-* && cargo run`, which exits 1 with the three rows in its table. It was then run as the same program against `faer`'s `main` at `0ecd846` as a path dependency, where it exits 1 with the same output; that `main`'s `src/linalg/cholesky/ldlt/factor.rs` is byte-identical to the 0.24.4 release, so it has no fix behind this entry. It was run on the aarch64 macOS host only.
The entry added on 2026-12-21 (`faer-054`) was run from its own directory on 2026-12-21, `cd upstream-reports/faer-054-* && cargo run --locked`, which exits 1 with the four rows in its table. It was then run as the same program against `faer`'s `main` at `0ecd846` (the archive of that commit) as a path dependency, where it exits 1 with the same output; that `main`'s `faer/src/linalg/cholesky/ldlt/factor.rs` is byte-identical to the 0.24.4 release, and the upstream fix (Codeberg PR #344) is not in any release. It was run on the aarch64 macOS host only.
The entry added on 2026-12-22 (`faer-055`) was run from its own directory on 2026-12-22, `cd upstream-reports/faer-055-* && cargo run --locked`, which exits 1 with the four rows in its table. It was then run as the same program against `faer`'s `main` at `0ecd846` (the archive of that commit) as a path dependency, where it exits 1 with the same output. It was run on x86_64 Linux only.
The 2026-12-26 check of [faer-056](faer-056-gevd-real-qz-bulge/) on macOS aarch64 gave the same maximum distance of `6.896e-3` and exit status 1 on both `faer` 0.24.4 and Codeberg `main` at `0ecd846`. Applying just the fork's one-line QZ change to the latter reduced the distance to `9.093e-14` and gave exit status 0.
The 31 entries added on 2026-12-26 (`faer-057` to `faer-087`) come from the audit of tensor4all/colmat-rs#489 ([worklog](../docs/worklogs/2026-12-26-upstream-reports-audit-489.md)). The 30 programs other than `faer-087` were run from their own directories with `cargo run --locked` against `faer` 0.24.4, and again as the same program against `faer`'s `main` at `0ecd846` as a path dependency; each exits 1 in both runs with the same output. `faer-087` was run under nightly Miri (2026-12-25) against `faer-traits` 0.24.0 and the same upstream `main`, with the portable 256-bit vector because Miri cannot run the inline assembly of the AVX2 one; it exits 1 on both with the Miri undefined-behaviour report. They were run on x86_64 Linux (AVX2 and FMA) only, with rustc 1.96.0 for the release and 1.100.0 for `main`. `faer-056` is reserved by tensor4all/colmat-rs#488.
The entry added on 2026-12-31 (`faer-088`) was run from its own directory on 2026-12-31 with `cargo run --locked` against `faer` 0.24.4, and again as the same program against the archive of upstream `main` at `0ecd846` as a path dependency; both exit 1 with the same six-row output. It was run on x86_64 Linux (evo, Ryzen AI 9 HX 470) with rustc 1.96.0.

Each README states, in its first three lines, what goes wrong, for which input and in which version.
It then gives the command, a table of expected and actual output, the cause with file and line in the upstream source, and how this fork fixed it.

## Performance reports, at a glance

The defect table above answers "is the value wrong". Its sibling answers "is the same code path needlessly slow", and it is
easy to miss one level down, so the three reports that are built today are listed here as well. A performance entry's symptom is
always a **time or a ratio**, never a wrong value, and where an entry compares two routes to the same answer its README states
which check the program runs: the adapted factorization must equal the column-major one exactly for the row-major QR, the solutions
must be bit-identical for the triangular solve, and the SME comparison asserts an `n · eps` absolute bound on four sampled entries
while reporting, but not requiring, that the whole product is bit-identical.

| Report | What is slow | Host-specific? |
|---|---|---|
| [perf-faer-001](performance/perf-faer-001-qr-row-major/) | QR of a row-major matrix is up to 31 times slower than copying it to column major first | slow path: no; the reproducer builds only on macOS (Apple QoS call) |
| [perf-faer-002](performance/perf-faer-002-trsm-aliased-rhs/) | The unit lower triangular solve is up to 2.6 times slower at a power-of-two stride | slow path: no; the reproducer builds only on macOS (Apple QoS call) |
| [perf-gemm-001](performance/perf-gemm-001-apple-sme-unused/) | `gemm` does not use the matrix unit of an Apple M4 or M5 | yes, needs SME |

[`performance/README.md`](performance/README.md) is the authoritative page: it carries the confirmed upstream versions, the fix in
this fork, whether upstream has fixed it, the measurement contract, and the inventory of claims that are not yet reports. This table
deliberately does not repeat those columns — two copies of a version number drift, and the copy that drifts is the one a reader trusts.


Upstream sources:
[faer](https://codeberg.org/sarah-quinones/faer),
[private-gemm-x86](https://github.com/sarah-quinones/gemm-x64-v2).

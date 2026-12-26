# Audit of the upstream-reports index (tensor4all/colmat-rs#489)

Every correctness fix of the two months before 2026-12-26 is compared with `upstream-reports/`. 31 defects that reproduce on the published upstream crates (`faer` 0.24.4, and `faer-traits` 0.24.0 for faer-087 under Miri) were missing. They are now `faer-057` to `faer-087`.

## Decisions

- **Range.** 2026-10-26 00:00 JST to 2026-12-26 19:53 JST: the commits in `cfbab1cbf380d3c88a65ea9ca22bca329f2c4064..6a1b87878fa0ecee50ffcfc4e15e58ad0831e1ac`. The base is the last first-parent commit before the range. The former tensor4all/faer history is included, and so are direct commits.
- **Inventory.** 540 non-merge commits and 80 merges. All 540 titles were read. For commits not titled as fixes, the bodies were searched for words such as "wrong", "NaN", "overflow", "inherited" and for embedded `* fix(...)` entries, and the hits were read. This found one fix inside a performance commit (`828fd9e4`, now faer-086).
- **One entry per root cause.** A commit with two causes gives two entries, and two commits for one cause give one.
- **An entry needs a run.** A defect is listed only when its program exits 1 on `faer` 0.24.4 from crates.io. Upstream `main` is recorded separately.
- `faer-056` is left to tensor4all/colmat-rs#488, which was open during the audit.

| Class | Commits |
|---|---:|
| fix already covered by an entry, or by the open #488 | 41 |
| fix of a defect that was missing (31 entries, 2 of them from commits in the row above) | 25 |
| fork-only, not a wrong result, or unresolved | 34 |
| library source changed, not a correctness fix of earlier code | 196 |
| no library source changed (documentation, tests, CI, dependencies) | 244 |
| total | 540 |

## Defects that were missing

Ranked by severity: silent wrong results and memory safety first, then panics and hangs, then wrong diagnostics, and last the one defect without a visible symptom. All programs except faer-087 exit 1 on 0.24.4 and on `0ecd846`, with the same output; faer-087 exits 1 under Miri on `faer-traits` 0.24.0 and on `0ecd846`.

| Rank | Report | Defect | Kind | Fix |
|---:|---|---|---|---|
| 1 | [faer-075](../../upstream-reports/faer-075-self-adjoint-evd-merge-absolute-tolerance/) | The divide and conquer self-adjoint EVD is wrong for a matrix with small entries | wrong value | tensor4all/faer#401 (`0c104928`) |
| 2 | [faer-072](../../upstream-reports/faer-072-qz-complex-zero-chase-q/) | The complex QZ rotates rows of Q instead of columns when it chases a zero down B | wrong value | tensor4all/faer#338 (`028affec`) |
| 3 | [faer-082](../../upstream-reports/faer-082-qz-complex-global-deflation-tolerance/) | The unblocked complex QZ does not deflate a block just above its global tolerance | wrong value | tensor4all/colmat-rs#350 (`6c29f31c`) |
| 4 | [faer-083](../../upstream-reports/faer-083-qz-complex-silent-nonconvergence/) | The complex QZ runs out of iterations and still returns `Ok` | missing error | tensor4all/colmat-rs#356 (`b506a7e7`), tensor4all/colmat-rs#358 (`1a309858`) |
| 5 | [faer-084](../../upstream-reports/faer-084-qz-real-silent-nonconvergence/) | The real QZ runs out of iterations and still returns `Ok` | missing error | tensor4all/colmat-rs#357 (`8b5d55ed`) |
| 6 | [faer-069](../../upstream-reports/faer-069-mat-drop-element-stride/) | `Mat` drops the wrong elements after `truncate` or a panic in `from_fn` | double drop | tensor4all/faer#288 (`a9774809`) |
| 7 | [faer-080](../../upstream-reports/faer-080-index-soundness/) | Three safe index APIs break the aliasing or bounds rules | undefined behaviour | tensor4all/colmat-rs#284 (`8d504cc8`) |
| 8 | [faer-081](../../upstream-reports/faer-081-zip-new-unchecked-shape/) | The safe `ZipEq::new_unchecked` reads out of bounds when the shapes differ | out-of-bounds read | tensor4all/colmat-rs#305 (`a3fc06a0`) |
| 9 | [faer-062](../../upstream-reports/faer-062-gevd-repeated-real-eigenvalue-nan/) | Generalized eigenvectors are NaN for a repeated real eigenvalue | NaN | tensor4all/faer#221 (`9629c3fa`) |
| 10 | [faer-058](../../upstream-reports/faer-058-bicgstab-breakdown-nan/) | BiCGSTAB returns a NaN iterate after a breakdown | NaN | tensor4all/faer#137 (`5d7a94b9`) |
| 11 | [faer-073](../../upstream-reports/faer-073-householder-factor-upgrade-split/) | `upgrade_householder_factor` splits a block factor inside a block | wrong value | tensor4all/faer#343 (`4ccd69b3`) |
| 12 | [faer-078](../../upstream-reports/faer-078-lblt-subnormal-block/) | LBL^T returns inf or NaN for a nonsingular matrix with subnormal entries | inf or NaN | tensor4all/colmat-rs#215 (`0733d8dc`) |
| 13 | [faer-060](../../upstream-reports/faer-060-npy-foreign-endian/) | `Npy::to_mat` ignores the byte order of the file | wrong value | tensor4all/faer#215 (`f817d003`) |
| 14 | [faer-074](../../upstream-reports/faer-074-gevd-tiny-pencil-range/) | Generalized eigenvalues of a tiny regular pencil are inaccurate, then infinite | wrong value | tensor4all/faer#378 (`78a251af`) |
| 15 | [faer-071](../../upstream-reports/faer-071-lsmr-range/) | LSMR returns inf or 0 with `Ok` at the ends of the range | overflow or underflow | tensor4all/faer#318 (`81ec055c`) |
| 16 | [faer-068](../../upstream-reports/faer-068-complex-abs-range/) | The complex modulus is 0 for a deep subnormal and inf near the largest value | overflow or underflow | tensor4all/faer#275 (`1621d94b`) |
| 17 | [faer-067](../../upstream-reports/faer-067-gen-hessenberg-rotation-range/) | The generalized Hessenberg reduction returns inf when a column starts with a subnormal entry | inf | tensor4all/faer#258 (`263899a1`) |
| 18 | [faer-079](../../upstream-reports/faer-079-complex-sqrt-recip-accuracy/) | The complex square root loses its small component, and the reciprocal flushes to zero | inaccurate value or underflow | tensor4all/colmat-rs#252 (`b1a27ef3`) |
| 19 | [faer-076](../../upstream-reports/faer-076-qz-aed-clamped-window-accuracy/) | The blocked QZ clamps a whole-block deflation window and loses accuracy | inaccurate value | tensor4all/colmat-rs#179 (`71a03747`) |
| 20 | [faer-059](../../upstream-reports/faer-059-partial-self-adjoint-eigen-small-shape/) | `partial_self_adjoint_eigen` panics for every small matrix | panic | tensor4all/faer#214 (`d4958e3a`) |
| 21 | [faer-064](../../upstream-reports/faer-064-qz-real-aed-window-scratch/) | The real QZ workspace query uses the unrounded deflation window | panic | tensor4all/faer#253 (`3cc63cdb`) |
| 22 | [faer-065](../../upstream-reports/faer-065-qz-real-aed-sentinel-overflow/) | The real QZ subtracts past a `usize` sentinel when a window at row 0 deflates | panic | tensor4all/faer#255 (`e6bb7bee`) |
| 23 | [faer-066](../../upstream-reports/faer-066-qz-real-aed-index-scratch/) | The real QZ workspace query leaves out index arrays of the deflation step | panic | tensor4all/faer#258 (`263899a1`) |
| 24 | [faer-077](../../upstream-reports/faer-077-qz-sweep-scratch/) | The QZ workspace query is too small for the multishift sweep | panic | tensor4all/colmat-rs#179 (`71a03747`) |
| 25 | [faer-061](../../upstream-reports/faer-061-npy-to-mat-unaligned/) | `Npy::to_mat` panics when the source bytes are not aligned | panic | tensor4all/faer#215 (`f817d003`) |
| 26 | [faer-070](../../upstream-reports/faer-070-pivoted-llt-zero-block-size-hang/) | Pivoted Cholesky does not return when `block_size` is zero | hang | tensor4all/faer#318 (`81ec055c`) |
| 27 | [faer-057](../../upstream-reports/faer-057-krylov-noconvergence-residual/) | `bicgstab` and `conjugate_gradient` return the initial residual with `NoConvergence` | wrong value | tensor4all/faer#137 (`5d7a94b9`) |
| 28 | [faer-063](../../upstream-reports/faer-063-lsmr-initial-convergence-residual/) | LSMR reports a zero residual when the initial guess already converges | wrong value | tensor4all/faer#249 (`106d870f`) |
| 29 | [faer-085](../../upstream-reports/faer-085-cg-preconditioner-error-variant/) | Conjugate gradient blames the operator when the preconditioner is indefinite | wrong error | tensor4all/colmat-rs#376 (`cab88695`) |
| 30 | [faer-086](../../upstream-reports/faer-086-full-piv-lu-accumulator-tie/) | Full pivoting LU keeps the larger row when equal entries fall into different accumulators | wrong tie-break | tensor4all/faer#342 (`828fd9e4`) |
| 31 | [faer-087](../../upstream-reports/faer-087-complex-mask-load-address/) | The complex SIMD load forms an address outside the allocation for a short tail | undefined behaviour (Miri) | tensor4all/colmat-rs#250 (`3b52f381`) |

## Fixes that were already covered

Matched by cause and affected path with the text of the entry. These programs were not run again.

| Commit | Title | Entry |
|---|---|---|
| `5d4e96f6` | fix(evd): rescale the tridiagonal spectrum at the range limits | 017 |
| `b48beaf1` | fix(cholesky): rank zero for a zero first pivot | 019 |
| `90988de8` | fix(lblt): clear subdiag on a no-update 1x1 pivot | 018 |
| `b9c5b854` | fix(traits): finite complex reciprocal of a subnormal | 020 |
| `5b761057` | fix(evd): empty complex tridiagonal EVD with eigenvectors | 021 |
| `36b787c4` | fix(svd): size divide-and-conquer scratch by phase | 022 |
| `117e03aa` | fix(triangular_solve): exact solves with subnormal pivots | 014 |
| `f83ffb0b` | fix(svd): solve two-by-two blocks directly in bidiagonal QR | 026 |
| `b1ceefeb` | fix(svd): keep the merge boundary rotation orthogonal (#75) | 023 |
| `79d0293d` | fix(evd): overflow-safe norm in Schur eigenvector extraction (#77) | 025 |
| `2d00c647` | fix(evd): keep the tridiagonal QR sweep's diagonal correction (#76) | 024 |
| `efaa5ded` | lu: pivot-search ties by column then row, independent of the SIMD lane count (#102) (#105) | 001 |
| `1ac38c6d` | svd: a retained Ritz pair carries its residual estimate through the restart (closes #102) (#108) | 002 |
| `7689a535` | matmul: a diagonal product reads the depth in either direction (#113) (#117) | gemm-x86-001 |
| `27717001` | matmul: require t4a-private-gemm-x86 0.1.27 and drop the #117 workaround (#119) (#122) | gemm-x86-001 |
| `0c806f1c` | evd: clamp the eigenvector back substitution relative to the eigenvalue (#112) (#121) | 003, 025 |
| `517ef270` | sparse lu: report an exact zero pivot as LuError::NumericSingular in both backends (#132; upstream #339) (#147) | 028 |
| `b903fa12` | evd: nonsymmetric EVD fixes — ?GEEV input scaling, AED sort termination, ?LALN2 2x2 solves (#112, #144, #145) (#154) | 029, 030, 031 |
| `a99ea354` | evd: rejected Schur swaps leave T and Q unchanged; dlanv2's B = 0 case; dget34 in the validation; weekly aarch64 lane (#167) | 032 |
| `7cdf90f0` | fix: complex Jacobi rotations, LSMR abs_tolerance, and the no-rayon Y update (#203, #205, #206, #207) (#208) | 033, 034, 035 |
| `ea092566` | fix(matrix_free): implement the full-subspace branch of partial_svd (#213) (#216) | 037 |
| `8d8b648e` | fix(gevd): clear stored rotations per block column in the reduction (#219) (#224) | 036 |
| `07a09e62` | fix(gevd): protect and scale repeated-pair eigenvector solves (#233) | 038 |
| `c911ff3f` | fix: norm_max propagates NaN; stats write reversed outputs in input order (#319) | 039, 040 |
| `0dfa658c` | fix: propagate a NaN from either part in the complex simd_abs_max (#321) | 039 |
| `a9774809` | fix(mat): zero-sized elements in the owned matrix, and a byte count where an element count was passed (#288) | 041, new 069 |
| `1be2ace4` | fix(lu): do not perf-warn on contiguous row-major input (#347) | 042 |
| `9f874b4c` | fix(matmul): fx128/cx128 products outside cfg(test) (#174); pin fx128 SIMD hooks (#173) (#177) | 044 |
| `58c764d7` | fix(evd): normalize the dense reduction range for near-underflow Hermitian input (#358) (#359) | 045 |
| `195e625a` | Fix norm_l2 at the floating-point range limits (#229) | 046 |
| `02fe96cb` | Keep QR reflectors accurate near underflow (#228) (#231) | 047 |
| `2f764d2a` | Scale dense SVD inputs into range (#227) (#232) | 048 |
| `ba864a24` | fix(gevd): normalize the 1x1 coefficient pair like ?tgevc (#223) (#224) | 049 |
| `9cac6b56` | fix: qr and QDWH polar for finite input near the overflow threshold (#265, #266) (#303) | 050 |
| `94bcfab0` | fix(mat): make Mat::resize_with and Mat::truncate panic-safe (#254) (#302) | 051 |
| `a3fc06a0` | fix(zip): triangular iteration bounds on wide/tall views; ZipEq::new_unchecked asserts shapes (#305) | 052, new 081 |
| `55bf149f` | fix(cholesky): apply LLT dynamic regularization to the factor (#332) (#333) | 053 |
| `5ec74509` | fix(ldlt): count sign-corrected pivots in dynamic regularization (#421) (#422) | 054 |
| `6a3d1a0b` | fix(sparse): report the Cholesky pivot index zero-based on the simplicial path (#452) (#453) | 055 |
| `d2053f32` | fix(gevd): keep B's bulge entry in the real QZ chase (#477) (#482) | 056 (PR tensor4all/colmat-rs#488) |
| `fd573f6c` | fix(deps): take t4a-gemm-common 0.20.4, which stops the per-call RHS packing allocations (tensor4all/faer#306) | gemm-001 |

## Fixes without an entry

| Commit | Title | Reason |
|---|---|---|
| `11cdddaf` | fix(lq): keep the positive-gauge diagonal real for subnormal residues (#480) (#483) | positive gauge is a fork feature |
| `895ccd72` | fix(svd): keep small singular values on the values-only dqds route (#437) (#441) | dqds route is fork code |
| `588d2035` | fix(svd): recover unsafe fused products with normalized reflectors | fused bidiagonalization is fork code |
| `b58add64` | fix(svd): restore dqds::sweep's dmin and failure classification (#259) | dqds route is fork code |
| `643bf5c9` | fix(cost): select historical Cortex-A76 rates for non-Apple aarch64 | cost model is fork code |
| `fb356e23` | fix(evd): make Lyapunov RHS scaling magnitude-aware and pre-scale dot products | Lyapunov solver is fork code |
| `d3611255` | fix(evd): tighten halved Lyapunov overflow guards and SAFETY comment | Lyapunov solver is fork code |
| `7deaba09` | fix(evd): close remaining Lyapunov overflow paths, NaN test guards, and P26 coverage | Lyapunov solver is fork code |
| `64edc639` | fix(evd): keep the Lyapunov scalar/2x2 solves overflow-safe | Lyapunov solver is fork code |
| `f876be47` | fix(matmul): route row-major-lhs n == 1 uninit product to matvec_rowmajor (#388) | uninitialized-destination product is fork code; route only |
| `7b23a922` | fix(lu): panel-group bit identity on aarch64 (#338) (#386) | look-ahead panel group is fork code |
| `54b78494` | fix(householder): keep the row split, draw its partials from the caller's scratch (#375) | allocation, not a wrong result |
| `0121c34e` | fix(householder): no per-call allocation in the threaded V^H V reduction (#375) | allocation, not a wrong result |
| `abd2c97a` | fix(evd): exact Sylvester scratch; tile-split description (#327 follow-ups) | Sylvester solver is fork code |
| `2ef1e840` | Polar SVD: keep the singular values at the SVD's working scale (#233) | polar decomposition is fork code |
| `4ac2663d` | Polar: refuse a non-representable P and state the finite-input failures (#226 review) | polar decomposition is fork code |
| `912ab0c7` | Polar: guard QDWH against norm_l2 overflow on finite input (#60) | polar decomposition is fork code |
| `b376b3ce` | Keep the positive QR/LQ gauge finite near underflow (#246) (#247) | positive gauge is a fork feature |
| `77012641` | fix(svd): keep the exact 2x2 branch before the diagonal deflation (#209) (#220) | dqds route is fork code |
| `93da6217` | fix(svd): dqds reports a squared-factor range failure instead of an inaccurate success (#209) (#218) | dqds route is fork code |
| `e7047603` | fix(par): run a team of one participant sequentially (#168) (#178) | thread team is fork code |
| `8026f774` | fix(svd): pad the work copy on its allocated stride; make the spin-budget tip conditional (#396) | stride padding, time only |
| `71678966` | gevd: divide complex numbers without squaring the denominator in the 2x2 eigenvector solve (#370) (#374) | the scaled pencil passes on 0.24.4 and on `0ecd846`; probably caused by the fork's `07a09e62` |
| `94389037` | fix(matmul): keep the column-major team matvec's partial sums per thread (#271) (#362) | allocation, not a wrong result |
| `24e7c830` | fix(evd): take the range-scaled Schur copy from the caller's scratch (#270) (#364) | allocation in a fork entry point |
| `27f8f28d` | fix(matrix-free): declare both n x n workspaces in the self-adjoint full-subspace arm (#305) | the query belongs to the branch the fork added for faer-059 |
| `57e0f375` | fix(lu): drop the unreachable two-sided swap stage and test the one that runs (#296) (#297) | unreachable swap stage is fork code |
| `778afacc` | Support controlled iterative callbacks and observe final BiCGSTAB update | callback contract change: 0.24.4 skips the callback on half-step convergence (source read, not run) |
| `b7648f36` | Fix recursive LU panel solve without Rayon | a build without rayon passes the test on 0.24.4 and on `0ecd846` |
| `3262086b` | fix(matmul): take the replace path for a one-row uninit destination (#200) (#201) | uninitialized-destination product is fork code; route only |
| `fd46421a` | matmul: overwrite a MaybeUninit destination (#136) (#153) | uninitialized-destination product is a feature |
| `779a1b0f` | svd: finish on the rotation path when dqds does not converge (#110) (#114) | dqds route is fork code |
| `c59bda0f` | fix(svd): the dqds buffers need `alloc::vec` in a no_std build | dqds route is fork code |
| `1162f658` | fix(svd): keep a subnormal value out of the deflated-zero group (#82) | **unresolved**, see below |

## Verification conclusions and constraints

- **Environment.** x86_64 Linux, Intel i9-13900HX (AVX2 and FMA), rustc 1.96.0 (the pin of this repository) for the release and 1.100.0 for upstream `main`. The 30 programs other than faer-087 were run with `cargo run --locked` in their directories on 2026-12-26 against `faer` 0.24.4, then with a path dependency on upstream `main` at `0ecd846dc223752fd41e3ea95253b52532156c01`, the head of that branch on that day. faer-087 was run under nightly Miri (2026-12-25) against `faer-traits` 0.24.0 and the same upstream `main`, with the portable 256-bit vector because Miri cannot run the inline assembly of the AVX2 one. No other platform or release was run. faer-065 needs overflow checks and passes with `--release`. faer-082, faer-083, faer-084 and faer-086 depend on rounding or on the SIMD width.
- **Corrected entries.** faer-044 is fixed in the fork by tensor4all/colmat-rs#177. gemm-001 is partly fixed by tensor4all/faer#306. faer-043 describes the `_raw` hooks, and tensor4all/colmat-rs#173 was closed because the path the library uses converts correctly; the published `faer-traits` 0.24.0 has the same conversion in `simd_mask_load` (`src/lib.rs:1512`, read, not run). It stays in the index, marked as doubtful, to keep that reasoning.
- **Unresolved: `1162f658`** (a subnormal value put into the deflated-zero group of the SVD). The output of the public SVD was right on both upstream versions. It is not in the index.
- **Not established.** The 196 source changes in the fourth class were sorted by title and body, not by reading every diff. Four merges of the range contain conflict resolutions in the library source (`e66047ef`, `e62f3e21`, `e0a362d0`, `a3994085`), which were not reviewed.
- Nothing was reported to the upstream project.

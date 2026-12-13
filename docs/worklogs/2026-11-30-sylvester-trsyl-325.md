# Sylvester and continuous Lyapunov solvers (LAPACK `?TRSYL`, `?TRSYL3`)

Issue [#325](https://github.com/tensor4all/colmat-rs/issues/325), PR
[#327](https://github.com/tensor4all/colmat-rs/pull/327). Evidence class: ported
reference algorithms validated against LAPACK's own testers; no performance claim.

## Decisions
- **Scope and signatures** are the maintainer's sign-off on #327 (2026-11-29): the kernels
  `sylvester_from_schur_{real,cplx}` return `TrsylReport { scale, near_common }`; the drivers
  `sylvester` and `continuous_lyapunov` return `Result<(), SylvesterError>`; `C`/`X` stay separate
  so the caller's `C` is never overwritten. `blocked_threshold = 0` (LAPACK's own behaviour,
  `?TRSYL3` for every size) stays until the faer-benchmark campaign measures a crossover.
- **Two outcomes outside LAPACK's `info`** map to `Err(NoConvergence)` with `X` unspecified: a
  `scale` of `0` (only `?TRSYL3`, when no representable scaling exists), and an `X / scale` that
  is not finite. `NearCommonEigenvalues` is the only error after which `X` holds a result. The
  `# Errors` wording of both drivers is the maintainer's Ask 2; the parenthetical "for non-finite
  input it is left untouched" is pinned by P16 and is to be revisited with it.
- **Lyapunov sign** is SciPy's, `A X + X A^H = Q`. `continuous_lyapunov` does not symmetrize `X`
  (checked to be Hermitian within tolerance instead). Follow-up entry point
  `continuous_lyapunov_hermitian` (+ `continuous_lyapunov_hermitian_scratch`) guarantees `X == X^H`
  bit for bit for Hermitian `Q` (documented precondition, no `O(n^2)` check on `Q`) by computing
  only the upper triangle of `U^H Q U`, solving one triangle of the (quasi-)triangular Lyapunov
  system (`lyap.rs`: direct `3 x 3` complete-pivoting solver for real `2 x 2` diagonal blocks,
  blocked `lyap3` reusing `trsyl3`'s partition and `larmm` guards), back-transforming the upper
  triangle of `U Y U^H`, and mirroring it to the lower triangle with real diagonal entries.
- **One generic body per concern.** `trsyl_real.rs` and `trsyl_cplx.rs` share one body for the
  four `(TRANA, TRANB)` branches (traversal order plus the two sums) instead of LAPACK's four
  copies; `trsyl3.rs` is one body for `dtrsyl3.f` and `ztrsyl3.f`, parametrised by the diagonal
  tile solver. The tile loop is sequential. The partition depends on `(m, n, block_size)` and,
  for real input, on the stored subdiagonal pattern `A(l+1, l)`/`B(l+1, l)`: a boundary that
  would split a `2 x 2` block moves by one row (`partition` in `trsyl3.rs`). It never depends on
  `par`. Parallelism is inside `matmul` only, so a fixed team width is bitwise reproducible.
  (#327 review: the earlier text said "depends only on `(m, n, block_size)`".)
- **`DLASY2` and `DLALN2`** are new ports (full `DLASY2`; `DLALN2` restricted to `na = 2,
  nw = 1, wi = 0`, the only case `?TRSYL` uses). They are separate from `real_schur.rs`'s
  `lasy2`/`lasy2_12_21`, which are untouched, as is `solve_sylvester_single_block`
  (`git diff` of both files against the base is empty). `gevd`'s `ladiv` became `pub(crate)`
  (visibility only) for `ZLADIV`.
- **Block size.** `NB = max(8, ILAENV(1, '?TRSYL'))` with ILAENV a function of `min(m, n)`
  and of the scalar kind (`ilaenv.f:487-495`), or `block_size` raised to 8.
- **Deviations from LAPACK** (each noted in the provenance block of the file):
  `SMIN` and the quasi-triangular reads never touch entries below the first subdiagonal (LAPACK's
  `DLANGE` would); the unused norms of the diagonal tiles are not computed; the real tile-boundary
  shift tests the subdiagonal entry only (LAPACK also requires the superdiagonal to be nonzero,
  which would split a valid block with a zero superdiagonal entry; the two agree on standardized
  blocks); `DLASCL` with `CFROM = 1` is a plain scaling.
- **Drivers** follow `evd`'s Hessenberg + Schur sequence, without `geev_scaling` (the equation
  couples `A` and `B`, so independent scalings are wrong). Non-finite input is rejected before `X`
  is written. The scratch queries are exact sums of the pieces actually used.

## Paths LAPACK's testers do not reach, and the extensions that cover them
- SSYL01 never tiles: real `NB = 48` with `m = 32` gives one tile, so `?TRSYL3` falls back to
  `?TRSYL`. The SYL01 factors are strictly upper triangular, so no `2 x 2` block meets a tile
  boundary; GET35 is too small to tile; only SYL01's consistency check looks near the `SCALE = 0`
  return. colmat's own tiled and thread-team extensions (`lapack_sylvester_tiled_cases`,
  `lapack_sylvester_parallel`, labelled as colmat's) and the unit tests U10-U13 drive those paths.
- SSYL01 (`ssyl01.f:246-251`) accumulates its first residual into `C` instead of `CC`, so its
  second solve sees the residual as right-hand side; the port follows the sibling testers.
- SYL01 uses deterministic fixtures instead of xLATMR's random sequence (Q6).

## Verification conclusions and constraints
- All twelve `lapack_sylvester_*` records are complete (`attempted == planned`, no failures, no
  diagnostics), see `docs/lapack-validation.md`.
- Two of the red-stage unit tests were corrected in a separate commit with the coordinator's
  approval: U4 (the dual system of `Minus` has right-hand side `-C^H`) and U8 (the subnormal
  pivots are perturbed to `SMIN` from `SMLNUM = sfmin*M*N/eps`, so the residual is normalised by the
  kernel's own `SMLNUM`, as U7 does).
- **Unverified:** the `Auto` dispatch threshold (the faer-benchmark campaign); N2
  (`blocked_kernel_on_a_team_allocates_nothing`) runs only on x86_64, because off x86_64 the tile
  updates reach the `gemm` crate, which allocates per call (#56); P10(b) skips its f32 points.

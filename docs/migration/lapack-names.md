# LAPACK names: one flat table

One row per LAPACK routine, with the entry point this fork provides. The Fortran guide
([fortran.md](fortran.md)) explains the calling conventions; this page is the lookup table an agent
or a person needs when it knows the LAPACK name and nothing else.

`?` means the four standard precisions (`s`, `d`, `c`, `z`). This fork is generic over the scalar
type, so one Rust function serves all four where the algorithm applies to complex data.

| LAPACK | Operation | faer entry point | Defined at |
| --- | --- | --- | --- |
| `?getrf` | LU with partial (row) pivoting, `P A = L U` | `MatRef::partial_piv_lu(par)`, or `lu_in_place` | `faer/src/linalg/solvers.rs:408`, `faer/src/linalg/lu/partial_pivoting/factor.rs:625` |
| `?getc2` | LU with complete pivoting | `MatRef::full_piv_lu(par)`, or `lu_in_place` | `faer/src/linalg/solvers.rs:414`, `faer/src/linalg/lu/full_pivoting/factor.rs:581` |
| `?getrs`, `?gesv` | Solve from an existing LU / factor and solve | `Solve::solve_in_place`, `Solve::solve` | `faer/src/linalg/solvers.rs:119`, `:231` |
| `?gbtrf`, `?gbtrs('N')` | Square general banded LU with partial pivoting and reusable solves | `linalg::lu::banded::lu_in_place`, then `BandedLuRef::solve_in_place` | `faer/src/linalg/lu/banded/mod.rs` |
| `?gtsv` | General tridiagonal solve with partial pivoting | `linalg::lu::tridiagonal::solve_in_place` | `faer/src/linalg/lu/tridiagonal/mod.rs` |
| `?getri` | Inverse from a factorization | `DenseSolve::inverse` | `faer/src/linalg/solvers.rs:58` |
| `?gecon` | Reciprocal condition estimate | **No equivalent** | — |
| `?geqrf` | QR factorization | `MatRef::qr(par)`, or `qr_in_place` | `faer/src/linalg/solvers.rs:420`, `faer/src/linalg/qr/no_pivoting/factor.rs:407` |
| `?orgqr`, `?ungqr`, `?ormqr` | Form or apply `Q` | `Qr::compute_Q`, `Qr::compute_thin_Q` | `faer/src/linalg/solvers.rs:1382`, `:1403` |
| `?geqp3` | Column-pivoted QR, `A P^T = Q R` | `MatRef::col_piv_qr(par)`, or `qr_in_place` (column pivoting) | `faer/src/linalg/solvers.rs:426`, `faer/src/linalg/qr/col_pivoting/factor.rs:372` |
| `?gelqf` | LQ factorization | `lq_in_place` | `faer/src/linalg/lq/no_pivoting/factor.rs:47` |
| `?geqlf`, `?orgql`, `?ungql` | QL factorization, form `Q` | `ql_in_place`, `ql::no_pivoting::unitary::unitary` | `faer/src/linalg/ql/no_pivoting/factor.rs:40`, `faer/src/linalg/ql/no_pivoting/unitary.rs:28` |
| `?gerqf`, `?orgrq`, `?ungrq` | RQ factorization, form `Q` | `rq_in_place`, `rq::no_pivoting::unitary::unitary` | `faer/src/linalg/rq/no_pivoting/factor.rs:41`, `faer/src/linalg/rq/no_pivoting/unitary.rs:28` |
| `?gels` | Least squares through QR | `Qr::solve_lstsq` (`SolveLstsq`) | `faer/src/linalg/solvers.rs:851` |
| `?gelss` | Minimum-norm least squares through the SVD, rank and singular values returned; tall, square or wide `A` | `linalg::svd::svd_lstsq` (cut-off `SvdLstsqParams { rel_tol: Some(rcond), .. }` for `rcond >= 0`; for `rcond < 0`, where `?gelss` uses `eps * sigma_1` on the rescaled matrix with a safe-minimum floor, pass roughly `rel_tol: Some(eps)`, not the sentinel `-1`, which colmat treats as no relative cut-off; the default cut-off is `max(m, n) * eps`, not `?gelss`'s) | `faer/src/linalg/svd/mod.rs:1990` |
| `?gelsd` | Least squares / minimum norm through the SVD | `Svd::solve_lstsq` (`SolveLstsq`; `m >= n`, cut-off at `sigma == 0`) | `faer/src/linalg/solvers.rs:872` |
| `?pbtrf('L')`, `?pbtrs('L')` | Positive-definite banded Cholesky and reusable solves | `linalg::cholesky::banded::cholesky_in_place`, then `BandedLltRef::solve_in_place` | `faer/src/linalg/cholesky/banded/mod.rs` |
| `?potrf` | Cholesky, `A = L L^H` | `MatRef::llt(side, par)`, or `cholesky_in_place` | `faer/src/linalg/solvers.rs:451`, `faer/src/linalg/cholesky/llt/factor.rs:67` |
| `?pstrf` | Cholesky with complete pivoting and a rank stop | `cholesky_in_place` (pivoted LLT) | `faer/src/linalg/cholesky/llt_pivoting/factor.rs:47` |
| `?potri` | Inverse from a Cholesky factor | `DenseSolve::inverse` on the `Llt` object | `faer/src/linalg/solvers.rs:58` |
| `?sytrf`, `?hetrf` | Symmetric indefinite, Bunch–Kaufman | `MatRef::lblt(side, par)`, or `cholesky_in_place` (Bunch–Kaufman) | `faer/src/linalg/solvers.rs:471`, `faer/src/linalg/cholesky/bunch_kaufman/factor.rs:1204` |
| `?sytrd`, `?hetrd` | Tridiagonal reduction | `tridiag_in_place` | `faer/src/linalg/evd/tridiag.rs:278` |
| `?gehrd` | Hessenberg reduction | `hessenberg_in_place` | `faer/src/linalg/evd/hessenberg.rs:567` |
| `?gebal` | Balancing | `balance_in_place`, `balance_eigenvectors_in_place` | `faer/src/linalg/evd/balance.rs:86`, `:245` |
| `?syev`, `?heev`, `?syevd`, `?heevd` | Symmetric eigenproblem | `MatRef::self_adjoint_eigen(side, par)`, `self_adjoint_eigenvalues` | `faer/src/linalg/solvers.rs:479`, `:545` |
| `?laed4` | Secular equation root for a positive rank-one update | `colmat::linalg::evd::secular::{secular_root, secular_roots}`; returns `(shift, mu)` instead of LAPACK's `DELTA` | `faer/src/linalg/evd/tridiag_evd/secular.rs` |
| `?syevr`, `?heevr` | Symmetric eigenproblem with a selected range | **No equivalent**: no range or Sturm-count interface | `docs/lapack-validation.md:46` |
| `?sygv`, `?hegv` | Generalized symmetric eigenproblem | `MatRef::self_adjoint_generalized_eigen(b, par)` | `faer/src/linalg/solvers.rs:498` |
| `?sygst`, `?hegst` (`itype = 1`) | Reduce a self-adjoint definite pair to standard form, `L^-1 A L^-H`, in place (lower triangle; `uplo = 'U'` through transposed views) | `linalg::gevd::self_adjoint_to_standard_in_place` | `faer/src/linalg/gevd/to_standard.rs:95` |
| `?stebz`, `?stein` | Bisection / inverse iteration on a tridiagonal | **No equivalent** | — |
| `?gesvd`, `?gesdd` | SVD | `MatRef::svd(par)`, `thin_svd`, or `svd` | `faer/src/linalg/solvers.rs:434`, `:442`, `faer/src/linalg/svd/mod.rs:741` |
| `?bdsqr` | SVD of a bidiagonal matrix | `bidiagonal_svd` | `faer/src/linalg/svd/mod.rs:460` |
| `?lasq1` | Values-only real bidiagonal dqds | `bidiagonal_dqds` and `bidiagonal_dqds_scratch`; error rollback is supported, LAPACK iteration codes/intermediate qd factors are not | `faer/src/linalg/svd/mod.rs`, public dqds contract |
| `?geev` | Nonsymmetric eigenproblem | `MatRef::eigen(par)` | `faer/src/linalg/solvers.rs:805` |
| `?ggev` | Generalized nonsymmetric eigenproblem | `MatRef::generalized_eigen(b, par)` | `faer/src/linalg/solvers.rs:795` |
| `?gees` | Schur factorization | `schur_real`, `schur_cplx`, `schur_scratch` (with `SchurDecompParams`) | `faer/src/linalg/evd/mod.rs:2216`, `:2291`, `:2157` |
| `?trevc` | Eigenvectors from a Schur form | `eigenvectors_from_schur_real`, `eigenvectors_from_schur_cplx` | `faer/src/linalg/evd/mod.rs:1797`, `:1866` |
| `?tgevc` | Eigenvectors from a generalized Schur form | `gevd_from_schur_real`, `gevd_from_schur_cplx` | `faer/src/linalg/gevd/mod.rs:2135`, `:2212` |
| `?trtri` | Triangular inverse | `invert_lower_triangular`, `invert_upper_triangular` | `faer/src/linalg/triangular_inverse.rs:171`, `:216` |
| `?trsv`, `?trsm` | Triangular solve | `solve_lower_triangular_in_place`, `solve_upper_triangular_in_place` | `faer/src/linalg/triangular_solve.rs:283`, `:385` |
| `?larfg` | Generate a Householder reflector | `make_householder_in_place` | `faer/src/linalg/householder.rs:117` |
| `?lange`, `?lansy` | Matrix norms | `MatRef::norm_l2`, `norm_max`, `norm_l1` | `faer/src/mat/matref.rs:1669`, `:1658`, `:1691` |
| `?trsyl`, `?trsyl3` | Sylvester equation with quasi-triangular operands | `sylvester_from_schur_real`, `sylvester_from_schur_cplx` (`TrsylMethod::Unblocked` is `?trsyl`, `Blocked` is `?trsyl3`); the Bartels-Stewart drivers `sylvester`, `continuous_lyapunov`, and `continuous_lyapunov_hermitian` (Hermitian `Q`, bit-exact `X == X^H`) add the Schur decompositions. `scale` and `info` come back as `TrsylReport { scale, near_common }` | `faer/src/linalg/evd/sylvester/mod.rs` |
| `?laexc`, `?trexc` | Swap blocks in a Schur form | `reorder_schur_real`, `reorder_schur_cplx` | `faer/src/linalg/gevd/reorder.rs:661`, `:722` |
| `?getf2` | Unblocked LU panel | Not separately exposed; `lu_in_place` runs it internally | `faer/src/linalg/lu/partial_pivoting/factor.rs:625` |
| `?gesdd` with `jobz='O'` and a workspace query | Optimal-workspace SVD | `svd_scratch` sizes the workspace; there is no `lwork = -1` query | `faer/src/linalg/svd/mod.rs:677` |

## Storage and leading dimensions

LAPACK takes a column-major buffer and an explicit leading dimension. A `MatRef` carries both strides
and a shape, so there is no `lda` argument: pass the view, and the stride is part of it. A
`MatRef` from `from_column_major_slice(&s, m, n)` is the exact equivalent of a LAPACK array with
`lda = m` (`faer/src/mat/matref.rs:207`).

Row-major input does not need a transposed copy at the call site: LU, QR and Cholesky detect it and
factor a column-major copy internally above `64 * 64` elements (`faer/src/linalg/mod.rs:71`). LAPACK's
own row-major interface does the same copy, so this is the same cost, made invisible.

## In-place, scratch and `Result`

- Every factorisation exists as an owning method (`a.qr(par)`, which copies and allocates) and as an
  in-place function (`qr_in_place(a, h, par, stack, params)`, which writes into the caller's buffers).
  The in-place form is what a LAPACK port wants: it is the one that takes a workspace.
- LAPACK's `lwork` query becomes `*_scratch(..)` returning a `StackReq`, which the caller combines
  and passes as a `MemStack`; a `MemBuffer` the caller keeps across calls is the "reuse the
  workspace" idiom.
- LAPACK reports through `info`. Here the LU and QR calls are infallible and report through their
  info struct (`PartialPivLuInfo { transposition_count, rank }`,
  `faer/src/linalg/lu/partial_pivoting/factor.rs:562`); `llt`, `ldlt`, `svd`, `evd` and the
  generalized routines return `Result` with an enum per family
  (`faer/src/linalg/solvers.rs:7`–`:12`).
- The parallel argument is a `Par`, and it is the caller's budget, not a thread count setting
  (`faer/src/lib.rs:1070`).

## Open gaps

Condition estimation (`gecon`, `trcon`, `pocon`), `?syevr`'s range and Sturm-count interface,
`?stebz`/`?stein`, the expert drivers (`?gesvx`, `?gelsy`, `?ggglm`), packed storage, transposed banded LU solves,
upper-band Cholesky, and the `lwork = -1` query convention have no equivalent. `docs/lapack-validation.md` lists which LAPACK
test families were ported and which were deliberately omitted.

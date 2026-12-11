# Pfaffian and skew-symmetric inverse from one Parlett–Reid reduction (colmat-rs#389)

## Decisions
- **Shared factorization via `const FACTOR: bool` monomorphization.** `pfaffian`
  and `pfaffian_inverse` share `pfaffian_impl<const FACTOR: bool, T>`, taking a
  direct `FactorOutput` struct (empty views/slices when `FACTOR == false`) so
  `pfaffian` keeps zero overhead and no `Option` unwraps appear in the inner
  loop. Only the strict lower triangle of `a` is read (`a` is never modified),
  and all transposes are algebraic (non-conjugating).
- **Exact scratch query with phase-1/phase-2 tail reuse.**
  `pfaffian_inverse_scratch` returns `StackReq::EMPTY` for `n == 0` and odd `n`
  (deliberately differing from `pfaffian_scratch`, which is non-empty for odd
  `n`), because `pfaffian_inverse` rejects odd dimensions before touching the
  stack. For nonzero even `n`, persistent buffers (`lower`, `diagonal`,
  `permutation`) are allocated first and `pfaffian_factor`'s working stack is
  released on return (dropping its advanced `MemStack` position) so phase 2
  reuses the same tail via `StackReq::or` for `inverse_l` and `weighted`.
- **Minimal-triangle inverse assembly.** `invert_unit_lower_triangular` writes
  only the strict lower triangle of `L^-1`; the weighting pass forms only the
  strict lower triangle of `W = D^-1 L^-1`; `linalg::matmul::triangular::matmul`
  computes `UnitTriangularUpper(L^-T) * StrictTriangularLower(W)` into the
  strict lower triangle of `lower` (`Accum::Replace`), and the final scatter
  mirrors off-diagonals and zeroes the diagonal through `permutation`.
- **Pivot reciprocals via `math_utils::recip`.** Kept `math_utils::recip`
  instead of switching extended-precision pivots to `/`: for `fx128`,
  `recip_impl` already computes `Quad::from(1.0) / d`; for `cx128`,
  `math_utils::recip` uses scaled complex reciprocation (`recip_impl`) avoiding
  spurious `re^2 + im^2` overflow/underflow that unscaled `Complex::div` hits;
  and storing `1 / d_k` supplies both `-1 / d_{j/2}` directly and `O(n^2)`
  multiplications rather than `O(n^2)` divisions. The `inv == zero()` guard is
  unreachable for IEEE scalars with subnormals and is kept defensively for
  custom `ComplexField` types (or flush-to-zero environments) whose `recip`
  can underflow to zero.
- **Error-variant split (`NumericalFailure` vs `NonFiniteInverse`).** Added
  `PfaffianError::NonFiniteInverse` (breaking for exhaustive matches on the
  non-`#[non_exhaustive]` `PfaffianError` enum, allowed by `AGENTS.md`). Inside
  the retained-factor loop, nonfinite `raw` (`A[r, k+1]`) or `right`
  (`A[r, k] / d`) values poison the trailing Schur-complement update and would
  fail `pfaffian` as well, so they report `NumericalFailure`. Nonfinite `left`
  (`-A[r, k+1] / d`, formed only for `L`), overflowing/underflowing pivot
  reciprocals, nonfinite weighted entries `W`, and nonfinite final inverse
  entries leave `pfaffian` unaffected and report `NonFiniteInverse`.
- **Provenance.** Algorithm structure was informed by `AtelierArith/faer`
  commit `a3dd7b450e81df16065ebf51788414d87bb44171`
  (`faer/src/linalg/pfaffian/mod.rs`), rewritten directly against `colmat`'s
  `linalg::pfaffian` module, scaled `math_utils::recip`, `StackReq::or` phase
  reuse, and strict-lower triangular `matmul`.

## Verification conclusions and constraints
- **What is established:**
  - Factor reconstruction `L D L^T = A[perm, perm]` across `f32`, `f64`, `c32`,
    `c64`, `fx128`, and `cx128` for `Par::Seq` and `Par::Team` (including
    across `PANEL = 24` boundaries), without touching `lower`'s diagonal or
    upper triangle.
  - Public contract and numerical residuals (`max |A X - I|` and `max |X A - I|`
    within precision/dimension/scale-aware bounds, exact skew-symmetry, exact
    zero diagonal, bit-identical Pfaffian vs `pfaffian`, unchanged `a`) across
    `f32`/`f64`/`c32`/`c64` (up to `n = 128` for `f64`/`c64`, hitting
    `work_rows != n` for both `f64` and `c64`), `fx128`/`cx128`, strided/row-major/negative-row-
    stride views, dirty reused `out` buffers, exact scratch queries including
    empty/odd `StackReq::EMPTY`, panic contracts, all `NonFiniteInverse` and
    `NumericalFailure` branches, `Display`/`Debug`/`Error` traits, `Par::Seq`
    vs `Par::Team` agreement, and zero per-call heap allocation on warm
    `Par::Team` calls (`faer/tests/no_step_alloc.rs`).
- **What remains unverified or out of scope:**
  - No formal quiet-host, boost-off `faer-benchmark` campaign measurement was
    performed (only an informal single-host check is noted in PR #396); no
    upstream `faer` performance comparison was run.
  - No LAPACK validation family applies (LAPACK has no Pfaffian routine).
  - `faer-ffi` C bindings are not exposed (the existing `pfaffian` routine is
    not exposed in `faer-ffi`).

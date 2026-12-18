# Sparse LU reciprocal condition estimate (#72)

## Reproduction (the issue's falsification step)

- Rank-one `u v^T` on `colmat` at `945ad15`, x86_64 (i9-13900HX), f64, `Par::Seq`:
  - `u = 1..n`, `v = u`, `n = 2..64`: both backends return `NumericSingular`, in the default
    build and with `-C target-cpu=native`. For `n = 2` the multiplier `1/2` is exact; for
    `n >= 3` the supernodal panel has a later pivot that is exactly zero even though the
    second one is not (dense `diag(U)` for `n = 3`: `[3, 2.2e-16, 0]`), and the backend checks
    every diagonal entry of the panel.
  - The issue's `[[1, 1], [3, 3]]`, and `u = (1, 5), (1, 6), (1, 7), (2, 3), (1, 3, 9)` with
    `v = 1`: simplicial `NumericSingular`, supernodal **`Ok`**, in the default build.
- Cause: Rust never contracts `a * b + c`, so the simplicial backend (scalar code) computes
  `1 - fl(1/3) * 3 = 0`. The dense partial-pivoting leaf the supernodal backend uses
  (`leaf_step_simd`) calls `mul_add` explicitly, and pulp dispatches it to AVX2+FMA at run
  time, giving `5.55e-17`. On aarch64 NEON has FMA unconditionally, so the supernodal result is
  expected to be the same there; not run.
- The falsification criterion ("the family already returns `NumericSingular` in both backends")
  is therefore not met, and option (b) applies.

## Decisions

- No tolerance-based rejection (maintainer decision 2026-12-17): `NumericSingular` stays
  exact-zero in both backends, and the dense LU error policy is untouched.
- `LuRef::rcond_estimate(A, par, stack)` returns `1 / (norm1(A) * est)`, with `est` from
  Hager's method in Higham's refinement as LAPACK's `?lacn2` runs it (the complex variant:
  moduli decide convergence, which is also correct for real types; the real-only sign-repeat
  shortcut is not taken, so a real matrix may cost one more solve pair than `dlacn2`). The
  solves are the factorization's own `A` and `A^H` solves, so both backends share one definition.
- `A` is passed in rather than its norm being stored at factorization time: `NumericLu<I, T>` has
  no `T: ComplexField` bound to hold a `T::Real`, and LAPACK's `?gecon` likewise takes the norm
  from the caller. The cost is that the caller must pass the same matrix.
- Edge values: `1` for `n = 0`, `0` for a zero norm or an overflowing estimate, NaN propagated,
  clamped to at most `1`.

## Verification conclusions and constraints

- The small fixed cases are estimated exactly against an explicit dense inverse, so the tests
  use a tight relative tolerance (`1e-12` / `1e-4`) rather than the estimator's factor-3 band;
  a different matrix may legitimately be estimated within that band only.
- The rank-one test accepts either signal (`NumericSingular`, or `Ok` with `rcond <= 4 n eps`),
  so it holds with and without FMA; on this host it exercises the `Ok` branch in the supernodal
  backend and the error branch in the simplicial one.
- Not verified: aarch64 and x86_64 without FMA at run time; the estimator's cost on large
  matrices (no timing claim).

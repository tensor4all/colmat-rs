# General tridiagonal solves

## Decisions

- [#351, PR 2](https://github.com/tensor4all/colmat-rs/issues/351) exposes a
  one-shot, in-place solve that takes the three diagonals as slices. The
  factorization uses partial pivoting between adjacent rows. During
  elimination the lower diagonal holds the multipliers, and the main and
  upper diagonals hold part of the upper factor.
- The workspace holds `max(n - 2, 0)` scalar entries for the upper factor's
  second superdiagonal and `max(n - 1, 0)` boolean pivot flags. The scratch
  requirement is independent of the number of RHS columns for a nonempty
  solve. Factorization runs before any RHS writes, so a zero pivot leaves
  the RHS untouched. Each subsequent substitution stays within one column
  and can run on a caller-owned team.
- The kernel follows LAPACK's GTTRF and GTTS2 elimination and solve steps
  and returns a typed zero-based pivot index. Banded LU and the
  tridiagonal solver share the scalar division helper. The tridiagonal
  solver operates directly on its diagonal slices and their linear workspace.

## Verification conclusions and constraints

- The public contract tests cover consecutive swaps, second-superdiagonal
  fill, scratch reuse, a strided RHS, empty systems and singular-pivot
  behavior. The `not-a-knot` test uses the derivative system for the cubic
  polynomial at four equally spaced knots. Range tests cover positive normal
  and subnormal pivots and near-maximum pivots for all four scalar types.
  The focused public test fails to compile against parent `9e0420a1`,
  which lacks the tridiagonal entry point. The warmed four-thread allocation
  test observed zero heap allocations and confirmed dispatch to the held team.
- The `tridiagonal_solve` validation family adapts LAPACK GTT01 and GTT02.
  The checkers retain the original threshold of 30, and the fixtures include
  adjacent swaps and 2- and 4-thread teams. All 192 cases passed. See the
  [validation inventory](../lapack-validation.md#inventory).
- An independent comparison with system LAPACKE 3.10.0 and OpenBLAS 0.3.20
  passed 144 cases per scalar type. Orders 1, 2, 3, 7, 17 and 40 used 1, 3
  and 8 RHS columns. Nonsingular solutions agreed in equation space. All
  288 zero-row cases agreed on the first zero-pivot index and preserved the
  colmat RHS.
- Performance is unmeasured. The work bound is linear in the order of the
  matrix for factorization and per RHS column for substitution.

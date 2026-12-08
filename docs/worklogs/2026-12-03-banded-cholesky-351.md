# Lower-band Cholesky and reusable solves

## Decisions

- [#351, PR 3](https://github.com/tensor4all/colmat-rs/issues/351) exposes
  an in-place symmetric or Hermitian positive-definite factorization in
  LAPACK's column-major lower-band layout. The main diagonal is in row
  zero, and the input's real diagonal determines the pivots. A successful
  call borrows the factor as a reusable solve handle.
- The unblocked factorization uses a lower-band Hermitian rank-one
  update. A non-positive or NaN pivot returns the existing
  `LltError::NonPositivePivot` with its zero-based index. The band can
  be partially factored on error.
- Factorization is sequential. The solve applies forward substitution
  and conjugate-transposed back substitution per RHS column, so columns
  can run on a held team. Both workspace queries return an empty
  requirement. The algorithm keeps the factor inside the original band.

## Verification conclusions and constraints

- Public tests cover Hermitian conjugation, the positive real factor
  diagonal, reuse on separate RHS blocks, negative RHS row stride,
  padded storage, empty systems and typed non-positive-pivot errors.
  Range tests cover normal and subnormal input through near-maximum
  pivots in all four scalar types. The focused public tests fail to
  compile against parent `923ef45b`, which lacks the banded Cholesky API.
  The warmed four-thread allocation test observed zero heap allocations
  and confirmed dispatch to the held team.
- The `banded_cholesky` family adapts LAPACK PBT01 and PBT02 with the
  original threshold of 30. All 264 cases passed, including 2- and 4-thread teams. Its
  lower-band factors and checker sources are recorded in the
  [validation inventory](../lapack-validation.md#inventory).
- An independent comparison with system LAPACKE 3.10.0 and OpenBLAS
  0.3.20 passed 75 cases per scalar type. Orders 1, 2, 3, 8 and 33 used
  bandwidths 0, 1, 2, 4 and 8. Positive-definite solves agreed in
  equation space for three RHS columns. All 200 zero- or negative-diagonal
  cases agreed on the first non-positive pivot index.
- Performance is unmeasured. The implementation uses column-local
  triangular substitutions and the unblocked banded factorization.

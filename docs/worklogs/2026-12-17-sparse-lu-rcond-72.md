# Sparse LU: a reciprocal condition estimate instead of a tolerance cutoff (#72)

## Decisions

- [#72](https://github.com/tensor4all/colmat-rs/issues/72) offered two shapes for the follow-up: (a)
  reject a pivot whose magnitude is below a caller-visible tolerance, or (b) expose a condition
  estimate on the factorization and leave the cutoff to the caller. The maintainer decision of
  2026-12-17 chose (b), so no tolerance-based rejection and no change to the dense LU error policy was
  added.
- The reproduction in the triage is real on this target: `A = [[1,2,3],[4,5,6],[7,8,9]]` is exactly
  singular in exact arithmetic, its last pivot does not round to an exact zero, and both sparse
  backends factor it as `Ok`. The rank-one family `u vᵀ` with integer entries, which the triage used
  as its candidate reproduction, *is* rejected with `NumericSingular` in both backends here, so the
  falsification criterion is not met and the estimate was implemented.
- The estimate is `1 / (||A||_1 * est ||A^{-1}||_1)` on `LuRef`, with both norms the largest column sum
  of *moduli* (faer's `abs`, not `abs1`, whose complex value is `|re| + |im|`): `||A||_1` is computed
  directly from the entries of the matrix at factorization time and stored in `NumericLu`; `||A^{-1}||_1` comes from at most
  `RCOND_ESTIMATE_MAX_ITER = 5` Hager iterations from each of two starting vectors, each iteration a
  solve with `A` and one with `Aᵀ`. The same
  definition therefore applies to the simplicial backend, the supernodal backend and the dense
  partial-pivoting panel it calls, because the estimate only uses the public solves.
- Two starts, because one is not enough: Hager's iteration from the uniform vector can miss arbitrarily
  severe ill-conditioning. For `A = diag(0.25, [[1, 1-d], [1-d, 1]])` with `d = 1e-8` the uniform start
  picks the `0.25` block, stops at `est = 4` and reports `1/(4(2-d))` where the true reciprocal
  condition number is `d/(2-d)` — off by a factor of order `1/d` already at `n = 3`. The second start is
  Higham's alternating-sign probe `x_j = (-1)^(j+1) (1 + (j-1)/(n-1))`; the estimate is the maximum of
  the two runs.
- Rejected: `||A||_1 ≤ || |L| |U| ||_1` as the denominator (needs a second walk over both backends'
  L/U storage, and is an overestimate); materializing the factors with `LuRef::factors` (allocates);
  storing the norm as a real-valued `T` to avoid a trait bound (`NumericLu` and the `sparse::solvers`
  wrapper now carry `T: ComplexField`).

## Verification conclusions and constraints

- The estimate is an upper bound on the true reciprocal condition number in exact arithmetic, because
  every quantity compared is `||A^{-1} x||_1 / ||x||_1` for some `x`. It is a heuristic, not a bound: it
  is only as good as the columns of `A^{-1}` the two starts and their iterations happen to reach, a
  large value does not establish good conditioning, and no worst-case factor is claimed. The
  dense-reference tests assert the lower-bound direction (`est >= reference` up to rounding) and a tight
  upper comparison only where the fixture is one the probe reaches.
- Covered by `faer/tests/sparse_lu_singularity.rs`: the estimate against the dense partial-pivoting LU's
  inverse (a different code path, not the sparse factors' own solves) for real `f32`/`f64` and `c64`,
  two exact values where `\|.\|_1 != \|.\|_inf` so a transposed estimate would fail, the exactly
  singular integer matrix, exact-zero pivots still erroring in both backends, a near-singular 2×2 and
  3×3, an exact power-of-two rescaling, well-conditioned controls, and the `diag(0.25, B)` block matrix
  on both backends.
- A denominator that collapses to zero is reported as `0` (the singular end), not as `1`. A matrix
  whose column sums overflow the scalar type has an infinite `\|A\|_1` and therefore also reports `0`.
- Checked against the counterexamples a reviewer raised for the estimator: the near-rank-one family
  `[[1, 1-d], [1-d, 1]]` with `d = 1e-8` gives the expected `d/(2-d)` from the uniform start, and
  duplicate triplets are summed by the sparse constructors before the norm is taken, so a stored matrix
  never double-counts. The `diag(0.25, B)` block matrix is the counterexample the uniform start does
  hide; the alternating-sign start recovers it, and the test pins both the estimate's value and its
  lower-bound direction against the dense reference on both backends. No worst-case statement is made:
  the estimator is a heuristic.
- Not verified: the effect of FMA contraction on x86_64 and any target other than aarch64 macOS. The
  tests accept either signal for the exactly singular cases, so a target where the pivot rounds to an
  exact zero passes through the `NumericSingular` branch instead of asserting the estimate.
- The triage's rank-one family and the FMA cross-target sweep remain unrecorded; the local result above
  says the family is rejected on aarch64, and the estimate is the signal for the case that is not.

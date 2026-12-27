# Self-adjoint GEVD reduction switch by size and thread count (#464)

## Decisions
- `self_adjoint_gevd_reduce` takes the in-place reduction
  (`linalg::gevd::self_adjoint_to_standard_in_place`) for `n >= 384` on one
  thread, `n >= 512` on two to four threads, and `n >= 1024` on more than four
  threads, and keeps the two-solve reduction below. The thread count is
  `Par::degree()`, the count the rest of the crate uses. The constants live in
  one place in `faer/src/linalg/solvers.rs` with the maintainer's table.
- The thresholds are the maintainer's decision in
  tensor4all/colmat-rs#464 (comment of 2026-12-27T10:16:03Z), taken from the
  recorded EVO-X2 rows of tensor4all/colmat-benchmark#396, #400 and #410 (new
  over old whole solve, width 64; two runs per cell for n = 384 to 768, one
  per type for n = 256, 1024 and 2048). No new measurement was run for this
  change; two and sixteen threads were not measured.
- Only the lower triangle of the reduced matrix is filled on the in-place path;
  `self_adjoint_eigen(Side::Lower)` and `self_adjoint_eigenvalues(Side::Lower)`
  read only that triangle, and the final `L^H` back substitution is unchanged.
- The in-place path ignores an imaginary part on the diagonal of `A`, while the
  two-solve path feeds it into the solves; this only matters for input that is
  not self-adjoint.
- Upstream base of the fork: nothing upstream was measured.

## Verification conclusions and constraints
- `linalg::solvers::gevd_reduce_tests::in_place_reduction_boundaries_by_thread_count`
  pins both sides of every threshold and the class boundaries.
- `faer/tests/self_adjoint_generalized_eigen.rs` checks residual and
  B-orthonormality on both sides of each limit for `f64` and `c64` at one, four
  and eight threads, with the existing tolerances; it also exercises the
  values-only entry point at those sizes.
- At or above the threshold the result differs from the previous two-solve
  reduction by rounding. No public API change.
- Quiet-host before/after rows at 1, 2, 4, 8 and 16 threads on evo2 remain the
  maintainer's pre-merge gate, not measured on this worker.

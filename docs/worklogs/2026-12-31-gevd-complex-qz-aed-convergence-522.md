# Complex QZ AED inner convergence flag (#522)

## Decisions

- `aggressive_early_deflation` now returns `Option<(usize, usize)>`: when its inner `hessenberg_to_qz_blocked` returns `false`, AED returns `None`, `hessenberg_to_qz_blocked` returns `false`, and the existing `hessenberg_to_qz_converged` path reports `GevdError::NoConvergence`. No tolerance or iteration-budget change.
- The forcing test lives in the owning module's inline tests as the review rules require for a private routine. It uses a `#[cfg(test)]` thread-local cap on the unblocked QZ's `maxit`, set to zero for the inner AED window of a 15 x 15 pencil at `blocking_threshold = 15`; the first unblocked call consumes it, so the outer blocked call finishes normally. With the inner flag ignored again the blocked routine returns `true` and the test fails.

## Verification conclusions and constraints

- The test is deterministic and takes milliseconds. It fails on the pre-fix behaviour (AED ignores the inner flag, blocked QZ returns `true`) and passes with the propagation.
- Upstream disposition: published `faer` 0.24.4 has the same unguarded call in `src/linalg/gevd/qz_cplx/mod.rs` (around line 918): `hessenberg_to_qz_blocked(...)` result discarded. Source read only; no standalone reproducer was run because forcing the inner stall needs the test-only iteration cap. The missing-`NoConvergence` symptom on published `faer` is already recorded in [faer-083](../../upstream-reports/faer-083-qz-complex-silent-nonconvergence/). Upstream `main` at `0ecd846` was not fetched or run in this slot.

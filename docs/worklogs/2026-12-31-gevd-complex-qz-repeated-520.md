# Complex QZ repeated-eigenvalue shift (#520)

## Decisions

- Fix the cancellation in `hessenberg_to_qz_unblocked` by forming `g2 = abi12*ad21` directly and taking the root from the diagonal difference, as LAPACK `zhgeqz` does. The real QZ and the exceptional shift for #352 are unchanged.
- Test the blocked QZ path explicitly with `blocking_threshold = 15` at n = 40 instead of relying on n = 20 (the default threshold is 75), and bound the residual checks by `32 n eps`.
- Record the upstream defect as [faer-088](../../upstream-reports/faer-088-qz-complex-repeated-shift/) and correct faer-083: the exceptional shift added for #352 did not remove the stall for repeated eigenvalues.

## Verification conclusions and constraints

- On 2026-12-31, x86_64 Linux (evo, Ryzen AI 9 HX 470), rustc 1.96.0: the faer-088 program reports Ok-but-wrong on 63, 81, 167, 257, 296 and 300 of 300 doubled-eigenvalue pencils at n = 2, 4, 6, 10, 20 and 40. It exits 1 with the same output on published `faer` 0.24.4 and on Codeberg main at `0ecd846dc223752fd41e3ea95253b52532156c01` (archive as a path dependency); all wrong cases returned `Ok`.
- The fix makes the new tests pass in c64 and c32, including the blocked-path cases (`blocking_threshold = 15`, n = 40, seeds that return `NoConvergence` on the parent), and residuals are below `32 n eps` (measured maxima: c64 about 5.3e-15 at n = 40, c32 about 1.9e-6 at n = 40).
- The separate existing bug in the blocked path's AED (it ignores the inner QZ convergence flag, `faer/src/linalg/gevd/qz_cplx/mod.rs:1014`) is not fixed here; the new blocked tests exercise the path after the shift fix.

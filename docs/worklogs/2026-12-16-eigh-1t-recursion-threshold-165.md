# eigh: auto recursion threshold 16 on one thread for native f32/f64 (#165)

## Decisions
- The auto `SelfAdjointEvdParams::recursion_threshold` (128) now stands for 16 at every thread count when
  the real part is native `f32`/`f64` (so also `c32`/`c64`), not only on a team of two or more. Below 16
  the tridiagonal solve is still the QR iteration; from 16 it is the divide-and-conquer, which also uses
  16 as its QR leaf size. A non-native real type keeps 128 without a team, and every value other than the
  auto one is used as given, so `usize::MAX` still forces QR.
- Why now: increment 2 kept 128 at 1T because thr = 16 was -5..+9% against QR there (2026-11-10 record).
  The SIMD secular solver and the vectorised repair (2026-12-03 record) changed that balance, and that
  record deferred the 1T switch to a Zen 5 / MKL comparison. The 2026-12-15 re-measurement in #165
  (`b1c69be4`, i9-13900HX, 1 P-core, no turbo, MKL 2020.0.4 `dsyevd` sequential) is that comparison on an
  AVX2 host: thr = 16 gives colmat/MKL 0.982 / 1.005 / 0.958 / 0.914 at n = 64 / 96 / 128 / 256 against
  1.524 / 1.655 / 1.694 / 1.215 for the 128 default.
- Native only: the solver that makes thr = 16 cheap at 1T is native `f32`/`f64` only. A non-native real
  type still runs the scalar secular solver, for which the old 1T measurement (QR at least as fast) still
  holds.
- Issue #165's plan increments 1 and 3 (merge-phase instrumentation, `dlaed2`-style deflation) are not
  done here: the acceptance row (1T colmat/MKL <= 1.00 at n = 64..128) is already met in the
  re-measurement by this threshold alone, except n = 96 at 1.005.

## Verification conclusions and constraints
- `faer/tests/self_adjoint_evd_team_threshold.rs`: at n = 64 and 128, `Par::Seq` and a team of one
  with the auto value now give the thr = 16 result bit for bit (and not the QR result), with the
  CHKST-style residual bound, for f32/f64/c32/c64. The team cases are unchanged.
- Not measured here: the gated call on Zen 5 (evo) against MKL, 4T/8T after the change (unchanged by
  construction, since the team already used 16), and the `lapack_self_adjoint_evd_*` fixtures beyond what
  the local test run covers. The n = 96 cell at 1.005 is within noise of 1.00 but is not below it.
- No upstream faer revision was measured.

# lahqr: register-held 2/3-entry reflectors (#390)

## Decisions
- Both hotspots named in #390 build a reflector with a tail of one or two entries through the generic
  `make_householder_in_place`: a SIMD dispatch, the three-accumulator `norm_l2` and two `zip!` passes. They now go through
  `make_householder_small`, which does the same arithmetic in registers. That covers each backward `istart2` probe
  (3-entry) and each bulge step (3-entry, 2-entry at the window's end).
- **Bit-identical, not a rounding change.** #390 and #285's record expected a specialised reflector to change rounding,
  because it would have to reproduce `norm_l2`'s architecture-dependent SIMD summation. For a tail of at most two entries
  that summation is not architecture-dependent. Each square lands in its own lane, and every other lane and accumulator
  is zero, so the unscaled accumulator is exactly `x0^2` or `x0^2 + x1^2` on every ISA, with or without FMA. Everything
  after the norm is `make_householder_imp`'s scalar sequence (`hypot`, `head * (1/|head|)`, `recip`, the `tau`
  formula), written with the same trait methods. The fast path is restricted to native `f32`/`f64`. Other types, a sum
  of squares outside `norm_l2`'s unscaled range (or NaN), and a head above the generator's `x / 4` rescaling threshold
  call the generic generator. So no maintainer sign-off on rounding is needed.
- **The `istart2` test keeps faer's reflector-based criterion; it does not switch to LAPACK's.** LAPACK `dlahqr` tests
  `|h(m,m-1)| (|v2| + |v3|) <= ulp |v1| (|h(m-1,m-1)| + |h(m,m)| + |h(m+1,m+1)|)`. faer tests whether the reflected column
  `(h(i,i-1), h(i+1,i-1), 0)` has negligible entries 1 and 2 against `|h(i,i-1)| + |h(i,i+1)| + |h(i+1,i+2)|`. These are
  different predicates and can pick different windows, so the LAPACK test would contradict #390's own
  "bit-identical selection" acceptance. The scalar generator removes the cost, which was the generic dispatch, while
  keeping the selection.
- Not done: the singular 1x1/2x2 deflation handling (under 1%, as #390 says), and `multishift_qr_sweep` /
  `complex_schur.rs`, which keep the generic generator.

## Verification conclusions and constraints
- Bitwise: `small_reflector_is_bit_identical_to_the_generic_generator` compares `beta`, the essential part and `tau`
  against the generic generator for f32 and f64. The inputs are a 2- and 3-entry grid over signed zeros, subnormals,
  `MIN_POSITIVE`, `MAX`, ±inf, NaN and powers of two spanning the whole exponent range, plus 20 000 random log-uniform
  draws. End to end, the full outputs (T, Q, wr, wi) hash identically between main and the branch in 2688 cases:
  n = 2..80, 96, 100, 128, 150, 200; plain, two graded and one tiny-subdiagonal matrix kind; four seeds; both profiles.
  The #285 probe's 28-case hash also matches. That hash also equals the `hash.after` archived with #285.
- Schur residual on the #285 probe (unchanged, since the outputs are bitwise equal): `||H - Q T Q^T||_max` is 7.6e-15,
  9.0e-15, 2.1e-14 and 4.4e-14 at n = 16/32/64/128 (max |H| 2.5-7.0), and `||Q^T Q - I||_max <= 1.1e-14`.
- Timing, branch vs main, medians of three interleaved rounds on one pinned core:
  - n = 16: -20 to -22%
  - n = 32: -16 to -19%
  - n = 64: -11 to -15%
  - n = 96 / 128 (multishift path): within noise
- Per-hotspot split, from a probe-only variant (not committed):
  - The `istart2` probe accounts for 1-6% of main's time on this host.
  - The bulge-chase generator accounts for most of the gain.
  - The probe's share is much smaller than #285's 22-39% time split.
- Gap to OpenBLAS 0.3.26 `dhseqr`, at n <= 64:
  - #285 probe, `None` against JOB='E': main 1.43-1.52x, branch 1.14-1.33x.
  - Second probe, against JOB='S' COMPZ='V'/'N': main 1.20-1.39x, branch 1.04-1.13x in both profiles.
  - On this host main was already below 1.5x except n = 48/64 in the #285 probe. #285's 2.1-2.5x was measured on a
    different CPU (i9-13900HX, powersave, no_turbo) and does not reproduce here. The target is therefore met on this
    host, but the before ratio is not the 2.1-2.5x the issue starts from.
- Limits:
  - Host evo, Ryzen AI 9 HX 470, core 3, governor `performance`, boost on (no root to change it).
  - Other worker slots were building on the same host (load 3-13), so single rounds vary by up to 7%. Medians of three
    rounds are reported, not an acceptance-grid run.
  - No upstream faer revision was measured.
  - The #285 probe's `None` runs colmat with `want_t = true` against OpenBLAS JOB='E', which does less work.
- Probes, raw runs and hashes: `evidence/2026-12-10-lahqr-small-reflectors-390.tar.gz`.

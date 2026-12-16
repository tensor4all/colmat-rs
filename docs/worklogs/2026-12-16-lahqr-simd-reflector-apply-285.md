# lahqr: SIMD reflector apply on unit-stride columns (#285)

## Decisions
- After #308 and #395 the remaining small-n Schur gap (1.12-1.37x OpenBLAS at n <= 64 on
  `b1c69be4`) sits in `lahqr`'s bulge chase. A `sample` profile of `hessenberg_schur_real` at n = 64
  with `Some(q)` (Apple M-series, `Par::Seq`) put 34% in the `Z` update, 31% in the row update
  (strided), 13% in the column update and about 11% in the `istart2` probe. The disassembly showed the
  `Z` and column updates (unit row stride, three or two columns) as scalar loops.
- Those two updates now run lane-wise through pulp for native `f32`/`f64` when the view has unit row
  stride. Each lane evaluates `sum = (x0 + v2*x1) + v3*x2; x0 -= sum*t1; x1 -= sum*t2; x2 -= sum*t3`
  with separate multiplies and adds, no FMA and no reordering, so every entry keeps the scalar loop's
  bits; the tail runs the scalar expression. The strided row update and non-native types keep the
  zipped scalar loop.
- Tried and dropped: deferring every update nothing else in the sweep reads (all of `Z`, the row
  update right of the active window, the column update above it) and applying each line's chain of
  reflectors with the three live entries held in registers. Bit-identical (same output hash) and 16%
  fewer instructions at n = 64 `Some(q)`, but 10-30% more cycles: the per-line chain is latency-bound
  (each reflector depends on the previous one's result), and the streaming update it replaced was not
  memory-bound with the matrix in L1.
- Not changed: the `istart2` criterion and the multishift threshold (#285's earlier measurements show
  multishift is slower below n = 75 and OpenBLAS also runs `dlahqr` there).

## Verification conclusions and constraints
- Bitwise: `simd_reflector_apply_is_bit_identical_to_the_scalar_loop` compares the SIMD path and a
  row-major (scalar-path) view against the scalar expression for lengths 0..19 with signed zeros, a
  subnormal, infinities and NaN, f32 and f64. End to end, a hash of `T`, `Q`, `wr`, `wi` from
  `hessenberg_schur_real` over n = 5..128 (14 sizes, 4 seeds, `Some(q)` and `None`) is identical to
  `main`.
- Local scan only (Apple M-series, shared and loaded host, not pinned; cycles and instructions from
  `/usr/bin/time -l` over a loop of calls, two alternating runs each): n = 64 `Some(q)` 1.93M -> 1.59M
  cycles (-17%), `None` 1.38M -> 1.28M (-7%); n = 32 `Some(q)` -10%, `None` -2%; n = 16 and n = 96
  flat. This is not an x86 measurement and not an acceptance-grid run; the gap against OpenBLAS on
  x86 after the change is unmeasured.
- No upstream faer revision was measured.

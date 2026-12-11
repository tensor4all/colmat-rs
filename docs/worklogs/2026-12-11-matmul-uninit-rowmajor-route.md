# One-column row-major-lhs `matmul_uninit_imp`: the route is what was slower (tenferro-rs#3039)

## Decisions
- No routing change. On the revision this work started from (`17e016a1`) the shape the report names
  already takes `matvec_rowmajor`: colmat-rs#388 (`f876be47`) added the `n == 1` row-major-lhs arm to
  `matmul_uninit_imp`'s gate and shipped in 0.35.0. Measuring the commit before it (`cf4d9752`)
  reproduces the report exactly (2.3-5.6x the `x^T O` form of the same product, different last bits),
  and the same call on `17e016a1` is at parity with it and bit-identical, so the diagnosis holds and
  the cost it describes is gone. Changing routing again would be a change without a measurement.
- What #388 did not carry is a check on the route itself: its test pins bit-identity of `O^T x` against
  `x^T O`, which a future rereoute that lands on any other matvec-shaped kernel would also satisfy.
  This change adds the missing assertion, on the dispatch counters rather than on a time.
- The assertion runs its control (column-major `n == 1`, which must reach the packed product) in the
  same team, so it cannot pass because the probe stopped observing dispatch: it fails on `cf4d9752`
  with `gemm_tiled: 1` on the row-major-lhs call.
- Widening the gate was considered and rejected: reversed and non-unit strides on the rhs, and the
  `m == 1` reversed-rhs case, have no measurement behind them, and the brief for this change is to
  leave every other shape's routing as it is.

## Verification conclusions and constraints
- Host is an i9-13900HX at `powersave` with turbo off, pinned with `taskset`, 1T and 4T, rustc 1.100.0;
  ratios are what carries across hosts, not the absolute times. After the fix the uninit `O^T x` is
  0.96-1.18x of `x^T O` and bit-identical to it at all four shapes, both thread counts; before it, it
  was 2.31-5.63x and differed from it in the last bits at every shape.
- The arm64 table in the report was not re-measured (x86 only here), and the tenferro-rs side (the
  fusion that reaches this entry, and its pin) was not touched.
- Raw numbers, both runs per cell, and the driver: `evidence/2026-12-11-matmul-uninit-rowmajor-route/`.

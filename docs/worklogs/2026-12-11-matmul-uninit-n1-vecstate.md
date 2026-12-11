# One-column `matmul_uninit_imp`: clear the upper vector state and route `n == 1` to the matvec path (tensor4all/tenferro-rs#3042)

## Decisions
- Bump `t4a-private-gemm-x86` from `0.1.30` to `=0.1.31`. 0.1.31 clears the upper vector state
  (`vzeroupper`) at every Rust-to-assembly call boundary (t4a-private-gemm-x86#32), so a packed
  product can no longer leave `XSTATE_BV` dirty for the SSE2 code that follows it. The exact pin
  keeps a later patch release from silently changing the kernels under a benchmark.
- Route column-major `n == 1` to the same `matvec_*` path as `m == 1`, reversing the exception
  tensor4all/faer#200 made for it. The one-column shape now stays off the assembly boundary, is
  bit-identical to the `x^T O` form of the same product, and does not depend on the next kernel
  release remembering to clear the state. The 0.1.31 pin alone also clears it; this is defence in
  depth, not the only fix.
- Add `one_column_matvec_uninit_takes_the_matvec_route`: a 64x64 control that must reach the packed
  kernel, then column-major `O y` and row-major-lhs `O^T x` at `[47, 8] x [8, 1]`, both of which must
  not. Extend `test_matmul_with_conj_uninit_thin_matches_replace_bits` with the `(47, 8, 1)` shape
  for `f64` and `c64`, so the route also has to produce the replace entry's bits. The dispatch test
  fails on `origin/main` with `gemm_below_floor: 1` for `O y`; the bit test fails there for `c64`
  (`47x8x1 c64 (1, 0) re`, one ULP). Both pass after the change.
- No threshold changes and no other routing changes. The gate is above the `Par` match, so the team
  test also pins the sequential call.

## Verification conclusions and constraints
- Host is a Zen 5 Ryzen AI 9 HX 470, `performance` governor, `amd-pstate-epp`, 622 MHz-3.35 GHz,
  boost **active and not writable by uid 1000** (no sudo); the run is a spot check, not a quiet
  measurement host. `taskset`, 1T/4T/8T, `[47, 8] x [8, 1]`, team entered once outside the timed
  region. `O y` before: `XSTATE_BV upper 0x44`, following SSE2 loop 5.51 / 6.50 / 6.49 ms; after:
  `0x00`, 1.81 / 1.15 / 1.15 ms (same as after an explicit `vzeroupper`). `O^T x` and `x^T O` were
  clean before and after, so the dirty state came only from column-major `O y`.
- The `colmat` package builds and its library suite passes (1098 passed, 207 ignored). The
  remaining `rustfmt` diffs under `-p colmat` are pre-existing and outside this diff.
- The product cost of the route change was checked separately at four shapes on the same host: at 4T
  it is within run-to-run noise; at 1T the smaller shapes were 0-13 % slower and the 3000x6000 cell
  was memory-bound with a large spread. The pin is what clears the state for shapes that still take
  the packed product; the route change buys bit-identity and keeps the one-column shape off the
  assembly boundary.
- Not measured: arm64, 12T, tenferro-rs itself, and its pin. Raw numbers and the driver:
  `evidence/2026-12-11-matmul-uninit-n1-vecstate/`.

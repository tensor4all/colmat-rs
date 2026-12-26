# Split-complex GEMM without FCMA (#260)

## Scope and choice

The selected alternative to a new architecture-specific complex microkernel is
four existing real GEMMs: `Ar Br - Ai Bi` and `Ar Bi + Ai Br`, with conjugation
signs applied to the imaginary terms. Dispatch selects native c32/c64 only on
std AArch64 with NEON and without FCMA. FCMA and other architecture routes stay
unchanged. The small-product nano route is bypassed only for this selection.
Sequential matmul and each team output tile share the same sequential dispatcher;
thread ownership and the team grid do not change.

Two 32-by-32 real stack tiles hold the intermediate results. Component views use
the existing interleaved inputs with doubled strides; no new heap buffers or
pool are introduced. Real GEMM retains its own packing. The tile size bounds
stack use; it is not a measured optimum. No new public API or dependency.
The implementation and fixed-input scalar-oracle tests are original, not ports.

## Verification and limits

On x86_64 Linux, `cargo test -p colmat --lib` passed (1125 passed, 207 ignored)
before the overflow-behavior test was added. The final focused run,
`cargo test -p colmat --lib split_complex`, passed all four tests, including the
dispatch predicate and direct c32/c64 split-kernel tests. Cases
cover conjugation, nontrivial complex coefficients, poisoned overwrite outputs,
zero destination coefficients, rectangular tile edges, reversed rows, padded
output, singleton strides, empty outputs and zero depth.
`cargo clippy --workspace --all-targets -- -D warnings` and
`cargo check -p colmat --no-default-features` passed on the pinned Rust 1.96.0.

`cargo fmt --all -- --check` fails on existing formatting differences, reproduced
on the unchanged base as well; unrelated formatting changes were not retained.
Native AArch64/NEON execution and allocation instrumentation were not verified.
Performance is **not measured**; no speedup or adoption claim is made.

## Accepted overflow behavior

Review identified that separate real partial products can overflow before
cancellation. The decision is to retain NaN rather than introduce clamping or
scaling to preserve the scalar path's zero: neither result is guaranteed in
this overflow regime. For `m=n=33`, `k=8`, `H=0.3*f64::MAX`, take
`A[i,p]=H+i*(-1)^p*H` and `B[p,j]=1+i*(-1)^p`. The regression test asserts NaN
for this construction; accuracy comparisons use normal-range inputs only.

review: gpt-6.1-sol approve (accepted overflow contract; no remaining findings).

## Follow-up verification (2026-12-27, x86_64 and QEMU aarch64)

The implementation above was merged in #412. This follow-up adds the routed-entry
and transposed-strided test coverage and records a cross-architecture run. The
aarch64 runs used `qemu-aarch64-static` 8.2.2 with a Rust 1.96.0 cross-build;
the timings are emulated, not a Cortex-A76 hardware measurement.

- Dispatch on this worker host (x86_64, AVX-512): `split_complex` is disabled and
  `matmul` uses `private_gemm_x86`.
- Under QEMU `-cpu cortex-a76` (`neon=true`, `fcma=false`): `split_complex` is
  selected. Under `-cpu max` (`neon=true`, `fcma=true`): the route falls through
  to `t4a-gemm`'s `neonfcma` packed complex GEMM.
- `cargo test -p colmat --lib split_complex` (native x86_64): 8 passed. The same
  test binary under both QEMU CPU models: 8 passed each, including
  `dispatch_matches_runtime_features` and `routed_c32/c64_matches_fixed_scalar_products`.
  The added transposed-strided case covers padded row-major `m x k` and `k x n`
  operands with a padded row-major destination, for the direct kernels and the
  routed entry.
- Emulated c64 timings (`Par::Seq`, 1 thread, `Accum::Replace`, three runs,
  median; routed = `colmat::matmul`, before = `gemm::gemm`, which is `scalar_cplx`
  on `cortex-a76`):
  - n = 64: 5.32 ms/call routed vs 22.84 ms/call before (22.84 / 5.32 = 4.29x)
  - n = 192: 139.3 ms/call routed vs 609.4 ms/call before (609.4 / 139.3 = 4.37x)
  - on `-cpu max` (FCMA) routed and before both take `neonfcma` (1.00x).
- Correctness against the scalar oracle on the fixed shapes, including the
  transposed-strided operand case (largest deviation: 11x7x13): exact
  evaluation gives <= 7.2e-7 for c32 (f32 components) and <= 1.4e-15 for c64
  (f64 components), inside the 2.0e-5 and 1.0e-12 test tolerances.

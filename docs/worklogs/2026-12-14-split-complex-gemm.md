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

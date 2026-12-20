# Mixed-domain `c64 × f64 → c64` with conjugation (colmat-rs#416)

No upstream revision was measured. This is a correctness/API follow-up to
`docs/worklogs/2026-11-26-mixed-precision-gemm.md`; no performance claim is made.

## Decisions

- **One entry point, generic over the destination.** The maintainer decisions in
  colmat-rs#416 comments settle the two open signature questions: keep one
  `mixed_matmul`, generic over the destination type, and use `c64` for `alpha` on the
  complex case as in `matmul`. The real first slice keeps `Dst = Acc = f64` and a
  `f64` `alpha`; the new triple is `Dst = Acc = c64` with `alpha: c64`.
- **Supported triples stay sealed.** `MixedGemmDestination<LhsT, RhsT>` is a public
  colmat trait sealed in a private module. Its `f64` implementation delegates to
  `t4a-gemm`'s `MixedRealGemmToF64` bound, so the two real pairs (`f32 × f32 → f64`
  and `f32 × f64 → f64`) are unchanged and generic callers bounded by the old trait
  still work. Its `c64` implementations are exactly `(c64, f64)` and
  `(ComplexConj<f64>, f64)`: the complex operand goes through `Conjugate<Canonical =
  c64>` and the real operand is never conjugated. `f64 × c64 → c64`, `c32` pairs,
  complex-to-real destinations and mixed destinations fail at compile time.
- **Conversion and arithmetic stay in `t4a-gemm`.** The dependency moves to
  `t4a-gemm` tag `v0.22.0` (commit
  `6ce0eafc300746cdc75ce7e5da167605715491fd`, t4a-gemm#39), whose `gemm_mixed_c64`
  promotes the real operand to `c64` while packing, uses complex arithmetic and
  `c64` partial sums across depth blocks, and reuses the existing `c64` scalar
  microkernel. That tag is not yet on crates.io, so the manifest pins the exact Git
  revision; it must be replaced by the published 0.22 release before colmat is
  published.
- **Conjugation and complex `alpha` in the colmat epilogue.** `gemm_mixed_c64`
  exposes only real scales (`old_scale: f64`, `product_scale: f64`) and no
  conjugation flag. Colmat therefore calls it per bounded `16 × 16` output tile on a
  stack product buffer with identity scales, then applies the `c64` `alpha` and, for
  a conjugated complex operand, conjugates the product once in the epilogue before
  writing or accumulating into `dst`. `K` is not split by this tiling, so products
  and partial sums remain in `c64`; `alpha` is applied once per output element; no
  whole-matrix conversion is made; one packing buffer serves every tile of the call
  (thread-local under `std`, one `MemBuffer` per call without `std`). `Par::Seq` runs
  one sequential tile loop; `Par::Team` partitions only disjoint output tiles through
  the same `tile_split`/`run_tiles` policy as the real mixed path and never splits
  `K`.
- **Rejected: the two homogeneous real GEMMs.** The maintainer confirmed in #416
  that the stride-2 real-GEMM alternative is not a substitute for the typed route.
  Also rejected: a whole-matrix `f64 → c64` conversion, a new per-pair microkernel,
  the mirror pair `f64 × c64 → c64` (out of scope), and extending the public trait
  outside colmat (the trait stays sealed).

## Verification conclusions and constraints

- Host: Apple Silicon macOS (aarch64), Rust 1.96.0 toolchain for the library
  tests, `--profile ci`. The mixed-product integration suites pass (6 new c64 tests
  plus 9 existing real-pair controls), the `mixed_matmul` doctests pass (5,
  including three `compile_fail` cases), `colmat-traits` passes (9 tests), and the
  no-default-features `std` build and the `--no-default-features` library check pass. The full library suite at the branch head
  gives 1134 passed, 207 ignored, 1 failed: `llt_team_matches_sequential_bits`
  fails identically on `main` at `b3e25ced` on the same host (n = 257 f64
  row_major = false width = 2), so it is a pre-existing aarch64-host failure
  unrelated to this change. Clippy on this aarch64 host reports only the
  pre-existing target-specific warnings; no warning points at the new code.
- `faer/tests/mixed_matmul_c64.rs` checks both real and imaginary parts against an
  independent `fx128` oracle for both conjugation states, `Accum::Replace` and
  `Accum::Add`, zero/unit/non-unit complex `alpha`, empty and zero-depth shapes,
  `K = 1031`, block-boundary shapes, column-major/row-major/reversed layouts, and
  `Par::Seq` plus a 4-member team. Shape panics and strided destination guards are
  checked on a conjugated view; the oracle tests cover both ordinary and conjugated
  views. The team test also asserts that at least one output tile was dispatched.
- No benchmark or performance claim. The `16 × 16` tile epilogue is bounded by
  correctness and no-allocation requirements, not tuned; its extra per-tile driver
  overhead against a single full call is unmeasured. x86_64, Apple SME, wasm and
  other SIMD routes were not timed; a feature build is not evidence that every route
  ran. The `v0.22.0` Git pin must be replaced with the published release before
  colmat is published.

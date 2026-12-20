# Mixed-precision GEMM: real first slice and `c64 × f64 → c64` follow-up

Status: implemented for [colmat-rs#293](https://github.com/tensor4all/colmat-rs/issues/293) (real
first slice) and [colmat-rs#416](https://github.com/tensor4all/colmat-rs/issues/416) (CCR follow-up).

## Goal and non-goals

`mixed_matmul` provides these operations:

```text
f32 × f32 → f64, computation and accumulation in f64
f32 × f64 → f64, computation and accumulation in f64
c64 × f64 → c64, computation and accumulation in c64 (complex operand may be conjugated)
```

The existing homogeneous `matmul` signature and behavior are unchanged. There is no `f32`
destination, no `c32`/mixed-domain `f32` destination, no separately exposed accumulator type, no
numeric `beta`, no whole-matrix conversion allocation, no new microkernel, and no performance claim.
tcontract planning and its double-double representation are outside this change. The mirror pair
`f64 × c64 → c64` is also outside it.

## Public API

The implemented signature is generic over the destination type (maintainer decision on #416):

```rust
pub fn mixed_matmul<
    DstT: MixedGemmDestination<LhsT, RhsT>,
    LhsT: 'static + Copy + Send + Sync,
    RhsT: 'static + Copy + Send + Sync,
    M: Shape,
    N: Shape,
    K: Shape,
>(
    dst: impl AsMatMut<T = DstT, Rows = M, Cols = N>,
    accum: Accum,
    lhs: impl AsMatRef<T = LhsT, Rows = M, Cols = K>,
    rhs: impl AsMatRef<T = RhsT, Rows = K, Cols = N>,
    alpha: DstT,
    par: Par,
);
```

`MixedGemmDestination<LhsT, RhsT>` is a public sealed colmat trait. Its real `f64` implementation
delegates to `MixedRealGemmToF64`, the public sealed marker trait owned by `t4a-gemm` and re-exported
by colmat. Its `c64` implementations cover `(c64, f64)` and `(ComplexConj<f64>, f64)`;
`Conjugate::Conj` produces the latter view. Downstream users cannot implement it for another pair.
`alpha` has the destination type, so it is `f64` for the real pairs and `c64` for the complex pair
(`c64` was the maintainer decision on #416, matching `matmul`).

| `Lhs` | `Rhs` | `Dst` | `Acc` | Packed/compute type | Status |
| --- | --- | --- | --- | --- | --- |
| `f32` | `f32` | `f64` | `f64` | `f64` | Supported |
| `f32` | `f64` | `f64` | `f64` | `f64` | Supported |
| `f64` | `f32` | `f64` | `f64` | — | Compile-time rejection |
| `c64` | `f64` | `c64` | `c64` | `c64` | Supported |
| `ComplexConj<f64>` | `f64` | `c64` | `c64` | `c64` | Supported (conjugated complex operand) |
| `f64` | `c64` | `c64` | `c64` | — | Compile-time rejection (mirror pair) |
| any other pair | — | — | — | — | Compile-time rejection |

Support is an explicit list, not inferred from matrix-product commutativity.

## Numerical contract

For each output element:

1. Convert each source value while packing it. `f32 → f64` is exact, and `f64 → c64` packs each
   real value as `(x, 0)`, also exact. “Once” means once per packed-panel instance, not a stronger
   whole-call count independent of blocking and reuse.
2. Compute every product in the destination type (`f64` for the real pairs, `c64` for the complex
   pair) after promotion. An `f32` product followed by widening is a different operation and is
   forbidden.
3. Hold partial sums in the destination type, including across `K` blocks. Fused multiply-add
   contraction and route-dependent summation order are allowed.
4. Apply `alpha` in the destination type (`f64` or `c64`) to the completed product contribution,
   once per output rather than once per depth block.
5. `Accum::Replace` computes `C = alpha * conj?(A) * B` and does not read the old destination.
   `Accum::Add` computes `C = C + alpha * conj?(A) * B` and reads and adds old `C` exactly once.
6. Store directly into the destination type. There is no narrowing store.

Empty `M` or `N` returns without output access. `K = 0` writes zero for Replace and leaves the
output unchanged for Add. `alpha = 0` consequently writes zero for Replace and preserves old output
for Add, subject to the ordinary floating-point behavior of the implementation.

**The result is not block-size independent.** Changing `K` blocking, the execution route, or the
thread count can change summation order. Bitwise equality across those choices is not promised.
Correctness is judged against a naive reference with a scale-aware tolerance at the low level and an
independent `fx128` reference at the public colmat API. Exact tests separately reject an early
`f32` product and cover the minimum positive `f32` subnormal, `f32::MIN_POSITIVE`, and `f32::MAX`
products, all finite and nonzero in `f64`; the c64 follow-up checks real and imaginary parts against
the `fx128` oracle with non-dyadic values.

Bitwise repeatability follows the repository's existing contract: same machine and build at a fixed
thread count only. Tests must not assert bitwise sequential-versus-team equality.

## Route ownership

`t4a-gemm` owns source-to-packed conversion, blocked execution, runtime kernel selection, and packed
scratch. A typed `PackOperand<T>` abstraction gives homogeneous sources their original packer and
`f32 → f64` / `f64 → c64` sources exact converting packers. Any operand whose source type differs
from the kernel's compute type is forced through packing; a raw source pointer reaches a
microkernel only when its type is already the compute type.

The mixed facade calls the blocked driver directly. Homogeneous nano-GEMM, GEMV, rank-update,
horizontal, and native-x86 routes are deliberately not entered. Existing `f64` and `c64`
microkernels are reused; there is no kernel specialized for either input pair. Runtime SIMD
selection has a scalar fallback, and mixed dispatch does not transpose `f32 × f64` into unsupported
`f64 × f32`.

`gemm_mixed_c64` in `t4a-gemm` tag `v0.22.0` (commit
`6ce0eafc300746cdc75ce7e5da167605715491fd`) exposes only real scales and no conjugation flag. Colmat
therefore calls it per bounded `16 × 16` output tile with identity scales into a stack buffer and
applies the `c64` `alpha` and the conjugation of the complex operand once per output element in its
epilogue. The depth `K` is not split by this tiling; products and partial sums remain in `c64`, and
no whole-matrix conversion is made. One packing buffer is reused across all tiles of the call. This
is why the conjugation and imaginary-part tests live in the colmat public-API suite.

Colmat owns the public API, shape validation, `Accum` mapping, and `Par` policy. It maps the public
operation to the low-level `dst := old_dst_alpha * dst + product_alpha * lhs * rhs` convention with
`old_dst_alpha = 1` for Add and `0` for Replace, and `product_alpha = alpha`.

`Par::Seq` makes one mixed call with `Parallelism::None` for the real pairs and one sequential
tiled call for the c64 pair. `Par::Team` uses the existing cost model and disjoint output tiles,
making one sequential mixed call per tile on the team's members. `K` is never split, so there are
no partial-result buffers or reductions. A team may choose a narrower width or the sequential route
without changing the numerical contract.

## Scratch and allocation

Packed buffers are `f64` for the real pairs and `c64` for the complex pair, regardless of source
storage type. `t4a-gemm`'s `gemm_mixed_scratch` / `gemm_mixed_c64_scratch` return an upper bound for
the selected shape and all supported kernels, and the `*_with_stack` entries take caller-owned
storage for `Parallelism::None`. A short stack panics before destination mutation. With Rayon,
scratch remains owned by each worker's reusable thread-local buffers and the scratch query is
empty.

The first colmat API does not expose a scratch parameter. For the c64 pair the `16 × 16` product
tile lives on the stack and one packing buffer serves every tile of the call, reusing the calling
thread's buffer under `std` and allocating one per call without `std`; with `std` a warm steady
state allocates nothing. The real pair's sequential and team-worker calls use the same reusable
per-thread packing storage as `t4a-gemm`. No caller-created whole-matrix conversion matrices are
permitted.

## Rejection and failure atomicity

There are two rejection levels:

- **Type level:** an unsupported triple cannot satisfy `MixedGemmDestination<Lhs, Rhs>`, so the
  public call fails during type checking. Intentional `compile_fail` examples cover `f64 × f32 → f64`,
  `c64 × f64 → f64` and the mirror pair `f64 × c64 → c64`.
- **Dynamic dispatch:** the crate-private dispatchers in `t4a-gemm` check the pair before shape
  handling, stride normalization, packing, or output access and return `UnsupportedMixedGemm`.
  Low-level unit tests invoke them with `f64 × f32` and `f64 × c64` and prove the destination is
  bitwise unchanged. Supported triples always have a correct scalar fallback, so they have no
  representable unsupported-runtime error.

Colmat shape preconditions run before multiplication begins; a shape-panic test proves sentinel
output is unchanged. The low-level short-stack test likewise proves output atomicity.

## Verification plan

The low-level `t4a-gemm` tests cover the real pairs and `c64 × f64 → c64`, exact promotion,
`Replace`/`Add` roles, empty and zero-depth inputs, non-unit scalars, vector and irregular shapes,
`K = 1031` across the 512-depth small-shape block, row/column-major, padded and reversed views,
destination guards, Rayon, caller-stack equality and allocation, short-stack atomicity, dynamic
rejection, and exact extreme values. Existing homogeneous and caller-stack tests are regression
controls.

Colmat's downstream integration tests use an independent `fx128` oracle. They cover all three
triples, both conjugation states of the complex operand, `Replace`/`Add`, zero/unit/non-unit `alpha`
(`c64` on the complex pair), empty/zero-depth shapes, exact early-product discriminators, blocked
`K`, supported layouts and guards, `Par::Seq`, a fixed team with a dispatch-count check, shape-
failure atomicity, and exact extreme values. Public doctests execute supported examples, and
`compile_fail` examples cover unsupported pairs. The homogeneous matmul suite remains a control. No
benchmark is required because no performance claim is made.

## Integration ordering and limitations

Develop and validate the repositories together; the `t4a-gemm` change (#39) and its `v0.22.0` tag
landed first. The `t4a-gemm` dependency is pinned to that tag's exact Git revision because the tag
carries `gemm_mixed_c64` but is not yet on crates.io. Replace it with the published 0.22 release
before colmat is published, and before merge if the release is available by then; rerun colmat's
focused checks after changing the pin. Do not publish a crate without the maintainer's per-release
approval.

Remaining limitations are the three supported triples, no `c32` pair, no
`Dst ≠ Acc`, no `f32` destination, no mirror `f64 × c64 → c64`, no public colmat scratch parameter,
and no performance claim. Apple SME/AMX, wasm, and non-x86 execution require their own validation;
a feature build alone is not evidence that every SIMD route was exercised.

# In-place self-adjoint EVD (colmat-rs#344)

Status: **implemented** in `self_adjoint_evd_in_place`, PR #346. Scope is the
contract decided in
[#344](https://github.com/tensor4all/colmat-rs/issues/344): f64 and c64, both
sides, always computing eigenvectors.

## Reproduction

Host: AMD Ryzen 9 PRO 8945HS (Zen 4), one thread, release build.  The matrix is
the same SPD matrix used by the facade benchmark (`B^T B + n I`, lower triangle,
f64), n=64/128/256.  `Par::Seq`; scratch preallocated outside the timed region;
median of seven batched samples.

The timings below are a **fork-local API probe**: the in-place API does not
exist upstream yet, and no upstream colmat revision was measured in this
experiment.  The comparison is between:

* **old facade pattern**: copy the selected triangle to a scratch, call
  `self_adjoint_evd` with a separate output, copy the output back to `a`;
* **new entry point**: `self_adjoint_evd_in_place(a, Side::Lower, s, ...)`.

| n | old pattern ms | in-place ms |
|---:|---:|---:|
| 64 | 0.170 | 0.169 |
| 128 | 0.822 | 0.810 |
| 256 | 4.067 | 4.052 |

The in-place API removes the caller-side triangle copy.  At n=64 that copy is
small in cache, so the difference is small; the larger facade number reported
elsewhere (kernel 0.181, facade 0.216, scipy-openblas 0.193 ms at n=64) includes
allocation and workspace in addition to the copy.  This experiment does not
claim the facade overhead is solved; it removes one caller-side copy and makes
the LAPACK contract explicit.

## API and workspace tradeoff

```rust
pub fn self_adjoint_evd_in_place<T: ComplexField>(
    a: MatMut<'_, T>,
    side: Side,
    s: DiagMut<'_, T>,
    par: Par,
    stack: &mut MemStack,
    params: Spec<SelfAdjointEvdParams, T>,
) -> Result<(), EvdError>
```

plus `self_adjoint_evd_in_place_scratch`.

The implementation keeps the internal n x n output scratch (`u`), and for
`Side::Upper` a second n x n lower-triangle copy (`h`) because the upper values
must be conjugated.  This is deliberate:

* The failure contract is "a is unchanged on `NoConvergence`", including
  non-finite input.  Writing into `a` and documenting a partial result would
  make the contract weaker and harder for a LAPACK facade to propagate.
* Reusing `a`'s storage for `trid` would save another copy, but the copy is
  O(n^2) against an O(n^3) decomposition, and reusing the input buffer while
  keeping the unchanged-on-failure guarantee needs a second output buffer or a
  transactional writeback.  That is not worth the extra API surface in v1.

The non-finite pre-scan is intentionally kept: it gives an O(n^2) early exit
without entering the solver, and it is covered by a test that checks the input
bytes are unchanged.

The output scratch `u` is zero-initialized with `temp_mat_zeroed` before it is
handed to `self_adjoint_evd`, because that solver begins with `u.fill(zero())`
and would otherwise form references to uninitialized elements.  The O(n^2)
zeroing is against an O(n^3) solve.

The four supported scalars (f32/f64/c32/c64) are `Copy` and have no drop glue.
For completeness, `core::mem::needs_drop::<T>()` selects a `temp_mat_uninit`
owner (initialized with NaNs, dropped at the end of the branch) for a
resource-owning scalar; no supported scalar exercises that branch in the test
suite.

## Tests

`faer/tests/self_adjoint_evd_in_place.rs`:

- f64 and c64, `Side::Lower` and `Side::Upper`;
- the lower side reproduces `self_adjoint_evd` bit for bit, including the
  eigenvalues;
- the upper side fills the lower triangle with NaN and checks the residual and
  unitarity, so the complex conjugation in the upper branch is exercised with
  c64;
- a non-finite input returns `NoConvergence` and leaves `a` bit-for-bit
  unchanged.

The five new tests pass: f64 and c64, both sides, the lower-side bit-for-bit
comparison, the upper-side residual and unitarity checks (including the complex
conjugation), and the unchanged-on-failure path.  The existing row-major `u`
test and the 220 library EVD tests also pass.

## Scope and remaining work

The f64/c64 scope follows the #344 decision.  f32 and c32 use the same generic
code, but they are not part of the contract test matrix in this change; the
existing `self_adjoint_evd` tests cover those scalar types on the lower path.
The facade integration (and its n=64/128/256 remeasurement) is blocked on the PR
merging and a colmat release.  The n=256 facade wrapper cost reported in #287
is a separate component and is not claimed to be fixed by this API.

PR: https://github.com/tensor4all/colmat-rs/pull/346

# faer-054: `LdltInfo::dynamic_regularization_count` misses sign-corrected pivots

**What happens:** In the LDL^T factorization with dynamic regularization, only the `sign == 1 && small_or_negative` branch increments `count`. The two other branches that replace the pivot — `sign == -1 && minus_small_or_positive`, and the unsigned `small_or_negative && minus_small_or_positive` — overwrite `D` without counting it. The factor is correct, but the count is lower than the number of pivots that were actually corrected, so a caller reading the public `LdltInfo::dynamic_regularization_count` misses regularization that happened. Both leaves are affected: `simd_cholesky_row_batch` and `cholesky_fallback`.
**Which input:** `A = diag(0.25, -0.25, 2.0, ..., 2.0)`, `dynamic_regularization_delta = 1`, `dynamic_regularization_epsilon = 1`, `Par::Seq`, at `n = 3` (column major, and through a transposed view for the scalar leaf) and `n = 100` (blocked recursion); with `dynamic_regularization_signs = [1, -1, 1, ...]` and with no signs.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-21.

## Reproduce

```sh
cargo run
```

The two corrected pivots are 0 and 1; the rest are already above `epsilon`. In every case the program prints the `LdltInfo` and the diagonal of the factor, and exits with status 1 when the count or the factor is wrong.

| case | expected | `faer` 0.24.4 (aarch64 macOS) |
|---|---|---|
| `n = 3`, signs `[1, -1, 1]`, column major | count 2, `diag(D) = [1, -1, 2]` | count **1**, `diag(D) = [1, -1, 2]` |
| `n = 3`, signs `[1, -1, 1]`, transposed view (fallback leaf) | count 2, `diag(D) = [1, -1, 2]` | count **1**, `diag(D) = [1, -1, 2]` |
| `n = 3`, no signs, column major | count 2, `diag(D) = [1, -1, 2]` | count **0**, `diag(D) = [1, -1, 2]` |
| `n = 100`, signs `[1, -1, 1, ...]`, column major (blocked) | count 2, `diag(D) = [1, -1, 2, 2, ..., 2]` | count **1**, `diag(D) = [1, -1, 2, 2, ..., 2]` |

The first and last rows take the column-major SIMD leaf on this host (and the blocked recursion for `n = 100`); the second row forces the scalar fallback through a non-column-major view. The count is wrong in both leaves, while the factor values are right in all four rows.

## Cause

The regularization block is the same in both leaves. In `simd_cholesky_row_batch`, `src/linalg/cholesky/ldlt/factor.rs:130-143` in 0.24.4:

```rust
if sign == 1 && small_or_negative {
    diag = delta.copy();
    count += 1;
} else if sign == -1i8 && minus_small_or_positive {
    diag = -&delta;
} else {
    if small_or_negative && minus_small_or_positive {
        if diag < zero() {
            diag = -&delta;
        } else {
            diag = delta.copy();
        }
    }
}
```

`cholesky_fallback`, `:332-345`, has the same three branches and the same missing increments. `count` is returned as `LdltInfo::dynamic_regularization_count` (`:754-756`).

## How the fork fixed it

`simd_cholesky_row_batch` and `cholesky_fallback` now increment `count` at both replacement sites (`faer/src/linalg/cholesky/ldlt/factor.rs`, commit `5ec74509`, tensor4all/colmat-rs#422 for #421), as upstream faer PR #344 does. The factor values are unchanged. The integration test `faer/tests/ldlt_dynamic_regularization_count.rs` covers the signed and unsigned cases on the SIMD leaf. The fallback leaf is covered by the in-module test `test_ldlt_regularization_count` in `faer/src/linalg/cholesky/ldlt/factor.rs`, which calls `cholesky_fallback` directly.

## Affected versions

Confirmed by running this program: `faer` 0.24.4 from crates.io.
Not fixed upstream: at upstream `main` `0ecd846` (2026-10-22) `faer/src/linalg/cholesky/ldlt/factor.rs` is byte-identical to the 0.24.4 release (checked by diffing the two files), so this program run as a path dependency on that checkout exits 1 with the same four rows (run on 2026-12-21 against the `0ecd846` archive). Upstream PR #344 (matteosantama, 2026-12-15) adds the two increments, but it is not in any release as of 0.24.4.

## References

* Fork issue: tensor4all/colmat-rs#421, where the undercount was found while reviewing the LLT regularization fix for tensor4all/colmat-rs#332.
* Fork fix: tensor4all/colmat-rs#422 (merge commit `5ec74509`).
* Upstream fix (not merged): <https://codeberg.org/sarah-quinones/faer/pulls/344>.

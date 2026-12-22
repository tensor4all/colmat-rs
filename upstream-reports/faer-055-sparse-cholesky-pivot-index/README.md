# faer-055: sparse Cholesky reports the pivot index with a different base on its two backends

**What happens:** the sparse numeric Cholesky reports the failing pivot of `LltError::NonPositivePivot { index }` / `LdltError::ZeroPivot { index }` one-based on the simplicial backend and zero-based on the supernodal backend. The error does not say which backend ran, so a caller that uses `index` can act on the wrong column.
**Which input:** `A = [[1, 1, 0], [1, 1, 0], [0, 0, 1]]` (upper triangle stored), identity ordering, `f64`, `factorize_numeric_llt` and `factorize_numeric_ldlt`, with `SupernodalThreshold::FORCE_SIMPLICIAL` and `FORCE_SUPERNODAL`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-22.

## Reproduce

```sh
cargo run
```

The second pivot of `A` is exactly zero, so its zero-based index is 1. The program forces each backend in turn, runs both factorizations, prints the reported indices next to the expected ones, and exits with status 1 when any of them is not 1.

| backend | factorization | expected | `faer` 0.24.4 |
|---|---|---|---|
| simplicial | LDL^T | `ZeroPivot` index 1 | `ZeroPivot` index **2** |
| simplicial | LLT | `NonPositivePivot` index 1 | `NonPositivePivot` index **2** |
| supernodal | LDL^T | `ZeroPivot` index 1 | `ZeroPivot` index 1 |
| supernodal | LLT | `NonPositivePivot` index 1 | `NonPositivePivot` index 1 |

The expected value is also what the dense `cholesky_in_place` of the same release reports for this matrix, for both LLT and LDL^T.

## Cause

Line numbers are those of 0.24.4.

- **Simplicial.** Both numeric routines return `index: *k + 1` for the zero-based column `k`: `factorize_simplicial_numeric_with_row_idx` at `src/sparse/linalg/cholesky.rs:870` (LLT) and `:878` (LDL^T), and `factorize_simplicial_numeric_cholesky` at `:1003` and `:1011`. The LDL^T wrappers pass the value on to `ZeroPivot` unchanged (`:1125`, `:1166`).
- **Supernodal.** The dense kernel returns a zero-based column (`return Err(j)`, `src/linalg/cholesky/ldlt/factor.rs:350` and `:358`), and the supernodal loops add the supernode's first column, `index + s_start` (`src/sparse/linalg/cholesky.rs:3257`, `:3418`).

## How the fork fixed it

The four simplicial sites return `index: *k` (`faer/src/sparse/linalg/cholesky.rs`, tensor4all/colmat-rs#452). The LDL^T wrappers then pass a zero-based index through, and the supernodal path is unchanged. The integration test `faer/tests/sparse_cholesky_pivot_index.rs` runs LLT and LDL^T with each backend forced and requires index 1 in all four cases.

## Affected versions

Confirmed by running this program: `faer` 0.24.4 from crates.io.
Not fixed upstream: at upstream `main` `0ecd846` (2026-10-22) `faer/src/sparse/linalg/cholesky.rs` is byte-identical to the 0.24.4 release (checked by diffing the two files), and this program run as a path dependency on that checkout exits 1 with the same four rows (run on 2026-12-22 on x86_64 Linux).

## References

* Upstream report: <https://codeberg.org/sarah-quinones/faer/issues/346>.
* Fork issue and fix: tensor4all/colmat-rs#452.

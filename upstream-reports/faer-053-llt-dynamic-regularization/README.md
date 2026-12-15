# faer-053: LLT dynamic regularization counts a regularized pivot but leaves it out of the factor

**What happens:** `cholesky_in_place` with a nonzero `LltRegularization` replaces a small or negative pivot by `delta` in its temporary `D`, counts it, and then scales the whole column of `A`, the diagonal entry included, by `1 / sqrt(delta)`. The raw pivot is still in `A[j, j]`, so the factor keeps it: a zero pivot stays `0` and a positive one becomes `d / sqrt(delta)`. Below the recursion threshold the result is a factor with `L L^H = A` instead of `A + E`; above it the panel solve divides by the zero diagonal, producing non-finite entries and an error that returns no regularization count.
**Which input:** `A = ones(n, n)` (positive semidefinite of rank one), `dynamic_regularization_delta = 1e-2`, `dynamic_regularization_epsilon = 1e-8`, `Par::Seq`, for `n = 3`, `40` and `100`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-14.

## Reproduce

```sh
cargo run
```

The program factors the same matrix at the three sizes, prints the expected and the actual `LltInfo`, the diagonal of `L`, the number of non-finite entries, and `max |L L^H - (A + E)|` with `E = diag(0, delta, ..., delta)`. It exits with status 1 when any of them is wrong.

| `n` | expected | `faer` 0.24.4 (aarch64) |
|---|---|---|
| 3 | `Ok`, count 2, `diag(L) = [1, 0.1, 0.1]`, error `<= 1e-12` | `Ok`, count 2, `diag(L) = [1, 0, 0]`, error `1.0e-2` |
| 40 | `Ok`, count 39, `diag(L) = [1, 0.1, ..., 0.1]`, error `<= 1e-12` | `Ok`, count 39, `diag(L) = [1, 0, ..., 0]`, error `1.0e-2` |
| 100 | `Ok`, count 99, `diag(L) = [1, 0.1, ..., 0.1]`, error `<= 1e-12` | `Err(NonPositivePivot { index: 64 })`, 2934 non-finite entries from `(64, 1)`, error `inf` |

Only the two successful factorizations return counts: 2 for `n = 3` and 39 for `n = 40`, both as expected despite the wrong factor. For the blocked `n = 100` case, 99 is the expected count; the error returns no count. On the recorded host, `n = 40` is below the default `recursion_threshold` of 64 and takes the fallback leaf, so the wrong diagonal stays a zero and no entry is non-finite. `n = 100` crosses the threshold, and the panel solve reads the zero diagonal of the first 64-wide block. The exact block width, and with it the failing index and the number of non-finite entries, depend on the host and on the `LltParams`; the fork report where the defect was found records `n = 40` stopping at index 32 with 284 non-finite entries.

## Cause

The leaf stores `sqrt(diag)`, with the regularized `diag`, in the temporary `D`. Then the column is scaled by that value:

* `cholesky_fallback`, `src/linalg/cholesky/ldlt/factor.rs:347-363` in 0.24.4: `*D = diag.to_cplx();` followed by `let inv = diag.recip();` and `for i in j..n { A[(i, j)] = A[(i, j)].mul_real(inv); }`. The loop starts at `j` and overwrites `A[(j, j)]` with `A[(j, j)] / sqrt(delta)`, which is `0` for a zero pivot.
* `simd_cholesky_row_batch`, `:155-173`: the same, through the SIMD tail `simd.write(Aj.rb_mut(), idx_tail, Aij)`.
* In the blocked recursion (`cholesky_recursion_right_looking`, `:380-430`) the wrong diagonal of a diagonal block has already been copied into `A10`, and `solve_lower_triangular_in_place` at `:422` divides by it, which produces the non-finite entries and the `NonPositivePivot` from a later block.

The correct value is in `D`. `ldlt::factor::cholesky_in_place` copies `D` back to the diagonal at the end, which is why the LDLT path is not affected; the LLT entry point drops it.

## How the fork fixed it

`simd_cholesky_row_batch` and `cholesky_fallback` now remember whether the pivot was regularized and, for LLT only, write the regularized pivot back after the column scaling, so the factor's diagonal is `sqrt(delta)` (`faer/src/linalg/cholesky/ldlt/factor.rs`, commit `55bf149f`, tensor4all/colmat-rs#333 for #332). `L L^H` is then `A + E`, and the panel solve above the leaf reads a nonzero diagonal. The fix adds no arithmetic and changes no tolerance; the LDLT path is unchanged. A regression test, `faer/tests/llt_dynamic_regularization.rs`, covers the fallback and the blocked recursion.

## Affected versions

Confirmed by running this program: `faer` 0.24.4 from crates.io.
Not fixed upstream: at upstream `main` `0ecd846` (2026-10-22) `src/linalg/cholesky/ldlt/factor.rs` is byte-identical to the 0.24.4 release (checked by diffing the two files), and this program run as a path dependency on that checkout exits 1 with the same three rows.

## References

* Fork issue: tensor4all/colmat-rs#332, where the small-`n` and blocked cases were first reported while porting the Cholesky leaf to tensor4all/colmat-next-rs#60.
* Fork fix: tensor4all/colmat-rs#333 (merge commit `55bf149f`).

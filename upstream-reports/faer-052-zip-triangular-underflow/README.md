# faer-052: `for_each_triangular_upper_with_index` subtracts below zero on a transposed, reversed view

**What happens:** iterating the upper triangle of a `4 x 2` view obtained by transposing a `2 x 4` matrix and reversing its columns panics with `attempt to subtract with overflow` in a debug build. In a release build the same expression wraps, and the length derived from it is passed to `get_slice_unchecked`, so the loop indexes out of bounds.
**Which input:** `Mat::<f64>::zeros(2, 4).as_mut().transpose_mut().reverse_cols_mut()` zipped with a `4 x 2` matrix, iterated with `Diag::Include`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-11-30.

## Reproduce

```sh
cargo run
```

The program catches the panic and exits with status 1 when the iteration panics, or when a successful iteration does not visit the three entries of the `4 x 2` upper triangle.

| view | expected | `faer` 0.24.4 |
|---|---|---|
| `2 x 4` matrix, transposed and columns reversed, `Diag::Include` | visits the three entries of the `4 x 2` upper triangle | **panic: `attempt to subtract with overflow` at `src/linalg/zip.rs:1865`** |

## Cause

`for_each_mat_triangular_upper_with_index` (`src/linalg/zip.rs:1710` in 0.24.4) switches on the view's layout. For `MatLayoutTransform::TransposeReverseRows` (`:1842-1885`) both branches compute

```rust
let start = 0;
let end = m - j - strict;
```

without bounding `j + strict` by `m`. `m` and `n` are read after `Z::with_layout`, which for `TransposeReverseRows` transposes the view (`:526`, `:704-714`): the `4 x 2` operand becomes a `2 x 4` iteration view, so `m = 2`, `n = 4`, and `j` reaches 3, where `2 - 3` underflows. The debug build reports it at `:1846` (contiguous) or `:1865` (strided); the release build wraps and `end - start` becomes a huge length given to `get_slice_unchecked`. The `ReverseRows` arm had the same shape of bug for a wide view (`for j in 0..Ord::min(m, n)` hid some of the cases).

## How the fork fixed it

The two `TransposeReverseRows` expressions are `end = m - Ord::min(j + strict, m)` (`faer/src/linalg/zip.rs:1860`, `:1879`), and the other arms test `start >= end` rather than `start == end` before taking a slice. `ZipEq::new_unchecked` now checks the two shapes with `assert!` instead of `debug_assert!`, so the other way into the same iteration (mismatched operands) panics in release too (`faer/src/linalg/zip.rs:477-482`). The doc comments state that the triangle is that of the `nrows x ncols` view.

## Affected versions

Confirmed by running this program: `faer` 0.24.4.
Not fixed upstream: the same expressions are in upstream `main` at `0ecd846` (2026-10-22), and this program run against a path checkout of `main` exits 1 with the same panic. The commits between the 0.24.4 tag and that `main` do not touch `linalg/zip.rs`.

## References

* Fork fix: tensor4all/colmat-rs#305 (merge commit `a3fc06a0`), for tensor4all/colmat-rs#255.
* Where it was found: tensor4all/colmat-rs#255, which also records the `ZipEq::new_unchecked` shape check.

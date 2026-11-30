# faer-051: `Mat::resize_with` and `Mat::truncate` drop elements twice when a callback panics

**What happens:** if the closure passed to `resize_with` panics while the matrix grows, the unwinding guard drops the *old* rows, and the matrix drops them again later; the new row written before the panic is never dropped. If an element's `Drop` panics inside `truncate`, that element is dropped again when the iterator resumes and once more by the matrix's own drop.
**Which input:** a `Mat<D>` of shape `2 x 1` resized to `4 x 1` with `f` panicking at row 3, and a `Mat<PanicOnDrop>` of shape `1 x 3` truncated to `1 x 1` with column 1's `Drop` panicking. `D` and `PanicOnDrop` append their id to a thread-local log.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-11-30.

## Reproduce

```sh
cargo run
```

The program catches the panic, drops the matrix, and checks that every element id was dropped exactly once. The two panic messages on stderr are the inputs, not a failure of the harness. It exits with status 1 when an id is dropped twice or not at all.

| case | expected | `faer` 0.24.4 |
|---|---|---|
| `resize_with` `2 x 1` -> `4 x 1`, `f` panics at row 3 | ids `0`, `1`, `102` dropped once each | **drop order `[0, 0, 1]`**: `0` twice, `102` never |
| `truncate` `1 x 3` -> `1 x 1`, column 1's `Drop` panics | ids `0`, `1`, `2` dropped once each | **drop order `[1, 1, 0, 1, 2]`**: `1` three times |

## Cause

`resize_with` (`src/mat/matown.rs:479` in 0.24.4) calls `init_with` (`:341`). Two unwinding guards assume that the new block starts at row 0:

* `noalias_annotate` (`:16-34`) sets `guard.ptr = iter.as_mut_ptr()` and starts `guard.nrows = 0`, so a panic at new row `i` drops rows `0..i`;
* `init_with` sets `col_guard.ptr = ptr` (the base of the new column) with `nrows = new_nrows - old_nrows` (`:352-357`), so it drops the same number of elements from row 0.

The new rows are `[old_nrows, new_nrows)`. Dropping from row 0 therefore hits rows the matrix still owns, and never the new elements that were written.

`truncate` (`:530`) drops the trailing columns through `DropMat` (`:277`). Its `DropIter`/`DropIterRetry` (`:35-45`) resumes the iterator after a panicking element drop. The `ptr` advance is written after the `DropCol` temporary (`:283-289`):

```rust
DropIter((0..self.ncols).map(|_| {
    DropCol { ptr, nrows: self.nrows };
    ptr = ptr.wrapping_byte_add(self.byte_col_stride);
}));
```

The temporary is dropped at the semicolon; if that panics, the advance never runs, and the resumed iteration drops the same column again. `truncate` assigns `self.0.ncols` only after the `drop` returns (`:544`), so the matrix's own drop then drops the same columns a third time.

## How the fork fixed it

`noalias_annotate`'s guard starts at `base.add(old_nrows)` and counts only the slots it wrote. `init_with`'s `col_guard` starts at the first *new* row. `DropMat::drop` advances `ptr` before constructing and dropping each column, so a panic in one column resumes at the next. `truncate` commits the new dimensions before dropping the removed tail (`faer/src/mat/matown.rs:598-631`), so the matrix no longer claims elements that the guard owns. The fork's Miri suite (`scripts/miri-colmat-tests.txt`, `docs/miri.md`) runs both cases.

## Affected versions

Confirmed by running this program: `faer` 0.24.4.
Not fixed upstream: the same `init_with`, `DropMat` and `truncate` are in upstream `main` at `0ecd846` (2026-10-22), and this program run against a path checkout of `main` exits 1 with the same two drop orders. The commits between the 0.24.4 tag and that `main` do not touch `mat/matown.rs`.

## References

* Fork fix: tensor4all/colmat-rs#302 (merge commit `94bcfab0`), for tensor4all/colmat-rs#254.
* Where it was found: tensor4all/colmat-rs#254, found by Miri while reviewing the `Mat` ownership API.

# faer-069: `Mat` drops the wrong elements after `truncate` or a panic in `from_fn`

**What happens:** some elements are dropped twice and others are never dropped.
**Which input:** an 8 x 3 `Mat` of a type with a destructor: `truncate(8, 1)`, and a `from_fn` callback that panics in the third column.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
truncate(8, 1) of an 8 x 3 matrix
  expected drops [10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27]
  actual drops   [10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 20]
from_fn that panics at (0, 2)
  expected drops [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17]
  actual drops   [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 10]

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The drop guard has a field `byte_col_stride`, but two callers fill it with the element count `row_capacity` (`src/mat/matown.rs:356` for the guard of a panicking callback, `:542` for `truncate`). The guard then steps by bytes from one element into the next.

## How the fork fixed it

Both callers pass the stride in bytes (`faer/tests/owned_capacity.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#288 (`a9774809`).
* Fork PR: tensor4all/faer#288. The same commit fixed faer-041. faer-051 is a double drop with another cause: there the size is updated too late.

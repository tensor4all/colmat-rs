# faer-080: three safe index APIs break the aliasing or bounds rules

**What happens:** safe code can read outside a slice, hold two `&mut` to the same slice, and create a slice with a length of about `2^64`.
**Which input:** `PermRef::<u32, One>::new_checked`, `Array::as_mut`, and `Array[2..0]` in a build without debug assertions.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
PermRef::<u32, One>::new_checked on the identity: expected ok  actual PANIC, it read the u32 next to the slice
two live `&mut` from Array::as_mut: expected a compile error  actual compiled, same address = true
Array[2..0]: expected a panic  actual Ok("a slice of length 18446744073709551614")

WRONG
```

The program contains undefined behaviour by design, so its output is what this compiler produced. `Cargo.toml` turns `debug-assertions` off, because with them the third case panics as expected.

## Cause

Line numbers are those of 0.24.4.

- `Shape::cast_idx_slice` reinterprets a slice of the zero-sized index of `One` as `[u32]` (`src/lib.rs:684`).
- `Array::as_mut<'a>(&mut self) -> &'a mut [T]` lets the caller choose the lifetime (`src/utils/bound.rs:756`).
- The release version of the range index calls `get_unchecked` without checking `start <= end` (`src/utils/bound.rs:784`).

## How the fork fixed it

The cast is taken only when the layouts agree, `as_mut` borrows from `self`, and the range is checked. The fork's regression tests also run under Miri.

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#284 (`8d504cc8`).
* Fork issue: tensor4all/colmat-rs#256.

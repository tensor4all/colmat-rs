# faer-061: `Npy::to_mat` panics when the source bytes are not aligned

**What happens:** `to_mat` copies the data, but panics when the byte slice does not start at a multiple of the element alignment.
**Which input:** a one-element `f64` array whose bytes start at an odd address.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
offset 0: expected 1.5  actual Ok(1.5)
offset 1: expected 1.5  actual Err("PANIC")

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The row-major branch converts each element with `bytemuck::cast_slice::<u8, T>` (`src/io.rs:174`), which panics for a misaligned slice. The copy itself has no need for alignment.

## How the fork fixed it

The bytes are copied into the destination, which is aligned (tests in `faer/src/io.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#215 (`f817d003`).
* Fork issue: tensor4all/faer#211.

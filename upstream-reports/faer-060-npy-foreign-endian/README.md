# faer-060: `Npy::to_mat` ignores the byte order of the file

**What happens:** a big-endian `.npy` array is reported with the native dtype and read without swapping bytes: 1.5 becomes 3.14e-319.
**Which input:** a one-element `>f8` array on a little-endian machine.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
little endian  dtype F64: expected 1.5  actual 1.5e0
big endian     dtype F64: expected 1.5  actual 3.13984e-319

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The dtype is derived from the type character and the size only (`src/io.rs:70-75`). The byte order in the descriptor is not looked at.

## How the fork fixed it

A foreign byte order is no longer reported as a native dtype, so `to_mat` returns an error instead of wrong values (tests in `faer/src/io.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#215 (`f817d003`).
* Fork issue: tensor4all/faer#210.

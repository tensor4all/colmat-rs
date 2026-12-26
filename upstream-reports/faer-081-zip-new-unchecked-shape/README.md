# faer-081: the safe `ZipEq::new_unchecked` reads out of bounds when the shapes differ

**What happens:** a safe function builds a zip of views with different shapes, and iterating over it reads outside the smaller view.
**Which input:** a 4 x 4 view zipped with a 2 x 2 view of a larger matrix, in a build without debug assertions.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
a 4 x 4 view zipped with the 2 x 2 view [0, 1; 10, 11]
expected: a panic
actual:   Ok([0.0, 10.0, 20.0, 30.0, 1.0, 11.0, 21.0, 31.0, 2.0, 12.0, 22.0, 32.0, 3.0, 13.0, 23.0, 33.0])

WRONG
```

The smaller view lies inside a larger matrix, so the program itself reads only memory that it owns. `Cargo.toml` turns `debug-assertions` off.

## Cause

Line numbers are those of 0.24.4.

- `ZipEq::new_unchecked` is a safe `pub fn`, but checks the shapes only with `debug_assert!` (`src/linalg/zip.rs:455`).

## How the fork fixed it

The function asserts the shapes in every build (`faer/tests/zip_triangular.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#305 (`a3fc06a0`).
* Fork issue: tensor4all/colmat-rs#255. The same commit fixed faer-052, which is a different index computation.

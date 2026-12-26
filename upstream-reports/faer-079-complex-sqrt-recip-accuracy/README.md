# faer-079: the complex square root loses its small component, and the reciprocal flushes to zero

**What happens:** `sqrt(1 + 1e-8 i)` has imaginary part 0 instead of `5e-9`, and `recip(1.2e308)` is 0 instead of `8.3e-309`.
**Which input:** `c64` values with one component much smaller than the other, and values above about `2^1023`.
**Which version:** `faer` 0.24.4 (with `faer-traits` 0.24.0), the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
sqrt(3e0 + 4e0i): expected 2e0 + 1e0i  actual 2e0 + 1e0i
sqrt(1e0 + 1e-8i): expected 1e0 + 5e-9i  actual 1e0 + 0e0i
sqrt(-1e0 + 1e-8i): expected 5e-9 + 1e0i  actual 0e0 + 1e0i
recip(1.2e308 + 0i): expected 8.333333333333336e-309  actual 0e0

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- `sqrt_impl` computes the smaller component as `sqrt((|z| - re) / 2)` (`faer-traits` 0.24.0, `src/lib.rs:385`), which cancels.
- `recip_impl` scales a large value by `sqrt(MIN_POSITIVE)` only (`:353`). The sum of squares then has a reciprocal that underflows.

## How the fork fixed it

The square root uses Kahan's method, and the reciprocal scales by a further `eps` (tests in `faer-traits`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 (with `faer-traits` 0.24.0) from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#252 (`b1a27ef3`).
* Fork issue: tensor4all/colmat-rs#251. faer-020 is the reciprocal of a subnormal value.

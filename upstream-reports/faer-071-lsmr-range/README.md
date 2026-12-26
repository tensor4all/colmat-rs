# faer-071: LSMR returns inf or 0 with `Ok` at the ends of the range

**What happens:** LSMR returns `Ok` with inf or 0, although the solution is representable.
**Which input:** `A = s I` with `s = 1e-300` and `s = 1e300`, `f64`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
A = 1e0 I: expected x0 = 1e0  actual 1e0, Ok
A = 1e-300 I: expected x0 = 9.999999999999999e299  actual inf, Ok
A = 1e300 I: expected x0 = 1e-300  actual 0e0, Ok

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The recurrences use the product of the bidiagonal coefficients, their square and its inverse, so they leave the range when `A` is near either end of it. The first such product is `zetabar`, whose norm is also the convergence reference (`src/operator/lsmr.rs:355-370`).

## How the fork fixed it

The coefficients are divided by the power of two nearest to the norm of `A` (`faer/tests/lsmr_scale.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#318 (`81ec055c`).
* Fork issue: tensor4all/faer#245.

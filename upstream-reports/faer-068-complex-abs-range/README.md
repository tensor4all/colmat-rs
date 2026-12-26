# faer-068: the complex modulus is 0 for a deep subnormal and inf near the largest value

**What happens:** `abs` of a complex number returns 0 or inf although the modulus is representable.
**Which input:** `c64` and `c32` values with one component that is deeply subnormal or equal to `MAX`.
**Which version:** `faer` 0.24.4 (with `faer-traits` 0.24.0), the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
c64 |3e0 + 4e0i|: expected 5e0  actual 5e0
c64 |0e0 + 8e-323i|: expected 8e-323  actual 0e0
c64 |1.7976931348623157e308 + 0e0i|: expected 1.7976931348623157e308  actual inf
c32 |3e0 + 4e0i|: expected 5e0  actual 5e0
c32 |0e0 + 7.17e-43i|: expected 7.17e-43  actual 0e0
c32 |3.4028235e38 + 0e0i|: expected 3.4028235e38  actual inf

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- `abs_impl` scales by `sqrt(MIN_POSITIVE)` or `sqrt(MAX)` and squares the result (`faer-traits` 0.24.0, `src/lib.rs:337`). At the ends of the range the square still underflows to 0, or the final multiplication overflows.

## How the fork fixed it

The two outer ranges scale by a further factor of `eps`, a power of two (test in `faer/tests/public_schur_reorder.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 (with `faer-traits` 0.24.0) from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#275 (`1621d94b`).
* Fork issue: tensor4all/faer#274. faer-020 is the complex reciprocal, a different function.

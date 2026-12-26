# faer-062: generalized eigenvectors are NaN for a repeated real eigenvalue

**What happens:** the real `generalized_eigen` returns `Ok` with NaN eigenvectors.
**Which input:** `A = B = I`, 2 x 2, `f64`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
A = B = I2, result Ok
expected: finite right eigenvectors
actual:   U = [
[1.0 + 0.0i, NaN + 0.0i],
[0.0 + 0.0i, NaN + 0.0i],
]

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The 1 x 1 back substitution replaces the right side when the shifted diagonal is below `smin`, but keeps the original zero as the denominator (`src/linalg/gevd/mod.rs:334-339`, and `:357-366` for a complex shift). The quotient is 0/0.

## How the fork fixed it

The denominator is raised to `smin` as well (`faer/tests/gevd_repeated_eigen.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#221 (`9629c3fa`).
* Fork issue: tensor4all/faer#217. faer-038 is the repeated complex-conjugate pair, which goes through the 2 x 2 solve.

# faer-078: LBL^T returns inf or NaN for a nonsingular matrix with subnormal entries

**What happens:** the solution from an LBL^T factorization is inf or NaN.
**Which input:** a 1 x 1 and a 2 x 2 block with entries `s = 8.487983164e-314`; the right side is the matrix itself, so the solution is the identity.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
1x1 block, s = 2e0: |X - I| expected 0  actual 0e0, X[0, 0] = 1
2x2 block, s = 2e0: |X - I| expected 0  actual 0e0, X[0, 0] = 1
1x1 block, s = 8.487983164e-314: |X - I| expected 0  actual inf, X[0, 0] = inf
2x2 block, s = 8.487983164e-314: |X - I| expected 0  actual NaN, X[0, 0] = NaN

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The factorization multiplies by the reciprocal of the diagonal block (`src/linalg/cholesky/bunch_kaufman/factor.rs:279, 339, 361, 623, 647, 869, 882`). The reciprocal of a subnormal number of this size is inf.

## How the fork fixed it

Subnormal blocks are divided directly (`faer/tests/lblt_subnormal.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#215 (`0733d8dc`).
* Fork issue: tensor4all/colmat-rs#212.

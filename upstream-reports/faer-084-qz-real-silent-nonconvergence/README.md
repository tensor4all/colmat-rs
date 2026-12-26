# faer-084: the real QZ runs out of iterations and still returns `Ok`

**What happens:** when the QZ does not converge, `generalized_eigen` returns `Ok`, and the pairs that were not computed are `alpha = beta = 0`.
**Which input:** three real pencils with doubled eigenvalues, n = 6 and n = 14.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
n = 6, seed 94: Ok, alpha = beta = 0 pairs: expected 0  actual 5
n = 14, seed 129: Ok, alpha = beta = 0 pairs: expected 0  actual 14
n = 14, seed 257: Ok, alpha = beta = 0 pairs: expected 0  actual 14

WRONG
```

Which seeds stall depends on rounding and can differ on another CPU.

## Cause

Line numbers are those of 0.24.4.

- The loop `for iter in 0..maxit` of the unblocked real QZ ends without telling its caller (`src/linalg/gevd/qz_real/mod.rs:541`). This is a separate routine from the complex one of faer-083.

## How the fork fixed it

The convergence flag is passed through the real entry points, and the driver returns `NoConvergence` (`faer/tests/gevd_357_qz_real_stall_sweep.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#357 (`8b5d55ed`).
* Fork PR: tensor4all/colmat-rs#357.

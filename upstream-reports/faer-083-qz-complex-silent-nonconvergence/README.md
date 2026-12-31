# faer-083: the complex QZ runs out of iterations and still returns `Ok`

**What happens:** when the QZ does not converge, `generalized_eigen` returns `Ok`, and the pairs that were not computed are `alpha = beta = 0`.
**Which input:** 55 of 300 random 6 x 6 `c64` pencils with doubled eigenvalues.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
300 regular pencils, n = 6: 0 returned an error
Ok with an alpha = beta = 0 pair: expected 0  actual 55 (first seed Some(2))

WRONG
```

The count depends on rounding and can differ on another CPU.

## Cause

Line numbers are those of 0.24.4.

- The loop `for _ in 0..maxit` of the unblocked QZ ends without telling its caller (`src/linalg/gevd/qz_cplx/mod.rs:69`), so the driver cannot return `GevdError::NoConvergence`.

## How the fork fixed it

The QZ returns a convergence flag, and the driver maps it to `NoConvergence` (tensor4all/colmat-rs#356). An exceptional shift was added for the stall (tensor4all/colmat-rs#358), but repeated eigenvalues still stalled through the shift cancellation recorded in [faer-088](../faer-088-qz-complex-repeated-shift/) (tensor4all/colmat-rs#520). Test: `faer/tests/gevd_352_qz_stall_sweep.rs`.

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#356 (`b506a7e7`), tensor4all/colmat-rs#358 (`1a309858`).
* Fork issue: tensor4all/colmat-rs#352. Many of these pencils stall because of faer-082, but the missing error is a defect of its own.

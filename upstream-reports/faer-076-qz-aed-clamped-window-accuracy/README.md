# faer-076: the blocked QZ clamps a whole-block deflation window and loses accuracy

**What happens:** the backward error and the loss of orthogonality of the QZ are 28 and 94 times `n eps`, against 0.5 and 1.7 for the unblocked path.
**Which input:** a real pencil with n = 18 and `blocking_threshold = 15`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
n = 18, blocking_threshold = 1000: backward error 0.50 n eps, |Q^T Q - I| 1.68 n eps (expected < 10)
n = 18, blocking_threshold = 15: backward error 28.03 n eps, |Q^T Q - I| 93.76 n eps (expected < 10)

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- When the active block is smaller than the blocking threshold, the deflation window should cover all of it. The window is still cut to `(n - 3) / 3` (`src/linalg/gevd/qz_real/mod.rs:1614` and `:1796`, `src/linalg/gevd/qz_cplx/mod.rs:1242`). Its spike does not deflate, and the driver repeats the step until its iteration limit, adding rounding errors each time.

## How the fork fixed it

Only the recommended window is cut, as in LAPACK's `dlaqz0` (`faer/tests/public_qz_aed.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#179 (`71a03747`).
* Fork issue: tensor4all/colmat-rs#117.

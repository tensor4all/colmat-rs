# faer-070: pivoted Cholesky does not return when `block_size` is zero

**What happens:** `cholesky_in_place` with pivoting loops forever.
**Which input:** `A = [1]` with `PivLltParams::block_size = 0`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
A = [1], block_size = 0
expected: the call returns or rejects the parameter
actual:   still running after 10 s

WRONG
```

The program runs the call on a second thread and reports a hang after 10 seconds.

## Cause

Line numbers are those of 0.24.4.

- The loop `while k < n` advances by `bs = min(n - k, block_size)` (`src/linalg/cholesky/llt_pivoting/factor.rs:89`), which is 0. Nothing rejects the parameter.

## How the fork fixed it

The routine and its workspace query assert `block_size > 0` (`faer/tests/piv_llt_block_size.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#318 (`81ec055c`).
* Fork issue: tensor4all/faer#283.

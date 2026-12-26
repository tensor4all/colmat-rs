# faer-065: the real QZ subtracts past a `usize` sentinel when a window at row 0 deflates

**What happens:** the real QZ panics with `attempt to subtract with overflow`.
**Which input:** an `f64` pencil with n = 78, default parameters and ample workspace, in a build with overflow checks.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
n = 78: expected no panic  actual PANIC

WRONG
```

The panic needs overflow checks, which a debug build has. With `cargo run --locked --release` the subtraction wraps to the right count and the program exits 0.

## Cause

Line numbers are those of 0.24.4.

- A fully deflated window is marked by `kwbot = kwtop.wrapping_sub(1)` (`src/linalg/gevd/qz_real/mod.rs:2222`), which is `usize::MAX` when the window starts at row 0. The count `nd = ihi - kwbot` (`:2287`) then overflows.

## How the fork fixed it

The count is taken from the sentinel without the subtraction (`faer/tests/public_qz_aed.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#255 (`e6bb7bee`).
* Fork issue: tensor4all/faer#254.

# faer-064: the real QZ workspace query uses the unrounded deflation window

**What happens:** `qz_real::hessenberg_to_qz` panics on the workspace that its own query sized.
**Which input:** an `f64` pencil with n = 96 and a recommended deflation window of 32.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
n = 96: expected no panic  actual PANIC

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The query uses `nw = (n - 3) / 3` (`src/linalg/gevd/qz_real/mod.rs:1439`). The kernel rounds the same bound up to an even number (`:1614-1615`), so it can need one more column of n values. The allocation at `:2501` asks for 24576 bytes and fails.
- The program adds 256 bytes to the queried workspace, so that the arrays of faer-066 fit and this shortage is the only one left.

## How the fork fixed it

The query uses the rounded window (`faer/tests/qz_scratch.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#253 (`3cc63cdb`).
* Fork issue: tensor4all/faer#252. faer-066 and faer-077 are other shortages of the QZ queries, each with a cause of its own.

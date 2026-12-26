# faer-073: `upgrade_householder_factor` splits a block factor inside a block

**What happens:** coefficients inside a target block are left unwritten, and an entry between two blocks is overwritten.
**Which input:** n = 9, `block_size = 2`, `prev_block_size = 1`, `f64`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
T[4, 5]: expected 0.13  actual 0.00
T[6, 7]: expected 0.11  actual 0.00
T[7, 8]: expected 0.00  actual 0.10

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The recursion splits rows and columns at `mid = block_count / 2` (`src/linalg/householder.rs:158`). That is a number of blocks, not a column index, so a half can start inside a block.

## How the fork fixed it

The split is at `(block_count / 2) * block_size` (`faer/tests/public_householder_upgrade.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#343 (`4ccd69b3`).
* Fork issue: tensor4all/faer#265.

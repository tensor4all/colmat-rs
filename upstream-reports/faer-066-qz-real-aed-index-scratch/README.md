# faer-066: the real QZ workspace query leaves out index arrays of the deflation step

**What happens:** `qz_real::hessenberg_to_qz` panics on the workspace that its own query sized.
**Which input:** an `f64` pencil with n = 18. With 4096 extra bytes the same call succeeds.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
n = 18, queried workspace + 4096 bytes: expected no panic  actual ok
n = 18, queried workspace + 0 bytes: expected no panic  actual PANIC

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- `aed_scratch` reserves one array of eight `usize` (`src/linalg/gevd/qz_real/mod.rs`, `StackReq::new::<usize>(8)`). The 8 x 8 solve that swaps blocks needs four such arrays: two permutations and their inverses. The allocation inside the full pivoting LU fails (`src/linalg/lu/full_pivoting/factor.rs:488`).

## How the fork fixed it

The query reserves four arrays (`faer/tests/qz_scratch.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#258 (`263899a1`).
* Fork PR: tensor4all/faer#258.

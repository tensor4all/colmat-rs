# faer-077: the QZ workspace query is too small for the multishift sweep

**What happens:** `qz_cplx::hessenberg_to_qz` panics on the workspace that its own query sized.
**Which input:** a `c64` pencil with n = 15 and two shifts. With 64 KiB of extra workspace the same call succeeds.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
n = 15, queried workspace + 65536 bytes: expected no panic  actual ok
n = 15, queried workspace + 0 bytes: expected no panic  actual PANIC

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The query reserves `n x 2 ns` values for the sweep (`multishift_sweep_scratch`, `src/linalg/gevd/qz_cplx/mod.rs:1111`). The sweep allocates `(ns + np) x swidth` (`:665`), and `np` can be larger than `ns`. The real QZ has the same query.

## How the fork fixed it

The query is computed from the size of the chase block (`faer/tests/public_qz_aed.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#179 (`71a03747`).
* Fork PR: tensor4all/colmat-rs#179.

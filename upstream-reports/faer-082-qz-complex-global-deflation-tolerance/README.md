# faer-082: the unblocked complex QZ does not deflate a block just above its global tolerance

**What happens:** `generalized_eigen` returns `Ok` with `alpha = beta = 0` for every pair of a regular pencil.
**Which input:** a 6 x 6 `c64` pencil with a unitary `B` and doubled eigenvalues.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
expected: |beta| = 1 for every pair (B is unitary)
actual:   alpha = 0.000000+0.000000i, beta = 0.000000+0.000000i
actual:   alpha = 0.000000+0.000000i, beta = 0.000000+0.000000i
actual:   alpha = 0.000000+0.000000i, beta = 0.000000+0.000000i
actual:   alpha = 0.000000+0.000000i, beta = 0.000000+0.000000i
actual:   alpha = 0.000000+0.000000i, beta = 0.000000+0.000000i
actual:   alpha = 0.000000+0.000000i, beta = 0.000000+0.000000i

WRONG
```

The rounding decides whether this pencil stalls. The fork saw it with FMA on x86_64, and other CPUs may pass.

## Cause

Line numbers are those of 0.24.4.

- A subdiagonal entry is deflated only when it is below `ulp * norm_max` of the active block (`src/linalg/gevd/qz_cplx/mod.rs:64` and `:76`). For a double eigenvalue the entry can settle at a few `ulp` of its diagonal neighbours, just above that. The iteration limit then runs out.

## How the fork fixed it

The local test of LAPACK 3.10's `zlaqz0`, `ulp * (|h[k, k]| + |h[k-1, k-1]|)`, is accepted as well (`faer/tests/gevd_349_qz_avx2.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#350 (`6c29f31c`).
* Fork issue: tensor4all/colmat-rs#349. faer-083 is the missing error after the limit.

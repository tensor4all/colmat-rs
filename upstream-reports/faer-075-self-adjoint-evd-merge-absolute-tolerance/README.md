# faer-075: the divide and conquer self-adjoint EVD is wrong for a matrix with small entries

**What happens:** `self_adjoint_eigen` returns `Ok` with eigenvalues that are off by 1 % of the norm.
**Which input:** a 200 x 200 symmetric `f64` matrix with entries of about `1e-16` or less, default parameters. At `1e-10` the error is already `1.6e-11`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
|A| = 1e0: relative eigenvalue error expected < 1e-12  actual 5.995e-15
|A| = 1e-10: relative eigenvalue error expected < 1e-12  actual 1.584e-11
|A| = 1e-16: relative eigenvalue error expected < 1e-12  actual 1.005e-2
|A| = 1e-20: relative eigenvalue error expected < 1e-12  actual 1.005e-2
|A| = 1e-100: relative eigenvalue error expected < 1e-12  actual 1.005e-2

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The merge skips the coupling of the two halves when `rho * zmax <= 8 eps max(dmax, zmax)` (`src/linalg/evd/tridiag_evd.rs:407`). `zmax` belongs to a normalized vector and is of order 1, whatever the size of the matrix. For a matrix with a norm below `eps` the tolerance exceeds every coupling, so the result is the union of the spectra of the two halves.

## How the fork fixed it

The tolerance uses `dmax` alone (test at n = 9 with the divide and conquer forced).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#401 (`0c104928`).
* Fork PR: tensor4all/faer#401. faer-045 is a subnormal spectrum lost in the reduction. This entry needs no value near the end of the range.

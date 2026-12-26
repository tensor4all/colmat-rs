# faer-067: the generalized Hessenberg reduction returns inf when a column starts with a subnormal entry

**What happens:** the reduction to generalized Hessenberg form returns inf for finite input.
**Which input:** an `f64` column with the entries `1e-320` and `1`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
a[1..3, 0] = [-3e0, 4e0]: |h10| expected 5e0  actual 5e0, |Q^T Q - I| = 2.220446049250313e-16
a[1..3, 0] = [1e-200, 1e-200]: |h10| expected 1.414213562373095e-200  actual 1.414213562373095e-200, |Q^T Q - I| = 2.220446049250313e-16
a[1..3, 0] = [1e-320, 1e0]: |h10| expected 1e0  actual inf, |Q^T Q - I| = 0e0
a[1..3, 0] = [1e300, 1e300]: |h10| expected 1.4142135623730952e300  actual 1.4142135623730952e300, |Q^T Q - I| = 2.220446049250313e-16

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- `make_givens` computes `r = f * (1 / c)` with `c = |f| / h` (`src/linalg/gevd/gen_hessenberg/mod.rs:23-43`). For a subnormal `f` the cosine is subnormal and its reciprocal is inf.

## How the fork fixed it

The rotation comes from the ratio-based Jacobi routines, which do not take the reciprocal of a small cosine (`faer/tests/generalized_hessenberg_rotations.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#258 (`263899a1`).
* Fork PR: tensor4all/faer#258.

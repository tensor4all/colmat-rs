# faer-063: LSMR reports a zero residual when the initial guess already converges

**What happens:** LSMR returns `abs_residual = 0` and `rel_residual = 0` although the residual is not zero.
**Which input:** an initial guess that already meets `rel_tolerance = 0.9`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
iterations 0, x unchanged: true
abs_residual: expected 0.707107  actual 0.000000
rel_residual: expected 0.500000  actual 0.000000

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The early return for `norm <= threshold` fills both fields with zero (`src/operator/lsmr.rs:382-387`).

## How the fork fixed it

The early return reports `norm` and `norm / norm_ref` (`faer/tests/lsmr_initial_residual.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#249 (`106d870f`).
* Fork PR: tensor4all/faer#249.

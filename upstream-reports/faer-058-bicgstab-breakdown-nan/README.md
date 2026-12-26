# faer-058: BiCGSTAB returns a NaN iterate after a breakdown

**What happens:** when the shadow residual becomes orthogonal to the search direction, BiCGSTAB divides by zero and leaves NaN in the solution vector.
**Which input:** a 3 x 3 `f64` system on which the method breaks down.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
result:   Err(NoConvergence { abs_residual: 1.0, rel_residual: 1.0 })
expected: a finite iterate
actual:   x = [NaN, NaN, NaN]

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The rank test compares `|rtv[i, i]| < tol` with `tol = eps * k * |rtv[0, 0]|` (`src/operator/bicgstab.rs:226-230`). At a breakdown `rtv[0, 0]` is zero, so `tol` is zero, the strict comparison is false, and the solve divides by the zero pivot.

## How the fork fixed it

The breakdown is detected, and the iteration stops at the last finite iterate (tests in `faer/src/operator/bicgstab.rs`). A later change gave it the error variant `BicgError::Breakdown`.

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#137 (`5d7a94b9`).
* Fork issue: tensor4all/faer#134. The commit names upstream reports #327 and #328 for this pair of defects.

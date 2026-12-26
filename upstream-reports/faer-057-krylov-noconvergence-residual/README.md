# faer-057: `bicgstab` and `conjugate_gradient` return the initial residual with `NoConvergence`

**What happens:** when `max_iters` runs out, `NoConvergence` carries the residual of the initial guess instead of that of the returned iterate. With `InitialGuessStatus::Zero` and `max_iters = 0`, BiCGSTAB also returns the old contents of the output buffer.
**Which input:** a small `f64` system stopped before convergence, and a zero-guess call whose output buffer holds 7.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
bicgstab            expected 0.316228  actual 1.732051
conjugate_gradient  expected 0.707107  actual 1.732051
bicgstab, zero guess, max_iters = 0: expected x[0] = 0  actual 7

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- `abs_residual` is bound once before the loop (`src/operator/bicgstab.rs:173`, `src/operator/conjugate_gradient.rs:164`). The loop computes each new residual into a binding of its own (`conjugate_gradient.rs:283`), so the error at `bicgstab.rs:396` and `conjugate_gradient.rs:365` returns the first one.
- For a zero guess BiCGSTAB does not clear `x` before the loop, so a call that makes no step returns the buffer as it was.

## How the fork fixed it

The residual is updated every iteration, and a zero guess clears the output first (tests in `faer/src/operator/bicgstab.rs` and `conjugate_gradient.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#137 (`5d7a94b9`).
* Fork issue: tensor4all/faer#133.

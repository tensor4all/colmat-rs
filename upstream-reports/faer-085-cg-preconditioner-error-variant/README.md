# faer-085: conjugate gradient blames the operator when the preconditioner is indefinite

**What happens:** the error is `NonPositiveDefiniteOperator`, although the operator is positive definite and the preconditioner is not.
**Which input:** `A = diag(1, 2)` with the preconditioner `M = -I`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
A = diag(1, 2), preconditioner M = -I
expected: Err(NonPositiveDefinitePreconditioner)
actual:   Err(NonPositiveDefiniteOperator)

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The check of `r^H z`, with `z = M r`, returns the variant meant for the check of `p^H A p` (`src/operator/conjugate_gradient.rs:317`). `NonPositiveDefinitePreconditioner` exists but this check never returns it.

## How the fork fixed it

The check returns `NonPositiveDefinitePreconditioner` (`faer/tests/error_traits.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#376 (`cab88695`).
* Fork issue: tensor4all/colmat-rs#373.

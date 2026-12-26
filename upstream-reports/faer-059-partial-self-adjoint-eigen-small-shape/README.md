# faer-059: `partial_self_adjoint_eigen` panics for every small matrix

**What happens:** `partial_self_adjoint_eigen` panics instead of returning eigenpairs.
**Which input:** a symmetric `f64` matrix with n = 4 or n = 64, one eigenpair requested. n = 65 works.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
n = 4: expected no panic  actual Err("PANIC")
n = 64: expected no panic  actual Err("PANIC")
n = 65: expected no panic  actual Ok((1, 64.9999999999998))

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The Krylov-Schur iteration runs only when n is larger than the subspace. The other branch is an unconditional `panic!()` (`src/operator/self_adjoint_eigen/mod.rs:290`).

## How the fork fixed it

The full-subspace branch is implemented (tests in the same module).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#214 (`d4958e3a`).
* Fork issue: tensor4all/faer#204. faer-037 is the same symptom in `partial_svd`, which has a branch of its own.

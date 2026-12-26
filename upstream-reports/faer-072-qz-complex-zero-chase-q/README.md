# faer-072: the complex QZ rotates rows of Q instead of columns when it chases a zero down B

**What happens:** `Q S Z^H` no longer equals `A`; the error is of the order of `A`. Q stays unitary, so left eigenvectors are wrong while eigenvalues look right.
**Which input:** a complex pencil with n < 15 and `B[0, 0] = 0`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
b[0, 0] = 2: |Q S Z^H - A| / |A| expected < 1e-13  actual 8.882e-16; same for B: 4.441e-16
b[0, 0] = 0: |Q S Z^H - A| / |A| expected < 1e-13  actual 1.558e0; same for B: 1.409e0

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The zero is chased with rotations on rows `jch` and `jch + 1` of H and T. The accumulated Q needs the adjoint rotation on its columns, but the code applies the row rotation to its rows (`src/linalg/gevd/qz_cplx/mod.rs:123-126`).

## How the fork fixed it

Q is rotated by columns, as in LAPACK's `zhgeqz` (`faer/tests/gevd_infinite_eigenvalue.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#338 (`028affec`).
* Fork issue: tensor4all/faer#324.

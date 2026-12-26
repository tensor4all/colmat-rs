# faer-074: generalized eigenvalues of a tiny regular pencil are inaccurate, then infinite

**What happens:** `generalized_eigen` returns `Ok` with eigenvalues that lose their digits as the pencil gets smaller, and infinite ones in the end.
**Which input:** a 3 x 3 real pencil with eigenvalues 1, 2 and 4, multiplied by `s`. The eigenvalues do not depend on `s`. They are wrong from about `s = 1e-305`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
s = 1e0: alpha / beta expected [1, 2, 4]  actual [0.9999999999999996, 2.0000000000000013, 3.9999999999999982]
s = 1e-200: alpha / beta expected [1, 2, 4]  actual [0.9999999999999999, 1.9999999999999998, 3.999999999999998]
s = 1e-290: alpha / beta expected [1, 2, 4]  actual [0.9999999999999996, 2.0000000000000004, 3.9999999999999996]
s = 1e-305: alpha / beta expected [1, 2, 4]  actual [0.9996697589236841, 2.000245604999532, 4.000084636076783]
s = 1e-307: alpha / beta expected [1, 2, 4]  actual [0.9429345718905457, 2.1081015810000374, 3.9489638471094146]
s = 1e-308: alpha / beta expected [1, 2, 4]  actual [inf, inf, inf]

WRONG
```

## Cause

Line numbers are those of 0.24.4.

- The driver runs the QZ on the pencil as given (`src/linalg/gevd/mod.rs`). The deflation tolerances are bounded below by `safmin`, the smallest normal number. At `s = 1e-305` that is already about `1e-3` of the pencil, so entries that matter are deflated.

## How the fork fixed it

The driver scales the pencil by a power of two before the QZ and scales `alpha` and `beta` back (`faer/tests/gevd_scaled_pencil.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#378 (`78a251af`).
* Fork issue: tensor4all/faer#375. faer-049 is a 1 x 1 block whose normalization fails, a different step.

# faer-056: real QZ loses accuracy even when B is the identity

**What happens:** `gevd_real` returns `Ok(())` and finite eigenvalues, but an ordinary eigenvalue of A is about 0.0069 away from its nearest generalized eigenvalue.
**Which input:** the real 300 × 300 matrix from [Lingrui's report](https://github.com/tensor4all/colmat-rs/issues/477), with a tridiagonal part and a dense first column, B = I, `f64`, `Par::Seq`, right eigenvectors requested.
**Which version:** `faer` 0.24.4 and [Codeberg main at 0ecd846](https://codeberg.org/sarah-quinones/faer/commit/0ecd846dc223752fd41e3ea95253b52532156c01), checked on 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The original colmat example asks only for eigenvalues. On upstream faer, that also triggers [faer-036](../faer-036-gevd-hessenberg-clear-wrong-rectangle/), which can erase columns before QZ runs. This program asks for the right eigenvectors to avoid that path. It checks only the eigenvalues.

Since B = I, the two spectra should agree. For each ordinary eigenvalue of A, the program finds the nearest generalized eigenvalue and reports the largest such distance. It exits 1 if that distance exceeds `10 * n * f64::EPSILON` (6.661e-13). This one-way check detects a missing match without relying on eigenvalue order. It does not check multiplicities.

| macOS aarch64, Rust 1.100.0, dev profile | Status | Maximum distance | Exit |
|---|---|---:|---:|
| crates.io `faer` 0.24.4 | `Ok(())` | 6.896e-3 | 1 |
| Codeberg `0ecd846` as a path dependency | `Ok(())` | 6.896e-3 | 1 |
| Same checkout with only the rotation range changed | `Ok(())` | 9.093e-14 | 0 |

## Cause and fix

In the interior step of `chase_bulge_2x2`, the first column of the local copy of B already contains the result of a Givens rotation, `(r, 0)`. Rotating the whole block again replaces its top entry with `c * r`. The next right rotation then uses the wrong value, and explicitly zeroing the bulge discards part of B.

The whole-block call is at `src/linalg/gevd/qz_real/mod.rs:2063` in 0.24.4 and [line 2077 on Codeberg](https://codeberg.org/sarah-quinones/faer/src/commit/0ecd846dc223752fd41e3ea95253b52532156c01/faer/src/linalg/gevd/qz_real/mod.rs#L2077). It dates to [the initial generalized EVD implementation](https://codeberg.org/sarah-quinones/faer/commit/57e25acefbcf2bc6271a0f80406f9ea4a0bc470d).
[Colmat #482](https://github.com/tensor4all/colmat-rs/pull/482) restricts the row rotation to columns `1..`, preserving the first column. The last row of the table isolates that change.

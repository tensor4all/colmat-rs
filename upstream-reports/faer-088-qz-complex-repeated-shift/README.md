# faer-088: the complex QZ returns wrong eigenvalues for pencils with repeated eigenvalues

**What happens:** `generalized_eigen` returns `Ok` with wrong eigenvalues for regular pencils with a repeated eigenvalue. The complex QZ Wilkinson shift computes its discriminant as `t1^2 + ad12*ad21 - ad11*ad22`; at a repeated eigenvalue the true discriminant is zero, but that subtracts O(|lambda|^2) terms, so rounding error becomes an O(sqrt(eps) |lambda|) shift error through the square root and the iteration fails to converge (upstream returns `Ok` anyway because of [faer-083](../faer-083-qz-complex-silent-nonconvergence/)).
**Which input:** 63, 81, 167, 257, 296 and 300 of 300 doubled-eigenvalue pencils `A = N W`, `B = W` (`N` normal, every eigenvalue doubled) at `n = 2, 4, 6, 10, 20, 40`.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and Codeberg `main` at `0ecd846dc223752fd41e3ea95253b52532156c01`, checked on 2026-12-31.
**Added to this list:** 2026-12-31.

## Reproduce

```sh
cargo run --locked
```

The program builds the doubled-eigenvalue pencils, compares the returned eigenvalues with the known spectrum, and exits with status 1 when a pencil is wrong. Output with `faer` 0.24.4:

```text
n =  2: Ok but wrong expected 0  actual 63/300 (errors 0, first seed Some(0))
n =  4: Ok but wrong expected 0  actual 81/300 (errors 0, first seed Some(0))
n =  6: Ok but wrong expected 0  actual 167/300 (errors 0, first seed Some(1))
n = 10: Ok but wrong expected 0  actual 257/300 (errors 0, first seed Some(0))
n = 20: Ok but wrong expected 0  actual 296/300 (errors 0, first seed Some(0))
n = 40: Ok but wrong expected 0  actual 300/300 (errors 0, first seed Some(0))

WRONG
```

The count depends on rounding and can differ on another CPU.

## Cause

Line numbers are those of 0.24.4.

- In `src/linalg/gevd/qz_cplx/mod.rs:312-319` the unblocked complex QZ forms `rtdisc = (t1*t1 + ad12*ad21 - ad11*ad22).sqrt()` and picks the shift from `t1 +/- rtdisc`. At a repeated eigenvalue the discriminant is a difference of O(|lambda|^2) terms whose true value is zero, so the square root amplifies the rounding error.

## How the fork fixed it

The fork forms `abi12 = ad12 - u12*ad11`, `g2 = abi12*ad21`, `x = (ad11 - abi22)/2`, `y = sqrt(x^2 + g2)` with the sign of `y` chosen so `Re(x * conj(y)) >= 0`, and `shift = abi22 - g2/(x + y)` (`shift = abi22` when `g2 == 0`). The blocked path delegates its window shifts to the same unblocked routine, so it takes the fix too. Test: `faer/tests/gevd_520_qz_repeated.rs`, including blocked-path cases with `blocking_threshold = 15` at `n = 40` in `c64` and `c32`. Fork issue: tensor4all/colmat-rs#520.

## Affected versions

Confirmed by running this program on 2026-12-31 on x86_64 Linux (evo, Ryzen AI 9 HX 470, rustc 1.96.0): `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846dc223752fd41e3ea95253b52532156c01` exits 1 with the same output, so it is not fixed there. Older releases and other platforms were not run.

## References

* Fix: [tensor4all/colmat-rs#521](https://github.com/tensor4all/colmat-rs/pull/521) (`382a7d6d`).
* Fork issue: tensor4all/colmat-rs#520.
* Related: [faer-083](../faer-083-qz-complex-silent-nonconvergence/) (the missing `NoConvergence` error). The exceptional shift added for tensor4all/colmat-rs#352 did not remove the stall for repeated eigenvalues.

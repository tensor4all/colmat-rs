# faer-050: Unpivoted QR returns `R = -inf` and `Q = e_0` for a finite column at half `MAX`

**What happens:** `a.qr()` of the 2 x 1 matrix `[0.5 MAX; 0.5 MAX]` returns `Q = [1; 0]` and `R = -inf`, so `Q R` is not `A`. The column is finite, its Euclidean norm `1.271e308` is finite, and the same program at `0.25 MAX` is exact.
**Which input:** a `2 x 1` `f64` matrix whose two entries are `0.5 * f64::MAX`; the `0.25 * f64::MAX` case is the control.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-11-30.

## Reproduce

```sh
cargo run
```

The program factors the `0.25 MAX` control and the `0.5 MAX` case with the public `Mat::qr`, then computes `max |Q R - A| / MAX` so the comparison itself cannot overflow. It exits with status 1 when `R` is not finite or the residual is above `1e-12`.

| input | expected | `faer` 0.24.4 |
|---|---|---|
| `[0.25 MAX; 0.25 MAX]` | `R` finite, `Q R = A` | `Q = [-0.7071; -0.7071]`, `R = -6.3558e307`, residual `2.8e-17` |
| `[0.5 MAX; 0.5 MAX]` | `R` finite (norm `1.2711610061536462e308`), `Q R = A` | **`Q = [1; 0]`, `R = -inf`**, residual `inf` |

The sign of the column of `Q` follows the reflector's sign convention and is not part of the claim; a finite `R` with `Q R = A` is.

## Cause

`qr` builds the reflector in `make_householder_imp` (`src/linalg/householder.rs:80-99` in 0.24.4):

```rust
let norm = head_norm.hypot(&tail_norm);
let ref signed_norm = sign * norm.to_cplx::<T>();
let ref head_with_beta = &*head + signed_norm;
let head_with_beta_inv = head_with_beta.recip();
match input { None => zip!(out).for_each(|unzip!(e)| { *e *= &head_with_beta_inv; }), ... }
*head = -signed_norm;
```

For this column `head_norm = tail_norm = 0.5 * MAX`. `hypot` is `faer_traits::math_utils::hypot` (`faer-traits` 0.24.0, `src/lib.rs:337-352`); its large branch scales both operands by `sqrt(min_positive)`:

```rust
if re_abs > big || im_abs > big {
    ((re * small).abs2() + (im * small).abs2()).sqrt() * big
}
```

With `re = im = 0.5 MAX`, both scaled entries are about `sqrt(MAX)`, so both squares are about `MAX` and their sum overflows before the square root. `norm` is `inf`, the inverse of `head + norm` is zero, the tail is zeroed, and `*head` becomes `-inf`. At `0.25 MAX` the two scaled squares sum below `MAX`, which is why the control is exact.

## How the fork fixed it

`qr_in_place_packed` factors `A` at a power-of-two scale when the largest entry is above a limit, then scales the triangular part `R` back (`faer/src/linalg/qr/no_pivoting/factor.rs:975-1018`). A reflector is invariant under a power-of-two scaling of its column, so `Q` is unchanged and every intermediate stays finite. `make_householder_imp` also forms the reflector on `x / 4` when `|head|` or the tail norm is above `max_positive()` (`= MAX / 4`), and scales `beta`, the reciprocal and `tau` back exactly (`faer/src/linalg/householder.rs:59-160`).

Fork regression tests in `faer/tests/qr_qdwh_near_max.rs` cover the reflector and the trailing update at this scale. `R` entries that are genuinely not representable still overflow, as the exact product would.

## Affected versions

Confirmed by running this program: `faer` 0.24.4.
Not fixed upstream: the same `make_householder_imp` and `hypot` are in upstream `main` at `0ecd846` (2026-10-22), and this program run against a path checkout of `main` exits 1 with the same `R = -inf`. The commits between the 0.24.4 tag and that `main` touch `gevd`, `matmut`, the Krylov operators and `sparse`, not `householder.rs` or the QR factor.

## References

* Fork fix: tensor4all/colmat-rs#303 (merge commit `9cac6b56`), for tensor4all/colmat-rs#265.
* Where it was found: tensor4all/colmat-rs#265, a follow-up to tensor4all/colmat-rs#264.

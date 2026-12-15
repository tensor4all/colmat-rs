// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (tensor4all/colmat-rs#325): Rust translation of LAPACK 3.12.0
// `SRC/ztrsyl.f` (and `ctrsyl.f`), as shipped in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80 (`lapack-netlib/SRC`). The
// arithmetic is identical to Reference-LAPACK 3.12.1 `6ec7f2bc` (verified by
// diff; only the no-op `DLABAD` call and line wrapping differ, and `DLABAD` is
// dropped). Material changes: the four `(TRANA, TRANB)` branches share one
// body, parametrized by the traversal order and by the effective entries
// `op(A)(k, p)` and `op(B)(q, l)` (conjugated transposes for `'C'`), which
// gives LAPACK's `ZDOTU` / `ZDOTC` sums and its `DCONJG` terms;
// `SMIN` is computed from the upper triangle of `A` and `B` only (`ZLANGE`
// would read the strictly lower triangle); `ZLADIV` is `gevd::ladiv`, the port
// of `DLADIV`; the `ZDOT*` sums are scalar loops; the error codes of `INFO < 0`
// are panics. LAPACK's copyright notice and license terms are in `faer/COPYING.
// LAPACK.BSD`, which ships with the crate (see `NOTICE`).
//! complex `?TRSYL`: solves $\mathrm{op}(A) X \pm X \mathrm{op}(B) =
//! \mathrm{scale} \cdot C$ for upper triangular `A` and `B`.
use super::{SylvesterSign, TrsylReport, from_parts};
use crate::internal_prelude::*;
use linalg::gevd::ladiv;

/// `x / y` with LAPACK's `ZLADIV`
pub(super) fn zladiv<T: ComplexField>(x: &T, y: &T) -> T {
	let (re, im) = ladiv(&real(x), &imag(x), &real(y), &imag(y));
	from_parts(re, im)
}

/// the largest modulus of the upper triangle of the square `a`
pub(super) fn triangle_max_norm<T: ComplexField>(a: MatRef<'_, T>) -> T::Real {
	let mut norm = zero::<T::Real>();
	for j in 0..a.ncols() {
		for i in 0..=j {
			let v = abs(&a[(i, j)]);
			if v > norm || v.is_nan() {
				norm = v;
			}
		}
	}
	norm
}

/// `|re| + |im|`
pub(super) fn abs1<T: ComplexField>(x: &T) -> T::Real {
	real(x).abs() + imag(x).abs()
}

/// `op(a)(i, j)`, `op` the conjugate transpose when `trans`
fn op_entry<T: ComplexField>(
	trans: bool,
	a: MatRef<'_, T>,
	i: usize,
	j: usize,
) -> T {
	if trans {
		conj(&a[(j, i)])
	} else {
		a[(i, j)].copy()
	}
}

/// complex `xTRSYL`: `a` (`m x m`) and `b` (`n x n`) are upper triangular,
/// `trans_a` and `trans_b` select `'C'`; `c` is overwritten by `X`
pub(super) fn trsyl_cplx<T: ComplexField>(
	trans_a: bool,
	trans_b: bool,
	sign: SylvesterSign,
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	mut c: MatMut<'_, T>,
) -> TrsylReport<T::Real> {
	crate::assert!(!T::IS_REAL);
	let (m, n) = (c.nrows(), c.ncols());
	crate::assert!(all(
		a.nrows() == m,
		a.ncols() == m,
		b.nrows() == n,
		b.ncols() == n
	));
	let one = one::<T::Real>();
	let mut scale = one.copy();
	let mut near_common = false;
	if m == 0 || n == 0 {
		return TrsylReport { scale, near_common };
	}

	let eps = eps::<T::Real>();
	let smlnum =
		min_positive::<T::Real>() * from_f64::<T::Real>((m * n) as f64) / &eps;
	let bignum = &one / &smlnum;
	let smin = smlnum
		.fmax(&eps * triangle_max_norm(a))
		.fmax(&eps * triangle_max_norm(b));
	let sgn = match sign {
		SylvesterSign::Plus => one.copy(),
		SylvesterSign::Minus => -&one,
	};

	// `L` runs forward unless `op(B)` is transposed, `K` forward when `op(A)`
	// is transposed
	for l in 0..n {
		let l = if trans_b { n - 1 - l } else { l };
		for k in 0..m {
			let k = if trans_a { k } else { m - 1 - k };
			// the sums over the entries of `X` already solved for
			let mut suml = zero::<T>();
			if trans_a {
				for p in 0..k {
					suml = &suml + &op_entry(true, a, k, p) * &c[(p, l)];
				}
			} else {
				for p in k + 1..m {
					suml = &suml + &a[(k, p)] * &c[(p, l)];
				}
			}
			let mut sumr = zero::<T>();
			if trans_b {
				for q in l + 1..n {
					sumr = &sumr + &c[(k, q)] * &op_entry(true, b, q, l);
				}
			} else {
				for q in 0..l {
					sumr = &sumr + &c[(k, q)] * &b[(q, l)];
				}
			}
			let vec = &c[(k, l)] - (suml + mul_real(&sumr, &sgn));
			let mut a11 = op_entry(trans_a, a, k, k)
				+ mul_real(&op_entry(trans_b, b, l, l), &sgn);
			let mut da11 = abs1(&a11);
			if da11 <= smin {
				a11 = from_real::<T>(&smin);
				da11 = smin.copy();
				near_common = true;
			}
			let db = abs1(&vec);
			let mut scaloc = one.copy();
			if da11 < one && db > one && db > &bignum * &da11 {
				scaloc = &one / &db;
			}
			let x = zladiv(&mul_real(&vec, &scaloc), &a11);
			if scaloc != one {
				for j in 0..n {
					for i in 0..m {
						c[(i, j)] = mul_real(&c[(i, j)], &scaloc);
					}
				}
				scale = &scale * &scaloc;
			}
			c[(k, l)] = x;
		}
	}
	TrsylReport { scale, near_common }
}

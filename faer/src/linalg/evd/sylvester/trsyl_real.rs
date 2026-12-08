// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (tensor4all/colmat-rs#325): Rust translation of LAPACK 3.12.0
// `SRC/dtrsyl.f` (and `strsyl.f`), as shipped in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80 (`lapack-netlib/SRC`). The
// arithmetic is identical to Reference-LAPACK 3.12.1 `6ec7f2bc` (verified by
// diff; only the no-op `DLABAD` call and line wrapping differ, and `DLABAD` is
// dropped). Material changes: the four `(TRANA, TRANB)` branches share one
// body, parametrized by the traversal order of the blocks and by the two sums,
// and the case split is on the block sizes; `SMIN` is computed from the upper
// quasi-triangle of `A` and `B` only (so entries below the first subdiagonal,
// which LAPACK's `DLANGE` would read, are never read); the `DDOT` sums are
// scalar loops; `DLASY2` and `DLALN2` are the ports in `lasy2.rs` and
// `laln2.rs`; the error codes of `INFO < 0` are panics. LAPACK's copyright
// notice and license terms are in `faer/COPYING.LAPACK.BSD`, which ships with
// the crate (see `NOTICE`).
//! real `?TRSYL`: solves $\mathrm{op}(A) X \pm X \mathrm{op}(B) =
//! \mathrm{scale} \cdot C$ for upper quasi-triangular `A` and `B`.
use super::laln2::laln2_2x1;
use super::lasy2::lasy2;
use super::{SylvesterSign, TrsylReport};
use crate::internal_prelude::*;

/// the diagonal blocks of an upper quasi-triangular matrix of order `len`, in
/// the order of LAPACK's `KNEXT` / `LNEXT` loops: a nonzero subdiagonal entry
/// opens a `2 x 2` block
pub(super) struct Blocks<'a, T> {
	mat: MatRef<'a, T>,
	len: usize,
	forward: bool,
	// forward: the first index not yet visited; backward: the number of
	// indices not yet visited
	pos: usize,
}

impl<'a, T: RealField> Blocks<'a, T> {
	pub(super) fn new(mat: MatRef<'a, T>, len: usize, forward: bool) -> Self {
		Self {
			mat,
			len,
			forward,
			pos: if forward { 0 } else { len },
		}
	}
}

impl<T: RealField> Iterator for Blocks<'_, T> {
	/// `(first, last)` of the block, `last - first <= 1`
	type Item = (usize, usize);

	fn next(&mut self) -> Option<(usize, usize)> {
		if self.forward {
			if self.pos >= self.len {
				return None;
			}
			let first = self.pos;
			if first + 1 < self.len
				&& self.mat[(first + 1, first)] != zero::<T>()
			{
				self.pos += 2;
				Some((first, first + 1))
			} else {
				self.pos += 1;
				Some((first, first))
			}
		} else {
			if self.pos == 0 {
				return None;
			}
			let last = self.pos - 1;
			if last >= 1 && self.mat[(last, last - 1)] != zero::<T>() {
				self.pos -= 2;
				Some((last - 1, last))
			} else {
				self.pos -= 1;
				Some((last, last))
			}
		}
	}
}

/// the largest absolute value of the upper quasi-triangle of the square `a`
/// (the entries below the first subdiagonal are not read)
pub(super) fn quasi_triangle_max_norm<T: RealField>(a: MatRef<'_, T>) -> T {
	let n = a.nrows();
	let mut norm = zero::<T>();
	for j in 0..n {
		for i in 0..Ord::min(j + 2, n) {
			let v = a[(i, j)].abs();
			if v > norm || v.is_nan() {
				norm = v;
			}
		}
	}
	norm
}

/// `sum_{p > k2} a(kr, p) c(p, l)`, or `sum_{p < k1} a(p, kr) c(p, l)` when
/// `trans`
fn suml<T: RealField>(
	trans: bool,
	a: MatRef<'_, T>,
	c: MatRef<'_, T>,
	kr: usize,
	(k1, k2): (usize, usize),
	l: usize,
) -> T {
	let mut sum = zero::<T>();
	if trans {
		for p in 0..k1 {
			sum = &sum + &a[(p, kr)] * &c[(p, l)];
		}
	} else {
		for p in k2 + 1..a.nrows() {
			sum = &sum + &a[(kr, p)] * &c[(p, l)];
		}
	}
	sum
}

/// `sum_{q < l1} c(kr, q) b(q, lc)`, or `sum_{q > l2} c(kr, q) b(lc, q)` when
/// `trans`
fn sumr<T: RealField>(
	trans: bool,
	b: MatRef<'_, T>,
	c: MatRef<'_, T>,
	kr: usize,
	(l1, l2): (usize, usize),
	lc: usize,
) -> T {
	let mut sum = zero::<T>();
	if trans {
		for q in l2 + 1..b.nrows() {
			sum = &sum + &c[(kr, q)] * &b[(lc, q)];
		}
	} else {
		for q in 0..l1 {
			sum = &sum + &c[(kr, q)] * &b[(q, lc)];
		}
	}
	sum
}

/// `C <- scaloc * C`
fn scale_all<T: RealField>(mut c: MatMut<'_, T>, scaloc: &T) {
	for j in 0..c.ncols() {
		for i in 0..c.nrows() {
			c[(i, j)] = &c[(i, j)] * scaloc;
		}
	}
}

/// real `xTRSYL`: `a` (`m x m`) and `b` (`n x n`) are upper quasi-triangular,
/// `trans_a` and `trans_b` select `'T'`; `c` is overwritten by `X`
pub(super) fn trsyl_real<T: RealField>(
	trans_a: bool,
	trans_b: bool,
	sign: SylvesterSign,
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	mut c: MatMut<'_, T>,
) -> TrsylReport<T> {
	let (m, n) = (c.nrows(), c.ncols());
	crate::assert!(all(
		a.nrows() == m,
		a.ncols() == m,
		b.nrows() == n,
		b.ncols() == n
	));
	let one = one::<T>();
	let mut scale = one.copy();
	let mut near_common = false;
	if m == 0 || n == 0 {
		return TrsylReport { scale, near_common };
	}

	// set constants to control overflow
	let eps = eps::<T>();
	let smlnum = min_positive::<T>() * from_f64::<T>((m * n) as f64) / &eps;
	let bignum = &one / &smlnum;
	let smin = smlnum
		.fmax(&eps * quasi_triangle_max_norm(a))
		.fmax(&eps * quasi_triangle_max_norm(b));
	let sgn = match sign {
		SylvesterSign::Plus => one.copy(),
		SylvesterSign::Minus => -&one,
	};

	// the blocks of `B` run forward unless `op(B)` is transposed, those of `A`
	// forward when `op(A)` is transposed
	for (l1, l2) in Blocks::new(b, n, !trans_b) {
		for (k1, k2) in Blocks::new(a, m, trans_a) {
			let (nk, nl) = (k2 - k1 + 1, l2 - l1 + 1);
			// `C(k, l) - (suml + sgn * sumr)` of the four entries of the block
			let mut vec =
				[[zero::<T>(), zero::<T>()], [zero::<T>(), zero::<T>()]];
			for (i, row) in vec.iter_mut().enumerate().take(nk) {
				for (j, v) in row.iter_mut().enumerate().take(nl) {
					let (kr, lc) = (k1 + i, l1 + j);
					let sl = suml(trans_a, a, c.rb(), kr, (k1, k2), lc);
					let sr = sumr(trans_b, b, c.rb(), kr, (l1, l2), lc);
					*v = &c[(kr, lc)] - (sl + &sgn * sr);
				}
			}
			let mut scaloc = one.copy();
			match (nk, nl) {
				(1, 1) => {
					let mut a11 = &a[(k1, k1)] + &sgn * &b[(l1, l1)];
					let mut da11 = a11.abs();
					if da11 <= smin {
						a11 = smin.copy();
						da11 = smin.copy();
						near_common = true;
					}
					let db = vec[0][0].abs();
					if da11 < one && db > one && db > &bignum * &da11 {
						scaloc = &one / &db;
					}
					let x = (&vec[0][0] * &scaloc) / &a11;
					if scaloc != one {
						scale_all(c.rb_mut(), &scaloc);
						scale = &scale * &scaloc;
					}
					c[(k1, l1)] = x;
				},
				(2, 1) => {
					let r = laln2_2x1(
						trans_a,
						smin.copy(),
						a.submatrix(k1, k1, 2, 2),
						-&sgn * &b[(l1, l1)],
						[vec[0][0].copy(), vec[1][0].copy()],
					);
					near_common |= r.perturbed;
					if r.scale != one {
						scale_all(c.rb_mut(), &r.scale);
						scale = &scale * &r.scale;
					}
					let [x0, x1] = r.x;
					c[(k1, l1)] = x0;
					c[(k2, l1)] = x1;
				},
				(1, 2) => {
					let r = laln2_2x1(
						!trans_b,
						smin.copy(),
						b.submatrix(l1, l1, 2, 2),
						-&sgn * &a[(k1, k1)],
						[&sgn * &vec[0][0], &sgn * &vec[0][1]],
					);
					near_common |= r.perturbed;
					if r.scale != one {
						scale_all(c.rb_mut(), &r.scale);
						scale = &scale * &r.scale;
					}
					let [x0, x1] = r.x;
					c[(k1, l1)] = x0;
					c[(k1, l2)] = x1;
				},
				_ => {
					stack_mat!(rhs, 2, 2, T);
					stack_mat!(x, 2, 2, T);
					for i in 0..2 {
						for j in 0..2 {
							rhs[(i, j)] = vec[i][j].copy();
						}
					}
					let r = lasy2(
						trans_a,
						trans_b,
						sign,
						2,
						2,
						a.submatrix(k1, k1, 2, 2),
						b.submatrix(l1, l1, 2, 2),
						rhs.rb(),
						x.rb_mut(),
					);
					near_common |= r.perturbed;
					if r.scale != one {
						scale_all(c.rb_mut(), &r.scale);
						scale = &scale * &r.scale;
					}
					c[(k1, l1)] = x[(0, 0)].copy();
					c[(k1, l2)] = x[(0, 1)].copy();
					c[(k2, l1)] = x[(1, 0)].copy();
					c[(k2, l2)] = x[(1, 1)].copy();
				},
			}
		}
	}
	TrsylReport { scale, near_common }
}

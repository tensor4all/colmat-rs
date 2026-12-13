// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (tensor4all/colmat-rs#325): Rust translation of LAPACK 3.12.0
// `SRC/dtrsyl3.f` and `SRC/ztrsyl3.f` (and `strsyl3.f`, `ctrsyl3.f`), as
// shipped in OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80
// (`lapack-netlib/SRC`). The arithmetic is identical to Reference-LAPACK 3.12.1
// `6ec7f2bc` (verified by diff; 3.12.1 only adds `LDSWORK = 2` to the workspace
// query). Reference: C. C. Kjelgaard Mikkelsen, M. Schwarz and L. Karlsson,
// "Parallel robust solution of triangular linear systems", Concurrency and
// Computation: Practice and Experience, 2019. Material changes:
// - one generic body for the real and the complex routine, and for the four
//   `(TRANA, TRANB)` branches, which differ only in the traversal order, in the
//   norm stored for `op(A)` and `op(B)` and in the `DGEMM` operands; the
//   diagonal tile solver is a parameter (the ports `trsyl_real` and
//   `trsyl_cplx`);
// - the tile size `NB` is `block_size` (raised to 8) or LAPACK 3.12.0's
//   `ILAENV(1, '?TRSYL')` (`ilaenv.f:487-495`), which is a function of `min(m,
//   n)` and of the scalar kind;
// - the tile boundaries and `SWORK` come from the caller's `MemStack` instead
//   of `IWORK` and `SWORK` arguments, and the workspace-size fallback to
//   `?TRSYL` is dropped;
// - the shift of a tile boundary that would split a real `2 x 2` block
//   (`dtrsyl3.f:319-386`) tests the subdiagonal entry only: `?TRSYL` itself
//   defines a block by a nonzero subdiagonal entry, and LAPACK's test `A(L,
//   L+1) != 0 .AND. A(L+1, L) != 0` would split a block whose superdiagonal
//   entry is zero (the two agree on standardized blocks);
// - the norms of the diagonal tiles of `A` and `B` (`K = L`), which are never
//   used, are not computed (so entries below the first subdiagonal are not
//   read);
// - `DLASCL` with `CFROM = 1` is a plain scaling, and `2.D0**EXPONENT(x)` is
//   computed by comparisons with powers of two.
// LAPACK's copyright notice and license terms are in `faer/COPYING.LAPACK.BSD`,
// which ships with the crate (see `NOTICE`).
//! `?TRSYL3`: the blocked solver of $\mathrm{op}(A) X \pm X \mathrm{op}(B) =
//! \mathrm{scale} \cdot C$ with robust scaling of the tile updates.
use super::larmm::larmm;
use super::{SylvesterSign, TrsylReport};
use crate::internal_prelude::*;
use linalg::matmul::matmul;

/// the tile size: `block_size` raised to 8, or `max(8, ILAENV(1, '?TRSYL',
/// ...))`
pub(super) fn tile_size<T: ComplexField>(
	m: usize,
	n: usize,
	block_size: usize,
) -> usize {
	if block_size != 0 {
		return Ord::max(block_size, 8);
	}
	let k = Ord::min(m, n);
	let nb = if T::IS_REAL {
		(k * 16 / 100).clamp(48, 240)
	} else {
		(k * 8 / 100).clamp(24, 80)
	};
	Ord::max(nb, 8)
}

pub(super) fn tile_counts<T: ComplexField>(
	m: usize,
	n: usize,
	block_size: usize,
) -> (usize, usize, usize) {
	let nb = tile_size::<T>(m, n, block_size);
	(nb, Ord::max(1, m.div_ceil(nb)), Ord::max(1, n.div_ceil(nb)))
}

/// the workspace of [`trsyl3`]: the tile boundaries, and `SWORK`. Empty when
/// either dimension has one tile before the `2 x 2` shift: [`trsyl3`] then
/// hands the problem to the unblocked solver without touching the stack. The
/// shift itself can still reduce a dimension to one tile, but that path runs
/// the blocked loop, so it keeps the reservation.
pub(super) fn trsyl3_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	block_size: usize,
) -> StackReq {
	let (_, nba, nbb) = tile_counts::<T>(m, n, block_size);
	if m == 0 || n == 0 || Ord::min(nba, nbb) == 1 {
		return StackReq::EMPTY;
	}
	StackReq::all_of(&[
		StackReq::new::<usize>(nba + nbb + 2),
		temp_mat_scratch::<T::Real>(Ord::max(nba, nbb), nba + 2 * nbb),
	])
}

/// `2^EXPONENT(x)` of Fortran, i.e. the power of two `p` with `p / 2 <= |x| <
/// p` (1 for zero and for non-finite `x`)
pub(super) fn pow2_exponent<R: RealField>(x: &R) -> R {
	let one = one::<R>();
	let two = from_f64::<R>(2.0);
	let x = x.abs();
	let mut p = one.copy();
	if x == zero::<R>() || !x.is_finite() {
		return p;
	}
	if x >= one {
		while x >= p {
			p = &p * &two;
		}
	} else {
		while x < &p / &two {
			p = &p / &two;
		}
	}
	p
}

/// the partition of `0..len` into `nblocks0` tiles of size `nb`, whose
/// boundaries do not split a real `2 x 2` block; returns the number of tiles
/// (`bounds` has `nblocks0 + 1` entries)
pub(super) fn partition<T: ComplexField>(
	mat: MatRef<'_, T>,
	len: usize,
	nb: usize,
	nblocks0: usize,
	bounds: &mut [usize],
) -> usize {
	for (i, b) in bounds.iter_mut().enumerate().take(nblocks0) {
		*b = i * nb;
	}
	bounds[nblocks0] = len;
	let mut nblocks = nblocks0;
	if T::IS_REAL {
		let mut skip = false;
		for k in 0..nblocks {
			for l in bounds[k]..bounds[k + 1] {
				if skip {
					skip = false;
					continue;
				}
				if l + 1 >= len {
					continue;
				}
				if mat[(l + 1, l)] != zero::<T>() {
					if l + 1 == bounds[k + 1] {
						bounds[k + 1] += 1;
						continue;
					}
					skip = true;
				}
			}
		}
		bounds[nblocks] = len;
		if bounds[nblocks - 1] >= bounds[nblocks] {
			bounds[nblocks - 1] = bounds[nblocks];
			nblocks -= 1;
		}
	}
	nblocks
}

/// `DLANGE('I')`: the largest row sum of the moduli
pub(super) fn norm_inf<T: ComplexField>(a: MatRef<'_, T>) -> T::Real {
	let mut norm = zero::<T::Real>();
	for i in 0..a.nrows() {
		let mut sum = zero::<T::Real>();
		for j in 0..a.ncols() {
			sum = &sum + &abs(&a[(i, j)]);
		}
		if sum > norm || sum.is_nan() {
			norm = sum;
		}
	}
	norm
}

/// `DLANGE('1')`: the largest column sum of the moduli
pub(super) fn norm_one<T: ComplexField>(a: MatRef<'_, T>) -> T::Real {
	let mut norm = zero::<T::Real>();
	for j in 0..a.ncols() {
		let mut sum = zero::<T::Real>();
		for i in 0..a.nrows() {
			sum = &sum + &abs(&a[(i, j)]);
		}
		if sum > norm || sum.is_nan() {
			norm = sum;
		}
	}
	norm
}

/// `block <- s * block`
pub(super) fn scale_block<T: ComplexField>(
	mut block: MatMut<'_, T>,
	s: &T::Real,
) {
	for j in 0..block.ncols() {
		for i in 0..block.nrows() {
			block[(i, j)] = mul_real(&block[(i, j)], s);
		}
	}
}

/// `swork[ll, jj] <- min(bignum, swork[ll, jj] / p)` for the scale matrix (`nba
/// x nbb`)
fn rescale_swork<R: RealField>(
	mut swork: MatMut<'_, R>,
	nba: usize,
	nbb: usize,
	p: &R,
	bignum: &R,
) {
	for jj in 0..nbb {
		for ll in 0..nba {
			swork[(ll, jj)] = bignum.copy().fmin(&swork[(ll, jj)] / p);
		}
	}
}

/// `i` over `lo..hi`, descending when `rev`
fn range_dir(lo: usize, hi: usize, rev: bool) -> impl Iterator<Item = usize> {
	(lo..hi).map(move |i| if rev { hi - 1 - (i - lo) } else { i })
}

/// `?TRSYL3`: `a` (`m x m`) and `b` (`n x n`) are upper (quasi-)triangular,
/// `trans_a` and `trans_b` select `'T'` / `'C'`; `c` is overwritten by `X`.
/// `diag` is `?TRSYL` of one diagonal tile (`op(A)`, `op(B)`, `sign` already
/// bound).
#[allow(clippy::too_many_arguments)]
pub(super) fn trsyl3<T: ComplexField>(
	trans_a: bool,
	trans_b: bool,
	sign: SylvesterSign,
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	mut c: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
	block_size: usize,
	diag: impl Fn(
		MatRef<'_, T>,
		MatRef<'_, T>,
		MatMut<'_, T>,
	) -> TrsylReport<T::Real>,
) -> TrsylReport<T::Real> {
	type R<T> = <T as ComplexField>::Real;
	let (m, n) = (c.nrows(), c.ncols());
	crate::assert!(all(
		a.nrows() == m,
		a.ncols() == m,
		b.nrows() == n,
		b.ncols() == n
	));
	let one = one::<R<T>>();
	let zero = zero::<R<T>>();
	if m == 0 || n == 0 {
		return TrsylReport {
			scale: one,
			near_common: false,
		};
	}
	let (nb, nba0, nbb0) = tile_counts::<T>(m, n, block_size);
	if Ord::min(nba0, nbb0) == 1 {
		return diag(a, b, c);
	}
	let smlnum = min_positive::<R<T>>();
	let bignum = &one / &smlnum;

	let (mut iwork, stack) = stack.make_with(nba0 + nbb0 + 2, |_| 0usize);
	let iwork: &mut [usize] = &mut iwork;
	let (a_bounds, b_bounds) = iwork.split_at_mut(nba0 + 1);
	let nba = partition(a, m, nb, nba0, a_bounds);
	let nbb = partition(b, n, nb, nbb0, b_bounds);
	let (a_bounds, b_bounds) = (&*a_bounds, &*b_bounds);

	let (swork, _) = temp_mat_zeroed::<R<T>, _, _>(
		Ord::max(nba0, nbb0),
		nba0 + 2 * nbb0,
		stack,
	);
	let mut swork = swork;
	let mut swork = swork.as_mat_mut();
	for l in 0..nbb {
		for k in 0..nba {
			swork[(k, l)] = one.copy();
		}
	}
	let mut buf = one.copy();
	let awrk = nbb;
	let bwrk = nbb + nba;
	// the norms of the off-diagonal tiles of `op(A)` and `op(B)`; the diagonal
	// tiles' are unused
	for k in 0..nba {
		for l in k + 1..nba {
			let tile = a.submatrix(
				a_bounds[k],
				a_bounds[l],
				a_bounds[k + 1] - a_bounds[k],
				a_bounds[l + 1] - a_bounds[l],
			);
			if !trans_a {
				swork[(k, awrk + l)] = norm_inf(tile);
			} else {
				swork[(l, awrk + k)] = norm_one(tile);
			}
		}
	}
	for k in 0..nbb {
		for l in k + 1..nbb {
			let tile = b.submatrix(
				b_bounds[k],
				b_bounds[l],
				b_bounds[k + 1] - b_bounds[k],
				b_bounds[l + 1] - b_bounds[l],
			);
			if !trans_b {
				swork[(k, bwrk + l)] = norm_inf(tile);
			} else {
				swork[(l, bwrk + k)] = norm_one(tile);
			}
		}
	}
	let sgn = match sign {
		SylvesterSign::Plus => one.copy(),
		SylvesterSign::Minus => -&one,
	};
	let mut near_common = false;

	// `K` runs forward when `op(A)` is transposed, `L` forward unless `op(B)`
	// is
	for l in range_dir(0, nbb, trans_b) {
		let (l1, l2) = (b_bounds[l], b_bounds[l + 1]);
		for k in range_dir(0, nba, !trans_a) {
			let (k1, k2) = (a_bounds[k], a_bounds[k + 1]);
			let rep = diag(
				a.submatrix(k1, k1, k2 - k1, k2 - k1),
				b.submatrix(l1, l1, l2 - l1, l2 - l1),
				c.rb_mut().submatrix_mut(k1, l1, k2 - k1, l2 - l1),
			);
			near_common |= rep.near_common;
			let scaloc = rep.scale;
			if &scaloc * &swork[(k, l)] == zero {
				if scaloc == zero {
					buf = zero.copy();
				} else {
					buf = &buf * pow2_exponent(&scaloc);
				}
				rescale_swork(
					swork.rb_mut(),
					nba,
					nbb,
					&pow2_exponent(&scaloc),
					&bignum,
				);
			}
			swork[(k, l)] = &scaloc * &swork[(k, l)];
			let mut xnrm = norm_inf(c.rb().submatrix(k1, l1, k2 - k1, l2 - l1));

			// update the tiles of the block column `L` that depend on `X(K, L)`
			let (i_lo, i_hi) = if trans_a { (k + 1, nba) } else { (0, k) };
			for i in range_dir(i_lo, i_hi, !trans_a) {
				let (i1, i2) = (a_bounds[i], a_bounds[i + 1]);
				let mut cnrm =
					norm_inf(c.rb().submatrix(i1, l1, i2 - i1, l2 - l1));
				let mut scamin =
					swork[(i, l)].copy().fmin(swork[(k, l)].copy());
				cnrm = &cnrm * (&scamin / &swork[(i, l)]);
				xnrm = &xnrm * (&scamin / &swork[(k, l)]);
				let anrm = swork[(i, awrk + k)].copy();
				let mut scaloc = larmm(anrm, xnrm.copy(), cnrm.copy());
				if &scaloc * &scamin == zero {
					let p = pow2_exponent(&scaloc);
					buf = &buf * &p;
					rescale_swork(swork.rb_mut(), nba, nbb, &p, &bignum);
					scamin = &scamin / &p;
					scaloc = &scaloc / &p;
				}
				xnrm = &xnrm * &scaloc;
				let scal = (&scamin / &swork[(k, l)]) * &scaloc;
				if scal != one {
					scale_block(
						c.rb_mut().submatrix_mut(k1, l1, k2 - k1, l2 - l1),
						&scal,
					);
				}
				let scal = (&scamin / &swork[(i, l)]) * &scaloc;
				if scal != one {
					scale_block(
						c.rb_mut().submatrix_mut(i1, l1, i2 - i1, l2 - l1),
						&scal,
					);
				}
				swork[(k, l)] = &scamin * &scaloc;
				swork[(i, l)] = &scamin * &scaloc;
				// C(I, L) -= op(A)(I, K) C(K, L); the tiles are disjoint row
				// ranges
				let (top, bottom) = if i1 >= k2 {
					c.rb_mut().split_at_row_mut(k2)
				} else {
					c.rb_mut().split_at_row_mut(i2)
				};
				let (src, dst) = if i1 >= k2 {
					(
						top.into_const().submatrix(k1, l1, k2 - k1, l2 - l1),
						bottom.submatrix_mut(i1 - k2, l1, i2 - i1, l2 - l1),
					)
				} else {
					(
						bottom.into_const().submatrix(
							k1 - i2,
							l1,
							k2 - k1,
							l2 - l1,
						),
						top.submatrix_mut(i1, l1, i2 - i1, l2 - l1),
					)
				};
				if trans_a {
					matmul(
						dst,
						Accum::Add,
						a.submatrix(k1, i1, k2 - k1, i2 - i1).adjoint(),
						src,
						-self::one::<T>(),
						par.reborrow(),
					);
				} else {
					matmul(
						dst,
						Accum::Add,
						a.submatrix(i1, k1, i2 - i1, k2 - k1),
						src,
						-self::one::<T>(),
						par.reborrow(),
					);
				}
			}

			// update the tiles of the block row `K` that depend on `X(K, L)`
			let (j_lo, j_hi) = if trans_b { (0, l) } else { (l + 1, nbb) };
			for j in range_dir(j_lo, j_hi, false) {
				let (j1, j2) = (b_bounds[j], b_bounds[j + 1]);
				let mut cnrm =
					norm_inf(c.rb().submatrix(k1, j1, k2 - k1, j2 - j1));
				let mut scamin =
					swork[(k, j)].copy().fmin(swork[(k, l)].copy());
				cnrm = &cnrm * (&scamin / &swork[(k, j)]);
				xnrm = &xnrm * (&scamin / &swork[(k, l)]);
				let bnrm = swork[(l, bwrk + j)].copy();
				let mut scaloc = larmm(bnrm, xnrm.copy(), cnrm.copy());
				if &scaloc * &scamin == zero {
					let p = pow2_exponent(&scaloc);
					buf = &buf * &p;
					rescale_swork(swork.rb_mut(), nba, nbb, &p, &bignum);
					scamin = &scamin / &p;
					scaloc = &scaloc / &p;
				}
				xnrm = &xnrm * &scaloc;
				let scal = (&scamin / &swork[(k, l)]) * &scaloc;
				if scal != one {
					scale_block(
						c.rb_mut().submatrix_mut(k1, l1, k2 - k1, l2 - l1),
						&scal,
					);
				}
				let scal = (&scamin / &swork[(k, j)]) * &scaloc;
				if scal != one {
					scale_block(
						c.rb_mut().submatrix_mut(k1, j1, k2 - k1, j2 - j1),
						&scal,
					);
				}
				swork[(k, l)] = &scamin * &scaloc;
				swork[(k, j)] = &scamin * &scaloc;
				// C(K, J) -= sgn C(K, L) op(B)(L, J); the tiles are disjoint
				// column ranges
				let (left, right) = if j1 >= l2 {
					c.rb_mut().split_at_col_mut(l2)
				} else {
					c.rb_mut().split_at_col_mut(j2)
				};
				let (src, dst) = if j1 >= l2 {
					(
						left.into_const().submatrix(k1, l1, k2 - k1, l2 - l1),
						right.submatrix_mut(k1, j1 - l2, k2 - k1, j2 - j1),
					)
				} else {
					(
						right.into_const().submatrix(
							k1,
							l1 - j2,
							k2 - k1,
							l2 - l1,
						),
						left.submatrix_mut(k1, j1, k2 - k1, j2 - j1),
					)
				};
				let alpha = from_real::<T>(&-&sgn);
				if trans_b {
					matmul(
						dst,
						Accum::Add,
						src,
						b.submatrix(j1, l1, j2 - j1, l2 - l1).adjoint(),
						alpha,
						par.reborrow(),
					);
				} else {
					matmul(
						dst,
						Accum::Add,
						src,
						b.submatrix(l1, j1, l2 - l1, j2 - j1),
						alpha,
						par.reborrow(),
					);
				}
			}
		}
	}

	// consolidation: the minimum scale, the per-tile rescaling, the `BUF`
	// back-scaling
	let mut scale = swork[(0, 0)].copy();
	for k in 0..nba {
		for l in 0..nbb {
			scale = scale.fmin(swork[(k, l)].copy());
		}
	}
	if scale == zero {
		return TrsylReport {
			scale: zero,
			near_common,
		};
	}
	for k in 0..nba {
		let (k1, k2) = (a_bounds[k], a_bounds[k + 1]);
		for l in 0..nbb {
			let (l1, l2) = (b_bounds[l], b_bounds[l + 1]);
			let scal = &scale / &swork[(k, l)];
			if scal != one {
				scale_block(
					c.rb_mut().submatrix_mut(k1, l1, k2 - k1, l2 - l1),
					&scal,
				);
			}
		}
	}
	if buf != one && buf > zero {
		let scaloc = (&scale / &smlnum).fmin(&one / &buf);
		buf = &buf * &scaloc;
		scale = &scale / &scaloc;
	}
	if buf != one && buf > zero {
		// the real routine starts from `C(1, 1)` itself, the complex one from
		// its largest part
		let largest = |x: &T| real(x).abs().fmax(imag(x).abs());
		let mut scal = if T::IS_REAL {
			real(&c[(0, 0)])
		} else {
			largest(&c[(0, 0)])
		};
		for l in 0..n {
			for k in 0..m {
				scal = scal.fmax(largest(&c[(k, l)]));
			}
		}
		let scaloc = (&bignum / &scal).fmin(&one / &buf);
		buf = &buf * &scaloc;
		scale_block(c.rb_mut(), &scaloc);
	}
	TrsylReport {
		scale: scale * buf,
		near_common,
	}
}

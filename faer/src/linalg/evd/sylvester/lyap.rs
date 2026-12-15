// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// One-triangle Hermitian / symmetric continuous Lyapunov kernels
// (tensor4all/colmat-rs#325): solves T Y + Y T^H = scale * C for upper
// (quasi-)triangular T and Hermitian C, reading only the upper triangle of C
// (and ignoring imaginary parts on the diagonal of C) and mirroring the solved
// upper triangle into the lower triangle so Y == Y^H bit for bit.
//
// The unblocked kernels mirror the overflow-protection and perturbation logic
// of `trsyl_real.rs` / `trsyl_cplx.rs`, with a direct 3x3 complete-pivoting
// solver for symmetric 2x2 real diagonal blocks. The blocked kernel `lyap3`
// mirrors `trsyl3.rs` restricted to the upper triangle of tiles (diagonal
// tiles solved by the unblocked Hermitian Lyapunov kernel, strictly upper
// tiles solved by `?TRSYL`, updates restricted to the upper triangle).
//! one-triangle Hermitian / symmetric continuous Lyapunov kernels:
//! $T Y + Y T^H = \mathrm{scale} \cdot C$ for upper (quasi-)triangular $T$.
use super::laln2::laln2_2x1;
use super::larmm::larmm;
use super::lasy2::lasy2;
use super::trsyl_cplx::{abs1, triangle_max_norm, zladiv};
use super::trsyl_real::{Blocks, quasi_triangle_max_norm};
use super::trsyl3::{
	norm_inf, norm_one, partition, pow2_exponent, scale_block, tile_counts,
};
use super::{SylvesterSign, TrsylReport};
use crate::internal_prelude::*;
use linalg::matmul::matmul;
use linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};

/// mirrors the upper triangle of square `c` into its lower triangle via
/// conjugation and zeros the imaginary parts of the diagonal so `c == c^H`
/// bit for bit
pub(super) fn mirror_upper_to_lower<T: ComplexField>(mut c: MatMut<'_, T>) {
	let n = c.nrows();
	for j in 0..n {
		for i in 0..j {
			c[(j, i)] = conj(&c[(i, j)]);
		}
		if !T::IS_REAL {
			let re = real(&c[(j, j)]);
			c[(j, j)] = from_real::<T>(&re);
		}
	}
}

/// `c_upper <- s * c_upper` (never touches or reads the strict lower triangle)
fn scale_upper<T: ComplexField>(mut c: MatMut<'_, T>, s: &T::Real) {
	let n = c.nrows();
	for j in 0..n {
		for i in 0..=j {
			c[(i, j)] = mul_real(&c[(i, j)], s);
		}
	}
}

/// infinity norm of a Hermitian matrix stored in the upper triangle of square
/// `a` (strict lower triangle is not read; diagonal imaginary parts ignored)
fn norm_inf_hermitian_upper<T: ComplexField>(a: MatRef<'_, T>) -> T::Real {
	let n = a.nrows();
	let mut norm = zero::<T::Real>();
	for i in 0..n {
		let mut sum = zero::<T::Real>();
		for j in 0..i {
			sum = &sum + &abs(&a[(j, i)]);
		}
		sum = &sum + &real(&a[(i, i)]).abs();
		for j in i + 1..n {
			sum = &sum + &abs(&a[(i, j)]);
		}
		if sum > norm || sum.is_nan() {
			norm = sum;
		}
	}
	norm
}

/// `swork[k, l] <- min(bignum, swork[k, l] / p)` for the upper triangle
/// `0 <= k <= l < nt`
fn rescale_swork_upper<R: RealField>(
	mut swork: MatMut<'_, R>,
	nt: usize,
	p: &R,
	bignum: &R,
) {
	for l in 0..nt {
		for k in 0..=l {
			swork[(k, l)] = bignum.copy().fmin(&swork[(k, l)] / p);
		}
	}
}

/// solves the symmetric $2 \times 2$ real Lyapunov equation
/// $T Y + Y T^T = \mathrm{scale} \cdot R$ for symmetric
/// $Y = [[y_{00}, y_{01}], [y_{01}, y_{11}]]$ and symmetric
/// $R = [[r_{00}, r_{01}], [r_{01}, r_{11}]]$ via the exact $3 \times 3$ system
/// with complete pivoting, `smin` perturbation and overflow scaling.
///
/// `r00`, `r01` and `r11` are the *halved* right-hand sides, i.e. the
/// $3 \times 3$ system is the original $T Y + Y T^T = R$ with every row
/// divided by two:
/// ```text
///      t00 * y00 +      t01 * y01              = r00
/// (t10/2) * y00 + ((t00+t11)/2) * y01 + (t01/2) * y11 = r01
///      t10 * y01 +      t11 * y11              = r11
/// ```
/// Halving the rows (and their right-hand sides) is the same equation, but
/// no coefficient is ever formed as `2*t` and no accumulated right-hand side
/// is doubled, so the construction cannot overflow for a finite `t`/`r`.
/// The whole system is further scaled by a power of two so that the largest
/// entry stays below `bignum/32`; scaling both sides leaves `Y` unchanged and
/// keeps the elimination free of intermediate overflow.
#[allow(clippy::needless_range_loop)]
fn solve_sym_2x2<T: RealField>(
	t: MatRef<'_, T>,
	r00: T,
	r01: T,
	r11: T,
) -> ([T; 3], T, bool) {
	let one = one::<T>();
	let half = from_f64::<T>(0.5);
	let zero = zero::<T>();
	let eight = from_f64::<T>(8.0);
	let inv32 = from_f64::<T>(1.0 / 32.0);
	let eps = eps::<T>();
	let min_pos = min_positive::<T>();
	let smlnum = &min_pos / &eps;
	// `1 / (8 * min_positive) == MAX / 32`: scaling by `1/32` keeps every
	// entry below this threshold so 3x3 complete-pivoting elimination
	// (growth <= 4) cannot overflow, and `1 / m[k][k]` stays normal.
	let safe_max = &one / (&eight * &min_pos);

	let mut t00 = t[(0, 0)].copy();
	let mut t01 = t[(0, 1)].copy();
	let mut t10 = t[(1, 0)].copy();
	let mut t11 = t[(1, 1)].copy();
	let mut btmp = [r00, r01, r11];
	let mut tmax = t00.abs().fmax(t01.abs()).fmax(t10.abs()).fmax(t11.abs());
	let mut t_scale = one.copy();
	if tmax > safe_max {
		t_scale = inv32.copy();
		t00 = &t00 * &t_scale;
		t01 = &t01 * &t_scale;
		t10 = &t10 * &t_scale;
		t11 = &t11 * &t_scale;
		for v in btmp.iter_mut() {
			*v = &*v * &t_scale;
		}
		tmax = &tmax * &t_scale;
	}
	// Pre-scale `btmp` alone when only the RHS is huge (avoiding underflow of
	// tiny `T`) and fold `pre_scale` into the returned `scale`.
	let mut pre_scale = one.copy();
	let bmax = btmp[0].abs().fmax(btmp[1].abs()).fmax(btmp[2].abs());
	if bmax > safe_max {
		pre_scale = inv32.copy();
		for v in btmp.iter_mut() {
			*v = &*v * &pre_scale;
		}
	}

	// `smin` is the perturbation floor of the unscaled system, carried through
	// the same `t_scale/2` scaling as the system itself.
	let smin = (&(&eps * &tmax) * &half).fmax(&(&t_scale * &smlnum) * &half);

	let mut m = [
		[t00.copy(), t01.copy(), zero.copy()],
		[
			&t10 * &half,
			&(&t00 * &half) + &(&t11 * &half),
			&t01 * &half,
		],
		[zero.copy(), t10, t11],
	];
	let mut jpiv = [0usize; 3];
	let mut perturbed = false;

	for i in 0..2 {
		let mut xmax = zero.copy();
		let (mut ipsv, mut jpsv) = (i, i);
		for ip in i..3 {
			for jp in i..3 {
				if m[ip][jp].abs() >= xmax {
					xmax = m[ip][jp].abs();
					ipsv = ip;
					jpsv = jp;
				}
			}
		}
		if ipsv != i {
			m.swap(ipsv, i);
			btmp.swap(i, ipsv);
		}
		if jpsv != i {
			for row in m.iter_mut() {
				row.swap(jpsv, i);
			}
		}
		jpiv[i] = jpsv;
		if m[i][i].abs() < smin {
			perturbed = true;
			m[i][i] = smin.copy();
		}
		for j in i + 1..3 {
			m[j][i] = &m[j][i] / &m[i][i];
			btmp[j] = &btmp[j] - &m[j][i] * &btmp[i];
			for k in i + 1..3 {
				m[j][k] = &m[j][k] - &m[j][i] * &m[i][k];
			}
		}
	}
	if m[2][2].abs() < smin {
		perturbed = true;
		m[2][2] = smin.copy();
	}

	let mut post_scale = one.copy();
	let eight_smlnum = &eight * &smlnum;
	for i in 0..3 {
		let dm = m[i][i].abs();
		let db = btmp[i].abs();
		if dm < one && &eight_smlnum * &db > dm {
			let s = &dm / (&eight_smlnum * &db);
			post_scale = post_scale.fmin(s);
		}
	}
	if post_scale != one {
		for v in btmp.iter_mut() {
			*v = &*v * &post_scale;
		}
	}
	let scale = &pre_scale * &post_scale;

	let mut tmp = [zero.copy(), zero.copy(), zero];
	for k in (0..3).rev() {
		let temp = &one / &m[k][k];
		tmp[k] = &btmp[k] * &temp;
		for j in k + 1..3 {
			tmp[k] = &tmp[k] - (&temp * &m[k][j]) * &tmp[j];
		}
	}
	for i in (0..2).rev() {
		if jpiv[i] != i {
			tmp.swap(i, jpiv[i]);
		}
	}
	(tmp, scale, perturbed)
}

/// Returns `max(|re|, |im|)` of a complex scalar (always finite for finite
/// inputs, unlike `|re| + |im|`).
fn max_comp<T: ComplexField>(x: &T) -> T::Real {
	real(x).abs().fmax(imag(x).abs())
}

/// Returns a power-of-two scale factor `s` in `(0, 1]` such that
/// `n_terms * tmax * (s * cmax) <= safe_sum` without overflowing any
/// intermediate product. Returns `1` when no overflow is possible.
fn mul_sum_scale<R: RealField>(
	tmax: &R,
	cmax: &R,
	n_terms: usize,
	safe_sum: &R,
) -> R {
	let one = one::<R>();
	let zero = zero::<R>();
	if n_terms == 0
		|| *tmax == zero
		|| *cmax == zero
		|| !tmax.is_finite()
		|| !cmax.is_finite()
	{
		return one;
	}
	let half = from_f64::<R>(0.5);
	let lim = safe_sum / &from_f64::<R>(n_terms as f64);
	if *tmax <= one {
		let mut prod = tmax * cmax;
		if prod <= lim {
			return one;
		}
		let mut s = one;
		while prod > lim {
			let next_s = &s * &half;
			if next_s == zero {
				break;
			}
			s = next_s;
			prod = &prod * &half;
		}
		s
	} else {
		let lim_c = &lim / tmax;
		if *cmax <= lim_c {
			return one;
		}
		let mut s = one;
		let mut sc = cmax.copy();
		while sc > lim_c {
			let next_s = &s * &half;
			if next_s == zero {
				break;
			}
			s = next_s;
			sc = &sc * &half;
		}
		s
	}
}

/// unblocked one-triangle real quasi-triangular symmetric Lyapunov solver:
/// solves $T Y + Y T^T = \mathrm{scale} \cdot C$ reading only the upper
/// triangle of `c` (and the upper quasi-triangle of `t`) and mirroring the
/// solved upper triangle into the lower triangle so `c == c^T` bit for bit.
pub(super) fn lyap_real<T: RealField>(
	t: MatRef<'_, T>,
	mut c: MatMut<'_, T>,
) -> TrsylReport<T> {
	let n = c.nrows();
	crate::assert!(all(c.ncols() == n, t.nrows() == n, t.ncols() == n));
	let one = one::<T>();
	let mut scale = one.copy();
	let mut near_common = false;
	if n == 0 {
		return TrsylReport { scale, near_common };
	}

	let two = from_f64::<T>(2.0);
	let four = from_f64::<T>(4.0);
	let half = from_f64::<T>(0.5);
	let quarter = from_f64::<T>(0.25);
	let eps = eps::<T>();
	let min_pos = min_positive::<T>();
	let smlnum = &min_pos * &from_f64::<T>((n * n) as f64) / &eps;
	let bignum = &one / &smlnum;
	let safe_sum = &one / (&four * &min_pos);
	let smin = smlnum.fmax(&eps * quasi_triangle_max_norm(t));

	for (l1, l2) in Blocks::new(t, n, false) {
		for (k1, k2) in Blocks::new(t, l2 + 1, false) {
			let (nk, nl) = (k2 - k1 + 1, l2 - l1 + 1);
			if k1 == l1 {
				// diagonal block: solve symmetrically in the upper triangle
				if nk == 1 {
					let mut tmax = zero::<T>();
					let mut cmax = zero::<T>();
					for p in k1 + 1..n {
						tmax = tmax.fmax(t[(k1, p)].abs());
						cmax = cmax.fmax(c[(k1, p)].abs());
					}
					let mul_scale =
						mul_sum_scale(&tmax, &cmax, n - (k1 + 1), &safe_sum);
					if mul_scale != one {
						scale_upper(c.rb_mut(), &mul_scale);
						scale = &scale * &mul_scale;
					}
					let mut sum = zero::<T>();
					for p in k1 + 1..n {
						sum = &sum + &t[(k1, p)] * &c[(k1, p)];
					}
					// Prefer the unhalved equation `2*t*y = c - 2*sum` so a
					// subnormal RHS is never flushed to zero; fall back to the
					// halved equation `t*y = c/2 - sum` only when doubling `t`
					// or `sum`, or forming the unhalved RHS, overflows.
					let two_t = &two * &t[(k1, k1)];
					let two_sum = &two * &sum;
					let rhs_unhalved = &c[(k1, k1)] - &two_sum;
					let (mut a11, rhs, eff_smin, scaloc_pre) = if two_t
						.is_finite()
						&& two_sum.is_finite()
						&& rhs_unhalved.is_finite()
					{
						(two_t, rhs_unhalved, smin.copy(), one.copy())
					} else {
						let half_c = &c[(k1, k1)] * &half;
						let mut r = &half_c - &sum;
						let mut sp = one.copy();
						if !r.is_finite()
							&& c[(k1, k1)].is_finite()
							&& sum.is_finite()
						{
							sp = half.copy();
							r = &half * &half_c - &half * &sum;
						}
						(t[(k1, k1)].copy(), r, &half * &smin, sp)
					};
					let mut da11 = a11.abs();
					if da11 <= eff_smin {
						a11 = eff_smin.copy();
						da11 = eff_smin;
						near_common = true;
					}
					let db = rhs.abs();
					let mut scaloc = one.copy();
					if da11 < one && db > one && db > &bignum * &da11 {
						scaloc = &one / &db;
					}
					let x = (&rhs * &scaloc) / &a11;
					let scaloc_total = &scaloc_pre * &scaloc;
					if scaloc_total != one {
						scale_upper(c.rb_mut(), &scaloc_total);
						scale = &scale * &scaloc_total;
					}
					c[(k1, k1)] = x;
				} else {
					let mut tmax = zero::<T>();
					let mut cmax = zero::<T>();
					for p in k2 + 1..n {
						tmax =
							tmax.fmax(t[(k1, p)].abs()).fmax(t[(k2, p)].abs());
						cmax =
							cmax.fmax(c[(k1, p)].abs()).fmax(c[(k2, p)].abs());
					}
					let mul_scale =
						mul_sum_scale(&tmax, &cmax, n - (k2 + 1), &safe_sum);
					if mul_scale != one {
						scale_upper(c.rb_mut(), &mul_scale);
						scale = &scale * &mul_scale;
					}
					let mut s = [
						[zero::<T>(), zero::<T>()],
						[zero::<T>(), zero::<T>()],
					];
					for p in k2 + 1..n {
						let t0 = &t[(k1, p)];
						let t1 = &t[(k2, p)];
						let c0 = &c[(k1, p)];
						let c1 = &c[(k2, p)];
						s[0][0] = &s[0][0] + t0 * c0;
						s[0][1] = &s[0][1] + t0 * c1;
						s[1][0] = &s[1][0] + t1 * c0;
						s[1][1] = &s[1][1] + t1 * c1;
					}
					let rhs_max = c[(k1, k1)]
						.abs()
						.fmax(c[(k1, k2)].abs())
						.fmax(c[(k2, k2)].abs())
						.fmax(s[0][0].abs())
						.fmax(s[0][1].abs())
						.fmax(s[1][0].abs())
						.fmax(s[1][1].abs());
					let tiny_thresh = &min_pos / &eps;
					let tiny_rhs = rhs_max <= tiny_thresh;
					let inv_eps = &one / &eps;
					let tiny_up = &inv_eps * &inv_eps;
					let (r00, r01, r11, scaloc_pre) = if tiny_rhs {
						// Lift subnormal / tiny RHS into the normal range
						// without halving so neither `c * 0.5` nor the
						// elimination multipliers inside `solve_sym_2x2` can
						// flush it to zero; `solve_sym_2x2` solves the halved
						// 3x3 system, so we undo `2 * tiny_up` below.
						let r00 = &c[(k1, k1)] * &tiny_up
							- (&s[0][0] * &tiny_up + &s[0][0] * &tiny_up);
						let r01 = (&c[(k1, k2)] * &tiny_up
							- &s[0][1] * &tiny_up)
							- &s[1][0] * &tiny_up;
						let r11 = &c[(k2, k2)] * &tiny_up
							- (&s[1][1] * &tiny_up + &s[1][1] * &tiny_up);
						(r00, r01, r11, one.copy())
					} else {
						// Halved right-hand sides; see `solve_sym_2x2`. The
						// sums are halved term by term so `s01 + s10` cannot
						// overflow before the division.
						let mut r00 = &c[(k1, k1)] * &half - &s[0][0];
						let mut r01 = &c[(k1, k2)] * &half
							- &s[0][1] * &half - &s[1][0] * &half;
						let mut r11 = &c[(k2, k2)] * &half - &s[1][1];
						let mut sp = one.copy();
						if !(r00.is_finite()
							&& r01.is_finite() && r11.is_finite())
							&& c[(k1, k1)].is_finite()
							&& c[(k1, k2)].is_finite()
							&& c[(k2, k2)].is_finite()
							&& s[0][0].is_finite()
							&& s[0][1].is_finite()
							&& s[1][0].is_finite()
							&& s[1][1].is_finite()
						{
							sp = half.copy();
							r00 = &quarter * &c[(k1, k1)] - &half * &s[0][0];
							r01 = &quarter * &c[(k1, k2)]
								- (&quarter * &s[0][1] + &quarter * &s[1][0]);
							r11 = &quarter * &c[(k2, k2)] - &half * &s[1][1];
						}
						(r00, r01, r11, sp)
					};
					let ([mut y00, mut y01, mut y11], scaloc, perturbed) =
						solve_sym_2x2(t.submatrix(k1, k1, 2, 2), r00, r01, r11);
					if tiny_rhs {
						let tiny_down = &half * (&eps * &eps);
						y00 = &y00 * &tiny_down;
						y01 = &y01 * &tiny_down;
						y11 = &y11 * &tiny_down;
					}
					near_common |= perturbed;
					let scaloc_total = &scaloc_pre * &scaloc;
					if scaloc_total != one {
						scale_upper(c.rb_mut(), &scaloc_total);
						scale = &scale * &scaloc_total;
					}
					c[(k1, k1)] = y00;
					c[(k1, k2)] = y01;
					c[(k2, k2)] = y11;
				}
				continue;
			}

			// strictly upper-triangular block (`k2 < l1`): read Y from upper
			// triangle only
			let mut tmax = zero::<T>();
			let mut cmax = zero::<T>();
			for i in 0..nk {
				for j in 0..nl {
					let (kr, lc) = (k1 + i, l1 + j);
					for p in k2 + 1..=lc {
						tmax = tmax.fmax(t[(kr, p)].abs());
						cmax = cmax.fmax(c[(p, lc)].abs());
					}
					for p in lc + 1..n {
						tmax = tmax.fmax(t[(kr, p)].abs());
						cmax = cmax.fmax(c[(lc, p)].abs());
					}
					for q in l2 + 1..n {
						cmax = cmax.fmax(c[(kr, q)].abs());
						tmax = tmax.fmax(t[(lc, q)].abs());
					}
				}
			}
			let n_terms = (n - (k2 + 1)) + (n - (l2 + 1));
			let mul_scale = mul_sum_scale(&tmax, &cmax, n_terms, &safe_sum);
			if mul_scale != one {
				scale_upper(c.rb_mut(), &mul_scale);
				scale = &scale * &mul_scale;
			}
			let mut vec =
				[[zero::<T>(), zero::<T>()], [zero::<T>(), zero::<T>()]];
			let mut sl_arr =
				[[zero::<T>(), zero::<T>()], [zero::<T>(), zero::<T>()]];
			let mut sr_arr =
				[[zero::<T>(), zero::<T>()], [zero::<T>(), zero::<T>()]];
			let mut rhs_overflow = false;
			let mut inputs_finite = true;
			for i in 0..nk {
				for j in 0..nl {
					let (kr, lc) = (k1 + i, l1 + j);
					let mut sl = zero::<T>();
					for p in k2 + 1..=lc {
						sl = &sl + &t[(kr, p)] * &c[(p, lc)];
					}
					for p in lc + 1..n {
						sl = &sl + &t[(kr, p)] * &c[(lc, p)];
					}
					let mut sr = zero::<T>();
					for q in l2 + 1..n {
						sr = &sr + &c[(kr, q)] * &t[(lc, q)];
					}
					let v = &c[(kr, lc)] - (&sl + &sr);
					inputs_finite &= c[(kr, lc)].is_finite()
						&& sl.is_finite() && sr.is_finite();
					rhs_overflow |= !v.is_finite();
					sl_arr[i][j] = sl;
					sr_arr[i][j] = sr;
					vec[i][j] = v;
				}
			}
			let mut rhs_scale = one.copy();
			if rhs_overflow && inputs_finite {
				rhs_scale = quarter.copy();
				for i in 0..nk {
					for j in 0..nl {
						let (kr, lc) = (k1 + i, l1 + j);
						vec[i][j] = (&quarter * &c[(kr, lc)]
							- &quarter * &sl_arr[i][j])
							- &quarter * &sr_arr[i][j];
					}
				}
			}

			match (nk, nl) {
				(1, 1) => {
					let mut a11 = &t[(k1, k1)] + &t[(l1, l1)];
					let mut rhs = vec[0][0].copy();
					let mut eff_smin = smin.copy();
					if !a11.is_finite() {
						a11 = &half * &t[(k1, k1)] + &half * &t[(l1, l1)];
						rhs = &half * &rhs;
						eff_smin = &half * &smin;
					}
					let mut da11 = a11.abs();
					if da11 <= eff_smin {
						a11 = eff_smin.copy();
						da11 = eff_smin;
						near_common = true;
					}
					let db = rhs.abs();
					let mut scaloc = one.copy();
					if da11 < one && db > one && db > &bignum * &da11 {
						scaloc = &one / &db;
					}
					let x = (&rhs * &scaloc) / &a11;
					let scaloc_total = &rhs_scale * &scaloc;
					if scaloc_total != one {
						scale_upper(c.rb_mut(), &scaloc_total);
						scale = &scale * &scaloc_total;
					}
					c[(k1, l1)] = x;
				},
				(2, 1) => {
					let r = laln2_2x1(
						false,
						smin.copy(),
						t.submatrix(k1, k1, 2, 2),
						-&t[(l1, l1)],
						[vec[0][0].copy(), vec[1][0].copy()],
					);
					near_common |= r.perturbed;
					let scaloc_total = &rhs_scale * &r.scale;
					if scaloc_total != one {
						scale_upper(c.rb_mut(), &scaloc_total);
						scale = &scale * &scaloc_total;
					}
					let [x0, x1] = r.x;
					c[(k1, l1)] = x0;
					c[(k2, l1)] = x1;
				},
				(1, 2) => {
					let r = laln2_2x1(
						false,
						smin.copy(),
						t.submatrix(l1, l1, 2, 2),
						-&t[(k1, k1)],
						[vec[0][0].copy(), vec[0][1].copy()],
					);
					near_common |= r.perturbed;
					let scaloc_total = &rhs_scale * &r.scale;
					if scaloc_total != one {
						scale_upper(c.rb_mut(), &scaloc_total);
						scale = &scale * &scaloc_total;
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
						false,
						true,
						SylvesterSign::Plus,
						2,
						2,
						t.submatrix(k1, k1, 2, 2),
						t.submatrix(l1, l1, 2, 2),
						rhs.rb(),
						x.rb_mut(),
					);
					near_common |= r.perturbed;
					let scaloc_total = &rhs_scale * &r.scale;
					if scaloc_total != one {
						scale_upper(c.rb_mut(), &scaloc_total);
						scale = &scale * &scaloc_total;
					}
					c[(k1, l1)] = x[(0, 0)].copy();
					c[(k1, l2)] = x[(0, 1)].copy();
					c[(k2, l1)] = x[(1, 0)].copy();
					c[(k2, l2)] = x[(1, 1)].copy();
				},
			}
		}
	}

	mirror_upper_to_lower(c.rb_mut());
	TrsylReport { scale, near_common }
}

/// unblocked one-triangle complex upper-triangular Hermitian Lyapunov solver:
/// solves $T Y + Y T^H = \mathrm{scale} \cdot C$ reading only the upper
/// triangle of `c` (ignoring imaginary parts on the diagonal of `c`) and
/// mirroring the solved upper triangle into the lower triangle so `c == c^H`
/// bit for bit.
pub(super) fn lyap_cplx<T: ComplexField>(
	t: MatRef<'_, T>,
	mut c: MatMut<'_, T>,
) -> TrsylReport<T::Real> {
	crate::assert!(!T::IS_REAL);
	let n = c.nrows();
	crate::assert!(all(c.ncols() == n, t.nrows() == n, t.ncols() == n));
	let one = one::<T::Real>();
	let mut scale = one.copy();
	let mut near_common = false;
	if n == 0 {
		return TrsylReport { scale, near_common };
	}

	let half = from_f64::<T::Real>(0.5);
	let quarter = from_f64::<T::Real>(0.25);
	let eighth = from_f64::<T::Real>(0.125);
	let two = from_f64::<T::Real>(2.0);
	let four = from_f64::<T::Real>(4.0);
	let eps = eps::<T::Real>();
	let min_pos = min_positive::<T::Real>();
	let smlnum = &min_pos * &from_f64::<T::Real>((n * n) as f64) / &eps;
	let bignum = &one / &smlnum;
	let safe_sum = &one / (&four * &min_pos);
	let smin = smlnum.fmax(&eps * triangle_max_norm(t));

	for l in (0..n).rev() {
		// diagonal entry (l, l): 2 Re(t_{ll}) y_{ll} = Re(c_{ll}) - 2 Re(sum_{p
		// > l} t_{lp} conj(y_{lp}))
		{
			let mut tmax = zero::<T::Real>();
			let mut cmax = zero::<T::Real>();
			for p in l + 1..n {
				tmax = tmax.fmax(max_comp(&t[(l, p)]));
				cmax = cmax.fmax(max_comp(&c[(l, p)]));
			}
			// `abs1(z * w) <= 4 * max_comp(z) * max_comp(w)`, and each
			// real product stays within `max_comp(z) * max_comp(w)`.
			let mul_scale =
				mul_sum_scale(&tmax, &cmax, 4 * (n - (l + 1)), &safe_sum);
			if mul_scale != one {
				scale_upper(c.rb_mut(), &mul_scale);
				scale = &scale * &mul_scale;
			}
			let mut sum = zero::<T::Real>();
			for p in l + 1..n {
				let prod = &t[(l, p)] * &conj(&c[(l, p)]);
				sum = &sum + &real(&prod);
			}
			// Prefer the unhalved equation `2*Re(t)*y = Re(c) - 2*sum` so a
			// subnormal RHS is never flushed to zero; fall back to the halved
			// equation only when doubling `Re(t)` or `sum`, or forming the
			// unhalved RHS, overflows.
			let re_c = real(&c[(l, l)]);
			let re_t = real(&t[(l, l)]);
			let two_t = &two * &re_t;
			let two_sum = &two * &sum;
			let rhs_unhalved = &re_c - &two_sum;
			let (mut a11, rhs, eff_smin, scaloc_pre) = if two_t.is_finite()
				&& two_sum.is_finite()
				&& rhs_unhalved.is_finite()
			{
				(two_t, rhs_unhalved, smin.copy(), one.copy())
			} else {
				let half_c = &re_c * &half;
				let mut r = &half_c - &sum;
				let mut sp = one.copy();
				if !r.is_finite() && re_c.is_finite() && sum.is_finite() {
					sp = half.copy();
					r = &half * &half_c - &half * &sum;
				}
				(re_t, r, &half * &smin, sp)
			};
			let mut da11 = a11.abs();
			if da11 <= eff_smin {
				a11 = eff_smin.copy();
				da11 = eff_smin;
				near_common = true;
			}
			let db = rhs.abs();
			let mut scaloc = one.copy();
			if da11 < one && db > one && db > &bignum * &da11 {
				scaloc = &one / &db;
			}
			let x = (&rhs * &scaloc) / &a11;
			let scaloc_total = &scaloc_pre * &scaloc;
			if scaloc_total != one {
				scale_upper(c.rb_mut(), &scaloc_total);
				scale = &scale * &scaloc_total;
			}
			c[(l, l)] = from_real::<T>(&x);
		}

		// strictly upper entries (k, l) for k < l
		for k in (0..l).rev() {
			let mut tmax = zero::<T::Real>();
			let mut cmax = zero::<T::Real>();
			for p in k + 1..=l {
				tmax = tmax.fmax(max_comp(&t[(k, p)]));
				cmax = cmax.fmax(max_comp(&c[(p, l)]));
			}
			for p in l + 1..n {
				tmax = tmax.fmax(max_comp(&t[(k, p)]));
				cmax = cmax.fmax(max_comp(&c[(l, p)]));
			}
			for q in l + 1..n {
				cmax = cmax.fmax(max_comp(&c[(k, q)]));
				tmax = tmax.fmax(max_comp(&t[(l, q)]));
			}
			let n_terms = 4 * ((n - (k + 1)) + (n - (l + 1)));
			let mul_scale = mul_sum_scale(&tmax, &cmax, n_terms, &safe_sum);
			if mul_scale != one {
				scale_upper(c.rb_mut(), &mul_scale);
				scale = &scale * &mul_scale;
			}
			let mut suml = zero::<T>();
			for p in k + 1..=l {
				suml = &suml + &t[(k, p)] * &c[(p, l)];
			}
			for p in l + 1..n {
				suml = &suml + &t[(k, p)] * &conj(&c[(l, p)]);
			}
			let mut sumr = zero::<T>();
			for q in l + 1..n {
				sumr = &sumr + &c[(k, q)] * &conj(&t[(l, q)]);
			}
			// Prefer the unhalved equation `(t_kk + conj(t_ll))*y = c - suml
			// - sumr` so a subnormal RHS is never flushed to zero; scale only
			// when the RHS or coefficient sum overflows.
			let mut vec = (&c[(k, l)] - &suml) - &sumr;
			let mut rhs_scale = one.copy();
			if (!vec.is_finite() || !abs1(&vec).is_finite())
				&& c[(k, l)].is_finite()
				&& suml.is_finite()
				&& sumr.is_finite()
			{
				rhs_scale = eighth.copy();
				vec = (mul_real(&c[(k, l)], &eighth)
					- mul_real(&suml, &eighth))
					- mul_real(&sumr, &eighth);
			}
			let mut a11 = &t[(k, k)] + &conj(&t[(l, l)]);
			let mut eff_smin = smin.copy();
			if !a11.is_finite() || !abs1(&a11).is_finite() {
				let a11_half = mul_real(&t[(k, k)], &half)
					+ mul_real(&conj(&t[(l, l)]), &half);
				if a11_half.is_finite() && abs1(&a11_half).is_finite() {
					a11 = a11_half;
					vec = mul_real(&vec, &half);
					eff_smin = &half * &smin;
				} else {
					a11 = mul_real(&t[(k, k)], &quarter)
						+ mul_real(&conj(&t[(l, l)]), &quarter);
					vec = mul_real(&vec, &quarter);
					eff_smin = &quarter * &smin;
				}
			}
			let mut da11 = abs1(&a11);
			if da11 <= eff_smin {
				a11 = from_real::<T>(&eff_smin);
				da11 = eff_smin;
				near_common = true;
			}
			let db = abs1(&vec);
			let mut scaloc = one.copy();
			if da11 < two && db > one && db > &bignum * &da11 {
				scaloc = &one / &db;
			}
			let x = zladiv(&mul_real(&vec, &scaloc), &a11);
			let scaloc_total = &rhs_scale * &scaloc;
			if scaloc_total != one {
				scale_upper(c.rb_mut(), &scaloc_total);
				scale = &scale * &scaloc_total;
			}
			c[(k, l)] = x;
		}
	}

	mirror_upper_to_lower(c.rb_mut());
	TrsylReport { scale, near_common }
}

/// workspace of [`lyap3`]: the tile boundaries and upper-triangular scale/norm
/// table. Empty when `n` fits in one tile before the `2 x 2` shift (where
/// [`lyap3`] delegates directly to the unblocked solver without touching the
/// stack).
pub(super) fn lyap3_scratch<T: ComplexField>(
	n: usize,
	block_size: usize,
) -> StackReq {
	let (_, nt0, _) = tile_counts::<T>(n, n, block_size);
	if n == 0 || nt0 == 1 {
		return StackReq::EMPTY;
	}
	StackReq::all_of(&[
		StackReq::new::<usize>(nt0 + 1),
		temp_mat_scratch::<T::Real>(nt0, 2 * nt0),
	])
}

/// rescale source tile `(sk, sl)` and destination tile `(dk, dl)` to a common
/// overflow-safe scale before a tile update `C(dk, dl) -= A * B`, updating
/// `swork`, `buf`, and both tracked norms `(xnrm_inf, xnrm_one)` of the source
/// tile.
#[allow(clippy::too_many_arguments)]
fn guard_update<T: ComplexField>(
	mut c: MatMut<'_, T>,
	mut swork: MatMut<'_, T::Real>,
	nt: usize,
	buf: &mut T::Real,
	bignum: &T::Real,
	src_tile: (usize, usize),
	src_bounds: (usize, usize, usize, usize),
	dst_tile: (usize, usize),
	dst_bounds: (usize, usize, usize, usize),
	dst_upper_only: bool,
	tnrm: T::Real,
	xnrm_used: &mut T::Real,
	xnrm_other: Option<&mut T::Real>,
	cnrm_in: T::Real,
) {
	type R<T> = <T as ComplexField>::Real;
	let one = one::<R<T>>();
	let zero = zero::<R<T>>();
	let (sk, sl) = src_tile;
	let (dk, dl) = dst_tile;
	let mut scamin = swork[(dk, dl)].copy().fmin(swork[(sk, sl)].copy());
	let cnrm = &cnrm_in * (&scamin / &swork[(dk, dl)]);
	let x_ratio = &scamin / &swork[(sk, sl)];
	*xnrm_used = &*xnrm_used * &x_ratio;
	let mut xnrm_other = xnrm_other;
	if let Some(other) = xnrm_other.as_deref_mut() {
		*other = &*other * &x_ratio;
	}
	let scaloc = larmm(tnrm, xnrm_used.copy(), cnrm);
	if &scaloc * &scamin == zero {
		let p = pow2_exponent(&scamin.copy().fmin(scaloc.copy()));
		*buf = &*buf * &p;
		rescale_swork_upper(swork.rb_mut(), nt, &p, bignum);
		scamin = &scamin / &p;
	}
	*xnrm_used = &*xnrm_used * &scaloc;
	if let Some(other) = xnrm_other {
		*other = &*other * &scaloc;
	}
	let scal_src = (&scamin / &swork[(sk, sl)]) * &scaloc;
	if scal_src != one {
		let (r1, r2, c1, c2) = src_bounds;
		scale_block(
			c.rb_mut().submatrix_mut(r1, c1, r2 - r1, c2 - c1),
			&scal_src,
		);
	}
	let scal_dst = (&scamin / &swork[(dk, dl)]) * &scaloc;
	if scal_dst != one {
		let (r1, r2, c1, c2) = dst_bounds;
		let dst = c.rb_mut().submatrix_mut(r1, c1, r2 - r1, c2 - c1);
		if dst_upper_only {
			scale_upper(dst, &scal_dst);
		} else {
			scale_block(dst, &scal_dst);
		}
	}
	let new_scale = &scamin * &scaloc;
	swork[(sk, sl)] = new_scale.copy();
	swork[(dk, dl)] = new_scale;
}

/// blocked one-triangle Hermitian / symmetric continuous Lyapunov solver:
/// solves $T Y + Y T^H = \mathrm{scale} \cdot C$ reading only the upper
/// triangle of `c` and mirroring the solved upper triangle into the lower
/// triangle so `c == c^H` bit for bit.
#[allow(clippy::too_many_arguments)]
pub(super) fn lyap3<T: ComplexField>(
	t: MatRef<'_, T>,
	mut c: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
	block_size: usize,
	diag_lyap: impl Fn(MatRef<'_, T>, MatMut<'_, T>) -> TrsylReport<T::Real>,
	offdiag_trsyl: impl Fn(
		MatRef<'_, T>,
		MatRef<'_, T>,
		MatMut<'_, T>,
	) -> TrsylReport<T::Real>,
) -> TrsylReport<T::Real> {
	type R<T> = <T as ComplexField>::Real;
	let n = c.nrows();
	crate::assert!(all(c.ncols() == n, t.nrows() == n, t.ncols() == n));
	let one = one::<R<T>>();
	let zero = zero::<R<T>>();
	if n == 0 {
		return TrsylReport {
			scale: one,
			near_common: false,
		};
	}
	let (nb, nt0, _) = tile_counts::<T>(n, n, block_size);
	if nt0 == 1 {
		return diag_lyap(t, c);
	}
	let smlnum = min_positive::<R<T>>();
	let bignum = &one / &smlnum;

	let (mut bounds, stack) = stack.make_with(nt0 + 1, |_| 0usize);
	let bounds: &mut [usize] = &mut bounds;
	let nt = partition(t, n, nb, nt0, bounds);
	let bounds = &*bounds;

	// columns `0..nt0` hold tile scales `swork[(k, l)]` for `k <= l`;
	// columns `nt0..2*nt0` hold off-diagonal norms of `T`:
	//   `swork[(k, nt0 + l)] = norm_inf(T(k, l))` for `k < l`,
	//   `swork[(l, nt0 + k)] = norm_one(T(k, l))` for `k < l`.
	let (mut swork, _) = temp_mat_zeroed::<R<T>, _, _>(nt0, 2 * nt0, stack);
	let mut swork = swork.as_mat_mut();
	for l in 0..nt {
		for k in 0..=l {
			swork[(k, l)] = one.copy();
		}
	}
	let nwrk = nt0;
	for k in 0..nt {
		for l in k + 1..nt {
			let tile = t.submatrix(
				bounds[k],
				bounds[l],
				bounds[k + 1] - bounds[k],
				bounds[l + 1] - bounds[l],
			);
			swork[(k, nwrk + l)] = norm_inf(tile);
			swork[(l, nwrk + k)] = norm_one(tile);
		}
	}

	let mut buf = one.copy();
	let mut near_common = false;
	let neg_one = -self::one::<T>();

	for l in (0..nt).rev() {
		let (l1, l2) = (bounds[l], bounds[l + 1]);

		// 1. diagonal tile (l, l)
		let rep = diag_lyap(
			t.submatrix(l1, l1, l2 - l1, l2 - l1),
			c.rb_mut().submatrix_mut(l1, l1, l2 - l1, l2 - l1),
		);
		near_common |= rep.near_common;
		let scaloc = rep.scale;
		if &scaloc * &swork[(l, l)] == zero {
			if scaloc == zero {
				buf = zero.copy();
			} else {
				buf = &buf * pow2_exponent(&scaloc);
			}
			rescale_swork_upper(
				swork.rb_mut(),
				nt,
				&pow2_exponent(&scaloc),
				&bignum,
			);
		}
		swork[(l, l)] = &scaloc * &swork[(l, l)];
		let mut xnrm = norm_inf(c.rb().submatrix(l1, l1, l2 - l1, l2 - l1));

		// update strictly upper column l: C(i, l) -= T(i, l) Y(l, l) for i < l
		for i in (0..l).rev() {
			let (i1, i2) = (bounds[i], bounds[i + 1]);
			let cnrm = norm_inf(c.rb().submatrix(i1, l1, i2 - i1, l2 - l1));
			let anrm = swork[(i, nwrk + l)].copy();
			guard_update(
				c.rb_mut(),
				swork.rb_mut(),
				nt,
				&mut buf,
				&bignum,
				(l, l),
				(l1, l2, l1, l2),
				(i, l),
				(i1, i2, l1, l2),
				false,
				anrm,
				&mut xnrm,
				None,
				cnrm,
			);
			let (top, bottom) = c.rb_mut().split_at_row_mut(i2);
			let src =
				bottom.into_const().submatrix(l1 - i2, l1, l2 - l1, l2 - l1);
			let dst = top.submatrix_mut(i1, l1, i2 - i1, l2 - l1);
			matmul(
				dst,
				Accum::Add,
				t.submatrix(i1, l1, i2 - i1, l2 - l1),
				src,
				neg_one.copy(),
				par.reborrow(),
			);
		}

		// 2. strictly upper-triangular tiles (k, l) for k < l
		for k in (0..l).rev() {
			let (k1, k2) = (bounds[k], bounds[k + 1]);
			let rep = offdiag_trsyl(
				t.submatrix(k1, k1, k2 - k1, k2 - k1),
				t.submatrix(l1, l1, l2 - l1, l2 - l1),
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
				rescale_swork_upper(
					swork.rb_mut(),
					nt,
					&pow2_exponent(&scaloc),
					&bignum,
				);
			}
			swork[(k, l)] = &scaloc * &swork[(k, l)];
			let mut xnrm_inf =
				norm_inf(c.rb().submatrix(k1, l1, k2 - k1, l2 - l1));
			let mut xnrm_one =
				norm_one(c.rb().submatrix(k1, l1, k2 - k1, l2 - l1));

			// 2a. column l above k: C(i, l) -= T(i, k) Y(k, l) for i < k
			for i in (0..k).rev() {
				let (i1, i2) = (bounds[i], bounds[i + 1]);
				let cnrm = norm_inf(c.rb().submatrix(i1, l1, i2 - i1, l2 - l1));
				let anrm = swork[(i, nwrk + k)].copy();
				guard_update(
					c.rb_mut(),
					swork.rb_mut(),
					nt,
					&mut buf,
					&bignum,
					(k, l),
					(k1, k2, l1, l2),
					(i, l),
					(i1, i2, l1, l2),
					false,
					anrm,
					&mut xnrm_inf,
					Some(&mut xnrm_one),
					cnrm,
				);
				let (top, bottom) = c.rb_mut().split_at_row_mut(i2);
				let src = bottom.into_const().submatrix(
					k1 - i2,
					l1,
					k2 - k1,
					l2 - l1,
				);
				let dst = top.submatrix_mut(i1, l1, i2 - i1, l2 - l1);
				matmul(
					dst,
					Accum::Add,
					t.submatrix(i1, k1, i2 - i1, k2 - k1),
					src,
					neg_one.copy(),
					par.reborrow(),
				);
			}

			// 2b. row k between k and l: C(k, j) -= Y(k, l) T(j, l)^H for
			// k < j < l
			for j in k + 1..l {
				let (j1, j2) = (bounds[j], bounds[j + 1]);
				let cnrm = norm_inf(c.rb().submatrix(k1, j1, k2 - k1, j2 - j1));
				let bnrm = swork[(l, nwrk + j)].copy();
				guard_update(
					c.rb_mut(),
					swork.rb_mut(),
					nt,
					&mut buf,
					&bignum,
					(k, l),
					(k1, k2, l1, l2),
					(k, j),
					(k1, k2, j1, j2),
					false,
					bnrm,
					&mut xnrm_inf,
					Some(&mut xnrm_one),
					cnrm,
				);
				let (left, right) = c.rb_mut().split_at_col_mut(j2);
				let src =
					right.into_const().submatrix(k1, l1 - j2, k2 - k1, l2 - l1);
				let dst = left.submatrix_mut(k1, j1, k2 - k1, j2 - j1);
				matmul(
					dst,
					Accum::Add,
					src,
					t.submatrix(j1, l1, j2 - j1, l2 - l1).adjoint(),
					neg_one.copy(),
					par.reborrow(),
				);
			}

			// 2c. column k above k (from mirrored Y(l, k) = Y(k, l)^H):
			// C(i, k) -= T(i, l) Y(k, l)^H for i < k
			for i in (0..k).rev() {
				let (i1, i2) = (bounds[i], bounds[i + 1]);
				let cnrm = norm_inf(c.rb().submatrix(i1, k1, i2 - i1, k2 - k1));
				let anrm = swork[(i, nwrk + l)].copy();
				guard_update(
					c.rb_mut(),
					swork.rb_mut(),
					nt,
					&mut buf,
					&bignum,
					(k, l),
					(k1, k2, l1, l2),
					(i, k),
					(i1, i2, k1, k2),
					false,
					anrm,
					&mut xnrm_one,
					Some(&mut xnrm_inf),
					cnrm,
				);
				let (left, right) = c.rb_mut().split_at_col_mut(k2);
				let src =
					right.into_const().submatrix(k1, l1 - k2, k2 - k1, l2 - l1);
				let dst = left.submatrix_mut(i1, k1, i2 - i1, k2 - k1);
				matmul(
					dst,
					Accum::Add,
					t.submatrix(i1, l1, i2 - i1, l2 - l1),
					src.adjoint(),
					neg_one.copy(),
					par.reborrow(),
				);
			}

			// 2d. diagonal tile (k, k) upper triangle:
			// C(k, k) -= Y(k, l) T(k, l)^H + T(k, l) Y(k, l)^H
			{
				let cnrm = norm_inf_hermitian_upper(c.rb().submatrix(
					k1,
					k1,
					k2 - k1,
					k2 - k1,
				));
				let bnrm = swork[(l, nwrk + k)].copy();
				guard_update(
					c.rb_mut(),
					swork.rb_mut(),
					nt,
					&mut buf,
					&bignum,
					(k, l),
					(k1, k2, l1, l2),
					(k, k),
					(k1, k2, k1, k2),
					true,
					bnrm,
					&mut xnrm_inf,
					Some(&mut xnrm_one),
					cnrm,
				);
				let (left, right) = c.rb_mut().split_at_col_mut(k2);
				let src =
					right.into_const().submatrix(k1, l1 - k2, k2 - k1, l2 - l1);
				let dst = left.submatrix_mut(k1, k1, k2 - k1, k2 - k1);
				tri_matmul(
					dst,
					BlockStructure::TriangularUpper,
					Accum::Add,
					src,
					BlockStructure::Rectangular,
					t.submatrix(k1, l1, k2 - k1, l2 - l1).adjoint(),
					BlockStructure::Rectangular,
					neg_one.copy(),
					par.reborrow(),
				);
			}
			{
				let cnrm = norm_inf_hermitian_upper(c.rb().submatrix(
					k1,
					k1,
					k2 - k1,
					k2 - k1,
				));
				let anrm = swork[(k, nwrk + l)].copy();
				guard_update(
					c.rb_mut(),
					swork.rb_mut(),
					nt,
					&mut buf,
					&bignum,
					(k, l),
					(k1, k2, l1, l2),
					(k, k),
					(k1, k2, k1, k2),
					true,
					anrm,
					&mut xnrm_one,
					Some(&mut xnrm_inf),
					cnrm,
				);
				let (left, right) = c.rb_mut().split_at_col_mut(k2);
				let src =
					right.into_const().submatrix(k1, l1 - k2, k2 - k1, l2 - l1);
				let dst = left.submatrix_mut(k1, k1, k2 - k1, k2 - k1);
				tri_matmul(
					dst,
					BlockStructure::TriangularUpper,
					Accum::Add,
					t.submatrix(k1, l1, k2 - k1, l2 - l1),
					BlockStructure::Rectangular,
					src.adjoint(),
					BlockStructure::Rectangular,
					neg_one.copy(),
					par.reborrow(),
				);
			}
		}
	}

	// consolidation over the upper triangle of tiles
	let mut scale = swork[(0, 0)].copy();
	for l in 0..nt {
		for k in 0..=l {
			scale = scale.fmin(swork[(k, l)].copy());
		}
	}
	if scale == zero {
		return TrsylReport {
			scale: zero,
			near_common,
		};
	}
	for l in 0..nt {
		let (l1, l2) = (bounds[l], bounds[l + 1]);
		for k in 0..=l {
			let (k1, k2) = (bounds[k], bounds[k + 1]);
			let scal = &scale / &swork[(k, l)];
			if scal != one {
				let blk = c.rb_mut().submatrix_mut(k1, l1, k2 - k1, l2 - l1);
				if k == l {
					scale_upper(blk, &scal);
				} else {
					scale_block(blk, &scal);
				}
			}
		}
	}
	if buf != one && buf > zero {
		let scaloc = (&scale / &smlnum).fmin(&one / &buf);
		buf = &buf * &scaloc;
		scale = &scale / &scaloc;
	}
	if buf != one && buf > zero {
		let largest = |x: &T| real(x).abs().fmax(imag(x).abs());
		let mut scal = largest(&c[(0, 0)]);
		for l in 0..n {
			for k in 0..=l {
				scal = scal.fmax(largest(&c[(k, l)]));
			}
		}
		let scaloc = (&bignum / &scal).fmin(&one / &buf);
		buf = &buf * &scaloc;
		scale_upper(c.rb_mut(), &scaloc);
	}
	mirror_upper_to_lower(c.rb_mut());
	TrsylReport {
		scale: scale * buf,
		near_common,
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::linalg::evd::sylvester::trsyl_cplx::trsyl_cplx;
	use crate::linalg::evd::sylvester::trsyl_real::trsyl_real;
	use core::assert;
	use dyn_stack::MemBuffer;

	fn noise(i: usize, j: usize, seed: usize) -> f64 {
		let h = (i * 2_654_435_761 + j * 40_503 + seed * 97) % 1_000_003;
		h as f64 / 500_001.5 - 1.0
	}

	fn assert_bit_hermitian_real<T: RealField>(
		x: MatRef<'_, T>,
		to_bits: impl Fn(&T) -> u64,
		ctx: &str,
	) {
		let n = x.nrows();
		for j in 0..n {
			for i in 0..j {
				assert_eq!(
					to_bits(&x[(i, j)]),
					to_bits(&x[(j, i)]),
					"{ctx}: ({i}, {j}) != ({j}, {i}) bit for bit"
				);
			}
		}
	}

	fn assert_bit_hermitian_cplx<R: RealField>(
		x: MatRef<'_, Complex<R>>,
		to_bits: impl Fn(&R) -> u64,
		neg: impl Fn(&R) -> R,
		ctx: &str,
	) {
		let n = x.nrows();
		for j in 0..n {
			assert_eq!(
				to_bits(&x[(j, j)].im),
				to_bits(&zero::<R>()),
				"{ctx}: diagonal ({j}, {j}) imaginary part must be +0.0"
			);
			for i in 0..j {
				assert_eq!(
					to_bits(&x[(j, i)].re),
					to_bits(&x[(i, j)].re),
					"{ctx}: ({i}, {j}) real parts differ bit for bit"
				);
				assert_eq!(
					to_bits(&x[(j, i)].im),
					to_bits(&neg(&x[(i, j)].im)),
					"{ctx}: ({i}, {j}) imag parts are not bit-exact conjugates"
				);
			}
		}
	}

	fn real_quasi_tri<T: RealField>(
		n: usize,
		blocks_2x2: &[usize],
		seed: usize,
	) -> Mat<T> {
		let mut t = Mat::<T>::from_fn(n, n, |i, j| {
			if i < j {
				from_f64::<T>(0.15 * noise(i, j, seed))
			} else if i == j {
				from_f64::<T>(
					-2.0 - 0.3 * (i as f64 / n.max(1) as f64)
						+ 0.2 * noise(i, i, seed),
				)
			} else {
				zero::<T>()
			}
		});
		for &r in blocks_2x2 {
			if r + 1 < n {
				let a = from_f64::<T>(-1.5 - 0.1 * (r as f64));
				let b = from_f64::<T>(0.8 + 0.05 * (r as f64));
				t[(r, r)] = a.copy();
				t[(r + 1, r + 1)] = a;
				t[(r, r + 1)] = b.copy();
				t[(r + 1, r)] = -&b;
			}
		}
		t
	}

	fn cplx_tri<R: RealField>(n: usize, seed: usize) -> Mat<Complex<R>> {
		Mat::from_fn(n, n, |i, j| {
			if i < j {
				Complex::new(
					from_f64::<R>(0.15 * noise(i, j, seed)),
					from_f64::<R>(0.15 * noise(j, i, seed + 1)),
				)
			} else if i == j {
				Complex::new(
					from_f64::<R>(
						-2.0 - 0.3 * (i as f64 / n.max(1) as f64)
							+ 0.2 * noise(i, i, seed),
					),
					from_f64::<R>(0.7 * noise(i, i, seed + 2)),
				)
			} else {
				Complex::new(zero::<R>(), zero::<R>())
			}
		})
	}

	fn sym_rhs<T: RealField>(n: usize, seed: usize) -> Mat<T> {
		Mat::from_fn(n, n, |i, j| {
			let (a, b) = (i.min(j), i.max(j));
			from_f64::<T>(noise(a, b, seed) + if i == j { 0.5 } else { 0.0 })
		})
	}

	fn herm_rhs<R: RealField>(n: usize, seed: usize) -> Mat<Complex<R>> {
		Mat::from_fn(n, n, |i, j| {
			let (a, b) = (i.min(j), i.max(j));
			let re = from_f64::<R>(
				noise(a, b, seed) + if i == j { 0.5 } else { 0.0 },
			);
			let im = if i == j {
				zero::<R>()
			} else if i < j {
				from_f64::<R>(0.4 * noise(a, b, seed + 1))
			} else {
				from_f64::<R>(-0.4 * noise(a, b, seed + 1))
			};
			Complex::new(re, im)
		})
	}

	fn residual_real<T: RealField + ToF64>(
		t: MatRef<'_, T>,
		y: MatRef<'_, T>,
		c: MatRef<'_, T>,
		scale: &T,
	) -> f64 {
		let n = t.nrows();
		let mut r = Mat::<T>::zeros(n, n);
		matmul(r.as_mut(), Accum::Replace, t, y, one::<T>(), Par::Seq);
		matmul(
			r.as_mut(),
			Accum::Add,
			y,
			t.transpose(),
			one::<T>(),
			Par::Seq,
		);
		let mut res = 0.0f64;
		let mut ynorm = 0.0f64;
		let mut tnorm = 0.0f64;
		for j in 0..n {
			for i in 0..n {
				let diff = r[(i, j)] - *scale * c[(i, j)];
				let d = diff.abs().to_f64_approx();
				let yn = y[(i, j)].abs().to_f64_approx();
				let tn = t[(i, j)].abs().to_f64_approx();
				if !d.is_finite() || !yn.is_finite() || !tn.is_finite() {
					panic!(
						"non-finite residual data at ({i}, {j}): diff={d:e}, |y|={yn:e}, |t|={tn:e}"
					);
				}
				res = res.max(d);
				ynorm = ynorm.max(yn);
				tnorm = tnorm.max(tn);
			}
		}
		res / (2.0 * tnorm * ynorm + 1.0).max(1.0)
	}

	trait ToF64: Copy {
		fn to_f64_approx(&self) -> f64;
		fn bits(&self) -> u64;
		fn eps_f64() -> f64;
		fn nan_val() -> Self;
		fn max_val() -> Self;
	}
	impl ToF64 for f64 {
		fn to_f64_approx(&self) -> f64 {
			*self
		}

		fn bits(&self) -> u64 {
			self.to_bits()
		}

		fn eps_f64() -> f64 {
			f64::EPSILON
		}

		fn nan_val() -> Self {
			f64::NAN
		}

		fn max_val() -> Self {
			f64::MAX
		}
	}
	impl ToF64 for f32 {
		fn to_f64_approx(&self) -> f64 {
			*self as f64
		}

		fn bits(&self) -> u64 {
			self.to_bits() as u64
		}

		fn eps_f64() -> f64 {
			f32::EPSILON as f64
		}

		fn nan_val() -> Self {
			f32::NAN
		}

		fn max_val() -> Self {
			f32::MAX
		}
	}

	fn residual_cplx<R: RealField + ToF64>(
		t: MatRef<'_, Complex<R>>,
		y: MatRef<'_, Complex<R>>,
		c: MatRef<'_, Complex<R>>,
		scale: &R,
	) -> f64 {
		let n = t.nrows();
		let mut r = Mat::<Complex<R>>::zeros(n, n);
		matmul(
			r.as_mut(),
			Accum::Replace,
			t,
			y,
			Complex::new(one::<R>(), zero::<R>()),
			Par::Seq,
		);
		matmul(
			r.as_mut(),
			Accum::Add,
			y,
			t.adjoint(),
			Complex::new(one::<R>(), zero::<R>()),
			Par::Seq,
		);
		let mut res = 0.0f64;
		let mut ynorm = 0.0f64;
		let mut tnorm = 0.0f64;
		for j in 0..n {
			for i in 0..n {
				let diff = r[(i, j)] - mul_real(&c[(i, j)], scale);
				let d = abs(&diff).to_f64_approx();
				let yn = abs(&y[(i, j)]).to_f64_approx();
				let tn = abs(&t[(i, j)]).to_f64_approx();
				if !d.is_finite() || !yn.is_finite() || !tn.is_finite() {
					panic!(
						"non-finite residual data at ({i}, {j}): diff={d:e}, |y|={yn:e}, |t|={tn:e}"
					);
				}
				res = res.max(d);
				ynorm = ynorm.max(yn);
				tnorm = tnorm.max(tn);
			}
		}
		res / (2.0 * tnorm * ynorm + 1.0).max(1.0)
	}

	fn test_real_kernels<T: RealField + ToF64>() {
		let eps = T::eps_f64();

		// 1. empty and 1x1
		let t0 = Mat::<T>::zeros(0, 0);
		let mut c0 = Mat::<T>::zeros(0, 0);
		let rep0 = lyap_real(t0.as_ref(), c0.as_mut());
		assert_eq!(rep0.scale, one::<T>());
		assert!(!rep0.near_common);
		assert_eq!(lyap3_scratch::<T>(0, 8), StackReq::EMPTY);

		let t1 = Mat::from_fn(1, 1, |_, _| from_f64::<T>(-2.5));
		let mut c1 = Mat::from_fn(1, 1, |_, _| from_f64::<T>(5.0));
		let rep1 = lyap_real(t1.as_ref(), c1.as_mut());
		assert_eq!(rep1.scale, one::<T>());
		assert!(!rep1.near_common);
		assert!((c1[(0, 0)].to_f64_approx() - (-1.0)).abs() <= 4.0 * eps);

		// 2. solve_sym_2x2: exact well-conditioned + purely imaginary near-singular
		let t2 = Mat::from_fn(2, 2, |i, j| {
			from_f64::<T>([[-1.0, 2.0], [-2.0, -1.0]][i][j])
		});
		// `solve_sym_2x2` takes the halved right-hand side: `T I + I T^T =
		// R` with `R = -2 I` is passed as `-I`.
		let ([y00, y01, y11], sc, pert) = solve_sym_2x2(
			t2.as_ref(),
			from_f64::<T>(-1.0),
			from_f64::<T>(0.0),
			from_f64::<T>(-1.0),
		);
		assert_eq!(sc, one::<T>());
		assert!(!pert);
		// T I + I T^T = -2 I => Y = I
		assert!((y00.to_f64_approx() - 1.0).abs() <= 8.0 * eps);
		assert!(y01.to_f64_approx().abs() <= 8.0 * eps);
		assert!((y11.to_f64_approx() - 1.0).abs() <= 8.0 * eps);

		let t_imag = Mat::from_fn(2, 2, |i, j| {
			from_f64::<T>([[0.0, 2.0], [-2.0, 0.0]][i][j])
		});
		let ([p00, p01, p11], sc_i, pert_i) = solve_sym_2x2(
			t_imag.as_ref(),
			from_f64::<T>(0.5),
			from_f64::<T>(0.25),
			from_f64::<T>(-0.5),
		);
		assert!(pert_i, "purely imaginary 2x2 block must set perturbed");
		assert!(sc_i > zero::<T>());
		assert!(p00.is_finite() && p01.is_finite() && p11.is_finite());

		// 3. unblocked + blocked with 2x2 blocks straddling tile boundary 8 & 16,
		//    poisoned lower triangle of C, and comparison with (X_trsyl + X_trsyl^T)/2
		for (n, blocks, bs) in [
			(2, &[0usize][..], 8usize),
			(3, &[0][..], 8),
			(3, &[1][..], 8),
			(9, &[0, 7][..], 8), // post-shift single tile
			(17, &[2, 7, 15][..], 8),
			(25, &[0, 7, 15, 22][..], 8),
		] {
			let t = real_quasi_tri::<T>(n, blocks, 11 + n);
			let q = sym_rhs::<T>(n, 23 + n);

			let mut c_poison = q.clone();
			for j in 0..n {
				for i in j + 1..n {
					c_poison[(i, j)] = T::nan_val();
				}
			}

			let mut y_unblk = c_poison.clone();
			let rep_u = lyap_real(t.as_ref(), y_unblk.as_mut());
			assert_eq!(rep_u.scale, one::<T>());
			assert!(!rep_u.near_common);
			assert_bit_hermitian_real(
				y_unblk.as_ref(),
				|v| v.copy().bits(),
				"lyap_real",
			);
			let ru = residual_real(
				t.as_ref(),
				y_unblk.as_ref(),
				q.as_ref(),
				&rep_u.scale,
			);
			assert!(
				ru <= 200.0 * n as f64 * eps,
				"n={n}: unblocked residual {ru:e}"
			);

			let mut y_blk = c_poison.clone();
			let req = lyap3_scratch::<T>(n, bs);
			let mut mem = MemBuffer::new(req);
			let rep_b = lyap3(
				t.as_ref(),
				y_blk.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				bs,
				lyap_real,
				|a, b, c| trsyl_real(false, true, SylvesterSign::Plus, a, b, c),
			);
			assert_eq!(rep_b.scale, one::<T>());
			assert!(!rep_b.near_common);
			assert_bit_hermitian_real(
				y_blk.as_ref(),
				|v| v.copy().bits(),
				"lyap3 real",
			);
			let rb = residual_real(
				t.as_ref(),
				y_blk.as_ref(),
				q.as_ref(),
				&rep_b.scale,
			);
			assert!(
				rb <= 200.0 * n as f64 * eps,
				"n={n}: blocked residual {rb:e}"
			);

			let mut y_gen = q.clone();
			let _ = trsyl_real(
				false,
				true,
				SylvesterSign::Plus,
				t.as_ref(),
				t.as_ref(),
				y_gen.as_mut(),
			);
			let mut diff_u = 0.0f64;
			let mut diff_b = 0.0f64;
			let mut ref_norm = 0.0f64;
			for j in 0..n {
				for i in 0..n {
					let sym = 0.5
						* (y_gen[(i, j)].to_f64_approx()
							+ y_gen[(j, i)].to_f64_approx());
					let yu = y_unblk[(i, j)].to_f64_approx();
					let yb = y_blk[(i, j)].to_f64_approx();
					assert!(
						sym.is_finite() && yu.is_finite() && yb.is_finite(),
						"n={n}: non-finite real entry at ({i}, {j})"
					);
					ref_norm = ref_norm.max(sym.abs());
					diff_u = diff_u.max((yu - sym).abs());
					diff_b = diff_b.max((yb - sym).abs());
				}
			}
			let bound = 500.0 * n as f64 * eps * ref_norm.max(1.0);
			assert!(
				diff_u <= bound,
				"n={n}: lyap_real vs (X+X^T)/2 diff {diff_u:e} > {bound:e}"
			);
			assert!(
				diff_b <= bound,
				"n={n}: lyap3 real vs (X+X^T)/2 diff {diff_b:e} > {bound:e}"
			);
		}

		// 4. lyap3_scratch is EMPTY iff single tile before 2x2 shift
		assert_eq!(lyap3_scratch::<T>(8, 8), StackReq::EMPTY);
		assert_ne!(lyap3_scratch::<T>(9, 8), StackReq::EMPTY);

		// 5. overflow scaling (`scale < 1`) on both unblocked and blocked
		let n = 16;
		let a11 = from_f64::<T>(2.0f64.powi(-7));
		let mut t_ov = Mat::<T>::zeros(n, n);
		for i in 0..n {
			t_ov[(i, i)] = if i == 0 { a11.copy() } else { one::<T>() };
		}
		let smlnum = min_positive::<T>() * from_f64::<T>((n * n) as f64)
			/ crate::internal_prelude::eps::<T>();
		let bignum = one::<T>() / smlnum;
		let big = (bignum * a11) * from_f64::<T>(16.0);
		let mut q_ov = Mat::<T>::from_fn(n, n, |i, j| {
			if (i, j) == (0, 0) {
				big.copy()
			} else {
				one::<T>()
			}
		});
		let mut y_ov_u = q_ov.clone();
		let rep_ov_u = lyap_real(t_ov.as_ref(), y_ov_u.as_mut());
		assert!(rep_ov_u.scale < one::<T>() && rep_ov_u.scale > zero::<T>());
		for j in 0..n {
			for i in 0..n {
				assert!(
					y_ov_u[(i, j)].is_finite(),
					"lyap_real overflow non-finite at ({i}, {j})"
				);
			}
		}
		assert_bit_hermitian_real(
			y_ov_u.as_ref(),
			|v| v.copy().bits(),
			"lyap_real overflow",
		);
		let mut mem = MemBuffer::new(lyap3_scratch::<T>(n, 8));
		let rep_ov_b = lyap3(
			t_ov.as_ref(),
			q_ov.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			8,
			lyap_real,
			|a, b, c| trsyl_real(false, true, SylvesterSign::Plus, a, b, c),
		);
		assert!(rep_ov_b.scale < one::<T>() && rep_ov_b.scale > zero::<T>());
		for j in 0..n {
			for i in 0..n {
				assert!(
					q_ov[(i, j)].is_finite(),
					"lyap3 real overflow non-finite at ({i}, {j})"
				);
			}
		}
		assert_bit_hermitian_real(
			q_ov.as_ref(),
			|v| v.copy().bits(),
			"lyap3 real overflow",
		);

		// 6. halved-diagonal overflow guard when |t_kk| in [0.5, 1.0):
		//    rhs = 0.3*MAX - (-0.5*MAX) = 0.8*MAX, a11 = 0.6 -> must rescale
		//    instead of overflowing rhs / a11 to +inf.
		let t_mid = Mat::from_fn(2, 2, |i, j| {
			from_f64::<T>([[0.6, 1.0], [0.0, -1.6]][i][j])
		});
		let c_mid = Mat::from_fn(2, 2, |i, j| {
			let f = [[0.6, 0.5], [0.5, 0.0]][i][j];
			from_f64::<T>(f) * T::max_val()
		});
		let mut y_mid = c_mid.clone();
		let rep_mid = lyap_real(t_mid.as_ref(), y_mid.as_mut());
		assert!(rep_mid.scale > zero::<T>() && rep_mid.scale < one::<T>());
		for j in 0..2 {
			for i in 0..2 {
				assert!(
					y_mid[(i, j)].is_finite(),
					"lyap_real [0.5,1) overflow guard non-finite at ({i}, {j})"
				);
			}
		}
		assert_bit_hermitian_real(
			y_mid.as_ref(),
			|v| v.copy().bits(),
			"lyap_real [0.5,1) overflow",
		);
		let r_mid = residual_real(
			t_mid.as_ref(),
			y_mid.as_ref(),
			c_mid.as_ref(),
			&rep_mid.scale,
		);
		assert!(r_mid <= 64.0 * eps, "lyap_real [0.5,1) residual {r_mid:e}");
	}

	fn test_cplx_kernels<R: RealField + ToF64>() {
		type C<R> = Complex<R>;
		let eps = R::eps_f64();

		// 1. empty and 1x1 (including imaginary part on diagonal of C ignored)
		let t0 = Mat::<C<R>>::zeros(0, 0);
		let mut c0 = Mat::<C<R>>::zeros(0, 0);
		let rep0 = lyap_cplx(t0.as_ref(), c0.as_mut());
		assert_eq!(rep0.scale, one::<R>());
		assert!(!rep0.near_common);
		assert_eq!(lyap3_scratch::<C<R>>(0, 8), StackReq::EMPTY);

		let t1 = Mat::from_fn(1, 1, |_, _| {
			Complex::new(from_f64::<R>(-2.5), from_f64::<R>(7.0))
		});
		let mut c1 = Mat::from_fn(1, 1, |_, _| {
			Complex::new(from_f64::<R>(5.0), R::nan_val())
		});
		let rep1 = lyap_cplx(t1.as_ref(), c1.as_mut());
		assert_eq!(rep1.scale, one::<R>());
		assert!(!rep1.near_common);
		assert!((c1[(0, 0)].re.to_f64_approx() - (-1.0)).abs() <= 4.0 * eps);
		assert_eq!(c1[(0, 0)].im.copy().bits(), zero::<R>().bits());

		// 2. unblocked + blocked with poisoned lower triangle AND poisoned
		//    diagonal imaginary parts
		for (n, bs) in [(2usize, 8usize), (3, 8), (9, 8), (17, 8), (25, 8)] {
			let t = cplx_tri::<R>(n, 31 + n);
			let q = herm_rhs::<R>(n, 43 + n);

			let mut c_poison = q.clone();
			for j in 0..n {
				c_poison[(j, j)] =
					Complex::new(c_poison[(j, j)].re.copy(), R::nan_val());
				for i in j + 1..n {
					c_poison[(i, j)] = Complex::new(R::nan_val(), R::nan_val());
				}
			}

			let mut y_unblk = c_poison.clone();
			let rep_u = lyap_cplx(t.as_ref(), y_unblk.as_mut());
			assert_eq!(rep_u.scale, one::<R>());
			assert!(!rep_u.near_common);
			assert_bit_hermitian_cplx(
				y_unblk.as_ref(),
				|v| v.copy().bits(),
				|v| -v,
				"lyap_cplx",
			);
			let ru = residual_cplx(
				t.as_ref(),
				y_unblk.as_ref(),
				q.as_ref(),
				&rep_u.scale,
			);
			assert!(
				ru <= 200.0 * n as f64 * eps,
				"n={n}: unblocked cplx residual {ru:e}"
			);

			let mut y_blk = c_poison.clone();
			let mut mem = MemBuffer::new(lyap3_scratch::<C<R>>(n, bs));
			let rep_b = lyap3(
				t.as_ref(),
				y_blk.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
				bs,
				lyap_cplx,
				|a, b, c| trsyl_cplx(false, true, SylvesterSign::Plus, a, b, c),
			);
			assert_eq!(rep_b.scale, one::<R>());
			assert!(!rep_b.near_common);
			assert_bit_hermitian_cplx(
				y_blk.as_ref(),
				|v| v.copy().bits(),
				|v| -v,
				"lyap3 cplx",
			);
			let rb = residual_cplx(
				t.as_ref(),
				y_blk.as_ref(),
				q.as_ref(),
				&rep_b.scale,
			);
			assert!(
				rb <= 200.0 * n as f64 * eps,
				"n={n}: blocked cplx residual {rb:e}"
			);

			let mut y_gen = q.clone();
			let _ = trsyl_cplx(
				false,
				true,
				SylvesterSign::Plus,
				t.as_ref(),
				t.as_ref(),
				y_gen.as_mut(),
			);
			let mut diff_u = 0.0f64;
			let mut diff_b = 0.0f64;
			let mut ref_norm = 0.0f64;
			for j in 0..n {
				for i in 0..n {
					let sym_re = 0.5
						* (y_gen[(i, j)].re.to_f64_approx()
							+ y_gen[(j, i)].re.to_f64_approx());
					let sym_im = 0.5
						* (y_gen[(i, j)].im.to_f64_approx()
							- y_gen[(j, i)].im.to_f64_approx());
					let yu_re = y_unblk[(i, j)].re.to_f64_approx();
					let yu_im = y_unblk[(i, j)].im.to_f64_approx();
					let yb_re = y_blk[(i, j)].re.to_f64_approx();
					let yb_im = y_blk[(i, j)].im.to_f64_approx();
					assert!(
						sym_re.is_finite()
							&& sym_im.is_finite() && yu_re.is_finite()
							&& yu_im.is_finite() && yb_re.is_finite()
							&& yb_im.is_finite(),
						"n={n}: non-finite cplx entry at ({i}, {j})"
					);
					ref_norm = ref_norm.max(sym_re.hypot(sym_im));
					diff_u = diff_u.max((yu_re - sym_re).hypot(yu_im - sym_im));
					diff_b = diff_b.max((yb_re - sym_re).hypot(yb_im - sym_im));
				}
			}
			let bound = 500.0 * n as f64 * eps * ref_norm.max(1.0);
			assert!(
				diff_u <= bound,
				"n={n}: lyap_cplx vs (X+X^H)/2 diff {diff_u:e} > {bound:e}"
			);
			assert!(
				diff_b <= bound,
				"n={n}: lyap3 cplx vs (X+X^H)/2 diff {diff_b:e} > {bound:e}"
			);
		}

		// 3. near-common eigenvalues (purely imaginary diagonal entry)
		let t_imag = Mat::from_fn(2, 2, |i, j| {
			if i == 0 && j == 0 {
				Complex::new(zero::<R>(), from_f64::<R>(3.0))
			} else if i == 1 && j == 1 {
				Complex::new(from_f64::<R>(-2.0), from_f64::<R>(1.0))
			} else {
				Complex::new(zero::<R>(), zero::<R>())
			}
		});
		let mut c_imag = herm_rhs::<R>(2, 55);
		let rep_i = lyap_cplx(t_imag.as_ref(), c_imag.as_mut());
		assert!(rep_i.near_common);
		assert_bit_hermitian_cplx(
			c_imag.as_ref(),
			|v| v.copy().bits(),
			|v| -v,
			"lyap_cplx near_common",
		);

		// 4. halved-diagonal and off-diagonal overflow guards for |a11| in
		//    [0.5, 2.0): must rescale instead of overflowing to Inf.
		let t_mid = Mat::from_fn(2, 2, |i, j| {
			Complex::new(
				from_f64::<R>([[0.6, 1.0], [0.0, -1.6]][i][j]),
				zero::<R>(),
			)
		});
		let c_mid = Mat::from_fn(2, 2, |i, j| {
			let f = [[0.6, 0.5], [0.5, 0.0]][i][j];
			Complex::new(from_f64::<R>(f) * R::max_val(), zero::<R>())
		});
		let mut y_mid = c_mid.clone();
		let rep_mid = lyap_cplx(t_mid.as_ref(), y_mid.as_mut());
		assert!(rep_mid.scale > zero::<R>() && rep_mid.scale < one::<R>());
		for j in 0..2 {
			for i in 0..2 {
				assert!(
					y_mid[(i, j)].is_finite(),
					"lyap_cplx diag [0.5,1) guard non-finite at ({i}, {j})"
				);
			}
		}
		assert_bit_hermitian_cplx(
			y_mid.as_ref(),
			|v| v.copy().bits(),
			|v| -v,
			"lyap_cplx diag [0.5,1) overflow",
		);
		let r_mid = residual_cplx(
			t_mid.as_ref(),
			y_mid.as_ref(),
			c_mid.as_ref(),
			&rep_mid.scale,
		);
		assert!(r_mid <= 64.0 * eps, "lyap_cplx diag residual {r_mid:e}");

		let t_off = Mat::from_fn(3, 3, |i, j| {
			Complex::new(
				from_f64::<R>(
					[[0.5, 0.0, 2.0], [0.0, 0.5, 0.0], [0.0, 0.0, -2.5]][i][j],
				),
				zero::<R>(),
			)
		});
		let c_off = Mat::from_fn(3, 3, |i, j| {
			let f = [[0.0, 0.8, 0.0], [0.8, 0.0, 0.8], [0.0, 0.8, 0.0]][i][j];
			Complex::new(from_f64::<R>(f) * R::max_val(), zero::<R>())
		});
		let mut y_off = c_off.clone();
		let rep_off = lyap_cplx(t_off.as_ref(), y_off.as_mut());
		assert!(rep_off.scale > zero::<R>() && rep_off.scale < one::<R>());
		for j in 0..3 {
			for i in 0..3 {
				assert!(
					y_off[(i, j)].is_finite(),
					"lyap_cplx offdiag [0.5,2) guard non-finite at ({i}, {j})"
				);
			}
		}
		assert_bit_hermitian_cplx(
			y_off.as_ref(),
			|v| v.copy().bits(),
			|v| -v,
			"lyap_cplx offdiag [0.5,2) overflow",
		);
		let r_off = residual_cplx(
			t_off.as_ref(),
			y_off.as_ref(),
			c_off.as_ref(),
			&rep_off.scale,
		);
		assert!(r_off <= 64.0 * eps, "lyap_cplx offdiag residual {r_off:e}");
	}

	#[test]
	fn lyap_real_f64_and_f32() {
		test_real_kernels::<f64>();
		test_real_kernels::<f32>();
	}

	#[test]
	fn lyap_cplx_c64_and_c32() {
		test_cplx_kernels::<f64>();
		test_cplx_kernels::<f32>();
	}

	#[cfg(feature = "threadteam")]
	#[test]
	fn lyap3_team_matches_seq_and_is_reproducible() {
		let n = 40;
		let bs = 8;
		let tr = real_quasi_tri::<f64>(n, &[2, 7, 15, 23, 31], 91);
		let qr = sym_rhs::<f64>(n, 92);
		let run_r = |par: Par<'_>| {
			let mut y = qr.clone();
			let mut mem = MemBuffer::new(lyap3_scratch::<f64>(n, bs));
			let rep = lyap3(
				tr.as_ref(),
				y.as_mut(),
				par,
				MemStack::new(&mut mem),
				bs,
				lyap_real,
				|a, b, c| trsyl_real(false, true, SylvesterSign::Plus, a, b, c),
			);
			assert_eq!(rep.scale, 1.0);
			assert_bit_hermitian_real(
				y.as_ref(),
				|v| v.to_bits(),
				"lyap3 real team",
			);
			y
		};
		let r_seq = run_r(Par::Seq);
		let r_t2 = crate::team::with_team(2, run_r);
		let r_t4a = crate::team::with_team(4, run_r);
		let r_t4b = crate::team::with_team(4, run_r);
		for j in 0..n {
			for i in 0..n {
				assert!(
					(r_t2[(i, j)] - r_seq[(i, j)]).abs() <= 1e-12,
					"real team 2 mismatch at ({i}, {j})"
				);
				assert!(
					(r_t4a[(i, j)] - r_seq[(i, j)]).abs() <= 1e-12,
					"real team 4 mismatch at ({i}, {j})"
				);
				assert_eq!(
					r_t4a[(i, j)].to_bits(),
					r_t4b[(i, j)].to_bits(),
					"real width-4 reproducibility mismatch at ({i}, {j})"
				);
			}
		}

		let tc = cplx_tri::<f64>(n, 93);
		let qc = herm_rhs::<f64>(n, 94);
		let run_c = |par: Par<'_>| {
			let mut y = qc.clone();
			let mut mem = MemBuffer::new(lyap3_scratch::<c64>(n, bs));
			let rep = lyap3(
				tc.as_ref(),
				y.as_mut(),
				par,
				MemStack::new(&mut mem),
				bs,
				lyap_cplx,
				|a, b, c| trsyl_cplx(false, true, SylvesterSign::Plus, a, b, c),
			);
			assert_eq!(rep.scale, 1.0);
			assert_bit_hermitian_cplx(
				y.as_ref(),
				|v| v.to_bits(),
				|v| -v,
				"lyap3 cplx team",
			);
			y
		};
		let c_seq = run_c(Par::Seq);
		let c_t2 = crate::team::with_team(2, run_c);
		let c_t4a = crate::team::with_team(4, run_c);
		let c_t4b = crate::team::with_team(4, run_c);
		for j in 0..n {
			for i in 0..n {
				assert!(
					abs(&(c_t2[(i, j)] - c_seq[(i, j)])) <= 1e-12,
					"cplx team 2 mismatch at ({i}, {j})"
				);
				assert!(
					abs(&(c_t4a[(i, j)] - c_seq[(i, j)])) <= 1e-12,
					"cplx team 4 mismatch at ({i}, {j})"
				);
				assert_eq!(
					c_t4a[(i, j)].re.to_bits(),
					c_t4b[(i, j)].re.to_bits(),
					"cplx width-4 reproducibility mismatch at ({i}, {j})"
				);
				assert_eq!(
					c_t4a[(i, j)].im.to_bits(),
					c_t4b[(i, j)].im.to_bits(),
					"cplx width-4 reproducibility mismatch at ({i}, {j})"
				);
			}
		}
	}
}

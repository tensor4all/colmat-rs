//! SIMD 2-pole rational secular root solver for native `f64` and `f32`.
//!
//! Solves `f(lambda) = 1/rho + sum_{k=0}^{n-1} z_k^2 / (d_k - lambda) = 0` for each
//! root `i` in `0..n`, returning `(shift, mu)` with `shift` equal to the closer pole
//! (`d[i]` or `d[i + 1]`, and `d[n - 1]` for the last root) so `(d[k] - shift) - mu`
//! avoids cancellation in `repair::weights` and `repair::vectors`.
//!
//! Each root is solved independently with identical SIMD arithmetic whether executed
//! serially or across team chunks, preserving bitwise reproducibility across thread
//! counts (`split_roots_are_bitwise_identical_at_every_width`).

use crate::internal_prelude::*;
use core::assert;

const MAX_ITERS: usize = 128;

#[inline(always)]
fn sqrt_f64(x: f64) -> f64 {
	colmat_traits::math_utils::sqrt(&x)
}

/// Unique root `u` in `(0, 1)` of `p * u^2 - (p + a1 + a2) * u + a1 = 0`, where
/// `a1 >= 0`, `a2 >= 0`, and at least one is positive.
#[inline(always)]
fn solve_interior_two_pole(p: f64, a1: f64, a2: f64) -> f64 {
	let scale = p.abs().max(a1).max(a2);
	if scale == 0.0 || !scale.is_finite() {
		return f64::NAN;
	}
	let (p, a1, a2) = if !(1e-100..=1e100).contains(&scale) {
		(p / scale, a1 / scale, a2 / scale)
	} else {
		(p, a1, a2)
	};
	let b = p + a1 + a2;
	let s = p - a1 + a2;
	let disc = sqrt_f64(s * s + 4.0 * a1 * a2);
	if b >= 0.0 {
		(2.0 * a1) / (b + disc)
	} else {
		(b - disc) / (2.0 * p)
	}
}

/// Unique positive root `tau > 0` of `a - a1 / (delta + tau) - a2 / tau = 0`, where
/// `a > 0`, `delta >= 0`, `a1 >= 0`, and `a2 > 0`.
#[inline(always)]
fn solve_last_two_pole(a: f64, delta: f64, a1: f64, a2: f64) -> f64 {
	if !a.is_finite() || a <= 0.0 {
		return f64::NAN;
	}
	if delta <= 0.0 {
		return (a1 + a2) / a;
	}
	let p = a * delta;
	if !p.is_finite() {
		return f64::NAN;
	}
	if p == 0.0 {
		return (a1 + a2) / a;
	}
	let scale = p.max(a1).max(a2);
	if scale == 0.0 || !scale.is_finite() {
		return f64::NAN;
	}
	let (p, a1, a2) = if !(1e-100..=1e100).contains(&scale) {
		(p / scale, a1 / scale, a2 / scale)
	} else {
		(p, a1, a2)
	};
	let b = p - a1 - a2;
	let s = p - a1 + a2;
	let disc = sqrt_f64(s * s + 4.0 * a1 * a2);
	let u = if b <= 0.0 {
		(-b + disc) / (2.0 * p)
	} else {
		(2.0 * a2) / (b + disc)
	};
	u * delta
}

#[inline(always)]
fn eval_range_f64<S: pulp::Simd>(
	simd: S,
	d: &[f64],
	z: &[f64],
	shift: f64,
	mu: f64,
) -> (f64, f64) {
	let (d_v, d_tail) = S::as_simd_f64s(d);
	let (z_v, z_tail) = S::as_simd_f64s(z);
	let v_shift = simd.splat_f64s(shift);
	let v_mu = simd.splat_f64s(mu);
	let zero = simd.splat_f64s(0.0);
	let mut sum_f0 = zero;
	let mut sum_df0 = zero;
	let mut sum_f1 = zero;
	let mut sum_df1 = zero;
	let mut d_pairs = d_v.chunks_exact(2);
	let mut z_pairs = z_v.chunks_exact(2);
	for (dp, zp) in (&mut d_pairs).zip(&mut z_pairs) {
		let denom0 = simd.sub_f64s(simd.sub_f64s(dp[0], v_shift), v_mu);
		let denom1 = simd.sub_f64s(simd.sub_f64s(dp[1], v_shift), v_mu);
		let q0 = simd.div_f64s(zp[0], denom0);
		let q1 = simd.div_f64s(zp[1], denom1);
		sum_f0 = simd.mul_add_e_f64s(zp[0], q0, sum_f0);
		sum_f1 = simd.mul_add_e_f64s(zp[1], q1, sum_f1);
		sum_df0 = simd.mul_add_e_f64s(q0, q0, sum_df0);
		sum_df1 = simd.mul_add_e_f64s(q1, q1, sum_df1);
	}
	for (&dv, &zv) in d_pairs.remainder().iter().zip(z_pairs.remainder()) {
		let denom = simd.sub_f64s(simd.sub_f64s(dv, v_shift), v_mu);
		let q = simd.div_f64s(zv, denom);
		sum_f0 = simd.mul_add_e_f64s(zv, q, sum_f0);
		sum_df0 = simd.mul_add_e_f64s(q, q, sum_df0);
	}
	let mut f = simd.reduce_sum_f64s(simd.add_f64s(sum_f0, sum_f1));
	let mut df = simd.reduce_sum_f64s(simd.add_f64s(sum_df0, sum_df1));
	for (&ds, &zs) in d_tail.iter().zip(z_tail) {
		let q = zs / ((ds - shift) - mu);
		f += zs * q;
		df += q * q;
	}
	(f, df)
}

#[inline(always)]
fn eval_range_f32<S: pulp::Simd>(
	simd: S,
	d: &[f32],
	z: &[f32],
	shift: f32,
	mu: f32,
) -> (f64, f64) {
	let (d_v, d_tail) = S::as_simd_f32s(d);
	let (z_v, z_tail) = S::as_simd_f32s(z);
	let v_shift = simd.splat_f32s(shift);
	let v_mu = simd.splat_f32s(mu);
	let zero = simd.splat_f32s(0.0);
	let mut sum_f0 = zero;
	let mut sum_df0 = zero;
	let mut sum_f1 = zero;
	let mut sum_df1 = zero;
	let mut d_pairs = d_v.chunks_exact(2);
	let mut z_pairs = z_v.chunks_exact(2);
	for (dp, zp) in (&mut d_pairs).zip(&mut z_pairs) {
		let denom0 = simd.sub_f32s(simd.sub_f32s(dp[0], v_shift), v_mu);
		let denom1 = simd.sub_f32s(simd.sub_f32s(dp[1], v_shift), v_mu);
		let q0 = simd.div_f32s(zp[0], denom0);
		let q1 = simd.div_f32s(zp[1], denom1);
		sum_f0 = simd.mul_add_e_f32s(zp[0], q0, sum_f0);
		sum_f1 = simd.mul_add_e_f32s(zp[1], q1, sum_f1);
		sum_df0 = simd.mul_add_e_f32s(q0, q0, sum_df0);
		sum_df1 = simd.mul_add_e_f32s(q1, q1, sum_df1);
	}
	for (&dv, &zv) in d_pairs.remainder().iter().zip(z_pairs.remainder()) {
		let denom = simd.sub_f32s(simd.sub_f32s(dv, v_shift), v_mu);
		let q = simd.div_f32s(zv, denom);
		sum_f0 = simd.mul_add_e_f32s(zv, q, sum_f0);
		sum_df0 = simd.mul_add_e_f32s(q, q, sum_df0);
	}
	let mut f = simd.reduce_sum_f32s(simd.add_f32s(sum_f0, sum_f1)) as f64;
	let mut df = simd.reduce_sum_f32s(simd.add_f32s(sum_df0, sum_df1)) as f64;
	for (&ds, &zs) in d_tail.iter().zip(z_tail) {
		let q = zs / ((ds - shift) - mu);
		f += (zs * q) as f64;
		df += (q * q) as f64;
	}
	(f, df)
}

#[inline(always)]
fn secular_root_interior_f64<S: pulp::Simd, const CHECKED: bool>(
	simd: S,
	i: usize,
	d: &[f64],
	z: &[f64],
	rho_recip: f64,
) -> (f64, f64) {
	let left = d[i];
	let right = d[i + 1];
	if left.is_nan() || right.is_nan() {
		return (f64::NAN, f64::NAN);
	}
	let delta = right - left;
	if !delta.is_finite() || delta <= 0.0 {
		return (left, 0.0);
	}
	let half = 0.5 * delta;
	if half == 0.0 {
		return (left, 0.0);
	}
	let zi = z[i];
	let zi1 = z[i + 1];
	let zi2 = zi * zi;
	let zi1_2 = zi1 * zi1;
	let d_left = &d[..i];
	let z_left = &z[..i];
	let d_right = &d[i + 2..];
	let z_right = &z[i + 2..];

	let (mut psi_rest, mut dpsi_rest) =
		eval_range_f64(simd, d_left, z_left, left, half);
	let (mut phi_rest, mut dphi_rest) =
		eval_range_f64(simd, d_right, z_right, left, half);
	let mut delta1 = -half;
	let mut delta2 = delta - half;
	let mut psi = psi_rest + zi * (zi / delta1);
	let mut phi = phi_rest + zi1 * (zi1 / delta2);
	let mut f = (rho_recip + psi) + phi;
	if f == 0.0 {
		return (left, half);
	}

	let near_left = f > 0.0;
	let shift = if near_left { left } else { right };
	let mut lo = 0.0_f64;
	let mut hi = half;
	let mut tau = half;
	let mut prev_abs_f = f64::INFINITY;
	let mut stagnant = 0u32;
	let n_bound = (d.len() as f64 + 8.0) * f64::EPSILON;

	for _ in 0..MAX_ITERS {
		if f.is_nan() {
			return (shift, f64::NAN);
		}
		let mag = rho_recip - psi + phi;
		if f.abs() <= 4.0 * f64::EPSILON * mag {
			return (shift, if near_left { tau } else { -tau });
		}
		let move_up = if near_left { f < 0.0 } else { f > 0.0 };
		if move_up {
			lo = tau;
		} else {
			hi = tau;
		}
		if hi - lo <= 2.0 * f64::EPSILON * hi {
			let mid = lo + 0.5 * (hi - lo);
			return (shift, if near_left { mid } else { -mid });
		}

		let abs_f = f.abs();
		if abs_f > 0.5 * prev_abs_f {
			stagnant += 1;
		} else {
			stagnant = 0;
		}
		prev_abs_f = abs_f;

		let mut next = if stagnant < 2 {
			let a1 = zi2 + delta1 * (delta1 * dpsi_rest);
			let a2 = zi1_2 + delta2 * (delta2 * dphi_rest);
			let c1 = psi_rest - delta1 * dpsi_rest;
			let c2 = phi_rest - delta2 * dphi_rest;
			let a = (rho_recip + c1) + c2;
			let u = if near_left {
				solve_interior_two_pole(a * delta, a1, a2)
			} else {
				solve_interior_two_pole(-a * delta, a2, a1)
			};
			u * delta
		} else {
			stagnant = 0;
			f64::NAN
		};

		if next.is_finite()
			&& (next - tau).abs() <= 2.0 * f64::EPSILON * tau.max(next)
			&& abs_f <= n_bound * mag
		{
			let best = if next > lo && next < hi { next } else { tau };
			return (shift, if near_left { best } else { -best });
		}

		if !next.is_finite() || next <= lo || next >= hi {
			next = if lo == 0.0 {
				let g = 0.125 * hi;
				if g > 0.0 { g } else { 0.5 * hi }
			} else if hi > 16.0 * lo {
				sqrt_f64(lo) * sqrt_f64(hi)
			} else {
				lo + 0.5 * (hi - lo)
			};
			if next <= lo || next >= hi {
				return (shift, if near_left { tau } else { -tau });
			}
		}

		tau = next;
		let mu = if near_left { tau } else { -tau };
		(psi_rest, dpsi_rest) = eval_range_f64(simd, d_left, z_left, shift, mu);
		(phi_rest, dphi_rest) =
			eval_range_f64(simd, d_right, z_right, shift, mu);
		if near_left {
			delta1 = -tau;
			delta2 = delta - tau;
		} else {
			delta1 = -delta + tau;
			delta2 = tau;
		}
		psi = psi_rest + zi * (zi / delta1);
		phi = phi_rest + zi1 * (zi1 / delta2);
		f = (rho_recip + psi) + phi;
	}

	let mid = if lo > 0.0 { lo + 0.5 * (hi - lo) } else { tau };
	assert!(!CHECKED, "secular root did not converge");
	(shift, if near_left { mid } else { -mid })
}

#[inline(always)]
fn secular_root_last_f64<S: pulp::Simd, const CHECKED: bool>(
	simd: S,
	d: &[f64],
	z: &[f64],
	rho: f64,
	rho_recip: f64,
) -> (f64, f64) {
	let n = d.len();
	let shift = d[n - 1];
	let zn1 = z[n - 1];
	if n == 1 {
		return (shift, (rho * zn1) * zn1);
	}
	let zn2 = z[n - 2];
	let zn1_2 = zn1 * zn1;
	let zn2_2 = zn2 * zn2;
	let delta = shift - d[n - 2];
	let d_far = &d[..n - 2];
	let z_far = &z[..n - 2];

	let mut w_rest = 0.0_f64;
	for &zk in &z[..n - 1] {
		w_rest += zk * zk;
	}
	let z_norm2 = w_rest + zn1_2;
	if z_norm2 == 0.0 {
		return (shift, 0.0);
	}
	let mut lo = 0.0_f64;
	let mut hi = (rho * z_norm2) * (1.0 + (n as f64 + 4.0) * f64::EPSILON);
	if !hi.is_finite() || hi <= 0.0 {
		hi = rho * z_norm2;
	}
	if !hi.is_finite() || hi <= 0.0 {
		return (shift, hi);
	}

	let mut tau = solve_last_two_pole(rho_recip, delta, w_rest, zn1_2);
	if !tau.is_finite() || tau <= 0.0 || tau > hi {
		tau = 0.5 * hi;
	}

	let mut prev_abs_f = f64::INFINITY;
	let mut stagnant = 0u32;
	let n_bound = (n as f64 + 8.0) * f64::EPSILON;

	for _ in 0..MAX_ITERS {
		let (psi_far, dpsi_far) =
			eval_range_f64(simd, d_far, z_far, shift, tau);
		let delta1 = -delta - tau;
		let delta2 = -tau;
		let psi = (psi_far + zn2 * (zn2 / delta1)) + zn1 * (zn1 / delta2);
		let f = rho_recip + psi;
		if f.is_nan() {
			return (shift, f64::NAN);
		}

		let mag = rho_recip - psi;
		if f.abs() <= 4.0 * f64::EPSILON * mag {
			return (shift, tau);
		}
		if f < 0.0 {
			lo = tau;
			if lo >= hi {
				hi = 2.0 * lo;
				if !hi.is_finite() {
					return (shift, lo);
				}
			}
		} else {
			hi = tau;
		}
		if hi - lo <= 2.0 * f64::EPSILON * hi {
			return (shift, lo + 0.5 * (hi - lo));
		}

		let abs_f = f.abs();
		if abs_f > 0.5 * prev_abs_f {
			stagnant += 1;
		} else {
			stagnant = 0;
		}
		prev_abs_f = abs_f;

		let mut next = if stagnant < 2 {
			let a1 = zn2_2 + delta1 * (delta1 * dpsi_far);
			let c1 = psi_far - delta1 * dpsi_far;
			let a = rho_recip + c1;
			solve_last_two_pole(a, delta, a1, zn1_2)
		} else {
			stagnant = 0;
			f64::NAN
		};

		if next.is_finite()
			&& (next - tau).abs() <= 2.0 * f64::EPSILON * tau.max(next)
			&& abs_f <= n_bound * mag
		{
			let best = if next > lo && next < hi { next } else { tau };
			return (shift, best);
		}

		if !next.is_finite() || next <= lo || next >= hi {
			next = if lo == 0.0 {
				let g = 0.125 * hi;
				if g > 0.0 { g } else { 0.5 * hi }
			} else if hi > 16.0 * lo {
				sqrt_f64(lo) * sqrt_f64(hi)
			} else {
				lo + 0.5 * (hi - lo)
			};
			if next <= lo || next >= hi {
				return (shift, tau);
			}
		}

		tau = next;
	}

	let mid = if lo > 0.0 { lo + 0.5 * (hi - lo) } else { tau };
	assert!(!CHECKED, "secular root did not converge");
	(shift, mid)
}

#[inline(always)]
fn secular_root_interior_f32<S: pulp::Simd, const CHECKED: bool>(
	simd: S,
	i: usize,
	d: &[f32],
	z: &[f32],
	rho_recip: f64,
) -> (f32, f32) {
	let left = d[i];
	let right = d[i + 1];
	if left.is_nan() || right.is_nan() {
		return (f32::NAN, f32::NAN);
	}
	let delta = (right as f64) - (left as f64);
	if !delta.is_finite() || delta <= 0.0 {
		return (left, 0.0);
	}
	let half = (0.5 * delta) as f32;
	if half == 0.0 {
		return (left, 0.0);
	}
	let half_f64 = half as f64;
	let zi = z[i] as f64;
	let zi1 = z[i + 1] as f64;
	let zi2 = zi * zi;
	let zi1_2 = zi1 * zi1;
	let d_left = &d[..i];
	let z_left = &z[..i];
	let d_right = &d[i + 2..];
	let z_right = &z[i + 2..];

	let (mut psi_rest, mut dpsi_rest) =
		eval_range_f32(simd, d_left, z_left, left, half);
	let (mut phi_rest, mut dphi_rest) =
		eval_range_f32(simd, d_right, z_right, left, half);
	let mut delta1 = -half_f64;
	let mut delta2 = delta - half_f64;
	let mut psi = psi_rest + zi * (zi / delta1);
	let mut phi = phi_rest + zi1 * (zi1 / delta2);
	let mut f = (rho_recip + psi) + phi;
	if f == 0.0 {
		return (left, half);
	}

	let near_left = f > 0.0;
	let shift = if near_left { left } else { right };
	let mut lo = 0.0_f32;
	let mut hi = half;
	let mut tau = half;
	let mut prev_abs_f = f64::INFINITY;
	let mut stagnant = 0u32;
	let eps_f64 = f32::EPSILON as f64;
	let n_bound = (d.len() as f64 + 8.0) * eps_f64;

	for _ in 0..MAX_ITERS {
		if f.is_nan() {
			return (shift, f32::NAN);
		}
		let mag = rho_recip - psi + phi;
		if f.abs() <= 4.0 * eps_f64 * mag {
			return (shift, if near_left { tau } else { -tau });
		}
		let move_up = if near_left { f < 0.0 } else { f > 0.0 };
		if move_up {
			lo = tau;
		} else {
			hi = tau;
		}
		if hi - lo <= 2.0 * f32::EPSILON * hi {
			let mid = lo + 0.5 * (hi - lo);
			return (shift, if near_left { mid } else { -mid });
		}

		let abs_f = f.abs();
		if abs_f > 0.5 * prev_abs_f {
			stagnant += 1;
		} else {
			stagnant = 0;
		}
		prev_abs_f = abs_f;

		let mut next = if stagnant < 2 {
			let a1 = zi2 + delta1 * (delta1 * dpsi_rest);
			let a2 = zi1_2 + delta2 * (delta2 * dphi_rest);
			let c1 = psi_rest - delta1 * dpsi_rest;
			let c2 = phi_rest - delta2 * dphi_rest;
			let a = (rho_recip + c1) + c2;
			let u = if near_left {
				solve_interior_two_pole(a * delta, a1, a2)
			} else {
				solve_interior_two_pole(-a * delta, a2, a1)
			};
			(u * delta) as f32
		} else {
			stagnant = 0;
			f32::NAN
		};

		if next.is_finite()
			&& (next - tau).abs() <= 2.0 * f32::EPSILON * tau.max(next)
			&& abs_f <= n_bound * mag
		{
			let best = if next > lo && next < hi { next } else { tau };
			return (shift, if near_left { best } else { -best });
		}

		if !next.is_finite() || next <= lo || next >= hi {
			next = if lo == 0.0 {
				let g = 0.125 * hi;
				if g > 0.0 { g } else { 0.5 * hi }
			} else if hi > 16.0 * lo {
				(sqrt_f64(lo as f64) * sqrt_f64(hi as f64)) as f32
			} else {
				lo + 0.5 * (hi - lo)
			};
			if next <= lo || next >= hi {
				return (shift, if near_left { tau } else { -tau });
			}
		}

		tau = next;
		let mu = if near_left { tau } else { -tau };
		(psi_rest, dpsi_rest) = eval_range_f32(simd, d_left, z_left, shift, mu);
		(phi_rest, dphi_rest) =
			eval_range_f32(simd, d_right, z_right, shift, mu);
		let tau_f64 = tau as f64;
		if near_left {
			delta1 = -tau_f64;
			delta2 = delta - tau_f64;
		} else {
			delta1 = -delta + tau_f64;
			delta2 = tau_f64;
		}
		psi = psi_rest + zi * (zi / delta1);
		phi = phi_rest + zi1 * (zi1 / delta2);
		f = (rho_recip + psi) + phi;
	}

	let mid = if lo > 0.0 { lo + 0.5 * (hi - lo) } else { tau };
	assert!(!CHECKED, "secular root did not converge");
	(shift, if near_left { mid } else { -mid })
}

#[inline(always)]
fn secular_root_last_f32<S: pulp::Simd, const CHECKED: bool>(
	simd: S,
	d: &[f32],
	z: &[f32],
	rho: f64,
	rho_recip: f64,
) -> (f32, f32) {
	let n = d.len();
	let shift = d[n - 1];
	let zn1 = z[n - 1] as f64;
	if n == 1 {
		return (shift, ((rho * zn1) * zn1) as f32);
	}
	let zn2 = z[n - 2] as f64;
	let zn1_2 = zn1 * zn1;
	let zn2_2 = zn2 * zn2;
	let delta = (shift as f64) - (d[n - 2] as f64);
	let d_far = &d[..n - 2];
	let z_far = &z[..n - 2];

	let mut w_rest = 0.0_f64;
	for &zk in &z[..n - 1] {
		let zk = zk as f64;
		w_rest += zk * zk;
	}
	let z_norm2 = w_rest + zn1_2;
	if z_norm2 == 0.0 {
		return (shift, 0.0);
	}
	let eps_f64 = f32::EPSILON as f64;
	let mut lo = 0.0_f32;
	let hi_f64 = (rho * z_norm2) * (1.0 + (n as f64 + 4.0) * eps_f64);
	let mut hi = if hi_f64.is_finite() && hi_f64 > 0.0 {
		hi_f64 as f32
	} else {
		(rho * z_norm2) as f32
	};
	if !hi.is_finite() || hi <= 0.0 {
		return (shift, hi);
	}

	let tau_init = solve_last_two_pole(rho_recip, delta, w_rest, zn1_2) as f32;
	let mut tau = if tau_init.is_finite() && tau_init > 0.0 && tau_init <= hi {
		tau_init
	} else {
		0.5 * hi
	};

	let mut prev_abs_f = f64::INFINITY;
	let mut stagnant = 0u32;
	let n_bound = (n as f64 + 8.0) * eps_f64;

	for _ in 0..MAX_ITERS {
		let (psi_far, dpsi_far) =
			eval_range_f32(simd, d_far, z_far, shift, tau);
		let tau_f64 = tau as f64;
		let delta1 = -delta - tau_f64;
		let delta2 = -tau_f64;
		let psi = (psi_far + zn2 * (zn2 / delta1)) + zn1 * (zn1 / delta2);
		let f = rho_recip + psi;
		if f.is_nan() {
			return (shift, f32::NAN);
		}

		let mag = rho_recip - psi;
		if f.abs() <= 4.0 * eps_f64 * mag {
			return (shift, tau);
		}
		if f < 0.0 {
			lo = tau;
			if lo >= hi {
				hi = 2.0 * lo;
				if !hi.is_finite() {
					return (shift, lo);
				}
			}
		} else {
			hi = tau;
		}
		if hi - lo <= 2.0 * f32::EPSILON * hi {
			return (shift, lo + 0.5 * (hi - lo));
		}

		let abs_f = f.abs();
		if abs_f > 0.5 * prev_abs_f {
			stagnant += 1;
		} else {
			stagnant = 0;
		}
		prev_abs_f = abs_f;

		let mut next = if stagnant < 2 {
			let a1 = zn2_2 + delta1 * (delta1 * dpsi_far);
			let c1 = psi_far - delta1 * dpsi_far;
			let a = rho_recip + c1;
			solve_last_two_pole(a, delta, a1, zn1_2) as f32
		} else {
			stagnant = 0;
			f32::NAN
		};

		if next.is_finite()
			&& (next - tau).abs() <= 2.0 * f32::EPSILON * tau.max(next)
			&& abs_f <= n_bound * mag
		{
			let best = if next > lo && next < hi { next } else { tau };
			return (shift, best);
		}

		if !next.is_finite() || next <= lo || next >= hi {
			next = if lo == 0.0 {
				let g = 0.125 * hi;
				if g > 0.0 { g } else { 0.5 * hi }
			} else if hi > 16.0 * lo {
				(sqrt_f64(lo as f64) * sqrt_f64(hi as f64)) as f32
			} else {
				lo + 0.5 * (hi - lo)
			};
			if next <= lo || next >= hi {
				return (shift, tau);
			}
		}

		tau = next;
	}

	let mid = if lo > 0.0 { lo + 0.5 * (hi - lo) } else { tau };
	assert!(!CHECKED, "secular root did not converge");
	(shift, mid)
}

fn solve_range_f64<const CHECKED: bool>(
	start: usize,
	mus: &mut [f64],
	shifts: &mut [f64],
	d: &[f64],
	z: &[f64],
	rho: f64,
	rho_recip: f64,
) {
	struct Impl<'a, const CHECKED: bool> {
		start: usize,
		mus: &'a mut [f64],
		shifts: &'a mut [f64],
		d: &'a [f64],
		z: &'a [f64],
		rho: f64,
		rho_recip: f64,
	}
	impl<const CHECKED: bool> pulp::WithSimd for Impl<'_, CHECKED> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				start,
				mus,
				shifts,
				d,
				z,
				rho,
				rho_recip,
			} = self;
			let n = d.len();
			for (offset, (mu, shift)) in
				mus.iter_mut().zip(shifts.iter_mut()).enumerate()
			{
				let i = start + offset;
				let (s, m) = if i + 1 == n {
					secular_root_last_f64::<S, CHECKED>(
						simd, d, z, rho, rho_recip,
					)
				} else {
					secular_root_interior_f64::<S, CHECKED>(
						simd, i, d, z, rho_recip,
					)
				};
				*shift = s;
				*mu = m;
			}
		}
	}
	<f64 as ComplexField>::Arch::default().dispatch(Impl::<CHECKED> {
		start,
		mus,
		shifts,
		d,
		z,
		rho,
		rho_recip,
	});
}

fn solve_range_f32<const CHECKED: bool>(
	start: usize,
	mus: &mut [f32],
	shifts: &mut [f32],
	d: &[f32],
	z: &[f32],
	rho: f64,
	rho_recip: f64,
) {
	struct Impl<'a, const CHECKED: bool> {
		start: usize,
		mus: &'a mut [f32],
		shifts: &'a mut [f32],
		d: &'a [f32],
		z: &'a [f32],
		rho: f64,
		rho_recip: f64,
	}
	impl<const CHECKED: bool> pulp::WithSimd for Impl<'_, CHECKED> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				start,
				mus,
				shifts,
				d,
				z,
				rho,
				rho_recip,
			} = self;
			let n = d.len();
			for (offset, (mu, shift)) in
				mus.iter_mut().zip(shifts.iter_mut()).enumerate()
			{
				let i = start + offset;
				let (s, m) = if i + 1 == n {
					secular_root_last_f32::<S, CHECKED>(
						simd, d, z, rho, rho_recip,
					)
				} else {
					secular_root_interior_f32::<S, CHECKED>(
						simd, i, d, z, rho_recip,
					)
				};
				*shift = s;
				*mu = m;
			}
		}
	}
	<f32 as ComplexField>::Arch::default().dispatch(Impl::<CHECKED> {
		start,
		mus,
		shifts,
		d,
		z,
		rho,
		rho_recip,
	});
}

pub(super) fn compute_eigenvalues_f64(
	mus: &mut [f64],
	shifts: &mut [f64],
	d: &[f64],
	z: &[f64],
	rho: f64,
	width: usize,
	par: Par,
) {
	let n = d.len();
	if n == 0 {
		return;
	}
	let rho_recip = rho.recip();
	if width < 2 {
		solve_range_f64::<false>(0, mus, shifts, d, z, rho, rho_recip);
		return;
	}
	#[cfg(feature = "rayon")]
	{
		use rayon::prelude::*;
		let chunk_size = n.div_ceil(width);
		crate::utils::thread::with_width(par, width, |par| {
			crate::utils::thread::for_each(
				par,
				width,
				mus.par_chunks_mut(chunk_size)
					.zip(shifts.par_chunks_mut(chunk_size))
					.enumerate(),
				|(chunk_idx, (mus_chunk, shifts_chunk))| {
					solve_range_f64::<false>(
						chunk_idx * chunk_size,
						mus_chunk,
						shifts_chunk,
						d,
						z,
						rho,
						rho_recip,
					);
				},
			);
		});
	}
	#[cfg(not(feature = "rayon"))]
	{
		let _ = par;
		unreachable!("a width of two or more needs a team");
	}
}

pub(super) fn compute_eigenvalues_f32(
	mus: &mut [f32],
	shifts: &mut [f32],
	d: &[f32],
	z: &[f32],
	rho: f32,
	width: usize,
	par: Par,
) {
	let n = d.len();
	if n == 0 {
		return;
	}
	let rho_f64 = rho as f64;
	let rho_recip = rho_f64.recip();
	if width < 2 {
		solve_range_f32::<false>(0, mus, shifts, d, z, rho_f64, rho_recip);
		return;
	}
	#[cfg(feature = "rayon")]
	{
		use rayon::prelude::*;
		let chunk_size = n.div_ceil(width);
		crate::utils::thread::with_width(par, width, |par| {
			crate::utils::thread::for_each(
				par,
				width,
				mus.par_chunks_mut(chunk_size)
					.zip(shifts.par_chunks_mut(chunk_size))
					.enumerate(),
				|(chunk_idx, (mus_chunk, shifts_chunk))| {
					solve_range_f32::<false>(
						chunk_idx * chunk_size,
						mus_chunk,
						shifts_chunk,
						d,
						z,
						rho_f64,
						rho_recip,
					);
				},
			);
		});
	}
	#[cfg(not(feature = "rayon"))]
	{
		let _ = par;
		unreachable!("a width of two or more needs a team");
	}
}

/// Computes root `i` of `1/rho + sum_k z[k]^2 / (d[k] - lambda) = 0`.
///
/// Returns `(shift, mu)` with `lambda = shift + mu`. Use
/// `(d[k] - shift) - mu` to compute the distance to a pole without rounding
/// `lambda` first. Roots are indexed from zero in increasing order: root `i`
/// is between `d[i]` and `d[i + 1]`, or above `d[i]` for the last root.
/// Unlike LAPACK `?laed4`, these are the outputs even for sizes one and two.
///
/// The poles must be strictly increasing, the weights must be nonzero, and
/// `rho` must be positive. All inputs must be finite. The weights need not be
/// normalized. The caller must deflate repeated poles and zero weights.
///
/// This function can be called from worker threads without scratch or allocation
/// by the solver. Its result is bitwise identical to the corresponding entry
/// from [`secular_roots`], independent of range and team size.
///
/// # Panics
///
/// Panics if the lengths differ, `i` is out of range, the views do not have
/// unit forward stride, or the input violates the conditions above. Panics if
/// a native solve exhausts its iterations or the result has no finite, nonzero
/// correction. Inputs must be scaled so the solver's intermediate arithmetic
/// does not overflow or underflow.
///
/// # Example
///
/// ```
/// use colmat::{ColRef, linalg::evd::secular::secular_root};
/// let d = ColRef::from_slice(&[3.0_f64]);
/// let z = ColRef::from_slice(&[2.0_f64]);
/// let (shift, mu) = secular_root(0, d, z, 0.5);
/// assert_eq!((shift, mu), (3.0, 2.0));
/// ```
#[track_caller]
pub fn secular_root<T: RealField>(
	i: usize,
	d: ColRef<'_, T>,
	z: ColRef<'_, T>,
	rho: T,
) -> (T, T) {
	let mut shift = zero();
	let mut mu = zero();
	secular_roots(
		i,
		ColMut::from_slice_mut(core::slice::from_mut(&mut shift)),
		ColMut::from_slice_mut(core::slice::from_mut(&mut mu)),
		d,
		z,
		rho,
		Par::Seq,
	);
	(shift, mu)
}

/// Computes roots `first .. first + mus.nrows()` into `shifts` and `mus`.
///
/// See [`secular_root`] for the equation, input conditions and the meaning of
/// each `(shift, mu)` pair. All views must have unit forward stride. An empty
/// range is allowed, including one starting at `d.nrows()`.
///
/// # Panics
///
/// Panics on mismatched input or output lengths, an out-of-range interval,
/// or the invalid inputs and numerical failures listed in [`secular_root`].
/// On numerical failure the outputs may be partially written.
#[track_caller]
pub fn secular_roots<T: RealField>(
	first: usize,
	shifts: ColMut<'_, T>,
	mus: ColMut<'_, T>,
	d: ColRef<'_, T>,
	z: ColRef<'_, T>,
	rho: T,
	par: Par<'_>,
) {
	let n = d.nrows();
	let count = mus.nrows();
	assert_eq!(z.nrows(), n);
	assert_eq!(shifts.nrows(), count);
	assert!(first <= n && count <= n - first);
	let d = d
		.try_as_col_major()
		.expect("d must have unit forward stride");
	let z = z
		.try_as_col_major()
		.expect("z must have unit forward stride");
	let shifts = shifts
		.try_as_col_major_mut()
		.expect("shifts must have unit forward stride")
		.as_slice_mut();
	let mus = mus
		.try_as_col_major_mut()
		.expect("mus must have unit forward stride")
		.as_slice_mut();
	assert!(
		is_finite(&rho) && rho > zero(),
		"rho must be finite and positive"
	);
	assert!(
		d.as_slice().iter().all(is_finite)
			&& d.as_slice().windows(2).all(|p| p[0] < p[1]),
		"poles must be finite and strictly increasing"
	);
	assert!(
		z.as_slice().iter().all(|w| is_finite(w) && *w != zero()),
		"weights must be finite and nonzero"
	);
	if count == 0 {
		return;
	}

	let solve = |start, shifts: &mut [T], mus: &mut [T]| {
		if const { T::IS_NATIVE_F64 } {
			// SAFETY: the native type flag guarantees each T is f64.
			unsafe {
				let rho: f64 = crate::hacks::coerce(rho.copy());
				solve_range_f64::<true>(
					start,
					crate::hacks::coerce(&mut *mus),
					crate::hacks::coerce(&mut *shifts),
					crate::hacks::coerce(d.as_slice()),
					crate::hacks::coerce(z.as_slice()),
					rho,
					rho.recip(),
				);
			}
		} else if const { T::IS_NATIVE_F32 } {
			// SAFETY: the native type flag guarantees each T is f32.
			unsafe {
				let rho: f32 = crate::hacks::coerce(rho.copy());
				let rho = rho as f64;
				solve_range_f32::<true>(
					start,
					crate::hacks::coerce(&mut *mus),
					crate::hacks::coerce(&mut *shifts),
					crate::hacks::coerce(d.as_slice()),
					crate::hacks::coerce(z.as_slice()),
					rho,
					rho.recip(),
				);
			}
		} else {
			let rho_recip = rho.recip();
			for (offset, (shift, mu)) in
				shifts.iter_mut().zip(mus.iter_mut()).enumerate()
			{
				(*shift, *mu) = super::secular_root::<T, true>(
					start + offset,
					d,
					z,
					&rho,
					&rho_recip,
					n,
				);
			}
		}
		assert!(
			shifts.iter().all(is_finite)
				&& mus.iter().all(|m| is_finite(m) && *m != zero()),
			"secular root correction is not representable"
		);
	};
	#[cfg(feature = "rayon")]
	{
		use rayon::prelude::*;
		let width = par.degree().min(count);
		if width > 1 {
			let chunk_size = count.div_ceil(width);
			crate::utils::thread::with_width(par, width, |par| {
				crate::utils::thread::for_each(
					par,
					width,
					shifts
						.par_chunks_mut(chunk_size)
						.zip(mus.par_chunks_mut(chunk_size))
						.enumerate(),
					|(chunk, (shifts, mus))| {
						solve(first + chunk * chunk_size, shifts, mus)
					},
				);
			});
			return;
		}
	}
	#[cfg(not(feature = "rayon"))]
	let _ = par;
	solve(first, shifts, mus);
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::assert;

	fn eval_exact_f64(
		shift: f64,
		mu: f64,
		d: &[f64],
		z: &[f64],
		rho: f64,
	) -> (f64, f64) {
		let rho_recip = rho.recip();
		let mut sum = rho_recip;
		let mut mag = rho_recip;
		for (&dk, &zk) in d.iter().zip(z) {
			let term = zk * (zk / ((dk - shift) - mu));
			sum += term;
			mag += term.abs();
		}
		(sum, mag)
	}

	#[test]
	fn tiny_weight_roots_stay_accurate_near_poles() {
		// Mirror `bidiag_svd::test_secular_eq_flat_away_from_root`: tiny weight on either pole
		// or the last pole forces the root within `tiny^2` of the pole while `f` is flat away from it.
		for tiny in [1e-6_f64, 1e-13 / 65.0_f64.sqrt(), 1e-30] {
			// Near left pole (`i = 0`), right pole (`i = 0`), and last pole (`i = 1`).
			for (z, rho) in
				[([tiny, 1.0], 1.0), ([1.0, tiny], 1.0), ([0.5, tiny], 1.0)]
			{
				let d = [0.0_f64, 0.0483274904722646];
				let mut mus = [0.0; 2];
				let mut shifts = [0.0; 2];
				compute_eigenvalues_f64(
					&mut mus,
					&mut shifts,
					&d,
					&z,
					rho,
					1,
					Par::Seq,
				);
				for i in 0..2 {
					let lambda = shifts[i] + mus[i];
					assert!(lambda.is_finite());
					assert!(mus[i] != 0.0, "root {i} must stay off the pole");
					assert!(lambda >= d[i]);
					if i == 0 {
						assert!(lambda <= d[1]);
					}
					let (res, mag) =
						eval_exact_f64(shifts[i], mus[i], &d, &z, rho);
					assert!(
						res.abs() <= 16.0 * f64::EPSILON * mag,
						"tiny={tiny:e} i={i}: res={res:e}, mag={mag:e}"
					);
				}
			}
		}

		// Multi-pole (`n = 37`, exercises 2x-unrolled SIMD + remainder + tail through AVX-512)
		// with tiny weights at left, interior, and last poles for both `f64` and `f32`.
		let n = 37usize;
		let d64: Vec<f64> = (0..n).map(|i| -9.0 + 0.5 * i as f64).collect();
		for &tiny_idx in &[0usize, 18, 19, n - 1] {
			let mut z64 = vec![0.15_f64; n];
			z64[tiny_idx] = 1e-14;
			let mut mus = vec![0.0_f64; n];
			let mut shifts = vec![0.0_f64; n];
			compute_eigenvalues_f64(
				&mut mus,
				&mut shifts,
				&d64,
				&z64,
				1.25,
				1,
				Par::Seq,
			);
			for i in 0..n {
				let lambda = shifts[i] + mus[i];
				assert!(lambda.is_finite());
				assert!(mus[i] != 0.0);
				assert!(
					lambda > d64[i] || (shifts[i] == d64[i] && mus[i] > 0.0)
				);
				if i + 1 < n {
					assert!(
						lambda < d64[i + 1]
							|| (shifts[i] == d64[i + 1] && mus[i] < 0.0)
					);
				}
				let (res, mag) =
					eval_exact_f64(shifts[i], mus[i], &d64, &z64, 1.25);
				assert!(
					res.abs() <= (n as f64 + 16.0) * f64::EPSILON * mag,
					"f64 n={n} tiny_idx={tiny_idx} i={i}: res={res:e}, mag={mag:e}"
				);
			}

			let d32: Vec<f32> = d64.iter().map(|&x| x as f32).collect();
			let mut z32 = vec![0.15_f32; n];
			z32[tiny_idx] = 1e-6_f32;
			let mut m32 = vec![0.0_f32; n];
			let mut s32 = vec![0.0_f32; n];
			compute_eigenvalues_f32(
				&mut m32,
				&mut s32,
				&d32,
				&z32,
				1.25,
				1,
				Par::Seq,
			);
			let z32_64: Vec<f64> = z32.iter().map(|&x| x as f64).collect();
			for i in 0..n {
				let lambda = s32[i] + m32[i];
				assert!(lambda.is_finite());
				assert!(m32[i] != 0.0);
				assert!(lambda >= d32[i]);
				if i + 1 < n {
					assert!(lambda <= d32[i + 1]);
				}
				let (res, mag) = eval_exact_f64(
					s32[i] as f64,
					m32[i] as f64,
					&d64,
					&z32_64,
					1.25,
				);
				assert!(
					res.abs()
						<= (n as f64 + 16.0) * (f32::EPSILON as f64) * mag,
					"f32 n={n} tiny_idx={tiny_idx} i={i}: res={res:e}, mag={mag:e}"
				);
			}
		}
	}

	#[test]
	fn single_empty_extreme_scale_and_edge_inputs() {
		// n = 0 no-op for f64 and f32
		compute_eigenvalues_f64(&mut [], &mut [], &[], &[], 1.0, 1, Par::Seq);
		compute_eigenvalues_f32(&mut [], &mut [], &[], &[], 1.0, 1, Par::Seq);

		// n = 1 exact root for f64 and f32
		let mut m1 = [0.0_f64];
		let mut s1 = [0.0_f64];
		compute_eigenvalues_f64(
			&mut m1,
			&mut s1,
			&[3.5],
			&[0.75],
			2.0,
			1,
			Par::Seq,
		);
		assert!(s1[0] == 3.5);
		assert!((m1[0] - 2.0 * 0.75 * 0.75).abs() <= 4.0 * f64::EPSILON);

		let mut m1_32 = [0.0_f32];
		let mut s1_32 = [0.0_f32];
		compute_eigenvalues_f32(
			&mut m1_32,
			&mut s1_32,
			&[3.5],
			&[0.75],
			2.0,
			1,
			Par::Seq,
		);
		assert!(s1_32[0] == 3.5);
		assert!((m1_32[0] - 2.0 * 0.75 * 0.75).abs() <= 4.0 * f32::EPSILON);

		// Extreme scales near `normalize_range` bounds at n = 37 (exercises SIMD main loop + tail).
		let n = 37usize;
		for scale in [1e-135_f64, 1.0, 1e150_f64] {
			let d: Vec<f64> =
				(0..n).map(|i| (-2.0 + 0.125 * i as f64) * scale).collect();
			let z: Vec<f64> = (0..n)
				.map(|i| if i % 2 == 0 { 0.2 } else { -0.15 })
				.collect();
			let rho = 1.25 * scale;
			let mut mus = vec![0.0_f64; n];
			let mut shifts = vec![0.0_f64; n];
			compute_eigenvalues_f64(
				&mut mus,
				&mut shifts,
				&d,
				&z,
				rho,
				1,
				Par::Seq,
			);
			for i in 0..n {
				let lambda = shifts[i] + mus[i];
				assert!(lambda.is_finite(), "scale={scale:e} i={i}");
				assert!(mus[i] != 0.0, "scale={scale:e} i={i}");
				assert!(lambda >= d[i]);
				if i + 1 < n {
					assert!(lambda <= d[i + 1]);
				}
				let (res, mag) = eval_exact_f64(shifts[i], mus[i], &d, &z, rho);
				assert!(
					res.abs() <= (n as f64 + 16.0) * f64::EPSILON * mag,
					"scale={scale:e} i={i}: res={res:e}, mag={mag:e}"
				);
			}
		}

		for scale in [1e-10_f32, 1.0, 1e10_f32] {
			let d: Vec<f32> =
				(0..n).map(|i| (-2.0 + 0.125 * i as f32) * scale).collect();
			let z: Vec<f32> = (0..n)
				.map(|i| if i % 2 == 0 { 0.2 } else { -0.15 })
				.collect();
			let rho = 1.25 * scale;
			let mut mus = vec![0.0_f32; n];
			let mut shifts = vec![0.0_f32; n];
			compute_eigenvalues_f32(
				&mut mus,
				&mut shifts,
				&d,
				&z,
				rho,
				1,
				Par::Seq,
			);
			let d64: Vec<f64> = d.iter().map(|&x| x as f64).collect();
			let z64: Vec<f64> = z.iter().map(|&x| x as f64).collect();
			for i in 0..n {
				let lambda = shifts[i] + mus[i];
				assert!(lambda.is_finite(), "f32 scale={scale:e} i={i}");
				assert!(mus[i] != 0.0, "f32 scale={scale:e} i={i}");
				assert!(lambda >= d[i]);
				if i + 1 < n {
					assert!(lambda <= d[i + 1]);
				}
				let (res, mag) = eval_exact_f64(
					shifts[i] as f64,
					mus[i] as f64,
					&d64,
					&z64,
					rho as f64,
				);
				assert!(
					res.abs()
						<= (n as f64 + 16.0) * (f32::EPSILON as f64) * mag,
					"f32 scale={scale:e} i={i}: res={res:e}, mag={mag:e}"
				);
			}
		}

		// Degenerate / subnormal / zero-weight / NaN edge inputs exit cleanly without panicking.
		let mut m = [0.0_f64; 2];
		let mut s = [0.0_f64; 2];
		compute_eigenvalues_f64(
			&mut m,
			&mut s,
			&[1.0, 1.0],
			&[0.5, 0.5],
			1.0,
			1,
			Par::Seq,
		);
		assert!(s[0] == 1.0 && m[0] == 0.0 && (s[1] + m[1]).is_finite());

		compute_eigenvalues_f64(
			&mut m,
			&mut s,
			&[0.0, f64::from_bits(1)],
			&[0.5, 0.5],
			1.0,
			1,
			Par::Seq,
		);
		assert!(s[0] == 0.0 && m[0] == 0.0 && (s[1] + m[1]).is_finite());

		compute_eigenvalues_f64(
			&mut m,
			&mut s,
			&[0.0, 1.0],
			&[0.0, 0.0],
			1.0,
			1,
			Par::Seq,
		);
		assert!(s[1] == 1.0 && m[1] == 0.0);

		compute_eigenvalues_f64(
			&mut m,
			&mut s,
			&[0.0, f64::NAN],
			&[0.5, 0.5],
			1.0,
			1,
			Par::Seq,
		);
		assert!((s[0] + m[0]).is_nan());

		compute_eigenvalues_f64(
			&mut m,
			&mut s,
			&[0.0, 1.0],
			&[f64::NAN, 0.5],
			1.0,
			1,
			Par::Seq,
		);
		assert!((s[0] + m[0]).is_nan() && (s[1] + m[1]).is_nan());
	}

	#[cfg(feature = "threadteam")]
	#[test]
	fn f32_parallel_roots_are_bitwise_identical() {
		let n = 37usize;
		let d: Vec<f32> = (0..n).map(|i| -9.0 + 0.5 * i as f32).collect();
		let z: Vec<f32> = (0..n)
			.map(|i| if i % 2 == 0 { 0.25 } else { -0.125 })
			.collect();
		let mut m_seq = vec![0.0_f32; n];
		let mut s_seq = vec![0.0_f32; n];
		compute_eigenvalues_f32(
			&mut m_seq, &mut s_seq, &d, &z, 1.5, 1, Par::Seq,
		);
		for threads in [2usize, 3, 8] {
			let (m_par, s_par) = crate::team::with_team(threads, |par| {
				let mut m = vec![0.0_f32; n];
				let mut s = vec![0.0_f32; n];
				compute_eigenvalues_f32(
					&mut m, &mut s, &d, &z, 1.5, threads, par,
				);
				(m, s)
			});
			for i in 0..n {
				assert!(m_seq[i].to_bits() == m_par[i].to_bits());
				assert!(s_seq[i].to_bits() == s_par[i].to_bits());
			}
		}
	}
}

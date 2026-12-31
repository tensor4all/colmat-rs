//! Independent divide-and-conquer weight and eigenvector repairs.
//! Native `f64` and `f32` use SIMD vectorization; generic `RealField` types keep the
//! scalar loops. Ownership: one weight element or one complete output column per item;
//! no partial buffers. Every item uses identical arithmetic serially or on a team, so
//! outputs are bitwise identical across thread counts.
use super::*;
// Calibrated on witch, Xeon E5-2699v3, f64,512/input1, three1T process medians.
// Root non-deflated count465 was measured. These are experimental host-only rates,
// not portable defaults: this branch is an experiment pending canonical-host calibration.
// See docs/worklogs/2026-11-14-eigh-parallel-repair.md for evidence and adoption limits.
const WEIGHT_NS: f64 = 4.456651636027287;
const VECTOR_NS: f64 = 14.712088373655915;
fn width(par: &Par, units: usize, jobs: usize, ns: f64) -> usize {
	crate::utils::cost::par_width_time_upto_region(
		par,
		core::time::Duration::from_secs_f64(units as f64 * ns * 1e-9),
		1,
		jobs,
	)
}
#[inline(always)]
fn sqrt_f64(x: f64) -> f64 {
	colmat_traits::math_utils::sqrt(&x)
}
#[inline(always)]
fn sqrt_f32(x: f32) -> f32 {
	colmat_traits::math_utils::sqrt(&x)
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[allow(unknown_lints, reason = "This Clippy lint is absent on Rust 1.96")]
#[allow(
	clippy::chunks_exact_to_as_chunks,
	reason = "Keep the SIMD pair iterator and its remainder handling unchanged"
)]
fn mul_ratio_range_f64<S: pulp::Simd>(
	simd: S,
	di: f64,
	v_di: S::f64s,
	d: &[f64],
	mus: &[f64],
	shifts: &[f64],
	p0: &mut S::f64s,
	p1: &mut S::f64s,
	tail_prod: &mut f64,
) {
	let (d_v, d_tail) = S::as_simd_f64s(d);
	let (m_v, m_tail) = S::as_simd_f64s(mus);
	let (s_v, s_tail) = S::as_simd_f64s(shifts);
	let mut dp = d_v.chunks_exact(2);
	let mut mp = m_v.chunks_exact(2);
	let mut sp = s_v.chunks_exact(2);
	let mut prod0 = *p0;
	let mut prod1 = *p1;
	for ((d2, m2), s2) in (&mut dp).zip(&mut mp).zip(&mut sp) {
		let num0 = simd.add_f64s(m2[0], simd.sub_f64s(s2[0], v_di));
		let num1 = simd.add_f64s(m2[1], simd.sub_f64s(s2[1], v_di));
		let den0 = simd.sub_f64s(d2[0], v_di);
		let den1 = simd.sub_f64s(d2[1], v_di);
		prod0 = simd.mul_f64s(prod0, simd.div_f64s(num0, den0));
		prod1 = simd.mul_f64s(prod1, simd.div_f64s(num1, den1));
	}
	for ((&dv, &mv), &sv) in dp
		.remainder()
		.iter()
		.zip(mp.remainder())
		.zip(sp.remainder())
	{
		let num = simd.add_f64s(mv, simd.sub_f64s(sv, v_di));
		let den = simd.sub_f64s(dv, v_di);
		prod0 = simd.mul_f64s(prod0, simd.div_f64s(num, den));
	}
	*p0 = prod0;
	*p1 = prod1;
	let mut tp = *tail_prod;
	for ((&dk, &mk), &sk) in d_tail.iter().zip(m_tail).zip(s_tail) {
		tp *= (mk + (sk - di)) / (dk - di);
	}
	*tail_prod = tp;
}
#[inline(always)]
fn weight_f64<S: pulp::Simd>(
	simd: S,
	i: usize,
	zi: &mut f64,
	d: &[f64],
	mus: &[f64],
	shifts: &[f64],
) {
	let di = d[i];
	let v_di = simd.splat_f64s(di);
	let one = simd.splat_f64s(1.0);
	let mut p0 = one;
	let mut p1 = one;
	let mut tail_prod = 1.0_f64;
	mul_ratio_range_f64(
		simd,
		di,
		v_di,
		&d[..i],
		&mus[..i],
		&shifts[..i],
		&mut p0,
		&mut p1,
		&mut tail_prod,
	);
	mul_ratio_range_f64(
		simd,
		di,
		v_di,
		&d[i + 1..],
		&mus[i + 1..],
		&shifts[i + 1..],
		&mut p0,
		&mut p1,
		&mut tail_prod,
	);
	let pair_vecs = [p0, p1];
	let lanes: &[f64] = bytemuck::cast_slice(&pair_vecs);
	let mut prod = mus[i] + (shifts[i] - di);
	for &lane in lanes {
		prod *= lane;
	}
	prod *= tail_prod;
	if !prod.is_finite() || prod == 0.0 {
		let mut scalar = mus[i] + (shifts[i] - di);
		for k in (0..i).chain(i + 1..d.len()) {
			scalar *= (mus[k] + (shifts[k] - di)) / (d[k] - di);
		}
		prod = scalar;
	}
	let mag = sqrt_f64(prod.abs());
	*zi = if *zi < 0.0 { -mag } else { mag };
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[allow(unknown_lints, reason = "This Clippy lint is absent on Rust 1.96")]
#[allow(
	clippy::chunks_exact_to_as_chunks,
	reason = "Keep the SIMD pair iterator and its remainder handling unchanged"
)]
fn mul_ratio_range_f32<S: pulp::Simd>(
	simd: S,
	di: f32,
	v_di: S::f32s,
	d: &[f32],
	mus: &[f32],
	shifts: &[f32],
	p0: &mut S::f32s,
	p1: &mut S::f32s,
	tail_prod: &mut f32,
) {
	let (d_v, d_tail) = S::as_simd_f32s(d);
	let (m_v, m_tail) = S::as_simd_f32s(mus);
	let (s_v, s_tail) = S::as_simd_f32s(shifts);
	let mut dp = d_v.chunks_exact(2);
	let mut mp = m_v.chunks_exact(2);
	let mut sp = s_v.chunks_exact(2);
	let mut prod0 = *p0;
	let mut prod1 = *p1;
	for ((d2, m2), s2) in (&mut dp).zip(&mut mp).zip(&mut sp) {
		let num0 = simd.add_f32s(m2[0], simd.sub_f32s(s2[0], v_di));
		let num1 = simd.add_f32s(m2[1], simd.sub_f32s(s2[1], v_di));
		let den0 = simd.sub_f32s(d2[0], v_di);
		let den1 = simd.sub_f32s(d2[1], v_di);
		prod0 = simd.mul_f32s(prod0, simd.div_f32s(num0, den0));
		prod1 = simd.mul_f32s(prod1, simd.div_f32s(num1, den1));
	}
	for ((&dv, &mv), &sv) in dp
		.remainder()
		.iter()
		.zip(mp.remainder())
		.zip(sp.remainder())
	{
		let num = simd.add_f32s(mv, simd.sub_f32s(sv, v_di));
		let den = simd.sub_f32s(dv, v_di);
		prod0 = simd.mul_f32s(prod0, simd.div_f32s(num, den));
	}
	*p0 = prod0;
	*p1 = prod1;
	let mut tp = *tail_prod;
	for ((&dk, &mk), &sk) in d_tail.iter().zip(m_tail).zip(s_tail) {
		tp *= (mk + (sk - di)) / (dk - di);
	}
	*tail_prod = tp;
}
#[inline(always)]
fn weight_f32<S: pulp::Simd>(
	simd: S,
	i: usize,
	zi: &mut f32,
	d: &[f32],
	mus: &[f32],
	shifts: &[f32],
) {
	let di = d[i];
	let v_di = simd.splat_f32s(di);
	let one = simd.splat_f32s(1.0);
	let mut p0 = one;
	let mut p1 = one;
	let mut tail_prod = 1.0_f32;
	mul_ratio_range_f32(
		simd,
		di,
		v_di,
		&d[..i],
		&mus[..i],
		&shifts[..i],
		&mut p0,
		&mut p1,
		&mut tail_prod,
	);
	mul_ratio_range_f32(
		simd,
		di,
		v_di,
		&d[i + 1..],
		&mus[i + 1..],
		&shifts[i + 1..],
		&mut p0,
		&mut p1,
		&mut tail_prod,
	);
	let pair_vecs = [p0, p1];
	let lanes: &[f32] = bytemuck::cast_slice(&pair_vecs);
	let mut prod = mus[i] + (shifts[i] - di);
	for &lane in lanes {
		prod *= lane;
	}
	prod *= tail_prod;
	if !prod.is_finite() || prod == 0.0 {
		let mut scalar = mus[i] + (shifts[i] - di);
		for k in (0..i).chain(i + 1..d.len()) {
			scalar *= (mus[k] + (shifts[k] - di)) / (d[k] - di);
		}
		prod = scalar;
	}
	let mag = sqrt_f32(prod.abs());
	*zi = if *zi < 0.0 { -mag } else { mag };
}
fn weights_range_f64(
	start: usize,
	z_chunk: &mut [f64],
	d: &[f64],
	mus: &[f64],
	shifts: &[f64],
) {
	struct Impl<'a> {
		start: usize,
		z_chunk: &'a mut [f64],
		d: &'a [f64],
		mus: &'a [f64],
		shifts: &'a [f64],
	}
	impl pulp::WithSimd for Impl<'_> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				start,
				z_chunk,
				d,
				mus,
				shifts,
			} = self;
			for (offset, zi) in z_chunk.iter_mut().enumerate() {
				weight_f64(simd, start + offset, zi, d, mus, shifts);
			}
		}
	}
	<f64 as ComplexField>::Arch::default().dispatch(Impl {
		start,
		z_chunk,
		d,
		mus,
		shifts,
	});
}
fn weights_range_f32(
	start: usize,
	z_chunk: &mut [f32],
	d: &[f32],
	mus: &[f32],
	shifts: &[f32],
) {
	struct Impl<'a> {
		start: usize,
		z_chunk: &'a mut [f32],
		d: &'a [f32],
		mus: &'a [f32],
		shifts: &'a [f32],
	}
	impl pulp::WithSimd for Impl<'_> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				start,
				z_chunk,
				d,
				mus,
				shifts,
			} = self;
			for (offset, zi) in z_chunk.iter_mut().enumerate() {
				weight_f32(simd, start + offset, zi, d, mus, shifts);
			}
		}
	}
	<f32 as ComplexField>::Arch::default().dispatch(Impl {
		start,
		z_chunk,
		d,
		mus,
		shifts,
	});
}
#[inline(always)]
fn weight<T: RealField>(
	i: usize,
	zi: &mut T,
	d: ColRef<'_, T, usize, ContiguousFwd>,
	mus: ColRef<'_, T, usize, ContiguousFwd>,
	shifts: ColRef<'_, T, usize, ContiguousFwd>,
	n: usize,
) {
	let di = &d[i].copy();
	let mu_i = &mus[i].copy();
	let shift_i = &shifts[i].copy();
	let mut prod = mu_i + (shift_i - di);
	(0..i).chain(i + 1..n).for_each(|k| {
		let dk = &d[k].copy();
		let mu_k = &mus[k].copy();
		let shift_k = &shifts[k].copy();
		let numerator = &(mu_k + (shift_k - di));
		let denominator = &(dk - di);
		prod *= numerator / denominator;
	});
	let prod = prod.abs().sqrt();
	*zi = if *zi < zero() { -prod } else { prod };
}
pub(super) fn weights<T: RealField>(
	mut z: ColMut<'_, T, usize, ContiguousFwd>,
	d: ColRef<'_, T, usize, ContiguousFwd>,
	mus: ColRef<'_, T, usize, ContiguousFwd>,
	shifts: ColRef<'_, T, usize, ContiguousFwd>,
	n: usize,
	par: Par,
) {
	if n == 0 {
		return;
	}
	let w = width(&par, n.saturating_mul(n), n, WEIGHT_NS);
	if const { T::IS_NATIVE_F64 } {
		let target: &mut [f64] = unsafe {
			crate::hacks::coerce(z.rb_mut().subrows_mut(0, n).as_slice_mut())
		};
		let d_s: &[f64] =
			unsafe { crate::hacks::coerce(d.subrows(0, n).as_slice()) };
		let m_s: &[f64] =
			unsafe { crate::hacks::coerce(mus.subrows(0, n).as_slice()) };
		let s_s: &[f64] =
			unsafe { crate::hacks::coerce(shifts.subrows(0, n).as_slice()) };
		if w < 2 {
			weights_range_f64(0, target, d_s, m_s, s_s);
			return;
		}
		#[cfg(feature = "rayon")]
		{
			use rayon::prelude::*;
			let chunk_size = n.div_ceil(w);
			crate::utils::thread::with_width(par, w, |par| {
				crate::utils::thread::for_each(
					par,
					w,
					target.par_chunks_mut(chunk_size).enumerate(),
					|(chunk_idx, z_chunk)| {
						weights_range_f64(
							chunk_idx * chunk_size,
							z_chunk,
							d_s,
							m_s,
							s_s,
						);
					},
				);
			});
			return;
		}
		#[cfg(not(feature = "rayon"))]
		unreachable!("a parallel repair requires a team");
	}
	if const { T::IS_NATIVE_F32 } {
		let target: &mut [f32] = unsafe {
			crate::hacks::coerce(z.rb_mut().subrows_mut(0, n).as_slice_mut())
		};
		let d_s: &[f32] =
			unsafe { crate::hacks::coerce(d.subrows(0, n).as_slice()) };
		let m_s: &[f32] =
			unsafe { crate::hacks::coerce(mus.subrows(0, n).as_slice()) };
		let s_s: &[f32] =
			unsafe { crate::hacks::coerce(shifts.subrows(0, n).as_slice()) };
		if w < 2 {
			weights_range_f32(0, target, d_s, m_s, s_s);
			return;
		}
		#[cfg(feature = "rayon")]
		{
			use rayon::prelude::*;
			let chunk_size = n.div_ceil(w);
			crate::utils::thread::with_width(par, w, |par| {
				crate::utils::thread::for_each(
					par,
					w,
					target.par_chunks_mut(chunk_size).enumerate(),
					|(chunk_idx, z_chunk)| {
						weights_range_f32(
							chunk_idx * chunk_size,
							z_chunk,
							d_s,
							m_s,
							s_s,
						);
					},
				);
			});
			return;
		}
		#[cfg(not(feature = "rayon"))]
		unreachable!("a parallel repair requires a team");
	}
	if w < 2 {
		for i in 0..n {
			weight(i, &mut z[i], d, mus, shifts, n);
		}
		return;
	}
	#[cfg(feature = "rayon")]
	{
		use rayon::prelude::*;
		let target = z.rb_mut().subrows_mut(0, n).as_slice_mut();
		crate::utils::thread::with_width(par, w, |par| {
			crate::utils::thread::for_each(
				par,
				w,
				target.par_iter_mut().enumerate(),
				|(i, zi)| weight(i, zi, d, mus, shifts, n),
			);
		});
	}
	#[cfg(not(feature = "rayon"))]
	unreachable!("a parallel repair requires a team");
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[allow(unknown_lints, reason = "This Clippy lint is absent on Rust 1.96")]
#[allow(
	clippy::chunks_exact_to_as_chunks,
	reason = "Keep the SIMD pair iterator and its remainder handling unchanged"
)]
fn column_f64<S: pulp::Simd>(
	simd: S,
	col: &mut [f64],
	pj: usize,
	rows: &[usize],
	d: &[f64],
	z: &[f64],
	mus: &[f64],
	shifts: &[f64],
	nd: usize,
	deflated: usize,
) {
	if pj >= nd {
		col.fill(0.0);
		col[rows[pj]] = 1.0;
		return;
	}
	let mu_j = mus[pj];
	let shift_j = shifts[pj];
	let v_shift = simd.splat_f64s(shift_j);
	let v_mu = simd.splat_f64s(mu_j);
	let zero = simd.splat_f64s(0.0);
	let mut sum_sq0 = zero;
	let mut sum_sq1 = zero;
	let (d_v, d_tail) = S::as_simd_f64s(d);
	let (z_v, z_tail) = S::as_simd_f64s(z);
	let mut base = 0usize;
	let mut d_pairs = d_v.chunks_exact(2);
	let mut z_pairs = z_v.chunks_exact(2);
	for (dp, zp) in (&mut d_pairs).zip(&mut z_pairs) {
		let denom0 = simd.sub_f64s(simd.sub_f64s(dp[0], v_shift), v_mu);
		let denom1 = simd.sub_f64s(simd.sub_f64s(dp[1], v_shift), v_mu);
		let q0 = simd.div_f64s(zp[0], denom0);
		let q1 = simd.div_f64s(zp[1], denom1);
		sum_sq0 = simd.mul_add_e_f64s(q0, q0, sum_sq0);
		sum_sq1 = simd.mul_add_e_f64s(q1, q1, sum_sq1);
		let pair_vecs = [q0, q1];
		let pair: &[f64] = bytemuck::cast_slice(&pair_vecs);
		for (&val, &row) in pair.iter().zip(&rows[base..base + pair.len()]) {
			col[row] = val;
		}
		base += pair.len();
	}
	for (&dv, &zv) in d_pairs.remainder().iter().zip(z_pairs.remainder()) {
		let denom = simd.sub_f64s(simd.sub_f64s(dv, v_shift), v_mu);
		let q = simd.div_f64s(zv, denom);
		sum_sq0 = simd.mul_add_e_f64s(q, q, sum_sq0);
		let single: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&q));
		for (&val, &row) in single.iter().zip(&rows[base..base + single.len()])
		{
			col[row] = val;
		}
		base += single.len();
	}
	let mut tail_sq = 0.0_f64;
	for ((&ds, &zs), &row) in d_tail.iter().zip(z_tail).zip(&rows[base..nd]) {
		let q = zs / ((ds - shift_j) - mu_j);
		col[row] = q;
		tail_sq += q * q;
	}
	for &row in &rows[nd..nd + deflated] {
		col[row] = 0.0;
	}
	let norm_sq =
		simd.reduce_sum_f64s(simd.add_f64s(sum_sq0, sum_sq1)) + tail_sq;
	let inv_norm = if norm_sq > 1e-250 && norm_sq < 1e250 {
		sqrt_f64(norm_sq).recip()
	} else {
		ColRef::from_slice(col).norm_l2().recip()
	};
	let v_inv = simd.splat_f64s(inv_norm);
	let (col_v, col_tail) = S::as_mut_simd_f64s(col);
	for c in col_v {
		*c = simd.mul_f64s(*c, v_inv);
	}
	for c in col_tail {
		*c *= inv_norm;
	}
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[allow(unknown_lints, reason = "This Clippy lint is absent on Rust 1.96")]
#[allow(
	clippy::chunks_exact_to_as_chunks,
	reason = "Keep the SIMD pair iterator and its remainder handling unchanged"
)]
fn column_f32<S: pulp::Simd>(
	simd: S,
	col: &mut [f32],
	pj: usize,
	rows: &[usize],
	d: &[f32],
	z: &[f32],
	mus: &[f32],
	shifts: &[f32],
	nd: usize,
	deflated: usize,
) {
	if pj >= nd {
		col.fill(0.0);
		col[rows[pj]] = 1.0;
		return;
	}
	let mu_j = mus[pj];
	let shift_j = shifts[pj];
	let v_shift = simd.splat_f32s(shift_j);
	let v_mu = simd.splat_f32s(mu_j);
	let zero = simd.splat_f32s(0.0);
	let mut sum_sq0 = zero;
	let mut sum_sq1 = zero;
	let (d_v, d_tail) = S::as_simd_f32s(d);
	let (z_v, z_tail) = S::as_simd_f32s(z);
	let mut base = 0usize;
	let mut d_pairs = d_v.chunks_exact(2);
	let mut z_pairs = z_v.chunks_exact(2);
	for (dp, zp) in (&mut d_pairs).zip(&mut z_pairs) {
		let denom0 = simd.sub_f32s(simd.sub_f32s(dp[0], v_shift), v_mu);
		let denom1 = simd.sub_f32s(simd.sub_f32s(dp[1], v_shift), v_mu);
		let q0 = simd.div_f32s(zp[0], denom0);
		let q1 = simd.div_f32s(zp[1], denom1);
		sum_sq0 = simd.mul_add_e_f32s(q0, q0, sum_sq0);
		sum_sq1 = simd.mul_add_e_f32s(q1, q1, sum_sq1);
		let pair_vecs = [q0, q1];
		let pair: &[f32] = bytemuck::cast_slice(&pair_vecs);
		for (&val, &row) in pair.iter().zip(&rows[base..base + pair.len()]) {
			col[row] = val;
		}
		base += pair.len();
	}
	for (&dv, &zv) in d_pairs.remainder().iter().zip(z_pairs.remainder()) {
		let denom = simd.sub_f32s(simd.sub_f32s(dv, v_shift), v_mu);
		let q = simd.div_f32s(zv, denom);
		sum_sq0 = simd.mul_add_e_f32s(q, q, sum_sq0);
		let single: &[f32] = bytemuck::cast_slice(core::slice::from_ref(&q));
		for (&val, &row) in single.iter().zip(&rows[base..base + single.len()])
		{
			col[row] = val;
		}
		base += single.len();
	}
	let mut tail_sq = 0.0_f32;
	for ((&ds, &zs), &row) in d_tail.iter().zip(z_tail).zip(&rows[base..nd]) {
		let q = zs / ((ds - shift_j) - mu_j);
		col[row] = q;
		tail_sq += q * q;
	}
	for &row in &rows[nd..nd + deflated] {
		col[row] = 0.0;
	}
	let norm_sq =
		simd.reduce_sum_f32s(simd.add_f32s(sum_sq0, sum_sq1)) + tail_sq;
	let inv_norm = if norm_sq > 1e-20 && norm_sq < 1e20 {
		sqrt_f64(norm_sq as f64).recip() as f32
	} else {
		ColRef::from_slice(col).norm_l2().recip()
	};
	let v_inv = simd.splat_f32s(inv_norm);
	let (col_v, col_tail) = S::as_mut_simd_f32s(col);
	for c in col_v {
		*c = simd.mul_f32s(*c, v_inv);
	}
	for c in col_tail {
		*c *= inv_norm;
	}
}
#[allow(clippy::too_many_arguments)]
fn vectors_chunk_f64(
	u_chunk: MatMut<'_, f64, usize, usize, ContiguousFwd>,
	order_chunk: &[usize],
	rows: &[usize],
	d: &[f64],
	z: &[f64],
	mus: &[f64],
	shifts: &[f64],
	nd: usize,
	deflated: usize,
) {
	struct Impl<'a> {
		u_chunk: MatMut<'a, f64, usize, usize, ContiguousFwd>,
		order_chunk: &'a [usize],
		rows: &'a [usize],
		d: &'a [f64],
		z: &'a [f64],
		mus: &'a [f64],
		shifts: &'a [f64],
		nd: usize,
		deflated: usize,
	}
	impl pulp::WithSimd for Impl<'_> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				mut u_chunk,
				order_chunk,
				rows,
				d,
				z,
				mus,
				shifts,
				nd,
				deflated,
			} = self;
			for (j, &pj) in order_chunk.iter().enumerate() {
				let col = u_chunk.rb_mut().col_mut(j).as_slice_mut();
				column_f64(
					simd, col, pj, rows, d, z, mus, shifts, nd, deflated,
				);
			}
		}
	}
	<f64 as ComplexField>::Arch::default().dispatch(Impl {
		u_chunk,
		order_chunk,
		rows,
		d,
		z,
		mus,
		shifts,
		nd,
		deflated,
	});
}
#[allow(clippy::too_many_arguments)]
fn vectors_chunk_f32(
	u_chunk: MatMut<'_, f32, usize, usize, ContiguousFwd>,
	order_chunk: &[usize],
	rows: &[usize],
	d: &[f32],
	z: &[f32],
	mus: &[f32],
	shifts: &[f32],
	nd: usize,
	deflated: usize,
) {
	struct Impl<'a> {
		u_chunk: MatMut<'a, f32, usize, usize, ContiguousFwd>,
		order_chunk: &'a [usize],
		rows: &'a [usize],
		d: &'a [f32],
		z: &'a [f32],
		mus: &'a [f32],
		shifts: &'a [f32],
		nd: usize,
		deflated: usize,
	}
	impl pulp::WithSimd for Impl<'_> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				mut u_chunk,
				order_chunk,
				rows,
				d,
				z,
				mus,
				shifts,
				nd,
				deflated,
			} = self;
			for (j, &pj) in order_chunk.iter().enumerate() {
				let col = u_chunk.rb_mut().col_mut(j).as_slice_mut();
				column_f32(
					simd, col, pj, rows, d, z, mus, shifts, nd, deflated,
				);
			}
		}
	}
	<f32 as ComplexField>::Arch::default().dispatch(Impl {
		u_chunk,
		order_chunk,
		rows,
		d,
		z,
		mus,
		shifts,
		nd,
		deflated,
	});
}
#[inline(always)]
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn column<T: RealField>(
	mut col: ColMut<'_, T, usize, ContiguousFwd>,
	pj: usize,
	rows: &[usize],
	d: ColRef<'_, T, usize, ContiguousFwd>,
	z: ColRef<'_, T, usize, ContiguousFwd>,
	mus: ColRef<'_, T, usize, ContiguousFwd>,
	shifts: ColRef<'_, T, usize, ContiguousFwd>,
	nd: usize,
	deflated: usize,
) {
	if pj >= nd {
		col.rb_mut().fill(zero());
		col[rows[pj]] = one();
	} else {
		let mu_j = &mus[pj].copy();
		let shift_j = &shifts[pj].copy();
		for (i, &row) in rows[..nd].iter().enumerate() {
			let zi = &z[i].copy();
			let di = &d[i].copy();
			col[row] = zi / ((di - shift_j) - mu_j);
		}
		for &row in &rows[nd..nd + deflated] {
			col[row] = zero();
		}
		let inv_norm = &col.rb().norm_l2().recip();
		z!(col.rb_mut()).for_each(|unzip!(x)| *x *= inv_norm);
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
pub(super) fn vectors<T: RealField>(
	mut u: MatMut<'_, T, usize, usize, ContiguousFwd>,
	order: &[usize],
	rows: &[usize],
	d: ColRef<'_, T, usize, ContiguousFwd>,
	z: ColRef<'_, T, usize, ContiguousFwd>,
	mus: ColRef<'_, T, usize, ContiguousFwd>,
	shifts: ColRef<'_, T, usize, ContiguousFwd>,
	nd: usize,
	deflated: usize,
	par: Par,
) {
	let n = u.ncols();
	if n == 0 {
		return;
	}
	let w = width(&par, n.saturating_mul(nd), n, VECTOR_NS);
	if const { T::IS_NATIVE_F64 } {
		let u_f64: MatMut<'_, f64, usize, usize, ContiguousFwd> =
			unsafe { crate::hacks::coerce(u) };
		let d_s: &[f64] =
			unsafe { crate::hacks::coerce(d.subrows(0, nd).as_slice()) };
		let z_s: &[f64] =
			unsafe { crate::hacks::coerce(z.subrows(0, nd).as_slice()) };
		let m_s: &[f64] =
			unsafe { crate::hacks::coerce(mus.subrows(0, nd).as_slice()) };
		let s_s: &[f64] =
			unsafe { crate::hacks::coerce(shifts.subrows(0, nd).as_slice()) };
		if w < 2 {
			vectors_chunk_f64(
				u_f64, order, rows, d_s, z_s, m_s, s_s, nd, deflated,
			);
			return;
		}
		#[cfg(feature = "rayon")]
		{
			use rayon::prelude::*;
			let chunk_size = n.div_ceil(w);
			crate::utils::thread::with_width(par, w, |par| {
				crate::utils::thread::for_each(
					par,
					w,
					u_f64
						.par_col_chunks_mut(chunk_size)
						.zip(order.par_chunks(chunk_size)),
					|(u_chunk, order_chunk)| {
						vectors_chunk_f64(
							u_chunk,
							order_chunk,
							rows,
							d_s,
							z_s,
							m_s,
							s_s,
							nd,
							deflated,
						);
					},
				);
			});
			return;
		}
		#[cfg(not(feature = "rayon"))]
		unreachable!("a parallel repair requires a team");
	}
	if const { T::IS_NATIVE_F32 } {
		let u_f32: MatMut<'_, f32, usize, usize, ContiguousFwd> =
			unsafe { crate::hacks::coerce(u) };
		let d_s: &[f32] =
			unsafe { crate::hacks::coerce(d.subrows(0, nd).as_slice()) };
		let z_s: &[f32] =
			unsafe { crate::hacks::coerce(z.subrows(0, nd).as_slice()) };
		let m_s: &[f32] =
			unsafe { crate::hacks::coerce(mus.subrows(0, nd).as_slice()) };
		let s_s: &[f32] =
			unsafe { crate::hacks::coerce(shifts.subrows(0, nd).as_slice()) };
		if w < 2 {
			vectors_chunk_f32(
				u_f32, order, rows, d_s, z_s, m_s, s_s, nd, deflated,
			);
			return;
		}
		#[cfg(feature = "rayon")]
		{
			use rayon::prelude::*;
			let chunk_size = n.div_ceil(w);
			crate::utils::thread::with_width(par, w, |par| {
				crate::utils::thread::for_each(
					par,
					w,
					u_f32
						.par_col_chunks_mut(chunk_size)
						.zip(order.par_chunks(chunk_size)),
					|(u_chunk, order_chunk)| {
						vectors_chunk_f32(
							u_chunk,
							order_chunk,
							rows,
							d_s,
							z_s,
							m_s,
							s_s,
							nd,
							deflated,
						);
					},
				);
			});
			return;
		}
		#[cfg(not(feature = "rayon"))]
		unreachable!("a parallel repair requires a team");
	}
	if w < 2 {
		for (j, &pj) in order.iter().enumerate() {
			column(
				u.rb_mut().col_mut(j),
				pj,
				rows,
				d,
				z,
				mus,
				shifts,
				nd,
				deflated,
			);
		}
		return;
	}
	#[cfg(feature = "rayon")]
	{
		use rayon::prelude::*;
		crate::utils::thread::with_width(par, w, |par| {
			crate::utils::thread::for_each(
				par,
				w,
				u.rb_mut().par_col_iter_mut().enumerate(),
				|(j, col)| {
					column(col, order[j], rows, d, z, mus, shifts, nd, deflated)
				},
			);
		});
	}
	#[cfg(not(feature = "rayon"))]
	unreachable!("a parallel repair requires a team");
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::assert;

	#[test]
	fn simd_repairs_match_scalar_and_handle_extreme_scales() {
		macro_rules! check_parity {
			($ty:ty, $eps:expr, $tiny_scale:expr, $huge_scale:expr) => {{
				// Sizes cover empty, singleton, tail-only, and >=35 (AVX-512 2x-unrolled + remainder + tail).
				for (n, k) in [(0usize, 0usize), (1, 0), (1, 1), (2, 2), (17, 13), (37, 35), (65, 57)] {
					let d = Col::<$ty>::from_fn(n, |i| i as $ty + 1.0);
					let mus = Col::<$ty>::from_fn(n, |i| {
						if i % 3 == 0 { -0.25 } else { 0.125 }
					});
					let shifts = Col::<$ty>::from_fn(n, |i| {
						if i % 3 == 0 && i + 1 < k {
							d[i + 1]
						} else {
							d[i]
						}
					});
					let initial = Col::<$ty>::from_fn(n, |i| {
						if i % 2 == 0 { 0.5 } else { -0.25 }
					});
					let rows: Vec<usize> = (0..n).rev().collect();
					let order: Vec<usize> = (0..n).collect();

					let mut z_simd = initial.clone();
					weights(
						z_simd.as_mut().try_as_col_major_mut().unwrap(),
						d.as_ref().try_as_col_major().unwrap(),
						mus.as_ref().try_as_col_major().unwrap(),
						shifts.as_ref().try_as_col_major().unwrap(),
						k,
						Par::Seq,
					);
					let mut z_ref = initial.clone();
					for i in 0..k {
						weight(
							i,
							&mut z_ref[i],
							d.as_ref().try_as_col_major().unwrap(),
							mus.as_ref().try_as_col_major().unwrap(),
							shifts.as_ref().try_as_col_major().unwrap(),
							k,
						);
					}
					for i in 0..n {
						let tol = 32.0 * (n as $ty + 1.0) * $eps * z_ref[i].abs().max(1.0);
						assert!(
							(z_simd[i] - z_ref[i]).abs() <= tol,
							"weight mismatch n={n} k={k} i={i}: simd={} ref={}",
							z_simd[i],
							z_ref[i]
						);
					}

					let mut u_simd = Mat::<$ty>::from_fn(n, n, |_, _| <$ty>::NAN);
					vectors(
						u_simd.as_mut().try_as_col_major_mut().unwrap(),
						&order,
						&rows,
						d.as_ref().try_as_col_major().unwrap(),
						z_ref.as_ref().try_as_col_major().unwrap(),
						mus.as_ref().try_as_col_major().unwrap(),
						shifts.as_ref().try_as_col_major().unwrap(),
						k,
						n - k,
						Par::Seq,
					);
					let mut u_ref = Mat::<$ty>::from_fn(n, n, |_, _| <$ty>::NAN);
					for (j, &pj) in order.iter().enumerate() {
						column(
							u_ref.as_mut().try_as_col_major_mut().unwrap().col_mut(j),
							pj,
							&rows,
							d.as_ref().try_as_col_major().unwrap(),
							z_ref.as_ref().try_as_col_major().unwrap(),
							mus.as_ref().try_as_col_major().unwrap(),
							shifts.as_ref().try_as_col_major().unwrap(),
							k,
							n - k,
						);
					}
					for j in 0..n {
						for i in 0..n {
							let tol = 32.0 * (n as $ty + 1.0) * $eps;
							assert!(
								u_simd[(i, j)].is_finite()
									&& (u_simd[(i, j)] - u_ref[(i, j)]).abs() <= tol,
								"vector mismatch n={n} k={k} ({i},{j}): simd={} ref={}",
								u_simd[(i, j)],
								u_ref[(i, j)]
							);
						}
					}
				}

				// Exercise `vectors` extreme-norm fallback (`norm_sq` outside safe fast-path range)
				// and `weights` zero/non-finite fallback.
				let n = 35usize;
				let rows: Vec<usize> = (0..n).collect();
				let order: Vec<usize> = (0..n).collect();
				for scale in [$tiny_scale, $huge_scale] {
					let d = Col::<$ty>::from_fn(n, |i| (i as $ty + 1.0) * scale);
					let mus = Col::<$ty>::from_fn(n, |_| 0.25 * scale);
					let shifts = d.clone();
					let z = Col::<$ty>::from_fn(n, |i| if i % 2 == 0 { 1.0 } else { -1.0 });
					let mut u_simd = Mat::<$ty>::zeros(n, n);
					vectors(
						u_simd.as_mut().try_as_col_major_mut().unwrap(),
						&order,
						&rows,
						d.as_ref().try_as_col_major().unwrap(),
						z.as_ref().try_as_col_major().unwrap(),
						mus.as_ref().try_as_col_major().unwrap(),
						shifts.as_ref().try_as_col_major().unwrap(),
						n,
						0,
						Par::Seq,
					);
					for j in 0..n {
						let nrm = u_simd.as_ref().col(j).norm_l2();
						assert!(
							nrm.is_finite() && (nrm - 1.0).abs() <= 64.0 * $eps,
							"extreme scale={scale:e} col {j} norm={nrm}"
						);
					}
				}
			}};
		}
		check_parity!(f64, f64::EPSILON, 1e-150_f64, 1e150_f64);
		check_parity!(f32, f32::EPSILON, 1e-15_f32, 1e15_f32);
	}

	#[cfg(feature = "threadteam")]
	#[test]
	fn repairs_preserve_bits_and_fill_deflated_columns() {
		macro_rules! check {
			($ty:ty) => {{
				for (n, k) in [(0, 0), (1, 0), (17, 13), (256, 239), (512, 465)]
				{
					let d = Col::<$ty>::from_fn(n, |i| i as $ty + 1.0);
					let mus = Col::<$ty>::from_fn(n, |_| 0.125);
					let shifts = d.clone();
					let initial = Col::<$ty>::from_fn(n, |i| {
						if i % 2 == 0 { 1.0 } else { -1.0 }
					});
					let rows: Vec<usize> = (0..n).rev().collect();
					let order: Vec<usize> = (0..n).collect();
					let run = |mut par: Par| {
						let mut z = initial.clone();
						weights(
							z.as_mut().try_as_col_major_mut().unwrap(),
							d.as_ref().try_as_col_major().unwrap(),
							mus.as_ref().try_as_col_major().unwrap(),
							shifts.as_ref().try_as_col_major().unwrap(),
							k,
							par.reborrow(),
						);
						let mut u =
							Mat::<$ty>::from_fn(n, n, |_, _| <$ty>::NAN);
						vectors(
							u.as_mut().try_as_col_major_mut().unwrap(),
							&order,
							&rows,
							d.as_ref().try_as_col_major().unwrap(),
							z.as_ref().try_as_col_major().unwrap(),
							mus.as_ref().try_as_col_major().unwrap(),
							shifts.as_ref().try_as_col_major().unwrap(),
							k,
							n - k,
							par,
						);
						(z, u)
					};
					let (z0, u0) = run(Par::Seq);
					for threads in [2, 4, 8] {
						let (z1, u1) = crate::team::with_team(threads, run);
						for i in 0..n {
							assert_eq!(z0[i].to_bits(), z1[i].to_bits());
						}
						for j in 0..n {
							for i in 0..n {
								assert!(u1[(i, j)].is_finite());
								assert_eq!(
									u0[(i, j)].to_bits(),
									u1[(i, j)].to_bits()
								);
							}
						}
					}
				}
			}};
		}
		check!(f32);
		check!(f64);
	}
}

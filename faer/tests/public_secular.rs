#![cfg(feature = "linalg")]

use colmat::linalg::evd::secular::{secular_root, secular_roots};
use colmat::{ColMut, ColRef, Par};

macro_rules! check_roots {
	($test:ident, $t:ty, $tiny:expr) => {
		#[test]
		fn $test() {
			for n in [1, 2, 3, 37] {
				let mut poles: Vec<$t> = (0..n).map(|i| i as $t * 0.5).collect();
				if n > 1 {
					poles[1] = 32.0 * <$t>::EPSILON;
				}
				for tiny_at in [0, n / 2, n - 1] {
					let mut weights = vec![0.75 as $t; n];
					weights[tiny_at] = $tiny;
					let rho = 1.25 as $t;
					let d = ColRef::from_slice(&poles);
					let z = ColRef::from_slice(&weights);
					let single: Vec<_> = (0..n).map(|i| secular_root(i, d, z, rho)).collect();
					for (i, &(shift, mu)) in single.iter().enumerate() {
						assert!((poles[i] - shift) - mu < 0.0);
						if i + 1 < n {
							assert!((poles[i + 1] - shift) - mu > 0.0);
						}
						let recip = (rho as f64).recip();
						let (mut residual, mut magnitude) = (recip, recip);
						for (&pole, &weight) in poles.iter().zip(&weights) {
							let denom = (pole as f64 - shift as f64) - mu as f64;
							let term = weight as f64 * (weight as f64 / denom);
							residual += term;
							magnitude += term.abs();
						}
						assert!(residual.abs() <= 32.0 * <$t>::EPSILON as f64 * magnitude,
							"n={n}, i={i}, tiny_at={tiny_at}: residual={residual:e}, magnitude={magnitude:e}");
					}
					let verify = |mut par: Par<'_>| {
						for first in [0, n / 2, n] {
							let mut shifts = vec![0.0; n - first];
							let mut mus = vec![0.0; n - first];
							secular_roots(first, ColMut::from_slice_mut(&mut shifts), ColMut::from_slice_mut(&mut mus), d, z, rho, par.reborrow());
							for (offset, (s, m)) in shifts.into_iter().zip(mus).enumerate() {
								let (expected_s, expected_m) = single[first + offset];
								assert_eq!((s.to_bits(), m.to_bits()), (expected_s.to_bits(), expected_m.to_bits()));
							}
						}
					};
					verify(Par::Seq);
					#[cfg(feature = "rayon")]
					if n == 37 {
						colmat::team::with_team(3, |par| verify(par));
					}
				}
			}
		}
	};
}

check_roots!(roots_f64, f64, 1e-14);
check_roots!(roots_f32, f32, 1e-12);

#[test]
fn generic_last_root_keeps_sub_ulp_correction() {
	use colmat::fx128;
	let one = fx128::from_f64(1.0);
	let pole = one + fx128::from_f64(2.0_f64.powi(-55));
	let rho = fx128::from_f64(2.0_f64.powi(-120));
	assert_eq!(pole + rho, pole);
	let poles = [fx128::from_f64(0.0), pole];
	let weights = [one, one];
	for n in [1, 2] {
		let (shift, mu) = secular_root(
			n - 1,
			ColRef::from_slice(&poles[2 - n..]),
			ColRef::from_slice(&weights[..n]),
			rho,
		);
		assert_eq!(shift, pole);
		assert!(
			((mu - rho) / rho).abs() <= fx128::from_f64(1e-30),
			"n={n} mu={mu:?} rho={rho:?}"
		);
	}
}

#[test]
fn generic_last_root_preserves_the_shifted_batch_probes() {
	use colmat::fx128;
	let [zero, one, two] = [0.0, 1.0, 2.0].map(fx128::from_f64);
	let (shift, mu) = secular_root(
		1,
		ColRef::from_slice(&[zero, one]),
		ColRef::from_slice(&[one, one]),
		two,
	);
	let residual = two.recip() - (shift + mu).recip() - mu.recip();
	assert!(residual.abs() <= fx128::from_f64(1e-30));
}

#[test]
#[should_panic(expected = "d must have unit forward stride")]
fn rejects_reversed_poles() {
	secular_root(
		0,
		ColRef::from_slice(&[1.0, 0.0]).reverse_rows(),
		ColRef::from_slice(&[0.5, 0.5]),
		1.0,
	);
}

#[test]
fn underflowing_weights_f64_repro() {
	let poles = [0.0_f64, 1.0];
	let weights = [2.0_f64.powi(-540), 2.0_f64.powi(-500)];
	let rho = 2.0_f64.powi(100);
	let d = ColRef::from_slice(&poles);
	let z = ColRef::from_slice(&weights);

	let (shift, mu) = secular_root(0, d, z, rho);
	assert_eq!(shift, 0.0);
	assert!((poles[0] - shift) - mu < 0.0);
	assert!((poles[1] - shift) - mu > 0.0);
	let expected = 2.0_f64.powi(-980);
	assert!(
		((mu - expected) / expected).abs() <= 4.0 * f64::EPSILON,
		"shift={shift:e}, mu={mu:e}, expected={expected:e}"
	);
	let recip = rho.recip();
	let (mut residual, mut magnitude) = (recip, recip);
	for (&pole, &weight) in poles.iter().zip(&weights) {
		let denom = (pole - shift) - mu;
		let term = weight * (weight / denom);
		residual += term;
		magnitude += term.abs();
	}
	assert!(
		residual.abs() <= 16.0 * f64::EPSILON * magnitude,
		"residual={residual:e}, magnitude={magnitude:e}"
	);

	// Last root on the same underflowing-weight input and bitwise parity with `secular_roots`.
	let (shift1, mu1) = secular_root(1, d, z, rho);
	assert_eq!(shift1, 1.0);
	assert!((poles[1] - shift1) - mu1 < 0.0);
	let expected1 = 2.0_f64.powi(-900);
	assert!(
		((mu1 - expected1) / expected1).abs() <= 4.0 * f64::EPSILON,
		"shift1={shift1:e}, mu1={mu1:e}, expected1={expected1:e}"
	);
	let mut shifts = [0.0_f64; 2];
	let mut mus = [0.0_f64; 2];
	secular_roots(
		0,
		ColMut::from_slice_mut(&mut shifts),
		ColMut::from_slice_mut(&mut mus),
		d,
		z,
		rho,
		Par::Seq,
	);
	assert_eq!(
		(shifts[0].to_bits(), mus[0].to_bits()),
		(shift.to_bits(), mu.to_bits())
	);
	assert_eq!(
		(shifts[1].to_bits(), mus[1].to_bits()),
		(shift1.to_bits(), mu1.to_bits())
	);
}

#[test]
fn extreme_scale_native_f64_and_f32() {
	// f64 last root where every z_k^2 underflows to 0.
	let (s, m) = secular_root(
		1,
		ColRef::from_slice(&[0.0_f64, 1.0]),
		ColRef::from_slice(&[2.0_f64.powi(-540), 2.0_f64.powi(-540)]),
		2.0_f64.powi(100),
	);
	assert_eq!(s, 1.0);
	let expected = 2.0_f64.powi(-980);
	assert!(((m - expected) / expected).abs() <= 4.0 * f64::EPSILON);

	// f64 mixed-scale interior root where both z[0]^2 and tau/delta underflow in f64 (near left).
	let poles = [0.0_f64, 2.0_f64.powi(200)];
	let weights = [2.0_f64.powi(-540), 1.0];
	let rho = 2.0_f64.powi(200);
	let (s, m) = secular_root(
		0,
		ColRef::from_slice(&poles),
		ColRef::from_slice(&weights),
		rho,
	);
	assert_eq!(s, 0.0);
	assert!((poles[0] - s) - m < 0.0 && (poles[1] - s) - m > 0.0);
	let expected = 2.0_f64.powi(-881);
	assert!(((m - expected) / expected).abs() <= 4.0 * f64::EPSILON);

	// f64 mixed-scale interior root near the right pole where z[1]^2 and tau/delta underflow.
	let poles_r = [0.0_f64, 2.0_f64.powi(200)];
	let weights_r = [1.0, 2.0_f64.powi(-540)];
	let rho_r = 2.0_f64.powi(201);
	let (s, m) = secular_root(
		0,
		ColRef::from_slice(&poles_r),
		ColRef::from_slice(&weights_r),
		rho_r,
	);
	assert_eq!(s, 2.0_f64.powi(200));
	assert!((poles_r[0] - s) - m < 0.0 && (poles_r[1] - s) - m > 0.0);
	let expected = -2.0_f64.powi(-879);
	assert!(((m - expected) / expected).abs() <= 4.0 * f64::EPSILON);

	// f64 overflowing z_k^2 (interior and last).
	let (s, m) = secular_root(
		0,
		ColRef::from_slice(&[0.0_f64, 1.0]),
		ColRef::from_slice(&[2.0_f64.powi(600), 2.0_f64.powi(600)]),
		1.0,
	);
	assert!((0.0 - s) - m < 0.0 && (1.0 - s) - m > 0.0);
	assert!(((s + m) - 0.5).abs() <= 4.0 * f64::EPSILON);

	let (s, m) = secular_root(
		1,
		ColRef::from_slice(&[0.0_f64, 1.0]),
		ColRef::from_slice(&[2.0_f64.powi(520), 2.0_f64.powi(520)]),
		2.0_f64.powi(-500),
	);
	assert_eq!(s, 1.0);
	let expected = 2.0_f64.powi(541);
	assert!(((m - expected) / expected).abs() <= 4.0 * f64::EPSILON);

	// f64 subnormal rho whose reciprocal overflows f64.
	let (s, m) = secular_root(
		0,
		ColRef::from_slice(&[0.0_f64, 1.0]),
		ColRef::from_slice(&[2.0_f64.powi(500), 2.0_f64.powi(500)]),
		2.0_f64.powi(-1050),
	);
	assert_eq!(s, 0.0);
	let expected = 2.0_f64.powi(-50);
	assert!(((m - expected) / expected).abs() <= 4.0 * f64::EPSILON);

	// f64 overflowing pole span d[1] - d[0].
	let big = 2.0_f64.powi(1023);
	let (s, m) = secular_root(
		0,
		ColRef::from_slice(&[-big, big]),
		ColRef::from_slice(&[1.0_f64, 1.0]),
		1.0,
	);
	assert_eq!(s, -big);
	assert!((m - 1.0).abs() <= 4.0 * f64::EPSILON);

	// f32 weights whose squares underflow; rho and its reciprocal are normal.
	let poles32 = [0.0_f32, 1.0];
	let weights32 = [2.0_f32.powi(-120), 2.0_f32.powi(-100)];
	let rho32 = 2.0_f32.powi(120);
	let (s0, m0) = secular_root(
		0,
		ColRef::from_slice(&poles32),
		ColRef::from_slice(&weights32),
		rho32,
	);
	assert_eq!(s0, 0.0);
	assert!((poles32[0] - s0) - m0 < 0.0 && (poles32[1] - s0) - m0 > 0.0);
	let expected0 = 2.0_f32.powi(-120);
	assert!(((m0 - expected0) / expected0).abs() <= 4.0 * f32::EPSILON);

	let (s1, m1) = secular_root(
		1,
		ColRef::from_slice(&poles32),
		ColRef::from_slice(&weights32),
		rho32,
	);
	assert_eq!(s1, 1.0);
	let expected1 = 2.0_f32.powi(-80);
	assert!(((m1 - expected1) / expected1).abs() <= 4.0 * f32::EPSILON);

	// f32 overflowing intermediate eval_range_f32 (n = 3).
	let poles3 = [0.0_f32, 1.0, 2.0];
	let weights3 = [2.0_f32.powi(80); 3];
	let (s, m) = secular_root(
		0,
		ColRef::from_slice(&poles3),
		ColRef::from_slice(&weights3),
		1.0_f32,
	);
	assert!((poles3[0] - s) - m < 0.0 && (poles3[1] - s) - m > 0.0);
	// Symmetric poles [0, 1, 2] with equal huge weights -> root 0 is at 1 - 1/sqrt(3).
	let expected = 1.0_f64 - (3.0_f64).sqrt().recip();
	assert!(
		((s as f64 + m as f64) - expected).abs() <= 8.0 * f32::EPSILON as f64
	);
}

#[test]
fn f64_regular_terms_cancel_at_pole() {
	let d = [0.0, 15.0, 20.0];
	let z = [1.5, 0.25, 2.0_f64.powi(-540)];
	// At 20 the regular part is zero and its derivative is 13/1600.
	let expected = 2.0_f64.powi(-540) / (13.0_f64 / 1600.0).sqrt();
	for (i, sign) in [(1, -1.0), (2, 1.0)] {
		let (shift, mu) = secular_root(
			i,
			ColRef::from_slice(&d),
			ColRef::from_slice(&z),
			8.0,
		);
		assert_eq!(shift, 20.0);
		assert!(
			(mu / (sign * expected) - 1.0).abs() <= 8.0 * f64::EPSILON,
			"{mu:e}"
		);
	}
}

#[test]
fn f64_regular_terms_cancel_at_pole_exact_powers_of_two() {
	// At 25, 1/2 - 2.5^2/25 - 1.5^2/9 = 1/2 - 1/4 - 1/4 = 0, derivative = 17/450.
	let d1 = [0.0_f64, 16.0, 25.0];
	for exp in [-540_i32, -570] {
		let z1 = [2.5, 1.5, 2.0_f64.powi(exp)];
		let expected = 2.0_f64.powi(exp) / (17.0_f64 / 450.0).sqrt();
		for (i, sign) in [(1, -1.0), (2, 1.0)] {
			let (shift, mu) = secular_root(
				i,
				ColRef::from_slice(&d1),
				ColRef::from_slice(&z1),
				2.0,
			);
			assert_eq!(shift, 25.0);
			assert!(mu != 0.0);
			assert!((d1[i] - shift) - mu < 0.0);
			if i + 1 < d1.len() {
				assert!((d1[i + 1] - shift) - mu > 0.0);
			}
			assert!(
				(mu / (sign * expected) - 1.0).abs() <= 4.0 * f64::EPSILON,
				"exp={exp} i={i} shift={shift} mu={mu:.17e} expected={:.17e}",
				sign * expected,
			);
		}
	}

	// At 24, 1/16 - 1/24 - (1/16)/3 = 0, derivative = 5/576.
	let d2 = [0.0_f64, 21.0, 24.0];
	let z2 = [1.0, 0.25, 2.0_f64.powi(-540)];
	let expected2 = 2.0_f64.powi(-540) / (5.0_f64 / 576.0).sqrt();
	for (i, sign) in [(1, -1.0), (2, 1.0)] {
		let (shift, mu) = secular_root(
			i,
			ColRef::from_slice(&d2),
			ColRef::from_slice(&z2),
			16.0,
		);
		assert_eq!(shift, 24.0);
		assert!(mu != 0.0);
		assert!((d2[i] - shift) - mu < 0.0);
		if i + 1 < d2.len() {
			assert!((d2[i + 1] - shift) - mu > 0.0);
		}
		assert!(
			(mu / (sign * expected2) - 1.0).abs() <= 4.0 * f64::EPSILON,
			"i={i} shift={shift} mu={mu:.17e} expected={:.17e}",
			sign * expected2,
		);
	}
}

#[test]
fn f64_singleton_rounds_subnormal_correction() {
	let (shift, mu) = secular_root(
		0,
		ColRef::from_slice(&[0.0]),
		ColRef::from_slice(&[1.5]),
		f64::from_bits(1),
	);
	assert_eq!(shift, 0.0);
	assert_eq!(mu.to_bits(), 2);
}

#[test]
fn f64_finite_distance_across_overflowing_pole_span() {
	let big = 2.0_f64.powi(1023);
	let (shift, mu) = secular_root(
		0,
		ColRef::from_slice(&[-big, big]),
		ColRef::from_slice(&[2.0_f64.powi(600); 2]),
		1.0,
	);
	assert_eq!(shift, -big);
	assert_eq!(mu, big);
	assert!((big - shift).is_infinite());
	assert_eq!(2.0 * ((0.5 * big - 0.5 * shift) - 0.5 * mu), big);
}

#[test]
#[should_panic(expected = "secular root correction is not representable")]
fn panics_when_root_correction_underflows_f64() {
	secular_root(
		0,
		ColRef::from_slice(&[0.0_f64, 1.0]),
		ColRef::from_slice(&[2.0_f64.powi(-600), 2.0_f64.powi(-600)]),
		1.0,
	);
}

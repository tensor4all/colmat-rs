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

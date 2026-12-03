//! Regression for tensor4all/colmat-rs#357: the real QZ driver used to run out
//! of iterations and return `Ok` with a `(alpha, beta) = (0, 0)` pair instead of
//! reporting non-convergence.
//!
//! The family is the real analogue of the #352 sweep: `A` is upper Hessenberg
//! with doubled real eigenvalues on its diagonal, its subdiagonal entries span
//! the full `f64` exponent range, and `B` is a random upper triangular pencil.
//! The extreme subdiagonal makes the real QZ burn its `30 n` iteration budget;
//! the doubled diagonal is #352's shape. The parent returns `Ok` with every
//! eigenvalue of the active block left at zero; the fix returns
//! `GevdError::NoConvergence`.
use colmat::linalg::gevd::GevdError;
use colmat::linalg::solvers::GeneralizedEigen;
use colmat::{Mat, Par, c64};

const SEEDS: u64 = 300;
/// Fixed family constant; it is part of the generator, not a seed.
const BASE: u64 = 0x3b;

/// splitmix64, the same generator as `gevd_352_qz_stall_sweep.rs`.
struct Lcg(u64);
impl Lcg {
	fn next(&mut self) -> f64 {
		self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
		z ^= z >> 31;
		((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
	}
	/// A finite value spanning roughly `[1e-300, 1e300]`.
	fn extreme(&mut self) -> f64 {
		10f64.powf(self.next() * 300.0)
	}
}

fn build(n: usize, seed: u64) -> (Mat<f64>, Mat<f64>) {
	let mut rng = Lcg(BASE ^ (seed << 8) ^ n as u64);
	let mut a = Mat::<f64>::zeros(n, n);
	let mut b = Mat::<f64>::zeros(n, n);
	for i in 0..n {
		for j in 0..n {
			if i <= j + 1 {
				a[(i, j)] = if i == j + 1 {
					rng.extreme()
				} else {
					rng.next()
				};
			}
			if i <= j {
				b[(i, j)] = rng.next();
			}
		}
	}
	for p in 0..n / 2 {
		let lambda = rng.next();
		a[(2 * p, 2 * p)] = lambda;
		a[(2 * p + 1, 2 * p + 1)] = lambda;
	}
	(a, b)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Outcome {
	NoConvergence,
	Ok,
	OkZeroPair,
}

fn run(n: usize, seed: u64) -> Outcome {
	let (a, b) = build(n, seed);
	match GeneralizedEigen::<f64>::new_from_real(
		a.as_ref(),
		b.as_ref(),
		Par::Seq,
	) {
		Err(GevdError::NoConvergence) => Outcome::NoConvergence,
		Ok(e) => {
			let zero = c64::new(0.0, 0.0);
			let has_zero_pair = e
				.S_a()
				.column_vector()
				.iter()
				.zip(e.S_b().column_vector().iter())
				.any(|(alpha, beta)| *alpha == zero && *beta == zero);
			if has_zero_pair {
				Outcome::OkZeroPair
			} else {
				Outcome::Ok
			}
		},
	}
}

#[test]
fn real_qz_reports_nonconvergence_instead_of_a_zero_pair() {
	let mut total = 0;
	for n in [6, 14] {
		let mut nonconverged = 0;
		for seed in 0..SEEDS {
			match run(n, seed) {
				Outcome::NoConvergence => nonconverged += 1,
				Outcome::Ok => {},
				Outcome::OkZeroPair => {
					panic!(
						"n={n} seed={seed}: Ok with an alpha = beta = 0 pair"
					)
				},
			}
		}
		assert!(
			nonconverged > 0,
			"n={n}: the sweep no longer exercises the real QZ iteration budget"
		);
		eprintln!(
			"n={n}: {nonconverged}/{SEEDS} NoConvergence, {} Ok",
			SEEDS as usize - nonconverged
		);
		total += nonconverged;
	}
	assert!(
		total >= 3,
		"expected at least one stall per size and two at n=14"
	);

	// The seeds that the parent returned `Ok` with a zero pair for; the fix
	// must name them as non-converged.
	for (n, seed) in [(6, 94), (14, 129), (14, 257)] {
		assert_eq!(run(n, seed), Outcome::NoConvergence, "n={n} seed={seed}");
	}
}

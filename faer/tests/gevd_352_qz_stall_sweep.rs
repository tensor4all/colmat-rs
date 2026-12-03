//! tensor4all/colmat-rs#352: the complex QZ gave up silently on pencils with a doubled
//! eigenvalue, leaving `alpha = beta = 0` pairs while `GeneralizedEigen::new` returned `Ok`.
//! The family is `A = N * B`, `B` unitary, `N = U diag(lambda) U^H` with every
//! `lambda` doubled, so `lambda = alpha / beta` is known. A fixed-seed sweep (a
//! hand-rolled generator, no RNG crate) counts the outcomes. A genuine give-up must
//! be reported as `Err(NoConvergence)`, never `Ok` with a zero pair; the seeds that
//! used to exhaust the iteration budget (n = 14, seeds 26 and 71) are pinned to
//! converge with correct eigenvalues.
use colmat::linalg::gevd::GevdError;
use colmat::linalg::solvers::GeneralizedEigen;
use colmat::{Mat, Par, c64};

struct Lcg(u64);
impl Lcg {
	/// uniform in (-1, 1), splitmix64
	fn next(&mut self) -> f64 {
		self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
		z ^= z >> 31;
		((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
	}
}

/// unitary from Gram-Schmidt (twice) of a random complex matrix
fn unitary(n: usize, rng: &mut Lcg) -> Mat<c64> {
	let mut q =
		Mat::<c64>::from_fn(n, n, |_, _| c64::new(rng.next(), rng.next()));
	for j in 0..n {
		for _ in 0..2 {
			for k in 0..j {
				let mut d = c64::new(0.0, 0.0);
				for i in 0..n {
					d += q[(i, k)].conj() * q[(i, j)];
				}
				for i in 0..n {
					let v = q[(i, k)] * d;
					q[(i, j)] -= v;
				}
			}
		}
		let mut nrm = 0.0;
		for i in 0..n {
			nrm += q[(i, j)].norm().powi(2);
		}
		let nrm = nrm.sqrt();
		for i in 0..n {
			q[(i, j)] /= c64::new(nrm, 0.0);
		}
	}
	q
}

fn matmul(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
	let n = a.nrows();
	Mat::from_fn(n, n, |i, j| {
		let mut s = c64::new(0.0, 0.0);
		for k in 0..n {
			s += a[(i, k)] * b[(k, j)];
		}
		s
	})
}

/// (ok with some alpha/beta exactly 0, Err(NoConvergence), ok and correct)
fn sweep(n: usize, seeds: u64) -> (usize, usize, usize) {
	let (mut silent, mut err, mut good) = (0, 0, 0);
	for seed in 0..seeds {
		match run_seed(n, seed) {
			Outcome::Silent => silent += 1,
			Outcome::NoConvergence => {
				err += 1;
				eprintln!("n = {n}: seed {seed} NoConvergence");
			},
			Outcome::Good => good += 1,
		}
	}
	(silent, err, good)
}

enum Outcome {
	Silent,
	NoConvergence,
	Good,
}

fn run_seed(n: usize, seed: u64) -> Outcome {
	{
		let mut rng = Lcg(0x352 ^ (seed << 8) ^ n as u64);
		let lambda: Vec<c64> = (0..n / 2)
			.flat_map(|_| {
				let l = c64::new(rng.next(), rng.next());
				[l, l]
			})
			.collect();
		let u = unitary(n, &mut rng);
		let b = unitary(n, &mut rng);
		let ud = Mat::from_fn(n, n, |i, j| u[(i, j)] * lambda[j]);
		let uh = Mat::from_fn(n, n, |i, j| u[(j, i)].conj());
		let a = matmul(&matmul(&ud, &uh), &b);
		match GeneralizedEigen::<f64>::new(a.as_ref(), b.as_ref(), Par::Seq) {
			Err(GevdError::NoConvergence) => Outcome::NoConvergence,
			Ok(e) => {
				let pairs: Vec<(c64, c64)> = e
					.S_a()
					.column_vector()
					.iter()
					.zip(e.S_b().column_vector().iter())
					.map(|(a, b)| (*a, *b))
					.collect();
				let zero = c64::new(0.0, 0.0);
				if pairs.iter().any(|(a, b)| *a == zero || *b == zero) {
					return Outcome::Silent;
				}
				// every pair is one of the doubled eigenvalues
				for (alpha, beta) in pairs {
					let l = alpha / beta;
					assert!(
						lambda.iter().any(|w| (l - w).norm() < 1e-6),
						"n = {n}, seed {seed}: unexpected eigenvalue {l}"
					);
				}
				Outcome::Good
			},
		}
	}
}

#[test]
fn doubled_eigenvalue_sweep_never_returns_ok_with_zero_pair() {
	for n in [6, 14] {
		let (silent, err, good) = sweep(n, 300);
		eprintln!(
			"n = {n}: ok-with-zero = {silent}, NoConvergence = {err}, ok = {good}"
		);
		assert_eq!(silent, 0, "n = {n}: Ok with an alpha/beta pair exactly 0");
		assert_eq!(silent + err + good, 300);
	}
}

/// n = 14 seeds 26 and 71 stalled (iteration budget exhausted) before the
/// stagnation-triggered exceptional shift of the unblocked complex QZ.
#[test]
fn previously_stalling_seeds_converge() {
	for seed in [26, 71] {
		assert!(
			matches!(run_seed(14, seed), Outcome::Good),
			"n = 14, seed {seed}: must converge to the doubled eigenvalues"
		);
	}
}

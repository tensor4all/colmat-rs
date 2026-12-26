//! The real QZ runs out of iterations and still returns `Ok`, with `alpha = beta = 0`.

use faer::linalg::solvers::GeneralizedEigen;
use faer::{Mat, c64};

/// splitmix64, uniform in (-1, 1)
struct Rng(u64);
impl Rng {
	fn next(&mut self) -> f64 {
		self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
		z ^= z >> 31;
		((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
	}
}

fn main() {
	let zero = c64::new(0.0, 0.0);
	let mut wrong = false;
	for (n, seed) in [(6usize, 94u64), (14, 129), (14, 257)] {
		// A Hessenberg with doubled diagonal entries and a subdiagonal over the whole
		// exponent range, B upper triangular
		let mut rng = Rng(0x3b ^ (seed << 8) ^ n as u64);
		let mut a = Mat::<f64>::zeros(n, n);
		let mut b = Mat::<f64>::zeros(n, n);
		for i in 0..n {
			for j in 0..n {
				if i <= j + 1 {
					a[(i, j)] = if i == j + 1 {
						10f64.powf(rng.next() * 300.0)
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
		match GeneralizedEigen::<f64>::new_from_real(a.as_ref(), b.as_ref()) {
			Err(e) => println!("n = {n}, seed {seed}: {e:?}"),
			Ok(e) => {
				let zeros = (0..n)
					.filter(|&i| e.S_a()[i] == zero && e.S_b()[i] == zero)
					.count();
				println!(
					"n = {n}, seed {seed}: Ok, alpha = beta = 0 pairs: expected 0  actual {zeros}"
				);
				wrong |= zeros != 0;
			},
		}
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

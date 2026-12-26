//! The complex QZ runs out of iterations and still returns `Ok`, with `alpha = beta = 0`.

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
/// unitary from Gram-Schmidt (twice) of a random complex matrix
fn unitary(n: usize, rng: &mut Rng) -> Mat<c64> {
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

fn main() {
	let n = 6;
	let zero = c64::new(0.0, 0.0);
	let (mut silent, mut err, mut first) = (0, 0, None);
	for seed in 0..300u64 {
		// A = N B with B unitary and N normal, every eigenvalue of N doubled
		let mut rng = Rng(0x352 ^ (seed << 8) ^ n as u64);
		let lambda: Vec<c64> = (0..n / 2)
			.flat_map(|_| [c64::new(rng.next(), rng.next()); 1])
			.flat_map(|l| [l, l])
			.collect();
		let u = unitary(n, &mut rng);
		let b = unitary(n, &mut rng);
		let ud = Mat::from_fn(n, n, |i, j| u[(i, j)] * lambda[j]);
		let uh = Mat::from_fn(n, n, |i, j| u[(j, i)].conj());
		let a = matmul(&matmul(&ud, &uh), &b);
		match GeneralizedEigen::<f64>::new(a.as_ref(), b.as_ref()) {
			Err(_) => err += 1,
			Ok(e) => {
				if (0..n).any(|i| e.S_a()[i] == zero && e.S_b()[i] == zero) {
					silent += 1;
					first = first.or(Some(seed));
				}
			},
		}
	}
	println!("300 regular pencils, n = {n}: {err} returned an error");
	println!(
		"Ok with an alpha = beta = 0 pair: expected 0  actual {silent} (first seed {first:?})"
	);
	let wrong = silent != 0;

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

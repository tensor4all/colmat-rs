//! The complex QZ returns wrong eigenvalues for pencils with repeated
//! eigenvalues because its Wilkinson shift cancels in the discriminant.

use faer::linalg::solvers::GeneralizedEigen;
use faer::{Mat, c64};

fn rng(s: &mut u64) -> f64 {
	*s ^= *s << 13;
	*s ^= *s >> 7;
	*s ^= *s << 17;
	(*s >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.
}

/// `A = N W`, `B = W`, `N = Q diag(lambda) Q^H` with every eigenvalue doubled.
fn doubled_pencil(n: usize, seed: u64) -> (Mat<c64>, Mat<c64>, Vec<c64>) {
	let mut s = seed;
	let g = Mat::from_fn(n, n, |_, _| c64::new(rng(&mut s), rng(&mut s)));
	let q = g.qr().compute_Q();
	let w = Mat::from_fn(n, n, |_, _| c64::new(rng(&mut s), rng(&mut s)));
	let mut ev = Vec::with_capacity(n);
	for i in 0..n {
		if i % 2 == 0 {
			ev.push(c64::new(rng(&mut s), rng(&mut s)));
		} else {
			ev.push(ev[i - 1]);
		}
	}
	let qd = Mat::from_fn(n, n, |i, j| q[(i, j)] * ev[j]);
	let qh = Mat::from_fn(n, n, |i, j| q[(j, i)].conj());
	let normal = &qd * &qh;
	let a = &normal * &w;
	(a, w, ev)
}

fn wrong_eigenvalue_count(
	e: &GeneralizedEigen<f64>,
	expected: &[c64],
) -> usize {
	let n = expected.len();
	let mut used = vec![false; n];
	let mut wrong = 0;
	for j in 0..n {
		let alpha = e.S_a()[j];
		let beta = e.S_b()[j];
		if !alpha.re.is_finite()
			|| !alpha.im.is_finite()
			|| !beta.re.is_finite()
			|| !beta.im.is_finite()
			|| beta.norm() == 0.0
		{
			wrong += 1;
			continue;
		}
		let got = alpha / beta;
		let mut best = None;
		for (k, &want) in expected.iter().enumerate() {
			if used[k] {
				continue;
			}
			let d = (got - want).norm();
			if best.is_none_or(|(_, bd)| d < bd) {
				best = Some((k, d));
			}
		}
		match best {
			Some((k, d)) if d < 1e-6 => used[k] = true,
			_ => wrong += 1,
		}
	}
	wrong
}

fn main() {
	let mut any_wrong = false;
	for n in [2usize, 4, 6, 10, 20, 40] {
		let mut ok_wrong = 0;
		let mut errors = 0;
		let mut first = None;
		for seed in 0..300u64 {
			let (a, b, ev) = doubled_pencil(
				n,
				0xDEADBEEFCAFEu64 + n as u64 + seed * 0x1000,
			);
			match GeneralizedEigen::<f64>::new(a.as_ref(), b.as_ref()) {
				Err(_) => {
					errors += 1;
					first = first.or(Some(seed));
				},
				Ok(e) => {
					if wrong_eigenvalue_count(&e, &ev) != 0 {
						ok_wrong += 1;
						first = first.or(Some(seed));
					}
				},
			}
		}
		println!(
			"n = {n:2}: Ok but wrong expected 0  actual {ok_wrong}/300 (errors {errors}, first seed {first:?})"
		);
		any_wrong |= ok_wrong != 0 || errors != 0;
	}

	if any_wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

//! LLT dynamic regularization of a rank-one positive semidefinite matrix.
//!
//! `A = ones(n, n)` is positive semidefinite of rank one.  With dynamic
//! regularization every pivot after the first is zero and is replaced by
//! `delta`, so `L L^H = A + diag(0, delta, ..., delta)` and every diagonal
//! entry of `L` is `sqrt(delta)` except the first.
//!
//! faer 0.24.4 counts those pivots but leaves the raw (zero) pivot in the
//! factor: the small-n factor is unregularized, and above the leaf size the
//! panel solve reads the zero diagonal and returns non-finite entries.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
	cholesky_in_place, cholesky_in_place_scratch, LltError, LltInfo, LltRegularization,
};
use faer::{Mat, Par};

const DELTA: f64 = 1e-2;
const EPS: f64 = 1e-8;

struct Outcome {
	info: Result<LltInfo, LltError>,
	factor: Mat<f64>,
}

fn factor_ones(n: usize) -> Outcome {
	let mut a = Mat::<f64>::from_fn(n, n, |_, _| 1.0);
	let regularization = LltRegularization {
		dynamic_regularization_delta: DELTA,
		dynamic_regularization_epsilon: EPS,
	};
	let scratch = cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default());
	let mut mem = MemBuffer::new(scratch);
	let info = cholesky_in_place(
		a.as_mut(),
		regularization,
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	);
	Outcome { info, factor: a }
}

fn describe_info(info: &Result<LltInfo, LltError>) -> String {
	match info {
		Ok(info) => format!(
			"Ok(LltInfo {{ dynamic_regularization_count: {} }})",
			info.dynamic_regularization_count
		),
		Err(LltError::NonPositivePivot { index }) => {
			format!("Err(NonPositivePivot {{ index: {} }})", index)
		},
	}
}

fn describe_diag(factor: &Mat<f64>, n: usize) -> String {
	let mut parts = Vec::new();
	for j in 0..n {
		parts.push(format!("{:e}", factor[(j, j)]));
		if parts.len() == 4 && n > 5 {
			parts.push(format!("... {:e}", factor[(n - 1, n - 1)]));
			break;
		}
	}
	format!("[{}]", parts.join(", "))
}

fn count_non_finite(factor: &Mat<f64>, n: usize) -> (usize, Option<(usize, usize)>) {
	let mut count = 0usize;
	let mut first = None;
	for j in 0..n {
		for i in j..n {
			if !factor[(i, j)].is_finite() {
				count += 1;
				if first.is_none() {
					first = Some((i, j));
				}
			}
		}
	}
	(count, first)
}

/// `max |L L^H - (A + E)|`, with `A = ones(n, n)` and `E = diag(0, delta, ...)`.
fn max_reconstruction_error(factor: &Mat<f64>, n: usize) -> f64 {
	let mut worst = 0.0f64;
	for i in 0..n {
		for k in 0..n {
			let mut sum = 0.0f64;
			for j in 0..n {
				if j > i || j > k {
					continue;
				}
				sum += factor[(i, j)] * factor[(k, j)];
			}
			let target = if i == k && i > 0 { 1.0 + DELTA } else { 1.0 };
			let err = (sum - target).abs();
			if err.is_finite() {
				worst = worst.max(err);
			} else {
				return f64::INFINITY;
			}
		}
	}
	worst
}

fn check(n: usize) -> bool {
	let out = factor_ones(n);
	let (non_finite, first) = count_non_finite(&out.factor, n);
	let err = if non_finite == 0 {
		max_reconstruction_error(&out.factor, n)
	} else {
		f64::INFINITY
	};

	// What the contract of `LltRegularization` says: every zero pivot after
	// the first is replaced by `delta`, so the factor is finite, its diagonal
	// is `[1, sqrt(delta), ..., sqrt(delta)]`, and `L L^H = A + E`.
	let expected_count = n - 1;
	let expected_diag = {
		let mut parts = vec!["1e0".to_string()];
		let sqrt_delta = DELTA.sqrt();
		parts.push(format!("{:e}", sqrt_delta));
		if n > 2 {
			parts.push(format!("{:e}", sqrt_delta));
		}
		if n > 3 {
			parts.push("...".to_string());
			parts.push(format!("{:e}", sqrt_delta));
		}
		format!("[{}]", parts.join(", "))
	};

	let info_ok = matches!(
		out.info,
		Ok(LltInfo {
			dynamic_regularization_count,
		}) if dynamic_regularization_count == expected_count
	);
	let diag_ok = (0..n).all(|j| {
		let want = if j == 0 { 1.0 } else { DELTA.sqrt() };
		(out.factor[(j, j)] - want).abs() <= 1e-12
	});
	let recon_ok = err <= 1e-12;

	println!("n = {n}");
	println!(
		"  expected: Ok(LltInfo {{ dynamic_regularization_count: {expected_count} }}), \
		 diag(L) = {expected_diag}, non-finite = 0, max |L L^H - (A + E)| <= 1e-12"
	);
	println!(
		"  actual:   {}, diag(L) = {}, non-finite = {}{}, \
		 max |L L^H - (A + E)| = {:e}",
		describe_info(&out.info),
		describe_diag(&out.factor, n),
		non_finite,
		match first {
			Some((i, j)) => format!(" (first at ({i}, {j}))"),
			None => String::new(),
		},
		err
	);

	let ok = info_ok && diag_ok && recon_ok;
	if !ok {
		println!("  FAIL");
	}
	ok
}

fn main() {
	// On the recorded host, n = 3 and n = 40 take the fallback leaf and
	// leave zero pivots in the factor. n = 100 takes the blocked path,
	// where the panel solve divides by a zero diagonal entry.
	let mut all_ok = true;
	for n in [3usize, 40, 100] {
		all_ok &= check(n);
		if n != 100 {
			println!();
		}
	}
	if !all_ok {
		std::process::exit(1);
	}
	println!("\nPASS: the regularized pivots are in the factor");
}

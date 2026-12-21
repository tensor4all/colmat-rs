//! `LdltInfo::dynamic_regularization_count` misses sign-corrected pivots.
//!
//! In faer 0.24.4 only the `sign == 1 && small_or_negative` branch of the
//! dynamic regularization increments the count.  The other two branches that
//! replace the pivot (`sign == -1 && minus_small_or_positive`, and the
//! unsigned `small_or_negative && minus_small_or_positive`) overwrite `D`
//! without counting, so the public count is lower than the number of pivots
//! that were actually corrected.  The factor itself is correct.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::{
	cholesky_in_place, cholesky_in_place_scratch, LdltError, LdltInfo, LdltRegularization,
};
use faer::{Mat, Par};

const EPS: f64 = 1.0;
const DELTA: f64 = 1.0;

fn diagonal(n: usize) -> Mat<f64> {
	Mat::<f64>::from_fn(n, n, |i, j| {
		if i != j {
			0.0
		} else if i == 0 {
			0.25
		} else if i == 1 {
			-0.25
		} else {
			2.0
		}
	})
}

fn factor(a: &mut Mat<f64>, signs: Option<&[i8]>) -> Result<LdltInfo, LdltError> {
	let regularization = LdltRegularization {
		dynamic_regularization_signs: signs,
		dynamic_regularization_delta: DELTA,
		dynamic_regularization_epsilon: EPS,
	};
	let scratch = cholesky_in_place_scratch::<f64>(
		a.nrows(),
		Par::Seq,
		Default::default(),
	);
	let mut mem = MemBuffer::new(scratch);
	cholesky_in_place(
		a.as_mut(),
		regularization,
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
}

fn describe(info: &Result<LdltInfo, LdltError>) -> String {
	match info {
		Ok(info) => format!(
			"Ok(LdltInfo {{ dynamic_regularization_count: {} }})",
			info.dynamic_regularization_count
		),
		Err(LdltError::ZeroPivot { index }) => {
			format!("Err(ZeroPivot {{ index: {} }})", index)
		},
	}
}

fn expected_diag(n: usize) -> Vec<f64> {
	(0..n)
		.map(|j| {
			if j == 0 {
				DELTA
			} else if j == 1 {
				-DELTA
			} else {
				2.0
			}
		})
		.collect()
}

fn describe_values(values: &[f64]) -> String {
	let n = values.len();
	let mut parts = Vec::new();
	for &v in values {
		parts.push(format!("{}", v));
		if parts.len() == 4 && n > 5 {
			parts.push("...".to_string());
			parts.push(format!("{}", values[n - 1]));
			break;
		}
	}
	format!("[{}]", parts.join(", "))
}

fn describe_diag(a: &Mat<f64>, n: usize) -> String {
	let actual: Vec<f64> = (0..n).map(|j| a[(j, j)]).collect();
	describe_values(&actual)
}

/// One case: build the diagonal, optionally factor it through a transposed
/// (non column-major) view to take the scalar fallback leaf, and compare the
/// reported count against the number of pivots that the factor shows were
/// corrected.
fn check(label: &str, n: usize, signed: bool, transposed: bool) -> bool {
	let mut a = diagonal(n);
	let expected = 2usize;
	let signs_vec: Vec<i8> = (0..n)
		.map(|j| if j == 1 { -1 } else { 1 })
		.collect();
	let signs = if signed {
		Some(signs_vec.as_slice())
	} else {
		None
	};

	let info = if transposed {
		let view = a.transpose_mut();
		let regularization = LdltRegularization {
			dynamic_regularization_signs: signs,
			dynamic_regularization_delta: DELTA,
			dynamic_regularization_epsilon: EPS,
		};
		let scratch = cholesky_in_place_scratch::<f64>(
			view.nrows(),
			Par::Seq,
			Default::default(),
		);
		let mut mem = MemBuffer::new(scratch);
		cholesky_in_place(
			view,
			regularization,
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
	} else {
		factor(&mut a, signs)
	};

	// The factor stores the corrected pivots in D; both the signed and the
	// unsigned case have corrected the first two, so the diagonal is
	// [1, -1, 2, 2, ...].  The count is the only thing that is wrong.
	let want_diag = expected_diag(n);
	let factor_ok = want_diag
		.iter()
		.enumerate()
		.all(|(j, &want)| (a[(j, j)] - want).abs() <= f64::EPSILON);
	let count_ok = matches!(
		info,
		Ok(LdltInfo {
			dynamic_regularization_count,
		}) if dynamic_regularization_count == expected
	);

	println!("{label}");
	println!(
		"  expected: Ok(LdltInfo {{ dynamic_regularization_count: {expected} }}), \
		 diag(D) = {}",
		describe_values(&want_diag)
	);
	println!(
		"  actual:   {}, diag(D) = {}",
		describe(&info),
		describe_diag(&a, n)
	);

	let ok = count_ok && factor_ok;
	if !ok {
		println!("  FAIL");
	}
	ok
}

fn main() {
	let mut all_ok = true;
	all_ok &= check("n = 3, signs [1, -1, 1], column major", 3, true, false);
	println!();
	all_ok &= check("n = 3, signs [1, -1, 1], transposed view (fallback leaf)", 3, true, true);
	println!();
	all_ok &= check("n = 3, no signs, column major", 3, false, false);
	println!();
	all_ok &= check("n = 100, signs [1, -1, 1, ...], column major (blocked)", 100, true, false);

	if !all_ok {
		std::process::exit(1);
	}
	println!("\nPASS: the count matches the corrected pivots");
}

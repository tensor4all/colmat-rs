//! Regression for tensor4all/colmat-rs#477: the blocked real QZ sweep lost part
//! of `B` in its bulge chase, so `gevd_real` returned `Ok` with wrong
//! eigenvalues.
//!
//! The matrix is the one of the issue. With `B = I` the eigenvalues of the
//! pencil are those of `A`, which the standard solver gives independently.
use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::ComputeEigenvectors::No;
use colmat::linalg::gevd::{gevd_real, gevd_scratch};
use colmat::{Mat, Par};

/// Tridiagonal, plus a dense first column with entries in `[-1/2, 1/2]`.
fn issue_matrix(n: usize) -> Mat<f64> {
	Mat::from_fn(n, n, |i, j| {
		let t = if i + 1 == j {
			if j == n - 1 { 1.0 } else { 0.5 }
		} else if j + 1 == i {
			0.5
		} else {
			0.0
		};
		let k = (n - 1 - i) as f64;
		if j == 0 {
			t - 0.5 * (k * k * 0.7).cos()
		} else {
			t
		}
	})
}

/// Largest distance from an eigenvalue of `A` to the nearest one of `(A, I)`.
fn worst_distance(n: usize) -> f64 {
	let a = issue_matrix(n);
	let want = a.eigenvalues(Par::Seq).unwrap();
	let (mut x, mut y) = (a.clone(), Mat::<f64>::identity(n, n));
	let mut re = Diag::<f64>::zeros(n);
	let mut im = Diag::<f64>::zeros(n);
	let mut beta = Diag::<f64>::zeros(n);
	let mut mem = MemBuffer::new(gevd_scratch::<f64>(
		n,
		No,
		No,
		Par::Seq.shape(),
		Default::default(),
	));
	gevd_real(
		x.as_mut(),
		y.as_mut(),
		re.as_mut(),
		im.as_mut(),
		beta.as_mut(),
		None,
		None,
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.unwrap();
	let got = (0..n)
		.map(|i| {
			let b = beta.column_vector()[i];
			let z = (re.column_vector()[i] / b, im.column_vector()[i] / b);
			assert!(z.0.is_finite() && z.1.is_finite(), "n = {n}: {z:?}");
			z
		})
		.collect::<Vec<_>>();
	want.iter()
		.map(|z| {
			got.iter()
				.map(|g| (g.0 - z.re).hypot(g.1 - z.im))
				.fold(f64::INFINITY, f64::min)
		})
		.fold(0.0, f64::max)
}

/// Before the fix: `9.0e-10` at `n = 92` and `6.7e-4` at `n = 180`; about
/// `1e-14` after.
#[test]
fn real_qz_matches_the_standard_eigenvalues() {
	for n in [92, 180] {
		let worst = worst_distance(n);
		let tolerance = 10.0 * n as f64 * f64::EPSILON;
		assert!(worst <= tolerance, "n = {n}: {worst:e} > {tolerance:e}");
	}
}

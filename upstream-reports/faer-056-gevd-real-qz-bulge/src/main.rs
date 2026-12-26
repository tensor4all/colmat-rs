// Matrix from Lingrui's tensor4all/colmat-rs#477. Requesting right
// eigenvectors avoids the independent Hessenberg reduction bug faer-036.
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::gevd::{
	ComputeEigenvectors::{No, Yes},
	gevd_real, gevd_scratch,
};
use faer::{Mat, Par, diag::Diag};

fn main() {
	let n = 300;
	let mut a = Mat::from_fn(n, n, |i, j| {
		let t = if i + 1 == j && j == n - 1 {
			1.0
		} else if i.abs_diff(j) == 1 {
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
	});
	let expected = a.eigenvalues().expect("ordinary eigenvalues");
	let mut b = Mat::<f64>::identity(n, n);
	let mut right = Mat::<f64>::zeros(n, n);
	let mut re = Diag::<f64>::zeros(n);
	let mut im = Diag::<f64>::zeros(n);
	let mut beta = Diag::<f64>::zeros(n);
	let mut mem = MemBuffer::new(gevd_scratch::<f64>(
		n,
		No,
		Yes,
		Par::Seq,
		Default::default(),
	));
	let status = gevd_real(
		a.as_mut(),
		b.as_mut(),
		re.as_mut(),
		im.as_mut(),
		beta.as_mut(),
		None,
		Some(right.as_mut()),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	);
	println!("n = {n}, gevd_real = {status:?}");
	status.expect("generalized eigenvalues");
	let got: Vec<_> = (0..n)
		.map(|i| {
			let b = beta.column_vector()[i];
			let z = (re.column_vector()[i] / b, im.column_vector()[i] / b);
			assert!(
				z.0.is_finite() && z.1.is_finite(),
				"non-finite eigenvalue {i}"
			);
			z
		})
		.collect();
	// B = I, so even the most distant ordinary eigenvalue needs a match.
	let worst = expected
		.iter()
		.map(|z| {
			assert!(z.re.is_finite() && z.im.is_finite());
			got.iter()
				.map(|&(x, y)| (x - z.re).hypot(y - z.im))
				.fold(f64::INFINITY, f64::min)
		})
		.fold(0.0, f64::max);
	let tolerance = 10.0 * n as f64 * f64::EPSILON;
	println!(
		"maximum nearest distance: expected <= {tolerance:.3e}, actual {worst:.3e}"
	);
	if worst > tolerance {
		std::process::exit(1);
	}
}

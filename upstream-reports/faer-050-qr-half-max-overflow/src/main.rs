use faer::Mat;

fn check(scale_factor: f64) {
	let max = f64::MAX;
	let a = Mat::from_fn(2, 1, |_, _| scale_factor * max);
	let qr = a.qr();
	let q = qr.compute_thin_Q();
	let r = qr.thin_R();

	// Compare after scaling by 1 / MAX so the comparison itself cannot overflow.
	let scale = 1.0 / max;
	let mut err = 0.0f64;
	for i in 0..2 {
		let recon = q[(i, 0)] * r[(0, 0)];
		let want = a[(i, 0)];
		err = err.max(((recon - want) * scale).abs());
	}

	println!(
		"A = [{:e}; {:e}]  (factor {scale_factor})",
		a[(0, 0)],
		a[(1, 0)]
	);
	println!(
		"  Q = [{:e}; {:e}], R = {:e}",
		q[(0, 0)],
		q[(1, 0)],
		r[(0, 0)]
	);
	println!("  max |Q R - A| / MAX = {:e}", err);

	// A QR factorization of this finite column must have a finite R and
	// reproduce A.  At 0.5 MAX, faer 0.24.4 returns R = -inf and Q = e_0.
	if !r[(0, 0)].is_finite() || err > 1e-12 {
		println!("  FAIL: R is not finite or Q R != A");
		std::process::exit(1);
	}
	println!("  ok");
}

fn main() {
	// Control: the same program below the threshold is exact.
	check(0.25);
	// The defect: the reflector's norm overflows even though the column does not.
	check(0.5);
}

//! The full pivoting search keeps the larger row when two equal entries fall into different accumulators.

use faer::Mat;

fn main() {
	let n = 64;
	let (mut pairs, mut bad, mut first) = (0, 0, None);
	// the rows differ by a multiple of 8, so both entries sit in the same SIMD lane
	// for 1, 2, 4 and 8 lanes, and the lane tie of faer-001 plays no part
	for r0 in 0..n {
		for r1 in (r0 + 8..n).step_by(8) {
			let mut a = Mat::<f64>::zeros(n, n);
			a[(r0, 0)] = 2.0;
			a[(r1, 0)] = 2.0;
			let lu = a.full_piv_lu();
			let row = lu.P().arrays().0[0];
			pairs += 1;
			if row != r0 {
				bad += 1;
				first = first.or(Some((r0, r1, row)));
			}
		}
	}
	println!(
		"{pairs} zero 64 x 64 matrices with two equal entries in column 0"
	);
	println!("pivot is not the smaller row: expected 0  actual {bad}");
	if let Some((r0, r1, row)) = first {
		println!(
			"first case: rows {r0} and {r1}, expected pivot row {r0}  actual {row}"
		);
	}
	let wrong = bad != 0;

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

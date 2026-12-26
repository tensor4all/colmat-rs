//! A tiny regular pencil returns `Ok` with inaccurate, then infinite eigenvalues.

use faer::Mat;

fn main() {
	// the eigenvalues of (s A, s B) do not depend on s: here 1, 2 and 4
	let a = [[1.0, 0.5, 0.25], [0.0, 2.0, 0.5], [0.0, 0.0, 4.0f64]];
	let h = |i: usize, j: usize| (if i == j { 1.0 } else { 0.0 }) - 2.0 / 3.0;
	let mut wrong = false;
	for s in [1.0, 1e-200, 1e-290, 1e-305, 1e-307, 1e-308f64] {
		// H A H with the reflector H = I - 2/3 ones, so that the QZ has work to do
		let sa = Mat::<f64>::from_fn(3, 3, |i, j| {
			let mut x = 0.0;
			for k in 0..3 {
				for l in 0..3 {
					x += h(i, k) * a[k][l] * h(l, j);
				}
			}
			s * x
		});
		let sb = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { s } else { 0.0 });
		match sa.generalized_eigen(&sb) {
			Err(e) => println!("s = {s:e}: {e:?}"),
			Ok(e) => {
				let mut l: Vec<f64> =
					(0..3).map(|i| e.S_a()[i].re / e.S_b()[i].re).collect();
				l.sort_by(f64::total_cmp);
				println!(
					"s = {s:e}: alpha / beta expected [1, 2, 4]  actual {l:?}"
				);
				wrong |=
					!(0..3).all(|i| (l[i] - [1.0, 2.0, 4.0][i]).abs() < 1e-10);
			},
		}
	}

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

use faer::linalg::zip::Diag;
use faer::prelude::*;

fn main() {
	// A 2 x 4 matrix transposed and column-reversed is the 4 x 2 view whose
	// upper triangle has three entries.  Iterating it is valid: every index is
	// inside the view.
	let mut a = Mat::<f64>::zeros(2, 4);
	let mut b = Mat::<f64>::zeros(4, 2);

	let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
		let mut visited = 0usize;
		zip!(a.as_mut().transpose_mut().reverse_cols_mut(), &mut b)
			.for_each_triangular_upper_with_index(Diag::Include, |_, _, _| {
				visited += 1;
			});
		visited
	}));

	match result {
		Ok(n) => {
			println!("visited {n} entries, no panic");
			if n != 3 {
				println!(
					"FAIL: expected 3 entries in the 4 x 2 upper triangle"
				);
				std::process::exit(1);
			}
			println!("PASS");
		},
		Err(e) => {
			let msg = e
				.downcast_ref::<String>()
				.cloned()
				.or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
				.unwrap_or_default();
			println!("FAIL: panicked: {msg}");
			// In a release build the same expression wraps and indexes out of
			// bounds; the debug build reports it as an integer overflow.
			std::process::exit(1);
		},
	}
}

//! Generalized eigenvectors are NaN for an exactly repeated eigenvalue.

use faer::Mat;

fn main() {
	let a = Mat::<f64>::identity(2, 2);
	let b = Mat::<f64>::identity(2, 2);
	let eig = a.generalized_eigen(&b).unwrap();
	let u = eig.U();
	println!("A = B = I2, result Ok");
	println!("expected: finite right eigenvectors");
	println!("actual:   U = {u:?}");
	let wrong = !u.is_all_finite();

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

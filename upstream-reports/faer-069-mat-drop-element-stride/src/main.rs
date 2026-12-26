//! `Mat` uses an element count as a byte stride and drops the wrong elements.

use faer::Mat;
use std::sync::Mutex;

static DROPPED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// 8 bytes without a heap pointer, so that a wrong drop is recorded and not fatal
struct Tag(u64);
impl Drop for Tag {
	fn drop(&mut self) {
		DROPPED.lock().unwrap().push(self.0);
	}
}

fn tag(i: usize, j: usize) -> Tag {
	Tag((10 * j + i) as u64)
}

fn main() {
	let mut wrong = false;

	let mut m = Mat::from_fn(8, 3, tag);
	m.truncate(8, 1);
	let mut actual = std::mem::take(&mut *DROPPED.lock().unwrap());
	std::mem::forget(m);
	actual.sort();
	let expected: Vec<u64> = (10..18).chain(20..28).collect();
	println!(
		"truncate(8, 1) of an 8 x 3 matrix\n  expected drops {expected:?}\n  actual drops   {actual:?}"
	);
	wrong |= actual != expected;

	std::panic::set_hook(Box::new(|_| {}));
	let _ = std::panic::catch_unwind(|| {
		Mat::from_fn(8, 3, |i, j| {
			if (i, j) == (0, 2) {
				panic!()
			}
			tag(i, j)
		})
	});
	let mut actual = std::mem::take(&mut *DROPPED.lock().unwrap());
	actual.sort();
	let expected: Vec<u64> = (0..8).chain(10..18).collect();
	println!(
		"from_fn that panics at (0, 2)\n  expected drops {expected:?}\n  actual drops   {actual:?}"
	);
	wrong |= actual != expected;

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

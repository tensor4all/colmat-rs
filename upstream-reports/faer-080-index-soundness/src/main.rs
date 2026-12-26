//! Three safe index APIs break Rust's aliasing or bounds rules.

use faer::perm::PermRef;
use faer::utils::bound::{Array, One, Zero};
use faer::with_dim;

fn main() {
	let mut wrong = false;

	// 1. a permutation of dimension `One` has zero-sized indices, but is read as `[u32]`
	#[repr(C)]
	struct Storage {
		index: [Zero; 1],
		unrelated: u32,
	}
	std::panic::set_hook(Box::new(|_| {}));
	let storage = Storage {
		index: [unsafe { std::mem::zeroed() }],
		unrelated: 7,
	};
	assert_eq!(
		(std::mem::size_of_val(&storage.index), storage.unrelated),
		(0, 7)
	);
	let ok = std::panic::catch_unwind(|| {
		PermRef::<'_, u32, One>::new_checked(
			&storage.index,
			&storage.index,
			One,
		);
	})
	.is_ok();
	println!(
		"PermRef::<u32, One>::new_checked on the identity: expected ok  actual {}",
		if ok {
			"ok"
		} else {
			"PANIC, it read the u32 next to the slice"
		}
	);
	wrong |= !ok;

	// 2. `Array::as_mut` returns a lifetime that is not tied to `&mut self`
	with_dim!(N, 2);
	let mut data = [1, 2];
	let array = Array::from_mut(&mut data, N);
	let first = array.as_mut();
	let second = array.as_mut();
	let aliased = std::ptr::eq(first.as_ptr(), second.as_ptr());
	println!(
		"two live `&mut` from Array::as_mut: expected a compile error  actual compiled, same address = {aliased}"
	);
	wrong |= aliased;

	// 3. a reversed range is not checked in a build without debug assertions
	let start = N.idx_inc(2);
	let end = N.idx_inc(0);
	let len = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
		(&array[start..end]).len()
	}));
	println!(
		"Array[2..0]: expected a panic  actual {:?}",
		len.as_ref()
			.map(|l| format!("a slice of length {l}"))
			.map_err(|_| "panic")
	);
	wrong |= len.is_ok();

	if wrong {
		println!("\nWRONG");
		std::process::exit(1);
	}
	println!("\nPASS");
}

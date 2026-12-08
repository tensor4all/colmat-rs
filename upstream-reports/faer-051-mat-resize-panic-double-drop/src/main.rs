use faer::Mat;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

thread_local! {
	static LOG: RefCell<Vec<u32>> = RefCell::new(Vec::new());
}

fn clear() {
	LOG.with(|l| l.borrow_mut().clear());
}

fn counts() -> BTreeMap<u32, usize> {
	let mut c = BTreeMap::new();
	LOG.with(|l| {
		for &x in l.borrow().iter() {
			*c.entry(x).or_insert(0) += 1;
		}
	});
	c
}

fn check(label: &str, expected: &[u32]) -> bool {
	let c = counts();
	let log = LOG.with(|l| l.borrow().clone());
	let mut ok = true;
	for &id in expected {
		if c.get(&id).copied().unwrap_or(0) != 1 {
			ok = false;
		}
	}
	println!("{label}: drop order = {log:?}");
	println!("{label}: per-id count = {c:?}");
	if ok {
		println!("{label}: ok, every element dropped exactly once");
	} else {
		println!("{label}: FAIL, an element was dropped twice or leaked");
	}
	ok
}

#[derive(Debug)]
struct D(u32);

impl Drop for D {
	fn drop(&mut self) {
		LOG.with(|l| l.borrow_mut().push(self.0));
	}
}

fn resize_with_case() -> bool {
	clear();
	let mut m = Mat::from_fn(2, 1, |i, _| D(i as u32));
	let _ = catch_unwind(AssertUnwindSafe(|| {
		m.resize_with(4, 1, |i, _| {
			if i == 3 {
				panic!("closure panics");
			}
			D(100 + i as u32)
		});
	}));
	// Dropping the matrix must drop the surviving elements exactly once.
	drop(m);
	// Rows 0 and 1 are old; row 2 was written before the panic.  Row 3 was
	// never constructed.
	check("resize_with", &[0, 1, 102])
}

fn truncate_case() -> bool {
	clear();
	struct PanicOnDrop(u32);
	static PANIC_ONCE: std::sync::atomic::AtomicBool =
		std::sync::atomic::AtomicBool::new(true);
	impl Drop for PanicOnDrop {
		fn drop(&mut self) {
			LOG.with(|l| l.borrow_mut().push(self.0));
			if self.0 == 1
				&& PANIC_ONCE.swap(false, std::sync::atomic::Ordering::SeqCst)
				&& !std::thread::panicking()
			{
				panic!("element drop panics");
			}
		}
	}
	let mut m = Mat::from_fn(1, 3, |_, j| PanicOnDrop(j as u32));
	let _ = catch_unwind(AssertUnwindSafe(|| {
		m.truncate(1, 1);
	}));
	drop(m);
	check("truncate", &[0, 1, 2])
}

fn main() {
	let ok = resize_with_case() & truncate_case();
	if !ok {
		std::process::exit(1);
	}
	println!("PASS");
}

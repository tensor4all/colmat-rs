//! `Mat::zeros` for the native scalars takes its buffer from `alloc_zeroed`
//! (tensor4all/colmat-rs#342), so a large zero matrix starts on fresh pages and
//! only the pages that are written become resident.
//!
//! One test in its own binary: `VmRSS` is per process, and a test running
//! concurrently in the same process would disturb the measurement.

#[cfg(target_os = "linux")]
fn vm_rss_bytes() -> usize {
	let status = std::fs::read_to_string("/proc/self/status").unwrap();
	let line = status.lines().find(|l| l.starts_with("VmRSS:")).unwrap();
	let kib: usize = line
		.trim_start_matches("VmRSS:")
		.trim()
		.trim_end_matches("kB")
		.trim()
		.parse()
		.unwrap();
	kib * 1024
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore = "reads /proc/self/status")]
fn zeros_pages_become_resident_only_when_written() {
	use colmat::Mat;
	use core::ffi::{c_int, c_long, c_ulong};

	unsafe extern "C" {
		fn prctl(option: c_int, ...) -> c_int;
		fn sysconf(name: c_int) -> c_long;
	}
	const PR_SET_THP_DISABLE: c_int = 41;
	const _SC_PAGESIZE: c_int = 30;
	// the residency claim needs an allocator that leaves fresh pages untouched;
	// glibc's `calloc` writes them when `MALLOC_PERTURB_` is set
	if std::env::var_os("MALLOC_PERTURB_").is_some() {
		eprintln!("skipped: MALLOC_PERTURB_ makes calloc write every page");
		return;
	}
	// with transparent huge pages one write faults in a whole 2 MiB page, which
	// holds part of the written region in every column below, so this process
	// counts base pages instead
	let zero: c_ulong = 0;
	if unsafe { prctl(PR_SET_THP_DISABLE, 1 as c_ulong, zero, zero, zero) } != 0
	{
		eprintln!("skipped: prctl(PR_SET_THP_DISABLE) is not available");
		return;
	}
	let page = unsafe { sysconf(_SC_PAGESIZE) } as usize;
	assert!(page.is_power_of_two());

	const MIB: usize = 1024 * 1024;
	// slack for whatever else the process touches between two readings
	const SLACK: usize = 4 * MIB;
	let size = core::mem::size_of::<f64>();

	// the issue's observable: a 4096 x 4096 `f64` zero matrix (128 MiB) before
	// any write. `alloc` followed by a zero fill makes all of it resident
	let before = vm_rss_bytes();
	let square = Mat::<f64>::zeros(4096, 4096);
	let zeros = vm_rss_bytes().saturating_sub(before);
	assert!(
		zeros < SLACK,
		"Mat::zeros(4096, 4096) raised VmRSS by {} KiB before any write",
		zeros / 1024,
	);
	drop(square);

	// then which pages become resident as a matrix is written
	// a 128 MiB matrix whose columns span 16 pages, so that page rounding at
	// the ends of the written part of a column stays small for any base page
	// size: 8192 x 2048 with 4 KiB pages, 131072 x 128 with 64 KiB pages
	let bytes = 128 * MIB;
	let m = 16 * page / size;
	let n = bytes / (m * size);
	assert!(n >= 2);

	let before = vm_rss_bytes();
	let mut a = Mat::<f64>::zeros(m, n);
	let zeros = vm_rss_bytes().saturating_sub(before);
	assert!(
		zeros < SLACK,
		"Mat::zeros({m}, {n}) raised VmRSS by {} KiB before any write",
		zeros / 1024,
	);

	// column `j` writes rows `j * m / n..m`: half of the entries, the shape of
	// a lower triangle (a lower Cholesky factor) stretched to a tall matrix.
	// the pages it covers run from the page of its first written row to the
	// page of its last row
	let first_row = |j: usize| j * m / n;
	let base = a.as_ptr().addr();
	let stride = a.col_stride() as usize * size;
	assert!(stride == m * size);
	let mut pages = std::collections::BTreeSet::new();
	for j in 0..n {
		let first = (base + j * stride + first_row(j) * size) / page;
		let last = (base + j * stride + (m - 1) * size) / page;
		pages.extend(first..=last);
	}
	let expected = pages.len() * page;
	assert!(expected < bytes * 3 / 4);
	for j in 0..n {
		for i in first_row(j)..m {
			a[(i, j)] = 1.0;
		}
	}
	let lower = vm_rss_bytes().saturating_sub(before);
	assert!(
		lower.abs_diff(expected) < SLACK,
		"writing the lower part made {} KiB resident; its pages hold {} KiB, \
		 the matrix {} KiB",
		lower / 1024,
		expected / 1024,
		bytes / 1024,
	);

	// the rest: the measurement does see every page of the matrix
	for j in 0..n {
		for i in 0..first_row(j) {
			a[(i, j)] = 1.0;
		}
	}
	let full = vm_rss_bytes().saturating_sub(before);
	assert!(
		full.abs_diff(bytes) < SLACK,
		"writing every entry made {} KiB resident, the matrix is {} KiB",
		full / 1024,
		bytes / 1024,
	);
	assert!(a[(0, n - 1)] == 1.0 && a[(m - 1, 0)] == 1.0);
}

//! Non-timed route-count probe for the block Householder apply row split
//! (`tensor4all/colmat-rs#40`). Needs the `bench-internals` feature.
//!
//! ```sh
//! cargo run --release -p colmat --features bench-internals --example householder_route_probe
//! ```
//!
//! Executes the full-size keyaki curve (`4096x96`, `4096x256`, `16384x256` for `f64` and `c64`,
//! at 4T/8T on the host default team and 16T/32T/60T on the `x86_64-avx2` dispatch row) and
//! reports `(row_splits, col_splits, row_tasks)` for each cell.
//!
//! Note: constructing the 16T/32T/60T pools with `DispatchCosts::for_class(HostClass::X86_64Avx2)`
//! pins only the high-width dispatch costs, not the host-dependent serial kernel rates
//! (`colmat::utils::cost::rates()` still uses the executing host's detected `HostClass`).

#[cfg(all(feature = "bench-internals", feature = "threadteam"))]
mod imp {
	use colmat::bench_internals::{
		block_apply_route_counts, reset_block_apply_last_row_tasks,
	};
	use colmat::dyn_stack::{MemBuffer, MemStack};
	use colmat::linalg::householder::{
		apply_block_householder_on_the_left_in_place_scratch,
		apply_block_householder_on_the_left_in_place_with_conj,
	};
	use colmat::traits::ComplexField;
	use colmat::traits::math_utils::one;
	use colmat::{Conj, Mat, Par, c64};
	use core::time::Duration;
	use threadteam::{DispatchCosts, HostClass, Pool};

	const ROW_SPLIT_MIN_ROWS: usize = 256;

	fn count_block<T: ComplexField>(
		m: usize,
		n: usize,
		k: usize,
		par: Par<'_>,
	) -> (usize, usize, usize) {
		let basis = Mat::<T>::zeros(m, n);
		let mut factor = Mat::<T>::zeros(n, n);
		for i in 0..n {
			factor[(i, i)] = one();
		}
		let mut target = Mat::<T>::zeros(m, k);
		let mut mem = MemBuffer::new(
			apply_block_householder_on_the_left_in_place_scratch::<T>(m, n, k),
		);
		let (r0, c0, _) = block_apply_route_counts();
		reset_block_apply_last_row_tasks();
		apply_block_householder_on_the_left_in_place_with_conj(
			basis.as_ref(),
			factor.as_ref(),
			Conj::No,
			target.as_mut(),
			par,
			MemStack::new(&mut mem),
		);
		let (r1, c1, last_row_tasks) = block_apply_route_counts();
		(r1 - r0, c1 - c0, last_row_tasks)
	}

	pub fn main() {
		let host_class = colmat::utils::cost::HostClass::detect().name();
		println!(
			"# block Householder apply route counts (host_rates={host_class}; 16T/32T/60T pin x86_64-avx2 dispatch costs only)"
		);
		println!(
			"| shape | dtype | threads | row_splits | col_splits | row_tasks |"
		);
		println!("| --- | --- | ---: | ---: | ---: | ---: |");

		let shapes = [
			("4096x96", 4096usize, 96usize, 96usize),
			("4096x256", 4096, 256, 256),
			("16384x256", 16384, 256, 256),
		];
		for &(label, m, n, k) in &shapes {
			for &threads in &[4usize, 8] {
				colmat::team::with_team(threads, |mut par| {
					let (rf, cf, rtf) =
						count_block::<f64>(m, n, k, par.reborrow());
					let (rc, cc, rtc) = count_block::<c64>(m, n, k, par);
					println!(
						"| {label} | f64 | {threads} | {rf} | {cf} | {rtf} |"
					);
					println!(
						"| {label} | c64 | {threads} | {rc} | {cc} | {rtc} |"
					);
					assert_eq!(
						(rf, cf, rtf),
						(1, 0, threads),
						"f64 {label} {threads}T"
					);
					assert_eq!(
						(rc, cc, rtc),
						(1, 0, threads),
						"c64 {label} {threads}T"
					);
				});
			}
			// Pins only the high-width dispatch costs, not `utils::cost::rates()`.
			let avx2_costs = DispatchCosts::for_class(HostClass::X86_64Avx2);
			for &threads in &[16usize, 32, 60] {
				let team = Pool::builder()
					.threads(threads)
					.acquire_timeout(Duration::from_secs(30))
					.dispatch_costs(avx2_costs)
					.build()
					.expect("pool build")
					.into_team(threads)
					.expect("an idle pool");
				let mut exec = team.exec(threads);
				exec.team(|mut t| {
					let (rf, cf, rtf) =
						count_block::<f64>(m, n, k, Par::Team(t.reborrow()));
					let (rc, cc, rtc) =
						count_block::<c64>(m, n, k, Par::Team(t));
					println!(
						"| {label} | f64 | {threads} | {rf} | {cf} | {rtf} |"
					);
					println!(
						"| {label} | c64 | {threads} | {rc} | {cc} | {rtc} |"
					);
					let expect_row = m / ROW_SPLIT_MIN_ROWS >= threads;
					let want = if expect_row {
						(1, 0, threads)
					} else {
						(0, 1, 0)
					};
					assert_eq!((rf, cf, rtf), want, "f64 {label} {threads}T");
					assert_eq!((rc, cc, rtc), want, "c64 {label} {threads}T");
				})
				.expect("a team token");
			}
		}
	}
}

#[cfg(all(feature = "bench-internals", feature = "threadteam"))]
fn main() {
	imp::main();
}

#[cfg(not(all(feature = "bench-internals", feature = "threadteam")))]
fn main() {
	eprintln!(
		"householder_route_probe needs the `bench-internals` and `threadteam` features"
	);
}

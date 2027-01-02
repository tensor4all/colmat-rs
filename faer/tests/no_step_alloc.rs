//! #111: a parallel region allocates nothing on the heap. Each counted call below runs on a held
//! team after a warm-up. Existing configurable gates are forced with `ParThreshold::Fixed(0)`;
//! Pfaffian uses its derived gate on a larger input. The allocator counts every allocation
//! of the process (any thread) while the call runs. The team,
//! the matrices and the scratch are built outside the counted interval, and the check that the
//! regions did dispatch reads the team counters after it.
#![cfg(all(feature = "std", feature = "threadteam"))]
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::utils::cost::ParThreshold;
use colmat::utils::team::stats;
use colmat::{Auto, Mat, Par};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
/// the largest allocation made while counting: a call that recycles its output buffer still
/// allocates small things, but nothing the size of what it recycles
static LARGEST: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		if COUNTING.load(Ordering::Relaxed) {
			ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
			LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
		}
		unsafe { System.alloc(layout) }
	}
	unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
		if COUNTING.load(Ordering::Relaxed) {
			ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
			LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
		}
		unsafe { System.alloc_zeroed(layout) }
	}
	unsafe fn realloc(
		&self,
		ptr: *mut u8,
		layout: Layout,
		new_size: usize,
	) -> *mut u8 {
		if COUNTING.load(Ordering::Relaxed) {
			ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
			LARGEST.fetch_max(new_size, Ordering::Relaxed);
		}
		unsafe { System.realloc(ptr, layout, new_size) }
	}
	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		unsafe { System.dealloc(ptr, layout) }
	}
}
#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations during `f`, the largest of them, and the number of parallel sections and splits it
/// dispatched.
fn counted_bytes(f: impl FnMut()) -> (usize, usize, usize) {
	let (n, largest, parallel, _) = counted_stats(f);
	(n, largest, parallel)
}

/// As [`counted_bytes`], and the team counters of the counted call (which route a product took).
fn counted_stats(mut f: impl FnMut()) -> (usize, usize, usize, stats::Stats) {
	f(); // warm-up: first-use allocations (thread locals, lazy statics) are not the region's
	stats::enable(true);
	let _ = stats::take();
	ALLOCATIONS.store(0, Ordering::SeqCst);
	LARGEST.store(0, Ordering::SeqCst);
	COUNTING.store(true, Ordering::SeqCst);
	f();
	COUNTING.store(false, Ordering::SeqCst);
	let n = ALLOCATIONS.load(Ordering::SeqCst);
	let largest = LARGEST.load(Ordering::SeqCst);
	stats::enable(false);
	let s = stats::take();
	let parallel = s.run.iter().skip(2).sum::<usize>()
		+ s.split.iter().skip(2).sum::<usize>();
	(n, largest, parallel, s)
}

/// Allocations during `f`, and the number of parallel sections and splits it dispatched.
fn counted(f: impl FnMut()) -> (usize, usize) {
	let (n, _, parallel) = counted_bytes(f);
	(n, parallel)
}

fn sample(m: usize, n: usize, seed: u64) -> Mat<f64> {
	let mut x = seed
		.wrapping_mul(6364136223846793005)
		.wrapping_add(1442695040888963407);
	Mat::from_fn(m, n, |_, _| {
		x = x
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
	})
}

// one test function: the counter is process wide, so nothing else may run while it counts
#[test]
fn parallel_regions_allocate_nothing() {
	use colmat::linalg::cholesky::lblt::factor as lblt;
	use colmat::linalg::lu::full_pivoting::factor as flu;
	for width in [4usize, 8, 70] {
		colmat::team::with_team(width, |mut par: Par<'_>| {
			if width == 4 {
				use colmat::linalg::lu::banded;
				let (n, nrhs) = (100, 8);
				let original =
					Mat::from_fn(
						4,
						n,
						|i, _| if i == 2 { 4.0f64 } else { 1.0 },
					);
				let mut band = original.clone();
				let mut pivots = vec![0; n];
				let b = sample(n, nrhs, 351);
				let mut rhs = b.clone();
				let mut factor_mem =
					MemBuffer::new(banded::lu_in_place_scratch());
				let mut solve_mem =
					MemBuffer::new(banded::solve_in_place_scratch());
				let (allocations, parallel) = counted(|| {
					band.copy_from(&original);
					rhs.copy_from(&b);
					let lu = banded::lu_in_place(
						band.as_mut(),
						1,
						1,
						&mut pivots,
						par.reborrow(),
						MemStack::new(&mut factor_mem),
					)
					.unwrap();
					lu.solve_in_place(
						rhs.as_mut(),
						par.reborrow(),
						MemStack::new(&mut solve_mem),
					);
				});
				assert_eq!(allocations, 0, "banded LU or solve allocated");
				assert!(
					parallel > 0,
					"banded solve did not dispatch to the held team"
				);

				use colmat::linalg::lu::tridiagonal;
				let (mut lower, mut diagonal, mut upper) =
					(vec![0.0; n - 1], vec![0.0; n], vec![0.0; n - 1]);
				let mut scratch = MemBuffer::new(
					tridiagonal::solve_in_place_scratch::<f64>(n, nrhs),
				);
				let (allocations, parallel) = counted(|| {
					lower.fill(2.0);
					diagonal.fill(0.0);
					upper.fill(1.0);
					rhs.copy_from(&b);
					tridiagonal::solve_in_place(
						&mut lower,
						&mut diagonal,
						&mut upper,
						rhs.as_mut(),
						par.reborrow(),
						MemStack::new(&mut scratch),
					)
					.unwrap();
				});
				assert_eq!(allocations, 0, "tridiagonal solve allocated");
				assert!(
					parallel > 0,
					"tridiagonal solve did not dispatch to the held team"
				);

				use colmat::linalg::cholesky::banded as banded_llt;
				let original = Mat::from_fn(3, n, |i, _| if i == 0 { 6.0 } else { 1.0 });
				let mut band = original.clone();
				let mut factor_mem = MemBuffer::new(banded_llt::cholesky_in_place_scratch());
				let mut solve_mem = MemBuffer::new(banded_llt::solve_in_place_scratch());
				let (allocations, parallel) = counted(|| {
					band.copy_from(&original);
					rhs.copy_from(&b);
					let llt = banded_llt::cholesky_in_place(
						band.as_mut(),
						2,
						par.reborrow(),
						MemStack::new(&mut factor_mem),
					)
					.unwrap();
					llt.solve_in_place(
						rhs.as_mut(),
						par.reborrow(),
						MemStack::new(&mut solve_mem),
					);
				});
				assert_eq!(allocations, 0, "banded Cholesky or solve allocated");
				assert!(
					parallel > 0,
					"banded Cholesky solve did not dispatch to the held team"
				);

				use colmat::linalg::qr::banded as banded_qr;
				let offsets: Vec<usize> =
					(0..n).map(|i| (i / 2).min(n / 2 - 3)).collect();
				let original = Mat::from_fn(n, 3, |i, l| {
					if i / 2 == offsets[i] + l {
						4.0f64
					} else {
						1.0 + (i % 5) as f64 * 0.1
					}
				});
				let mut packed = original.clone();
				let mut qr_mem =
					MemBuffer::new(banded_qr::qr_in_place_scratch());
				let mut solve_mem =
					MemBuffer::new(banded_qr::solve_in_place_scratch());
				let (allocations, parallel) = counted(|| {
					packed.copy_from(&original);
					rhs.copy_from(&b);
					let qr = banded_qr::qr_in_place(
						packed.as_mut(),
						&offsets,
						n / 2,
						rhs.as_mut(),
						0,
						par.reborrow(),
						MemStack::new(&mut qr_mem),
					);
					qr.solve_in_place(
						rhs.as_mut(),
						par.reborrow(),
						MemStack::new(&mut solve_mem),
					)
					.unwrap();
				});
				assert_eq!(allocations, 0, "banded QR or solve allocated");
				assert!(
					parallel > 0,
					"banded QR solve did not dispatch to the held team"
				);
			}
			// Identity-seeded thin Q on a held team: output and scratch are reused.
			if width <= 8 {
				use colmat::linalg::qr::no_pivoting::{factor, unitary};
				let (m, n, block) = (1024, 257, 16);
				let a0 = sample(m, n, 84);
				let mut packed = a0.clone();
				let mut coeff = Mat::<f64>::zeros(block, n);
				let params = colmat::Spec::new(factor::QrParams {
					recursion_leaf_size: 8,
					..<factor::QrParams as Auto<f64>>::auto()
				});
				let mut factor_mem =
					MemBuffer::new(factor::qr_in_place_scratch::<f64>(
						m,
						n,
						block,
						par.shape(),
						params,
					));
				let (allocs, parallel) = counted(|| {
					packed.copy_from(&a0);
					factor::qr_in_place(
						packed.as_mut(),
						coeff.as_mut(),
						par.reborrow(),
						MemStack::new(&mut factor_mem),
						params,
					);
				});
				assert!(
					parallel > 0,
					"QR factor, width {width}: no parallel region"
				);
				assert_eq!(allocs, 0, "QR factor, width {width}");
				let mut q = Mat::<f64>::zeros(m, n);
				let mut mem = MemBuffer::new(unitary::unitary_scratch::<f64>(
					m,
					n,
					n,
					block,
					par.shape(),
				));
				let (allocs, parallel) = counted(|| {
					unitary::unitary(
						q.as_mut(),
						packed.as_ref(),
						coeff.as_ref(),
						false,
						par.reborrow(),
						MemStack::new(&mut mem),
					);
				});
				assert!(
					parallel > 0,
					"QR thin Q, width {width}: no parallel region"
				);
				assert_eq!(allocs, 0, "QR thin Q, width {width}");
				// The small paths (tensor4all/colmat-rs#269): the factor, the thin Q and the
				// sequence apply below their gates, on the held team and sequentially. They run on
				// the calling thread, so only the allocation count is asserted.
				use colmat::linalg::householder;
				for (m, n) in [(32usize, 32usize), (96, 96), (256, 64)] {
					let block = factor::recommended_block_size::<f64>(m, n);
					let k = Ord::min(m, n);
					let a0 = sample(m, n, 269);
					let mut packed = a0.clone();
					let mut coeff = Mat::<f64>::zeros(block, k);
					let mut q = Mat::<f64>::zeros(m, k);
					let mut mem = MemBuffer::new(colmat::dyn_stack::StackReq::all_of(&[
						factor::qr_in_place_scratch::<f64>(m, n, block, par.shape(), Default::default()),
						unitary::unitary_scratch::<f64>(m, n, k, block, par.shape()),
						householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(m, block, k),
					]));
					for seq in [false, true] {
						let (allocs, _) = counted(|| {
							let mut p =
								if seq { Par::Seq } else { par.reborrow() };
							packed.copy_from(&a0);
							factor::qr_in_place(
								packed.as_mut(),
								coeff.as_mut(),
								p.reborrow(),
								MemStack::new(&mut mem),
								Default::default(),
							);
							unitary::unitary(
								q.as_mut(),
								packed.as_ref(),
								coeff.as_ref(),
								false,
								p.reborrow(),
								MemStack::new(&mut mem),
							);
							q.fill(0.0);
							for i in 0..k {
								q[(i, i)] = 1.0;
							}
							householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
								packed.get(.., ..k),
								coeff.as_ref(),
								colmat::Conj::No,
								q.as_mut(),
								p,
								MemStack::new(&mut mem),
							);
						});
						assert_eq!(
							allocs, 0,
							"small QR {m}x{n}, width {width}, seq {seq}"
						);
					}
				}
				// The tridiagonal EVD solver, including its independent merge repairs.
				use colmat::linalg::evd::{
					ComputeEigenvectors, tridiagonal_self_adjoint_evd,
					tridiagonal_self_adjoint_evd_scratch,
				};
				let n = 256;
				let diag =
					colmat::Col::<f64>::from_fn(n, |i| (i % 19) as f64 / 19.0)
						.into_diagonal();
				let sub = colmat::Col::<f64>::from_fn(n - 1, |i| {
					0.2 + (i % 7) as f64 / 13.0
				})
				.into_diagonal();
				let mut values = colmat::diag::Diag::<f64>::zeros(n);
				let mut vectors = Mat::<f64>::zeros(n, n);
				let params = Default::default();
				let mut mem = MemBuffer::new(
					tridiagonal_self_adjoint_evd_scratch::<f64>(
						n,
						ComputeEigenvectors::Yes,
						par.shape(),
						params,
					),
				);
				let (allocs, parallel) = counted(|| {
					tridiagonal_self_adjoint_evd(
						diag.as_ref(),
						sub.as_ref(),
						values.as_mut(),
						Some(vectors.as_mut()),
						par.reborrow(),
						MemStack::new(&mut mem),
						params,
					)
					.unwrap();
				});
				assert!(
					parallel > 0,
					"tridiagonal EVD, width {width}: no parallel region"
				);
				assert_eq!(allocs, 0, "tridiagonal EVD, width {width}");

				// The tridiagonal reduction's compact-factor upgrade draws its partials
				// from the caller's scratch instead of allocating per block
				// (colmat-rs#43 P1).
				use colmat::linalg::evd::tridiag;
				// c64 (not f64) at n = 256 so the upgrade's deep branch is reached on
				// AVX2 hosts too (colmat-rs#43 P1)
				let n = 256;
				let block = colmat::linalg::qr::no_pivoting::factor::recommended_block_size::<
					colmat::c64,
				>(n, n);
				let re = sample(n, n, 43);
				let im = sample(n, n, 44);
				let z = Mat::<colmat::c64>::from_fn(n, n, |i, j| {
					colmat::c64::new(re[(i, j)], im[(i, j)])
				});
				let a0 = &z + z.adjoint();
				let mut a = a0.clone();
				let mut h = Mat::<colmat::c64>::zeros(block, n - 1);
				let mut mem = MemBuffer::new(
					tridiag::tridiag_in_place_scratch::<colmat::c64>(
						n,
						par.shape(),
						Default::default(),
					),
				);
				let (allocs, parallel) = counted(|| {
					a.copy_from(&a0);
					tridiag::tridiag_in_place(
						a.as_mut(),
						h.as_mut(),
						par.reborrow(),
						MemStack::new(&mut mem),
						Default::default(),
					);
				});
				assert!(
					parallel > 0,
					"tridiagonalization, width {width}: no parallel region"
				);
				assert_eq!(
					allocs, 0,
					"tridiagonalization, width {width}: upgrade allocated"
				);
			}

			// full pivoting LU: the per-step pivot search (`for_each` over column blocks)
			let n = 96;
			let a0 = sample(n, n, 1);
			let mut a = a0.clone();
			let (mut p, mut pi, mut q, mut qi) = (
				vec![0usize; n],
				vec![0usize; n],
				vec![0usize; n],
				vec![0usize; n],
			);
			let params = flu::FullPivLuParams {
				par_threshold: ParThreshold::Fixed(0),
				..<flu::FullPivLuParams as Auto<f64>>::auto()
			};
			let mut mem =
				MemBuffer::new(flu::lu_in_place_scratch::<usize, f64>(
					n,
					n,
					par.shape(),
					params.into(),
				));
			let (allocs, parallel) = counted(|| {
				a.copy_from(&a0);
				flu::lu_in_place(
					a.as_mut(),
					&mut p,
					&mut pi,
					&mut q,
					&mut qi,
					par.reborrow(),
					MemStack::new(&mut mem),
					params.into(),
				);
			});
			assert!(
				parallel > 0,
				"full pivoting LU, width {width}: no parallel region"
			);
			assert_eq!(allocs, 0, "full pivoting LU, width {width}");

			// partial pivoting LU at a 2 KiB column stride: the `U` panel solves stage their right
			// hand sides in a per-thread buffer, which grows during the warm-up and is reused after
			{
				use colmat::linalg::lu::partial_pivoting::factor as plu;
				let n = 256;
				let a0 = sample(n, n, 4);
				let mut a = a0.clone();
				assert_eq!(
					a.col_stride() as usize * core::mem::size_of::<f64>()
						% 1024,
					0
				);
				let (mut p, mut pi) = (vec![0usize; n], vec![0usize; n]);
				let params = plu::PartialPivLuParams {
					par_threshold: ParThreshold::Fixed(0),
					..<plu::PartialPivLuParams as Auto<f64>>::auto()
				};
				let mut mem =
					MemBuffer::new(plu::lu_in_place_scratch::<usize, f64>(
						n,
						n,
						par.shape(),
						params.into(),
					));
				let (allocs, parallel) = counted(|| {
					a.copy_from(&a0);
					plu::lu_in_place(
						a.as_mut(),
						&mut p,
						&mut pi,
						par.reborrow(),
						MemStack::new(&mut mem),
						params.into(),
					);
				});
				assert!(
					parallel > 0,
					"partial pivoting LU, width {width}: no parallel region"
				);
				assert_eq!(allocs, 0, "partial pivoting LU, width {width}");
			}

			// `PartialPivLu::factor_into` (#191): a factorization into a factor buffer that is
			// already resident. The two factor blocks and the two permutation arrays are reused, so
			// what a repeat call still allocates is the `min(m, n) * size_of::<usize>()`-byte
			// transposition scratch and nothing else: the factor buffer's own bytes must never
			// appear, which is the 4.4-4.8 ms first touch this path exists to keep off the repeat
			// calls. The permutation arrays cannot make the count grow either.
			{
				use colmat::linalg::solvers::PartialPivLu;
				let n = 256;
				let a0 = sample(n, n, 9);
				let a1 = sample(n, n, 11);
				let mut lu = PartialPivLu::new(a0.as_ref(), par.reborrow());
				let factor_bytes = 2 * n * n * core::mem::size_of::<f64>();
				let factors = lu.L().as_ptr() as usize;
				lu.factor_into(a1.as_ref(), par.reborrow());
				let (allocs, largest, parallel) = counted_bytes(|| {
					lu.factor_into(a1.as_ref(), par.reborrow());
				});
				assert!(
					parallel > 0,
					"PartialPivLu factor_into, width {width}: no parallel region"
				);
				assert!(
					largest < factor_bytes,
					"PartialPivLu factor_into, width {width}: allocated {largest} bytes, the factor buffer is {factor_bytes}"
				);
				assert_eq!(
					allocs, 1,
					"PartialPivLu factor_into, width {width}: {allocs} allocations, and the transposition scratch is the only per-call one"
				);
				let (again, _, _) = counted_bytes(|| {
					lu.factor_into(a1.as_ref(), par.reborrow());
				});
				assert_eq!(
					allocs, again,
					"PartialPivLu factor_into, width {width}: the count grew on the next call"
				);
				assert!(
					lu.L().as_ptr() as usize == factors,
					"PartialPivLu factor_into, width {width}: the factor buffer moved"
				);
			}

			// Bunch-Kaufman with full pivoting: rank-one and rank-two steps
			let x = sample(n, n, 2);
			let s0 = &x + x.transpose();
			let mut s = s0.clone();
			let mut sub = colmat::diag::Diag::<f64>::zeros(n);
			let params = lblt::LbltParams {
				pivoting: lblt::PivotingStrategy::Full,
				par_threshold: ParThreshold::Fixed(0),
				..<lblt::LbltParams as Auto<f64>>::auto()
			};
			let mut mem = MemBuffer::new(lblt::cholesky_in_place_scratch::<
				usize,
				f64,
			>(n, par.shape(), params.into()));
			let (allocs, parallel) = counted(|| {
				s.copy_from(&s0);
				lblt::cholesky_in_place(
					s.as_mut(),
					sub.as_mut(),
					&mut p,
					&mut pi,
					par.reborrow(),
					MemStack::new(&mut mem),
					params.into(),
				);
			});
			assert!(
				parallel > 0,
				"Bunch-Kaufman, width {width}: no parallel region"
			);
			assert_eq!(allocs, 0, "Bunch-Kaufman, width {width}");
			// both update ranks ran: a 2x2 pivot leaves a nonzero subdiagonal entry, a 1x1 a zero
			let subs: Vec<f64> = (0..n).map(|i| sub[i]).collect();
			assert!(
				subs.iter().any(|&x| x != 0.0) && subs.contains(&0.0),
				"Bunch-Kaufman, width {width}: a pivot size never occurred"
			);

			// Pfaffian: the complete call, including its internally partitioned column updates.
			let x = sample(258, 258, 171);
			let a0 = &x - x.transpose();
			let mut mem = MemBuffer::new(
				colmat::linalg::pfaffian::pfaffian_scratch::<f64>(258),
			);
			let (allocs, parallel) = counted(|| {
				let value = colmat::linalg::pfaffian::pfaffian(
					a0.as_ref(),
					par.reborrow(),
					MemStack::new(&mut mem),
				)
				.unwrap();
				assert!(value.is_finite());
			});
			assert!(
				parallel > 0,
				"Pfaffian, width {width}: no parallel region"
			);
			assert_eq!(allocs, 0, "Pfaffian, width {width}");

			// Pfaffian + inverse sharing one Parlett-Reid reduction.
			let mut inv_out = Mat::<f64>::zeros(258, 258);
			let mut inv_mem = MemBuffer::new(
				colmat::linalg::pfaffian::pfaffian_inverse_scratch::<f64>(258),
			);
			// Warm any thread-local GEMM packing workspace before counting.
			let warm_pf = colmat::linalg::pfaffian::pfaffian_inverse(
				a0.as_ref(),
				inv_out.as_mut(),
				par.reborrow(),
				MemStack::new(&mut inv_mem),
			)
			.unwrap();
			assert!(warm_pf.is_finite());
			let (allocs, parallel) = counted(|| {
				let value = colmat::linalg::pfaffian::pfaffian_inverse(
					a0.as_ref(),
					inv_out.as_mut(),
					par.reborrow(),
					MemStack::new(&mut inv_mem),
				)
				.unwrap();
				assert!(value.is_finite());
			});
			assert!(
				parallel > 0,
				"pfaffian_inverse, width {width}: no parallel region"
			);
			assert_eq!(allocs, 0, "pfaffian_inverse, width {width}");

			// a plain product on the team takes one of two x86 routes, and both must stay
			// allocation free: a product of at most `TILED_CEILING` serial work is cut into
			// tiles (no job tables), a larger one goes to the kernel's own job grid, whose
			// parallel tables come from the calling thread's workspace (faer#223)
			#[cfg(target_arch = "x86_64")]
			if std::arch::is_x86_feature_detected!("avx2")
				&& std::arch::is_x86_feature_detected!("fma")
			{
				// a side 1.5 times past the ceiling at this host's own f64 rate (the same
				// derivation as `team_kernel_products_match_sequential_for_every_dtype`), so
				// the kernel-grid shapes stay above it whatever the rate table says
				let rate = colmat::utils::cost::ns_per_mac::f64();
				let side = (1.5 * 8.0e6 / rate).cbrt() as usize + 8;
				// (shape, kernel grid?): tile route below the ceiling; above it the same shape
				// again, a larger one (the job tables grow, `tables.resize`), then the first
				// again (the grown tables are reused)
				for &(m, n, k, grid) in &[
					(384usize, 320usize, 448usize, false),
					(768, 320, 448, false),
					(side, side, side, true),
					(2 * side, side, side, true),
					(side, side, side, true),
				] {
					let a = sample(m, k, 31);
					let b = sample(k, n, 32);
					let mut c = sample(m, n, 33);
					let (allocs, _, parallel, st) = counted_stats(|| {
						colmat::linalg::matmul::matmul(
							c.as_mut(),
							colmat::Accum::Replace,
							a.as_ref(),
							b.as_ref(),
							1.0,
							par.reborrow(),
						);
					});
					assert!(
						parallel > 0,
						"matmul {m}x{n}x{k}, width {width}: no parallel region"
					);
					if grid {
						assert!(
							st.gemm_team_kernel > 0 && st.gemm_tiled == 0,
							"matmul {m}x{n}x{k}, width {width}: not the kernel grid: {st:?}"
						);
					} else {
						assert!(
							st.gemm_tiled > 0 && st.gemm_team_kernel == 0,
							"matmul {m}x{n}x{k}, width {width}: not the tile route: {st:?}"
						);
					}
					assert_eq!(allocs, 0, "matmul {m}x{n}x{k}, width {width}");
				}
			}

			// #43: sparse x sparse numeric product allocates nothing on a held team and
			// sizes the allocating wrapper's workspace to the dispatched width (`m x 1` below
			// the parallel floor, not `m x width`).
			{
				use colmat::sparse::linalg::matmul::{
					sparse_sparse_matmul, sparse_sparse_matmul_numeric,
					sparse_sparse_matmul_numeric_scratch,
					sparse_sparse_matmul_symbolic,
				};
				use colmat::sparse::{SparseColMat, SparseColMatMut, Triplet};
				let n = 3000usize;
				let triplets: Vec<_> = (0..n)
					.flat_map(|j| {
						(0..4).map(move |t| {
							let i = (j * 7 + t * 131) % n;
							Triplet::new(i, j, ((i + 2 * j) as f64).sin())
						})
					})
					.collect();
				let a = SparseColMat::<usize, f64>::try_new_from_triplets(
					n, n, &triplets,
				)
				.unwrap();
				let (sym, info) =
					sparse_sparse_matmul_symbolic(a.symbolic(), a.symbolic())
						.unwrap();
				let mut vals = vec![0.0f64; sym.row_idx().len()];
				let mut mem = MemBuffer::new(
					sparse_sparse_matmul_numeric_scratch::<usize, f64>(
						sym.as_ref(),
						par.shape(),
					),
				);
				let (allocs, parallel) = counted(|| {
					sparse_sparse_matmul_numeric(
						SparseColMatMut::new(sym.as_ref(), &mut vals),
						colmat::Accum::Replace,
						a.as_ref(),
						a.as_ref(),
						1.0,
						&info,
						par.reborrow(),
						MemStack::new(&mut mem),
					);
				});
				assert!(
					parallel > 0,
					"sparse_sparse_matmul_numeric, width {width}: no parallel region"
				);
				assert_eq!(
					allocs, 0,
					"sparse_sparse_matmul_numeric, width {width}"
				);

				// Small product on a wide team (`m = 100_000`): the allocating wrapper must
				// request an `m x 1` workspace (`~800 KiB`), not `m x width` (`~3.2-56 MiB`).
				let m_big = 100_000usize;
				let a_small = SparseColMat::<usize, f64>::try_new_from_triplets(
					m_big,
					2,
					&[Triplet::new(0, 0, 1.0), Triplet::new(m_big - 1, 1, 2.0)],
				)
				.unwrap();
				let b_small = SparseColMat::<usize, f64>::try_new_from_triplets(
					2,
					2,
					&[Triplet::new(0, 0, 3.0), Triplet::new(1, 1, 4.0)],
				)
				.unwrap();
				let (_, largest, parallel) = counted_bytes(|| {
					let _ = sparse_sparse_matmul(
						a_small.as_ref(),
						b_small.as_ref(),
						1.0,
						par.reborrow(),
					)
					.unwrap();
				});
				assert_eq!(
					parallel, 0,
					"tiny sparse_sparse_matmul dispatched in parallel at width {width}"
				);
				assert!(
					largest < 2 * m_big * core::mem::size_of::<f64>(),
					"tiny sparse_sparse_matmul at width {width} allocated {largest} bytes (expected ~1 column of {m_big} f64)"
				);
			}

			// Lower-triangular product cut into equal-area column ranges: allocation-free across
			// architectures (x86 kernel path for native dtypes on x86_64, generic flat split
			// elsewhere and for `fx128` on every target).
			{
				use colmat::linalg::matmul::triangular::{
					BlockStructure, matmul as tri_matmul,
				};
				let (n, k) = (257usize, 128usize);
				let a = sample(n, k, 34);
				let b = sample(k, n, 35);
				let mut c = sample(n, n, 36);
				for block in [
					BlockStructure::TriangularLower,
					BlockStructure::StrictTriangularLower,
				] {
					let (allocs, _, parallel, st) = counted_stats(|| {
						tri_matmul(
							c.as_mut(),
							block,
							colmat::Accum::Add,
							a.as_ref(),
							BlockStructure::Rectangular,
							b.as_ref(),
							BlockStructure::Rectangular,
							-1.0,
							par.reborrow(),
						);
					});
					assert!(
						parallel > 0 && st.gemm_lower_by_area > 0,
						"tri_matmul {block:?}, width {width}: did not dispatch lower_by_area: {st:?}"
					);
					assert_eq!(
						allocs, 0,
						"tri_matmul {block:?}, width {width}"
					);
				}
				let (fn_, fk) = (192usize, 64usize);
				let fa = Mat::<colmat::fx128>::from_fn(fn_, fk, |i, j| {
					colmat::fx128::from_f64(a[(i, j)])
				});
				let fb = Mat::<colmat::fx128>::from_fn(fk, fn_, |i, j| {
					colmat::fx128::from_f64(b[(i, j)])
				});
				let mut fc = Mat::<colmat::fx128>::from_fn(fn_, fn_, |i, j| {
					colmat::fx128::from_f64(c[(i, j)])
				});
				let (allocs, _, parallel, st) = counted_stats(|| {
					tri_matmul(
						fc.as_mut(),
						BlockStructure::TriangularLower,
						colmat::Accum::Add,
						fa.as_ref(),
						BlockStructure::Rectangular,
						fb.as_ref(),
						BlockStructure::Rectangular,
						colmat::fx128::from_f64(-1.0),
						par.reborrow(),
					);
				});
				assert!(
					parallel > 0 && st.gemm_lower_by_area > 0,
					"tri_matmul fx128, width {width}: did not dispatch lower_by_area: {st:?}"
				);
				assert_eq!(allocs, 0, "tri_matmul fx128, width {width}");
			}

			// `join_sized`, the LU swap stage's split, with closures that capture
			let mut left = [0usize; 4];
			let mut right = [0usize; 4];
			let (allocs, parallel) = counted(|| {
				colmat::utils::thread::join_sized(
					par.reborrow(),
					width / 2,
					|_| left.iter_mut().for_each(|x| *x += 1),
					|_| right.iter_mut().for_each(|x| *x += 2),
				);
			});
			assert!(parallel > 0, "join_sized, width {width}: no split");
			assert_eq!(allocs, 0, "join_sized, width {width}");
		});
	}
}

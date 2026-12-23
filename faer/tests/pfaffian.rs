//! Independent definitions and congruences, not fixtures ported from PfaPack.
use colmat::dyn_stack::{MemBuffer, MemStack, StackReq};
use colmat::linalg::pfaffian::{
	PfaffianError, pfaffian, pfaffian_inverse, pfaffian_inverse_scratch,
	pfaffian_scratch,
};
use colmat::{Mat, MatMut, MatRef, Par, c32, c64};
use colmat_traits::ComplexField;
use colmat_traits::ext::*;
use colmat_traits::math_utils::{eps, from_f64, one, zero};

fn compute<T: ComplexField>(
	a: MatRef<'_, T>,
	par: Par<'_>,
) -> Result<T, PfaffianError> {
	let mut memory = MemBuffer::new(pfaffian_scratch::<T>(a.nrows()));
	pfaffian(a, par, MemStack::new(&mut memory))
}

fn sample(i: usize, j: usize, seed: u64) -> f64 {
	let mut x = (i as u64 * 1_000_003 + j as u64)
		.wrapping_add(seed.wrapping_mul(0x9E3779B97F4A7C15));
	x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
	x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
	x ^= x >> 31;
	((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.25
}

fn random_skew<T: ComplexField>(
	n: usize,
	seed: u64,
	entry: impl Fn(f64, f64) -> T,
) -> Mat<T> {
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			return zero();
		}
		let (p, q) = (i.max(j), i.min(j));
		let x = entry(sample(p, q, seed), sample(p, q, seed + 71));
		if i > j { x } else { -x }
	})
}

fn close<T: ComplexField>(got: T, want: T, tolerance: f64) {
	assert!(
		got.is_finite() && want.is_finite(),
		"nonfinite oracle comparison"
	);
	let error = (&got - &want).abs();
	let bound = from_f64::<T::Real>(tolerance) * (got.abs() + want.abs());
	assert!(
		error <= bound,
		"got={got:?}, want={want:?}, error={error:?}, bound={bound:?}"
	);
}

#[test]
#[should_panic(expected = "nonfinite oracle comparison")]
fn oracle_comparison_rejects_infinity() {
	close(f64::INFINITY, 1.0, 2e-11);
}

// Expansion along the first row: the combinatorial definition, with no
// elimination.
fn recursive<T: ComplexField>(a: MatRef<'_, T>, remaining: &[usize]) -> T {
	if remaining.is_empty() {
		return one();
	}
	let mut value = zero::<T>();
	for j in 1..remaining.len() {
		let rest: Vec<_> = remaining
			.iter()
			.enumerate()
			.filter_map(|(k, &i)| (k != 0 && k != j).then_some(i))
			.collect();
		let term = &a[(remaining[0], remaining[j])] * recursive(a, &rest);
		value = if j % 2 == 1 {
			value + term
		} else {
			value - term
		};
	}
	value
}

fn oracle_cases<T: ComplexField>(
	entry: impl Copy + Fn(f64, f64) -> T,
	tolerance: f64,
) {
	for n in [0, 2, 4, 6, 8] {
		for seed in [1, 17, 171, 981] {
			let a = random_skew(n, seed, entry);
			let got = compute(a.as_ref(), Par::Seq).unwrap();
			close(
				got,
				recursive(a.as_ref(), &(0..n).collect::<Vec<_>>()),
				tolerance,
			);
		}
	}
	for n in [2, 8, 16, 30, 32, 34] {
		let a = random_skew(n, 93, entry);
		let pf = compute(a.as_ref(), Par::Seq).unwrap();
		close(&pf * &pf, a.determinant(Par::Seq), tolerance * n as f64);
	}
}

#[test]
fn real_and_complex_definition_and_determinant() {
	oracle_cases(|r, _| r, 2e-11);
	oracle_cases(|r, _| r as f32, 2e-4);
	oracle_cases(c64::new, 2e-11);
	oracle_cases(|r, i| c32::new(r as f32, i as f32), 2e-4);
}

#[test]
fn shapes_singularity_and_negative_pfaffian() {
	let mut empty = MemBuffer::new(StackReq::EMPTY);
	for (m, n, error) in [
		(2, 4, PfaffianError::NonSquare),
		(3, 2, PfaffianError::NonSquare),
		(3, 3, PfaffianError::OddDimension),
	] {
		let a = Mat::<f64>::zeros(m, n);
		assert_eq!(
			pfaffian(a.as_ref(), Par::Seq, MemStack::new(&mut empty)),
			Err(error)
		);
	}
	assert_eq!(compute(Mat::<f64>::zeros(0, 0).as_ref(), Par::Seq), Ok(1.0));
	assert_eq!(
		compute(Mat::<f64>::zeros(8, 8).as_ref(), Par::Seq),
		Err(PfaffianError::ZeroPivot { index: 0 })
	);
	let a = colmat::mat![[0.0, -3.0], [3.0, 0.0]];
	assert_eq!(compute(a.as_ref(), Par::Seq), Ok(-3.0));
	let mut singular = Mat::<f64>::zeros(4, 4);
	singular[(1, 0)] = 2.0;
	assert_eq!(
		compute(singular.as_ref(), Par::Seq),
		Err(PfaffianError::ZeroPivot { index: 2 })
	);
}

#[test]
fn lower_triangle_strides_and_input_preservation() {
	let a = random_skew(34, 177, c64::new);
	let before = a.clone();
	let want = compute(a.as_ref(), Par::Seq).unwrap();
	// A transposed backing allocation gives row-major input with a negative row
	// stride.
	let mut backing =
		Mat::<c64>::from_fn(68, 68, |_, _| c64::new(f64::NAN, f64::NAN));
	let mut view = backing
		.as_mut()
		.transpose_mut()
		.reverse_rows_mut()
		.submatrix_mut(3, 7, 34, 34);
	for j in 0..34 {
		for i in j + 1..34 {
			view[(i, j)] = a[(i, j)];
		}
	}
	let got = compute(view.as_ref(), Par::Seq).unwrap();
	assert_eq!(got, want);
	for j in 0..34 {
		for i in 0..34 {
			assert_eq!(a[(i, j)], before[(i, j)]);
		}
	}
}

// Pf(L D L^T) = det(L) Pf(D) = product(d); the generator never calls
// elimination.
fn known_congruence(n: usize, complex: bool) -> (Mat<c64>, c64) {
	let l = Mat::<c64>::from_fn(n, n, |i, j| {
		if i == j {
			c64::new(1.0, 0.0)
		} else if i > j {
			c64::new(
				sample(i, j, 44),
				if complex { sample(i, j, 49) } else { 0.0 },
			)
		} else {
			c64::new(0.0, 0.0)
		}
	});
	let mut expected = c64::new(1.0, 0.0);
	let mut a = Mat::<c64>::zeros(n, n);
	for k in (0..n).step_by(2) {
		let d = if k % 4 == 0 { -1.0 } else { 2.0 };
		expected *= d;
		for j in 0..n {
			for i in 0..n {
				a[(i, j)] +=
					d * (l[(i, k)] * l[(j, k + 1)] - l[(i, k + 1)] * l[(j, k)]);
			}
		}
	}
	// Move the largest first-pair pivot far into the panel/trailing block.
	// This forces a nonadjacent swap after pending updates have accumulated.
	let mut perm: Vec<_> = (0..n).collect();
	perm.swap(3, n - 1);
	let a = Mat::from_fn(n, n, |i, j| a[(perm[i], perm[j])]);
	(a, -expected)
}

#[test]
fn known_pfaffian_across_panel_and_simd_tail_boundaries() {
	for n in [6, 30, 32, 34, 62, 64, 66, 128, 130] {
		for complex in [false, true] {
			let (a, expected) = known_congruence(n, complex);
			close(compute(a.as_ref(), Par::Seq).unwrap(), expected, 2e-11);
		}
	}
	// Many equal pivot magnitudes exercise tie-breaking as the tail length
	// changes.
	for n in [6, 10, 34, 66] {
		let a = Mat::<f64>::from_fn(n, n, |i, j| {
			if i < j {
				1.0
			} else if i > j {
				-1.0
			} else {
				0.0
			}
		});
		assert_eq!(compute(a.as_ref(), Par::Seq), Ok(1.0));
	}
}

#[test]
fn finite_range_and_nonfinite_failures() {
	for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
		let mut a = Mat::<f64>::zeros(4, 4);
		a[(3, 2)] = value;
		assert_eq!(
			compute(a.as_ref(), Par::Seq),
			Err(PfaffianError::NumericalFailure)
		);
	}
	let mut nonfinite = Mat::<c64>::zeros(4, 4);
	nonfinite[(3, 2)] = c64::new(0.0, f64::NAN);
	assert_eq!(
		compute(nonfinite.as_ref(), Par::Seq),
		Err(PfaffianError::NumericalFailure)
	);
	assert_eq!(
		compute(Mat::<c64>::zeros(4, 4).as_ref(), Par::Seq),
		Err(PfaffianError::ZeroPivot { index: 0 })
	);
	let mut overflow = Mat::<f64>::zeros(4, 4);
	for j in 0..4 {
		for i in j + 1..4 {
			overflow[(i, j)] = 1e308;
		}
	}
	overflow[(3, 1)] = -1e308;
	assert_eq!(
		compute(overflow.as_ref(), Par::Seq),
		Err(PfaffianError::NumericalFailure)
	);
	let tiny = f64::from_bits(1);
	let mut a = Mat::<f64>::zeros(2, 2);
	a[(1, 0)] = tiny;
	assert_eq!(compute(a.as_ref(), Par::Seq), Ok(-tiny));
	let mut a = Mat::<f64>::zeros(4, 4);
	for (first, second, expected) in [
		(1e-200, 1e200, Some(1.0)),
		(tiny, 1e308, Some(tiny * 1e308)),
		(1e-200, 1e-200, None),
		(1e200, 1e200, None),
	] {
		a[(1, 0)] = -first;
		a[(3, 2)] = -second;
		match expected {
			Some(value) => {
				close(compute(a.as_ref(), Par::Seq).unwrap(), value, 3e-16)
			},
			None => assert_eq!(
				compute(a.as_ref(), Par::Seq),
				Err(PfaffianError::NumericalFailure)
			),
		}
	}
}

#[test]
fn nonfinite_pivot_candidate_is_not_a_zero_pivot() {
	let mut a = Mat::<f64>::zeros(8, 8);
	for (i, j, value) in [
		(1, 0, 1.0),
		(3, 0, 1.0),
		(6, 0, 1.0),
		(3, 2, 1.0),
		(3, 1, -1e308),
		(6, 1, 1e308),
	] {
		a[(i, j)] = value;
	}
	assert_eq!(
		compute(a.as_ref(), Par::Seq),
		Err(PfaffianError::NumericalFailure)
	);
	#[cfg(feature = "threadteam")]
	for width in [3, 8] {
		colmat::team::with_team(width, |par| {
			assert_eq!(
				compute(a.as_ref(), par),
				Err(PfaffianError::NumericalFailure)
			);
		});
	}
}

#[test]
fn runtime_selected_lane() {
	struct Lane;
	impl pulp::WithSimd for Lane {
		type Output = (&'static str, usize, usize, bool);

		fn with_simd<S: pulp::Simd>(self, _: S) -> Self::Output {
			(
				core::any::type_name::<S>(),
				core::mem::size_of::<<f64 as ComplexField>::SimdVec<S>>() / 8,
				core::mem::size_of::<
					<colmat_traits::ComplexImpl<f64> as ComplexField>::SimdVec<
						S,
					>,
				>() / 16,
				S::IS_SCALAR,
			)
		}
	}
	let (lane, real, complex, scalar) = pulp::Arch::new().dispatch(Lane);
	eprintln!(
		"Pfaffian runtime lane: {lane}; f64 lanes={real}; c64 lanes={complex}"
	);
	assert_eq!(real, if scalar { complex } else { 2 * complex });
	#[cfg(target_arch = "x86_64")]
	{
		#[cfg(feature = "x86-v4")]
		let has_v4 = pulp::x86::V4::is_available();
		#[cfg(not(feature = "x86-v4"))]
		let has_v4 = false;

		if has_v4 {
			assert_eq!(
				(real, complex),
				(8, 4),
				"x86-v4 build with pulp V4 available should dispatch to V4, got {lane}"
			);
		} else if pulp::x86::V3::is_available() {
			assert_eq!(
				(real, complex),
				(4, 2),
				"CPU with pulp V3 available (without V4) should dispatch to V3, got {lane}"
			);
		} else {
			assert_eq!(
				(real, complex),
				(1, 1),
				"CPU without pulp V3/V4 should dispatch to scalar, got {lane}"
			);
		}
	}
}

#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
#[test]
fn trailing_update_dispatches_avx512_gemm_on_avx512_cpu() {
	use colmat::bench_internals::x86_gemm_dispatch_counts;
	if !std::arch::is_x86_feature_detected!("avx512f") {
		return;
	}
	let a_f64 = random_skew(64, 171, |r, _| r);
	let (x0, y0) = x86_gemm_dispatch_counts();
	let _ = compute(a_f64.as_ref(), Par::Seq).unwrap();
	let (x1, y1) = x86_gemm_dispatch_counts();
	assert!(
		x1 > x0 && y1 == y0,
		"expected AVX-512 GEMM dispatches for f64 Pfaffian: avx512={}, avx2={}",
		x1 - x0,
		y1 - y0
	);

	let a_c64 = random_skew(64, 171, c64::new);
	let (x0, y0) = x86_gemm_dispatch_counts();
	let _ = compute(a_c64.as_ref(), Par::Seq).unwrap();
	let (x1, y1) = x86_gemm_dispatch_counts();
	assert!(
		x1 > x0 && y1 == y0,
		"expected AVX-512 GEMM dispatches for c64 Pfaffian: avx512={}, avx2={}",
		x1 - x0,
		y1 - y0
	);
}

#[test]
#[should_panic]
fn insufficient_scratch_panics() {
	let a = Mat::<f64>::zeros(2, 2);
	let mut memory = MemBuffer::new(StackReq::EMPTY);
	let _ = pfaffian(a.as_ref(), Par::Seq, MemStack::new(&mut memory));
}

// `pfaffian_scratch` and `pfaffian_inverse_scratch` are tight, not merely
// sufficient, at the two sizes sampled here: the size each returns runs to
// completion, and a buffer strictly smaller than it panics — one byte smaller at
// n = 8, one alignment unit plus one byte smaller at n = 2. Nothing is claimed
// for other sizes. The unit is bytes, because a `MemBuffer`'s length is its
// layout size in bytes and dyn-stack checks `remaining_len / sizeof::<T>()` per
// allocation; the short requirement keeps the alignment, so the shortfall
// cannot be blamed on an alignment offset.
//
// `StackReq::and` rounds every sub-request up to the common alignment (64 bytes
// for `f64`, from `align_for`), so a buffer one byte short is only guaranteed to
// fail where that rounding leaves no slack. At n = 8 it leaves none: measured,
// one byte fewer than the declared size panics for both routines. At n = 2 it
// does: a 208-byte buffer runs `pfaffian` (256 declared) and a 448-byte one runs
// `pfaffian_inverse` (512 declared), so one alignment unit alone still fits and
// the shortfall has to exceed it by one byte.
#[test]
fn scratch_requirement_is_tight() {
	use std::panic::{AssertUnwindSafe, catch_unwind};
	fn tightness(
		name: &str,
		n: usize,
		required: StackReq,
		mut run: impl FnMut(StackReq),
	) {
		// One byte at n = 8 on purpose: it pins dyn-stack's alignment and
		// `size_bytes` accounting, an invariant a dependency bump can change.
		let shortfall = if n == 8 {
			1
		} else {
			required.align_bytes() + 1
		};
		let short = StackReq::new_aligned::<u8>(
			required.size_bytes() - shortfall,
			required.align_bytes(),
		);
		assert!(
			catch_unwind(AssertUnwindSafe(|| run(required))).is_ok(),
			"{name}, n={n}: the declared scratch must be sufficient"
		);
		assert!(
			catch_unwind(AssertUnwindSafe(|| run(short))).is_err(),
			"{name}, n={n}: {shortfall} bytes fewer must panic"
		);
	}
	for n in [2, 8] {
		let a = random_skew(n, 7, |r, _| r);
		tightness("pfaffian", n, pfaffian_scratch::<f64>(n), |req| {
			let mut memory = MemBuffer::new(req);
			let _ = pfaffian(a.as_ref(), Par::Seq, MemStack::new(&mut memory));
		});
		// The inverse reaches its scratch peak only after a successful
		// factorization, so this case needs a nonsingular matrix: a zero matrix
		// returns `ZeroPivot` before the second phase allocates.
		let mut out = Mat::<f64>::zeros(n, n);
		tightness(
			"pfaffian_inverse",
			n,
			pfaffian_inverse_scratch::<f64>(n),
			|req| {
				let mut memory = MemBuffer::new(req);
				let _ = pfaffian_inverse(
					a.as_ref(),
					out.as_mut(),
					Par::Seq,
					MemStack::new(&mut memory),
				);
			},
		);
	}
}

#[test]
fn generic_extended_precision_real_and_complex() {
	use colmat_traits::{cx128, fx128};
	let a = random_skew(8, 128, |r, _| from_f64::<fx128>(r));
	close(
		compute(a.as_ref(), Par::Seq).unwrap(),
		recursive(a.as_ref(), &(0..8).collect::<Vec<_>>()),
		1e-28,
	);
	let a = random_skew(8, 128, |r, i| cx128::new(from_f64(r), from_f64(i)));
	close(
		compute(a.as_ref(), Par::Seq).unwrap(),
		recursive(a.as_ref(), &(0..8).collect::<Vec<_>>()),
		1e-28,
	);
}

#[cfg(feature = "threadteam")]
#[test]
fn team_validation_checks_nonleading_columns() {
	let (mut a, expected) = known_congruence(128, true);
	colmat::team::with_team(8, |mut par| {
		close(
			compute(a.as_ref(), par.reborrow()).unwrap(),
			expected,
			2e-11,
		);
		// The last worker's lower triangle must be validated even when the
		// first column would otherwise give an immediate zero pivot.
		a.fill(c64::new(0.0, 0.0));
		a[(127, 126)] = c64::new(0.0, f64::NAN);
		assert_eq!(
			compute(a.as_ref(), par),
			Err(PfaffianError::NumericalFailure)
		);
	});
}

#[cfg(feature = "threadteam")]
#[test]
fn team_agreement_and_actual_row_dispatch() {
	fn check<T: ComplexField>(a: Mat<T>) {
		use colmat::utils::team::stats;
		let want = compute(a.as_ref(), Par::Seq).unwrap();
		let scalar = core::any::type_name::<T>();
		for width in [1, 3, 8, 32] {
			colmat::team::with_team(width, |par| {
				stats::enable(true);
				let _ = stats::take();
				let got = compute(a.as_ref(), par).unwrap();
				let evidence = stats::take();
				stats::enable(false);
				// A relative tolerance, not the same bits: bitwise agreement across thread
				// counts is not promised (docs/reproducibility.md, tensor4all/faer#327). The
				// bound scales with the Pfaffian itself, so a wrong sign or a lost column
				// fails: these fixtures return |want| = 3.07e-21 (f32, f64) and 0.161087
				// (c32, c64), so a floor of 1 would make the bound 3.2569e20 (f32, f64) and
				// 6.2078 (c32, c64) times looser.
				let bound = eps::<T::Real>()
					* from_f64::<T::Real>(200.0 * a.nrows().max(1) as f64)
					* want.clone().abs();
				let diff = (got.clone() - want.clone()).abs();
				// Recorded, so "the difference is exactly zero" is a measurement: run with
				// `-- --nocapture`. Not asserted, because the contract is the bound below.
				eprintln!("{scalar} width={width} diff={diff:?} want={want:?}");
				assert!(
					diff <= bound,
					"width={width}: {got:?} against {want:?}, bound {bound:?}"
				);
				if width > 1 {
					assert!(
						evidence.run.iter().skip(2).sum::<usize>() > 0,
						"no team column updates: {evidence:?}"
					);
				}
			});
		}
	}
	check(random_skew(258, 37, |r, _| r));
	check(random_skew(258, 37, |r, _| r as f32));
	check(random_skew(258, 37, c64::new));
	check(random_skew(258, 37, |r, i| c32::new(r as f32, i as f32)));
}

fn compute_inverse<T: ComplexField>(
	a: MatRef<'_, T>,
	out: MatMut<'_, T>,
	par: Par<'_>,
) -> Result<T, PfaffianError> {
	let mut memory = MemBuffer::new(pfaffian_inverse_scratch::<T>(a.nrows()));
	pfaffian_inverse(a, out, par, MemStack::new(&mut memory))
}

/// Deterministic, well-conditioned skew-symmetric matrix with strengthened 2x2
/// diagonal blocks (matching the fixture in tensor4all/colmat-rs#389).
fn deterministic_skew<T: ComplexField>(
	n: usize,
	entry: impl Fn(f64, f64) -> T,
) -> Mat<T> {
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			return zero();
		}
		let (lo, hi) = if i < j { (i, j) } else { (j, i) };
		let re = if lo.is_multiple_of(2) && hi == lo + 1 {
			8.0
		} else {
			((lo * 17 + hi * 31) % 23) as f64 / 23.0 - 0.5
		};
		let im = if lo.is_multiple_of(2) && hi == lo + 1 {
			1.5
		} else {
			((lo * 13 + hi * 29) % 19) as f64 / 19.0 - 0.5
		};
		let v = entry(re, im);
		if i < j { v } else { -v }
	})
}

fn max_residual<T: ComplexField>(
	a: MatRef<'_, T>,
	x: MatRef<'_, T>,
) -> T::Real {
	let n = a.nrows();
	let prod = a * x;
	let mut max_err = zero::<T::Real>();
	for j in 0..n {
		for i in 0..n {
			let target = if i == j { one::<T>() } else { zero::<T>() };
			let err = (&prod[(i, j)] - &target).abs();
			if err > max_err {
				max_err = err;
			}
		}
	}
	max_err
}

fn check_skew_inverse<T: ComplexField>(
	a: MatRef<'_, T>,
	x: MatRef<'_, T>,
	factor: f64,
) {
	let n = a.nrows();
	for j in 0..n {
		assert_eq!(x[(j, j)], zero::<T>(), "nonzero inverse diagonal at {j}");
		for i in j + 1..n {
			assert!(x[(i, j)].is_finite(), "nonfinite inverse entry ({i},{j})");
			assert_eq!(
				x[(i, j)],
				-&x[(j, i)],
				"inverse not skew-symmetric at ({i},{j})"
			);
		}
	}
	let norm_a = a.norm_max();
	let norm_x = x.norm_max();
	let bound = eps::<T::Real>()
		* from_f64::<T::Real>(factor * n.max(1) as f64)
		* (&norm_a * &norm_x + one::<T::Real>());
	let r_ax = max_residual(a, x);
	let r_xa = max_residual(x, a);
	assert!(
		r_ax <= bound,
		"n={n}: max |A X - I| = {r_ax:?} > bound {bound:?}"
	);
	assert!(
		r_xa <= bound,
		"n={n}: max |X A - I| = {r_xa:?} > bound {bound:?}"
	);
}

fn inverse_deterministic_cases<T: ComplexField>(
	sizes: &[usize],
	entry: impl Copy + Fn(f64, f64) -> T,
	factor: f64,
) {
	for &n in sizes {
		for a in [
			deterministic_skew(n, entry),
			random_skew(n, 389 + n as u64, entry),
		] {
			let before = a.clone();
			let pf_ref = compute(a.as_ref(), Par::Seq).unwrap();
			let mut inv = Mat::<T>::zeros(n, n);
			let pf_inv =
				compute_inverse(a.as_ref(), inv.as_mut(), Par::Seq).unwrap();
			assert_eq!(pf_inv, pf_ref, "n={n}: Pfaffian mismatch");
			check_skew_inverse(a.as_ref(), inv.as_ref(), factor);
			for j in 0..n {
				for i in 0..n {
					assert_eq!(a[(i, j)], before[(i, j)]);
				}
			}
		}
	}
}

#[test]
fn pfaffian_inverse_matches_pfaffian_and_inverts_deterministic_skew_matrices() {
	// `n = 64` hits `work_rows != n` for `c64`; `n = 128` also hits it for
	// `f64` (`f32`/`c32` stop at 64 because `8^64` overflows `f32::MAX`).
	const F64_SIZES: &[usize] = &[0, 2, 4, 8, 16, 26, 32, 64, 128];
	const F32_SIZES: &[usize] = &[0, 2, 4, 8, 16, 26, 32, 64];
	inverse_deterministic_cases(F64_SIZES, |r, _| r, 64.0);
	inverse_deterministic_cases(F32_SIZES, |r, _| r as f32, 64.0);
	inverse_deterministic_cases(F64_SIZES, c64::new, 64.0);
	inverse_deterministic_cases(
		F32_SIZES,
		|r, i| c32::new(r as f32, i as f32),
		64.0,
	);
}

#[test]
fn pfaffian_inverse_shapes_singularity_and_empty() {
	assert_eq!(pfaffian_inverse_scratch::<f64>(0), StackReq::EMPTY);
	assert_eq!(pfaffian_inverse_scratch::<f64>(3), StackReq::EMPTY);
	assert_ne!(pfaffian_scratch::<f64>(3), StackReq::EMPTY);
	let mut empty = MemBuffer::new(StackReq::EMPTY);
	for (m, n, error) in [
		(2, 4, PfaffianError::NonSquare),
		(3, 2, PfaffianError::NonSquare),
		(3, 3, PfaffianError::OddDimension),
	] {
		let a = Mat::<f64>::zeros(m, n);
		let mut out = Mat::<f64>::zeros(m, m);
		assert_eq!(
			pfaffian_inverse(
				a.as_ref(),
				out.as_mut(),
				Par::Seq,
				MemStack::new(&mut empty),
			),
			Err(error)
		);
	}
	let a0 = Mat::<f64>::zeros(0, 0);
	let mut out0 = Mat::<f64>::zeros(0, 0);
	assert_eq!(
		pfaffian_inverse(
			a0.as_ref(),
			out0.as_mut(),
			Par::Seq,
			MemStack::new(&mut empty),
		),
		Ok(1.0)
	);
	let mut out8 = Mat::<f64>::zeros(8, 8);
	assert_eq!(
		compute_inverse(
			Mat::<f64>::zeros(8, 8).as_ref(),
			out8.as_mut(),
			Par::Seq,
		),
		Err(PfaffianError::ZeroPivot { index: 0 })
	);
	let mut singular = Mat::<f64>::zeros(4, 4);
	singular[(1, 0)] = 2.0;
	let mut out4 = Mat::<f64>::zeros(4, 4);
	assert_eq!(
		compute_inverse(singular.as_ref(), out4.as_mut(), Par::Seq),
		Err(PfaffianError::ZeroPivot { index: 2 })
	);
}

#[test]
#[should_panic]
fn pfaffian_inverse_insufficient_scratch_panics() {
	let a = colmat::mat![[0.0, 2.0], [-2.0, 0.0]];
	let mut out = Mat::<f64>::zeros(2, 2);
	let mut memory = MemBuffer::new(StackReq::EMPTY);
	let _ = pfaffian_inverse(
		a.as_ref(),
		out.as_mut(),
		Par::Seq,
		MemStack::new(&mut memory),
	);
}

#[test]
#[should_panic]
fn pfaffian_inverse_mismatched_output_panics() {
	let a = colmat::mat![[0.0, 2.0], [-2.0, 0.0]];
	let mut out = Mat::<f64>::zeros(4, 4);
	let mut memory = MemBuffer::new(pfaffian_inverse_scratch::<f64>(2));
	let _ = pfaffian_inverse(
		a.as_ref(),
		out.as_mut(),
		Par::Seq,
		MemStack::new(&mut memory),
	);
}

#[test]
fn pfaffian_inverse_lower_triangle_strides_and_buffer_reuse() {
	let n = 34;
	let a = deterministic_skew(n, c64::new);
	let before = a.clone();
	let mut want_inv = Mat::<c64>::zeros(n, n);
	let want_pf =
		compute_inverse(a.as_ref(), want_inv.as_mut(), Par::Seq).unwrap();
	// Row-major, negative-row-stride input with NaN in diagonal and upper
	// triangle, paired with a strided, pre-dirtied output buffer.
	let mut a_backing =
		Mat::<c64>::from_fn(70, 70, |_, _| c64::new(f64::NAN, f64::NAN));
	let mut a_view = a_backing
		.as_mut()
		.transpose_mut()
		.reverse_rows_mut()
		.submatrix_mut(3, 7, n, n);
	for j in 0..n {
		for i in j + 1..n {
			a_view[(i, j)] = a[(i, j)];
		}
	}
	let mut out_backing =
		Mat::<c64>::from_fn(70, 70, |_, _| c64::new(f64::NAN, f64::INFINITY));
	let mut out_view = out_backing
		.as_mut()
		.transpose_mut()
		.reverse_rows_mut()
		.submatrix_mut(5, 2, n, n);
	let got_pf =
		compute_inverse(a_view.as_ref(), out_view.as_mut(), Par::Seq).unwrap();
	assert_eq!(got_pf, want_pf);
	for j in 0..n {
		for i in 0..n {
			assert_eq!(out_view[(i, j)], want_inv[(i, j)]);
			assert_eq!(a[(i, j)], before[(i, j)]);
		}
	}
}

#[test]
fn pfaffian_inverse_nonfinite_inverse_and_numerical_failures() {
	// Nonfinite lower-triangle input -> NumericalFailure.
	for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
		let mut a = Mat::<f64>::zeros(4, 4);
		a[(3, 2)] = value;
		let mut out = Mat::<f64>::zeros(4, 4);
		assert_eq!(
			compute_inverse(a.as_ref(), out.as_mut(), Par::Seq),
			Err(PfaffianError::NumericalFailure)
		);
	}
	// Pfaffian product underflow/overflow -> NumericalFailure.
	for (first, second) in [(1e-200, 1e-200), (1e200, 1e200)] {
		let mut a = Mat::<f64>::zeros(4, 4);
		a[(1, 0)] = -first;
		a[(3, 2)] = -second;
		let mut out = Mat::<f64>::zeros(4, 4);
		assert_eq!(
			compute_inverse(a.as_ref(), out.as_mut(), Par::Seq),
			Err(PfaffianError::NumericalFailure)
		);
	}
	// 1. Subnormal 2x2 real: Pfaffian is finite & nonzero, 1/d overflows -> NonFiniteInverse.
	let tiny = f64::from_bits(1);
	let mut a2 = Mat::<f64>::zeros(2, 2);
	a2[(1, 0)] = tiny;
	assert_eq!(compute(a2.as_ref(), Par::Seq), Ok(-tiny));
	let mut out2 = Mat::<f64>::zeros(2, 2);
	assert_eq!(
		compute_inverse(a2.as_ref(), out2.as_mut(), Par::Seq),
		Err(PfaffianError::NonFiniteInverse)
	);
	// 2. 4x4 real with finite Pf = 1e-2, but one subnormal pivot whose reciprocal overflows.
	let mut a4 = Mat::<f64>::zeros(4, 4);
	a4[(1, 0)] = -1e-310;
	a4[(3, 2)] = -1e308;
	assert!(compute(a4.as_ref(), Par::Seq).unwrap().is_finite());
	let mut out4 = Mat::<f64>::zeros(4, 4);
	assert_eq!(
		compute_inverse(a4.as_ref(), out4.as_mut(), Par::Seq),
		Err(PfaffianError::NonFiniteInverse)
	);
	// 3. Complex 2x2 with subnormal pivot whose reciprocal overflows -> NonFiniteInverse.
	for z in [c64::new(tiny, 0.0), c64::new(1e-310, 1e-310)] {
		let mut c2 = Mat::<c64>::zeros(2, 2);
		c2[(1, 0)] = z;
		assert!(compute(c2.as_ref(), Par::Seq).unwrap().is_finite());
		let mut cout2 = Mat::<c64>::zeros(2, 2);
		assert_eq!(
			compute_inverse(c2.as_ref(), cout2.as_mut(), Par::Seq),
			Err(PfaffianError::NonFiniteInverse)
		);
	}
	// 4. Factor overflow: finite pivots d0=1e-180, d1=1e180 (Pf = 1.0), but L[2,0] = -1e180/1e-180 overflows.
	let mut factor_ovf = Mat::<f64>::zeros(4, 4);
	factor_ovf[(1, 0)] = 1e-180;
	factor_ovf[(2, 1)] = 1e180;
	factor_ovf[(3, 2)] = 1e180;
	assert!(compute(factor_ovf.as_ref(), Par::Seq).unwrap().is_finite());
	assert_eq!(
		compute_inverse(factor_ovf.as_ref(), out4.as_mut(), Par::Seq),
		Err(PfaffianError::NonFiniteInverse)
	);
	// 5. Weighted overflow: finite L and finite 1/d, but W = D^-1 L^-1 overflows.
	// d0 = 1e20, d1 = 1e-200 (Pf = 1e-180, 1/d1 = 1e200), L[2,0] = 1e200
	// (A[2,1] = -1e220): W[3,0] = -L^-1[2,0] / d1 = 1e200 * 1e200 = +inf.
	let mut w_ovf = Mat::<f64>::zeros(4, 4);
	w_ovf[(1, 0)] = 1e20;
	w_ovf[(2, 1)] = -1e220;
	w_ovf[(3, 2)] = 1e-200;
	assert!(compute(w_ovf.as_ref(), Par::Seq).unwrap().is_finite());
	assert_eq!(
		compute_inverse(w_ovf.as_ref(), out4.as_mut(), Par::Seq),
		Err(PfaffianError::NonFiniteInverse)
	);
	// 6. Final product overflow: finite L^-1 and W, but (L^-T W)[2,0] overflows.
	// d0 = 1e100, d1 = 1e100, d2 = 1e-200 (Pf = 1.0, 1/d2 = 1e200),
	// L[4,0] = 1e80 (A[4,1] = -1e180), L[5,2] = 1e80 (A[5,3] = -1e180):
	// L^-1[4,0] = -1e80, L^-1[5,2] = -1e80, W[5,0] = 1e80 * 1e200 = 1e280 (finite),
	// (L^-T W)[2,0] = L^-1[5,2] * W[5,0] = (-1e80) * 1e280 = -inf.
	let mut prod_ovf = Mat::<f64>::zeros(6, 6);
	prod_ovf[(1, 0)] = 1e100;
	prod_ovf[(4, 1)] = -1e180;
	prod_ovf[(3, 2)] = 1e100;
	prod_ovf[(5, 3)] = -1e180;
	prod_ovf[(5, 4)] = 1e-200;
	let mut out6 = Mat::<f64>::zeros(6, 6);
	assert!(compute(prod_ovf.as_ref(), Par::Seq).unwrap().is_finite());
	assert_eq!(
		compute_inverse(prod_ovf.as_ref(), out6.as_mut(), Par::Seq),
		Err(PfaffianError::NonFiniteInverse)
	);
}

#[test]
fn pfaffian_inverse_extended_precision_real_and_complex() {
	use colmat_traits::{cx128, fx128};
	let a = deterministic_skew(8, |r, _| from_f64::<fx128>(r));
	let pf_ref = compute(a.as_ref(), Par::Seq).unwrap();
	let mut inv = Mat::<fx128>::zeros(8, 8);
	let pf_inv = compute_inverse(a.as_ref(), inv.as_mut(), Par::Seq).unwrap();
	assert_eq!(pf_inv, pf_ref);
	check_skew_inverse(a.as_ref(), inv.as_ref(), 64.0);

	let a = deterministic_skew(8, |r, i| cx128::new(from_f64(r), from_f64(i)));
	let pf_ref = compute(a.as_ref(), Par::Seq).unwrap();
	let mut inv = Mat::<cx128>::zeros(8, 8);
	let pf_inv = compute_inverse(a.as_ref(), inv.as_mut(), Par::Seq).unwrap();
	assert_eq!(pf_inv, pf_ref);
	check_skew_inverse(a.as_ref(), inv.as_ref(), 64.0);
}

#[cfg(feature = "threadteam")]
#[test]
fn pfaffian_inverse_team_agreement() {
	fn check<T: ComplexField>(a: Mat<T>) {
		let n = a.nrows();
		let mut want_inv = Mat::<T>::zeros(n, n);
		let want_pf =
			compute_inverse(a.as_ref(), want_inv.as_mut(), Par::Seq).unwrap();
		check_skew_inverse(a.as_ref(), want_inv.as_ref(), 64.0);
		for width in [1, 3, 8] {
			colmat::team::with_team(width, |par| {
				let mut got_inv = Mat::<T>::zeros(n, n);
				let got_pf =
					compute_inverse(a.as_ref(), got_inv.as_mut(), par).unwrap();
				let bound = eps::<T::Real>()
					* from_f64::<T::Real>(200.0 * n as f64)
					* want_pf.clone().abs();
				assert!(
					(&got_pf - &want_pf).abs() <= bound,
					"width={width}: {got_pf:?} vs {want_pf:?}"
				);
				check_skew_inverse(a.as_ref(), got_inv.as_ref(), 64.0);
			});
		}
	}
	check(deterministic_skew(66, |r, _| r));
	check(deterministic_skew(66, |r, _| r as f32));
	check(deterministic_skew(66, c64::new));
	check(deterministic_skew(66, |r, i| c32::new(r as f32, i as f32)));
}

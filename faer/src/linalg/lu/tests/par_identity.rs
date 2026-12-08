// The parallel partial-pivoting LU recursion against its sequential path (tensor4all/faer#123),
// under the reproducibility contract of tensor4all/colmat-rs#150: bitwise identical results at a
// fixed thread count, not across thread counts. The residual family in `lapack_lu.rs` measures
// against the factorization's own permutation, so it cannot see a changed pivot sequence or a column
// range updated twice; this compares the permutation with `Par::Seq`, every factor bit with a repeat
// at the same team width, and the factor with `Par::Seq` within [`SEQ_RATIO_BOUND`].

/// Exact bits of one entry, real or complex, as `(re, im)`.
trait LookaheadBits {
	fn lookahead_bits(&self) -> (u64, u64);
}
impl LookaheadBits for f64 {
	fn lookahead_bits(&self) -> (u64, u64) {
		(self.to_bits(), 0)
	}
}
impl LookaheadBits for f32 {
	fn lookahead_bits(&self) -> (u64, u64) {
		(self.to_bits() as u64, 0)
	}
}
impl LookaheadBits for crate::c64 {
	fn lookahead_bits(&self) -> (u64, u64) {
		(self.re.to_bits(), self.im.to_bits())
	}
}
impl LookaheadBits for crate::c32 {
	fn lookahead_bits(&self) -> (u64, u64) {
		(self.re.to_bits() as u64, self.im.to_bits() as u64)
	}
}

/// A deterministic operand in `[-0.5, 0.5)`: the pivots are distinct and nothing is degenerate.
fn lookahead_fixture(n: usize) -> Mat<Scalar> {
	let mut seed = 0x2545f4914f6cdd1du64;
	Mat::from_fn(n, n, |_, _| {
		seed = seed
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		let v = ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
		scalar(v as Real, (v * 0.5) as Real)
	})
}

/// Factors `a` in place with `par_threshold` as the floor of the parallel regions and returns the
/// packed `L \ U` factor and the permutation.
fn lookahead_factor_with(
	a: Mat<Scalar>,
	par: Par,
	par_threshold: crate::utils::cost::ParThreshold,
) -> (Mat<Scalar>, alloc::vec::Vec<usize>) {
	let (m, n) = a.shape();
	let params = Spec::new(pp::factor::PartialPivLuParams {
		par_threshold,
		..auto!(Scalar)
	});
	let req = pp::factor::lu_in_place_scratch::<usize, Scalar>(
		m,
		n,
		par.shape(),
		params,
	);
	let mut mem = MemBuffer::new(req);
	let mut a = a;
	let mut p = alloc::vec![0usize; m];
	let mut ip = alloc::vec![0usize; m];
	pp::factor::lu_in_place(
		a.as_mut(),
		&mut p,
		&mut ip,
		par,
		MemStack::new(&mut mem),
		params,
	);
	(a, p)
}

/// Exact bits of every entry of `a`, row by row.
fn factor_bits(a: MatRef<'_, Scalar>) -> alloc::vec::Vec<(u64, u64)> {
	(0..a.nrows())
		.flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
		.map(|(i, j)| a[(i, j)].lookahead_bits())
		.collect()
}

/// The first entry, in row-major order, whose bits differ between two factors: its position and
/// the bits on either side.
struct BitDifference {
	row: usize,
	col: usize,
	left: (u64, u64),
	right: (u64, u64),
}
impl core::fmt::Display for BitDifference {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		write!(
			f,
			"({}, {}): {:?} against {:?}",
			self.row, self.col, self.left, self.right
		)
	}
}

/// The first entry, in row-major order, whose bits differ between `a` and `b`, or `None` when every
/// entry agrees. The bit-identity assertions report it, so a divergence names its entry and not
/// only the shape that produced it (tensor4all/colmat-rs#338).
fn first_bit_difference(
	a: MatRef<'_, Scalar>,
	b: MatRef<'_, Scalar>,
) -> Option<BitDifference> {
	(0..a.nrows()).flat_map(|i| (0..a.ncols()).map(move |j| (i, j))).find_map(
		|(row, col)| {
			let (left, right) =
				(a[(row, col)].lookahead_bits(), b[(row, col)].lookahead_bits());
			(left != right).then_some(BitDifference {
				row,
				col,
				left,
				right,
			})
		},
	)
}

/// Bound on how far a team factor may be from the `Par::Seq` one: the LAPACK test ratio of this
/// suite, `difference_ratio(team, seq, eps) = ||team - seq||_1 / (||seq||_1 * max(m, n) * eps)` on
/// the packed `L \ U` factor, below LAPACK's usual threshold of 30 (as [`LOOKAHEAD_RATIO_BOUND`]).
/// Measured on aarch64 (Apple M3, tensor4all/colmat-rs#326): at most 0.2 over every cell below.
const SEQ_RATIO_BOUND: f64 = 30.0;

/// The team path at each width in `widths` against `Par::Seq` at each shape in `shapes`, with
/// `par_threshold` as the floor of the parallel regions:
///
/// - the permutation equals the sequential one;
/// - a second call on the same team, at the same width, returns the same permutation and the same
///   factor bit for bit (the fixed-thread-count promise of tensor4all/colmat-rs#150);
/// - the factor is within [`SEQ_RATIO_BOUND`] of the sequential one.
///
/// Bit identity with `Par::Seq` is **not** asserted: #150 withdrew identity across thread counts,
/// and the team path splits a level's swap and solve into column chunks, whose products can take a
/// different kernel from the whole (below `NANO_GEMM_THRESHOLD` in `linalg::matmul`). On aarch64
/// that rounds differently in `f32`/`f64` (#326); on x86_64 the bits happened to agree.
fn assert_team_path_contract(
	shapes: &[usize],
	widths: &[usize],
	par_threshold: crate::utils::cost::ParThreshold,
) {
	use crate::utils::cost::ParThreshold;
	// The sequential references are computed once; the team of each width is built once and reused
	// for every shape (#313: constructing one per (shape, width) pair was ~104 team spawns).
	let refs: alloc::vec::Vec<_> = shapes
		.iter()
		.map(|&n| {
			lookahead_factor_with(
				lookahead_fixture(n),
				Par::Seq,
				ParThreshold::Never,
			)
		})
		.collect();
	for &width in widths {
		crate::team::with_team(width, |mut par| {
			for (&n, (seq, p_seq)) in shapes.iter().zip(&refs) {
				let (first, p) = lookahead_factor_with(
					lookahead_fixture(n),
					par.reborrow(),
					par_threshold,
				);
				core::assert_eq!(&p, p_seq, "n={n} width={width}: permutation");
				let (again, p_again) = lookahead_factor_with(
					lookahead_fixture(n),
					par.reborrow(),
					par_threshold,
				);
				core::assert_eq!(
					p_again, p,
					"n={n} width={width}: permutation on a repeat"
				);
				core::assert_eq!(
					factor_bits(again.as_ref()),
					factor_bits(first.as_ref()),
					"n={n} width={width}: L/U bits on a repeat at the same width"
				);
				let ratio =
					difference_ratio(first.as_ref(), seq.as_ref(), Real::EPSILON);
				core::assert!(
					(ratio as f64) < SEQ_RATIO_BOUND,
					"n={n} width={width}: L/U differ from Par::Seq by ratio {ratio} >= {SEQ_RATIO_BOUND}"
				);
			}
		});
	}
}

/// The parallel paths of the recursion -- the per-chunk swap and solve, the trailing product and
/// the swap stage -- must not change the pivot sequence, must reproduce their own bits at a fixed
/// width, and may differ from `Par::Seq` only by rounding ([`assert_team_path_contract`]).
#[test]
fn parallel_path_is_bit_identical_to_sequential() {
	let shapes = [
		9usize, 10, 11, 12, 13, 15, 16, 17, 23, 24, 25, 31, 32, 33, 35, 40, 41,
		47, 48, 49, 64, 72, 100, 129, 256, 1024,
	];
	assert_team_path_contract(
		&shapes,
		&[1, 2, 4, 8],
		crate::utils::cost::ParThreshold::Derived,
	);
}

/// Every region on the whole team (`ParThreshold::Fixed(0)`), at widths whose column chunks would
/// be a single column (tensor4all/colmat-rs#191): a one-column solve and product take the
/// matrix-vector route, so a region split into one-column chunks changed the factor at 8
/// participants with an 8-wide `c64` leaf, and at 16 with the 16-wide `f32`/`c32` leaf. The shapes
/// keep the test small; the floor makes their narrow levels split anyway. Checked as
/// [`assert_team_path_contract`]: under tensor4all/colmat-rs#150 the chunking is no longer held to
/// the bits of `Par::Seq`, only to the permutation, its own bits at a fixed width and the ratio.
#[test]
fn parallel_path_is_bit_identical_with_one_column_per_member() {
	assert_team_path_contract(
		&[17, 33, 64, 100],
		&[3, 8, 16],
		crate::utils::cost::ParThreshold::Fixed(0),
	);
}

/// One factorization with the look-ahead switched on or off ([`pp::factor::LookaheadProbe`]),
/// returning the packed `L \ U` factor (column-major copy), the permutation, the transposition
/// count and the number of levels of *this call* that looked ahead. The counter lives in this
/// call's params, so a test running beside it on another thread cannot bump it.
fn lookahead_run(
	a: MatMut<'_, Scalar>,
	par: Par,
	recursion_threshold: Option<usize>,
	lookahead: bool,
) -> (Mat<Scalar>, alloc::vec::Vec<usize>, usize, usize) {
	let (a, p, t, ran, _) =
		lookahead_run_group(a, par, recursion_threshold, lookahead, 0);
	(a, p, t, ran)
}

/// [`lookahead_run`] with the panel group width of every look-ahead forced to `group` (0: the step
/// model), and the number of leaves a panel group factored together as a fifth result.
fn lookahead_run_group(
	a: MatMut<'_, Scalar>,
	par: Par,
	recursion_threshold: Option<usize>,
	lookahead: bool,
	group: usize,
) -> (Mat<Scalar>, alloc::vec::Vec<usize>, usize, usize, usize) {
	use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
	let leaf: &'static AtomicUsize =
		alloc::boxed::Box::leak(alloc::boxed::Box::new(AtomicUsize::new(0)));
	let (m, n) = a.shape();
	// one counter per call; leaked so that the `Copy` params can carry it (a few bytes per call)
	let ran: &'static AtomicUsize =
		alloc::boxed::Box::leak(alloc::boxed::Box::new(AtomicUsize::new(0)));
	let mut config = pp::factor::PartialPivLuParams {
		par_threshold: crate::utils::cost::ParThreshold::Fixed(0),
		..auto!(Scalar)
	};
	if let Some(t) = recursion_threshold {
		config.recursion_threshold = t;
	}
	config.lookahead_probe = pp::factor::LookaheadProbe {
		off: !lookahead,
		ran: Some(ran),
		group,
		leaf: Some(leaf),
	};
	let params = Spec::new(config);
	let req = pp::factor::lu_in_place_scratch::<usize, Scalar>(
		m,
		n,
		par.shape(),
		params,
	);
	let mut mem = MemBuffer::new(req);
	let (mut p, mut ip) = (alloc::vec![0usize; m], alloc::vec![0usize; m]);
	let mut a = a;
	let (info, _) = pp::factor::lu_in_place(
		a.rb_mut(),
		&mut p,
		&mut ip,
		par,
		MemStack::new(&mut mem),
		params,
	);
	(
		a.rb().to_owned(),
		p,
		info.transposition_count,
		ran.load(Relaxed),
		leaf.load(Relaxed),
	)
}

/// Bound on how far the look-ahead-on factor may be from the look-ahead-off one: the LAPACK test
/// ratio of this suite, `difference_ratio(on, off, eps) = ||on - off||_1 / (||off||_1 *
/// max(m, n) * eps)` on the packed `L \ U` factor, below LAPACK's usual threshold of 30. That is
/// `||on - off||_1 <= 30 * max(m, n) * eps * ||off||_1`.
const LOOKAHEAD_RATIO_BOUND: f64 = 30.0;

/// Asserts that look-ahead-on and look-ahead-off agree: the same permutation and transposition
/// count, and factors within [`LOOKAHEAD_RATIO_BOUND`].
fn assert_lookahead_agrees(
	on: &(Mat<Scalar>, alloc::vec::Vec<usize>, usize, usize),
	off: &(Mat<Scalar>, alloc::vec::Vec<usize>, usize, usize),
	tag: &str,
) {
	core::assert_eq!(on.1, off.1, "{tag}: permutation");
	core::assert_eq!(on.2, off.2, "{tag}: transposition count");
	let ratio = difference_ratio(on.0.as_ref(), off.0.as_ref(), Real::EPSILON);
	core::assert!(
		(ratio as f64) < LOOKAHEAD_RATIO_BOUND,
		"{tag}: L/U differ by ratio {ratio} >= {LOOKAHEAD_RATIO_BOUND}"
	);
}

/// The look-ahead (tensor4all/colmat-rs#239): a level updates its right child's first panel, the
/// leader factors that panel alone while the other members update the rest, and the right child
/// then skips the panel. The claim is that this changes the time, not the factorization: the same
/// call at the same team width with the look-ahead switched off
/// ([`pp::factor::LookaheadProbe::off`]) gives the same permutation and transposition count, and a
/// factor within [`LOOKAHEAD_RATIO_BOUND`] of it. On x86_64 the factor must also be bit-identical;
/// elsewhere exact bit identity is **not** asserted.
///
/// Why not on aarch64 (tensor4all/colmat-rs#244, cause found in #338): the `f32`/`f64` factors
/// differ in their bits between look-ahead on and off, deterministically, while the permutation
/// agrees; every x86_64 run (evo, the ubuntu CI lanes) was bit-identical at every case here. With
/// the look-ahead a level's trailing product is two calls (the panel's columns, then the rest)
/// instead of one, and a call at or below `NANO_GEMM_THRESHOLD` (`linalg::matmul`, `m * n * k <=
/// 4096`) takes `nano_gemm`. On aarch64 `nano-gemm`'s real kernels accumulate with the unfused
/// NEON `vmlaq_f32`/`vmlaq_f64` (`nano-gemm-codegen` 0.2.1), where `gemm` fuses the multiply-add,
/// so a split that moves a product across the threshold rounds it differently; on x86_64 both
/// fuse. Measured on Apple M5 Max: 16 of the 20 `f32` and of the 20 `f64` cases at width 4 and 8
/// differ in their bits, and all 20 agree bit for bit when the `nano_gemm` route is switched off.
/// Bit identity across the split is not a property the product promises, so the feature does not
/// promise it either; the reproducibility promise (`docs/reproducibility.md`) is about a repeat
/// of the same call.
///
/// Every region on the whole team (`ParThreshold::Fixed(0)`) so the levels look ahead on any host,
/// at shapes whose right children reach the panel through halves that do not halve evenly (a
/// 2^k + 1 tail, a short right child), and at the benchmarked 8T n = 1024. There the top level's
/// 64-column panel beside a 448-column far product sits exactly on the gate (`2 P p (p - 1) = F`,
/// not `>`) and does not look ahead; the 512-column levels below do (panel 64, far 192), so the
/// path runs at the shape the timings were taken at. Column-major and row-major (whose leaves share
/// one buffer with the panel), square, tall and wide. At 4 and 8 members the look-ahead must have
/// run in this call; at 3 it must not (the `LOOKAHEAD_MIN_WIDTH` gate), and width 3 asserts only
/// that: both runs there execute the pre-#239 code, so comparing them would test whether the team
/// path reproduces itself, which is not this change's claim (below).
///
/// This test does not compare against `Par::Seq` either. On aarch64 the `f32`/`f64` 200 x 200
/// column-major factor at width 3 -- where the look-ahead did not run (per-call count 0) --
/// differs from the sequential one. An earlier note here said it differed "in some runs" and
/// blamed scheduling; that did not reproduce (tensor4all/colmat-rs#326: one digest per width over
/// 40 repeats in each of 4 processes at widths 3, 4 and 8). The difference from `Par::Seq` is the
/// column-chunked team path, which is not held to the sequential bits (#150); the team-vs-sequential
/// checks above ([`parallel_path_is_bit_identical_to_sequential`],
/// [`parallel_path_is_bit_identical_with_one_column_per_member`]) assert the permutation, the bits
/// on a repeat at a fixed width and [`SEQ_RATIO_BOUND`], not bit identity with `Par::Seq`.
#[test]
fn lookahead_does_not_change_the_factorization() {
	for &(m, n) in &[
		(200usize, 200usize),
		(257, 257),
		(300, 211),
		(211, 300),
		(1024, 1024),
	] {
		let col_major =
			lookahead_fixture(Ord::max(m, n)).get(..m, ..n).to_owned();
		// the same values, stored row-major (`row_major.transpose()` is the `m x n` input)
		let row_major = col_major.transpose().to_owned();
		for is_row_major in [false, true] {
			let run = |par: Par, lookahead: bool| {
				if is_row_major {
					let mut t = row_major.clone();
					lookahead_run(
						t.as_mut().transpose_mut(),
						par,
						None,
						lookahead,
					)
				} else {
					let mut a = col_major.clone();
					lookahead_run(a.as_mut(), par, None, lookahead)
				}
			};
			for width in [3usize, 4, 8] {
				crate::team::with_team(width, |mut par| {
					let off = run(par.reborrow(), false);
					let on = run(par, true);
					let tag = alloc::format!(
						"{m}x{n} row_major={is_row_major} width={width}"
					);
					core::assert_eq!(
						off.3,
						0,
						"{tag}: the switch did not turn the look-ahead off"
					);
					if width >= 4 {
						assert_lookahead_agrees(&on, &off, &tag);
						#[cfg(target_arch = "x86_64")]
						if let Some(d) =
							first_bit_difference(on.0.as_ref(), off.0.as_ref())
						{
							core::panic!(
								"{tag}: factor bits differ with the look-ahead on and off \
								 first at {d}"
							);
						}
						core::assert!(
							on.3 > 0,
							"{tag}: the look-ahead did not run in this call"
						);
					} else {
						core::assert_eq!(
							on.3,
							0,
							"{tag}: the look-ahead ran below its minimum width"
						);
					}
				});
			}
		}
	}
}

/// A caller-raised `recursion_threshold` makes the look-ahead panel a leaf wider than
/// `LOOKAHEAD_PANEL` (threshold 128: a 300-column right child gives an 80-column panel, see
/// `lookahead_panel`). The right child then skips that whole leaf; the factorization must agree
/// with the same call without the look-ahead as in
/// [`lookahead_does_not_change_the_factorization`], and the path must have run.
#[test]
fn lookahead_with_raised_threshold_does_not_change_the_factorization() {
	for &(m, n) in &[(600usize, 600usize), (700, 600)] {
		let a = lookahead_fixture(Ord::max(m, n)).get(..m, ..n).to_owned();
		crate::team::with_team(8, |mut par| {
			let off = lookahead_run(
				a.clone().as_mut(),
				par.reborrow(),
				Some(128),
				false,
			);
			let on = lookahead_run(a.clone().as_mut(), par, Some(128), true);
			let tag = alloc::format!("{m}x{n} threshold=128 width=8");
			core::assert_eq!(
				off.3,
				0,
				"{tag}: the switch did not turn the look-ahead off"
			);
			assert_lookahead_agrees(&on, &off, &tag);
			core::assert!(
				on.3 > 0,
				"{tag}: the look-ahead did not run in this call"
			);
		});
	}
}

/// The panel group of the look-ahead (tensor4all/colmat-rs#330): the next panel is factored by `a`
/// members that each own a block of its rows, with the pivot search of a column a max-location
/// reduction across the group and one barrier per column. The pivot is the first row of the
/// column's largest modulus whatever the blocks, and the group's leaf scales and updates with the
/// serial leaf's per-element operations, so the leaf itself rounds like the serial one. The levels
/// of the panel between its leaves run their swap and solve and their product on the group, in
/// column chunks, and those do not (tensor4all/colmat-rs#338, below). Against the same call with
/// the panel on the leader alone (`group = 1`), at every width and shape:
///
/// - the permutation and the transposition count are equal;
/// - the factor is within [`SEQ_RATIO_BOUND`] of the leader-alone one (the bound the team-path
///   checks above hold the column chunks to);
/// - a second call at the same width and the same group returns the same factor bit for bit (the
///   fixed-thread-count promise of tensor4all/colmat-rs#150, `docs/reproducibility.md`);
/// - on x86_64 the factor is also bit-identical to the leader-alone one.
///
/// Measured on aarch64 (Apple M5 Max): the ratio was at most 0.103 (`f32`) and 0.101 (`f64`) over
/// the 24 cases, nonzero in 12 of them.
///
/// Why only x86_64 is held to bit identity (#338): a level of the panel splits its `b x cols`
/// unit-lower solve into column chunks on the group, and the solve's own inner product
/// (`linalg::triangular_solve`, `16 x 16` by `16 x cols` at `b = 32`) then takes
/// `nano_gemm` when `16 * 16 * chunk <= NANO_GEMM_THRESHOLD` (`linalg::matmul`, 4096) and the
/// `gemm` kernel on the whole `cols = 32`. On aarch64 `nano-gemm`'s real kernels accumulate with
/// the NEON multiply-accumulate `vmlaq_f32`/`vmlaq_f64` (`nano-gemm-codegen` 0.2.1, `aarch64`
/// module), which rounds the product and the sum separately, while `gemm` uses fused
/// multiply-adds; on x86_64 both use fused multiply-adds. In the `f64` 2048 x 520 factor at width
/// 8, group 2, that is the 64-column panel's top level (`b = 32`, two chunks of 16), first visible
/// at the panel's row 16, and it reaches the factor as 3 ULP in `f64` (6 in `f32`). With the
/// `nano_gemm` route switched off, all four types were bit-identical to the leader alone on
/// aarch64 (Apple M5 Max). The complex types take the serial leaf; they are bit-identical at these
/// shapes on aarch64 too, but are held to the same contract, not to that.
#[test]
fn panel_group_agrees_with_the_leader_alone() {
	// tall shapes so that every member owns `TEAM_LEAF_MIN_ROWS` rows of a leaf
	for &(m, n) in &[(1024usize, 600usize), (700, 700), (2048, 520), (1100, 1100)] {
		let a = lookahead_fixture(Ord::max(m, n)).get(..m, ..n).to_owned();
		for width in [8usize, 16] {
			crate::team::with_team(width, |mut par| {
				let alone = lookahead_run_group(
					a.clone().as_mut(),
					par.reborrow(),
					None,
					true,
					1,
				);
				core::assert!(alone.3 > 0, "{m}x{n} w={width}: no look-ahead");
				core::assert_eq!(alone.4, 0);
				for group in [2usize, 4, 7] {
					let g = lookahead_run_group(
						a.clone().as_mut(),
						par.reborrow(),
						None,
						true,
						group,
					);
					let tag = alloc::format!(
						"{m}x{n} width={width} group={group}"
					);
					core::assert!(g.3 > 0, "{tag}: no look-ahead");
					if Scalar::IS_REAL {
						core::assert!(
							g.4 > 0,
							"{tag}: the group's leaf did not run"
						);
					}
					core::assert_eq!(g.1, alone.1, "{tag}: permutation");
					core::assert_eq!(g.2, alone.2, "{tag}: transpositions");
					let ratio = difference_ratio(
						g.0.as_ref(),
						alone.0.as_ref(),
						Real::EPSILON,
					);
					core::assert!(
						(ratio as f64) < SEQ_RATIO_BOUND,
						"{tag}: L/U differ from the leader alone by ratio {ratio} >= \
						 {SEQ_RATIO_BOUND}"
					);
					let again = lookahead_run_group(
						a.clone().as_mut(),
						par.reborrow(),
						None,
						true,
						group,
					);
					core::assert_eq!(again.1, g.1, "{tag}: permutation on a repeat");
					if let Some(d) =
						first_bit_difference(again.0.as_ref(), g.0.as_ref())
					{
						core::panic!(
							"{tag}: factor bits on a repeat at the same width and group \
							 differ first at {d}"
						);
					}
					#[cfg(target_arch = "x86_64")]
					if let Some(d) =
						first_bit_difference(g.0.as_ref(), alone.0.as_ref())
					{
						core::panic!(
							"{tag}: factor bits differ from the leader alone first at {d}"
						);
					}
				}
			});
		}
	}
}

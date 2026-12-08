// ?SYL01, ?GET35 and DGET32 adapted from LAPACK 3.12.0 TESTING/EIG
// (tensor4all/colmat-rs#325), distributed in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80, plus colmat's tiled extensions.
// Deterministic Rust fixtures replace xLATMR.
// Copyright (c) 1992-2023 The University of Tennessee and The University
// of Tennessee Research Foundation. All rights reserved.
// Copyright (c) 2000-2023 The University of California Berkeley.
// Copyright (c) 2006-2023 The University of Colorado Denver.
// SPDX-License-Identifier: BSD-3-Clause
// See COPYING.LAPACK.BSD.
//
// Tester loops (raw line numbers of the pinned sources):
// - DGET32 (dget32.f:156-410): `xLASY2`, every (n1, n2) in {1, 2}^2, both
//   transposes, both signs. The ratio is `get32_ratio` of the support file.
//   Real only (through `lasy2_adapter`).
// - DGET35/SGET35 (real) and ZGET35/CGET35 (complex): `xTRSYL` (`Unblocked`).
//   The complex records are the nine of zec.in/cec.in, in
//   `lapack_sylvester_fixtures.rs`; the real ones are built from `IDIM`/`IVAL`
//   there. The ratio is `residual_ratio`.
// - DSYL01 and its S/C/Z variants: `xTRSYL` and `xTRSYL3` (`Unblocked` and
//   `Blocked` with `block_size: 0`, i.e. the ILAENV tile size) on the same
//   input. Adaptations: the inputs are deterministic upper triangular fixtures
//   with the largest entry modulus scaled to one (as xLATMR with ANORM = 1),
//   not LAPACK's random sequence; the sequences restart for every (J, ISGN) in
//   LAPACK, so the fixtures here do not depend on J or ISGN either. LAPACK
//   counts `info != 0` (NINFO) without failing on it; so does this port (an
//   `eprintln!` diagnostic). SSYL01 (ssyl01.f:246-251) accumulates its first
//   residual into `C` instead of `CC`, so its second solve sees the residual as
//   right-hand side; the intent of the sibling testers is ported here (both
//   solves see the same `C`).
//
// The tiled extensions are colmat's own, not LAPACK's: no LAPACK tester reaches
// the paths they drive (SSYL01 never tiles, the SYL01 factors are strictly
// upper triangular so no 2x2 block meets a tile boundary, GET35 is too small to
// tile, and nothing but SYL01's consistency check looks near the `SCALE = 0`
// return). The ratio and its threshold are LAPACK's, unchanged.
include!("lapack_sylvester_support.rs");
include!("lapack_sylvester_fixtures.rs");

// ---- loop-bound counters
// ---------------------------------------------------------------------

/// DGET32: 8 = (LTRANL, LTRANR, ISGN) times the four (n1, n2) sections of
/// dget32.f
fn get32_planned() -> usize {
	8 * (3 * 3 * 3
		+ 8 * 3 * 3 * 3 * 3
		+ 8 * 3 * 3 * 3 * 3
		+ 8 * 3 * 8 * 3 * 3 * 3 * 3)
}
/// DGET35/SGET35: TRANA, TRANB, ISGN, IMA, IMLDA1, IMLDA2, IMLOFF, IMB, IMLDB1
fn get35_real_planned() -> usize {
	2 * 2 * 2 * 8 * 3 * 3 * 2 * 8 * 3
}
/// ZGET35/CGET35: the records, IMLA, IMLAD, IMLB, IMLC, TRANA, TRANB, ISGN
fn get35_cplx_planned() -> usize {
	GET35_RECORDS.len() * 3 * 3 * 3 * 3 * 2 * 2 * 2
}
/// `(m grid, n grid, VM(2))` of the matching SYL01 variant (S, D, C or Z)
fn syl01_grid() -> (Vec<usize>, Vec<usize>, Real) {
	let single = core::mem::size_of::<Real>() == 4;
	if <Scalar as ComplexField>::IS_REAL {
		if single {
			// ssyl01.f: MAXM = 101, MAXN = 138, VM(2) = 0.05
			(
				(32..=101).step_by(71).collect(),
				(51..=138).step_by(47).collect(),
				0.05,
			)
		} else {
			// dsyl01.f: MAXM = 245, MAXN = 192, VM(2) = 1e-6
			(
				(32..=245).step_by(71).collect(),
				(51..=192).step_by(47).collect(),
				1e-6,
			)
		}
	} else if single {
		// csyl01.f: MAXM = 101, MAXN = 138, VM(2) = 0.5
		(
			(32..=101).step_by(23).collect(),
			(51..=138).step_by(29).collect(),
			0.5,
		)
	} else {
		// zsyl01.f: MAXM = 185, MAXN = 192, VM(2) = 0.05
		(
			(32..=185).step_by(51).collect(),
			(51..=192).step_by(47).collect(),
			0.05,
		)
	}
}
/// the cases of SYL01: J, ISGN, M, N, TRANA, TRANB
fn syl01_cases_planned() -> usize {
	let (ms, ns, _) = syl01_grid();
	2 * 2 * ms.len() * ns.len() * 2 * 2
}
/// every case calls `xTRSYL` and `xTRSYL3`
fn syl01_planned() -> usize {
	2 * syl01_cases_planned()
}
fn lapack_sylvester_planned() -> usize {
	if <Scalar as ComplexField>::IS_REAL {
		get32_planned() + get35_real_planned() + syl01_planned()
	} else {
		get35_cplx_planned() + syl01_planned()
	}
}
/// the extension sizes of E2 and E3 (`block_size: 8`, so each exceeds one tile
/// and is not a multiple of it) and the opening rows of the real 2x2 blocks
/// that straddle the tile boundaries 8 and 16
const EXT_SIZES: [usize; 3] = [17, 24, 40];
const EXT_BLOCKS: [usize; 2] = [7, 15];
const EXT_TILE: usize = 8;
/// E2: every size pair, `op_a`, `op_b` and sign
fn e2_cases_planned() -> usize {
	EXT_SIZES.len() * EXT_SIZES.len() * 2 * 2 * 2
}
/// E3: E2 with the GET35-style scalings VM1 of A, B and C and VM2 of A's
/// diagonal
fn e3_cases_planned() -> usize {
	e2_cases_planned() * 3 * 3 * 3 * 3
}
/// L2: every case is solved twice (`Blocked` and `Unblocked`)
fn tiled_planned() -> usize {
	2 * (syl01_cases_planned() + e2_cases_planned() + e3_cases_planned())
}
/// the SYL01 cases that tile at the ILAENV block size: `xTRSYL3` falls back to
/// `xTRSYL` when either matrix has a single tile (dtrsyl3.f:304-306)
fn syl01_tiles(m: usize, n: usize) -> bool {
	let nb = tile_size(0, m, n);
	m > nb && n > nb
}
/// the cases of L3: the tiling SYL01 cases and E2
fn parallel_group_len() -> usize {
	let (ms, ns, _) = syl01_grid();
	let tiling = ms
		.iter()
		.map(|&m| ns.iter().filter(|&&n| syl01_tiles(m, n)).count())
		.sum::<usize>();
	2 * 2 * tiling * 2 * 2 + e2_cases_planned()
}
/// L3 runs the group `Par::Seq`, in teams of 2 and of 4, and in a team of 4
/// again
fn parallel_planned() -> usize {
	4 * parallel_group_len()
}

// ---- case generators
// -------------------------------------------------------------------------

/// one right-hand side of the kernel
struct SylCase {
	ctx: String,
	sign: SylvesterSign,
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	a: Mat<Scalar>,
	b: Mat<Scalar>,
	c: Mat<Scalar>,
}
/// how the SYL01 grid is filled
#[derive(Copy, Clone, PartialEq)]
enum Syl01Mode {
	/// LAPACK's: upper triangular factors with entries up to one, diagonal
	/// times VM(J)
	Lapack,
	/// colmat's extension E1: factors with separated spectra, so that solutions
	/// can be compared
	Separated,
}
/// an upper triangular matrix with entries of modulus up to one (xLATMR with
/// ANORM = 1)
fn syl01_triangular(n: usize, seed: u64) -> Mat<Scalar> {
	let t = Mat::from_fn(
		n,
		n,
		|i, j| {
			if i <= j { noise(seed, i, j) } else { z(0.0) }
		},
	);
	let top = max_entry(t.as_ref());
	scaled(t.as_ref(), 1.0 / top)
}
fn scale_diagonal(mut t: Mat<Scalar>, vm: Real) -> Mat<Scalar> {
	for i in 0..t.nrows() {
		t[(i, i)] *= z(vm);
	}
	t
}
/// the cases of SYL01 in LAPACK's loop order: J, ISGN, M, N, TRANA, TRANB
fn syl01_each(mode: Syl01Mode, mut f: impl FnMut(&SylCase)) {
	let (ms, ns, vm2) = syl01_grid();
	let complex = !<Scalar as ComplexField>::IS_REAL;
	for j in 0..2usize {
		let vm = if j == 0 { 1.0 } else { vm2 };
		for sign in SIGNS {
			for &m in &ms {
				let a = match mode {
					Syl01Mode::Lapack => {
						scale_diagonal(syl01_triangular(m, 1000 + m as u64), vm)
					},
					Syl01Mode::Separated => quasi_tri(
						m,
						1000 + m as u64 + 7 * j as u64,
						&[],
						false,
						1.0 / m as Real,
					),
				};
				for &n in &ns {
					let b = match mode {
						Syl01Mode::Lapack => {
							let b = syl01_triangular(n, 2000 + n as u64);
							if complex { scale_diagonal(b, vm) } else { b }
						},
						Syl01Mode::Separated => quasi_tri(
							n,
							2000 + n as u64 + 7 * j as u64,
							&[],
							sign == SylvesterSign::Minus,
							1.0 / n as Real,
						),
					};
					let c = match mode {
						Syl01Mode::Lapack => {
							let c = Mat::from_fn(m, n, |i, k| {
								noise(3000 + (1000 * m + n) as u64, i, k)
							});
							scaled(c.as_ref(), 1.0 / max_entry(c.as_ref()))
						},
						Syl01Mode::Separated => {
							rhs(m, n, 3000 + (1000 * m + n) as u64)
						},
					};
					for op_a in OPS {
						for op_b in OPS {
							f(&SylCase {
								ctx: format!(
									"syl01 J={j} {sign:?} {m}x{n} \
									 {op_a:?}/{op_b:?}"
								),
								sign,
								op_a,
								op_b,
								a: a.clone(),
								b: b.clone(),
								c: c.clone(),
							});
						}
					}
				}
			}
		}
	}
}
/// the GET35-style scalings of E3: VM1 = (sqrt(smlnum), 1, sqrt(bignum)) of A,
/// B and C, and VM2 = (1, 1 + 2 eps, 2) of A's diagonal (all four independent)
fn ext_scalings() -> ([Real; 3], [Real; 3]) {
	let smlnum = syl_smlnum();
	(
		[smlnum.sqrt(), 1.0, (1.0 / smlnum).sqrt()],
		[1.0, 1.0 + 2.0 * syl_eps(), 2.0],
	)
}
/// E2 (`scalings == false`) and E3 (`scalings == true`): quasi-triangular
/// (triangular for complex) factors with separated spectra, real 2x2 blocks at
/// rows (7, 8) and (15, 16)
fn ext_each(scalings: bool, mut f: impl FnMut(&SylCase)) {
	let (vm1, vm2) = ext_scalings();
	for &m in &EXT_SIZES {
		for &n in &EXT_SIZES {
			for op_a in OPS {
				for op_b in OPS {
					for sign in SIGNS {
						let a0 = quasi_tri(
							m,
							11 + m as u64,
							&EXT_BLOCKS,
							false,
							1.0 / m as Real,
						);
						let b0 = quasi_tri(
							n,
							31 + n as u64,
							&EXT_BLOCKS,
							sign == SylvesterSign::Minus,
							1.0 / n as Real,
						);
						let c0 = rhs(m, n, 53 + (100 * m + n) as u64);
						let label = if scalings { "e3" } else { "e2" };
						if !scalings {
							f(&SylCase {
								ctx: format!(
									"{label} {sign:?} {m}x{n} \
									 {op_a:?}/{op_b:?}"
								),
								sign,
								op_a,
								op_b,
								a: a0,
								b: b0,
								c: c0,
							});
							continue;
						}
						for (ia, &sa) in vm1.iter().enumerate() {
							for (ib, &sb) in vm1.iter().enumerate() {
								for (ic, &sc) in vm1.iter().enumerate() {
									for (iv, &sv) in vm2.iter().enumerate() {
										let a = scale_diagonal(
											scaled(a0.as_ref(), sa),
											sv,
										);
										f(&SylCase {
											ctx: format!(
												"{label} {sign:?} {m}x{n} \
												 {op_a:?}/{op_b:?} \
												 vm1=({ia},{ib},{ic}) vm2={iv}"
											),
											sign,
											op_a,
											op_b,
											a,
											b: scaled(b0.as_ref(), sb),
											c: scaled(c0.as_ref(), sc),
										});
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

// ---- one kernel call and its checks
// ----------------------------------------------------------

/// the solution and report of one kernel call, counted as one attempted call;
/// `None` if it panicked
#[allow(clippy::too_many_arguments)]
fn kernel_call(
	run: &mut Run,
	ctx: &str,
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	a: MatRef<'_, Scalar>,
	b: MatRef<'_, Scalar>,
	c: MatRef<'_, Scalar>,
	par: Par,
	params: Spec<TrsylParams, Scalar>,
) -> Option<(Mat<Scalar>, TrsylReport<Real>)> {
	let mut out = None;
	run.call(ctx, || {
		out = Some(run_kernel(op_a, op_b, sign, a, b, c, par, params));
		Ok::<(), ()>(())
	});
	out
}
/// one DLASY2 call and its DGET32 ratio; the number of calls that set `info`
#[allow(clippy::too_many_arguments)]
fn get32_one(
	run: &mut Run,
	ninfo: &mut usize,
	n1: usize,
	n2: usize,
	ltranl: bool,
	ltranr: bool,
	sign: SylvesterSign,
	tl: Arr2,
	tr: Arr2,
	b: Arr2,
) {
	let ctx = format!("get32 {n1}x{n2} tranl={ltranl} tranr={ltranr} {sign:?}");
	let tlm = Mat::from_fn(n1, n1, |i, j| z(tl[i][j]));
	let trm = Mat::from_fn(n2, n2, |i, j| z(tr[i][j]));
	let bm = Mat::from_fn(n1, n2, |i, j| z(b[i][j]));
	let mut xm = Mat::<Scalar>::zeros(n1, n2);
	let mut out = None;
	let ok = run.call(&ctx, || {
		out = Some(lasy2_adapter(
			ltranl,
			ltranr,
			sign,
			n1,
			n2,
			tlm.as_ref(),
			trm.as_ref(),
			bm.as_ref(),
			xm.as_mut(),
		));
		Ok::<(), ()>(())
	});
	let Some((scale, xnorm, perturbed)) = out.filter(|_| ok) else {
		return;
	};
	let mut x = [[0.0; 2]; 2];
	for j in 0..n2 {
		for i in 0..n1 {
			x[i][j] = real_part(xm[(i, j)]);
		}
	}
	if perturbed {
		*ninfo += 1;
	}
	let ratio = get32_ratio(
		n1, n2, ltranl, ltranr, sign, tl, tr, b, x, scale, xnorm, perturbed,
	);
	run.ratio(&ctx, "dget32", ratio, SYL_THRESH);
}
/// `ITVAL( 2, 2, 8 )` of dget32.f, column-major `ITVAL( i, j, k )` at `i + 2 j
/// + 4 k`
const GET32_ITVAL: [i32; 32] = [
	8, 4, 2, 1, 4, 8, 1, 2, 2, 1, 8, 4, 1, 2, 4, 8, 9, 4, 2, 1, 4, 9, 1, 2, 2,
	1, 9, 4, 1, 2, 4, 9,
];
fn itval(k: usize, scale: Real) -> Arr2 {
	let mut t = [[0.0; 2]; 2];
	for i in 0..2 {
		for j in 0..2 {
			t[i][j] = GET32_ITVAL[i + 2 * j + 4 * k] as Real * scale;
		}
	}
	t
}
/// DGET32, every loop of dget32.f
fn get32_cases(run: &mut Run, ninfo: &mut usize) {
	let smlnum = syl_smlnum();
	let val = [smlnum.sqrt(), 1.0, (1.0 / smlnum).sqrt()];
	let zero: Arr2 = [[0.0; 2]; 2];
	for ltranl in [false, true] {
		for ltranr in [false, true] {
			for sign in SIGNS {
				// N1 = N2 = 1
				for itl in 0..3 {
					for itr in 0..3 {
						for ib in 0..3 {
							let mut tl = zero;
							let mut tr = zero;
							let mut b = zero;
							tl[0][0] = val[itl];
							tr[0][0] = val[itr];
							b[0][0] = val[ib];
							get32_one(
								run, ninfo, 1, 1, ltranl, ltranr, sign, tl, tr,
								b,
							);
						}
					}
				}
				// N1 = 2, N2 = 1
				for itl in 0..8 {
					for itlscl in 0..3 {
						for itr in 0..3 {
							for ib1 in 0..3 {
								for ib2 in 0..3 {
									let mut b = zero;
									b[0][0] = val[ib1];
									b[1][0] = -4.0 * val[ib2];
									let tl = itval(itl, val[itlscl]);
									let mut tr = zero;
									tr[0][0] = val[itr];
									get32_one(
										run, ninfo, 2, 1, ltranl, ltranr, sign,
										tl, tr, b,
									);
								}
							}
						}
					}
				}
				// N1 = 1, N2 = 2
				for itr in 0..8 {
					for itrscl in 0..3 {
						for itl in 0..3 {
							for ib1 in 0..3 {
								for ib2 in 0..3 {
									let mut b = zero;
									b[0][0] = val[ib1];
									b[0][1] = -2.0 * val[ib2];
									let tr = itval(itr, val[itrscl]);
									let mut tl = zero;
									tl[0][0] = val[itl];
									get32_one(
										run, ninfo, 1, 2, ltranl, ltranr, sign,
										tl, tr, b,
									);
								}
							}
						}
					}
				}
				// N1 = N2 = 2
				for itr in 0..8 {
					for itrscl in 0..3 {
						for itl in 0..8 {
							for itlscl in 0..3 {
								for ib1 in 0..3 {
									for ib2 in 0..3 {
										for ib3 in 0..3 {
											let mut b = zero;
											b[0][0] = val[ib1];
											b[1][0] = -4.0 * val[ib2];
											b[0][1] = -2.0 * val[ib3];
											b[1][1] = 8.0
												* val[ib1]
													.min(val[ib2])
													.min(val[ib3]);
											let tr = itval(itr, val[itrscl]);
											let tl = itval(itl, val[itlscl]);
											get32_one(
												run, ninfo, 2, 2, ltranl,
												ltranr, sign, tl, tr, b,
											);
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}
/// one `xTRSYL` call of GET35 and its ratio; the number of calls that set
/// `info`
#[allow(clippy::too_many_arguments)]
fn get35_one(
	run: &mut Run,
	ninfo: &mut usize,
	ctx: &str,
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	a: &Mat<Scalar>,
	b: &Mat<Scalar>,
	c: &Mat<Scalar>,
	smlnum: Real,
) {
	let out = kernel_call(
		run,
		ctx,
		op_a,
		op_b,
		sign,
		a.as_ref(),
		b.as_ref(),
		c.as_ref(),
		Par::Seq,
		trsyl_params(TrsylMethod::Unblocked, 0),
	);
	let Some((x, report)) = out else {
		return;
	};
	if report.near_common {
		*ninfo += 1;
	}
	let rho = residual_ratio(
		op_a,
		op_b,
		sign,
		a.as_ref(),
		b.as_ref(),
		x.as_ref(),
		c.as_ref(),
		report.scale,
		smlnum,
	);
	run.ratio(ctx, "get35", rho, SYL_THRESH);
}
/// DGET35/SGET35, every loop of dget35.f
fn get35_real_cases(run: &mut Run, ninfo: &mut usize) {
	let smlnum = get35_real_smlnum();
	let bignum = 1.0 / smlnum;
	let vm1 = [smlnum.sqrt(), 1.0, bignum.sqrt()];
	let vm2 = [1.0, 1.0 + 2.0 * syl_eps(), 2.0];
	let ival =
		|i: usize, j: usize, k: usize| GET35_IVAL[i + 6 * j + 36 * k] as Real;
	for (itrana, op_a) in OPS.into_iter().enumerate() {
		for (itranb, op_b) in OPS.into_iter().enumerate() {
			for sign in SIGNS {
				for (ima, &m) in GET35_IDIM.iter().enumerate() {
					for imlda1 in 0..3 {
						for (imlda2, &vm2v) in vm2.iter().enumerate() {
							for imloff in 0..2 {
								for (imb, &n) in GET35_IDIM.iter().enumerate() {
									for imldb1 in 0..3 {
										let a = Mat::from_fn(m, m, |i, j| {
											let v = ival(i, j, ima);
											z(if i.abs_diff(j) <= 1 {
												v * vm1[imlda1] * vm2v
											} else {
												v * vm1[imloff]
											})
										});
										let b = Mat::from_fn(n, n, |i, j| {
											let v = ival(i, j, imb);
											z(if i.abs_diff(j) <= 1 {
												v * vm1[imldb1]
											} else {
												v * vm1[imloff]
											})
										});
										let c = Mat::from_fn(m, n, |i, j| {
											z((((i + 1) * (j + 1)) as Real)
												.sin())
										});
										let ctx = format!(
											"get35 {itrana}{itranb} {sign:?} \
											 a{ima} b{imb} \
											 vm=({imlda1},{imlda2},{imloff},\
											 {imldb1})"
										);
										get35_one(
											run, ninfo, &ctx, op_a, op_b, sign,
											&a, &b, &c, smlnum,
										);
									}
								}
							}
						}
					}
				}
			}
		}
	}
}
/// ZGET35/CGET35, every loop of zget35.f over the nine records
fn get35_cplx_cases(run: &mut Run, ninfo: &mut usize) {
	let smlnum = syl_smlnum();
	// LARGE = 1e6 (zget35.f, cget35.f)
	let vm1 = [smlnum.sqrt(), 1.0, 1.0e6];
	let vm2 = [1.0, 1.0 + 2.0 * syl_eps(), 2.0];
	let load = |data: &[(f64, f64)], rows: usize, cols: usize| {
		Mat::from_fn(rows, cols, |i, j| {
			let (re, im) = data[i * cols + j];
			scalar(re as Real, im as Real)
		})
	};
	for (irec, rec) in GET35_RECORDS.iter().enumerate() {
		let (m, n) = (rec.m, rec.n);
		let atmp = load(rec.a, m, m);
		let btmp = load(rec.b, n, n);
		let ctmp = load(rec.c, m, n);
		for imla in 0..3 {
			for (imlad, &vad) in vm2.iter().enumerate() {
				for imlb in 0..3 {
					for imlc in 0..3 {
						for (itrana, op_a) in OPS.into_iter().enumerate() {
							for (itranb, op_b) in OPS.into_iter().enumerate() {
								for sign in SIGNS {
									let mut a =
										scaled(atmp.as_ref(), vm1[imla]);
									for i in 0..m {
										a[(i, i)] *= z(vad);
									}
									let b = scaled(btmp.as_ref(), vm1[imlb]);
									let c = scaled(ctmp.as_ref(), vm1[imlc]);
									let ctx = format!(
										"zget35 rec{irec} {itrana}{itranb} \
										 {sign:?} vm=({imla},{imlad},{imlb},\
										 {imlc})"
									);
									get35_one(
										run, ninfo, &ctx, op_a, op_b, sign, &a,
										&b, &c, smlnum,
									);
								}
							}
						}
					}
				}
			}
		}
	}
}
/// one SYL01 case: `xTRSYL` and `xTRSYL3` on the same input; the numbers of
/// calls that set `info`
fn syl01_one(run: &mut Run, ninfo: &mut [usize; 2], case: &SylCase) {
	let smlnum = syl_smlnum();
	let solve = |run: &mut Run, method: TrsylMethod, tag: &str| {
		let ctx = format!("{} {tag}", case.ctx);
		let out = kernel_call(
			run,
			&ctx,
			case.op_a,
			case.op_b,
			case.sign,
			case.a.as_ref(),
			case.b.as_ref(),
			case.c.as_ref(),
			Par::Seq,
			trsyl_params(method, 0),
		);
		out.map(|(x, report)| {
			let rho = residual_ratio(
				case.op_a,
				case.op_b,
				case.sign,
				case.a.as_ref(),
				case.b.as_ref(),
				x.as_ref(),
				case.c.as_ref(),
				report.scale,
				smlnum,
			);
			run.ratio(&ctx, tag, rho, SYL_THRESH);
			report
		})
	};
	let r1 = solve(run, TrsylMethod::Unblocked, "xTRSYL");
	let r3 = solve(run, TrsylMethod::Blocked, "xTRSYL3");
	if let Some(r) = r1 {
		ninfo[0] += r.near_common as usize;
	}
	if let Some(r) = r3 {
		ninfo[1] += r.near_common as usize;
	}
	if let (Some(r1), Some(r3)) = (r1, r3) {
		run.require(
			&case.ctx,
			"xTRSYL3 returned scale = 0 where xTRSYL did not",
			!(r3.scale == 0.0 && r1.scale > 0.0),
		);
		run.require(
			&case.ctx,
			"info of xTRSYL and xTRSYL3 differ",
			r1.near_common == r3.near_common,
		);
	}
}
/// L2: `Blocked` (tile size `block_size`) and `Unblocked` on one case
fn tiled_pair(
	run: &mut Run,
	case: &SylCase,
	block_size: usize,
	compare_solutions: bool,
) {
	let smlnum = syl_smlnum();
	let mut solve = |method: TrsylMethod, bs: usize, tag: &str| {
		let ctx = format!("{} {tag}", case.ctx);
		let out = kernel_call(
			run,
			&ctx,
			case.op_a,
			case.op_b,
			case.sign,
			case.a.as_ref(),
			case.b.as_ref(),
			case.c.as_ref(),
			Par::Seq,
			trsyl_params(method, bs),
		)?;
		let rho = residual_ratio(
			case.op_a,
			case.op_b,
			case.sign,
			case.a.as_ref(),
			case.b.as_ref(),
			out.0.as_ref(),
			case.c.as_ref(),
			out.1.scale,
			smlnum,
		);
		run.ratio(&ctx, tag, rho, SYL_THRESH);
		Some(out)
	};
	let blocked = solve(TrsylMethod::Blocked, block_size, "blocked");
	let unblocked = solve(TrsylMethod::Unblocked, 0, "unblocked");
	if let (Some((xb, rb)), Some((xu, ru))) = (blocked, unblocked) {
		run.require(
			&case.ctx,
			"near_common of the blocked and unblocked paths differ",
			rb.near_common == ru.near_common,
		);
		if compare_solutions {
			run.require(
				&case.ctx,
				"blocked and unblocked solutions differ beyond the tolerance",
				close_to(
					unscaled(xb.as_ref(), rb.scale).as_ref(),
					unscaled(xu.as_ref(), ru.scale).as_ref(),
				),
			);
		}
	}
}

// ---- the tests
// -------------------------------------------------------------------------------

#[test]
fn lapack_sylvester_checkers() {
	let smlnum = syl_smlnum();
	let a = Mat::<Scalar>::from_fn(1, 1, |_, _| z(3.0));
	let b = Mat::<Scalar>::from_fn(1, 1, |_, _| z(1.0));
	let c = Mat::<Scalar>::from_fn(1, 1, |_, _| z(8.0));
	let exact = Mat::<Scalar>::from_fn(1, 1, |_, _| z(2.0));
	let ratio = |x: &Mat<Scalar>, scale: Real| {
		residual_ratio(
			SylvesterOp::Identity,
			SylvesterOp::Identity,
			SylvesterSign::Plus,
			a.as_ref(),
			b.as_ref(),
			x.as_ref(),
			c.as_ref(),
			scale,
			smlnum,
		)
	};
	// (a) 3 x + 1 x = 8 gives x = 2: exact is accepted, a 64 eps |x|
	// perturbation is not
	crate::assert!(ratio(&exact, 1.0) < 1.0);
	let perturbed =
		Mat::<Scalar>::from_fn(1, 1, |_, _| z(2.0 + 64.0 * syl_eps() * 2.0));
	crate::assert!(ratio(&perturbed, 1.0) > SYL_THRESH);
	// a solution scaled by `scale` solves the scaled system
	let half = Mat::<Scalar>::from_fn(1, 1, |_, _| z(1.0));
	crate::assert!(ratio(&half, 0.5) < 1.0);
	// a non-finite solution is rejected, not read as a small residual
	let nan = Mat::<Scalar>::from_fn(1, 1, |_, _| z(Real::NAN));
	crate::assert!(!ratio(&nan, 1.0).is_finite());
	// (b) the DGET32 ratio on the same 1x1 problem
	let arr = |v: Real| -> Arr2 { [[v, 0.0], [0.0, 0.0]] };
	let get32 = |x: Real, scale: Real, xnorm: Real| {
		get32_ratio(
			1,
			1,
			false,
			false,
			SylvesterSign::Plus,
			arr(3.0),
			arr(1.0),
			arr(8.0),
			arr(x),
			scale,
			xnorm,
			false,
		)
	};
	crate::assert!(get32(2.0, 1.0, 2.0) < 1.0);
	// a wrong returned norm and `scale > 1` each push the ratio past the
	// threshold
	crate::assert!(get32(2.0, 1.0, 3.0) > SYL_THRESH);
	crate::assert!(get32(2.0, 2.0, 2.0) > SYL_THRESH);
	crate::assert!(
		get32(2.0 * (1.0 + 64.0 * syl_eps()), 1.0, 2.0) > SYL_THRESH
	);
	// (c) the fixtures: nine ZGET35 records with the dimensions of zec.in, and
	// the DGET35 tables
	let dims: Vec<(usize, usize)> =
		GET35_RECORDS.iter().map(|r| (r.m, r.n)).collect();
	assert_eq!(
		dims,
		[
			(1, 1),
			(1, 3),
			(4, 4),
			(4, 4),
			(4, 4),
			(4, 4),
			(4, 4),
			(4, 3),
			(6, 5)
		]
	);
	for r in &GET35_RECORDS {
		assert_eq!(
			(r.a.len(), r.b.len(), r.c.len()),
			(r.m * r.m, r.n * r.n, r.m * r.n)
		);
	}
	assert_eq!(GET35_RECORDS[0].c[0], (1.0, 1.0));
	assert_eq!(GET35_RECORDS[8].a[5], (311.0, 2.0));
	assert_eq!(GET35_RECORDS[8].c[29], (0.0, -2.0));
	assert_eq!(GET35_IDIM, [1, 2, 3, 4, 3, 3, 6, 4]);
	assert_eq!(GET35_IVAL.len(), 6 * 6 * 8);
	// (d) the loop bounds against the literal counts of the testers
	assert_eq!(get32_planned(), 135_000);
	assert_eq!(get35_real_planned(), 27_648);
	assert_eq!(get35_cplx_planned(), 5_832);
	let single = core::mem::size_of::<Real>() == 4;
	let syl01 = match (<Scalar as ComplexField>::IS_REAL, single) {
		(true, true) => 32,
		_ => 256,
	};
	assert_eq!(syl01_cases_planned(), syl01);
	let total = match (<Scalar as ComplexField>::IS_REAL, single) {
		(true, false) => 163_160,
		(true, true) => 162_712,
		(false, _) => 6_344,
	};
	assert_eq!(lapack_sylvester_planned(), total);
	// the extension counts and the SYL01 generators visit exactly what the
	// counters say
	let mut visited = 0;
	syl01_each(Syl01Mode::Lapack, |_| visited += 1);
	assert_eq!(visited, syl01_cases_planned());
	let mut visited = 0;
	ext_each(false, |case| {
		assert_eq!(case.c.shape(), (case.a.nrows(), case.b.nrows()));
		visited += 1;
	});
	assert_eq!(visited, e2_cases_planned());
	assert_eq!(e3_cases_planned(), 72 * 81);
	assert_eq!(tiled_planned(), 2 * (syl01 + 72 + 72 * 81));
}

#[test]
#[ignore = "opt-in LAPACK numerical validation (#31)"]
fn lapack_sylvester_cases() {
	let mut run = Run::new("sylvester");
	let mut ninfo = [0usize; 4];
	if <Scalar as ComplexField>::IS_REAL {
		get32_cases(&mut run, &mut ninfo[0]);
		get35_real_cases(&mut run, &mut ninfo[1]);
	} else {
		get35_cplx_cases(&mut run, &mut ninfo[1]);
	}
	let mut syl = [0usize; 2];
	syl01_each(Syl01Mode::Lapack, |case| {
		syl01_one(&mut run, &mut syl, case)
	});
	// LAPACK counts these (NINFO) and does not fail on them
	eprintln!(
		"LAPACK_NINFO family=sylvester dtype={} get32={} get35={} \
		 syl01_trsyl={} syl01_trsyl3={}",
		core::any::type_name::<Scalar>(),
		ninfo[0],
		ninfo[1],
		syl[0],
		syl[1]
	);
	run.finish(lapack_sylvester_planned());
}

#[test]
#[ignore = "opt-in LAPACK numerical validation (#31)"]
fn lapack_sylvester_tiled_cases() {
	// colmat extension (not a LAPACK tester): E1 the SYL01 grid at tile size 8
	// on factors with separated spectra, E2 quasi-triangular factors whose 2x2
	// blocks straddle tile boundaries, E3 E2 under the scalings of GET35
	let mut run = Run::new("sylvester");
	syl01_each(Syl01Mode::Separated, |case| {
		tiled_pair(&mut run, case, EXT_TILE, true)
	});
	ext_each(false, |case| tiled_pair(&mut run, case, EXT_TILE, true));
	// the scalings drive the tile-scale paths (DLARMM, BUF); only the ratios
	// are compared
	ext_each(true, |case| tiled_pair(&mut run, case, EXT_TILE, false));
	run.finish(tiled_planned());
}

/// a hash of the bits of a solution and its scale, for bitwise comparisons
/// without keeping the matrix
#[allow(clippy::unnecessary_cast)] // the bits of an `f32` widen to `u64`
#[cfg(feature = "threadteam")]
fn digest_of(x: MatRef<'_, Scalar>, scale: Real) -> u64 {
	let mut h = 0xCBF2_9CE4_8422_2325u64;
	let mut mix = |v: u64| {
		h = (h ^ v).wrapping_mul(0x0000_0100_0000_01B3);
	};
	mix(scale.to_bits() as u64);
	for j in 0..x.ncols() {
		for i in 0..x.nrows() {
			mix(real(&x[(i, j)]).to_bits() as u64);
			mix(imag(&x[(i, j)]).to_bits() as u64);
		}
	}
	h
}
/// what one pass of L3 keeps of a call
#[cfg(feature = "threadteam")]
struct PassItem {
	digest: u64,
	report: Option<TrsylReport<Real>>,
	/// kept for the E2 cases, which are compared with the sequential solution
	x: Option<Mat<Scalar>>,
}
#[cfg(feature = "threadteam")]
fn tiled_visit(
	run: &mut Run,
	par: Par<'_>,
	case: &SylCase,
	block_size: usize,
	keep: bool,
	items: &mut Vec<PassItem>,
) {
	let out = kernel_call(
		run,
		&case.ctx,
		case.op_a,
		case.op_b,
		case.sign,
		case.a.as_ref(),
		case.b.as_ref(),
		case.c.as_ref(),
		par,
		trsyl_params(TrsylMethod::Blocked, block_size),
	);
	let Some((x, report)) = out else {
		items.push(PassItem {
			digest: 0,
			report: None,
			x: None,
		});
		return;
	};
	let rho = residual_ratio(
		case.op_a,
		case.op_b,
		case.sign,
		case.a.as_ref(),
		case.b.as_ref(),
		x.as_ref(),
		case.c.as_ref(),
		report.scale,
		syl_smlnum(),
	);
	run.ratio(&case.ctx, "blocked", rho, SYL_THRESH);
	items.push(PassItem {
		digest: digest_of(x.as_ref(), report.scale),
		report: Some(report),
		x: keep.then_some(x),
	});
}
/// every case of L3 under `par`
#[cfg(feature = "threadteam")]
fn tiled_pass(run: &mut Run, mut par: Par<'_>) -> Vec<PassItem> {
	let mut items = Vec::new();
	syl01_each(Syl01Mode::Lapack, |case| {
		if syl01_tiles(case.a.nrows(), case.b.nrows()) {
			tiled_visit(run, par.reborrow(), case, 0, false, &mut items);
		}
	});
	ext_each(false, |case| {
		tiled_visit(run, par.reborrow(), case, EXT_TILE, true, &mut items)
	});
	items
}
#[cfg(feature = "threadteam")]
#[test]
#[ignore = "opt-in LAPACK numerical validation (#31)"]
fn lapack_sylvester_parallel() {
	// colmat extension: `Blocked` under thread teams. The tile partition does
	// not depend on the team, so results at one width are bitwise reproducible
	// (docs/reproducibility.md), and results at different widths agree to the
	// precision of the kernel
	let mut run = Run::new("sylvester");
	let seq = tiled_pass(&mut run, Par::Seq);
	let w2 = crate::utils::team::with_team(2, |par| tiled_pass(&mut run, par));
	let w4 = crate::utils::team::with_team(4, |par| tiled_pass(&mut run, par));
	let w4b = crate::utils::team::with_team(4, |par| tiled_pass(&mut run, par));
	let ctxs = {
		let mut v = Vec::new();
		syl01_each(Syl01Mode::Lapack, |case| {
			if syl01_tiles(case.a.nrows(), case.b.nrows()) {
				v.push(case.ctx.clone());
			}
		});
		ext_each(false, |case| v.push(case.ctx.clone()));
		v
	};
	for (i, ctx) in ctxs.iter().enumerate() {
		let (Some(s), Some(t2), Some(t4), Some(t4b)) = (
			seq.get(i).and_then(|p| p.report.map(|r| (r, p))),
			w2.get(i).and_then(|p| p.report.map(|r| (r, p))),
			w4.get(i).and_then(|p| p.report.map(|r| (r, p))),
			w4b.get(i).and_then(|p| p.report.map(|r| (r, p))),
		) else {
			continue;
		};
		for (label, t) in [("team 2", t2), ("team 4", t4)] {
			run.require(
				ctx,
				&format!("near_common of {label} differs from Par::Seq"),
				t.0.near_common == s.0.near_common,
			);
			if let (Some(xs), Some(xt)) = (&s.1.x, &t.1.x) {
				run.require(
					ctx,
					&format!(
						"{label} differs from Par::Seq beyond the tolerance"
					),
					close_to(
						unscaled(xt.as_ref(), t.0.scale).as_ref(),
						unscaled(xs.as_ref(), s.0.scale).as_ref(),
					),
				);
			}
		}
		run.require(
			ctx,
			"two runs at width 4 are not bitwise equal",
			t4.1.digest == t4b.1.digest && t4.0 == t4b.0,
		);
	}
	run.finish(parallel_planned());
}

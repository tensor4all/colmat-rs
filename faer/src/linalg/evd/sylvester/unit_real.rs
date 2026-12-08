// Real-only kernel unit tests U11, U15-U17 (tensor4all/colmat-rs#325): tile-straddling 2x2 blocks and the
// helpers DLASY2, DLALN2 and DLARMM. Included by `tests.rs` for `f32` and `f64` only.

#[test]
fn u11_two_by_two_blocks_straddling_a_tile_boundary() {
	// tiles of 8: the blocks at rows (7, 8) and (15, 16) each straddle a tile boundary
	for (m, n) in [(24, 24), (17, 24), (24, 17)] {
		for sign in SIGNS {
			let neg = sign == SylvesterSign::Minus;
			let a = quasi_tri(m, 111, &[7, 15], false, offdiag(m));
			let b = quasi_tri(n, 112, &[7, 15], neg, offdiag(n));
			let c = rhs(m, n, 113);
			for op_a in OPS {
				for op_b in OPS {
					let (xu, ru) = run_kernel(
						op_a,
						op_b,
						sign,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						Par::Seq,
						trsyl_params(TrsylMethod::Unblocked, 8),
					);
					let (xb, rb) = run_kernel(
						op_a,
						op_b,
						sign,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						Par::Seq,
						trsyl_params(TrsylMethod::Blocked, 8),
					);
					let ctx = format!(
						"{m}x{n} {op_a:?} {op_b:?} {sign:?}: {ru:?} {rb:?}"
					);
					let rho = residual_ratio(
						op_a,
						op_b,
						sign,
						a.as_ref(),
						b.as_ref(),
						xb.as_ref(),
						c.as_ref(),
						rb.scale,
						syl_smlnum(),
					);
					crate::assert!(rho < SYL_THRESH, "{ctx}: rho = {rho}");
					crate::assert!(ru.near_common == rb.near_common, "{ctx}");
					crate::assert!(
						close_to(
							unscaled(xb.as_ref(), rb.scale).as_ref(),
							unscaled(xu.as_ref(), ru.scale).as_ref()
						),
						"{ctx}"
					);
				}
			}
		}
	}
}

/// `(matrix, wr, smin, rhs, perturbed)` of a DLALN2 case
type Laln2Case = ([[Real; 2]; 2], Real, Real, [Real; 2], bool);
/// one full-DLASY2 call and its DGET32 ratio
#[allow(clippy::too_many_arguments)]
fn lasy2_case(
	n1: usize,
	n2: usize,
	ltranl: bool,
	ltranr: bool,
	sign: SylvesterSign,
	tl: Arr2,
	tr: Arr2,
	b: Arr2,
) -> (Real, bool, Real, Arr2, Real) {
	let tlm = Mat::from_fn(n1, n1, |i, j| z(tl[i][j]));
	let trm = Mat::from_fn(n2, n2, |i, j| z(tr[i][j]));
	let bm = Mat::from_fn(n1, n2, |i, j| z(b[i][j]));
	let mut xm = Mat::<Scalar>::zeros(n1, n2);
	let r = super::super::lasy2::lasy2(
		ltranl,
		ltranr,
		sign,
		n1,
		n2,
		tlm.as_ref(),
		trm.as_ref(),
		bm.as_ref(),
		xm.as_mut(),
	);
	let mut x = [[0.0; 2]; 2];
	for j in 0..n2 {
		for i in 0..n1 {
			x[i][j] = real_part(xm[(i, j)]);
		}
	}
	let ratio = get32_ratio(
		n1,
		n2,
		ltranl,
		ltranr,
		sign,
		tl,
		tr,
		b,
		x,
		r.scale,
		r.xnorm,
		r.perturbed,
	);
	(ratio, r.perturbed, r.scale, x, r.xnorm)
}

#[test]
fn u15_full_dlasy2() {
	let tl2: Arr2 = [[3.0, 1.0], [0.5, 2.0]];
	let tr2: Arr2 = [[1.0, -2.0], [1.5, 0.5]];
	let tl1: Arr2 = [[2.5, 0.0], [0.0, 0.0]];
	let tr1: Arr2 = [[-1.0, 0.0], [0.0, 0.0]];
	let b: Arr2 = [[1.0, 2.0], [3.0, -4.0]];
	for (n1, n2) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
		let tl = if n1 == 1 { tl1 } else { tl2 };
		let tr = if n2 == 1 { tr1 } else { tr2 };
		for ltranl in [false, true] {
			for ltranr in [false, true] {
				for sign in SIGNS {
					let ctx = format!(
						"{n1}x{n2} tranl {ltranl} tranr {ltranr} {sign:?}"
					);
					let (ratio, perturbed, scale, x, xnorm) =
						lasy2_case(n1, n2, ltranl, ltranr, sign, tl, tr, b);
					crate::assert!(
						ratio < SYL_THRESH,
						"{ctx}: ratio = {ratio}"
					);
					crate::assert!(!perturbed && scale == 1.0, "{ctx}");
					// the infinity norm of X
					let mut rows = [0.0 as Real; 2];
					for (row, xi) in rows.iter_mut().zip(&x).take(n1) {
						*row = xi[..n2].iter().map(|v| v.abs()).sum();
					}
					assert_eq!(xnorm, rows[0].max(rows[1]), "{ctx}");
				}
			}
		}
	}
	// tl = -tr: the pair is singular for `Plus`, and `info` is set
	let upper: Arr2 = [[1.0, 2.0], [0.0, 3.0]];
	let lower_neg: Arr2 = [[-1.0, -2.0], [0.0, -3.0]];
	let one: Arr2 = [[2.0, 0.0], [0.0, 0.0]];
	let one_neg: Arr2 = [[-2.0, 0.0], [0.0, 0.0]];
	for (n, tl, tr) in [(1, one, one_neg), (2, upper, lower_neg)] {
		for ltranl in [false, true] {
			for ltranr in [false, true] {
				let (ratio, perturbed, scale, _, _) = lasy2_case(
					n,
					n,
					ltranl,
					ltranr,
					SylvesterSign::Plus,
					tl,
					tr,
					b,
				);
				let ctx =
					format!("tl = -tr, n = {n}, tranl {ltranl} tranr {ltranr}");
				crate::assert!(perturbed, "{ctx}: info must be set");
				crate::assert!(
					ratio < SYL_THRESH && scale <= 1.0,
					"{ctx}: ratio = {ratio}"
				);
			}
		}
	}
}

#[test]
fn u16_restricted_dlaln2() {
	let laln2 = super::super::laln2::laln2_2x1::<Real>;
	let mat = |a: [[Real; 2]; 2]| Mat::from_fn(2, 2, |i, j| z(a[i][j]));
	let apply = |a: &[[Real; 2]; 2],
	             ltrans: bool,
	             wr: Real,
	             x: [Real; 2]|
	 -> [Real; 2] {
		let at = |i: usize, j: usize| if ltrans { a[j][i] } else { a[i][j] };
		[
			(at(0, 0) - wr) * x[0] + at(0, 1) * x[1],
			at(1, 0) * x[0] + (at(1, 1) - wr) * x[1],
		]
	};
	let well: [[Real; 2]; 2] = [[3.0, 1.0], [0.5, 2.0]];
	let diag: [[Real; 2]; 2] = [[1.0, 0.0], [0.0, 1e-3]];
	let rank1: [[Real; 2]; 2] = [[1.0, 1.0], [1.0, 1.0]];
	for ltrans in [false, true] {
		// (matrix, wr, smin, rhs, perturbed)
		let cases: [Laln2Case; 7] = [
			// smin far below every pivot
			(well, 0.5, Real::EPSILON, [1.0, 2.0], false),
			// the second pivot (1e-3) above and below smin
			(diag, 0.0, 1e-4, [1.0, 2.0], false),
			(diag, 0.0, 1e-2, [1.0, 2.0], true),
			// every entry below smin: the identity times smin is used
			(well, 0.5, 100.0, [1.0, 2.0], true),
			// a singular matrix, and a nonsingular permutation
			(rank1, 0.0, 1e-3, [1.0, 2.0], true),
			(rank1, 1.0, 1e-3, [1.0, 2.0], false),
			(well, 1.5, Real::EPSILON, [-4.0, 0.25], false),
		];
		for (k, (a, wr, smin, b, perturbed)) in cases.into_iter().enumerate() {
			let r = laln2(ltrans, smin, mat(a).as_ref(), wr, b);
			let ctx = format!("case {k} ltrans {ltrans}: {r:?}");
			crate::assert!(r.perturbed == perturbed, "{ctx}");
			crate::assert!(
				r.x[0].is_finite()
					&& r.x[1].is_finite()
					&& r.scale > 0.0
					&& r.scale <= 1.0,
				"{ctx}"
			);
			if !perturbed {
				let ax = apply(&a, ltrans, wr, r.x);
				let res = (ax[0] - r.scale * b[0])
					.abs()
					.max((ax[1] - r.scale * b[1]).abs());
				let anorm = a[0][0].abs().max(a[1][1].abs()) + 1.0 + wr.abs();
				let xnorm = r.x[0].abs().max(r.x[1].abs());
				crate::assert!(
					res <= 20.0 * syl_eps() * anorm * xnorm,
					"{ctx}: residual {res}"
				);
			}
		}
	}
}

#[test]
fn u17_dlarmm() {
	let larmm = super::super::larmm::larmm::<Real>;
	let bignum = (1.0 / syl_smlnum()) / 4.0;
	// no overflow risk
	assert_eq!(larmm(1.0, 1.0, 1.0), 1.0);
	assert_eq!(larmm(0.0, 0.0, 0.0), 1.0);
	assert_eq!(larmm(3.0, 0.5, 2.0), 1.0);
	// near bignum: s <= 1 and s (cnorm + anorm bnorm) <= bignum
	for (anorm, bnorm, cnorm) in [
		(bignum, 1.0, bignum / 2.0),
		(bignum, 8.0, bignum / 2.0),
		(bignum / 4.0, 0.5, bignum),
		(bignum, 100.0, bignum),
	] {
		let s = larmm(anorm, bnorm, cnorm);
		crate::assert!(
			s > 0.0 && s <= 1.0 && s * (cnorm + anorm * bnorm) <= bignum,
			"({anorm:e}, {bnorm}, {cnorm:e}): s = {s:e}"
		);
		crate::assert!(
			s < 1.0,
			"({anorm:e}, {bnorm}, {cnorm:e}): a rescaling is needed"
		);
	}
}

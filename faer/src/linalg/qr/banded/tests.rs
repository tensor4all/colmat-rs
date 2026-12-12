use super::*;
use crate::linalg::solvers::SolveLstsq;

/// `c` in the backward error bound `gamma = c * eps * (m + nc)` of a Givens QR (Higham,
/// *Accuracy and Stability of Numerical Algorithms*, 2nd ed., Thm 19.10); see the public contract
/// test `faer/tests/banded_qr.rs` for how each comparison uses it.
const C_BACKWARD: f64 = 4.0;

fn f<T: ComplexField>(x: f64) -> T {
	from_f64::<T>(x)
}

fn hash(i: usize, j: usize, salt: u64) -> f64 {
	let mut x = (i as u64 + 7).wrapping_mul(0x9E3779B97F4A7C15)
		^ (j as u64 + 19)
		^ salt;
	x ^= x >> 30;
	x = x.wrapping_mul(0xBF58476D1CE4E5B9);
	x ^= x >> 27;
	x = x.wrapping_mul(0x94D049BB133111EB);
	x ^= x >> 31;
	(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn sample<T: ComplexField>(i: usize, j: usize, salt: u64) -> T {
	let re = f::<T>(hash(i, j, salt));
	if T::IS_REAL {
		re
	} else {
		re + f::<T>(hash(i, j, salt ^ 0x5555)) * f::<T>(-1.0).sqrt()
	}
}

/// Nondecreasing offsets with `offsets[i] <= min(i, nc - nz)`, repeats, and jumps of up to
/// `maxstep` columns. When `m >= nc` the last offset reaches `nc - nz`, so every column is
/// covered and the matrix has full column rank for generic entries.
fn offsets_for(
	m: usize,
	nz: usize,
	nc: usize,
	seed: u64,
	maxstep: usize,
) -> Vec<usize> {
	let top = nc - nz;
	let mut offsets = Vec::with_capacity(m);
	let mut prev = 0;
	for i in 0..m {
		let step = if i == 0 {
			0
		} else {
			(((hash(i, 1, seed) + 0.5) * (maxstep + 1) as f64) as usize)
				.min(maxstep)
		};
		let mut o = (prev + step).min(i).min(top);
		if m >= nc {
			o = o.max(top.saturating_sub((m - 1 - i) * maxstep));
		}
		offsets.push(o);
		prev = o;
	}
	offsets
}

#[derive(Clone)]
struct Problem<T> {
	packed: Mat<T>,
	offsets: Vec<usize>,
	nc: usize,
	b: Mat<T>,
}

fn problem<T: ComplexField>(
	m: usize,
	nz: usize,
	nc: usize,
	k: usize,
	seed: u64,
) -> Problem<T> {
	let offsets = offsets_for(m, nz, nc, seed, nz.clamp(1, 3));
	let packed = Mat::from_fn(m, nz, |i, l| {
		let boost = if i < nc && i == offsets[i] + l {
			1.5
		} else {
			0.0
		};
		sample::<T>(i, l, seed) + f::<T>(boost)
	});
	let b = Mat::from_fn(m, k, |i, c| sample::<T>(i, c + 1000, seed ^ 0xB));
	Problem {
		packed,
		offsets,
		nc,
		b,
	}
}

fn densify<T: ComplexField>(
	packed: MatRef<'_, T>,
	offsets: &[usize],
	nc: usize,
) -> Mat<T> {
	let mut a = Mat::zeros(packed.nrows(), nc);
	for i in 0..packed.nrows() {
		for l in 0..packed.ncols() {
			a[(i, offsets[i] + l)] = packed[(i, l)].clone();
		}
	}
	a
}

/// The documented layout of a reduced `R`: row `j < nc` holds dense columns `j .. j + nz`,
/// every slot outside the matrix is exactly zero, and rows `>= nc` are exactly zero.
fn dense_r<T: ComplexField>(packed: MatRef<'_, T>, nc: usize) -> Mat<T> {
	let m = packed.nrows();
	let mut r = Mat::zeros(m.min(nc), nc);
	for j in 0..m {
		for l in 0..packed.ncols() {
			if j < nc && j + l < nc {
				r[(j, j + l)] = packed[(j, l)].clone();
			} else {
				core::assert!(
					packed[(j, l)] == zero(),
					"packed R entry ({j}, {l}) is outside the matrix and must be zero"
				);
			}
		}
	}
	r
}

fn reduce<T: ComplexField>(
	p: &Problem<T>,
	start_row: usize,
	r: &mut Mat<T>,
	y: &mut Mat<T>,
) {
	// The empty stack is the exact-scratch check: any scratch use would panic.
	core::assert_eq!(qr_in_place_scratch(), StackReq::EMPTY);
	let _ = qr_in_place(
		r.as_mut(),
		&p.offsets,
		p.nc,
		y.as_mut(),
		start_row,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

fn solve<T: ComplexField>(
	r: &Mat<T>,
	nc: usize,
	y: &mut Mat<T>,
) -> Result<(), BandedQrError> {
	core::assert_eq!(solve_in_place_scratch(), StackReq::EMPTY);
	BandedQrRef::new(r.as_ref(), nc).solve_in_place(
		y.as_mut(),
		Par::Seq,
		MemStack::new(&mut []),
	)
}

/// Rows multiplied by the conjugate phase of the diagonal, so the diagonal is real positive.
fn rephase<T: ComplexField>(r: &mut Mat<T>, others: &mut [&mut Mat<T>]) {
	for j in 0..r.nrows() {
		let d = r[(j, j)].clone();
		let phase = d.conj().mul_real(d.abs().recip());
		for c in 0..r.ncols() {
			r[(j, c)] = &r[(j, c)] * &phase;
		}
		for o in others.iter_mut() {
			for c in 0..o.ncols() {
				o[(j, c)] = &o[(j, c)] * &phase;
			}
		}
	}
}

fn max_diff<R: RealField, T: ComplexField<Real = R>>(
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
) -> R {
	core::assert!(a.nrows() == b.nrows() && a.ncols() == b.ncols());
	let mut worst = zero::<R>();
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			let d = (&a[(i, j)] - &b[(i, j)]).abs();
			if d > worst {
				worst = d;
			}
		}
	}
	worst
}

fn col_norm<R: RealField, T: ComplexField<Real = R>>(
	a: MatRef<'_, T>,
	c: usize,
	rows: core::ops::Range<usize>,
) -> R {
	let mut s = zero::<R>();
	for i in rows {
		s = &s + &a[(i, c)].abs2();
	}
	s.sqrt()
}

/// Reduces, solves, and compares with a dense QR. Returns the worst error / bound ratio.
fn check_case<R: RealField, T: ComplexField<Real = R>>(
	m: usize,
	nz: usize,
	nc: usize,
	k: usize,
	seed: u64,
) -> R {
	let p = problem::<T>(m, nz, nc, k, seed);
	let a = densify(p.packed.as_ref(), &p.offsets, nc);
	let top = m.min(nc);
	let eps = eps::<R>();
	let gamma = f::<R>(C_BACKWARD) * &eps * f::<R>((m + nc) as f64);
	let one = one::<R>();
	let norm_a = a.norm_l2();
	let norm_b = p.b.norm_l2();
	let mut worst = zero::<R>();
	let mut record = |what: &str, err: R, bound: R| {
		let ratio = &err / &bound;
		core::assert!(
			err <= bound,
			"{what} (m={m}, nz={nz}, nc={nc}, k={k}): error {err:?} > bound {bound:?}"
		);
		if ratio > worst {
			worst = ratio;
		}
	};

	let (mut r, mut y) = (p.packed.clone(), p.b.clone());
	reduce(&p, 0, &mut r, &mut y);
	let r_dense = dense_r(r.as_ref(), nc);

	// Condition number of A (the factor kappa of the comparison bounds).
	let sv = a.as_ref().singular_values(Par::Seq).unwrap();
	let kappa = &sv[0] / &sv[top.min(sv.len()) - 1];
	core::assert!(kappa < f::<R>(1e3), "test matrix is ill conditioned");

	// Backward error, independent of any other implementation.
	let gram = r_dense.adjoint() * &r_dense;
	record(
		"R^H R = A^H A",
		(gram - a.adjoint() * &a).norm_l2(),
		&gamma * &norm_a * &norm_a,
	);
	let y_top = y.as_ref().subrows(0, top);
	record(
		"R^H y = A^H B",
		(r_dense.adjoint() * y_top - a.adjoint() * &p.b).norm_l2(),
		&gamma * &norm_a * &norm_b,
	);
	for c in 0..k {
		let want = col_norm(p.b.as_ref(), c, 0..m);
		record(
			"||Q^H b|| = ||b||",
			(col_norm(y.as_ref(), c, 0..m) - &want).abs(),
			&gamma * &want,
		);
	}

	// The dense QR: R up to row phases, Q^H B, and the residual norms.
	let qr = a.qr(Par::Seq);
	let q = qr.compute_Q(Par::Seq);
	let mut yd = q.adjoint() * &p.b;
	let mut rd = qr.R().subrows(0, top).to_owned();
	let mut mine = r_dense.clone();
	let mut my_y = y.as_ref().subrows(0, top).to_owned();
	rephase(&mut rd, &mut [&mut yd]);
	rephase(&mut mine, &mut [&mut my_y]);
	// `yd` was phased with the dense R's diagonal, `my_y` with ours: both equal Q^H B of the
	// R with a positive diagonal, which is unique for full rank A.
	let yd_top = yd.as_ref().subrows(0, top).to_owned();
	record(
		"R vs dense QR",
		max_diff(mine.as_ref(), rd.as_ref()),
		&gamma * &kappa * &norm_a,
	);
	record(
		"Q^H B vs dense QR",
		max_diff(my_y.as_ref(), yd_top.as_ref()),
		&gamma * &kappa * f::<R>(2.0) * (&norm_b + &one),
	);
	for c in 0..k {
		record(
			"residual rows vs dense QR",
			(col_norm(y.as_ref(), c, top..m)
				- col_norm(yd.as_ref(), c, top..m))
			.abs(),
			&gamma * &kappa * &norm_b + &gamma * &norm_a,
		);
	}

	if m >= nc {
		let mut x = y.clone();
		solve(&r, nc, &mut x).unwrap();
		let x = x.as_ref().subrows(0, nc).to_owned();
		let x_dense = qr.solve_lstsq(p.b.as_ref(), Par::Seq);
		let residual = &a * &x - &p.b;
		record(
			"normal equations A^H (A x - B)",
			(a.adjoint() * &residual).norm_l2(),
			&gamma * &norm_a * (&norm_a * x.norm_l2() + &norm_b),
		);
		// Equation space: A (x - x_dense).
		let eq = (&a * (&x - &x_dense)).norm_l2();
		record(
			"A (x - x_dense)",
			eq,
			&gamma
				* &kappa * (&norm_a * x_dense.norm_l2()
				+ &kappa * residual.norm_l2()),
		);
	}
	worst
}

macro_rules! per_type {
	($name:ident, $body:ident) => {
		#[test]
		fn $name() {
			$body::<f32, f32>();
			$body::<f64, f64>();
			$body::<f32, c32>();
			$body::<f64, c64>();
		}
	};
}

const SHAPES: [(usize, usize, usize); 14] = [
	(1, 1, 1),
	(2, 1, 1),
	(3, 2, 2),
	(4, 1, 4),
	(6, 2, 3),
	(5, 2, 9),
	(3, 3, 7),
	(8, 3, 8),
	(20, 4, 9),
	(12, 1, 6),
	(7, 5, 5),
	(33, 3, 12),
	(40, 4, 10),
	(9, 3, 9),
];

fn sweep<R: RealField, T: ComplexField<Real = R>>() {
	let mut worst = zero::<R>();
	for (idx, &(m, nz, nc)) in SHAPES.iter().enumerate() {
		for k in [1, 3] {
			let ratio = check_case::<R, T>(m, nz, nc, k, 100 + idx as u64);
			if ratio > worst {
				worst = ratio;
			}
		}
	}
	std::eprintln!(
		"banded_qr sweep {} worst error/bound {worst:?}",
		core::any::type_name::<T>()
	);
}
per_type!(matches_dense_qr_over_shapes_and_types, sweep);

fn append_matches_one_shot<R: RealField, T: ComplexField<Real = R>>() {
	for &(m, nz, nc) in &[(20usize, 3usize, 8usize), (6, 2, 9), (10, 1, 5)] {
		let p = problem::<T>(m, nz, nc, 2, 7);
		let (mut r_full, mut y_full) = (p.packed.clone(), p.b.clone());
		reduce(&p, 0, &mut r_full, &mut y_full);
		let mut splits = vec![0, 1, m / 2, m - 1, m];
		splits.extend([nc.saturating_sub(1), nc, nc + 1].map(|s| s.min(m)));
		for m1 in splits {
			let (mut r, mut y) = (p.packed.clone(), p.b.clone());
			// Stage one sees only the first m1 rows.
			let _ = qr_in_place(
				r.as_mut().submatrix_mut(0, 0, m1, nz),
				&p.offsets[..m1],
				nc,
				y.as_mut().submatrix_mut(0, 0, m1, 2),
				0,
				Par::Seq,
				MemStack::new(&mut []),
			);
			// Stage two appends the rest.
			reduce(&p, m1, &mut r, &mut y);
			core::assert!(r == r_full, "R differs for split {m1} (m={m})");
			core::assert!(y == y_full, "Q^H B differs for split {m1} (m={m})");
		}
	}
}
per_type!(
	appending_rows_equals_one_shot_reduction,
	append_matches_one_shot
);

fn rank_restored<R: RealField, T: ComplexField<Real = R>>() {
	// A = [[1,1,0],[0,0,0],[0,1,1],[0,1,2]]: the zero second row leaves R[1,1] = 0 after the
	// first two rows; the appended rows restore the rank.
	let rows = [
		(0usize, [1.0, 1.0]),
		(1, [0.0, 0.0]),
		(1, [1.0, 1.0]),
		(1, [1.0, 2.0]),
	];
	let offsets: Vec<usize> = rows.iter().map(|r| r.0).collect();
	let packed = Mat::from_fn(4, 2, |i, l| f::<T>(rows[i].1[l]));
	let b = Mat::from_fn(4, 1, |i, _| f::<T>(1.0 + i as f64));
	let (mut r, mut y) = (packed.clone(), b.clone());
	let first = |r: &mut Mat<T>, y: &mut Mat<T>| {
		let _ = qr_in_place(
			r.as_mut().submatrix_mut(0, 0, 2, 2),
			&offsets[..2],
			3,
			y.as_mut().submatrix_mut(0, 0, 2, 1),
			0,
			Par::Seq,
			MemStack::new(&mut []),
		);
	};
	first(&mut r, &mut y);
	let mut head = y.as_ref().subrows(0, 2).to_owned();
	let err = BandedQrRef::new(r.as_ref().subrows(0, 2), 3)
		.solve_in_place(head.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap_err();
	core::assert_eq!(err, BandedQrError::ZeroDiagonal { index: 1 });
	let p = Problem {
		packed,
		offsets,
		nc: 3,
		b,
	};
	reduce(&p, 2, &mut r, &mut y);
	solve(&r, 3, &mut y).unwrap();
	let a = densify(p.packed.as_ref(), &p.offsets, 3);
	let x = y.as_ref().subrows(0, 3).to_owned();
	let normal = a.adjoint() * (&a * &x - &p.b);
	core::assert!(normal.norm_l2() <= f::<R>(64.0) * eps::<R>());
}
per_type!(appended_rows_restore_lost_rank, rank_restored);

fn zero_diagonal<R: RealField, T: ComplexField<Real = R>>() {
	// (packed rows, offsets, nc, expected dense column)
	type Case = (&'static [[f64; 2]], &'static [usize], usize, usize);
	let cases: [Case; 5] = [
		// a zero row that no later row reaches: R[1, 1] = 0
		(
			&[[2.0, 1.0], [0.0, 0.0], [3.0, 1.0], [1.0, 1.0]],
			&[0, 1, 2, 2],
			4,
			1,
		),
		// zero diagonals in columns 1, 3 and 4: the first one is reported
		(
			&[[1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
			&[0, 1, 2, 3, 3],
			5,
			1,
		),
		// fewer rows than columns: column m has no row
		(&[[1.0, 1.0], [2.0, 1.0]], &[0, 1], 5, 2),
		// everything zero
		(&[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], &[0, 0, 1], 3, 0),
		// the last diagonal only
		(&[[1.0, 1.0], [1.0, 2.0], [0.0, 0.0]], &[0, 1, 1], 3, 2),
	];
	for (rows, offsets, nc, want) in cases {
		let m = rows.len();
		let mut r = Mat::from_fn(m, 2, |i, l| f::<T>(rows[i][l]));
		let mut y = Mat::from_fn(m, 3, |i, c| sample::<T>(i, c, 3));
		let p = Problem {
			packed: r.clone(),
			offsets: offsets.to_vec(),
			nc,
			b: y.clone(),
		};
		reduce(&p, 0, &mut r, &mut y);
		let before = y.clone();
		let got = solve(&r, nc, &mut y);
		core::assert_eq!(got, Err(BandedQrError::ZeroDiagonal { index: want }));
		core::assert!(y == before, "rhs was modified on error");
	}
}
per_type!(
	zero_diagonal_reports_dense_column_and_keeps_rhs,
	zero_diagonal
);

fn columns_independent<R: RealField, T: ComplexField<Real = R>>() {
	let (m, nz, nc, k) = (25, 3, 9, 5);
	let p = problem::<T>(m, nz, nc, k, 11);
	let (mut r, mut y) = (p.packed.clone(), p.b.clone());
	reduce(&p, 0, &mut r, &mut y);
	let mut all = y.clone();
	solve(&r, nc, &mut all).unwrap();
	for c in 0..k {
		let mut one_col = y.as_ref().subcols(c, 1).to_owned();
		solve(&r, nc, &mut one_col).unwrap();
		core::assert!(
			one_col.as_ref() == all.as_ref().subcols(c, 1),
			"column {c} depends on the other right-hand sides"
		);
	}
	// The same columns in reverse order, stored row-major and viewed back in order.
	let mut t = Mat::from_fn(k, m, |c, i| y[(i, k - 1 - c)].clone());
	BandedQrRef::new(r.as_ref(), nc)
		.solve_in_place(
			t.as_mut().transpose_mut().reverse_cols_mut(),
			Par::Seq,
			MemStack::new(&mut []),
		)
		.unwrap();
	let got = Mat::from_fn(m, k, |i, c| t[(k - 1 - c, i)].clone());
	let tol = f::<R>(8.0) * eps::<R>() * (all.norm_l2() + one::<R>());
	core::assert!((&got - &all).norm_l2() <= tol);
}
per_type!(
	solve_treats_columns_independently_on_any_view,
	columns_independent
);

fn row_major_storage<R: RealField, T: ComplexField<Real = R>>() {
	let (m, nz, nc, k) = (22, 4, 9, 2);
	let p = problem::<T>(m, nz, nc, k, 5);
	let (mut r, mut y) = (p.packed.clone(), p.b.clone());
	reduce(&p, 0, &mut r, &mut y);
	// The same packed matrix stored row-major.
	let mut rt = Mat::from_fn(nz, m, |l, i| p.packed[(i, l)].clone());
	let mut yt = Mat::from_fn(k, m, |c, i| p.b[(i, c)].clone());
	let _ = qr_in_place(
		rt.as_mut().transpose_mut(),
		&p.offsets,
		nc,
		yt.as_mut().transpose_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	// Contiguous rows take the SIMD rotation and strided rows the scalar one, which may differ
	// in the last bit (fused multiply-add), so this is a tolerance, not a bitwise, comparison.
	let r2 = Mat::from_fn(m, nz, |i, l| rt[(l, i)].clone());
	let tol = f::<R>(8.0) * eps::<R>() * f::<R>((m + nc) as f64);
	core::assert!((&r2 - &r).norm_l2() <= &tol * (r.norm_l2() + one::<R>()));
	let y2 = Mat::from_fn(m, k, |i, c| yt[(c, i)].clone());
	core::assert!((&y2 - &y).norm_l2() <= &tol * (y.norm_l2() + one::<R>()));
}
per_type!(
	row_major_storage_gives_the_same_reduction,
	row_major_storage
);

#[cfg(feature = "threadteam")]
fn team_matches_seq<R: RealField, T: ComplexField<Real = R>>() {
	let (m, nz, nc, k) = (80, 4, 24, 13);
	let p = problem::<T>(m, nz, nc, k, 21);
	let (mut r, mut y) = (p.packed.clone(), p.b.clone());
	reduce(&p, 0, &mut r, &mut y);
	let mut seq = y.clone();
	solve(&r, nc, &mut seq).unwrap();
	let (r2, y2, team) = crate::utils::team::with_team(4, |mut par| {
		let (mut r2, mut y2) = (p.packed.clone(), p.b.clone());
		let _ = qr_in_place(
			r2.as_mut(),
			&p.offsets,
			nc,
			y2.as_mut(),
			0,
			par.reborrow(),
			MemStack::new(&mut []),
		);
		let mut x = y2.clone();
		BandedQrRef::new(r2.as_ref(), nc)
			.solve_in_place(x.as_mut(), par, MemStack::new(&mut []))
			.unwrap();
		(r2, y2, x)
	});
	core::assert!(r2 == r && y2 == y, "team reduction differs bitwise");
	core::assert!(team == seq, "team solve differs bitwise");
}
#[cfg(feature = "threadteam")]
per_type!(team_and_sequential_agree_bitwise, team_matches_seq);

fn range_limits<R: RealField, T: ComplexField<Real = R>>() {
	// Scaling by a power of two near the range limits must not change R, up to rounding in the
	// rotations: squaring the entries would overflow or underflow, the scaled rotation must not.
	let (m, nz, nc, k) = (14, 3, 6, 2);
	let p = problem::<T>(m, nz, nc, k, 9);
	let (mut r0, mut y0) = (p.packed.clone(), p.b.clone());
	reduce(&p, 0, &mut r0, &mut y0);
	let two = f::<R>(2.0);
	// The smallest power of two whose square overflows, and the largest whose square
	// underflows below the smallest normal number.
	let mut big = one::<R>();
	while &big * &big <= max_positive::<R>() {
		big = &big * &two;
	}
	let mut small = one::<R>();
	while &small * &small >= min_positive::<R>() {
		small = &small / &two;
	}
	for pow in [big, small] {
		let scaled = Problem {
			packed: Mat::from_fn(m, nz, |i, l| p.packed[(i, l)].mul_real(&pow)),
			offsets: p.offsets.clone(),
			nc,
			b: Mat::from_fn(m, k, |i, c| p.b[(i, c)].mul_real(&pow)),
		};
		let (mut r, mut y) = (scaled.packed.clone(), scaled.b.clone());
		reduce(&scaled, 0, &mut r, &mut y);
		let back = Mat::from_fn(m, nz, |i, l| r[(i, l)].mul_real(&pow.recip()));
		let yb = Mat::from_fn(m, k, |i, c| y[(i, c)].mul_real(&pow.recip()));
		let tol = f::<R>(8.0) * eps::<R>() * f::<R>((m + nc) as f64);
		core::assert!(
			max_diff(back.as_ref(), r0.as_ref())
				<= &tol * (r0.norm_l2() + one::<R>()),
			"scale {pow:?}: R"
		);
		core::assert!(
			max_diff(yb.as_ref(), y0.as_ref())
				<= &tol * (y0.norm_l2() + one::<R>()),
			"scale {pow:?}: Q^H B"
		);
	}
}
per_type!(rotations_survive_scales_near_the_range_limits, range_limits);

#[test]
fn zero_sized_problems() {
	let mut r = Mat::<f64>::zeros(0, 0);
	let mut y = Mat::<f64>::zeros(0, 4);
	let qr = qr_in_place(
		r.as_mut(),
		&[],
		0,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	core::assert_eq!(
		qr.solve_in_place(y.as_mut(), Par::Seq, MemStack::new(&mut [])),
		Ok(())
	);
}

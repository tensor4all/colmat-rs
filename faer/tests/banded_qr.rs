//! Public contract of `linalg::qr::banded` (tensor4all/colmat-rs#406).
//!
//! The reference data in `fixtures/banded_qr_reference/banded_qr.txt` comes from SciPy 1.16.3
//! (`qr_reduce` / `fpback` of `make_lsq_spline`, plus LAPACK `?GEQRF` / `?GELS` through
//! `scipy.linalg.lapack`); `generate.py` next to it reproduces it.
//!
//! Tolerances. A Givens QR is backward stable (Higham, *Accuracy and Stability of Numerical
//! Algorithms*, 2nd ed., Thm 19.10): the computed `R` and `Q^H B` are the exact ones of
//! `A + E`, `B + F` with `||E||_F <= gamma * ||A||_F`, `||F||_F <= gamma * ||B||_F`, where
//! `gamma = c * eps * (m + nc)`: a column meets at most `m + nc` rotations. All three comparisons
//! below use that `gamma`:
//!
//! * `R` and `Q^H B` against another backward stable QR differ by `gamma * kappa(A) * ||A||_F`
//!   (first order perturbation of `R`, Sun 1991), after removing the row phases;
//! * the least-squares solution differs by `gamma * kappa * (||x|| + kappa * ||res|| / ||A||)`;
//! * the tail rows of `Q^H B` carry only the residual norm, which differs by
//!   `gamma * (||A|| ||x|| + ||B||)`.
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::qr::banded::{self, BandedQrError, BandedQrRef};
use colmat::reborrow::*;
use colmat::traits::ComplexField;
use colmat::traits::ext::*;
use colmat::traits::math_utils::*;
use colmat::{Mat, MatRef, Par, c64, mat};
use std::collections::HashMap;

/// `c` in `gamma = c * eps * (m + nc)`; see the module documentation.
const C_BACKWARD: f64 = 4.0;

struct Block {
	rows: usize,
	cols: usize,
	values: Vec<(f64, f64)>,
}
struct Case {
	name: String,
	complex: bool,
	m: usize,
	nz: usize,
	nc: usize,
	k: usize,
	blocks: HashMap<String, Block>,
}

fn parse() -> Vec<Case> {
	let text = include_str!("fixtures/banded_qr_reference/banded_qr.txt");
	let mut tokens = text
		.lines()
		.filter(|line| !line.starts_with('#'))
		.flat_map(|line| line.split_whitespace());
	let mut cases = Vec::new();
	while let Some(token) = tokens.next() {
		assert_eq!(token, "case");
		let name = tokens.next().unwrap().to_string();
		let complex = tokens.next().unwrap() == "c64";
		let mut dims = [0usize; 4];
		for dim in &mut dims {
			*dim = tokens.next().unwrap().parse().unwrap();
		}
		let mut blocks = HashMap::new();
		loop {
			let block = tokens.next().unwrap();
			if block == "end" {
				break;
			}
			let rows: usize = tokens.next().unwrap().parse().unwrap();
			let cols: usize = tokens.next().unwrap().parse().unwrap();
			let wide = complex && !matches!(block, "offsets" | "cond");
			let mut next =
				|| -> f64 { tokens.next().unwrap().parse().unwrap() };
			let values = (0..rows * cols)
				.map(|_| (next(), if wide { next() } else { 0.0 }))
				.collect();
			blocks.insert(block.to_string(), Block { rows, cols, values });
		}
		cases.push(Case {
			name,
			complex,
			m: dims[0],
			nz: dims[1],
			nc: dims[2],
			k: dims[3],
			blocks,
		});
	}
	cases
}

impl Case {
	fn mat<T: ComplexField<Real = f64>>(
		&self,
		name: &str,
		lift: fn(f64, f64) -> T,
	) -> Mat<T> {
		let b = &self.blocks[name];
		Mat::from_fn(b.rows, b.cols, |i, j| {
			let (re, im) = b.values[i * b.cols + j];
			lift(re, im)
		})
	}
	fn offsets(&self) -> Vec<usize> {
		self.blocks["offsets"]
			.values
			.iter()
			.map(|&(v, _)| v as usize)
			.collect()
	}
	fn cond(&self) -> f64 {
		self.blocks["cond"].values[0].0
	}
}

fn dense<T: ComplexField>(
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

/// The leading rows of the packed `R` as a dense upper trapezoid, checking the documented
/// layout: nothing below the diagonal, nothing past column `nc`, nothing in rows `>= nc`.
fn dense_r<T: ComplexField>(packed: MatRef<'_, T>, nc: usize) -> Mat<T> {
	let m = packed.nrows();
	let mut r = Mat::zeros(m.min(nc), nc);
	for j in 0..m {
		for l in 0..packed.ncols() {
			if j < nc && j + l < nc {
				r[(j, j + l)] = packed[(j, l)].clone();
			} else {
				assert!(
					packed[(j, l)] == zero(),
					"packed R entry ({j}, {l}) lies outside the matrix and must be zero"
				);
			}
		}
	}
	r
}

/// Multiplies row `j` of `r` by the conjugate phase of `r[(j, j)]`, so the diagonal is real and
/// positive.
fn rephase<T: ComplexField<Real = f64>>(r: MatRef<'_, T>) -> Mat<T> {
	let mut r2 = r.to_owned();
	for j in 0..r.nrows() {
		let d = r[(j, j)].clone();
		let phase = d.conj().mul_real(&d.abs().recip());
		for c in 0..r2.ncols() {
			r2[(j, c)] = &r2[(j, c)] * &phase;
		}
	}
	r2
}

fn max_abs_diff<T: ComplexField<Real = f64>>(
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
) -> f64 {
	assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
	let mut worst = 0.0f64;
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			worst = worst.max((&a[(i, j)] - &b[(i, j)]).abs());
		}
	}
	worst
}

fn run_case<T: ComplexField<Real = f64>>(
	case: &Case,
	lift: fn(f64, f64) -> T,
) -> f64 {
	let (m, nz, nc, k) = (case.m, case.nz, case.nc, case.k);
	let offsets = case.offsets();
	let packed = case.mat("packed", lift);
	let rhs = case.mat("rhs", lift);
	let a = dense(packed.as_ref(), &offsets, nc);
	let kappa = case.cond();
	let eps = eps::<f64>();
	let gamma = C_BACKWARD * eps * (m + nc) as f64;
	let norm_a = a.norm_l2();
	let norm_b = rhs.norm_l2();
	let mut worst = 0.0f64;
	let mut record = |name: &str, err: f64, bound: f64| {
		let ratio = err / bound;
		assert!(
			err <= bound,
			"{}: {name}: error {err:e} exceeds bound {bound:e}",
			case.name
		);
		worst = worst.max(ratio);
	};

	let mut r = packed.clone();
	let mut y = rhs.clone();
	let mut stack = MemBuffer::new(banded::qr_in_place_scratch());
	let _ = banded::qr_in_place(
		r.as_mut(),
		&offsets,
		nc,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut stack),
	);
	let r_dense = dense_r(r.as_ref(), nc);
	let top = m.min(nc);

	// R against ?GEQRF, up to row phases.
	let r_ref = case.mat("r_lapack", lift);
	let r_n = rephase(r_dense.as_ref());
	let r_ref_n = rephase(r_ref.as_ref());
	record(
		"R vs ?GEQRF",
		max_abs_diff(r_n.as_ref(), r_ref_n.as_ref()),
		gamma * kappa.max(1.0) * norm_a,
	);
	// The cond-free backward checks: R^H R = A^H A and R^H y = A^H B.
	let gram = r_dense.adjoint() * &r_dense;
	record(
		"R^H R vs A^H A",
		(gram - a.adjoint() * &a).norm_l2(),
		gamma * norm_a * norm_a,
	);
	let y_top = y.as_ref().subrows(0, top);
	record(
		"R^H y vs A^H B",
		(r_dense.adjoint() * y_top - a.adjoint() * &rhs).norm_l2(),
		gamma * norm_a * norm_b,
	);
	for c in 0..k {
		let (mut got, mut want) = (0.0f64, 0.0f64);
		for i in 0..m {
			got += y[(i, c)].abs2();
			want += rhs[(i, c)].abs2();
		}
		record(
			"column norm of Q^H b",
			(got.sqrt() - want.sqrt()).abs(),
			gamma * want.sqrt(),
		);
	}

	if m >= nc {
		let handle = BandedQrRef::new(r.as_ref(), nc);
		let mut x = y.clone();
		handle
			.solve_in_place(
				x.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					banded::solve_in_place_scratch(),
				)),
			)
			.unwrap();
		let x = x.as_ref().subrows(0, nc).to_owned();
		let residual = &a * &x - &rhs;
		let x_ref = case.mat("x_lapack", lift);
		let bound = gamma
			* kappa * (x_ref.norm_l2()
			+ kappa * residual.norm_l2() / norm_a);
		record(
			"x vs ?GELS",
			max_abs_diff(x.as_ref(), x_ref.as_ref()),
			bound,
		);
		record(
			"normal equations",
			(a.adjoint() * &residual).norm_l2(),
			gamma * norm_a * (norm_a * x.norm_l2() + norm_b),
		);
		if !case.complex && case.blocks.contains_key("scipy_r") {
			// SciPy's `qr_reduce` and `fpback`: same packed layout, rows differ by a sign.
			let sr = case.mat::<T>("scipy_r", lift);
			let sy = case.mat::<T>("scipy_y", lift);
			let sx = case.mat::<T>("scipy_x", lift);
			let sign = |j: usize| {
				if j < nc && r[(j, 0)].real() < 0.0 {
					-1.0
				} else {
					1.0
				}
			};
			let mut err_r = 0.0f64;
			let mut err_y = 0.0f64;
			for j in 0..m {
				let (s_mine, s_scipy) = (
					sign(j),
					if j < nc && sr[(j, 0)].real() < 0.0 {
						-1.0
					} else {
						1.0
					},
				);
				for l in 0..nz {
					err_r = err_r.max(
						(&r[(j, l)] * &from_f64::<T>(s_mine)
							- &sr[(j, l)] * &from_f64::<T>(s_scipy))
							.abs(),
					);
				}
				if j < nc {
					for c in 0..k {
						err_y = err_y.max(
							(&y[(j, c)] * &from_f64::<T>(s_mine)
								- &sy[(j, c)] * &from_f64::<T>(s_scipy))
								.abs(),
						);
					}
				}
			}
			record(
				"packed R vs SciPy qr_reduce",
				err_r,
				gamma * kappa.max(1.0) * norm_a,
			);
			record(
				"Q^H b head vs SciPy qr_reduce",
				err_y,
				gamma * kappa.max(1.0) * norm_b,
			);
			for c in 0..k {
				let (mut got, mut want) = (0.0f64, 0.0f64);
				for i in nc..m {
					got += y[(i, c)].abs2();
					want += sy[(i, c)].abs2();
				}
				record(
					"residual rows vs SciPy qr_reduce",
					(got.sqrt() - want.sqrt()).abs(),
					gamma * (norm_a * x.norm_l2() + norm_b),
				);
			}
			record(
				"x vs SciPy fpback",
				max_abs_diff(x.as_ref(), sx.as_ref()),
				bound,
			);
		}
	}
	worst
}

#[test]
fn reduction_and_solution_match_scipy_and_lapack_fixtures() {
	let cases = parse();
	assert_eq!(cases.len(), 11);
	let mut worst = 0.0f64;
	for case in &cases {
		let ratio = if case.complex {
			run_case::<c64>(case, c64::new)
		} else {
			run_case::<f64>(case, |re, _| re)
		};
		eprintln!(
			"banded_qr fixture {:<28} worst error/bound {ratio:.3e}",
			case.name
		);
		worst = worst.max(ratio);
	}
	eprintln!("banded_qr fixtures worst error/bound {worst:.3e}");
}

#[test]
fn small_exact_example() {
	// 3-4-5 triangle: one column, two rows.
	let mut r: Mat<f64> = mat![[3.0], [4.0]];
	let mut y = mat![[3.0], [4.0]];
	let _ = banded::qr_in_place(
		r.as_mut(),
		&[0, 0],
		1,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	assert!((r[(0, 0)].abs() - 5.0f64).abs() <= 2.0 * f64::EPSILON * 5.0);
	assert_eq!(r[(1, 0)], 0.0);
	let mut x = y.clone();
	BandedQrRef::new(r.as_ref(), 1)
		.solve_in_place(x.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap();
	assert!((x[(0, 0)] - 1.0f64).abs() <= 4.0 * f64::EPSILON);
}

#[test]
fn zero_diagonal_names_the_dense_column_and_leaves_rhs_untouched() {
	// Row 1 is zero, so column 1 of R has a zero diagonal. The rows are packed in pairs
	// (nz = 2), and the error must name the dense column 1, not a packed row or column.
	let mut r = mat![[1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 2.0]];
	let offsets = [0, 1, 1, 1];
	let mut y = mat![[1.0], [2.0], [3.0], [4.0]];
	let qr = banded::qr_in_place(
		r.as_mut().submatrix_mut(0, 0, 2, 2),
		&offsets[..2],
		3,
		y.as_mut().submatrix_mut(0, 0, 2, 1),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	let before = y.clone();
	let mut rhs = y.as_mut().submatrix_mut(0, 0, 2, 1);
	let err = qr
		.solve_in_place(rhs.rb_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap_err();
	assert_eq!(err, BandedQrError::ZeroDiagonal { index: 1 });
	assert_eq!(
		y, before,
		"the right-hand side must not be modified on error"
	);
	assert!(err.to_string().contains('1'));

	// Appending the remaining rows restores the rank: the reduction itself never fails.
	let qr = banded::qr_in_place(
		r.as_mut(),
		&offsets,
		3,
		y.as_mut(),
		2,
		Par::Seq,
		MemStack::new(&mut []),
	);
	qr.solve_in_place(y.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap();
	// A = [[1,1,0],[0,0,0],[0,1,1],[0,1,2]], b = [1,2,3,4]: normal equations
	// A^H A x = A^H b with x = (a, b, c) give the exact solution below.
	let a = mat![
		[1.0, 1.0, 0.0],
		[0.0, 0.0, 0.0],
		[0.0, 1.0, 1.0],
		[0.0, 1.0, 2.0]
	];
	let b = mat![[1.0], [2.0], [3.0], [4.0]];
	let x = y.as_ref().subrows(0, 3).to_owned();
	let normal = a.adjoint() * (&a * &x - &b);
	assert!(normal.norm_l2() <= 64.0 * f64::EPSILON);
}

#[test]
fn solve_handle_from_reduced_storage_is_reusable() {
	let mut r = mat![[2.0, 1.0], [1.0, 3.0], [0.5, 0.25]];
	let offsets = [0, 0, 0];
	let mut y = mat![[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]];
	let _ = banded::qr_in_place(
		r.as_mut(),
		&offsets,
		2,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	let handle = BandedQrRef::new(r.as_ref(), 2);
	let (mut a, mut b) = (y.clone(), y.clone());
	handle
		.solve_in_place(a.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap();
	handle
		.solve_in_place(b.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap();
	assert_eq!(a, b);
	// Rows past `nc` carry the residual and are not touched by the solve.
	assert_eq!(a.as_ref().row(2), y.as_ref().row(2));
}

#[test]
fn empty_problems() {
	let mut r = Mat::<f64>::zeros(0, 0);
	let mut y = Mat::<f64>::zeros(0, 3);
	let qr = banded::qr_in_place(
		r.as_mut(),
		&[],
		0,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	qr.solve_in_place(y.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap();
	// No RHS columns.
	let mut r = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
	let mut y = Mat::<f64>::zeros(3, 0);
	let qr = banded::qr_in_place(
		r.as_mut(),
		&[0, 0, 0],
		2,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	qr.solve_in_place(y.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap();
	// More columns than rows: the first column without a row has a zero diagonal.
	let mut r = Mat::<f64>::zeros(0, 1);
	let mut y = Mat::<f64>::zeros(0, 1);
	let qr = banded::qr_in_place(
		r.as_mut(),
		&[],
		2,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	assert_eq!(
		qr.solve_in_place(y.as_mut(), Par::Seq, MemStack::new(&mut [])),
		Err(BandedQrError::ZeroDiagonal { index: 0 })
	);
}

#[test]
#[should_panic(expected = "offsets must not decrease")]
fn rejects_decreasing_offsets() {
	let mut r = Mat::<f64>::zeros(3, 1);
	let mut y = Mat::<f64>::zeros(3, 1);
	let _ = banded::qr_in_place(
		r.as_mut(),
		&[0, 2, 1],
		3,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

#[test]
#[should_panic(expected = "offsets must not decrease")]
fn rejects_decreasing_offsets_within_the_appended_rows() {
	let mut r = Mat::<f64>::zeros(5, 1);
	let mut y = Mat::<f64>::zeros(5, 1);
	let _ = banded::qr_in_place(
		r.as_mut(),
		&[0, 1, 0, 1, 0],
		4,
		y.as_mut(),
		2,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

/// The offsets may drop at `start_row`: `R` and `Q^H B` are then still those of all rows.
///
/// `R^H R = A^H A` and `R^H (Q^H B)[..nc] = A^H B` hold to first order within
/// `2 gamma ||A||_F^2` and `2 gamma ||A||_F ||B||_F` (the backward errors of the module
/// documentation).
#[test]
fn appended_rows_may_start_left_of_the_previous_row() {
	let (nz, nc, k) = (3usize, 6usize, 2usize);
	// the appended rows start at row 4 (before `R` has `nc` rows) and at row 9
	for (first, appended) in [
		(vec![0, 1, 2, 3], vec![0, 0, 1, 2, 3, 3]),
		(vec![0, 0, 1, 1, 2, 2, 3, 3, 3], vec![0, 1, 3]),
	] {
		let m1 = first.len();
		let offsets = [first, appended].concat();
		let m = offsets.len();
		assert!(offsets[m1] < offsets[m1 - 1]);
		let value = |i: usize, j: usize| {
			c64::new(
				((i * 7 + j * 5 + 3) % 11) as f64 - 4.5,
				((i * 3 + j * 8 + 1) % 13) as f64 - 6.5,
			)
		};
		let packed = Mat::from_fn(m, nz, value);
		let b = Mat::from_fn(m, k, |i, j| value(j + 2, i));
		let a = dense(packed.as_ref(), &offsets, nc);
		let (mut r, mut y) = (packed.clone(), b.clone());
		let _ = banded::qr_in_place(
			r.as_mut().submatrix_mut(0, 0, m1, nz),
			&offsets[..m1],
			nc,
			y.as_mut().submatrix_mut(0, 0, m1, k),
			0,
			Par::Seq,
			MemStack::new(&mut []),
		);
		let _ = banded::qr_in_place(
			r.as_mut(),
			&offsets,
			nc,
			y.as_mut(),
			m1,
			Par::Seq,
			MemStack::new(&mut []),
		);
		let upper = dense_r(r.as_ref(), nc);
		let top = y.as_ref().subrows(0, nc);
		let gamma = C_BACKWARD * f64::EPSILON * (m + nc) as f64;
		let (norm_a, norm_b) = (a.norm_l2(), b.norm_l2());
		let gram = (upper.adjoint() * &upper - a.adjoint() * &a).norm_l2();
		assert!(gram <= 2.0 * gamma * norm_a * norm_a, "{gram:e}");
		let moment = (upper.adjoint() * top - a.adjoint() * &b).norm_l2();
		assert!(moment <= 2.0 * gamma * norm_a * norm_b, "{moment:e}");
	}
}

#[test]
#[should_panic(expected = "band exceeds the matrix")]
fn rejects_band_past_last_column() {
	let mut r = Mat::<f64>::zeros(3, 2);
	let mut y = Mat::<f64>::zeros(3, 1);
	let _ = banded::qr_in_place(
		r.as_mut(),
		&[0, 1, 2],
		3,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

#[test]
#[should_panic(expected = "offsets[i] <= i")]
fn rejects_offset_right_of_the_diagonal() {
	let mut r = Mat::<f64>::zeros(3, 1);
	let mut y = Mat::<f64>::zeros(3, 1);
	let _ = banded::qr_in_place(
		r.as_mut(),
		&[0, 2, 2],
		3,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

#[test]
#[should_panic(expected = "start_row")]
fn rejects_start_row_past_the_end() {
	let mut r = Mat::<f64>::zeros(2, 1);
	let mut y = Mat::<f64>::zeros(2, 1);
	let _ = banded::qr_in_place(
		r.as_mut(),
		&[0, 1],
		2,
		y.as_mut(),
		3,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

#[test]
#[should_panic(expected = "rhs")]
fn rejects_rhs_with_the_wrong_row_count() {
	let mut r = Mat::<f64>::zeros(3, 1);
	let mut y = Mat::<f64>::zeros(2, 1);
	let _ = banded::qr_in_place(
		r.as_mut(),
		&[0, 1, 2],
		3,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
}

#[cfg(feature = "threadteam")]
#[test]
fn team_solve_is_bitwise_equal_to_sequential() {
	let (m, nz, nc, k) = (60usize, 4usize, 20usize, 9usize);
	let mut offsets = vec![0usize; m];
	for i in 1..m {
		offsets[i] = (offsets[i - 1] + i % 2).min(i).min(nc - nz);
	}
	let r0 = Mat::from_fn(m, nz, |i, j| {
		((i * 7 + j * 13 + 3) % 17) as f64 * 0.25 - 2.0 + (i == j) as u8 as f64
	});
	let y0 =
		Mat::from_fn(m, k, |i, j| ((i * 5 + j * 11 + 1) % 13) as f64 - 6.0);
	let mut r = r0.clone();
	let mut y = y0.clone();
	let qr = banded::qr_in_place(
		r.as_mut(),
		&offsets,
		nc,
		y.as_mut(),
		0,
		Par::Seq,
		MemStack::new(&mut []),
	);
	let mut seq = y.clone();
	qr.solve_in_place(seq.as_mut(), Par::Seq, MemStack::new(&mut []))
		.unwrap();
	let team = colmat::team::with_team(4, |par| {
		let mut x = y.clone();
		qr.solve_in_place(x.as_mut(), par, MemStack::new(&mut []))
			.unwrap();
		x
	});
	assert_eq!(seq, team);
	// The reduction takes a team too and gives the same bits.
	let (mut r2, mut y2) = (r0.clone(), y0.clone());
	colmat::team::with_team(4, |par| {
		let _ = banded::qr_in_place(
			r2.as_mut(),
			&offsets,
			nc,
			y2.as_mut(),
			0,
			par,
			MemStack::new(&mut []),
		);
	});
	assert_eq!(r2, r);
	assert_eq!(y2, y);
}

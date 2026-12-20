//! Public mixed-domain `c64 x f64 -> c64` products, checked as a downstream crate (colmat-rs#416).
#![cfg(feature = "std")]

use colmat::linalg::matmul::{MixedGemmDestination, mixed_matmul};
use colmat::prelude::{Reborrow, ReborrowMut};
use colmat::traits::math_utils::{abs, add, mul, sub, zero};
use colmat::traits::{ComplexConj, Conjugate};
use colmat::{Accum, Mat, MatMut, MatRef, Par, c64, fx128};

fn q(value: f64) -> fx128 {
	fx128::from_f64(value)
}

fn value(i: usize, j: usize, seed: usize) -> f64 {
	((i * 7 + j * 11 + seed * 13) % 19) as f64 * 0.1 - 2.25
}

trait LhsView: Conjugate<Canonical = c64> + Copy + Send + Sync + 'static {
	fn view(a: MatRef<'_, c64>) -> MatRef<'_, Self>;
}

impl LhsView for c64 {
	fn view(a: MatRef<'_, c64>) -> MatRef<'_, Self> {
		a
	}
}

impl LhsView for ComplexConj<f64> {
	fn view(a: MatRef<'_, c64>) -> MatRef<'_, Self> {
		a.conjugate()
	}
}

#[derive(Clone, Copy)]
struct Q {
	re: fx128,
	im: fx128,
}

fn q_from(value: c64) -> Q {
	Q {
		re: q(value.re),
		im: q(value.im),
	}
}

fn q_add(a: Q, b: Q) -> Q {
	Q {
		re: add(&a.re, &b.re),
		im: add(&a.im, &b.im),
	}
}

fn q_neg(a: fx128) -> fx128 {
	sub(&zero::<fx128>(), &a)
}

fn q_mul(a: Q, b: Q) -> Q {
	Q {
		re: sub(&mul(&a.re, &b.re), &mul(&a.im, &b.im)),
		im: add(&mul(&a.re, &b.im), &mul(&a.im, &b.re)),
	}
}

fn reference<Lhs: LhsView>(
	old_dst: MatRef<'_, c64>,
	lhs: MatRef<'_, Lhs>,
	rhs: MatRef<'_, f64>,
	accum: Accum,
	alpha: c64,
) -> (Mat<Q>, Mat<fx128>, Mat<fx128>) {
	let m = old_dst.nrows();
	let n = old_dst.ncols();
	let k = lhs.ncols();
	let conj = !Lhs::IS_CANONICAL;
	let lhs = lhs.canonical();
	let mut want = Vec::with_capacity(m * n);
	let mut scale_re = Mat::<fx128>::zeros(m, n);
	let mut scale_im = Mat::<fx128>::zeros(m, n);
	for j in 0..n {
		for i in 0..m {
			let mut sum_re = zero::<fx128>();
			let mut sum_im = zero::<fx128>();
			let mut abs_sum_re = zero::<fx128>();
			let mut abs_sum_im = zero::<fx128>();
			for p in 0..k {
				let a = q_from(lhs[(i, p)]);
				let b = q(rhs[(p, j)]);
				let are = mul(&a.re, &b);
				let aim = mul(&a.im, &b);
				sum_re = add(&sum_re, &are);
				sum_im = add(&sum_im, &aim);
				abs_sum_re = add(&abs_sum_re, &abs(&are));
				abs_sum_im = add(&abs_sum_im, &abs(&aim));
			}
			let mut product = Q {
				re: sum_re,
				im: if conj { q_neg(sum_im) } else { sum_im },
			};
			product = q_mul(q_from(alpha), product);
			let old = q_from(old_dst[(i, j)]);
			let out = match accum {
				Accum::Replace => product,
				Accum::Add => q_add(old, product),
			};
			want.push(out);
			let ar = q(alpha.re.abs());
			let ai = q(alpha.im.abs());
			let mut sr = add(&mul(&ar, &abs_sum_re), &mul(&ai, &abs_sum_im));
			let mut si = add(&mul(&ar, &abs_sum_im), &mul(&ai, &abs_sum_re));
			if accum == Accum::Add {
				sr = add(&sr, &q(old_dst[(i, j)].re.abs()));
				si = add(&si, &q(old_dst[(i, j)].im.abs()));
			}
			scale_re[(i, j)] = sr;
			scale_im[(i, j)] = si;
		}
	}
	(
		Mat::from_fn(m, n, |i, j| want[j * m + i]),
		scale_re,
		scale_im,
	)
}

#[allow(clippy::too_many_arguments)]
fn assert_close<Lhs: LhsView>(
	got: MatRef<'_, c64>,
	want: &Mat<Q>,
	scale_re: MatRef<'_, fx128>,
	scale_im: MatRef<'_, fx128>,
	k: usize,
	context: &str,
) where
	c64: MixedGemmDestination<Lhs, f64>,
{
	for j in 0..got.ncols() {
		for i in 0..got.nrows() {
			let tol_re = 512.0
				* k.max(1) as f64
				* f64::EPSILON
				* scale_re[(i, j)].0.max(1.0);
			let tol_im = 512.0
				* k.max(1) as f64
				* f64::EPSILON
				* scale_im[(i, j)].0.max(1.0);
			let err_re = abs(&sub(&q(got[(i, j)].re), &want[(i, j)].re));
			let err_im = abs(&sub(&q(got[(i, j)].im), &want[(i, j)].im));
			assert!(
				err_re.0 <= tol_re,
				"{context} real at ({i}, {j}): error={} tolerance={tol_re:e}",
				err_re.0,
			);
			assert!(
				err_im.0 <= tol_im,
				"{context} imag at ({i}, {j}): error={} tolerance={tol_im:e}",
				err_im.0,
			);
		}
	}
}

fn row_major<T: colmat::traits::ComplexField>(src: MatRef<'_, T>) -> Mat<T> {
	src.transpose().to_owned()
}

#[derive(Clone, Copy, Debug)]
enum Layout {
	ColMajor,
	RowMajor,
	Reversed,
}

#[allow(clippy::too_many_arguments)]
fn check_case<Lhs: LhsView>(
	m: usize,
	k: usize,
	n: usize,
	layout: Layout,
	accum: Accum,
	alpha: c64,
	mut par: Par,
) where
	c64: MixedGemmDestination<Lhs, f64>,
{
	let lhs = Mat::<c64>::from_fn(m, k, |i, j| {
		c64::new(value(i, j, 5), value(i, j, 9))
	});
	let rhs = Mat::<f64>::from_fn(k, n, |i, j| value(i, j, 7));
	let dst0 = Mat::<c64>::from_fn(m, n, |i, j| {
		if accum == Accum::Add {
			c64::new(value(i, j, 3), value(i, j, 4))
		} else {
			c64::new(f64::NAN, f64::NAN)
		}
	});

	let (lhs_s, rhs_s, mut dst_s);
	let (lhs_v, rhs_v, mut dst_v): (
		MatRef<'_, Lhs>,
		MatRef<'_, f64>,
		MatMut<'_, c64>,
	) = match layout {
		Layout::ColMajor => {
			dst_s = dst0;
			(Lhs::view(lhs.as_ref()), rhs.as_ref(), dst_s.as_mut())
		},
		Layout::RowMajor => {
			lhs_s = row_major(lhs.as_ref());
			rhs_s = row_major(rhs.as_ref());
			dst_s = row_major(dst0.as_ref());
			(
				Lhs::view(lhs_s.transpose()),
				rhs_s.transpose(),
				dst_s.as_mut().transpose_mut(),
			)
		},
		Layout::Reversed => {
			dst_s = dst0;
			(
				Lhs::view(lhs.as_ref().reverse_rows().reverse_cols()),
				rhs.as_ref().reverse_rows().reverse_cols(),
				dst_s.as_mut().reverse_rows_mut().reverse_cols_mut(),
			)
		},
	};
	let old_dst = dst_v.rb().to_owned();
	let (want, scale_re, scale_im) =
		reference(old_dst.as_ref(), lhs_v, rhs_v, accum, alpha);
	mixed_matmul(dst_v.rb_mut(), accum, lhs_v, rhs_v, alpha, par.reborrow());
	assert_close::<Lhs>(
		dst_v.rb(),
		&want,
		scale_re.as_ref(),
		scale_im.as_ref(),
		k,
		&format!(
			"{m}x{k}x{n} {layout:?} {accum:?} alpha={alpha:?} {} {par:?}",
			Lhs::IS_CANONICAL
		),
	);
}

fn check_pair<Lhs: LhsView>(mut par: Par, team: bool)
where
	c64: MixedGemmDestination<Lhs, f64>,
{
	let ordinary = [
		(0, 3, 2),
		(2, 3, 0),
		(1, 0, 1),
		(1, 1, 1),
		(3, 2, 4),
		(1, 17, 4),
		(4, 17, 1),
		(5, 33, 7),
		(17, 19, 18),
		(7, 1031, 5),
	];
	let team_shape = [(64, 131, 64)];
	let shapes = if team { &team_shape[..] } else { &ordinary[..] };
	let layouts = &[Layout::ColMajor, Layout::RowMajor, Layout::Reversed][..];
	let alphas = [
		c64::new(0.0, 0.0),
		c64::new(1.0, 0.0),
		c64::new(0.75, -0.5),
	];
	for &(m, k, n) in shapes {
		for &layout in layouts {
			for accum in [Accum::Replace, Accum::Add] {
				for alpha in alphas {
					check_case::<Lhs>(
						m,
						k,
						n,
						layout,
						accum,
						alpha,
						par.reborrow(),
					);
				}
			}
		}
	}
}

#[test]
fn c64_f64_matches_the_fx128_oracle() {
	check_pair::<c64>(Par::Seq, false);
}

#[test]
fn conjugated_c64_f64_matches_the_fx128_oracle() {
	check_pair::<ComplexConj<f64>>(Par::Seq, false);
}

#[cfg(feature = "threadteam")]
#[test]
fn c64_f64_pairs_match_the_fx128_oracle_on_a_team() {
	use colmat::utils::team::stats;
	stats::enable(true);
	let _ = stats::take();
	colmat::team::with_team(4, |mut par| {
		check_pair::<c64>(par.reborrow(), true);
		check_pair::<ComplexConj<f64>>(par, true);
	});
	let stats = stats::take();
	stats::enable(false);
	assert!(
		stats.gemm_tiled > 0,
		"the team path did not dispatch any output tile: {stats:?}"
	);
}

#[test]
fn c64_conjugation_keeps_the_real_operand_untouched() {
	let lhs = Mat::from_fn(1, 1, |_, _| c64::new(1.0, 2.0));
	let rhs = Mat::from_fn(1, 1, |_, _| 3.0_f64);
	for (conj, expected) in [
		(false, c64::new(3.0, 6.0)),
		(true, c64::new(3.0, -6.0)),
	] {
		let mut dst = Mat::<c64>::zeros(1, 1);
		if conj {
			mixed_matmul(
				&mut dst,
				Accum::Replace,
				lhs.as_ref().conjugate(),
				&rhs,
				c64::new(0.5, 0.25),
				Par::Seq,
			);
		} else {
			mixed_matmul(
				&mut dst,
				Accum::Replace,
				lhs.as_ref(),
				&rhs,
				c64::new(0.5, 0.25),
				Par::Seq,
			);
		}
		let want = c64::new(0.5, 0.25) * expected;
		assert!((dst[(0, 0)] - want).norm() < 1e-12);
	}
}

#[test]
fn shape_panics_happen_before_output_mutation() {
	let lhs = Mat::<c64>::zeros(2, 3);
	let rhs = Mat::<f64>::zeros(4, 5);
	let mut dst = Mat::<c64>::from_fn(2, 5, |_, _| c64::new(-777.0, 123.0));
	let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
		mixed_matmul(
			&mut dst,
			Accum::Replace,
			lhs.as_ref().conjugate(),
			&rhs,
			c64::new(1.0, 0.0),
			Par::Seq,
		);
	}));
	assert!(result.is_err());
	assert!(
		dst.as_ref().col_iter().all(|col| col
			.iter()
			.all(|&x| x == c64::new(-777.0, 123.0)))
	);
}

#[test]
fn strided_destination_guards_are_unchanged() {
	let lhs = Mat::<c64>::from_fn(3, 4, |i, j| {
		c64::new(value(i, j, 5), value(i, j, 9))
	});
	let rhs = Mat::<f64>::from_fn(4, 2, |i, j| value(i, j, 7));
	let mut dst = Mat::<c64>::from_fn(3, 4, |i, j| {
		if j % 2 == 0 {
			c64::new(value(i, j / 2, 3), value(i, j / 2, 4))
		} else {
			c64::new(-777.0, 123.0)
		}
	});
	let before = dst.clone();
	let view = dst.as_mut().subcols_mut(0, 3);
	let view = unsafe {
		MatMut::from_raw_parts_mut(
			view.as_ptr_mut(),
			3,
			2,
			view.row_stride(),
			2 * view.col_stride(),
		)
	};
	mixed_matmul(
		view,
		Accum::Add,
		lhs.as_ref().conjugate(),
		&rhs,
		c64::new(1.25, -0.4),
		Par::Seq,
	);
	for j in 0..4 {
		for i in 0..3 {
			if j % 2 == 1 {
				assert_eq!(dst[(i, j)], before[(i, j)]);
			}
		}
	}
}

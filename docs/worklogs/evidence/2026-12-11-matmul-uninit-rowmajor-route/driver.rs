//! Driver for `results.md`: `colmat` as a plain dependency (`colmat = { path = "..." }`, one binary),
//! built with `cargo build --release` and run under `taskset`, argument 1 = team width (1 -> `Par::Seq`).
//! The path was `../colmat-pre388` (a detached worktree at `cf4d9752`) for the before column and the
//! `colmat-rs` checkout at this branch's head for the after column.
//!
//! tenferro-rs#3039 reproduction on colmat: `O^T x` (row-major lhs, n == 1) against the
//! vector-first `x^T O` (m == 1) and the plain column-major `O y` (n == 1).
//!
//! Both entries of `matmul` are measured: the uninit one that tenferro's `dot_general` fuses to,
//! and the ordinary `matmul_with_conj`. Each shape is run at 1T (`Par::Seq`) and 4T (a team).

use colmat::linalg::matmul::{matmul_with_conj, matmul_with_conj_uninit};
use colmat::{Conj, Mat, MatUninitMut, Par};
use core::mem::MaybeUninit;
use std::time::Instant;

fn median_ms(mut f: impl FnMut()) -> f64 {
	f();
	let mut v: Vec<f64> = (0..21)
		.map(|_| {
			let t = Instant::now();
			f();
			t.elapsed().as_secs_f64() * 1e3
		})
		.collect();
	v.sort_by(f64::total_cmp);
	v[10]
}

fn vals(n: usize, seed: usize) -> Vec<f64> {
	(0..n)
		.map(|k| {
			let x = (k.wrapping_mul(2_654_435_761).wrapping_add(seed * 40_503)) % 1009;
			x as f64 / 503.0 - 1.0
		})
		.collect()
}

/// `O^T x`: row-major lhs (`row_stride = c`, `col_stride = 1`), `n == 1`, contiguous rhs.
fn ot_x(o: &Mat<f64>, x: &Mat<f64>, par: Par<'_>) -> Vec<f64> {
	let s = o.ncols();
	let mut buf = vec![MaybeUninit::<f64>::uninit(); s];
	let out = matmul_with_conj_uninit(
		MatUninitMut::from_column_major_slice_mut(&mut buf, s, 1),
		o.as_ref().transpose(),
		Conj::No,
		x.as_ref(),
		Conj::No,
		1.0,
		par,
	);
	(0..s).map(|i| out[(i, 0)]).collect()
}

/// `O^T x` through the ordinary (initialized) entry, `Accum::Replace`.
fn ot_x_init(o: &Mat<f64>, x: &Mat<f64>, par: Par<'_>) -> Vec<f64> {
	let s = o.ncols();
	let mut dst = Mat::<f64>::zeros(s, 1);
	matmul_with_conj(
		dst.as_mut(),
		colmat::Accum::Replace,
		o.as_ref().transpose(),
		Conj::No,
		x.as_ref(),
		Conj::No,
		1.0,
		par,
	);
	(0..s).map(|i| dst[(i, 0)]).collect()
}

/// `x^T O`: `m == 1`, the fast form of the same product.
fn xt_o(o: &Mat<f64>, x: &Mat<f64>, par: Par<'_>) -> Vec<f64> {
	let s = o.ncols();
	let mut buf = vec![MaybeUninit::<f64>::uninit(); s];
	let out = matmul_with_conj_uninit(
		MatUninitMut::from_column_major_slice_mut(&mut buf, 1, s),
		x.as_ref().transpose(),
		Conj::No,
		o.as_ref(),
		Conj::No,
		1.0,
		par,
	);
	(0..s).map(|j| out[(0, j)]).collect()
}

/// `O y`: column-major lhs, `n == 1` (the plain column-major reference).
fn o_y(o: &Mat<f64>, y: &Mat<f64>, par: Par<'_>) -> Vec<f64> {
	let c = o.nrows();
	let mut buf = vec![MaybeUninit::<f64>::uninit(); c];
	let out = matmul_with_conj_uninit(
		MatUninitMut::from_column_major_slice_mut(&mut buf, c, 1),
		o.as_ref(),
		Conj::No,
		y.as_ref(),
		Conj::No,
		1.0,
		par,
	);
	(0..c).map(|i| out[(i, 0)]).collect()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
	a.iter()
		.zip(b)
		.fold(0.0f64, |m, (u, v)| m.max((u - v).abs()))
}

fn bits_eq(a: &[f64], b: &[f64]) -> (usize, usize) {
	(
		a.iter().zip(b).filter(|(u, v)| u.to_bits() == v.to_bits()).count(),
		a.len(),
	)
}

fn shapes() -> Vec<(usize, usize)> {
	vec![(388, 300), (1000, 2000), (3000, 300), (3000, 6000)]
}

fn run_one(o: &Mat<f64>, x: &Mat<f64>, y: &Mat<f64>, par: &mut Par<'_>) -> (f64, f64, f64, f64) {
	let a = median_ms(|| {
		std::hint::black_box(ot_x(o, x, par.reborrow()));
	});
	let ai = median_ms(|| {
		std::hint::black_box(ot_x_init(o, x, par.reborrow()));
	});
	let b = median_ms(|| {
		std::hint::black_box(xt_o(o, x, par.reborrow()));
	});
	let c = median_ms(|| {
		std::hint::black_box(o_y(o, y, par.reborrow()));
	});
	(a, ai, b, c)
}

fn main() {
	let threads: usize = std::env::args()
		.nth(1)
		.and_then(|s| s.parse().ok())
		.unwrap_or(1);
	let label = std::env::args().nth(2).unwrap_or_else(|| "run".into());
	println!("# {label}: {threads}T, median of 21 after one warm-up");
	println!("shape | Ot_x uninit us | Ot_x init us | xt_O us | O_y us | uninit/xtO | uninit/Oy | init/xtO | bits-eq uninit-vs-xtO | maxdiff");
	for (c, s) in shapes() {
		let o = Mat::<f64>::from_fn(c, s, |i, j| {
			let k = j * c + i;
			let v = (k.wrapping_mul(2_654_435_761).wrapping_add(7)) % 1009;
			v as f64 / 503.0 - 1.0
		});
		let x = Mat::<f64>::from_fn(c, 1, |i, _| vals(c, 3)[i]);
		let y = Mat::<f64>::from_fn(s, 1, |i, _| vals(s, 11)[i]);
		let (a, ai, b, cc) = if threads == 1 {
			let mut par = Par::Seq;
			run_one(&o, &x, &y, &mut par)
		} else {
			colmat::team::with_team(threads, |mut par| {
				run_one(&o, &x, &y, &mut par)
			})
		};
		let u = ot_x(&o, &x, Par::Seq);
		let v = xt_o(&o, &x, Par::Seq);
		let (eq, tot) = bits_eq(&u, &v);
		println!(
			"({c}, {s}) | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2} | {eq}/{tot} | {:.1e}",
			a * 1e3,
			ai * 1e3,
			b * 1e3,
			cc * 1e3,
			a / b,
			a / cc,
			ai / b,
			max_abs_diff(&u, &v)
		);
	}
}

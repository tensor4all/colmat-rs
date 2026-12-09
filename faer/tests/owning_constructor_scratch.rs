//! #121: owning dense constructors accept caller-provided scratch via
//! `*_scratch` / `*_with_scratch`, sharing the same implementation as the
//! canonical `new` constructors while avoiding per-call temporary workspace
//! allocations.
#![cfg(all(feature = "std", feature = "linalg"))]

use colmat::dyn_stack::{MemBuffer, MemStack, StackReq};
use colmat::linalg::solvers::{
	ColPivQr, DenseSolveCore, Eigen, FullPivLu, GeneralizedEigen, Lblt, Ldlt,
	Llt, LltError, PartialPivLu, Qr, SelfAdjointEigen, Solve, Svd,
};
use colmat::traits::math_utils::*;
use colmat::traits::{ComplexField, RealField};
use colmat::{Mat, MatRef, Par, ParShape, Side, c32, c64};
use num_complex::Complex;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Counting;

thread_local! {
	static COUNTING: Cell<bool> = const { Cell::new(false) };
	static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
	let _ = COUNTING.try_with(|c| {
		if c.get() {
			let _ = ALLOCATIONS.try_with(|a| a.set(a.get() + 1));
		}
	});
}

unsafe impl GlobalAlloc for Counting {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		count();
		unsafe { System.alloc(layout) }
	}

	unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
		count();
		unsafe { System.alloc_zeroed(layout) }
	}

	unsafe fn realloc(
		&self,
		ptr: *mut u8,
		layout: Layout,
		new_size: usize,
	) -> *mut u8 {
		count();
		unsafe { System.realloc(ptr, layout, new_size) }
	}

	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		unsafe { System.dealloc(ptr, layout) }
	}
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Counts allocations during `f`, keeping output destruction outside the
/// counted interval.
fn count_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
	ALLOCATIONS.with(|a| a.set(0));
	COUNTING.with(|c| c.set(true));
	let out = f();
	COUNTING.with(|c| c.set(false));
	let n = ALLOCATIONS.with(|a| a.get());
	(out, n)
}

fn sample(i: usize, j: usize, seed: u64) -> f64 {
	let mut s = (i as u64 + 1)
		.wrapping_mul(0x9E37_79B9_7F4A_7C15)
		.wrapping_add((j as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
		.wrapping_add(seed.wrapping_mul(0x94D0_49BB_1331_11EB));
	s ^= s >> 31;
	s = s.wrapping_mul(0xD6E8_FEB8_6659_FD93);
	s ^= s >> 32;
	((s >> 11) as f64 / (1u64 << 52) as f64) - 1.0
}

trait TestScalar: ComplexField {
	fn make(re: f64, im: f64) -> Self;
	fn tol_scale() -> f64;
}

impl TestScalar for f32 {
	fn make(re: f64, _im: f64) -> Self {
		re as f32
	}

	fn tol_scale() -> f64 {
		1e-4
	}
}

impl TestScalar for f64 {
	fn make(re: f64, _im: f64) -> Self {
		re
	}

	fn tol_scale() -> f64 {
		1e-11
	}
}

impl TestScalar for c32 {
	fn make(re: f64, im: f64) -> Self {
		c32::new(re as f32, im as f32)
	}

	fn tol_scale() -> f64 {
		1e-4
	}
}

impl TestScalar for c64 {
	fn make(re: f64, im: f64) -> Self {
		c64::new(re, im)
	}

	fn tol_scale() -> f64 {
		1e-11
	}
}

fn spd_matrix<T: TestScalar>(n: usize, seed: u64) -> Mat<T> {
	let g = Mat::<T>::from_fn(n, n, |i, j| {
		T::make(sample(i, j, seed), sample(i, j, seed + 100))
	});
	let mut a = &g * g.adjoint();
	let shift = from_f64::<T>((n as f64) + 2.0);
	for i in 0..n {
		a[(i, i)] = add(&a[(i, i)], &shift);
	}
	a
}

fn hermitian_matrix<T: TestScalar>(n: usize, seed: u64) -> Mat<T> {
	let g = Mat::<T>::from_fn(n, n, |i, j| {
		T::make(sample(i, j, seed), sample(i, j, seed + 200))
	});
	let mut a = &g + g.adjoint();
	for i in 0..n {
		let diag = from_f64::<T>(if i % 2 == 0 { 1.5 } else { -1.25 });
		a[(i, i)] = add(&a[(i, i)], &diag);
	}
	a
}

fn general_matrix<T: TestScalar>(m: usize, n: usize, seed: u64) -> Mat<T> {
	Mat::<T>::from_fn(m, n, |i, j| {
		let diag = if i == j { 3.0 } else { 0.0 };
		T::make(sample(i, j, seed) + diag, sample(i, j, seed + 300))
	})
}

fn max_diff<T: ComplexField>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> T::Real {
	(a - b).norm_max()
}

fn tol<T: TestScalar>(scale: f64, norm: T::Real) -> T::Real {
	let base = from_f64::<T::Real>(T::tol_scale() * scale);
	let floor = from_f64::<T::Real>(T::tol_scale());
	add(&mul(&base, &norm), &floor)
}

fn run_with_pars(mut f: impl FnMut(Par<'_>)) {
	f(Par::Seq);
	#[cfg(feature = "threadteam")]
	colmat::team::with_team(2, f);
}

fn check_llt<T: TestScalar>(mut par: Par<'_>) {
	let par_shape = par.shape();
	for n in [0usize, 1, 3, 32, 65] {
		let a = spd_matrix::<T>(n, 11);
		let a_rm_storage = a.transpose().to_owned();
		let a_rm = a_rm_storage.transpose();
		let req = Llt::<T>::new_scratch(n, par_shape);
		let mut mem = MemBuffer::new(req);

		for side in [Side::Lower, Side::Upper] {
			// Column-major, row-major, and conjugated views
			for view in [a.as_ref(), a_rm] {
				let expected = Llt::new(view, side, par.reborrow()).unwrap();
				let got = Llt::new_with_scratch(
					view,
					side,
					par.reborrow(),
					MemStack::new(&mut mem),
				)
				.unwrap();
				assert_eq!(got.L(), expected.L());
				let recon = got.L() * got.L().adjoint();
				let err = max_diff(recon.as_ref(), a.as_ref());
				assert!(err <= tol::<T>((n + 1) as f64, a.norm_max()));
			}

			// Conjugated view
			let expected_conj =
				Llt::new(a.conjugate(), side, par.reborrow()).unwrap();
			let got_conj = Llt::new_with_scratch(
				a.conjugate(),
				side,
				par.reborrow(),
				MemStack::new(&mut mem),
			)
			.unwrap();
			assert_eq!(got_conj.L(), expected_conj.L());
			let a_conj = a.conjugate().to_owned();
			let recon = got_conj.L() * got_conj.L().adjoint();
			assert!(
				max_diff(recon.as_ref(), a_conj.as_ref())
					<= tol::<T>((n + 1) as f64, a_conj.norm_max())
			);

			// Solve check
			if n > 0 {
				let rhs = general_matrix::<T>(n, 2, 17);
				let f = Llt::new_with_scratch(
					a.as_ref(),
					side,
					par.reborrow(),
					MemStack::new(&mut mem),
				)
				.unwrap();
				let x = f.solve(&rhs, par.reborrow());
				let res = max_diff((&a * &x).as_ref(), rhs.as_ref());
				assert!(
					res <= tol::<T>(
						((n + 1) * 4) as f64,
						mul(&a.norm_max(), &x.norm_max())
					)
				);
			}
		}

		// Nonpositive pivot error parity
		if n >= 3 {
			let mut bad = a.clone();
			bad[(2, 2)] = from_f64::<T>(-1.0);
			let e1 = Llt::new(bad.as_ref(), Side::Lower, par.reborrow());
			let e2 = Llt::new_with_scratch(
				bad.as_ref(),
				Side::Lower,
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			let LltError::NonPositivePivot { index: i1 } = e1.unwrap_err();
			let LltError::NonPositivePivot { index: i2 } = e2.unwrap_err();
			assert_eq!(i1, i2);
		}
	}
}

#[test]
fn llt_with_scratch_four_scalars() {
	run_with_pars(|mut par| {
		check_llt::<f32>(par.reborrow());
		check_llt::<f64>(par.reborrow());
		check_llt::<c32>(par.reborrow());
		check_llt::<c64>(par.reborrow());
	});
}

fn check_other_solvers<T: TestScalar>(mut par: Par<'_>) {
	let par_shape = par.shape();

	// LDLT and LBLT
	for n in [0usize, 1, 12] {
		let a_spd = spd_matrix::<T>(n, 21);
		let a_herm = hermitian_matrix::<T>(n, 22);
		let mut mem_ldlt = MemBuffer::new(Ldlt::<T>::new_scratch(n, par_shape));
		let mut mem_lblt = MemBuffer::new(Lblt::<T>::new_scratch(n, par_shape));
		for side in [Side::Lower, Side::Upper] {
			let exp = Ldlt::new(a_spd.as_ref(), side, par.reborrow()).unwrap();
			let got = Ldlt::new_with_scratch(
				a_spd.as_ref(),
				side,
				par.reborrow(),
				MemStack::new(&mut mem_ldlt),
			)
			.unwrap();
			assert_eq!(got.L(), exp.L());
			assert_eq!(got.D().column_vector(), exp.D().column_vector());
			let recon = got.reconstruct(par.reborrow());
			assert!(
				max_diff(recon.as_ref(), a_spd.as_ref())
					<= tol::<T>((n + 1) as f64, a_spd.norm_max())
			);

			let exp_c =
				Ldlt::new(a_spd.conjugate(), side, par.reborrow()).unwrap();
			let got_c = Ldlt::new_with_scratch(
				a_spd.conjugate(),
				side,
				par.reborrow(),
				MemStack::new(&mut mem_ldlt),
			)
			.unwrap();
			assert_eq!(got_c.L(), exp_c.L());

			let exp = Lblt::new(a_herm.as_ref(), side, par.reborrow());
			let got = Lblt::new_with_scratch(
				a_herm.as_ref(),
				side,
				par.reborrow(),
				MemStack::new(&mut mem_lblt),
			);
			assert_eq!(got.L(), exp.L());
			assert_eq!(got.P().arrays(), exp.P().arrays());
			let recon = got.reconstruct(par.reborrow());
			assert!(
				max_diff(recon.as_ref(), a_herm.as_ref())
					<= tol::<T>((n + 1) as f64, a_herm.norm_max())
			);
		}
	}

	// PartialPivLu, FullPivLu, Qr, ColPivQr, Svd (full + thin)
	for &(m, n) in &[(0usize, 0usize), (1, 1), (9, 6), (6, 9), (8, 8), (64, 16)]
	{
		let a = general_matrix::<T>(m, n, 31);

		// PartialPivLu
		{
			let req = PartialPivLu::<T>::new_scratch(m, n, par_shape);
			assert_eq!(
				req,
				PartialPivLu::<T>::factor_into_scratch(m, n, par_shape)
			);
			let mut mem = MemBuffer::new(req);
			let exp = PartialPivLu::new(a.as_ref(), par.reborrow());
			let got = PartialPivLu::new_with_scratch(
				a.as_ref(),
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			assert_eq!(got.L(), exp.L());
			assert_eq!(got.U(), exp.U());
			assert_eq!(got.P().arrays(), exp.P().arrays());

			let mut reused = PartialPivLu::empty();
			reused.factor_into_with_scratch(
				a.conjugate(),
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			let exp_c = PartialPivLu::new(a.conjugate(), par.reborrow());
			assert_eq!(reused.L(), exp_c.L());
			assert_eq!(reused.U(), exp_c.U());
		}

		// FullPivLu
		{
			let mut mem =
				MemBuffer::new(FullPivLu::<T>::new_scratch(m, n, par_shape));
			let exp = FullPivLu::new(a.as_ref(), par.reborrow());
			let got = FullPivLu::new_with_scratch(
				a.as_ref(),
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			assert_eq!(got.L(), exp.L());
			assert_eq!(got.U(), exp.U());
			assert_eq!(got.P().arrays(), exp.P().arrays());
			assert_eq!(got.Q().arrays(), exp.Q().arrays());
		}

		// Qr (covers small_tall policy at 64x16 too)
		{
			let mut mem = MemBuffer::new(Qr::<T>::new_scratch(m, n, par_shape));
			let exp = Qr::new(a.as_ref(), par.reborrow());
			let got = Qr::new_with_scratch(
				a.as_ref(),
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			assert_eq!(got.Q_basis(), exp.Q_basis());
			assert_eq!(got.Q_coeff(), exp.Q_coeff());
			assert_eq!(got.R(), exp.R());
		}

		// ColPivQr
		{
			let mut mem =
				MemBuffer::new(ColPivQr::<T>::new_scratch(m, n, par_shape));
			let exp = ColPivQr::new(a.as_ref(), par.reborrow());
			let got = ColPivQr::new_with_scratch(
				a.as_ref(),
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			assert_eq!(got.Q_basis(), exp.Q_basis());
			assert_eq!(got.Q_coeff(), exp.Q_coeff());
			assert_eq!(got.R(), exp.R());
			assert_eq!(got.P().arrays(), exp.P().arrays());
		}

		// Svd (full and thin)
		if m <= 16 && n <= 16 {
			let mut mem_full =
				MemBuffer::new(Svd::<T>::new_scratch(m, n, par_shape));
			let exp = Svd::new(a.as_ref(), par.reborrow()).unwrap();
			let got = Svd::new_with_scratch(
				a.as_ref(),
				par.reborrow(),
				MemStack::new(&mut mem_full),
			)
			.unwrap();
			assert_eq!(got.U(), exp.U());
			assert_eq!(got.V(), exp.V());
			assert_eq!(got.S().column_vector(), exp.S().column_vector());
			let recon = got.reconstruct(par.reborrow());
			assert!(
				max_diff(recon.as_ref(), a.as_ref())
					<= tol::<T>((m + n + 1) as f64, a.norm_max())
			);

			let mut mem_thin =
				MemBuffer::new(Svd::<T>::new_thin_scratch(m, n, par_shape));
			let exp_t = Svd::new_thin(a.conjugate(), par.reborrow()).unwrap();
			let got_t = Svd::new_thin_with_scratch(
				a.conjugate(),
				par.reborrow(),
				MemStack::new(&mut mem_thin),
			)
			.unwrap();
			assert_eq!(got_t.U(), exp_t.U());
			assert_eq!(got_t.V(), exp_t.V());
			assert_eq!(got_t.S().column_vector(), exp_t.S().column_vector());
			let a_conj = a.conjugate().to_owned();
			let recon_t = got_t.reconstruct(par.reborrow());
			assert!(
				max_diff(recon_t.as_ref(), a_conj.as_ref())
					<= tol::<T>((m + n + 1) as f64, a_conj.norm_max())
			);
		}
	}

	// SelfAdjointEigen
	for n in [0usize, 1, 12] {
		let a = hermitian_matrix::<T>(n, 41);
		let a_rm_storage = a.transpose().to_owned();
		let a_rm = a_rm_storage.transpose();
		let mut mem =
			MemBuffer::new(SelfAdjointEigen::<T>::new_scratch(n, par_shape));
		for side in [Side::Lower, Side::Upper] {
			for view in [a.as_ref(), a_rm] {
				let exp =
					SelfAdjointEigen::new(view, side, par.reborrow()).unwrap();
				let got = SelfAdjointEigen::new_with_scratch(
					view,
					side,
					par.reborrow(),
					MemStack::new(&mut mem),
				)
				.unwrap();
				assert_eq!(got.U(), exp.U());
				assert_eq!(got.S().column_vector(), exp.S().column_vector());
				let recon = got.reconstruct(par.reborrow());
				assert!(
					max_diff(recon.as_ref(), a.as_ref())
						<= tol::<T>((n + 1) as f64, a.norm_max())
				);
			}
			let exp_c =
				SelfAdjointEigen::new(a.conjugate(), side, par.reborrow())
					.unwrap();
			let got_c = SelfAdjointEigen::new_with_scratch(
				a.conjugate(),
				side,
				par.reborrow(),
				MemStack::new(&mut mem),
			)
			.unwrap();
			assert_eq!(got_c.U(), exp_c.U());
			assert_eq!(got_c.S().column_vector(), exp_c.S().column_vector());
		}
	}
}

fn check_eigen_and_geigen<R: RealField + TestScalar>(mut par: Par<'_>)
where
	Complex<R>: TestScalar,
{
	let par_shape = par.shape();
	for n in [0usize, 1, 10] {
		// Real Eigen
		let a_re = general_matrix::<R>(n, n, 51);
		let mut mem =
			MemBuffer::new(Eigen::<R>::new_from_real_scratch(n, par_shape));
		let exp = Eigen::new_from_real(a_re.as_ref(), par.reborrow()).unwrap();
		let got = Eigen::new_from_real_with_scratch(
			a_re.as_ref(),
			par.reborrow(),
			MemStack::new(&mut mem),
		)
		.unwrap();
		assert_eq!(got.U(), exp.U());
		assert_eq!(got.S().column_vector(), exp.S().column_vector());

		// Complex Eigen (+ conjugated)
		let a_cx = general_matrix::<Complex<R>>(n, n, 52);
		let mut mem_cx = MemBuffer::new(Eigen::<R>::new_scratch(n, par_shape));
		let exp = Eigen::new(a_cx.as_ref(), par.reborrow()).unwrap();
		let got = Eigen::new_with_scratch(
			a_cx.as_ref(),
			par.reborrow(),
			MemStack::new(&mut mem_cx),
		)
		.unwrap();
		assert_eq!(got.U(), exp.U());
		assert_eq!(got.S().column_vector(), exp.S().column_vector());

		let exp_c = Eigen::new(a_cx.conjugate(), par.reborrow()).unwrap();
		let got_c = Eigen::new_with_scratch(
			a_cx.conjugate(),
			par.reborrow(),
			MemStack::new(&mut mem_cx),
		)
		.unwrap();
		assert_eq!(got_c.U(), exp_c.U());
		assert_eq!(got_c.S().column_vector(), exp_c.S().column_vector());

		// Real GeneralizedEigen
		let b_re = general_matrix::<R>(n, n, 53);
		let mut mem_gre = MemBuffer::new(
			GeneralizedEigen::<R>::new_from_real_scratch(n, par_shape),
		);
		let exp = GeneralizedEigen::new_from_real(
			a_re.as_ref(),
			b_re.as_ref(),
			par.reborrow(),
		)
		.unwrap();
		let got = GeneralizedEigen::new_from_real_with_scratch(
			a_re.as_ref(),
			b_re.as_ref(),
			par.reborrow(),
			MemStack::new(&mut mem_gre),
		)
		.unwrap();
		assert_eq!(got.U(), exp.U());
		assert_eq!(got.S_a().column_vector(), exp.S_a().column_vector());
		assert_eq!(got.S_b().column_vector(), exp.S_b().column_vector());

		// Complex GeneralizedEigen (+ conjugated)
		let b_cx = general_matrix::<Complex<R>>(n, n, 54);
		let mut mem_gcx =
			MemBuffer::new(GeneralizedEigen::<R>::new_scratch(n, par_shape));
		let exp =
			GeneralizedEigen::new(a_cx.as_ref(), b_cx.as_ref(), par.reborrow())
				.unwrap();
		let got = GeneralizedEigen::new_with_scratch(
			a_cx.as_ref(),
			b_cx.as_ref(),
			par.reborrow(),
			MemStack::new(&mut mem_gcx),
		)
		.unwrap();
		assert_eq!(got.U(), exp.U());
		assert_eq!(got.S_a().column_vector(), exp.S_a().column_vector());
		assert_eq!(got.S_b().column_vector(), exp.S_b().column_vector());

		let exp_c = GeneralizedEigen::new(
			a_cx.conjugate(),
			b_cx.conjugate(),
			par.reborrow(),
		)
		.unwrap();
		let got_c = GeneralizedEigen::new_with_scratch(
			a_cx.conjugate(),
			b_cx.conjugate(),
			par.reborrow(),
			MemStack::new(&mut mem_gcx),
		)
		.unwrap();
		assert_eq!(got_c.U(), exp_c.U());
		assert_eq!(got_c.S_a().column_vector(), exp_c.S_a().column_vector());
		assert_eq!(got_c.S_b().column_vector(), exp_c.S_b().column_vector());
	}
}

#[test]
fn all_owning_constructors_with_scratch_parity() {
	run_with_pars(|mut par| {
		check_other_solvers::<f32>(par.reborrow());
		check_other_solvers::<f64>(par.reborrow());
		check_other_solvers::<c32>(par.reborrow());
		check_other_solvers::<c64>(par.reborrow());
		check_eigen_and_geigen::<f32>(par.reborrow());
		check_eigen_and_geigen::<f64>(par.reborrow());
	});
}

fn check_allocations_scalar<T: TestScalar>() {
	// LLT: 2 -> 1 allocations on warmed n=32 Seq (only owning L allocates)
	{
		let n = 32;
		let a = spd_matrix::<T>(n, 71);
		let mut mem = MemBuffer::new(Llt::<T>::new_scratch(n, ParShape::Seq));
		let _ = Llt::new(a.as_ref(), Side::Lower, Par::Seq).unwrap();
		let _ = Llt::new_with_scratch(
			a.as_ref(),
			Side::Lower,
			Par::Seq,
			MemStack::new(&mut mem),
		)
		.unwrap();
		let (f_new, alloc_new) = count_allocations(|| {
			Llt::new(a.as_ref(), Side::Lower, Par::Seq).unwrap()
		});
		let (f_ws, alloc_ws) = count_allocations(|| {
			Llt::new_with_scratch(
				a.as_ref(),
				Side::Lower,
				Par::Seq,
				MemStack::new(&mut mem),
			)
			.unwrap()
		});
		assert_eq!(f_new.L(), f_ws.L());
		assert_eq!(
			alloc_new, 2,
			"Llt::new allocates factor + internal scratch"
		);
		assert_eq!(
			alloc_ws, 1,
			"Llt::new_with_scratch allocates only factor L"
		);
	}

	// LDLT: 3 -> 2 allocations (owning L and D)
	{
		let n = 32;
		let a = spd_matrix::<T>(n, 72);
		let mut mem = MemBuffer::new(Ldlt::<T>::new_scratch(n, ParShape::Seq));
		let _ = Ldlt::new_with_scratch(
			a.as_ref(),
			Side::Lower,
			Par::Seq,
			MemStack::new(&mut mem),
		)
		.unwrap();
		let (_f_new, alloc_new) = count_allocations(|| {
			Ldlt::new(a.as_ref(), Side::Lower, Par::Seq).unwrap()
		});
		let (_f_ws, alloc_ws) = count_allocations(|| {
			Ldlt::new_with_scratch(
				a.as_ref(),
				Side::Lower,
				Par::Seq,
				MemStack::new(&mut mem),
			)
			.unwrap()
		});
		assert_eq!(alloc_new, 3);
		assert_eq!(alloc_ws, 2);
	}

	// PartialPivLu::factor_into_with_scratch: 1 -> 0 allocations on reused buffer
	{
		let n = 32;
		let a = general_matrix::<T>(n, n, 73);
		let mut mem = MemBuffer::new(PartialPivLu::<T>::factor_into_scratch(
			n,
			n,
			ParShape::Seq,
		));
		let mut lu = PartialPivLu::new(a.as_ref(), Par::Seq);
		let (_, alloc_fi) = count_allocations(|| {
			lu.factor_into(a.as_ref(), Par::Seq);
		});
		let (_, alloc_ws) = count_allocations(|| {
			lu.factor_into_with_scratch(
				a.as_ref(),
				Par::Seq,
				MemStack::new(&mut mem),
			);
		});
		assert_eq!(alloc_fi, 1);
		assert_eq!(alloc_ws, 0);
	}

	// SVD (full and thin): 4 -> 3 allocations (owning U, V, S)
	{
		let (m, n) = (16, 12);
		let a = general_matrix::<T>(m, n, 74);
		let mut mem_full =
			MemBuffer::new(Svd::<T>::new_scratch(m, n, ParShape::Seq));
		let mut mem_thin =
			MemBuffer::new(Svd::<T>::new_thin_scratch(m, n, ParShape::Seq));
		let _ = Svd::new_with_scratch(
			a.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem_full),
		)
		.unwrap();
		let _ = Svd::new_thin_with_scratch(
			a.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem_thin),
		)
		.unwrap();
		let (_f_new, alloc_new) =
			count_allocations(|| Svd::new(a.as_ref(), Par::Seq).unwrap());
		let (_f_ws, alloc_ws) = count_allocations(|| {
			Svd::new_with_scratch(
				a.as_ref(),
				Par::Seq,
				MemStack::new(&mut mem_full),
			)
			.unwrap()
		});
		assert_eq!(alloc_new, 4);
		assert_eq!(alloc_ws, 3);

		let (_ft_new, alloc_t_new) =
			count_allocations(|| Svd::new_thin(a.as_ref(), Par::Seq).unwrap());
		let (_ft_ws, alloc_t_ws) = count_allocations(|| {
			Svd::new_thin_with_scratch(
				a.as_ref(),
				Par::Seq,
				MemStack::new(&mut mem_thin),
			)
			.unwrap()
		});
		assert_eq!(alloc_t_new, 4);
		assert_eq!(alloc_t_ws, 3);
	}

	// SelfAdjointEigen: 3 -> 2 allocations (owning U, S)
	{
		let n = 16;
		let a = hermitian_matrix::<T>(n, 75);
		let mut mem = MemBuffer::new(SelfAdjointEigen::<T>::new_scratch(
			n,
			ParShape::Seq,
		));
		let _ = SelfAdjointEigen::new_with_scratch(
			a.as_ref(),
			Side::Lower,
			Par::Seq,
			MemStack::new(&mut mem),
		)
		.unwrap();
		let (_f_new, alloc_new) = count_allocations(|| {
			SelfAdjointEigen::new(a.as_ref(), Side::Lower, Par::Seq).unwrap()
		});
		let (_f_ws, alloc_ws) = count_allocations(|| {
			SelfAdjointEigen::new_with_scratch(
				a.as_ref(),
				Side::Lower,
				Par::Seq,
				MemStack::new(&mut mem),
			)
			.unwrap()
		});
		assert_eq!(alloc_new, 3);
		assert_eq!(alloc_ws, 2);
	}
}

#[test]
fn owning_constructors_allocation_counts() {
	check_allocations_scalar::<f32>();
	check_allocations_scalar::<f64>();
	check_allocations_scalar::<c32>();
	check_allocations_scalar::<c64>();

	// Eigen and GeneralizedEigen (real and complex)
	{
		let n = 12;
		let a_re = general_matrix::<f64>(n, n, 81);
		let b_re = general_matrix::<f64>(n, n, 82);
		let a_cx = general_matrix::<c64>(n, n, 83);
		let b_cx = general_matrix::<c64>(n, n, 84);

		let mut mem_er = MemBuffer::new(Eigen::<f64>::new_from_real_scratch(
			n,
			ParShape::Seq,
		));
		let _ = Eigen::new_from_real_with_scratch(
			a_re.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem_er),
		)
		.unwrap();
		let (_f, alloc_ws) = count_allocations(|| {
			Eigen::new_from_real_with_scratch(
				a_re.as_ref(),
				Par::Seq,
				MemStack::new(&mut mem_er),
			)
			.unwrap()
		});
		assert_eq!(
			alloc_ws, 2,
			"Eigen::new_from_real_with_scratch allocates only U and S"
		);

		let mut mem_ec =
			MemBuffer::new(Eigen::<f64>::new_scratch(n, ParShape::Seq));
		let _ = Eigen::new_with_scratch(
			a_cx.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem_ec),
		)
		.unwrap();
		let (_f, alloc_ws) = count_allocations(|| {
			Eigen::new_with_scratch(
				a_cx.as_ref(),
				Par::Seq,
				MemStack::new(&mut mem_ec),
			)
			.unwrap()
		});
		assert_eq!(
			alloc_ws, 2,
			"Eigen::new_with_scratch allocates only U and S"
		);

		let mut mem_gr = MemBuffer::new(
			GeneralizedEigen::<f64>::new_from_real_scratch(n, ParShape::Seq),
		);
		let _ = GeneralizedEigen::new_from_real_with_scratch(
			a_re.as_ref(),
			b_re.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem_gr),
		)
		.unwrap();
		let (_f, alloc_ws) = count_allocations(|| {
			GeneralizedEigen::new_from_real_with_scratch(
				a_re.as_ref(),
				b_re.as_ref(),
				Par::Seq,
				MemStack::new(&mut mem_gr),
			)
			.unwrap()
		});
		assert_eq!(
			alloc_ws, 3,
			"GeneralizedEigen::new_from_real_with_scratch allocates only U, S_a, S_b"
		);

		let mut mem_gc = MemBuffer::new(GeneralizedEigen::<f64>::new_scratch(
			n,
			ParShape::Seq,
		));
		let _ = GeneralizedEigen::new_with_scratch(
			a_cx.as_ref(),
			b_cx.as_ref(),
			Par::Seq,
			MemStack::new(&mut mem_gc),
		)
		.unwrap();
		let (_f, alloc_ws) = count_allocations(|| {
			GeneralizedEigen::new_with_scratch(
				a_cx.as_ref(),
				b_cx.as_ref(),
				Par::Seq,
				MemStack::new(&mut mem_gc),
			)
			.unwrap()
		});
		assert_eq!(
			alloc_ws, 3,
			"GeneralizedEigen::new_with_scratch allocates only U, S_a, S_b"
		);
	}
}

fn short_buffer(req: StackReq) -> MemBuffer {
	assert!(
		req.size_bytes() > 0,
		"expected non-empty scratch requirement for insufficient-scratch test"
	);
	MemBuffer::new(StackReq::new::<u8>(req.size_bytes() - 1))
}

#[test]
fn insufficient_scratch_panics_preflight() {
	let n = 16;
	let a_spd = spd_matrix::<f64>(n, 91);
	let a_gen = general_matrix::<f64>(n, n, 92);
	let b_gen = general_matrix::<f64>(n, n, 93);
	let a_cx = general_matrix::<c64>(n, n, 94);
	let b_cx = general_matrix::<c64>(n, n, 95);

	let mut buf = short_buffer(Llt::<f64>::new_scratch(n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Llt::new_with_scratch(
				a_spd.as_ref(),
				Side::Lower,
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf = short_buffer(Ldlt::<f64>::new_scratch(n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Ldlt::new_with_scratch(
				a_spd.as_ref(),
				Side::Lower,
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf = short_buffer(Lblt::<f64>::new_scratch(n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Lblt::new_with_scratch(
				a_spd.as_ref(),
				Side::Lower,
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf =
		short_buffer(PartialPivLu::<f64>::new_scratch(n, n, ParShape::Seq));
	let mut lu = PartialPivLu::new(a_gen.as_ref(), Par::Seq);
	let l_before = lu.L().to_owned();
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			lu.factor_into_with_scratch(
				b_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);
	// Preflight failed before modifying the existing factorization.
	assert_eq!(lu.L(), l_before.as_ref());

	let mut buf =
		short_buffer(FullPivLu::<f64>::new_scratch(n, n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = FullPivLu::new_with_scratch(
				a_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf = short_buffer(Qr::<f64>::new_scratch(n, n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Qr::new_with_scratch(
				a_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf =
		short_buffer(ColPivQr::<f64>::new_scratch(n, n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = ColPivQr::new_with_scratch(
				a_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf = short_buffer(Svd::<f64>::new_scratch(n, n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Svd::new_with_scratch(
				a_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf =
		short_buffer(Svd::<f64>::new_thin_scratch(n, n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Svd::new_thin_with_scratch(
				a_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf =
		short_buffer(SelfAdjointEigen::<f64>::new_scratch(n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = SelfAdjointEigen::new_with_scratch(
				a_spd.as_ref(),
				Side::Lower,
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf =
		short_buffer(Eigen::<f64>::new_from_real_scratch(n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Eigen::new_from_real_with_scratch(
				a_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf = short_buffer(Eigen::<f64>::new_scratch(n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = Eigen::new_with_scratch(
				a_cx.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf = short_buffer(GeneralizedEigen::<f64>::new_from_real_scratch(
		n,
		ParShape::Seq,
	));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = GeneralizedEigen::new_from_real_with_scratch(
				a_gen.as_ref(),
				b_gen.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);

	let mut buf =
		short_buffer(GeneralizedEigen::<f64>::new_scratch(n, ParShape::Seq));
	assert!(
		catch_unwind(AssertUnwindSafe(|| {
			let _ = GeneralizedEigen::new_with_scratch(
				a_cx.as_ref(),
				b_cx.as_ref(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}))
		.is_err()
	);
}

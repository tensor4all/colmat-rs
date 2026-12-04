use super::*;
use crate::{assert, debug_assert};
use linalg::matmul::matmul;
use linalg::{householder, qr};
/// algorithm parameters
#[derive(Copy, Clone, Debug)]
pub struct LsmrParams<T> {
	/// whether the initial guess is implicitly zero or not
	pub initial_guess: InitialGuessStatus,
	/// absolute tolerance for convergence testing
	pub abs_tolerance: T,
	/// relative tolerance for convergence testing
	pub rel_tolerance: T,
	/// maximum number of iterations
	pub max_iters: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: RealField> Default for LsmrParams<T> {
	#[inline]
	fn default() -> Self {
		Self {
			initial_guess: InitialGuessStatus::MaybeNonZero,
			abs_tolerance: zero(),
			rel_tolerance: eps::<T>() * from_f64::<T>(128.0),
			max_iters: usize::MAX,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
/// algorithm result
#[derive(Copy, Clone, Debug)]
pub struct LsmrInfo<T> {
	/// absolute residual at the final step (the preconditioned normal residual
	/// `||M^H A^H (A x - b)||`, whose estimate the iteration tracks)
	pub abs_residual: T,
	/// relative residual at the final step
	pub rel_residual: T,
	/// number of iterations executed by the algorithm
	pub iter_count: usize,
	/// whether the callback requested an early stop (not a convergence claim)
	pub stopped: bool,
	#[doc(hidden)]
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
/// algorithm error
#[derive(Copy, Clone, Debug)]
pub enum LsmrError<T> {
	/// convergence failure
	NoConvergence {
		/// absolute residual at the final step
		abs_residual: T,
		/// relative residual at the final step
		rel_residual: T,
	},
}
impl<T: core::fmt::Debug> core::fmt::Display for LsmrError<T> {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NoConvergence { .. } => f.write_str("LSMR did not converge"),
		}
	}
}
impl<T: core::fmt::Debug> core::error::Error for LsmrError<T> {}
/// The power of two nearest `x` (rounding to the nearer neighbour, so a value inside
/// `[1/sqrt(2), sqrt(2))` gives one), or one when `x` is zero or non-finite.
///
/// `f64::powi` and `log2` need `std`, so the exponent is counted by repeated exact
/// multiplication; this runs once per [`lsmr`] call.
fn pow2_near<T: RealField>(x: T) -> T {
	let two = from_f64::<T>(2.0);
	let half = from_f64::<T>(0.5);
	let one = one::<T>();
	if x == zero::<T>() || !x.is_finite() {
		return one;
	}
	// `m * 2^k` in `[1, 2)`, so `x` is `2^-k` times a mantissa in `[1, 2)`
	let mut m = x;
	let mut k = 0i32;
	while m >= two {
		m *= &half;
		k -= 1;
	}
	while m < one {
		m *= &two;
		k += 1;
	}
	let sqrt2 = &from_f64::<T>(core::f64::consts::SQRT_2);
	let e = if m >= *sqrt2 { 1 - k } else { -k };
	let base = if e >= 0 { two } else { half };
	let mut f = one;
	for _ in 0..e.unsigned_abs() {
		f *= &base;
	}
	f
}
/// computes the layout of required workspace for executing the lsmr
/// algorithm
pub fn lsmr_scratch<T: ComplexField>(
	right_precond: impl BiPrecond<T>,
	mat: impl BiLinOp<T>,
	rhs_ncols: usize,
	par: ParShape,
) -> StackReq {
	fn implementation<T: ComplexField>(
		M: &dyn BiPrecond<T>,
		A: &dyn BiLinOp<T>,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq {
		let m = A.nrows();
		let n = A.ncols();
		let mut k = rhs_ncols;
		assert!(k < isize::MAX as usize);
		if k > n {
			k = k.msrv_checked_next_multiple_of(n).unwrap();
		}
		assert!(k < isize::MAX as usize);
		let s = Ord::min(k, Ord::min(n, m));
		let mk = temp_mat_scratch::<T>(m, k);
		let nk = temp_mat_scratch::<T>(n, k);
		let ss = temp_mat_scratch::<T>(s, s);
		let ss2 = temp_mat_scratch::<T>(2 * s, 2 * s);
		let sk = temp_mat_scratch::<T>(s, k);
		let sk2 = temp_mat_scratch::<T>(2 * s, 2 * k);
		let ms_bs = qr::no_pivoting::factor::recommended_block_size::<T>(m, s);
		let ns_bs = qr::no_pivoting::factor::recommended_block_size::<T>(n, s);
		let ss_bs =
			qr::no_pivoting::factor::recommended_block_size::<T>(2 * s, 2 * s);
		let AT = A.transpose_apply_scratch(k, par);
		let A = A.apply_scratch(k, par);
		let MT = M.transpose_apply_in_place_scratch(k, par);
		let M = M.apply_in_place_scratch(k, par);
		let m_qr = StackReq::any_of(&[
			temp_mat_scratch::<T>(ms_bs, s),
			qr::no_pivoting::factor::qr_in_place_scratch::<T>(m, s, ms_bs, par, Default::default()),
			householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(m, ms_bs, s),
		]);
		let n_qr = StackReq::any_of(&[
			temp_mat_scratch::<T>(ns_bs, s),
			qr::no_pivoting::factor::qr_in_place_scratch::<T>(n, s, ns_bs, par, Default::default()),
			householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(n, ns_bs, s),
		]);
		let s_qr = StackReq::any_of(&[
			temp_mat_scratch::<T>(ss_bs, s),
			qr::no_pivoting::factor::qr_in_place_scratch::<T>(2 * s, 2 * s, ss_bs, par, Default::default()),
			householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(2 * s, ss_bs, 2 * s),
		]);
		StackReq::all_of(&[
			mk,
			nk,
			sk,
			sk,
			sk,
			sk,
			sk,
			sk2,
			nk,
			StackReq::any_of(&[StackReq::all_of(&[
				mk,
				StackReq::any_of(&[A, M, m_qr]),
			])]),
			StackReq::any_of(&[StackReq::all_of(&[
				nk,
				StackReq::any_of(&[AT, MT, n_qr]),
			])]),
			ss2,
			ss,
			ss,
			ss,
			ss,
			ss,
			ss,
			StackReq::all_of(&[temp_mat_scratch::<T>(2 * s, 2 * s), s_qr]),
		])
	}
	implementation(&right_precond, &mat, rhs_ncols, par)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// executes lsmr using the provided preconditioner
///
/// # note
/// this function is also optimized for a rhs with multiple columns
///
/// The callback runs after an update and may return `()` to continue or
/// `core::ops::ControlFlow<()>` to request a stop. A stopped iterate remains in
/// `out`; the returned info has `stopped = true` and does not imply convergence.
/// Initial convergence needs no update and does not call the callback.
///
/// # Errors
/// Returns the solver's existing numerical breakdown or nonconvergence error
/// when iteration fails before a callback stop or convergence.
#[track_caller]
pub fn lsmr<T: ComplexField, C: IterationControl>(
	out: MatMut<'_, T>,
	right_precond: impl BiPrecond<T>,
	mat: impl BiLinOp<T>,
	rhs: MatRef<'_, T>,
	params: LsmrParams<T::Real>,
	mut callback: impl FnMut(MatRef<'_, T>) -> C,
	par: Par,
	stack: &mut MemStack,
) -> Result<LsmrInfo<T::Real>, LsmrError<T::Real>> {
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	#[track_caller]
	fn implementation<T: ComplexField>(
		mut x: MatMut<'_, T>,
		M: &impl BiPrecond<T>,
		A: &impl BiLinOp<T>,
		b: MatRef<'_, T>,
		params: LsmrParams<T::Real>,
		callback: &mut dyn FnMut(MatRef<'_, T>) -> bool,
		mut par: Par,
		stack: &mut MemStack,
	) -> Result<LsmrInfo<T::Real>, LsmrError<T::Real>> {
		fn thin_qr<T: ComplexField>(
			mut Q: MatMut<'_, T>,
			mut R: MatMut<'_, T>,
			mut mat: MatMut<'_, T>,
			mut par: Par,
			stack: &mut MemStack,
		) {
			let k = R.nrows();
			let bs = qr::no_pivoting::factor::recommended_block_size::<T>(
				mat.nrows(),
				mat.ncols(),
			);
			let (mut house, mut stack) = unsafe {
				temp_mat_uninit::<T, _, _>(
					bs,
					Ord::min(mat.nrows(), mat.ncols()),
					stack,
				)
			};
			let mut house = house.as_mat_mut();
			qr::no_pivoting::factor::qr_in_place(
				mat.rb_mut(),
				house.rb_mut(),
				par.reborrow(),
				stack.rb_mut(),
				Default::default(),
			);
			R.fill(zero());
			R.copy_from_triangular_upper(mat.rb().get(..k, ..k));
			Q.fill(zero());
			Q.rb_mut()
				.diagonal_mut()
				.column_vector_mut()
				.fill(one::<T>());
			householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
				mat.rb(),
				house.rb(),
				Conj::No,
				Q.rb_mut(),
				par,
				stack.rb_mut(),
			);
		}
		let m = A.nrows();
		let n = A.ncols();
		let mut k = b.ncols();
		{
			let out = x.rb();
			let mat = A;
			let right_precond = M;
			let rhs = b;
			assert!(all(
				right_precond.nrows() == mat.ncols(),
				right_precond.ncols() == mat.ncols(),
				rhs.nrows() == mat.nrows(),
				out.nrows() == mat.ncols(),
				out.ncols() == rhs.ncols(),
			));
		}
		if m == 0 || n == 0 || k == 0 || core::mem::size_of::<T::Unit>() == 0 {
			x.fill(zero());
			return Ok(LsmrInfo {
				abs_residual: zero::<T::Real>(),
				rel_residual: zero::<T::Real>(),
				iter_count: 0,
				stopped: false,
				non_exhaustive: NonExhaustive(()),
			});
		}
		debug_assert!(all(
			m < isize::MAX as usize,
			n < isize::MAX as usize,
			k < isize::MAX as usize
		));
		let actual_k = k;
		if k > n {
			k = k.msrv_checked_next_multiple_of(n).unwrap();
		}
		debug_assert!(k < isize::MAX as usize);
		let s = Ord::min(k, Ord::min(n, m));
		let mut stack = stack;
		let (mut u, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(m, k, stack.rb_mut()) };
		let mut u = u.as_mat_mut();
		let (mut beta, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(s, k, stack.rb_mut()) };
		let mut beta = beta.as_mat_mut();
		let (mut v, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
		let mut v = v.as_mat_mut();
		let (mut alpha, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(s, k, stack.rb_mut()) };
		let mut alpha = alpha.as_mat_mut();
		let (mut zetabar, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(s, k, stack.rb_mut()) };
		let mut zetabar = zetabar.as_mat_mut();
		let (mut alphabar, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(s, k, stack.rb_mut()) };
		let mut alphabar = alphabar.as_mat_mut();
		let (mut theta, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(s, k, stack.rb_mut()) };
		let mut theta = theta.as_mat_mut();
		let (mut pbar_adjoint, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(2 * s, 2 * k, stack.rb_mut()) };
		let mut pbar_adjoint = pbar_adjoint.as_mat_mut();
		let (mut w, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
		let mut w = w.as_mat_mut();
		let (mut wbar, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
		let mut wbar = wbar.as_mat_mut();
		{
			let (mut qr, mut stack) =
				unsafe { temp_mat_uninit::<T, _, _>(m, k, stack.rb_mut()) };
			let mut qr = qr.as_mat_mut();
			if params.initial_guess == InitialGuessStatus::Zero {
				qr.rb_mut().get_mut(.., ..actual_k).copy_from(b);
				qr.rb_mut().get_mut(.., actual_k..).fill(zero());
			} else {
				A.apply(
					qr.rb_mut().rb_mut().get_mut(.., ..actual_k),
					x.rb(),
					par.reborrow(),
					stack.rb_mut(),
				);
				z!(qr.rb_mut().get_mut(.., ..actual_k), &b)
					.for_each(|uz!(ax, b)| *ax = b - &*ax);
				qr.rb_mut().get_mut(.., actual_k..).fill(zero());
			}
			let mut start = 0;
			while start < k {
				let end = Ord::min(k - start, s) + start;
				let len = end - start;
				thin_qr(
					u.rb_mut().get_mut(.., start..end),
					beta.rb_mut().get_mut(..len, start..end),
					qr.rb_mut().get_mut(.., start..end),
					par.reborrow(),
					stack.rb_mut(),
				);
				start = end;
			}
		}
		{
			let (mut qr, mut stack) =
				unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
			let mut qr = qr.as_mat_mut();
			A.adjoint_apply(
				qr.rb_mut(),
				u.rb(),
				par.reborrow(),
				stack.rb_mut(),
			);
			M.adjoint_apply_in_place(
				qr.rb_mut(),
				par.reborrow(),
				stack.rb_mut(),
			);
			let mut start = 0;
			while start < k {
				let end = Ord::min(k - start, s) + start;
				let len = end - start;
				thin_qr(
					v.rb_mut().get_mut(.., start..end),
					alpha.rb_mut().get_mut(..len, start..end),
					qr.rb_mut().get_mut(.., start..end),
					par.reborrow(),
					stack.rb_mut(),
				);
				start = end;
			}
		}
		// `alpha` and `beta` carry the scale of `A`, while `zetabar` (their product) and the
		// triangular solves by `rho`/`rhobar` carry its square or its inverse: an `A` at
		// either end of the range pushes the recurrence out of it although the solution is
		// representable. Divide the coefficients by the power of two nearest `|A|` and
		// multiply the solution update by its inverse, which is exactly the iteration for
		// `A / scale` -- the same arithmetic on a problem whose coefficients are near one.
		// `beta`'s first block is `|b|` (see the bidiagonalization above), so it stays.
		let scale = &pow2_near::<T::Real>(alpha.rb().norm_max());
		let scale_inv = &scale.recip();
		zip!(alpha.rb_mut()).for_each(|unzip!(a)| *a = a.mul_real(scale_inv));
		zetabar.fill(zero());
		let mut start = 0;
		while start < k {
			let end = Ord::min(k - start, s) + start;
			let len = end - start;
			matmul(
				zetabar.rb_mut().get_mut(..len, start..end),
				Accum::Replace,
				alpha.rb().get(..len, start..end),
				beta.rb().get(..len, start..end),
				one::<T>(),
				par.reborrow(),
			);
			start = end;
		}
		alphabar.copy_from(&alpha);
		pbar_adjoint.fill(zero());
		let mut start = 0;
		while start < k {
			let end = Ord::min(k - start, s) + start;
			let len = end - start;
			pbar_adjoint
				.rb_mut()
				.get_mut(..2 * len, 2 * start..2 * end)
				.diagonal_mut()
				.column_vector_mut()
				.fill(one());
			start = end;
		}
		theta.fill(zero());
		w.fill(zero());
		wbar.fill(zero());
		let mut norm;
		// The reference is the initial preconditioned normal residual of the problem the
		// recurrences now solve, `A / scale`, so `tmp` is brought to that scale before
		// its norm is taken: `||A^H b||` itself underflows for an `A` near the bottom of
		// the range.
		let norm_ref = if params.initial_guess == InitialGuessStatus::Zero {
			norm = zetabar.norm_l2();
			norm.copy()
		} else {
			norm = zetabar.norm_l2();
			let (mut tmp, mut stack) = unsafe {
				temp_mat_uninit::<T, _, _>(n, actual_k, stack.rb_mut())
			};
			let mut tmp = tmp.as_mat_mut();
			A.adjoint_apply(tmp.rb_mut(), b, par.reborrow(), stack.rb_mut());
			M.adjoint_apply_in_place(
				tmp.rb_mut(),
				par.reborrow(),
				stack.rb_mut(),
			);
			zip!(tmp.rb_mut()).for_each(|unzip!(x)| *x = x.mul_real(scale_inv));
			tmp.norm_l2()
		};
		// The estimate is the preconditioned normal residual of the scaled problem, so it
		// is `scale` times smaller than the caller's: `abs_residual` is scaled back, and
		// `abs_tolerance` is compared in the caller's units. `rel_tolerance` is relative
		// to the initial normal residual, and its ratio is the same in both frames --
		// forming the product `rel_tolerance * norm_ref` instead underflows when `|A|`
		// sits near the bottom of the range. The ratio needs a finite reference to mean
		// anything, so a non-finite one leaves the caller's absolute tolerance alone.
		let abs_residual = |norm: &T::Real| norm.clone() * scale;
		let rel_residual = |norm: &T::Real| norm.clone() / &norm_ref;
		let converged = |norm: &T::Real| {
			abs_residual(norm) <= params.abs_tolerance
				|| (norm_ref.is_finite()
					&& rel_residual(norm) <= params.rel_tolerance)
		};
		if norm_ref == zero::<T::Real>() {
			x.fill(zero());
			return Ok(LsmrInfo {
				abs_residual: zero::<T::Real>(),
				rel_residual: zero::<T::Real>(),
				iter_count: 0,
				stopped: false,
				non_exhaustive: NonExhaustive(()),
			});
		}
		if converged(&norm) && x.rb().is_all_finite() {
			return Ok(LsmrInfo {
				rel_residual: rel_residual(&norm),
				abs_residual: abs_residual(&norm),
				iter_count: 0,
				stopped: false,
				non_exhaustive: NonExhaustive(()),
			});
		}
		for iter in 0..params.max_iters {
			let (mut vold, mut stack) =
				unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
			let mut vold = vold.as_mat_mut();
			{
				let (mut qr, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(m, k, stack.rb_mut()) };
				let mut qr = qr.as_mat_mut();
				vold.copy_from(&v);
				M.apply_in_place(v.rb_mut(), par.reborrow(), stack.rb_mut());
				A.apply(qr.rb_mut(), v.rb(), par.reborrow(), stack.rb_mut());
				// `A v` enters the bidiagonalization in the same units as `alpha`, so the
				// product is brought to the scale of the recurrences before the step's
				// subtraction (`A / scale`'s bidiagonalization is the one being run).
				zip!(qr.rb_mut())
					.for_each(|unzip!(q)| *q = q.mul_real(scale_inv));
				let mut start = 0;
				while start < k {
					let s = Ord::min(k - start, s);
					let end = start + s;
					matmul(
						qr.rb_mut().get_mut(.., start..end),
						Accum::Add,
						u.rb().get(.., start..end),
						alpha.rb().get(..s, start..end).adjoint(),
						-one::<T>(),
						par.reborrow(),
					);
					thin_qr(
						u.rb_mut().get_mut(.., start..end),
						beta.rb_mut().get_mut(..s, start..end),
						qr.rb_mut().get_mut(.., start..end),
						par.reborrow(),
						stack.rb_mut(),
					);
					start = end;
				}
			}
			{
				let (mut qr, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
				let mut qr = qr.as_mat_mut();
				A.adjoint_apply(
					qr.rb_mut(),
					u.rb(),
					par.reborrow(),
					stack.rb_mut(),
				);
				M.adjoint_apply_in_place(
					qr.rb_mut(),
					par.reborrow(),
					stack.rb_mut(),
				);
				zip!(qr.rb_mut())
					.for_each(|unzip!(q)| *q = q.mul_real(scale_inv));
				let mut start = 0;
				while start < k {
					let s = Ord::min(k - start, s);
					let end = start + s;
					matmul(
						qr.rb_mut().get_mut(.., start..end),
						Accum::Add,
						vold.rb().get(.., start..end),
						beta.rb().get(..s, start..end).adjoint(),
						-one::<T>(),
						par.reborrow(),
					);
					vold.rb_mut()
						.get_mut(.., start..end)
						.copy_from(v.rb().get(.., start..end));
					thin_qr(
						v.rb_mut().get_mut(.., start..end),
						alpha.rb_mut().get_mut(..s, start..end),
						qr.rb_mut().get_mut(.., start..end),
						par.reborrow(),
						stack.rb_mut(),
					);
					start = end;
				}
			}
			let mut Mvold = vold;
			let mut start = 0;
			while start < k {
				let s = Ord::min(k - start, s);
				let end = start + s;
				let mut x =
					x.rb_mut().get_mut(.., start..Ord::min(actual_k, end));
				let mut Mvold = Mvold.rb_mut().get_mut(.., start..end);
				let mut w = w.rb_mut().get_mut(.., start..end);
				let mut wbar = wbar.rb_mut().get_mut(.., start..end);
				let alpha = alpha.rb_mut().get_mut(..s, start..end);
				let beta = beta.rb_mut().get_mut(..s, start..end);
				let mut zetabar = zetabar.rb_mut().get_mut(..s, start..end);
				let mut alphabar = alphabar.rb_mut().get_mut(..s, start..end);
				let mut theta = theta.rb_mut().get_mut(..s, start..end);
				let mut pbar_adjoint =
					pbar_adjoint.rb_mut().get_mut(..2 * s, 2 * start..2 * end);
				let (mut p_adjoint, mut stack) = unsafe {
					temp_mat_uninit::<T, _, _>(2 * s, 2 * s, stack.rb_mut())
				};
				let mut p_adjoint = p_adjoint.as_mat_mut();
				let (mut rho, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(s, s, stack.rb_mut()) };
				let mut rho = rho.as_mat_mut();
				let (mut thetaold, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(s, s, stack.rb_mut()) };
				let mut thetaold = thetaold.as_mat_mut();
				let (mut rhobar, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(s, s, stack.rb_mut()) };
				let mut rhobar = rhobar.as_mat_mut();
				let (mut thetabar, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(s, s, stack.rb_mut()) };
				let mut thetabar = thetabar.as_mat_mut();
				let (mut zeta, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(s, s, stack.rb_mut()) };
				let mut zeta = zeta.as_mat_mut();
				let (mut zetabar_tmp, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(s, s, stack.rb_mut()) };
				let mut zetabar_tmp = zetabar_tmp.as_mat_mut();
				{
					let (mut qr, mut stack) = unsafe {
						temp_mat_uninit::<T, _, _>(2 * s, s, stack.rb_mut())
					};
					let mut qr = qr.as_mat_mut();
					qr.rb_mut()
						.get_mut(..s, ..)
						.copy_from(alphabar.rb().adjoint());
					qr.rb_mut().get_mut(s.., ..).copy_from(&beta);
					thin_qr(
						p_adjoint.rb_mut(),
						rho.rb_mut(),
						qr.rb_mut(),
						par.reborrow(),
						stack.rb_mut(),
					);
				}
				thetaold.copy_from(&theta);
				matmul(
					theta.rb_mut(),
					Accum::Replace,
					alpha.rb(),
					p_adjoint.rb().get(s.., ..s),
					one::<T>(),
					par.reborrow(),
				);
				matmul(
					alphabar.rb_mut(),
					Accum::Replace,
					alpha.rb(),
					p_adjoint.rb().get(s.., s..),
					one::<T>(),
					par.reborrow(),
				);
				matmul(
					thetabar.rb_mut(),
					Accum::Replace,
					rho.rb(),
					pbar_adjoint.rb().get(s.., ..s),
					one::<T>(),
					par.reborrow(),
				);
				{
					let (mut qr, mut stack) = unsafe {
						temp_mat_uninit::<T, _, _>(2 * s, s, stack.rb_mut())
					};
					let mut qr = qr.as_mat_mut();
					matmul(
						qr.rb_mut().get_mut(..s, ..),
						Accum::Replace,
						pbar_adjoint.rb().adjoint().get(s.., s..),
						rho.rb().adjoint(),
						one::<T>(),
						par.reborrow(),
					);
					qr.rb_mut().get_mut(s.., ..).copy_from(&theta);
					thin_qr(
						pbar_adjoint.rb_mut(),
						rhobar.rb_mut(),
						qr.rb_mut(),
						par.reborrow(),
						stack.rb_mut(),
					);
				}
				matmul(
					zeta.rb_mut(),
					Accum::Replace,
					pbar_adjoint.rb().adjoint().get(..s, ..s),
					zetabar.rb(),
					one::<T>(),
					par.reborrow(),
				);
				matmul(
					zetabar_tmp.rb_mut(),
					Accum::Replace,
					pbar_adjoint.rb().adjoint().get(s.., ..s),
					zetabar.rb(),
					one::<T>(),
					par.reborrow(),
				);
				zetabar.copy_from(&zetabar_tmp);
				matmul(
					Mvold.rb_mut(),
					Accum::Add,
					w.rb(),
					thetaold.rb().adjoint(),
					-one::<T>(),
					par.reborrow(),
				);
				crate::linalg::triangular_solve::solve_lower_triangular_in_place(rho.rb().transpose(), Mvold.rb_mut().transpose_mut(), par.reborrow());
				w.copy_from(&Mvold);
				matmul(
					Mvold.rb_mut(),
					Accum::Add,
					wbar.rb(),
					thetabar.rb().adjoint(),
					-one::<T>(),
					par.reborrow(),
				);
				crate::linalg::triangular_solve::solve_lower_triangular_in_place(rhobar.rb().transpose(), Mvold.rb_mut().transpose_mut(), par.reborrow());
				wbar.copy_from(&Mvold);
				let actual_s = x.ncols();
				matmul(
					x.rb_mut(),
					if iter == 0
						&& params.initial_guess == InitialGuessStatus::Zero
					{
						Accum::Replace
					} else {
						Accum::Add
					},
					wbar.rb(),
					zeta.rb().get(.., ..actual_s),
					scale_inv.to_cplx(),
					par.reborrow(),
				);
				start = end;
			}
			norm = zetabar.norm_l2();
			if callback(x.rb()) {
				return Ok(LsmrInfo {
					rel_residual: rel_residual(&norm),
					abs_residual: abs_residual(&norm),
					iter_count: iter + 1,
					stopped: true,
					non_exhaustive: NonExhaustive(()),
				});
			}
			// A convergence claim is a claim about the returned iterate, so a residual
			// estimate below the tolerance is not enough when `x` itself is not finite.
			if converged(&norm) && x.rb().is_all_finite() {
				return Ok(LsmrInfo {
					rel_residual: rel_residual(&norm),
					abs_residual: abs_residual(&norm),
					iter_count: iter + 1,
					stopped: false,
					non_exhaustive: NonExhaustive(()),
				});
			}
		}
		Err(LsmrError::NoConvergence {
			rel_residual: rel_residual(&norm),
			abs_residual: abs_residual(&norm),
		})
	}
	implementation(
		out,
		&right_precond,
		&mat,
		rhs,
		params,
		&mut |x| callback(x).should_stop(),
		par,
		stack,
	)
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::stats::prelude::*;
	use dyn_stack::MemBuffer;
	use equator::assert;
	#[test]
	fn test_lsmr() {
		let rng = &mut StdRng::seed_from_u64(0);
		let m = 100;
		let n = 80;
		for k in [1, 2, 4, 7, 10, 40, 80, 100] {
			let A: Mat<c64> = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.sample(rng);
			let b: Mat<c64> = CwiseMatDistribution {
				nrows: m,
				ncols: k,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.sample(rng);
			let k = b.ncols();
			let diag =
				&mut (Scale(c64::new(2.0, 0.0)) * Mat::<c64>::identity(n, n));
			for i in 0..n {
				diag[(i, i)] = (128.0
					* f64::exp(rand_distr::StandardUniform.sample(rng)))
				.into();
			}
			for i in 0..n - 1 {
				diag[(i + 1, i)] =
					f64::exp(rand_distr::StandardUniform.sample(rng)).into();
			}
			let params = LsmrParams::default();
			let rand = CwiseMatDistribution {
				nrows: n,
				ncols: k,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			};
			let mut out = rand.sample(rng);
			let result = lsmr(
				out.as_mut(),
				diag.as_ref(),
				A.as_ref(),
				b.as_ref(),
				params,
				|_| {},
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(lsmr_scratch(
					diag.as_ref(),
					A.as_ref(),
					k,
					ParShape::Seq,
				))),
			);
			assert!(result.is_ok());
			let result = result.unwrap();
			assert!(result.iter_count <= (4 * n).msrv_div_ceil(Ord::min(k, n)));
		}
	}
	#[test]
	fn test_breakdown() {
		let rng = &mut StdRng::seed_from_u64(0);
		let m = 100;
		let n = 80;
		for k in [1, 2, 4, 7, 10, 40, 80, 100] {
			let A: Mat<c64> = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.sample(rng);
			let b: Mat<c64> = CwiseMatDistribution {
				nrows: m,
				ncols: k,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.sample(rng);
			let b = crate::concat![[b, b]];
			let k = b.ncols();
			let diag =
				&mut (Scale(c64::new(2.0, 0.0)) * Mat::<c64>::identity(n, n));
			for i in 0..n {
				diag[(i, i)] = (128.0
					* f64::exp(rand_distr::StandardUniform.sample(rng)))
				.into();
			}
			for i in 0..n - 1 {
				diag[(i + 1, i)] =
					f64::exp(rand_distr::StandardUniform.sample(rng)).into();
			}
			let params = LsmrParams::default();
			let rand = CwiseMatDistribution {
				nrows: n,
				ncols: k,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			};
			let mut out = rand.sample(rng);
			let result = lsmr(
				out.as_mut(),
				diag.as_ref(),
				A.as_ref(),
				b.as_ref(),
				params,
				|_| {},
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(lsmr_scratch(
					diag.as_ref(),
					A.as_ref(),
					k,
					ParShape::Seq,
				))),
			);
			assert!(result.is_ok());
			let result = result.unwrap();
			assert!(result.iter_count <= (4 * n).msrv_div_ceil(Ord::min(k, n)));
		}
	}
	#[test]
	fn test_abs_tolerance_is_honoured() {
		let a = Mat::<f64>::identity(2, 2);
		let b = Mat::<f64>::from_fn(2, 1, |_, _| 1.0);
		let run = |params: LsmrParams<f64>| {
			let mut x = Mat::<f64>::zeros(2, 1);
			lsmr(
				x.as_mut(),
				a.as_ref(),
				a.as_ref(),
				b.as_ref(),
				params,
				|_| {},
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(lsmr_scratch(
					a.as_ref(),
					a.as_ref(),
					1,
					ParShape::Seq,
				))),
			)
		};
		// The initial normal residual is the `sqrt(2)` of the two-entry rhs.
		let with = |abs_tolerance: f64,
		            rel_tolerance: f64,
		            max_iters: usize| LsmrParams {
			abs_tolerance,
			rel_tolerance,
			max_iters,
			..Default::default()
		};
		// `abs_tolerance` alone is enough to accept the initial point.
		let result = run(with(10.0, 0.0, 0)).unwrap();
		assert_eq!(result.iter_count, 0);
		// ... and it is not allowed to mask a tighter combined tolerance.
		assert!(run(with(0.1, 0.0, 0)).is_err());
		// Combined: `max(atol, rtol * norm_ref)` decides.
		assert!(run(with(0.1, 5.0, 0)).is_ok());
		assert!(run(with(0.1, 0.5, 0)).is_err());
	}
}

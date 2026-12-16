use crate::assert;
use crate::matrix_free::*;
use linalg::cholesky::llt_pivoting::factor as piv_llt;
use linalg::matmul::triangular::BlockStructure;
/// algorithm parameters
#[derive(Copy, Clone, Debug)]
pub struct CgParams<T: RealField> {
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
/// algorithm result
#[derive(Copy, Clone, Debug)]
pub struct CgInfo<T: RealField> {
	/// absolute residual at the final step
	pub abs_residual: T,
	/// relative residual at the final step
	pub rel_residual: T,
	/// number of iterations executed by the algorithm
	pub iter_count: usize,
	/// whether the callback requested an early stop (not a convergence claim)
	pub stopped: bool,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
/// algorithm error
#[derive(Copy, Clone, Debug)]
pub enum CgError<T: ComplexField> {
	/// operator was detected to not be positive definite
	///
	/// The Cholesky check of the step's `pᴴ A p` failed.
	NonPositiveDefiniteOperator,
	/// preconditioner was detected to not be positive definite
	///
	/// The Cholesky check of the preconditioned residual product `rᴴ z`, with
	/// `z = M r`, failed, so `M` is not positive definite.
	NonPositiveDefinitePreconditioner,
	/// convergence failure
	NoConvergence {
		/// absolute residual at the final step
		abs_residual: T::Real,
		/// relative residual at the final step
		rel_residual: T::Real,
	},
}
impl<T: ComplexField> core::fmt::Display for CgError<T> {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NonPositiveDefiniteOperator => f.write_str(
				"conjugate gradient: operator is not positive definite",
			),
			Self::NonPositiveDefinitePreconditioner => f.write_str(
				"conjugate gradient: preconditioner is not positive definite",
			),
			Self::NoConvergence { .. } => {
				f.write_str("conjugate gradient did not converge")
			},
		}
	}
}
impl<T: ComplexField> core::error::Error for CgError<T> {}
impl<T: RealField> Default for CgParams<T> {
	#[inline]
	fn default() -> Self {
		Self {
			initial_guess: InitialGuessStatus::MaybeNonZero,
			abs_tolerance: zero::<T>(),
			rel_tolerance: eps::<T>() * from_f64::<T>(128.0),
			max_iters: usize::MAX,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
/// computes the layout of required workspace for executing the conjugate
/// gradient algorithm
pub fn conjugate_gradient_scratch<T: ComplexField>(
	precond: impl Precond<T>,
	mat: impl LinOp<T>,
	rhs_ncols: usize,
	par: ParShape,
) -> StackReq {
	fn implementation<T: ComplexField>(
		M: &dyn Precond<T>,
		A: &dyn LinOp<T>,
		rhs_ncols: usize,
		par: ParShape,
	) -> StackReq {
		let n = A.nrows();
		let k = rhs_ncols;
		let nk = temp_mat_scratch::<T>(n, k);
		let kk = temp_mat_scratch::<T>(k, k);
		let k_usize = StackReq::new::<usize>(k);
		let chol =
			piv_llt::cholesky_in_place_scratch::<usize, T>(k, par, default());
		StackReq::all_of(&[
			nk,
			nk,
			nk,
			kk,
			k_usize,
			k_usize,
			StackReq::any_of(&[
				StackReq::all_of(&[
					nk,
					kk,
					StackReq::any_of(&[
						A.apply_scratch(k, par),
						chol,
						StackReq::all_of(&[kk, kk]),
					]),
				]),
				M.apply_scratch(k, par),
			]),
		])
	}
	implementation(&precond, &mat, rhs_ncols, par)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// executes the conjugate gradient using the provided preconditioner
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
#[inline]
#[track_caller]
pub fn conjugate_gradient<T: ComplexField, C: IterationControl>(
	out: MatMut<'_, T>,
	precond: impl Precond<T>,
	mat: impl LinOp<T>,
	rhs: MatRef<'_, T>,
	params: CgParams<T::Real>,
	mut callback: impl FnMut(MatRef<'_, T>) -> C,
	par: Par,
	stack: &mut MemStack,
) -> Result<CgInfo<T::Real>, CgError<T::Real>> {
	#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
	#[track_caller]
	fn implementation<T: ComplexField>(
		mut x: MatMut<'_, T>,
		M: &dyn Precond<T>,
		A: &dyn LinOp<T>,
		b: MatRef<'_, T>,
		params: CgParams<T::Real>,
		callback: &mut dyn FnMut(MatRef<'_, T>) -> bool,
		mut par: Par,
		mut stack: &mut MemStack,
	) -> Result<CgInfo<T::Real>, CgError<T::Real>> {
		assert!(A.nrows() == A.ncols());
		let n = A.nrows();
		let k = b.ncols();
		let b_norm = &b.norm_l2();
		if *b_norm == zero::<T::Real>() {
			x.fill(zero());
			return Ok(CgInfo {
				abs_residual: zero::<T::Real>(),
				rel_residual: zero::<T::Real>(),
				iter_count: 0,
				stopped: false,
				non_exhaustive: NonExhaustive(()),
			});
		}
		if params.initial_guess == InitialGuessStatus::Zero {
			// every exit returns `x`, so an implicit zero is written out once
			// here
			x.fill(zero());
		}
		let rel_threshold = params.rel_tolerance * b_norm;
		let abs_threshold = params.abs_tolerance;
		let threshold = if abs_threshold > rel_threshold {
			abs_threshold
		} else {
			rel_threshold
		};
		let (mut r, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
		let mut r = r.as_mat_mut();
		let (mut p, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
		let mut p = p.as_mat_mut();
		let (mut z, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
		let mut z = z.as_mat_mut();
		let (mut rtz, mut stack) =
			unsafe { temp_mat_uninit::<T, _, _>(k, k, stack.rb_mut()) };
		let mut rtz = rtz.as_mat_mut();
		let (perm, mut stack) = unsafe { stack.rb_mut().make_raw::<usize>(k) };
		let (perm_inv, mut stack) =
			unsafe { stack.rb_mut().make_raw::<usize>(k) };
		let mut abs_residual =
			if params.initial_guess == InitialGuessStatus::MaybeNonZero {
				A.apply(r.rb_mut(), x.rb(), par.reborrow(), stack.rb_mut());
				z!(&mut r, &b).for_each(|uz!(res, rhs)| *res = rhs - &*res);
				r.norm_l2()
			} else {
				r.copy_from(&b);
				b_norm.copy()
			};
		if abs_residual < threshold {
			return Ok(CgInfo {
				rel_residual: &abs_residual / b_norm,
				abs_residual,
				iter_count: 0,
				stopped: false,
				non_exhaustive: NonExhaustive(()),
			});
		}
		let tril = BlockStructure::TriangularLower;
		{
			M.apply(p.rb_mut(), r.rb(), par.reborrow(), stack.rb_mut());
			crate::linalg::matmul::triangular::matmul(
				rtz.rb_mut(),
				tril,
				Accum::Replace,
				r.rb().adjoint(),
				BlockStructure::Rectangular,
				p.rb(),
				BlockStructure::Rectangular,
				one::<T>(),
				par.reborrow(),
			);
		}
		for iter in 0..params.max_iters {
			{
				let (mut Ap, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(n, k, stack.rb_mut()) };
				let mut Ap = Ap.as_mat_mut();
				let (mut ptAp, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(k, k, stack.rb_mut()) };
				let mut ptAp = ptAp.as_mat_mut();
				A.apply(Ap.rb_mut(), p.rb(), par.reborrow(), stack.rb_mut());
				crate::linalg::matmul::triangular::matmul(
					ptAp.rb_mut(),
					tril,
					Accum::Replace,
					p.rb().adjoint(),
					BlockStructure::Rectangular,
					Ap.rb(),
					BlockStructure::Rectangular,
					one::<T>(),
					par.reborrow(),
				);
				let (info, llt_perm) = match piv_llt::cholesky_in_place(
					ptAp.rb_mut(),
					perm,
					perm_inv,
					par.reborrow(),
					stack.rb_mut(),
					Default::default(),
				) {
					Ok(ok) => ok,
					Err(_) => return Err(CgError::NonPositiveDefiniteOperator),
				};
				let (mut alpha, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(k, k, stack.rb_mut()) };
				let mut alpha = alpha.as_mat_mut();
				let (mut alpha_perm, _) =
					unsafe { temp_mat_uninit::<T, _, _>(k, k, stack.rb_mut()) };
				let mut alpha_perm = alpha_perm.as_mat_mut();
				alpha.copy_from(&rtz);
				for j in 0..k {
					for i in 0..j {
						alpha[(i, j)] = alpha[(j, i)].conj();
					}
				}
				crate::perm::permute_rows(
					alpha_perm.rb_mut(),
					alpha.rb(),
					llt_perm,
				);
				crate::linalg::triangular_solve::solve_lower_triangular_in_place(
					ptAp.rb().get(..info.rank, ..info.rank),
					alpha_perm.rb_mut().get_mut(..info.rank, ..),
					par.reborrow(),
				);
				crate::linalg::triangular_solve::solve_upper_triangular_in_place(
					ptAp.rb().get(..info.rank, ..info.rank).adjoint(),
					alpha_perm.rb_mut().get_mut(..info.rank, ..),
					par.reborrow(),
				);
				alpha_perm.rb_mut().get_mut(info.rank.., ..).fill(zero());
				crate::perm::permute_rows(
					alpha.rb_mut(),
					alpha_perm.rb(),
					llt_perm.inverse(),
				);
				crate::linalg::matmul::matmul(
					x.rb_mut(),
					if iter == 0
						&& params.initial_guess == InitialGuessStatus::Zero
					{
						Accum::Replace
					} else {
						Accum::Add
					},
					p.rb(),
					alpha.rb(),
					one::<T>(),
					par.reborrow(),
				);
				crate::linalg::matmul::matmul(
					r.rb_mut(),
					Accum::Add,
					Ap.rb(),
					alpha.rb(),
					-one::<T>(),
					par.reborrow(),
				);
				if callback(x.rb()) {
					let abs_residual = r.norm_l2();
					return Ok(CgInfo {
						rel_residual: &abs_residual / b_norm,
						abs_residual,
						iter_count: iter + 1,
						stopped: true,
						non_exhaustive: NonExhaustive(()),
					});
				}
			}
			// the residual of the current iterate: `NoConvergence` reports this
			// one, not `|b|`
			abs_residual = r.norm_l2();
			if abs_residual < threshold {
				return Ok(CgInfo {
					rel_residual: &abs_residual / b_norm,
					abs_residual,
					iter_count: iter + 1,
					stopped: false,
					non_exhaustive: NonExhaustive(()),
				});
			}
			M.apply(z.rb_mut(), r.rb(), par.reborrow(), stack.rb_mut());
			let (mut rtz_new, mut stack) =
				unsafe { temp_mat_uninit::<T, _, _>(k, k, stack.rb_mut()) };
			let mut rtz_new = rtz_new.as_mat_mut();
			crate::linalg::matmul::triangular::matmul(
				rtz_new.rb_mut(),
				tril,
				Accum::Replace,
				r.rb().adjoint(),
				BlockStructure::Rectangular,
				z.rb(),
				BlockStructure::Rectangular,
				one::<T>(),
				par.reborrow(),
			);
			{
				let (info, llt_perm) = match piv_llt::cholesky_in_place(
					rtz.rb_mut(),
					perm,
					perm_inv,
					par.reborrow(),
					stack.rb_mut(),
					Default::default(),
				) {
					Ok(ok) => ok,
					Err(_) => {
						return Err(CgError::NonPositiveDefinitePreconditioner);
					},
				};
				let (mut beta, mut stack) =
					unsafe { temp_mat_uninit::<T, _, _>(k, k, stack.rb_mut()) };
				let mut beta = beta.as_mat_mut();
				let (mut beta_perm, _) =
					unsafe { temp_mat_uninit::<T, _, _>(k, k, stack.rb_mut()) };
				let mut beta_perm = beta_perm.as_mat_mut();
				beta.copy_from(&rtz_new);
				for j in 0..k {
					for i in 0..j {
						beta[(i, j)] = beta[(j, i)].conj();
					}
				}
				crate::perm::permute_rows(
					beta_perm.rb_mut(),
					beta.rb(),
					llt_perm,
				);
				crate::linalg::triangular_solve::solve_lower_triangular_in_place(
					rtz.rb().get(..info.rank, ..info.rank),
					beta_perm.rb_mut().get_mut(..info.rank, ..),
					par.reborrow(),
				);
				crate::linalg::triangular_solve::solve_upper_triangular_in_place(
					rtz.rb().get(..info.rank, ..info.rank).adjoint(),
					beta_perm.rb_mut().get_mut(..info.rank, ..),
					par.reborrow(),
				);
				beta_perm.rb_mut().get_mut(info.rank.., ..).fill(zero());
				crate::perm::permute_rows(
					beta.rb_mut(),
					beta_perm.rb(),
					llt_perm.inverse(),
				);
				rtz.copy_from(&rtz_new);
				crate::linalg::matmul::matmul(
					z.rb_mut(),
					Accum::Add,
					p.rb(),
					beta.rb(),
					one::<T>(),
					par.reborrow(),
				);
				p.copy_from(&z);
			}
		}
		Err(CgError::NoConvergence {
			rel_residual: &abs_residual / b_norm,
			abs_residual,
		})
	}
	implementation(
		out,
		&precond,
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
	use crate::matrix_free;
	use crate::stats::prelude::*;
	use dyn_stack::MemBuffer;
	use equator::assert;
	#[test]
	fn test_cg() {
		let A = &mat![[2.5, -1.0], [-1.0, 3.1]];
		let sol = &mat![[2.1, 2.4], [4.1, 4.0]];
		let rhs = &(A * sol);
		let out = &mut Mat::<f64>::zeros(2, sol.ncols());
		let params = CgParams {
			max_iters: 10,
			..Default::default()
		};
		let precond = matrix_free::IdentityPrecond { dim: 2 };
		let result = conjugate_gradient(
			out.as_mut(),
			precond,
			A.as_ref(),
			rhs.as_ref(),
			params,
			|_| {},
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(conjugate_gradient_scratch(
				precond,
				A.as_ref(),
				2,
				ParShape::Seq,
			))),
		);
		let out = &*out;
		assert!(result.is_ok());
		let result = result.unwrap();
		assert!(
			(A * out - rhs).norm_l2() <= params.rel_tolerance * rhs.norm_l2()
		);
		assert!(result.iter_count <= 1);
	}
	#[test]
	fn test_cg_breakdown() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 10;
		let k = 15;
		let Q: &Mat<c64> = &UnitaryMat {
			dim: n,
			standard_normal: ComplexDistribution::new(
				StandardNormal,
				StandardNormal,
			),
		}
		.sample(rng);
		let mut d = Col::zeros(n);
		for i in 0..n {
			d[i] = c64::new(f64::exp(StandardUniform.sample(rng)).recip(), 0.0);
		}
		let A = &(Q * d.as_ref().as_diagonal() * Q.adjoint());
		let diag = &mut Mat::<c64>::identity(n, n);
		for i in 0..n {
			diag[(i, i)] =
				c64::new(f64::exp(StandardUniform.sample(rng)).recip(), 0.0);
		}
		let diag = &*diag;
		let sol = &mut CwiseMatDistribution {
			nrows: n,
			ncols: k,
			dist: ComplexDistribution::new(StandardNormal, StandardNormal),
		}
		.sample(rng);
		for i in 0..n {
			sol[(i, k - 1)] = c64::new(0.0, 0.0);
			for j in 0..k - 1 {
				let val = sol[(i, j)];
				sol[(i, k - 1)] += val;
			}
		}
		let sol = &*sol;
		let rhs = &(A * sol);
		let out = &mut Mat::<c64>::zeros(n, k);
		let params = CgParams::default();
		let result = conjugate_gradient(
			out.as_mut(),
			diag.as_ref(),
			A.as_ref(),
			rhs.as_ref(),
			params,
			|_| {},
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(
				conjugate_gradient_scratch::<c64>(
					diag.as_ref(),
					A.as_ref(),
					k,
					ParShape::Seq,
				),
			)),
		);
		let out = &*out;
		assert!(result.is_ok());
		let result = result.unwrap();
		assert!(
			(A * out - rhs).norm_l2() <= params.rel_tolerance * rhs.norm_l2()
		);
		assert!(result.iter_count <= 1);
	}
	#[test]
	fn codeberg_326() {
		let A = &mat![[2.0]];
		let rhs = &mat![[2.0]];
		let precond = IdentityPrecond { dim: 1 };
		let params = CgParams {
			initial_guess: InitialGuessStatus::Zero,
			..CgParams::default()
		};
		let req =
			conjugate_gradient_scratch(precond, A.as_ref(), 1, ParShape::Seq);
		for fill in [0x00u8, 0x3F, 0xFF] {
			// the workspace is uninitialized memory: any byte pattern must work
			let mut buffer = alloc::vec![
				core::mem::MaybeUninit::new(fill);
				req.unaligned_bytes_required()
			];
			let out = &mut Mat::<f64>::zeros(1, 1);
			let result = conjugate_gradient(
				out.as_mut(),
				precond,
				A.as_ref(),
				rhs.as_ref(),
				params,
				|_| {},
				Par::Seq,
				MemStack::new(&mut buffer),
			);
			let _info = result.unwrap();
			assert!((out[(0, 0)] - 1.0).abs() < 1e-10);
		}
	}
	#[test]
	fn codeberg_328() {
		// one step does not converge: the error carries the residual of the
		// returned `x`
		let A = &mat![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
		let rhs = &mat![[1.0], [1.0], [1.0]];
		let precond = IdentityPrecond { dim: 3 };
		let params = CgParams {
			max_iters: 1,
			..CgParams::default()
		};
		let out = &mut Mat::<f64>::zeros(3, 1);
		let result = conjugate_gradient(
			out.as_mut(),
			precond,
			A.as_ref(),
			rhs.as_ref(),
			params,
			|_| {},
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(conjugate_gradient_scratch(
				precond,
				A.as_ref(),
				1,
				ParShape::Seq,
			))),
		);
		let Err(CgError::NoConvergence {
			abs_residual,
			rel_residual,
		}) = result
		else {
			panic!("expected NoConvergence, got {result:?}");
		};
		let true_residual = (rhs - A * &*out).norm_l2();
		assert!((abs_residual - true_residual).abs() < 1e-12);
		assert!((rel_residual - true_residual / rhs.norm_l2()).abs() < 1e-12);
		assert!(abs_residual < 1.0);
	}
	#[test]
	fn zero_guess_is_written_out_without_an_iteration() {
		let A = &mat![[1.0]];
		let rhs = &mat![[1.0]];
		let precond = IdentityPrecond { dim: 1 };
		let params = CgParams {
			initial_guess: InitialGuessStatus::Zero,
			max_iters: 0,
			..CgParams::default()
		};
		let out = &mut Mat::<f64>::full(1, 1, 7.0);
		let result = conjugate_gradient(
			out.as_mut(),
			precond,
			A.as_ref(),
			rhs.as_ref(),
			params,
			|_| {},
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(conjugate_gradient_scratch(
				precond,
				A.as_ref(),
				1,
				ParShape::Seq,
			))),
		);
		assert!(matches!(result, Err(CgError::NoConvergence { .. })));
		assert!(out[(0, 0)] == 0.0);
	}

	fn preconditioner_check_is_preconditioner_error<T: ComplexField + Copy>() {
		let one = from_f64::<T>(1.0);
		let two = from_f64::<T>(2.0);
		let neg_one = -one;
		// `A = diag(1, 2)` is positive definite and `M = -I` is not, so the
		// first operator check (`pᴴ A p = 3`) passes and the preconditioned
		// residual product (`rᴴ z = -2`) is the check that fails.
		let A = Mat::<T>::from_fn(2, 2, |i, j| {
			if i == j {
				if i == 0 { one } else { two }
			} else {
				zero()
			}
		});
		let rhs = Mat::<T>::from_fn(2, 1, |_, _| one);
		let precond =
			Mat::<T>::from_fn(
				2,
				2,
				|i, j| {
					if i == j { neg_one } else { zero() }
				},
			);
		let precond = precond.as_ref();
		let params = CgParams {
			initial_guess: InitialGuessStatus::Zero,
			..CgParams::default()
		};
		let out = &mut Mat::<T>::zeros(2, 1);
		let result = conjugate_gradient(
			out.as_mut(),
			precond,
			A.as_ref(),
			rhs.as_ref(),
			params,
			|_| {},
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(conjugate_gradient_scratch(
				precond,
				A.as_ref(),
				1,
				ParShape::Seq,
			))),
		);
		assert!(
			matches!(result, Err(CgError::NonPositiveDefinitePreconditioner)),
			"expected NonPositiveDefinitePreconditioner, got {result:?}"
		);
	}

	fn operator_check_is_operator_error<T: ComplexField + Copy>() {
		let minus_one = -from_f64::<T>(1.0);
		let A =
			Mat::<T>::from_fn(
				2,
				2,
				|i, j| {
					if i == j { minus_one } else { zero() }
				},
			);
		let rhs = Mat::<T>::from_fn(2, 1, |_, _| from_f64::<T>(1.0));
		let precond = IdentityPrecond { dim: 2 };
		let params = CgParams {
			initial_guess: InitialGuessStatus::Zero,
			..CgParams::default()
		};
		let out = &mut Mat::<T>::zeros(2, 1);
		let result = conjugate_gradient(
			out.as_mut(),
			precond,
			A.as_ref(),
			rhs.as_ref(),
			params,
			|_| {},
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(conjugate_gradient_scratch(
				precond,
				A.as_ref(),
				1,
				ParShape::Seq,
			))),
		);
		assert!(
			matches!(result, Err(CgError::NonPositiveDefiniteOperator)),
			"expected NonPositiveDefiniteOperator, got {result:?}"
		);
	}

	#[test]
	fn preconditioner_not_positive_definite() {
		preconditioner_check_is_preconditioner_error::<f32>();
		preconditioner_check_is_preconditioner_error::<f64>();
		preconditioner_check_is_preconditioner_error::<c32>();
		preconditioner_check_is_preconditioner_error::<c64>();
	}

	#[test]
	fn operator_not_positive_definite() {
		operator_check_is_operator_error::<f32>();
		operator_check_is_operator_error::<f64>();
		operator_check_is_operator_error::<c32>();
		operator_check_is_operator_error::<c64>();
	}
}

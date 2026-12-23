//! low level implementation of the eigenvalue decomposition of a square
//! diagonalizable matrix.
//!
//! the eigenvalue decomposition of a square matrix $A$ of shape $(n, n)$ is a
//! decomposition into two components $U$, $S$:
//!
//! - $U$ has shape $(n, n)$ and is invertible
//! - $S$ has shape $(n, n)$ and is a diagonal matrix
//! - and finally:
//!
//! $$A = U S U^{-1}$$
//!
//! if $A$ is self-adjoint, then $U$ can be made unitary ($U^{-1} = U^H$), and
//! $S$ is real valued
mod balance;
/// hessenberg decomposition
pub mod hessenberg;
#[doc(hidden)]
pub mod schur;
pub(crate) mod sylvester;
/// Secular equation roots for a positive rank-one update of a diagonal matrix.
pub mod secular {
	pub use super::tridiag_evd::secular::{secular_root, secular_roots};
}
/// self-adjoint tridiagonalization
pub mod tridiag;
pub(crate) mod tridiag_evd;
use crate::assert;
use crate::internal_prelude::*;
pub use balance::{
	BalanceError, BalanceJob, balance_eigenvectors_in_place,
	balance_eigenvectors_scratch, balance_in_place, balance_in_place_with,
	balance_scratch,
};
use hessenberg::HessenbergParams;
use linalg::matmul::triangular::BlockStructure;
pub use schur::{
	SchurParams, default_recommended_deflation_window,
	default_recommended_shift_count,
};
pub use sylvester::{
	SylvesterError, SylvesterOp, SylvesterParams, SylvesterSign, TrsylMethod,
	TrsylParams, TrsylReport, continuous_lyapunov,
	continuous_lyapunov_hermitian, continuous_lyapunov_hermitian_scratch,
	continuous_lyapunov_scratch, sylvester, sylvester_from_schur_cplx,
	sylvester_from_schur_real, sylvester_from_schur_scratch, sylvester_scratch,
};
use tridiag::TridiagParams;
/// eigendecomposition error
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EvdError {
	/// the iteration did not converge, or the input or result was nonfinite;
	/// an entry point may also return it for an input condition listed in its
	/// `# Errors` section
	NoConvergence,
}
impl core::fmt::Display for EvdError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NoConvergence => f.write_str(
				"eigendecomposition did not converge, or the input or result \
				 was not finite",
			),
		}
	}
}
impl core::error::Error for EvdError {}
/// schur to eigendecomposition conversion parameters
#[derive(Clone, Copy, Debug)]
pub struct EvdFromSchurParams {
	/// threshold at which the implementation should stop recursing
	pub recursion_threshold: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
/// schur decomposition tuning parameters (`?GEES` driver)
#[derive(Clone, Copy, Debug)]
pub struct SchurDecompParams {
	/// hessenberg parameters
	pub hessenberg: HessenbergParams,
	/// schur from hessenberg conversion parameters
	pub schur: SchurParams,
	/// balancing before the reduction, like the `?GEBAL(job = 'P')` call of
	/// `?GEES`: [`BalanceJob::None`] (the default and the auto value) or
	/// [`BalanceJob::Permute`]. A permutation is an orthogonal/unitary
	/// similarity, so `Z` stays orthogonal/unitary, and the Hessenberg
	/// reduction and the QR iteration run on the active range `ilo..ihi` only
	/// (a triangular input costs O(n²)). [`schur_real`] and [`schur_cplx`]
	/// panic on [`BalanceJob::Scale`] and [`BalanceJob::Both`]: a diagonal
	/// scaling is not a unitary similarity.
	pub balance: BalanceJob,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
/// eigendecomposition tuning parameters
#[derive(Clone, Copy, Debug)]
pub struct EvdParams {
	/// hessenberg parameters
	pub hessenberg: HessenbergParams,
	/// schur from hessenberg conversion parameters
	pub schur: SchurParams,
	/// eigendecomposition from schur conversion parameters
	pub evd_from_schur: EvdFromSchurParams,
	/// balancing before the reduction, like the `?GEBAL` call of `?GEEV`
	/// (see [`BalanceJob`]); the default and the auto value are
	/// [`BalanceJob::None`], which leaves every result as it was before this
	/// field existed.
	///
	/// With another job the driver balances `A = P D B D⁻¹ Pᵀ` (`P` a
	/// permutation, `D` a diagonal of powers of two), runs the Hessenberg
	/// reduction and the QR iteration on the active range `ilo..ihi` of `B`
	/// only (the rows and columns that the permutation isolated are already
	/// triangular and keep their place; the Schur vectors are the identity
	/// there), and maps the eigenvectors back: a right eigenvector `x` of `B`
	/// gives `P D x`, a left one `y` gives `P D⁻¹ y`. The eigenvectors are then
	/// normalized as without balancing (unit 2-norm per eigenvector, per
	/// conjugate pair in the real case). With [`BalanceJob::Permute`] and a
	/// triangular input the range is empty, and everything but the eigenvector
	/// back substitution (which is O(n³) on a dense triangular Schur form, as in
	/// `?TREVC`) is O(n²).
	pub balance: BalanceJob,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
/// self-adjoint eigendecomposition tuning parameters
#[derive(Clone, Copy, Debug)]
pub struct SelfAdjointEvdParams {
	/// tridiagonalization parameters
	pub tridiag: TridiagParams,
	/// threshold at which the implementation should stop recursing
	///
	/// the auto value (128) depends on the scalar and the team: for a native `f32`/`f64` real
	/// part (so also `c32`/`c64`), and for any scalar on a team of two or more participants, the
	/// divide-and-conquer is entered from `n > 16` instead; otherwise (a non-native real type
	/// without a team, or on a team of one) the QR iteration runs below 128 as before
	/// (tensor4all/colmat-rs#165). Any other value is used as given at every thread count.
	pub recursion_threshold: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: ComplexField> Auto<T> for SchurDecompParams {
	fn auto() -> Self {
		Self {
			hessenberg: auto!(T),
			schur: auto!(T),
			balance: BalanceJob::None,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
impl<T: ComplexField> Auto<T> for EvdParams {
	fn auto() -> Self {
		Self {
			hessenberg: auto!(T),
			schur: auto!(T),
			evd_from_schur: auto!(T),
			balance: BalanceJob::None,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
impl<T: ComplexField> Auto<T> for EvdFromSchurParams {
	fn auto() -> Self {
		Self {
			recursion_threshold: 64,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
impl<T: ComplexField> Auto<T> for SelfAdjointEvdParams {
	fn auto() -> Self {
		Self {
			tridiag: auto!(T),
			recursion_threshold: AUTO_RECURSION_THRESHOLD,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
/// The auto [`SelfAdjointEvdParams::recursion_threshold`]: the threshold for a non-native real
/// type without a team.
const AUTO_RECURSION_THRESHOLD: usize = 128;
/// The threshold the auto value stands for on a team of two or more, and at any thread count
/// for a native `f32`/`f64` real part.
///
/// It is the `recursion_threshold = 16` of the 2026-11-10 and 2026-11-12 records
/// (`docs/worklogs/2026-11-1{0,2}-eigh-vs-mkl-*.md`, tables C and A): at n = 64..128 it takes
/// 13-32% off the call at 8T, and at 2T and 4T it is not slower than the QR iteration, which
/// takes no `Par` and so runs on one participant whatever the team. At 1T it was -5% to +9%
/// against QR before the SIMD secular solver and repair (2026-12-03 record); after them, the
/// 2026-12-15 1T re-measurement on `b1c69be4` (tensor4all/colmat-rs#165) puts `thr = 16` at
/// 0.96-1.01x MKL `dsyevd` at n = 64/96/128 against 1.52-1.69x for the QR default, and 0.91x
/// against 1.22x at n = 256 (the D&C's leaf size). That solver is native `f32`/`f64` only, so a
/// non-native real type keeps 128 on one thread.
const TEAM_RECURSION_THRESHOLD: usize = 16;
/// The threshold the tridiagonal solve uses for `params` on `degree` participants and real
/// type `R`: the auto value is a function of the scalar and the team
/// (tensor4all/colmat-rs#165), every other value is used as is.
///
/// Below it the solve is the QR iteration; from it, the divide-and-conquer, which also takes it
/// as the size of its QR leaves. The scratch query asks with the [`ParShape`]'s degree and the
/// call with the [`Par`]'s, so the two agree when the shape is the call's.
fn tridiag_evd_threshold<R: RealField>(
	recursion_threshold: usize,
	degree: usize,
) -> usize {
	let native = const { R::IS_NATIVE_F64 || R::IS_NATIVE_F32 };
	if recursion_threshold == AUTO_RECURSION_THRESHOLD
		&& (degree >= 2 || native)
	{
		TEAM_RECURSION_THRESHOLD
	} else {
		recursion_threshold
	}
}
/// whether the eigenvectors should be computed
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ComputeEigenvectors {
	/// do not compute eigenvectors
	No,
	/// compute eigenvectors
	Yes,
}
/// computes the layout of the workspace required to compute a self-adjoint
/// matrix's eigendecomposition
///
/// with eigenvectors, this includes an `n x n` column-major matrix in which
/// [`self_adjoint_evd`] computes the eigenvectors when the caller's `u` is
/// row-major (tensor4all/faer#314); the query cannot see the layout of `u`, so
/// the room is reserved for every caller and only a row-major `u` uses it.
pub fn self_adjoint_evd_scratch<T: ComplexField>(
	dim: usize,
	compute_u: ComputeEigenvectors,
	par: ParShape,
	params: Spec<SelfAdjointEvdParams, T>,
) -> StackReq {
	let n = dim;
	let bs = linalg::qr::no_pivoting::factor::recommended_block_size::<T>(n, n);
	let prologue = StackReq::all_of(&[
		temp_mat_scratch::<T>(n, n),
		temp_mat_scratch::<T>(bs, n),
		StackReq::any_of(&[tridiag::tridiag_in_place_scratch::<T>(
			n,
			par,
			params.tridiag.into(),
		)]),
		temp_mat_scratch::<T::Real>(n, 1).array(2),
	]);
	if compute_u == ComputeEigenvectors::No {
		return prologue;
	}
	StackReq::all_of(&[
		prologue,
		temp_mat_scratch::<T::Real>(
			n,
			if const {
				T::IS_REAL
			} {
				0
			} else {
				n
			},
		)
		.array(2),
		// the column-major stand-in for a row-major `u`
		temp_mat_scratch::<T>(n, n),
		StackReq::any_of(&[
			if n < tridiag_evd_threshold::<T::Real>(params.recursion_threshold, par.degree()) {
				// one QR sweep's rotations
				temp_mat_scratch::<T::Real>(n, 2)
			} else {
				tridiag_evd::divide_and_conquer_scratch::<T>(n, par)
			},
			temp_mat_scratch::<T>(n, 1),
			linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
				n.saturating_sub(1),
				bs,
				n,
			),
		]),
	])
}
/// Workspace for [`tridiagonal_self_adjoint_evd`].
///
/// # Examples
/// ```
/// use colmat::Par;
/// use colmat::linalg::evd::*;
/// let _buffer =
///     dyn_stack::MemBuffer::new(tridiagonal_self_adjoint_evd_scratch::<f64>(
///         3,
///         ComputeEigenvectors::Yes,
///         colmat::ParShape::Seq,
///         Default::default(),
///     ));
/// ```
pub fn tridiagonal_self_adjoint_evd_scratch<T: ComplexField>(
	dim: usize,
	compute_u: ComputeEigenvectors,
	par: ParShape,
	params: Spec<SelfAdjointEvdParams, T>,
) -> StackReq {
	let n = dim;
	StackReq::all_of(&[
		temp_mat_scratch::<T::Real>(n, 1).array(2),
		if compute_u == ComputeEigenvectors::No {
			StackReq::EMPTY
		} else {
			temp_mat_scratch::<T::Real>(n, if T::IS_REAL { 0 } else { n }).and(
				temp_mat_scratch::<T>(n, 1).or(
					if n < tridiag_evd_threshold::<T::Real>(
						params.recursion_threshold,
						par.degree(),
					) {
						// one QR sweep's rotations
						temp_mat_scratch::<T::Real>(n, 2)
					} else {
						tridiag_evd::divide_and_conquer_scratch::<T::Real>(
							n, par,
						)
					},
				),
			)
		},
	])
}
#[allow(clippy::missing_transmute_annotations)]
// the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
/// computes the matrix $A$'s eigendecomposition, assuming it is tridiagonal and
/// self-adjoint
///
/// the eigenvalues are stored in $S$, and the eigenvectors in $U$ such that the
/// eigenvalues are sorted in nondecreasing order
pub fn tridiagonal_self_adjoint_evd<T: ComplexField>(
	diag: DiagRef<'_, T>,
	subdiag: DiagRef<'_, T>,
	s: DiagMut<'_, T>,
	u: Option<MatMut<'_, T>>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SelfAdjointEvdParams, T>,
) -> Result<(), EvdError> {
	let n = diag.dim();
	if n == 0 {
		return Ok(());
	}
	let (mut real_diag, stack) =
		unsafe { temp_mat_uninit::<T::Real, _, _>(n, 1, stack) };
	let (mut real_offdiag, stack) =
		unsafe { temp_mat_uninit::<T::Real, _, _>(n, 1, stack) };
	let mut real_diag = real_diag
		.as_mat_mut()
		.col_mut(0)
		.try_as_col_major_mut()
		.unwrap();
	let mut real_offdiag = real_offdiag
		.as_mat_mut()
		.col_mut(0)
		.try_as_col_major_mut()
		.unwrap();
	for i in 0..n {
		real_diag[i] = diag[i].real();
		if i + 1 < n {
			if const { T::IS_REAL } {
				real_offdiag[i] = subdiag[i].real();
			} else {
				real_offdiag[i] = subdiag[i].abs();
			}
		} else {
			real_offdiag[i] = zero();
		}
	}
	let mut s = s;
	let mut u = match u {
		Some(u) => u,
		None => {
			tridiag_evd::sterf(real_diag.rb_mut(), real_offdiag.rb_mut())?;
			for i in 0..n {
				s[i] = real_diag[i].to_cplx();
			}
			return Ok(());
		},
	};
	let (mut u_real, stack) = unsafe {
		temp_mat_uninit::<T::Real, _, _>(
			n,
			if T::IS_REAL { 0 } else { n },
			stack,
		)
	};
	let mut u_real = u_real.as_mat_mut();
	let mut u_evd = if const { T::IS_REAL } {
		unsafe { core::mem::transmute(u.rb_mut()) }
	} else {
		u_real.rb_mut()
	};
	let threshold = tridiag_evd_threshold::<T::Real>(
		params.recursion_threshold,
		par.degree(),
	);
	if n < threshold {
		let (mut rot, _) =
			unsafe { temp_mat_uninit::<T::Real, _, _>(n, 2, stack) };
		let (rc, rs) = rot.as_mat_mut().two_cols_mut(0, 1);
		tridiag_evd::qr_algorithm(
			real_diag.rb_mut(),
			real_offdiag.rb_mut(),
			Some(u_evd.rb_mut()),
			Some((
				rc.try_as_col_major_mut().unwrap(),
				rs.try_as_col_major_mut().unwrap(),
			)),
		)?;
	} else {
		tridiag_evd::divide_and_conquer::<T::Real>(
			real_diag.rb_mut(),
			real_offdiag.rb_mut(),
			u_evd.rb_mut(),
			par,
			stack,
			threshold,
		)?;
	}
	if const { !T::IS_REAL } {
		let normalized = |x: T| {
			if x == zero() {
				one()
			} else {
				x.mul_real(x.abs().recip())
			}
		};
		let (mut scale, _) = unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
		let mut scale = scale
			.as_mat_mut()
			.col_mut(0)
			.try_as_col_major_mut()
			.unwrap();
		let mut x = one::<T>();
		scale[0] = one();
		for i in 1..n {
			x = normalized(&subdiag[i - 1] * x);
			scale[i] = x.copy();
		}
		for j in 0..n {
			z!(u.rb_mut().col_mut(j), u_real.rb().col(j), scale.rb()).for_each(
				|uz!(u, real, scale)| {
					*u = scale.mul_real(real);
				},
			);
		}
	}
	for i in 0..n {
		s[i] = real_diag[i].to_cplx();
	}
	Ok(())
}
#[allow(clippy::neg_cmp_op_on_partial_ord)]
// a negated ordered comparison is the unordered-aware test the code wants; swapping it changes NaN behaviour
/// Scales the lower triangle of `a` by a power of two so that its largest
/// entry is at least `sqrt(min_positive) / eps`, and returns the reciprocal
/// factor, which takes the eigenvalues of the scaled matrix back to the input
/// scale (`tensor4all/faer#358`).
///
/// The dense Hermitian reduction flushes Householder heads and tails below
/// `min_positive` to zero, so a matrix whose entries sit near the bottom of
/// the range loses its couplings before the tridiagonal solver (which has its
/// own normalization) sees them. LAPACK's `dsyevr` scales by `rmin / anrm` for
/// the same reason. A power of two keeps the scaling exact: multiplying a
/// normal or subnormal number by `2^32` only moves its exponent, and the
/// scaled entries stay far below the overflow threshold. The eigenvectors of
/// the scaled matrix are those of `A`, so only the eigenvalues are unscaled.
fn normalize_lower_range<T: ComplexField>(mut a: MatMut<'_, T>) -> T::Real {
	let n = a.nrows();
	let mut anorm = zero::<T::Real>();
	for j in 0..n {
		anorm = anorm.fmax(a.rb().col(j).subrows(j, n - j).norm_max());
	}
	let lo = &(min_positive::<T::Real>().sqrt() / eps::<T::Real>());
	// a zero matrix needs no scaling, and its spectrum is exactly zero; a NaN
	// norm also falls through the loop below unchanged
	if anorm == zero() || !(anorm < *lo) {
		return one();
	}
	// the factor is applied one `2^32` stage at a time and never accumulated:
	// in `f32`, `anorm = 2^-149` needs four stages, and `2^128` has no finite
	// value. `anorm` grows with each stage and stops below `lo * 2^32`, so no
	// stage overflows. The inverse is accumulated instead: it is at least
	// `2^-128` in `f32` and `2^-640` in `f64`, both representable, so each
	// product is exact.
	let step = &from_f64::<T::Real>(4294967296.0);
	let inv_step = &step.recip();
	let mut unscale = one::<T::Real>();
	while anorm < *lo {
		anorm *= step;
		unscale *= inv_step;
		for j in 0..n {
			for i in j..n {
				a[(i, j)] = a[(i, j)].mul_real(step);
			}
		}
	}
	unscale
}
#[allow(clippy::missing_transmute_annotations)]
// the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
/// computes the matrix $A$'s eigendecomposition, assuming it is self-adjoint
///
/// the eigenvalues are stored in $S$, and the eigenvectors in $U$ such that the
/// eigenvalues are sorted in nondecreasing order
///
/// only the lower triangular half of $A$ is accessed
pub fn self_adjoint_evd<T: ComplexField>(
	A: MatRef<'_, T>,
	s: DiagMut<'_, T>,
	u: Option<MatMut<'_, T>>,
	mut par: Par,
	stack: &mut MemStack,
	params: Spec<SelfAdjointEvdParams, T>,
) -> Result<(), EvdError> {
	let n = A.nrows();
	assert!(all(A.nrows() == A.ncols(), s.dim() == n));
	if let Some(u) = u.rb() {
		assert!(all(u.nrows() == n, u.ncols() == n));
	}
	let s = s.column_vector_mut();
	if n == 0 {
		return Ok(());
	}
	// A row-major `u` would have the eigenvector solver and the back-transformation write it a
	// column at a time with a stride of `n` (1.4-8.5x a column-major `u` at f64 64-256,
	// tensor4all/faer#314). They write a column-major `n x n` stand-in instead, which is copied
	// into `u` once at the end: O(n^2) against the O(n^3) decomposition, and the arithmetic is the
	// column-major call's, so `u` and `s` come out bit for bit as with a column-major `u`.
	let stage_u = u.rb().is_some_and(|u| {
		u.row_stride().unsigned_abs() != 1 && u.col_stride().unsigned_abs() == 1
	});
	#[cfg(feature = "perf-warn")]
	if let Some(matrix) = u.rb() {
		if matrix.row_stride().unsigned_abs() != 1
			&& !stage_u
			&& crate::__perf_warn!(QR_WARN)
		{
			log::warn!(
				target : "faer_perf",
				"EVD prefers column-major eigenvector matrix. Found matrix with generic strides."
			);
		}
	}
	let (mut trid, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let mut trid = trid.as_mat_mut();
	trid.copy_from_triangular_lower(A);
	let unscale = &normalize_lower_range(trid.rb_mut());
	let bs = linalg::qr::no_pivoting::factor::recommended_block_size::<T>(n, n);
	let (mut householder, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(bs, n - 1, stack) };
	let mut householder = householder.as_mat_mut();
	{
		tridiag::tridiag_in_place(
			trid.rb_mut(),
			householder.rb_mut(),
			par.reborrow(),
			stack,
			params.tridiag.into(),
		);
	}
	let trid = trid.rb();
	let (mut diag, stack) =
		unsafe { temp_mat_uninit::<T::Real, _, _>(n, 1, stack) };
	let (mut offdiag, stack) =
		unsafe { temp_mat_uninit::<T::Real, _, _>(n, 1, stack) };
	let mut diag = diag.as_mat_mut().col_mut(0).try_as_col_major_mut().unwrap();
	let mut offdiag = offdiag
		.as_mat_mut()
		.col_mut(0)
		.try_as_col_major_mut()
		.unwrap();
	for i in 0..n {
		diag[i] = trid[(i, i)].real();
		if i + 1 < n {
			if const { T::IS_REAL } {
				offdiag[i] = trid[(i + 1, i)].real();
			} else {
				offdiag[i] = trid[(i + 1, i)].abs();
			}
		} else {
			offdiag[i] = zero();
		}
	}
	let mut s = s;
	let mut caller_u = match u {
		Some(u) => u,
		None => {
			tridiag_evd::sterf(diag.rb_mut(), offdiag.rb_mut())?;
			for i in 0..n {
				s[i] = (&diag[i] * unscale).to_cplx();
			}
			return Ok(());
		},
	};
	let (mut u_real, stack) = unsafe {
		temp_mat_uninit::<T::Real, _, _>(
			n,
			if T::IS_REAL { 0 } else { n },
			stack,
		)
	};
	let mut u_real = u_real.as_mat_mut();
	let (mut staged_u, stack) = unsafe {
		temp_mat_uninit::<T, _, _>(n, if stage_u { n } else { 0 }, stack)
	};
	let mut staged_u = staged_u.as_mat_mut();
	if stage_u && const { T::IS_REAL } {
		// a real solve writes `u` itself and, when it fails, leaves the entries it had not reached
		// as the caller left them; start the stand-in from the caller's `u` so a failed call hands
		// back the same `u` in both layouts
		linalg::copy_across_layouts(
			staged_u.rb_mut(),
			caller_u.rb(),
			par.reborrow(),
		);
	}
	let mut u = if stage_u {
		staged_u.rb_mut()
	} else {
		caller_u.rb_mut()
	};
	let mut u_evd = if const { T::IS_REAL } {
		unsafe { core::mem::transmute(u.rb_mut()) }
	} else {
		u_real.rb_mut()
	};
	let threshold = tridiag_evd_threshold::<T::Real>(
		params.recursion_threshold,
		par.degree(),
	);
	let solved = if n < threshold {
		let (mut rot, _) =
			unsafe { temp_mat_uninit::<T::Real, _, _>(n, 2, stack) };
		let (rc, rs) = rot.as_mat_mut().two_cols_mut(0, 1);
		tridiag_evd::qr_algorithm(
			diag.rb_mut(),
			offdiag.rb_mut(),
			Some(u_evd.rb_mut()),
			Some((
				rc.try_as_col_major_mut().unwrap(),
				rs.try_as_col_major_mut().unwrap(),
			)),
		)
	} else {
		tridiag_evd::divide_and_conquer::<T::Real>(
			diag.rb_mut(),
			offdiag.rb_mut(),
			u_evd.rb_mut(),
			par.reborrow(),
			stack,
			threshold,
		)
	};
	if let Err(e) = solved {
		// a failed real solve leaves its partial output in a column-major `u`; leave the same in a
		// row-major one (a complex solve writes `u_real`, and `u` is untouched either way)
		if stage_u && const { T::IS_REAL } {
			linalg::copy_across_layouts(caller_u, staged_u.rb(), par);
		}
		return Err(e);
	}
	if const { !T::IS_REAL } {
		let normalized = |x: T| {
			if x == zero() {
				one()
			} else {
				x.mul_real(x.abs().recip())
			}
		};
		let (mut scale, _) = unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
		let mut scale = scale
			.as_mat_mut()
			.col_mut(0)
			.try_as_col_major_mut()
			.unwrap();
		let mut x = one::<T>();
		scale[0] = one();
		for i in 1..n {
			x = normalized(&trid[(i, i - 1)] * x);
			scale[i] = x.copy();
		}
		for j in 0..n {
			z!(u.rb_mut().col_mut(j), u_real.rb().col(j), scale.rb()).for_each(
				|uz!(u, real, scale)| {
					*u = scale.mul_real(real);
				},
			);
		}
	}
	linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
		trid.submatrix(1, 0, n - 1, n - 1),
		householder.rb(),
		Conj::No,
		u.rb_mut().subrows_mut(1, n - 1),
		par.reborrow(),
		stack,
	);
	if stage_u {
		linalg::copy_across_layouts(caller_u, staged_u.rb(), par);
	}
	for i in 0..n {
		s[i] = (&diag[i] * unscale).to_cplx();
	}
	Ok(())
}
/// computes the workspace required by [`self_adjoint_evd_in_place`].
pub fn self_adjoint_evd_in_place_scratch<T: ComplexField>(
	dim: usize,
	side: Side,
	par: ParShape,
	params: Spec<SelfAdjointEvdParams, T>,
) -> StackReq {
	let mut req = self_adjoint_evd_scratch::<T>(
		dim,
		ComputeEigenvectors::Yes,
		par,
		params,
	)
	.and(temp_mat_scratch::<T>(dim, dim));
	if matches!(side, Side::Upper) {
		req = req.and(temp_mat_scratch::<T>(dim, dim));
	}
	req
}
/// computes a self-adjoint matrix's eigendecomposition and writes the
/// eigenvectors back into the input matrix.
///
/// Only the triangle selected by `side` is read.  On success `a` is overwritten
/// with the full eigenvector matrix (the other triangle is overwritten as well),
/// and `s` contains the eigenvalues.  The eigenvectors have the same ordering
/// and normalization as [`self_adjoint_evd`].
///
/// # Errors
///
/// Returns [`EvdError::NoConvergence`] if the iteration does not converge or if
/// the selected triangle contains a non-finite value.  In that case `a` is left
/// unchanged.
///
/// # Panics
///
/// Panics if `a` is not square, if `s` does not have length `a.nrows()`, or if
/// the workspace is smaller than [`self_adjoint_evd_in_place_scratch`].
#[track_caller]
pub fn self_adjoint_evd_in_place<T: ComplexField>(
	mut a: MatMut<'_, T>,
	side: Side,
	s: DiagMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SelfAdjointEvdParams, T>,
) -> Result<(), EvdError> {
	let n = a.nrows();
	assert!(all(a.nrows() == a.ncols(), s.dim() == n));
	if n == 0 {
		return Ok(());
	}
	// The failure contract is "a is unchanged".  Check the selected triangle
	// before any work so a non-finite input cannot leak into a.
	match side {
		Side::Lower => {
			for j in 0..n {
				for i in j..n {
					if !a[(i, j)].is_finite() {
						return Err(EvdError::NoConvergence);
					}
				}
			}
		},
		Side::Upper => {
			for j in 0..n {
				for i in 0..=j {
					if !a[(i, j)].is_finite() {
						return Err(EvdError::NoConvergence);
					}
				}
			}
		},
	}
	// `self_adjoint_evd` starts the vector solver with `u.fill(zero())`, which
	// forms references to the elements.  Initialize the output scratch before
	// handing it to the solver; the O(n^2) zeroing is against an O(n^3) solve.
	let (mut u, stack) = temp_mat_zeroed::<T, _, _>(n, n, stack);
	let mut u = u.as_mat_mut();
	match side {
		Side::Lower => {
			self_adjoint_evd(a.rb(), s, Some(u.rb_mut()), par, stack, params)?;
		},
		Side::Upper => {
			if core::mem::needs_drop::<T>() {
				// `temp_mat_uninit` initializes a drop-owning scalar with NaNs
				// and returns a drop-aware owner, so indexing is safe here and
				// every element is dropped at the end of the branch.
				let (mut h_owner, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
				let mut h = h_owner.as_mat_mut();
				for j in 0..n {
					for i in j..n {
						h[(i, j)] = a[(j, i)].conj();
					}
				}
				self_adjoint_evd(h.rb(), s, Some(u.rb_mut()), par, stack, params)?;
			} else {
				// A scalar without drop glue can use the raw write-only view;
				// indexing one would form a `&mut T` before initialization.
				let (h_slice, stack) = stack.make_uninit::<T>(n * n);
				let h_ptr = h_slice.as_mut_ptr() as *mut T;
				for j in 0..n {
					for i in j..n {
						// SAFETY: every written slot is in the n x n stack slice.
						unsafe {
							h_ptr.add(i + j * n).write(a[(j, i)].conj());
						}
					}
				}
				// SAFETY: the lower triangle was initialized above; the upper
				// triangle is never read by `self_adjoint_evd`.
				let h = unsafe {
					MatRef::from_raw_parts(h_ptr as *const T, n, n, 1, n as isize)
				};
				self_adjoint_evd(h, s, Some(u.rb_mut()), par, stack, params)?;
			}
		},
	}
	a.copy_from(u.rb());
	Ok(())
}
/// computes the layout of the workspace required to compute a self-adjoint
/// matrix's pseudoinverse, given the eigendecomposition
pub fn pseudoinverse_from_self_adjoint_evd_scratch<T: ComplexField>(
	dim: usize,
	par: ParShape,
) -> StackReq {
	_ = par;
	temp_mat_scratch::<T>(dim, dim).array(2)
}
/// computes a self-adjoint matrix's pseudoinverse, given the eigendecomposition
/// factors $S$ and $U$
#[track_caller]
pub fn pseudoinverse_from_self_adjoint_evd<T: ComplexField>(
	pinv: MatMut<'_, T>,
	s: DiagRef<'_, T>,
	u: MatRef<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	pseudoinverse_from_self_adjoint_evd_with_tolerance(
		pinv,
		s,
		u,
		zero(),
		eps::<T::Real>() * from_f64::<T::Real>(u.ncols() as f64),
		par,
		stack,
	);
}
/// computes a self-adjoint matrix's pseudoinverse, given the eigendecomposition
/// factors $S$ and $U$, and tolerance parameters for determining zero
/// eigenvalues
#[track_caller]
pub fn pseudoinverse_from_self_adjoint_evd_with_tolerance<T: ComplexField>(
	pinv: MatMut<'_, T>,
	s: DiagRef<'_, T>,
	u: MatRef<'_, T>,
	abs_tol: T::Real,
	rel_tol: T::Real,
	par: Par,
	stack: &mut MemStack,
) {
	let s = s.column_vector();
	let mut pinv = pinv;
	let n = u.ncols();
	assert!(all(u.nrows() == n, u.ncols() == n, s.nrows() == n));
	let smax = s.norm_max();
	let tol = abs_tol.fmax(rel_tol * smax);
	let (mut u_trunc, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let (mut up_trunc, _) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let mut u_trunc = u_trunc.as_mat_mut();
	let mut up_trunc = up_trunc.as_mat_mut();
	let mut len = 0;
	for j in 0..n {
		let x = s[j].absmax();
		if x > tol {
			let p = &s[j].real().recip();
			u_trunc.rb_mut().col_mut(len).copy_from(u.col(j));
			z!(up_trunc.rb_mut().col_mut(len), u.col(j))
				.for_each(|uz!(dst, src)| *dst = src.mul_real(p));
			len += 1;
		}
	}
	let u_trunc = u_trunc.get(.., ..len);
	let up_trunc = up_trunc.get(.., ..len);
	linalg::matmul::triangular::matmul(
		pinv.rb_mut(),
		BlockStructure::TriangularLower,
		Accum::Replace,
		up_trunc.rb(),
		BlockStructure::Rectangular,
		u_trunc.rb().adjoint(),
		BlockStructure::Rectangular,
		one(),
		par,
	);
	for j in 0..n {
		for i in 0..j {
			pinv[(i, j)] = pinv[(j, i)].conj();
		}
	}
}
fn dot2x1<T: RealField>(
	lhs0: RowRef<'_, T>,
	lhs1: RowRef<'_, T>,
	rhs: ColRef<'_, T>,
) -> (T, T) {
	let n = rhs.nrows();
	assert!(all(lhs0.ncols() == n, lhs1.ncols() == n));
	let mut acc00 = zero::<T>();
	let mut acc01 = zero::<T>();
	let mut acc10 = zero::<T>();
	let mut acc11 = zero::<T>();
	let n2 = n / 2 * 2;
	let mut i = 0;
	while i < n2 {
		acc00 += &lhs0[i] * &rhs[i];
		acc10 += &lhs1[i] * &rhs[i];
		acc01 += &lhs0[i + 1] * &rhs[i + 1];
		acc11 += &lhs1[i + 1] * &rhs[i + 1];
		i += 2;
	}
	while i < n {
		acc00 += &lhs0[i] * &rhs[i];
		acc10 += &lhs1[i] * &rhs[i];
		i += 1;
	}
	(acc00 + acc01, acc10 + acc11)
}
fn dot2x2<T: RealField>(
	lhs0: RowRef<'_, T>,
	lhs1: RowRef<'_, T>,
	rhs0: ColRef<'_, T>,
	rhs1: ColRef<'_, T>,
) -> (T, T, T, T) {
	let n = rhs0.nrows();
	assert!(all(lhs0.ncols() == n, lhs1.ncols() == n));
	let mut acc0 = zero::<T>();
	let mut acc1 = zero::<T>();
	let mut acc2 = zero::<T>();
	let mut acc3 = zero::<T>();
	let mut i = 0;
	while i < n {
		acc0 += &lhs0[i] * &rhs0[i];
		acc1 += &lhs1[i] * &rhs0[i];
		acc2 += &lhs0[i] * &rhs1[i];
		acc3 += &lhs1[i] * &rhs1[i];
		i += 1;
	}
	(acc0, acc1, acc2, acc3)
}
/// Normalizes the eigenvector columns of `u` to unit 2-norm. For a real Schur
/// form `h`, a conjugate pair `j`, `j + 1` (`h[(j + 1, j)] != 0`) is scaled by a
/// common factor so the represented complex eigenvector `re + i * im` has unit
/// 2-norm. This is the normalization contract `xGEEV` provides.
fn normalize_eigenvectors<T: ComplexField>(
	mut u: MatMut<'_, T>,
	h: MatRef<'_, T>,
) {
	let n = u.nrows();
	let mut j = 0;
	while j < n {
		let paired = T::IS_REAL && j + 1 < n && h[(j + 1, j)] != zero::<T>();
		let nrm = if paired {
			u.rb().col(j).norm_l2().hypot(u.rb().col(j + 1).norm_l2())
		} else {
			u.rb().col(j).norm_l2()
		};
		if nrm != zero::<T::Real>() {
			let inv: T = nrm.recip().to_cplx();
			for i in 0..n {
				u[(i, j)] *= inv.copy();
				if paired {
					u[(i, j + 1)] *= inv.copy();
				}
			}
		}
		j += if paired { 2 } else { 1 };
	}
}
/// Returns `false` if a returned eigenvector column is nonfinite or
/// degenerate, which means the normalization contract could not be met.
fn eigenvectors_ok<T: ComplexField>(u: MatRef<'_, T>) -> bool {
	u.is_all_finite()
		&& (0..u.ncols()).all(|j| u.col(j).norm_l2() > zero::<T::Real>())
}
/// `eps * (|re| + |im|)`, summed after the scaling so that it does not overflow for an entry
/// near the top of the range.
fn eps_abs1<T: ComplexField>(x: &T) -> T::Real {
	let eps = eps::<T::Real>();
	&eps * &x.real().abs() + &eps * &x.imag().abs()
}
/// The shift clamp of the back substitution for an eigenvalue `lambda` of a Schur form `A`:
/// a shift `A[i, i] - lambda` smaller than this is replaced by it.
///
/// It is `eps * max(|lambda|, max |a_ij|)` (`|re| + |im|` for complex values, scaled by `eps`
/// first so that it does not overflow), over the upper triangle and the `subdiag` subdiagonals
/// below it (`1` for a real Schur form, `0` for a triangular one). It is relative to the
/// eigenvalue and the largest entry and not to the size of the matrix. LAPACK's `?TREVC` uses
/// `max(ulp * (|wr| + |wi|), safmin * n / ulp)`, on a matrix that `?GEEV` has scaled into range
/// first. faer does not scale, so the floor follows the entries instead; it is at least
/// `min_positive * eps`, the smallest positive subnormal, so a Schur form of subnormal entries
/// still has a nonzero clamp.
///
/// This was `eps * sum |a_ij|` over the whole Schur form. That grows with `n`, and a clamped row
/// leaves a residual of the size of the clamp in the eigenvector, so the GET22 residual ratio grew
/// with `n` too: `(2n - 1) / 2` on a Jordan block, against LAPACK's 0.5 (#112). A clamp this small
/// is only range safe on a Schur form whose entries are near one, which [`scaled_into_range`]
/// provides, as `?GEEV`'s scaling does for `?TREVC`.
fn entry_floor<T: ComplexField>(A: MatRef<'_, T>, subdiag: usize) -> T::Real {
	let n = A.nrows();
	let mut m = min_positive::<T::Real>() * eps::<T::Real>();
	for j in 0..n {
		for i in 0..Ord::min(j + 1 + subdiag, n) {
			m = m.fmax(eps_abs1(&A[(i, j)]));
		}
	}
	m
}
/// For a Schur form whose largest entry is far from one (outside `[2^-20,
/// 2^20]`), the two factors whose product is the power of two that brings its
/// largest entry into `[1, 2)`; `None` when it is already in range.
/// [`scaled_into_range`] applies them. The power is split in two so that
/// neither factor overflows.
fn range_scaling<T: ComplexField>(
	A: MatRef<'_, T>,
	subdiag: usize,
) -> Option<(T::Real, T::Real)> {
	let n = A.nrows();
	let rows = |j: usize| Ord::min(j + 1 + subdiag, n);
	let mut m = zero::<T::Real>();
	for j in 0..n {
		for i in 0..rows(j) {
			m = m.fmax(A[(i, j)].real().abs()).fmax(A[(i, j)].imag().abs());
		}
	}
	let one = one::<T::Real>();
	let two = from_f64::<T::Real>(2.0);
	let half = from_f64::<T::Real>(0.5);
	if m == zero::<T::Real>()
		|| !m.is_finite()
		// 2^-20 and 2^20, written out: `f64::powi` needs `std`
		|| (m >= from_f64::<T::Real>(9.5367431640625e-7) && m <= from_f64::<T::Real>(1048576.0))
	{
		return None;
	}
	// `m * 2^k` in `[1, 2)`
	let mut k = 0i32;
	let mut mm = m;
	while mm >= two {
		mm *= &half;
		k -= 1;
	}
	while mm < one {
		mm *= &two;
		k += 1;
	}
	let pow = |e: i32| {
		let base = if e >= 0 { two.copy() } else { half.copy() };
		let mut f = one.copy();
		for _ in 0..e.unsigned_abs() {
			f *= &base;
		}
		f
	};
	Some((pow(k / 2), pow(k - k / 2)))
}
/// Writes the Schur form `A` scaled by the factors of [`range_scaling`] into
/// the column-major `out`, with zeros below its `subdiag` subdiagonals. The
/// eigenvectors do not change. The back substitution's clamp ([`entry_floor`])
/// is relative to the entries, so without this a Schur form near the top of the
/// range overflowed in the products with the back-substituted entries (about `1
/// / eps`) before the solvers' rescaling ran, and one near the bottom had a
/// clamp whose complex reciprocal overflows (#112). `?GEEV` scales its input
/// for `?TREVC` the same way.
///
/// The copy is borrowed from the caller's stack
/// ([`scaled_into_range_scratch`]): it was an owned `Mat`, which a caller that
/// preallocates the declared workspace could not cover (#270).
fn scaled_into_range<T: ComplexField>(
	A: MatRef<'_, T>,
	subdiag: usize,
	(fa, fb): &(T::Real, T::Real),
	out: MatMut<'_, T>,
) {
	let n = A.nrows();
	let mut out = out;
	for j in 0..n {
		let rows = Ord::min(j + 1 + subdiag, n);
		for i in 0..n {
			out[(i, j)] = if i < rows {
				A[(i, j)].mul_real(fa).mul_real(fb)
			} else {
				zero::<T>()
			};
		}
	}
}
/// Workspace of the range-scaled copy of a `dim` by `dim` Schur form that
/// [`evd_from_real_schur_imp`] and [`evd_from_cplx_schur_imp`] take from their
/// stack when the entries are out of range. A caller reserves it alongside the
/// eigenvector matrix those functions write, since both are live at once.
pub(crate) fn scaled_into_range_scratch<T: ComplexField>(
	dim: usize,
) -> StackReq {
	temp_mat_scratch::<T>(dim, dim)
}
/// Right eigenvectors of the real Schur form `A` into `V`, back-substituted on
/// a copy of `A` scaled into range when its entries are far from one
/// ([`scaled_into_range`]); the copy comes from `stack`, which needs
/// [`scaled_into_range_scratch`]. Callers normalize and classify the
/// result against their own, unscaled `A`.
pub(crate) fn evd_from_real_schur_imp<T: RealField>(
	A: MatRef<'_, T>,
	V: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: EvdFromSchurParams,
) {
	let n = A.nrows();
	match range_scaling(A, 1) {
		None => evd_from_real_schur_in_range(A, V, par, params),
		Some(f) => {
			let (mut S, _) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
			let mut S = S.as_mat_mut();
			scaled_into_range(A, 1, &f, S.rb_mut());
			evd_from_real_schur_in_range(S.rb(), V, par, params)
		},
	}
}
fn evd_from_real_schur_in_range<T: RealField>(
	A: MatRef<'_, T>,
	V: MatMut<'_, T>,
	mut par: Par,
	params: EvdFromSchurParams,
) {
	let one = one::<T>;
	let zero = zero::<T>;
	let mut V = V;
	let n = A.nrows();
	let floor = entry_floor(A, 1);
	let mut k = n;
	loop {
		if k == 0 {
			break;
		}
		k -= 1;
		if k == 0 || A[(k, k - 1)] == zero() {
			let p = &A[(k, k)].copy();
			V[(k, k)] = one();
			for i in 0..k {
				V[(i, k)] = -&A[(i, k)];
			}
			let scale = solve_real_shifted_upper_quasi_triangular_system(
				A.submatrix(0, 0, k, k),
				p.copy(),
				V.rb_mut().subrows_mut(0, k).col_mut(k),
				eps_abs1(p).fmax(floor.copy()),
				par.reborrow(),
				params,
			);
			// The pivot is not part of the back-substituted slice, so it must
			// carry the accumulated rescaling factor for the column direction
			// to be preserved.
			V[(k, k)] *= scale;
		} else {
			let p = &A[(k, k)].copy();
			let q = &(A[(k, k - 1)].abs().sqrt() * A[(k - 1, k)].abs().sqrt());
			if A[(k - 1, k)].abs() >= A[(k, k - 1)].abs() {
				V[(k - 1, k - 1)] = one();
				V[(k, k)] = q / &A[(k - 1, k)];
			} else {
				V[(k - 1, k - 1)] = -q / &A[(k, k - 1)];
				V[(k, k)] = one();
			}
			V[(k - 1, k)] = zero();
			V[(k, k - 1)] = zero();
			for i in 0..k - 1 {
				V[(i, k - 1)] = -&V[(k - 1, k - 1)] * &A[(i, k - 1)];
				V[(i, k)] = -&V[(k, k)] * &A[(i, k)];
			}
			let scale = solve_cplx_shifted_upper_quasi_triangular_system(
				A.submatrix(0, 0, k - 1, k - 1),
				p.copy(),
				q.copy(),
				V.rb_mut().submatrix_mut(0, k - 1, k - 1, 2),
				(eps_abs1(p) + eps_abs1(q)).fmax(floor.copy()),
				par.reborrow(),
				params,
			);
			V[(k - 1, k - 1)] *= scale.copy();
			V[(k, k)] *= scale;
			k -= 1;
		}
	}
}
/// Complex counterpart of [`evd_from_real_schur_imp`] for the upper triangular
/// `A` (conjugated when `conj_A` is [`Conj::Yes`]), with the same `stack`
/// requirement.
pub(crate) fn evd_from_cplx_schur_imp<T: ComplexField>(
	A: MatRef<'_, T>,
	conj_A: Conj,
	V: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: EvdFromSchurParams,
) {
	let n = A.nrows();
	match range_scaling(A, 0) {
		None => evd_from_cplx_schur_in_range(A, conj_A, V, par, params),
		Some(f) => {
			let (mut S, _) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
			let mut S = S.as_mat_mut();
			scaled_into_range(A, 0, &f, S.rb_mut());
			evd_from_cplx_schur_in_range(S.rb(), conj_A, V, par, params)
		},
	}
}
fn evd_from_cplx_schur_in_range<T: ComplexField>(
	A: MatRef<'_, T>,
	conj_A: Conj,
	V: MatMut<'_, T>,
	mut par: Par,
	params: EvdFromSchurParams,
) {
	let one = one::<T>;
	let mut V = V;
	let n = A.nrows();
	let floor = entry_floor(A, 0);
	let mut k = n;
	loop {
		if k == 0 {
			break;
		}
		k -= 1;
		let p = &(if conj_A == Conj::Yes {
			A[(k, k)].conj()
		} else {
			A[(k, k)].copy()
		});
		V[(k, k)] = one();
		if conj_A == Conj::Yes {
			for i in 0..k {
				V[(i, k)] = -A[(i, k)].conj();
			}
		} else {
			for i in 0..k {
				V[(i, k)] = -&A[(i, k)];
			}
		}
		let scale = solve_shifted_upper_triangular_system(
			A.submatrix(0, 0, k, k),
			conj_A,
			p.copy(),
			V.rb_mut().subrows_mut(0, k).col_mut(k),
			eps_abs1(p).fmax(floor.copy()),
			par.reborrow(),
			params,
		);
		let scale: T = scale.to_cplx();
		V[(k, k)] *= scale;
	}
}
fn solve_real_shifted_upper_quasi_triangular_system<T: RealField>(
	A: MatRef<'_, T>,
	p: T,
	x: ColMut<'_, T>,
	eps_norm: T,
	mut par: Par,
	params: EvdFromSchurParams,
) -> T {
	let n = A.nrows();
	let one = one::<T>;
	let zero = zero::<T>;
	let p = &p;
	let mut x = x;
	// While the shift `A[i, i] - p` is clamped to `eps_norm`, back
	// substitution can grow the solution by `1 / eps_norm` per row and
	// overflow for finite input. Whenever a computed entry exceeds this bound
	// the whole slice is rescaled; the factor is also returned so the caller
	// can apply it to the pivot entry, keeping the eigenvector direction.
	let big = sqrt_max_positive::<T>();
	let mut scale = one();
	if par.degree() == 0 || n < params.recursion_threshold {
		let mut i = n;
		loop {
			if i == 0 {
				break;
			}
			i -= 1;
			if i == 0 || A[(i, i - 1)] == zero() {
				let dot = linalg::matmul::dot::inner_prod(
					A.row(i).subcols(i + 1, n - i - 1),
					Conj::No,
					x.rb().subrows(i + 1, n - i - 1),
					Conj::No,
				);
				x[i] -= dot;
				let mut z = &A[(i, i)] - p;
				if z.abs() < eps_norm {
					z = eps_norm.copy();
				}
				if x[i] != zero() {
					x[i] /= z;
				}
				let m = x[i].abs();
				if m > big {
					let r = m.recip();
					for j in 0..x.nrows() {
						x[j] *= r.copy();
					}
					scale *= r;
				}
			} else {
				let (dot0, dot1) = dot2x1(
					A.row(i - 1).subcols(i + 1, n - i - 1),
					A.row(i).subcols(i + 1, n - i - 1),
					x.rb().subrows(i + 1, n - i - 1),
				);
				x[i - 1] -= dot0;
				x[i] -= dot1;
				// The same `?LALN2` solve as for a complex shift, with a zero
				// imaginary part. The inverse through `a^2 - b c` underflowed to a
				// zero determinant for a block whose entries are below the square
				// root of the smallest positive number, and returned `inf`.
				let ((y0, _), (y1, _)) = solve_shifted_2x2_cplx(
					(&A[(i, i)] - p, zero()),
					A[(i - 1, i)].copy(),
					A[(i, i - 1)].copy(),
					(x[i - 1].copy(), zero()),
					(x[i].copy(), zero()),
					&eps_norm,
				);
				(x[i - 1], x[i]) = (y0, y1);
				let a0 = x[i - 1].abs();
				let a1 = x[i].abs();
				let m = if a0 > a1 { a0 } else { a1 };
				if m > big {
					let r = m.recip();
					for j in 0..x.nrows() {
						x[j] *= r.copy();
					}
					scale *= r;
				}
				i -= 1;
			}
		}
		scale
	} else {
		let mut mid = n / 2;
		if A[(mid, mid - 1)] != zero() {
			mid -= 1;
		}
		let (A00, A01, _, A11) = A.split_at(mid, mid);
		let (mut x0, mut x1) = x.rb_mut().split_at_row_mut(mid);
		let f1 = solve_real_shifted_upper_quasi_triangular_system(
			A11,
			p.copy(),
			x1.rb_mut(),
			eps_norm.copy(),
			par.reborrow(),
			params,
		);
		// The right block may have been rescaled; the left block's pending
		// right-hand side must carry the same factor for the coupled system to
		// stay consistent.
		for j in 0..x0.nrows() {
			x0[j] *= f1.copy();
		}
		linalg::matmul::matmul(
			x0.rb_mut().as_mat_mut(),
			Accum::Add,
			A01,
			x1.rb().as_mat(),
			-one(),
			par.reborrow(),
		);
		let f0 = solve_real_shifted_upper_quasi_triangular_system(
			A00,
			p.copy(),
			x0.rb_mut(),
			eps_norm,
			par,
			params,
		);
		for j in 0..x1.nrows() {
			x1[j] *= f0.copy();
		}
		f0 * f1
	}
}
/// Solves `[[a, b], [c, a]] [x0, x1]^T = [r0, r1]^T` for complex `a` (as `(re, im)`), real
/// `b`, `c` and complex right-hand sides, as LAPACK's `?LALN2` does for a complex shift of a
/// 2 x 2 block: when every entry is below `smin` in `|re| + |im|`, the block is taken as
/// `smin * I`; otherwise Gaussian elimination with complete pivoting, with the second pivot
/// raised to `smin` when it is smaller. The caller rescales a large solution.
fn solve_shifted_2x2_cplx<T: RealField>(
	a: (T, T),
	b: T,
	c: T,
	r0: (T, T),
	r1: (T, T),
	smin: &T,
) -> ((T, T), (T, T)) {
	type C<T> = (T, T);
	fn abs1<T: RealField>(z: &C<T>) -> T {
		z.0.abs() + z.1.abs()
	}
	fn mul<T: RealField>(x: &C<T>, y: &C<T>) -> C<T> {
		(&x.0 * &y.0 - &x.1 * &y.1, &x.0 * &y.1 + &x.1 * &y.0)
	}
	fn sub<T: RealField>(x: &C<T>, y: &C<T>) -> C<T> {
		(&x.0 - &y.0, &x.1 - &y.1)
	}
	fn div<T: RealField>(x: &C<T>, y: &C<T>) -> C<T> {
		// scaled by the larger component of `y`, so `|y|^2` neither overflows nor underflows
		let s = y.0.abs().fmax(y.1.abs());
		let (yr, yi) = (&y.0 / &s, &y.1 / &s);
		let (xr, xi) = (&x.0 / &s, &x.1 / &s);
		let d = &yr * &yr + &yi * &yi;
		((&xr * &yr + &xi * &yi) / &d, (&xi * &yr - &xr * &yi) / &d)
	}
	let zero = zero::<T>;
	let m = [[(a.0.copy(), a.1.copy()), (b, zero())], [(c, zero()), a]];
	let (mut p, mut q) = (0usize, 0usize);
	let mut cmax = abs1(&m[0][0]);
	for (i, j) in [(0, 1), (1, 0)] {
		let v = abs1(&m[i][j]);
		if v > cmax {
			cmax = v;
			(p, q) = (i, j);
		}
	}
	if cmax < *smin {
		let inv = smin.recip();
		return ((&r0.0 * &inv, &r0.1 * &inv), (&r1.0 * &inv, &r1.1 * &inv));
	}
	// pivot row `p`, pivot column `q`; the other row and column are `1 - p`, `1 - q`
	let (rp, ro) = if p == 0 { (r0, r1) } else { (r1, r0) };
	let u11 = (m[p][q].0.copy(), m[p][q].1.copy());
	let u12 = (m[p][1 - q].0.copy(), m[p][1 - q].1.copy());
	let l21 = div(&m[1 - p][q], &u11);
	let mut u22 = sub(&m[1 - p][1 - q], &mul(&l21, &u12));
	if abs1(&u22) < *smin {
		u22 = (smin.copy(), zero());
	}
	let y2 = sub(&ro, &mul(&l21, &rp));
	let x2 = div(&y2, &u22);
	let x1 = div(&sub(&rp, &mul(&u12, &x2)), &u11);
	// unknown `q` is `x1`, the other is `x2`
	if q == 0 { (x1, x2) } else { (x2, x1) }
}
fn solve_cplx_shifted_upper_quasi_triangular_system<T: RealField>(
	A: MatRef<'_, T>,
	p: T,
	q: T,
	x: MatMut<'_, T>,
	eps_norm: T,
	mut par: Par,
	params: EvdFromSchurParams,
) -> T {
	let n = A.nrows();
	let one = one::<T>;
	let zero = zero::<T>;
	let p = &p;
	let q = &q;
	let mut x = x;
	let big = sqrt_max_positive::<T>();
	let mut scale = one();
	if par.degree() == 0 || n < params.recursion_threshold {
		let mut i = n;
		loop {
			if i == 0 {
				break;
			}
			i -= 1;
			if i == 0 || A[(i, i - 1)] == zero() {
				let (re, im) = dot2x1(
					x.rb().subrows(i + 1, n - i - 1).col(0).transpose(),
					x.rb().subrows(i + 1, n - i - 1).col(1).transpose(),
					A.row(i).subcols(i + 1, n - i - 1).transpose(),
				);
				x[(i, 0)] = &x[(i, 0)] - re;
				x[(i, 1)] = &x[(i, 1)] - im;
				let mut z_re = &A[(i, i)] - p;
				let mut z_im = -q;
				let mut z = z_re.hypot(&z_im);
				if z < eps_norm {
					z_re = eps_norm.copy();
					z_im = zero();
					z = z_re.copy();
				}
				let z = &z;
				let z_re = &((z_re / z) / z);
				let z_im = &((-z_im / z) / z);
				let x_re = &x[(i, 0)].copy();
				let x_im = &x[(i, 1)].copy();
				x[(i, 0)] = x_re * z_re - x_im * z_im;
				x[(i, 1)] = x_re * z_im + x_im * z_re;
				let a0 = x[(i, 0)].abs();
				let a1 = x[(i, 1)].abs();
				let m = if a0 > a1 { a0 } else { a1 };
				if m > big {
					let r = m.recip();
					for j in 0..x.nrows() {
						x[(j, 0)] *= r.copy();
						x[(j, 1)] *= r.copy();
					}
					scale *= r;
				}
			} else {
				let (re0, re1, im0, im1) = dot2x2(
					A.row(i - 1).subcols(i + 1, n - i - 1),
					A.row(i).subcols(i + 1, n - i - 1),
					x.rb().col(0).subrows(i + 1, n - i - 1),
					x.rb().col(1).subrows(i + 1, n - i - 1),
				);
				x[(i - 1, 0)] = &x[(i - 1, 0)] - re0;
				x[(i - 1, 1)] = &x[(i - 1, 1)] - im0;
				x[(i, 0)] = &x[(i, 0)] - re1;
				x[(i, 1)] = &x[(i, 1)] - im1;
				let a_re = &(&A[(i, i)] - p);
				let a_im = &-q;
				let b = &A[(i - 1, i)];
				let c = &A[(i, i - 1)];
				let r0_re = &x[(i - 1, 0)];
				let r0_im = &x[(i - 1, 1)];
				let r1_re = &x[(i, 0)];
				let r1_im = &x[(i, 1)];
				// `?LALN2`'s complex 2 x 2 solve (#145): complete pivoting, the
				// second pivot kept at least `eps_norm`, and `eps_norm * I` for a
				// block whose entries are all below it. Inverting the block through
				// its determinant compared that determinant (a product of two
				// entries) with the entry-sized `eps_norm`, and clamping only the
				// determinant does not give a perturbed system that is solved.
				let ((y0_re, y0_im), (y1_re, y1_im)) = solve_shifted_2x2_cplx(
					(a_re.copy(), a_im.copy()),
					b.copy(),
					c.copy(),
					(r0_re.copy(), r0_im.copy()),
					(r1_re.copy(), r1_im.copy()),
					&eps_norm,
				);
				x[(i - 1, 0)] = y0_re;
				x[(i - 1, 1)] = y0_im;
				x[(i, 0)] = y1_re;
				x[(i, 1)] = y1_im;
				let mut m = x[(i - 1, 0)].abs();
				let v = x[(i - 1, 1)].abs();
				if v > m {
					m = v;
				}
				let v = x[(i, 0)].abs();
				if v > m {
					m = v;
				}
				let v = x[(i, 1)].abs();
				if v > m {
					m = v;
				}
				if m > big {
					let r = m.recip();
					for j in 0..x.nrows() {
						x[(j, 0)] *= r.copy();
						x[(j, 1)] *= r.copy();
					}
					scale *= r;
				}
				i -= 1;
			}
		}
		scale
	} else {
		let mut mid = n / 2;
		if A[(mid, mid - 1)] != zero() {
			mid -= 1;
		}
		let (A00, A01, _, A11) = A.split_at(mid, mid);
		let (mut x0, mut x1) = x.rb_mut().split_at_row_mut(mid);
		let f1 = solve_cplx_shifted_upper_quasi_triangular_system(
			A11,
			p.copy(),
			q.copy(),
			x1.rb_mut(),
			eps_norm.copy(),
			par.reborrow(),
			params,
		);
		for j in 0..x0.nrows() {
			x0[(j, 0)] *= f1.copy();
			x0[(j, 1)] *= f1.copy();
		}
		linalg::matmul::matmul(
			x0.rb_mut(),
			Accum::Add,
			A01,
			x1.rb(),
			-one(),
			par.reborrow(),
		);
		let f0 = solve_cplx_shifted_upper_quasi_triangular_system(
			A00,
			p.copy(),
			q.copy(),
			x0.rb_mut(),
			eps_norm,
			par,
			params,
		);
		for j in 0..x1.nrows() {
			x1[(j, 0)] *= f0.copy();
			x1[(j, 1)] *= f0.copy();
		}
		f0 * f1
	}
}
fn solve_shifted_upper_triangular_system<T: ComplexField>(
	A: MatRef<'_, T>,
	conj_A: Conj,
	p: T,
	x: ColMut<'_, T>,
	eps_norm: T::Real,
	mut par: Par,
	params: EvdFromSchurParams,
) -> T::Real {
	let n = A.nrows();
	let mut scale = one::<T::Real>();
	let one = one::<T>;
	let zero = zero::<T>;
	let p = &p;
	let mut x = x;
	let big = sqrt_max_positive::<T::Real>();
	if par.degree() == 0 || n < params.recursion_threshold {
		let mut i = n;
		loop {
			if i == 0 {
				break;
			}
			i -= 1;
			let dot = linalg::matmul::dot::inner_prod(
				A.row(i).subcols(i + 1, n - i - 1),
				conj_A,
				x.rb().subrows(i + 1, n - i - 1),
				Conj::No,
			);
			x[i] -= dot;
			let mut z = if conj_A == Conj::Yes {
				A[(i, i)].conj()
			} else {
				A[(i, i)].copy()
			} - p;
			if z.abs() < eps_norm {
				z = eps_norm.to_cplx();
			}
			if x[i] != zero() {
				x[i] *= z.recip();
			}
			let m = x[i].abs();
			if m > big {
				let r = m.recip();
				let rc: T = r.to_cplx();
				for j in 0..x.nrows() {
					x[j] *= rc.copy();
				}
				scale *= r;
			}
		}
		scale
	} else {
		let mid = n / 2;
		let (A00, A01, _, A11) = A.split_at(mid, mid);
		let (mut x0, mut x1) = x.rb_mut().split_at_row_mut(mid);
		let f1 = solve_shifted_upper_triangular_system(
			A11,
			conj_A,
			p.copy(),
			x1.rb_mut(),
			eps_norm.copy(),
			par.reborrow(),
			params,
		);
		let f1c: T = f1.to_cplx();
		for j in 0..x0.nrows() {
			x0[j] *= f1c.copy();
		}
		linalg::matmul::matmul_with_conj(
			x0.rb_mut().as_mat_mut(),
			Accum::Add,
			A01,
			conj_A,
			x1.rb().as_mat(),
			Conj::No,
			-one(),
			par.reborrow(),
		);
		let f0 = solve_shifted_upper_triangular_system(
			A00,
			conj_A,
			p.copy(),
			x0.rb_mut(),
			eps_norm,
			par,
			params,
		);
		let f0c: T = f0.to_cplx();
		for j in 0..x1.nrows() {
			x1[j] *= f0c.copy();
		}
		f0 * f1
	}
}
/// computes the layout of the workspace required to compute a matrix's
/// eigendecomposition
pub fn evd_scratch<T: ComplexField>(
	dim: usize,
	eigen_left: ComputeEigenvectors,
	eigen_right: ComputeEigenvectors,
	par: ParShape,
	params: Spec<EvdParams, T>,
) -> StackReq {
	let n = dim;
	if n == 0 {
		return StackReq::EMPTY;
	}
	let compute_eigen = eigen_left == ComputeEigenvectors::Yes
		|| eigen_right == ComputeEigenvectors::Yes;
	let bs = linalg::qr::no_pivoting::factor::recommended_block_size::<T>(
		n - 1,
		n - 1,
	);
	let H = temp_mat_scratch::<T>(n, n);
	// the eigenvectors of the Schur form and its range-scaled copy, live at
	// once
	let X = temp_mat_scratch::<T>(n, n).and(scaled_into_range_scratch::<T>(n));
	let Z = temp_mat_scratch::<T>(n, if compute_eigen { n } else { 0 });
	let householder = temp_mat_scratch::<T>(bs, n);
	let apply = linalg::householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<T>(n - 1, bs, n - 1);
	let phase1 = householder.and(
		hessenberg::hessenberg_in_place_scratch::<T>(
			n,
			bs,
			par,
			params.hessenberg.into(),
		)
		.or(apply),
	);
	let qr = schur::multishift_qr_scratch::<T>(
		n,
		n,
		compute_eigen,
		compute_eigen,
		par,
		params.schur,
	);
	if params.balance == BalanceJob::None {
		return StackReq::all_of(&[H, Z, StackReq::any_of(&[phase1, qr, X])]);
	}
	// the off-block update and the back-transform of the eigenvectors fit in
	// `X`'s workspace
	StackReq::all_of(&[
		H,
		Z,
		balance_meta_scratch::<T>(n, params.balance),
		StackReq::any_of(&[
			balance::balance_counted_scratch(n),
			phase1,
			qr,
			update_off_blocks_scratch::<T>(n),
			X.and(unbalance_rows_scratch::<T>(n)),
		]),
	])
}
/// Workspace for [`hessenberg_schur_real`] and
/// [`hessenberg_schur_cplx`].
///
/// # Examples
/// ```
/// use colmat::Par;
/// use colmat::linalg::evd::hessenberg_schur_scratch;
/// let req =
///     hessenberg_schur_scratch::<f64>(3, true, colmat::ParShape::Seq, Default::default());
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn hessenberg_schur_scratch<T: ComplexField>(
	dim: usize,
	compute_z: bool,
	par: ParShape,
	params: Spec<SchurParams, T>,
) -> StackReq {
	schur::multishift_qr_scratch::<T>(dim, dim, true, compute_z, par, *params)
}
/// Overwrites an upper-Hessenberg `h` with its real Schur form `t`.
/// Updates optional `z` to `z * q`, where `h_original = q * t * q.transpose()`.
/// Real conjugate pairs have equal diagonal entries, opposite-sign
/// off-diagonals, and eigenvalues `wr ± i wi`, with the positive imaginary part
/// first. `wr` and `wi` each have length `n`; `z`, when present, is `n` by `n`.
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch. The input must
/// be upper Hessenberg (entries below its first subdiagonal must be zero).
///
/// # Errors
/// Returns [`EvdError::NoConvergence`] for nonfinite input or QR
/// nonconvergence. After nonconvergence, `h` and `z` contain the accumulated
/// similarity updates.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::evd::*;
/// use colmat::{Col, Mat, Par};
/// let mut h = colmat::mat![[1.0f64, 2.0], [-2.0, 1.0]];
/// let mut z = Mat::identity(2, 2);
/// let (mut wr, mut wi) = (Col::zeros(2), Col::zeros(2));
/// let mut mem = MemBuffer::new(hessenberg_schur_scratch::<f64>(
///     2,
///     true,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// hessenberg_schur_real(
///     h.as_mut(),
///     Some(z.as_mut()),
///     wr.as_mut(),
///     wi.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert!(wi[0] > 0.0 && wi[1] < 0.0);
/// ```
pub fn hessenberg_schur_real<T: RealField>(
	mut h: MatMut<'_, T>,
	z: Option<MatMut<'_, T>>,
	mut wr: ColMut<'_, T>,
	mut wi: ColMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SchurParams, T>,
) -> Result<(), EvdError> {
	let n = h.nrows();
	assert!(h.ncols() == n && wr.nrows() == n && wi.nrows() == n);
	if let Some(z) = z.rb() {
		assert!(z.nrows() == n && z.ncols() == n);
	}
	if !h.is_all_finite() {
		return Err(EvdError::NoConvergence);
	}
	if n <= 1 {
		if n == 1 {
			wr[0] = h[(0, 0)].copy();
			wi[0] = zero();
		}
		return Ok(());
	}
	let (info, _, _) = schur::real_schur::multishift_qr(
		true,
		h.rb_mut(),
		z,
		wr,
		wi,
		0,
		n,
		par,
		stack,
		*params,
	);
	if info != 0 {
		return Err(EvdError::NoConvergence);
	}
	// The QR kernel uses entries below the Hessenberg band as workspace.
	for j in 0..n {
		for i in j + 2..n {
			h[(i, j)] = zero();
		}
	}
	Ok(())
}
/// Complex counterpart of [`hessenberg_schur_real`]: `h` becomes upper
/// triangular, `w` receives its diagonal, and optional `z` becomes `z * q`.
/// The similarity is `h_original = q * t * q.adjoint()`.
///
/// # Panics
/// Panics on incompatible dimensions, a real scalar type, or insufficient
/// scratch; `h` must be upper Hessenberg.
///
/// # Errors
/// Returns [`EvdError::NoConvergence`] for nonfinite input or QR
/// nonconvergence; accumulated similarity updates remain in `h` and `z`.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::evd::*;
/// use colmat::{Col, Mat, Par, c64};
/// let mut h = Mat::<c64>::identity(2, 2);
/// let mut w = Col::zeros(2);
/// let mut mem = MemBuffer::new(hessenberg_schur_scratch::<c64>(
///     2,
///     false,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// hessenberg_schur_cplx(
///     h.as_mut(),
///     None,
///     w.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert_eq!(w[0], c64::new(1.0, 0.0));
/// ```
pub fn hessenberg_schur_cplx<T: ComplexField>(
	mut h: MatMut<'_, T>,
	z: Option<MatMut<'_, T>>,
	mut w: ColMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SchurParams, T>,
) -> Result<(), EvdError> {
	assert!(!T::IS_REAL);
	let n = h.nrows();
	assert!(h.ncols() == n && w.nrows() == n);
	if let Some(z) = z.rb() {
		assert!(z.nrows() == n && z.ncols() == n);
	}
	if !h.is_all_finite() {
		return Err(EvdError::NoConvergence);
	}
	if n <= 1 {
		if n == 1 {
			w[0] = h[(0, 0)].copy();
		}
		return Ok(());
	}
	let (info, _, _) = schur::complex_schur::multishift_qr(
		true,
		h.rb_mut(),
		z,
		w,
		0,
		n,
		par,
		stack,
		*params,
	);
	if info != 0 {
		return Err(EvdError::NoConvergence);
	}
	// Return a full triangular matrix, without the QR kernel's workspace.
	for j in 0..n {
		for i in j + 1..n {
			h[(i, j)] = zero();
		}
	}
	Ok(())
}
/// The workspace of the balancing metadata (`perm` and `scale`) of the
/// drivers; empty for [`BalanceJob::None`].
fn balance_meta_scratch<T: ComplexField>(
	n: usize,
	job: BalanceJob,
) -> StackReq {
	if job == BalanceJob::None {
		StackReq::EMPTY
	} else {
		StackReq::new::<usize>(n).and(StackReq::new::<T::Real>(n))
	}
}
/// The Hessenberg reduction and the QR iteration of the active block `H` (the
/// `m x m` range `ilo..ihi` of a balanced matrix, or the whole matrix), with
/// the optional accumulation of its Schur vectors into `Q` (output only). `s`
/// (and `s_im`) receive its eigenvalues. Entries below the first subdiagonal
/// of `H` are left as the QR kernel's workspace.
#[allow(clippy::too_many_arguments)] // the kernels' parameters, passed through
#[allow(clippy::missing_transmute_annotations)] // the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
fn active_block_schur<T: ComplexField>(
	want_t: bool,
	mut H: MatMut<'_, T>,
	mut Q: Option<MatMut<'_, T>>,
	mut s: ColMut<'_, T>,
	mut s_im: Option<ColMut<'_, T>>,
	mut par: Par,
	stack: &mut MemStack,
	hessenberg_params: HessenbergParams,
	schur_params: SchurParams,
) -> Result<(), EvdError> {
	let m = H.nrows();
	if m == 0 {
		return Ok(());
	}
	if m == 1 {
		if let Some(mut Q) = Q {
			Q[(0, 0)] = one();
		}
		s[0] = H[(0, 0)].copy();
		if let Some(mut s_im) = s_im {
			s_im[0] = zero();
		}
		return Ok(());
	}
	#[cfg(all(test, feature = "std"))]
	balance::work_counter::add_kernel(m * m);
	let bs = householder_block_size::<T>(m);
	{
		let (mut householder, stack) =
			unsafe { temp_mat_uninit::<T, _, _>(bs, m - 1, stack) };
		let mut householder = householder.as_mat_mut();
		hessenberg::hessenberg_in_place(
			H.rb_mut(),
			householder.rb_mut(),
			par.reborrow(),
			stack,
			hessenberg_params.into(),
		);
		if let Some(mut Q) = Q.rb_mut() {
			Q.fill(zero());
			Q.rb_mut().diagonal_mut().fill(one());
			linalg::householder::apply_block_householder_sequence_on_the_right_in_place_with_conj(
				H.rb().submatrix(1, 0, m - 1, m - 1),
				householder.rb(),
				Conj::No,
				Q.rb_mut().submatrix_mut(1, 1, m - 1, m - 1),
				par.reborrow(),
				stack,
			);
		}
		for j in 0..m {
			for i in j + 2..m {
				H[(i, j)] = zero();
			}
		}
	}
	let info = if const { T::IS_REAL } {
		schur::real_schur::multishift_qr::<T::Real>(
			want_t,
			unsafe { core::mem::transmute(H.rb_mut()) },
			unsafe { core::mem::transmute(Q.rb_mut()) },
			unsafe { core::mem::transmute(s.rb_mut()) },
			unsafe { core::mem::transmute(s_im.rb_mut().unwrap()) },
			0,
			m,
			par.reborrow(),
			stack,
			schur_params,
		)
		.0
	} else {
		schur::complex_schur::multishift_qr::<T>(
			want_t,
			H.rb_mut(),
			Q.rb_mut(),
			s.rb_mut(),
			0,
			m,
			par.reborrow(),
			stack,
			schur_params,
		)
		.0
	};
	if info != 0 {
		return Err(EvdError::NoConvergence);
	}
	Ok(())
}
/// Workspace of [`update_off_blocks`] for an `n x n` matrix.
fn update_off_blocks_scratch<T: ComplexField>(n: usize) -> StackReq {
	temp_mat_scratch::<T>(n, n)
}
/// Completes the similarity of the active block `lo..hi` of `H`, whose Schur
/// vectors are `Q`, on the rest of the matrix (`?HSEQR`'s `wantt` update of the
/// rows and columns outside `ilo..ihi`): `H[..lo, lo..hi] <- H[..lo, lo..hi] Q`
/// and `H[lo..hi, hi..] <- Q^H H[lo..hi, hi..]`. The blocks below the active
/// block are zero after balancing and stay zero.
fn update_off_blocks<T: ComplexField>(
	mut H: MatMut<'_, T>,
	Q: MatRef<'_, T>,
	lo: usize,
	hi: usize,
	mut par: Par,
	stack: &mut MemStack,
) {
	let n = H.nrows();
	let m = hi - lo;
	if m == 0 {
		return;
	}
	#[cfg(all(test, feature = "std"))]
	balance::work_counter::add_kernel(m * (lo + (n - hi)));
	if lo > 0 {
		let (mut tmp, _) = unsafe { temp_mat_uninit::<T, _, _>(lo, m, stack) };
		let mut tmp = tmp.as_mat_mut();
		linalg::matmul::matmul(
			tmp.rb_mut(),
			Accum::Replace,
			H.rb().submatrix(0, lo, lo, m),
			Q,
			one(),
			par.reborrow(),
		);
		H.rb_mut().submatrix_mut(0, lo, lo, m).copy_from(tmp.rb());
	}
	if hi < n {
		let (mut tmp, _) =
			unsafe { temp_mat_uninit::<T, _, _>(m, n - hi, stack) };
		let mut tmp = tmp.as_mat_mut();
		linalg::matmul::matmul(
			tmp.rb_mut(),
			Accum::Replace,
			Q.adjoint(),
			H.rb().submatrix(lo, hi, m, n - hi),
			one(),
			par.reborrow(),
		);
		H.rb_mut()
			.submatrix_mut(lo, hi, m, n - hi)
			.copy_from(tmp.rb());
	}
}
/// Workspace of [`unbalance_rows`] for `n` rows.
fn unbalance_rows_scratch<T: ComplexField>(n: usize) -> StackReq {
	temp_mat_scratch::<T>(n, 1)
}
/// Maps the rows of `x` from the balanced matrix back to the input
/// (`?GEBAK`): `x_out[perm[i]] = x[i] * scale[i]` for right eigenvectors and
/// Schur vectors, `x[i] / scale[i]` for left eigenvectors. The scales are
/// powers of two, so this rounds only on underflow.
fn unbalance_rows<T: ComplexField>(
	mut x: MatMut<'_, T>,
	perm: &[usize],
	scale: &[T::Real],
	left: bool,
	stack: &mut MemStack,
) {
	let n = x.nrows();
	let (mut tmp, _) = unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
	let mut tmp = tmp.as_mat_mut().col_mut(0);
	for j in 0..x.ncols() {
		for i in 0..n {
			let f = if left {
				scale[i].recip()
			} else {
				scale[i].copy()
			};
			tmp[perm[i]] = x[(i, j)].mul_pow2(f);
		}
		x.rb_mut().col_mut(j).copy_from(tmp.rb());
	}
}
fn householder_block_size<T: ComplexField>(n: usize) -> usize {
	linalg::qr::no_pivoting::factor::recommended_block_size::<T>(n - 1, n - 1)
}
/// Workspace of [`schur_form`] for an `n x n` matrix.
fn schur_form_scratch<T: ComplexField>(
	n: usize,
	compute_z: bool,
	par: ParShape,
	params: &SchurDecompParams,
) -> StackReq {
	if n <= 1 {
		return StackReq::EMPTY;
	}
	let bs = householder_block_size::<T>(n);
	let householder = temp_mat_scratch::<T>(bs, n - 1);
	let hessenberg = hessenberg::hessenberg_in_place_scratch::<T>(
		n,
		bs,
		par,
		params.hessenberg.into(),
	);
	// with balancing, the active block's Schur vectors are kept for the
	// off-block update even when `Z` is not requested
	let balancing = params.balance != BalanceJob::None;
	let accumulate = compute_z || balancing;
	let phase1 = if accumulate {
		let apply = linalg::householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<T>(
			n - 1,
			bs,
			n - 1,
		);
		householder.and(hessenberg.or(apply))
	} else {
		householder.and(hessenberg)
	};
	let qr = schur::multishift_qr_scratch::<T>(
		n,
		n,
		true,
		accumulate,
		par,
		params.schur,
	);
	if !balancing {
		return StackReq::any_of(&[phase1, qr]);
	}
	StackReq::all_of(&[
		balance_meta_scratch::<T>(n, params.balance),
		temp_mat_scratch::<T>(n, if compute_z { 0 } else { n }),
		StackReq::any_of(&[
			balance::balance_counted_scratch(n),
			phase1,
			qr,
			update_off_blocks_scratch::<T>(n),
			unbalance_rows_scratch::<T>(n),
		]),
	])
}
/// Overwrites `H` with its real (standardized quasi-triangular) or complex
/// (upper triangular) Schur form `T`, writes the eigenvalues into `s` (and
/// `s_im` when `T::IS_REAL`), and optionally writes the orthogonal/unitary
/// Schur vectors into `Z` (`H_orig = Z * T * Z^H`).
///
/// Applies [`geev_scaling`] before Hessenberg reduction and undoes it on `T`
/// and the eigenvalues afterwards (`Z` stays orthogonal/unitary).
#[allow(clippy::missing_transmute_annotations)]
// the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
#[allow(clippy::too_many_arguments)] // shared internal helper matching `evd_imp`
fn schur_form<T: ComplexField>(
	mut H: MatMut<'_, T>,
	mut Z: Option<MatMut<'_, T>>,
	mut s: ColMut<'_, T>,
	mut s_im: Option<ColMut<'_, T>>,
	mut par: Par,
	stack: &mut MemStack,
	params: &SchurDecompParams,
) -> Result<(), EvdError> {
	let n = H.nrows();
	if n == 0 {
		return Ok(());
	}
	if !H.rb().is_all_finite() {
		return Err(EvdError::NoConvergence);
	}
	if n == 1 {
		if let Some(mut Z) = Z {
			Z[(0, 0)] = one();
		}
		s[0] = H[(0, 0)].copy();
		if let Some(mut s_im) = s_im {
			s_im[0] = zero();
		}
		return Ok(());
	}

	let scaling = geev_scaling(H.rb());
	if let Some(f) = &scaling {
		z!(H.rb_mut()).for_each(|uz!(h)| *h = h.mul_real(f));
	}

	// `?GEES` balances with job `P` after the scaling; the reduction and the
	// QR iteration then run on the active block `lo..hi` only
	let job = params.balance;
	let balancing = job != BalanceJob::None;
	let (mut meta, stack) = if balancing {
		let (perm, stack) = stack.make_with(n, |i| i);
		let (scale, stack) = stack.make_with(n, |_| one::<T::Real>());
		(Some((perm, scale)), stack)
	} else {
		(None, stack)
	};
	let (lo, hi) = match meta.as_mut() {
		Some((perm, scale)) => {
			let range =
				balance::balance_counted(H.rb_mut(), perm, scale, job, stack);
			(range.start, range.end)
		},
		None => (0, n),
	};
	let m = hi - lo;
	// without `Z`, the active block's Schur vectors are still needed for the
	// rows and columns outside it
	let (mut q_tmp, stack) = if Z.is_none() && (lo > 0 || hi < n) {
		let (q, stack) = unsafe { temp_mat_uninit::<T, _, _>(m, m, stack) };
		(Some(q), stack)
	} else {
		(None, stack)
	};
	if balancing {
		if let Some(mut Z) = Z.rb_mut() {
			// the identity outside the active block
			Z.fill(zero());
			Z.rb_mut().diagonal_mut().fill(one());
		}
	}
	{
		let mut Q = match (Z.rb_mut(), q_tmp.as_mut()) {
			(Some(Z), _) => Some(Z.submatrix_mut(lo, lo, m, m)),
			(None, Some(q)) => Some(q.as_mat_mut()),
			(None, None) => None,
		};
		active_block_schur(
			true,
			H.rb_mut().submatrix_mut(lo, lo, m, m),
			Q.rb_mut(),
			s.rb_mut().subrows_mut(lo, m),
			s_im.rb_mut().map(|s_im| s_im.subrows_mut(lo, m)),
			par.reborrow(),
			stack,
			params.hessenberg,
			params.schur,
		)?;
		// Zero the QR kernel's workspace below the first subdiagonal (real) or
		// the main diagonal (complex) of the active block.
		let below = if const { T::IS_REAL } { 2 } else { 1 };
		for j in lo..hi {
			for i in j + below..hi {
				H[(i, j)] = zero();
			}
		}
		if let Some(Q) = Q.rb() {
			update_off_blocks(H.rb_mut(), Q, lo, hi, par.reborrow(), stack);
		}
	}
	// the eigenvalues that the permutation isolated
	for i in (0..lo).chain(hi..n) {
		s[i] = H[(i, i)].copy();
		if let Some(mut s_im) = s_im.rb_mut() {
			s_im[i] = zero();
		}
	}

	if let Some(f) = &scaling {
		let f_inv = f.recip();
		if const { T::IS_REAL } {
			for j in 0..n {
				let end = Ord::min(n, j + 2);
				for i in 0..end {
					H[(i, j)] = H[(i, j)].mul_real(&f_inv);
				}
			}
			z!(s.rb_mut()).for_each(|uz!(x)| *x = x.mul_real(&f_inv));
			let mut s_im = s_im.rb_mut().unwrap();
			z!(s_im.rb_mut()).for_each(|uz!(x)| *x = x.mul_real(&f_inv));

			// If unscaling underflowed one off-diagonal of a 2x2 block to zero,
			// restore the standardized real Schur form and keep `s_im`
			// consistent with `H`.
			let mut j = 0;
			while j + 1 < n {
				if H[(j + 1, j)] != zero() {
					if H[(j, j + 1)] == zero() {
						// Orthogonal 90-degree rotation R = [[0, 1], [-1, 0]]:
						// R^T [[a, 0], [c, a]] R = [[a, -c], [0, a]].
						H[(j, j + 1)] = -&H[(j + 1, j)];
						H[(j + 1, j)] = zero();
						for k in j + 2..n {
							let r0 = H[(j, k)].copy();
							let r1 = H[(j + 1, k)].copy();
							H[(j, k)] = -r1;
							H[(j + 1, k)] = r0;
						}
						for k in 0..j {
							let c0 = H[(k, j)].copy();
							let c1 = H[(k, j + 1)].copy();
							H[(k, j)] = -c1;
							H[(k, j + 1)] = c0;
						}
						if let Some(mut Z) = Z.rb_mut() {
							for k in 0..n {
								let z0 = Z[(k, j)].copy();
								let z1 = Z[(k, j + 1)].copy();
								Z[(k, j)] = -z1;
								Z[(k, j + 1)] = z0;
							}
						}
						s_im[j] = zero();
						s_im[j + 1] = zero();
					}
					j += 2;
				} else if s_im[j] != zero() {
					s_im[j] = zero();
					s_im[j + 1] = zero();
					j += 2;
				} else {
					j += 1;
				}
			}
		} else {
			for j in 0..n {
				for i in 0..=j {
					H[(i, j)] = H[(i, j)].mul_real(&f_inv);
				}
			}
			z!(s.rb_mut()).for_each(|uz!(x)| *x = x.mul_real(&f_inv));
		}
	}

	if let (Some((perm, scale)), Some(Z)) = (meta.as_ref(), Z.rb_mut()) {
		// `A = P B Pᵀ` and `B = Z_B T Z_Bᴴ`, so `Z = P Z_B`
		unbalance_rows(Z, perm, scale, false, stack);
	}
	if !H.rb().is_all_finite()
		|| !s.rb().is_all_finite()
		|| s_im.rb().is_some_and(|im| !im.is_all_finite())
	{
		return Err(EvdError::NoConvergence);
	}
	Ok(())
}
/// The Schur drivers keep `Z` orthogonal/unitary: they accept no scaling.
#[track_caller]
fn assert_schur_balance(job: BalanceJob) {
	if !matches!(job, BalanceJob::None | BalanceJob::Permute) {
		panic!(
			"the Schur driver accepts BalanceJob::None or BalanceJob::Permute \
			 only, not {job:?}"
		);
	}
}
/// Workspace for [`schur_real`] and [`schur_cplx`].
///
/// # Examples
/// ```
/// use colmat::linalg::evd::schur_scratch;
/// let req = schur_scratch::<f64>(
///     3,
///     true,
///     colmat::ParShape::Seq,
///     Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn schur_scratch<T: ComplexField>(
	dim: usize,
	compute_z: bool,
	par: ParShape,
	params: Spec<SchurDecompParams, T>,
) -> StackReq {
	schur_form_scratch::<T>(dim, compute_z, par, &params.config)
}
/// Computes the real Schur decomposition `A = Z T Z^T` of a general square
/// matrix `a` (analogous to LAPACK `?GEES`).
///
/// Overwrites `a` with its real Schur form `T` (quasi-upper-triangular with
/// standardized 2×2 diagonal blocks for complex conjugate pairs: equal diagonal
/// entries, opposite-sign off-diagonals). Writes the eigenvalues `wr ± i wi`
/// into `wr` and `wi`, with the positive imaginary part first in each conjugate
/// pair. When `z` is `Some`, overwrites `z` (output-only: prior contents are
/// never read) with the orthogonal Schur vectors `Z`.
///
/// Applies range scaling internally (as `?GEES` / `?GEEV` do) and undoes it on
/// `T` and `(wr, wi)`; `Z` stays orthogonal.
///
/// With [`SchurDecompParams::balance`] set to [`BalanceJob::Permute`], the
/// matrix is permuted first (as `?GEES` calls `?GEBAL` with job `P`): the rows
/// and columns that isolate eigenvalues stay triangular, the Hessenberg
/// reduction and the QR iteration run on the active range `ilo..ihi` only, and
/// `Z` (a permutation outside that range) stays orthogonal.
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch, and when
/// [`SchurDecompParams::balance`] is [`BalanceJob::Scale`] or
/// [`BalanceJob::Both`] (a scaling is not an orthogonal similarity).
///
/// # Errors
/// Returns [`EvdError::NoConvergence`] for nonfinite input, QR nonconvergence,
/// or a result that overflows to nonfinite entries when undoing scaling. On
/// nonfinite input, `a`, `z`, `wr`, and `wi` are untouched; after QR
/// nonconvergence or overflow on unscaling, their contents are unspecified.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::*;
/// use colmat::{Col, Mat, Par, ParShape};
/// use dyn_stack::{MemBuffer, MemStack};
/// let mut a = colmat::mat![[1.0f64, 2.0], [-2.0, 1.0]];
/// let original = a.clone();
/// let mut z = Mat::zeros(2, 2);
/// let (mut wr, mut wi) = (Col::zeros(2), Col::zeros(2));
/// let mut mem = MemBuffer::new(schur_scratch::<f64>(
///     2,
///     true,
///     ParShape::Seq,
///     Default::default(),
/// ));
/// schur_real(
///     a.as_mut(),
///     Some(z.as_mut()),
///     wr.as_mut(),
///     wi.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert!(wi[0] > 0.0 && wi[1] < 0.0);
/// assert!((&z * &a * z.transpose() - &original).norm_l2() < 1e-13);
/// ```
#[track_caller]
pub fn schur_real<T: RealField>(
	mut a: MatMut<'_, T>,
	mut z: Option<MatMut<'_, T>>,
	mut wr: ColMut<'_, T>,
	mut wi: ColMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SchurDecompParams, T>,
) -> Result<(), EvdError> {
	let n = a.nrows();
	assert!(all(a.ncols() == n, wr.nrows() == n, wi.nrows() == n));
	assert_schur_balance(params.config.balance);
	if let Some(z) = z.rb() {
		assert!(all(z.nrows() == n, z.ncols() == n));
	}
	schur_form(
		a.rb_mut(),
		z.rb_mut(),
		wr.rb_mut(),
		Some(wi.rb_mut()),
		par,
		stack,
		&params.config,
	)
}
/// Complex counterpart of [`schur_real`]: computes `A = Z T Z^H` (analogous to
/// LAPACK `?GEES`).
///
/// Overwrites `a` with its upper-triangular Schur form `T`, writes the
/// eigenvalues (the diagonal of `T`) into `w`, and when `z` is `Some`,
/// overwrites `z` (output-only: prior contents are never read) with the unitary
/// Schur vectors `Z`.
///
/// Applies range scaling internally (as `?GEES` / `?GEEV` do) and undoes it on
/// `T` and `w`; `Z` stays unitary.
///
/// With [`SchurDecompParams::balance`] set to [`BalanceJob::Permute`], the
/// matrix is permuted first (as `?GEES` calls `?GEBAL` with job `P`): the rows
/// and columns that isolate eigenvalues stay triangular, the Hessenberg
/// reduction and the QR iteration run on the active range `ilo..ihi` only, and
/// `Z` (a permutation outside that range) stays unitary. On a triangular input
/// (in any row/column order) the range is empty and the call is O(n²).
///
/// # Panics
/// Panics on incompatible dimensions, a real scalar type, or insufficient
/// scratch, and when [`SchurDecompParams::balance`] is [`BalanceJob::Scale`]
/// or [`BalanceJob::Both`] (a scaling is not a unitary similarity, so `Z`
/// would not be unitary).
///
/// # Errors
/// Returns [`EvdError::NoConvergence`] for nonfinite input, QR nonconvergence,
/// or a result that overflows to nonfinite entries when undoing scaling. On
/// nonfinite input, `a`, `z`, and `w` are untouched; after QR nonconvergence or
/// overflow on unscaling, their contents are unspecified.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::*;
/// use colmat::{Col, Mat, Par, ParShape, c64};
/// use dyn_stack::{MemBuffer, MemStack};
/// let mut a = colmat::mat![
///     [c64::new(1.0, 2.0), c64::new(3.0, -1.0)],
///     [c64::new(-2.0, 0.5), c64::new(4.0, 1.0)],
/// ];
/// let original = a.clone();
/// let mut z = Mat::zeros(2, 2);
/// let mut w = Col::zeros(2);
/// let mut mem = MemBuffer::new(schur_scratch::<c64>(
///     2,
///     true,
///     ParShape::Seq,
///     Default::default(),
/// ));
/// schur_cplx(
///     a.as_mut(),
///     Some(z.as_mut()),
///     w.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert!((&z * &a * z.adjoint() - &original).norm_l2() < 1e-13);
/// ```
#[track_caller]
pub fn schur_cplx<T: ComplexField>(
	mut a: MatMut<'_, T>,
	mut z: Option<MatMut<'_, T>>,
	mut w: ColMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SchurDecompParams, T>,
) -> Result<(), EvdError> {
	assert!(!T::IS_REAL);
	let n = a.nrows();
	assert!(all(a.ncols() == n, w.nrows() == n));
	assert_schur_balance(params.config.balance);
	if let Some(z) = z.rb() {
		assert!(all(z.nrows() == n, z.ncols() == n));
	}
	schur_form(
		a.rb_mut(),
		z.rb_mut(),
		w.rb_mut(),
		None,
		par,
		stack,
		&params.config,
	)
}
/// An adjacent real Schur block swap was rejected as ill-conditioned.
/// `position` is the current first row of the moving block.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::SchurReorderError;
/// let err = SchurReorderError { position: 2 };
/// assert_eq!(err.position, 2);
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SchurReorderError {
	/// Current first row of the moving block, after the last successful swap.
	pub position: usize,
}
impl core::fmt::Display for SchurReorderError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		let Self { position } = self;
		write!(
			f,
			"Schur block swap rejected as ill-conditioned; moving block \
			 starts at row {position}"
		)
	}
}
impl core::error::Error for SchurReorderError {}
/// Workspace for [`reorder_schur_real`] and [`reorder_schur_cplx`]: a copy of
/// the rows and columns of `t` and the columns of `q` that one adjacent swap
/// updates, so that a rejected swap can be undone.
///
/// # Examples
/// ```
/// let req = colmat::linalg::evd::reorder_schur_scratch::<f64>(3);
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn reorder_schur_scratch<T: ComplexField>(dim: usize) -> StackReq {
	StackReq::all_of(&[
		temp_mat_scratch::<T>(4, dim),
		temp_mat_scratch::<T>(dim, 4),
		temp_mat_scratch::<T>(dim, 4),
	])
}
/// Moves a real Schur block from `ifst` to `ilst`, updating optional `q`.
/// Indices are zero-based rows; the second row of a pair denotes its first row.
/// Like `xTREXC`, when moving down across a differently sized destination
/// block, the final first row is adjusted so the moving block follows that
/// block. Returns the final first row; conjugate pairs are never split.
///
/// # Panics
/// Panics on invalid dimensions/indices. `t` must be in standardized real Schur
/// form.
///
/// # Errors
/// Returns [`SchurReorderError`] when an adjacent swap is rejected. As in
/// LAPACK `xTREXC`/`xLAEXC`, a swap involving a 2 by 2 block is performed
/// provisionally on a copy of its diagonal window and rejected when the
/// provisional entries that must vanish (and, for a moved 1 by 1 block, its
/// diagonal value) are off by more than `max(10 eps |window|_max,
/// safmin / eps)`. A swap whose update of `t` or `q` overflows is rejected
/// too. `t` and `q` are left exactly as after the last successful swap (in
/// valid Schur form, with the block standardization); the error gives the
/// moving block's current position. On success, `t` and `q` are finite.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::Par;
/// use colmat::linalg::evd::*;
/// let mut t = colmat::mat![[1.0f64, 0.0], [0.0, 2.0]];
/// let mut mem = MemBuffer::new(reorder_schur_scratch::<f64>(2));
/// assert_eq!(
///     reorder_schur_real(
///         t.as_mut(),
///         None,
///         0,
///         1,
///         Par::Seq,
///         MemStack::new(&mut mem)
///     )
///     .unwrap(),
///     1
/// );
/// assert_eq!(t[(1, 1)], 1.0);
/// ```
pub fn reorder_schur_real<T: RealField>(
	mut t: MatMut<'_, T>,
	mut q: Option<MatMut<'_, T>>,
	mut ifst: usize,
	mut ilst: usize,
	_par: Par,
	stack: &mut MemStack,
) -> Result<usize, SchurReorderError> {
	let n = t.nrows();
	assert!(t.ncols() == n && ifst < n && ilst < n);
	if let Some(q) = q.rb() {
		assert!(q.nrows() == n && q.ncols() == n);
	}
	let (mut saved_rows, stack) = temp_mat_zeroed::<T, _, _>(4, n, stack);
	let (mut saved_cols, stack) = temp_mat_zeroed::<T, _, _>(n, 4, stack);
	let (mut saved_q, _) = temp_mat_zeroed::<T, _, _>(n, 4, stack);
	let mut saved_rows = saved_rows.as_mat_mut();
	let mut saved_cols = saved_cols.as_mat_mut();
	let mut saved_q = saved_q.as_mat_mut();
	if ifst > 0 && t[(ifst, ifst - 1)] != zero() {
		ifst -= 1;
	}
	if ilst > 0 && t[(ilst, ilst - 1)] != zero() {
		ilst -= 1;
	}
	let block_size = |t: MatRef<'_, T>, i: usize| {
		if i + 1 < n && t[(i + 1, i)] != zero() {
			2
		} else {
			1
		}
	};
	let moving = block_size(t.rb(), ifst);
	if ifst < ilst {
		let dest = block_size(t.rb(), ilst);
		ilst = ilst + dest - moving;
	}
	let mut here = ifst;
	while here != ilst {
		let down = here < ilst;
		let next = if down {
			block_size(t.rb(), here + moving)
		} else if here > 1 && t[(here - 1, here - 2)] != zero() {
			2
		} else {
			1
		};
		let start = if down { here } else { here - next };
		let (n1, n2) = if down { (moving, next) } else { (next, moving) };
		// A swap updates rows `start..start + k` (from column `start`) and
		// columns `start..start + k` (up to row `start + k`) of `t`, and
		// columns `start..start + k` of `q`. Keep a copy so that a rejected
		// or overflowing swap leaves the state of the last successful one.
		let k = n1 + n2;
		let w = n - start;
		let h = start + k;
		saved_rows
			.rb_mut()
			.submatrix_mut(0, 0, k, w)
			.copy_from(t.rb().submatrix(start, start, k, w));
		saved_cols
			.rb_mut()
			.submatrix_mut(0, 0, h, k)
			.copy_from(t.rb().submatrix(0, start, h, k));
		if let Some(q) = q.rb() {
			saved_q
				.rb_mut()
				.submatrix_mut(0, 0, n, k)
				.copy_from(q.submatrix(0, start, n, k));
		}
		let status = schur::real_schur::schur_swap_checked(
			t.rb_mut(),
			q.rb_mut(),
			start,
			n1,
			n2,
			true,
		);
		let finite = t.rb().submatrix(start, start, k, w).is_all_finite()
			&& t.rb().submatrix(0, start, h, k).is_all_finite()
			&& q.rb()
				.is_none_or(|q| q.submatrix(0, start, n, k).is_all_finite());
		if status != 0 || !finite {
			t.rb_mut()
				.submatrix_mut(0, start, h, k)
				.copy_from(saved_cols.rb().submatrix(0, 0, h, k));
			t.rb_mut()
				.submatrix_mut(start, start, k, w)
				.copy_from(saved_rows.rb().submatrix(0, 0, k, w));
			if let Some(q) = q.rb_mut() {
				q.submatrix_mut(0, start, n, k)
					.copy_from(saved_q.rb().submatrix(0, 0, n, k));
			}
			return Err(SchurReorderError { position: here });
		}
		here = if down { here + next } else { here - next };
	}
	Ok(here)
}
/// Moves a complex triangular Schur diagonal entry from `ifst` to `ilst`,
/// updating optional `q`. All blocks are 1 by 1; the complex swap cannot
/// reject.
///
/// # Panics
/// Panics on invalid dimensions/indices. `t` must be upper triangular.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par, c64};
/// let mut t = Mat::<c64>::identity(2, 2);
/// let mut mem = MemBuffer::new(reorder_schur_scratch::<c64>(2));
/// assert_eq!(
///     reorder_schur_cplx(
///         t.as_mut(),
///         None,
///         0,
///         1,
///         Par::Seq,
///         MemStack::new(&mut mem)
///     ),
///     1
/// );
/// ```
pub fn reorder_schur_cplx<T: ComplexField>(
	mut t: MatMut<'_, T>,
	mut q: Option<MatMut<'_, T>>,
	ifst: usize,
	ilst: usize,
	_par: Par,
	_stack: &mut MemStack,
) -> usize {
	let n = t.nrows();
	assert!(t.ncols() == n && ifst < n && ilst < n);
	if let Some(q) = q.rb() {
		assert!(q.nrows() == n && q.ncols() == n);
	}
	let mut here = ifst;
	while here != ilst {
		let start = if here < ilst { here } else { here - 1 };
		schur::complex_schur::schur_swap(t.rb_mut(), q.rb_mut(), start);
		here = if here < ilst { here + 1 } else { here - 1 };
	}
	here
}
/// Workspace for [`eigenvectors_from_schur_real`] and
/// [`eigenvectors_from_schur_cplx`].
///
/// # Examples
/// ```
/// let req = colmat::linalg::evd::eigenvectors_from_schur_scratch::<f64>(3);
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn eigenvectors_from_schur_scratch<T: ComplexField>(
	dim: usize,
) -> StackReq {
	// the eigenvectors of `t` and, when its entries are far from one, a copy of
	// `t` scaled into range, which are live at once
	temp_mat_scratch::<T>(dim, dim).and(scaled_into_range_scratch::<T>(dim))
}
/// Computes all right eigenvectors of standardized real Schur `t` in diagonal
/// order. If `q` is supplied, returns eigenvectors of `q * t * q.transpose()`.
/// Each real column has unit 2-norm. A pair of columns encodes `re + i im` for
/// the positive-imaginary eigenvalue, normalized as one complex vector.
/// `x` is output only: its previous contents are never read.
///
/// # Panics
/// Panics on incompatible square dimensions or insufficient scratch.
///
/// # Errors
/// Returns [`EvdError::NoConvergence`] for nonfinite input or
/// nonfinite/degenerate output.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par};
/// let t = colmat::mat![[1.0f64, 2.0], [0.0, 3.0]];
/// let mut x = Mat::zeros(2, 2);
/// let mut mem = MemBuffer::new(eigenvectors_from_schur_scratch::<f64>(2));
/// eigenvectors_from_schur_real(
///     t.as_ref(),
///     None,
///     x.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert!((x.col(1).norm_l2() - 1.0).abs() < 1e-14);
/// ```
pub fn eigenvectors_from_schur_real<T: RealField>(
	t: MatRef<'_, T>,
	q: Option<MatRef<'_, T>>,
	mut x: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
	params: Spec<EvdFromSchurParams, T>,
) -> Result<(), EvdError> {
	let n = t.nrows();
	assert!(t.ncols() == n && x.nrows() == n && x.ncols() == n);
	if let Some(q) = q {
		assert!(q.nrows() == n && q.ncols() == n);
	}
	if !t.is_all_finite() {
		return Err(EvdError::NoConvergence);
	}
	let (mut v, stack) = temp_mat_zeroed::<T, _, _>(n, n, stack);
	let mut v = v.as_mat_mut();
	evd_from_real_schur_imp(t, v.rb_mut(), par.reborrow(), stack, *params);
	if let Some(q) = q {
		linalg::matmul::matmul(
			x.rb_mut(),
			Accum::Replace,
			q,
			v.rb(),
			one(),
			par,
		);
	} else {
		x.copy_from(v.rb());
	}
	normalize_eigenvectors(x.rb_mut(), t);
	if eigenvectors_ok(x.rb()) {
		Ok(())
	} else {
		Err(EvdError::NoConvergence)
	}
}
/// Complex counterpart of [`eigenvectors_from_schur_real`]. `t` is upper
/// triangular; every column is one unit-norm right eigenvector, in diagonal
/// order. Optional `q` back-transforms by `q * x` (for `q * t * q.adjoint()`).
/// `x` is output only: its previous contents are never read.
///
/// # Panics
/// Panics on incompatible square dimensions or insufficient scratch.
///
/// # Errors
/// Returns [`EvdError::NoConvergence`] for nonfinite input or
/// nonfinite/degenerate output.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par, c64};
/// let t = Mat::<c64>::identity(2, 2);
/// let mut x = Mat::zeros(2, 2);
/// let mut mem = MemBuffer::new(eigenvectors_from_schur_scratch::<c64>(2));
/// eigenvectors_from_schur_cplx(
///     t.as_ref(),
///     None,
///     x.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert_eq!(x, t);
/// ```
pub fn eigenvectors_from_schur_cplx<T: ComplexField>(
	t: MatRef<'_, T>,
	q: Option<MatRef<'_, T>>,
	mut x: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
	params: Spec<EvdFromSchurParams, T>,
) -> Result<(), EvdError> {
	let n = t.nrows();
	assert!(t.ncols() == n && x.nrows() == n && x.ncols() == n);
	if let Some(q) = q {
		assert!(q.nrows() == n && q.ncols() == n);
	}
	if !t.is_all_finite() {
		return Err(EvdError::NoConvergence);
	}
	let (mut v, stack) = temp_mat_zeroed::<T, _, _>(n, n, stack);
	let mut v = v.as_mat_mut();
	evd_from_cplx_schur_imp(
		t,
		Conj::No,
		v.rb_mut(),
		par.reborrow(),
		stack,
		*params,
	);
	if let Some(q) = q {
		linalg::matmul::matmul(
			x.rb_mut(),
			Accum::Replace,
			q,
			v.rb(),
			one(),
			par,
		);
	} else {
		x.copy_from(v.rb());
	}
	normalize_eigenvectors(x.rb_mut(), t);
	if eigenvectors_ok(x.rb()) {
		Ok(())
	} else {
		Err(EvdError::NoConvergence)
	}
}
/// `?GEEV`'s scaling of its input: when the largest entry is below
/// `smlnum = sqrt(min_positive) / eps` or above `bignum = 1 / smlnum`, the power of two that
/// brings it to just inside that bound, else `None`. LAPACK scales by `smlnum / anrm` (or
/// `bignum / anrm`); a power of two lands within a factor of two of the same bound and does not
/// round (an entry far below the largest can still underflow when scaling down, as in LAPACK).
/// The largest entry is the largest `|re|` or `|im|`, within a factor `sqrt(2)` of LAPACK's
/// modulus. It was chosen because faer's complex modulus was inf for `2^1023 + 0i` and zero for
/// `2^-1074 + 0i` until tensor4all/faer#274, which would have selected a zero factor or none.
/// Without the scaling, the Hessenberg reduction and
/// the Schur iteration of a matrix whose entries are near the bottom of the range work in
/// subnormals: on Grcar, random and near-Jordan matrices the GET22 ratio grew from about `2^-90`
/// (32-bit) and reached `1 / eps` by `2^-100` (32-bit) and `2^-960` (64-bit); near the top, the
/// complex Schur iteration lost a factor of three against `cgeev` (#112).
fn geev_scaling<T: ComplexField>(A: MatRef<'_, T>) -> Option<T::Real> {
	let n = A.nrows();
	let mut anrm = zero::<T::Real>();
	for j in 0..n {
		for i in 0..n {
			anrm = anrm
				.fmax(A[(i, j)].real().abs())
				.fmax(A[(i, j)].imag().abs());
		}
	}
	let smlnum = min_positive::<T::Real>().sqrt() / eps::<T::Real>();
	let bignum = smlnum.recip();
	let two = from_f64::<T::Real>(2.0);
	let half = from_f64::<T::Real>(0.5);
	if anrm == zero::<T::Real>() || (anrm >= smlnum && anrm <= bignum) {
		return None;
	}
	let mut f = one::<T::Real>();
	if anrm < smlnum {
		// `anrm * f` in `[smlnum, 2 smlnum)`
		while &anrm * &f < smlnum {
			f *= &two;
		}
	} else {
		// `anrm * f` in `(bignum / 2, bignum]`
		while &anrm * &f > bignum {
			f *= &half;
		}
	}
	Some(f)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[allow(clippy::missing_transmute_annotations)] // the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
fn evd_imp<T: ComplexField>(
	A: MatRef<'_, T>,
	s: ColMut<'_, T>,
	s_im: Option<ColMut<'_, T>>,
	u_left: Option<MatMut<'_, T>>,
	u_right: Option<MatMut<'_, T>>,
	mut par: Par,
	stack: &mut MemStack,
	params: EvdParams,
) -> Result<(), EvdError> {
	let n = A.nrows();
	if n == 0 {
		return Ok(());
	}
	for j in 0..n {
		for i in 0..n {
			if !A[(i, j)].is_finite() {
				return Err(EvdError::NoConvergence);
			}
		}
	}
	let compute_z = u_left.is_some() || u_right.is_some();
	let mut s = s;
	let mut s_im = s_im;
	let (mut H, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let (mut Z, stack) = unsafe {
		temp_mat_uninit::<T, _, _>(n, if compute_z { n } else { 0 }, stack)
	};
	let mut H = H.as_mat_mut();
	let mut Z = if compute_z {
		Some(Z.as_mat_mut())
	} else {
		None
	};
	H.copy_from(A);
	// the eigenvectors of `f A` are those of `A`; its eigenvalues are scaled back at the end
	let scaling = geev_scaling(A);
	if let Some(f) = &scaling {
		z!(H.rb_mut()).for_each(|uz!(h)| *h = h.mul_real(f));
	}
	// `?GEEV` balances after the scaling; the reduction and the QR iteration
	// then run on the active block `lo..hi` only
	let job = params.balance;
	let balancing = job != BalanceJob::None;
	let (mut meta, stack) = if balancing {
		let (perm, stack) = stack.make_with(n, |i| i);
		let (scale, stack) = stack.make_with(n, |_| one::<T::Real>());
		(Some((perm, scale)), stack)
	} else {
		(None, stack)
	};
	let (lo, hi) = match meta.as_mut() {
		Some((perm, scale)) => {
			let range =
				balance::balance_counted(H.rb_mut(), perm, scale, job, stack);
			(range.start, range.end)
		},
		None => (0, n),
	};
	let m = hi - lo;
	if balancing {
		if let Some(mut Z) = Z.rb_mut() {
			// the identity outside the active block
			Z.fill(zero());
			Z.rb_mut().diagonal_mut().fill(one());
		}
	}
	active_block_schur(
		compute_z,
		H.rb_mut().submatrix_mut(lo, lo, m, m),
		Z.rb_mut().map(|Z| Z.submatrix_mut(lo, lo, m, m)),
		s.rb_mut().subrows_mut(lo, m),
		s_im.rb_mut().map(|s_im| s_im.subrows_mut(lo, m)),
		par.reborrow(),
		stack,
		params.hessenberg,
		params.schur,
	)?;
	// the eigenvalues that the permutation isolated
	for i in (0..lo).chain(hi..n) {
		s[i] = H[(i, i)].copy();
		if let Some(mut s_im) = s_im.rb_mut() {
			s_im[i] = zero();
		}
	}
	if let Some(Z) = Z.rb() {
		// the eigenvectors need the whole Schur form
		update_off_blocks(
			H.rb_mut(),
			Z.submatrix(lo, lo, m, m),
			lo,
			hi,
			par.reborrow(),
			stack,
		);
	}
	let H = H.rb();
	if let (Some(mut u), Some(Z)) = (u_right, Z.rb()) {
		let (mut X, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
		let mut X = X.as_mat_mut();
		if const { T::IS_REAL } {
			evd_from_real_schur_imp::<T::Real>(
				unsafe { core::mem::transmute(H) },
				unsafe { core::mem::transmute(X.rb_mut()) },
				par.reborrow(),
				stack,
				params.evd_from_schur,
			);
		} else {
			evd_from_cplx_schur_imp::<T>(
				H,
				Conj::No,
				X.rb_mut(),
				par.reborrow(),
				stack,
				params.evd_from_schur,
			);
		}
		// `U = Z X` with `Z` the identity outside the active block and `X`
		// upper triangular: the rows outside the block are those of `X`, the
		// block rows are `Q X[lo..hi, lo..]` (with balancing off, this is the
		// one product `Z X` over the whole matrix)
		let X = X.rb();
		for i in (0..lo).chain(hi..n) {
			for j in 0..n {
				u[(i, j)] = if i <= j { X[(i, j)].copy() } else { zero() };
			}
		}
		u.rb_mut().submatrix_mut(lo, 0, m, lo).fill(zero());
		linalg::matmul::triangular::matmul(
			u.rb_mut().submatrix_mut(lo, lo, m, m),
			BlockStructure::Rectangular,
			Accum::Replace,
			Z.submatrix(lo, lo, m, m),
			BlockStructure::Rectangular,
			X.submatrix(lo, lo, m, m),
			BlockStructure::TriangularUpper,
			one(),
			par.reborrow(),
		);
		if hi < n {
			linalg::matmul::matmul(
				u.rb_mut().submatrix_mut(lo, hi, m, n - hi),
				Accum::Replace,
				Z.submatrix(lo, lo, m, m),
				X.submatrix(lo, hi, m, n - hi),
				one(),
				par.reborrow(),
			);
		}
		if let Some((perm, scale)) = meta.as_ref() {
			unbalance_rows(u.rb_mut(), perm, scale, false, stack);
		}
		normalize_eigenvectors(u.rb_mut(), H);
		if !eigenvectors_ok(u.rb()) {
			return Err(EvdError::NoConvergence);
		}
	}
	if let (Some(mut u), Some(Z)) = (u_left, Z.rb()) {
		let (mut X, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
		let mut X = X.as_mat_mut().reverse_rows_mut();
		if const { T::IS_REAL } {
			evd_from_real_schur_imp::<T::Real>(
				unsafe {
					core::mem::transmute(H.transpose().reverse_rows_and_cols())
				},
				unsafe { core::mem::transmute(X.rb_mut()) },
				par.reborrow(),
				stack,
				params.evd_from_schur,
			);
		} else {
			evd_from_cplx_schur_imp::<T>(
				H.transpose().reverse_rows_and_cols(),
				Conj::Yes,
				X.rb_mut(),
				par.reborrow(),
				stack,
				params.evd_from_schur,
			);
		}
		// `U = Z X` with `X` lower triangular: as for the right eigenvectors,
		// the block rows are `Q X[lo..hi, ..hi]`
		let X = X.rb().reverse_rows_and_cols();
		for i in (0..lo).chain(hi..n) {
			for j in 0..n {
				u[(i, j)] = if i >= j { X[(i, j)].copy() } else { zero() };
			}
		}
		u.rb_mut().submatrix_mut(lo, hi, m, n - hi).fill(zero());
		if lo > 0 {
			linalg::matmul::matmul(
				u.rb_mut().submatrix_mut(lo, 0, m, lo),
				Accum::Replace,
				Z.submatrix(lo, lo, m, m),
				X.submatrix(lo, 0, m, lo),
				one(),
				par.reborrow(),
			);
		}
		linalg::matmul::triangular::matmul(
			u.rb_mut().submatrix_mut(lo, lo, m, m),
			BlockStructure::Rectangular,
			Accum::Replace,
			Z.submatrix(lo, lo, m, m),
			BlockStructure::Rectangular,
			X.submatrix(lo, lo, m, m),
			BlockStructure::TriangularLower,
			one(),
			par.reborrow(),
		);
		if let Some((perm, scale)) = meta.as_ref() {
			unbalance_rows(u.rb_mut(), perm, scale, true, stack);
		}
		normalize_eigenvectors(u.rb_mut(), H);
		if !eigenvectors_ok(u.rb()) {
			return Err(EvdError::NoConvergence);
		}
	}
	if let Some(f) = &scaling {
		let f = f.recip();
		z!(s.rb_mut()).for_each(|uz!(x)| *x = x.mul_real(&f));
		if let Some(s_im) = s_im.rb_mut() {
			z!(s_im).for_each(|uz!(x)| *x = x.mul_real(&f));
		}
	}
	Ok(())
}
/// computes the matrix $A$'s eigendecomposition
///
/// the eigenvalues are stored in $S$, the left eigenvectors in $U_L$, and the
/// right eigenvectors in $U_R$.
///
/// every eigenvector is scaled to unit 2-norm. if the Schur iteration does not
/// converge, or the back substitution would overflow for a finite input,
/// [`EvdError::NoConvergence`] is returned instead of nonfinite entries.
#[track_caller]
pub fn evd_cplx<T: RealField>(
	A: MatRef<'_, Complex<T>>,
	s: DiagMut<'_, Complex<T>>,
	u_left: Option<MatMut<'_, Complex<T>>>,
	u_right: Option<MatMut<'_, Complex<T>>>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<EvdParams, Complex<T>>,
) -> Result<(), EvdError> {
	let n = A.nrows();
	assert!(all(A.nrows() == n, A.ncols() == n, s.dim() == n));
	if let Some(u) = u_left.rb() {
		assert!(all(u.nrows() == n, u.ncols() == n));
	}
	if let Some(u) = u_right.rb() {
		assert!(all(u.nrows() == n, u.ncols() == n));
	}
	evd_imp(
		A,
		s.column_vector_mut(),
		None,
		u_left,
		u_right,
		par,
		stack,
		params.config,
	)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// computes the matrix $A$'s eigendecomposition
///
/// the eigenvalues are stored in $S$, the left eigenvectors in $U_L$, and the
/// right eigenvectors in $U_R$.
///
/// every eigenvector is scaled to unit 2-norm: a real eigenvalue gets a unit
/// norm column, and the two real columns `re` and `im` of a conjugate pair are
/// scaled by a common factor so that `re + i * im` has unit 2-norm (the same
/// contract `xGEEV` provides). if the Schur iteration does not converge, or the
/// back substitution would overflow for a finite input,
/// [`EvdError::NoConvergence`] is returned instead of nonfinite entries.
#[track_caller]
pub fn evd_real<T: RealField>(
	A: MatRef<'_, T>,
	s_re: DiagMut<'_, T>,
	s_im: DiagMut<'_, T>,
	u_left: Option<MatMut<'_, T>>,
	u_right: Option<MatMut<'_, T>>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<EvdParams, T>,
) -> Result<(), EvdError> {
	let n = A.nrows();
	assert!(all(
		A.nrows() == n,
		A.ncols() == n,
		s_re.dim() == n,
		s_im.dim() == n
	));
	if let Some(u) = u_left.rb() {
		assert!(all(u.nrows() == n, u.ncols() == n));
	}
	if let Some(u) = u_right.rb() {
		assert!(all(u.nrows() == n, u.ncols() == n));
	}
	evd_imp(
		A,
		s_re.column_vector_mut(),
		Some(s_im.column_vector_mut()),
		u_left,
		u_right,
		par,
		stack,
		params.config,
	)
}
#[cfg(test)]
mod general_tests {
	use super::*;
	use crate::assert;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use dyn_stack::MemBuffer;
	fn test_cplx_evd(mat: MatRef<'_, c64>) {
		let n = mat.nrows();
		let params = Spec::new(EvdParams {
			hessenberg: auto!(c64),
			schur: auto!(c64),
			evd_from_schur: EvdFromSchurParams {
				recursion_threshold: 8,
				..auto!(c64)
			},
			..auto!(c64)
		});
		let approx_eq = CwiseMat(ApproxEq::eps() * (8.0 * n as f64).sqrt());
		let mut s = Mat::zeros(n, n);
		{
			let mut ul = Mat::zeros(n, n);
			let mut ur = Mat::zeros(n, n);
			evd_cplx(
				mat.as_ref(),
				s.as_mut().diagonal_mut(),
				Some(ul.as_mut()),
				Some(ur.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(evd_scratch::<c64>(
					n,
					ComputeEigenvectors::Yes,
					ComputeEigenvectors::Yes,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			assert!(& ur * & s ~ mat * & ur);
			assert!(& s * ul.adjoint() ~ ul.adjoint() * mat);
		}
	}
	fn test_real_evd(mat: MatRef<'_, f64>) {
		let n = mat.nrows();
		let params = Spec::new(EvdParams {
			hessenberg: auto!(f64),
			schur: auto!(f64),
			evd_from_schur: EvdFromSchurParams {
				recursion_threshold: 8,
				..auto!(f64)
			},
			..auto!(f64)
		});
		let approx_eq =
			CwiseMat(ApproxEq::<f64>::eps() * (8.0 * n as f64).sqrt());
		let mut s_re = Diag::zeros(n);
		let mut s_im = Diag::zeros(n);
		{
			let mut ul = Mat::zeros(n, n);
			let mut ur = Mat::zeros(n, n);
			evd_real(
				mat.as_ref(),
				s_re.as_mut(),
				s_im.as_mut(),
				Some(ul.as_mut()),
				Some(ur.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(evd_scratch::<f64>(
					n,
					ComputeEigenvectors::Yes,
					ComputeEigenvectors::Yes,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			let mut i = 0;
			while i < n {
				if s_im[i] == 0.0 {
					let ur = ur.col(i);
					let ul = ul.col(i);
					let s = Scale(s_re[i]);
					assert!((ur * s).as_mat() ~ (mat * ur).as_mat());
					assert!(
						(ul.adjoint() * s).as_mat() ~ (ul.adjoint() * mat).as_mat()
					);
					i += 1;
				} else {
					let re = ur.col(i);
					let im = ur.col(i + 1);
					let ur = &Col::from_fn(n, |i| c64::new(re[i], im[i]));
					let re = ul.col(i);
					let im = ul.col(i + 1);
					let ul = &Col::from_fn(n, |i| c64::new(re[i], im[i]));
					let mat =
						&Mat::from_fn(n, n, |i, j| c64::from(mat[(i, j)]));
					let s = Scale(c64::new(s_re[i], s_im[i]));
					let approx_eq =
						CwiseMat(ApproxEq::eps() * (8.0 * n as f64).sqrt());
					assert!((ur * s).as_mat() ~ (mat * ur).as_mat());
					assert!((ul.adjoint() * s).as_mat() ~ (ul.adjoint() * mat).as_mat());
					i += 2;
				}
			}
		}
	}
	#[test]
	fn test_cplx() {
		let rng = &mut StdRng::seed_from_u64(1);
		for n in [2, 4, 10, 15, 20, 50, 100, 150] {
			let mat = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			test_cplx_evd(mat.as_ref());
		}
	}
	#[test]
	fn test_real() {
		let rng = &mut StdRng::seed_from_u64(0);
		for n in [2, 4, 10, 15, 20, 50, 100, 150] {
			let mat = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			test_real_evd(mat.as_ref());
		}
	}
}
#[cfg(test)]
mod eig_2131_tests {
	//! Regression tests for `tensor4all/tenferro-rs#2131`: the faer
	//! eigendecomposition used to return eigenvectors that were neither
	//! normalized nor overflow-safe. On the Jordan block `2 I + N` the back
	//! substitution grew by `1 / (eps * norm)` per row, overflowing to `NaN`
	//! for finite input (`f32` at `n >= 8`, `f64` at `n = 26`).
	use super::*;
	use crate::assert;
	use dyn_stack::MemBuffer;

	/// `||A v - lambda v|| / (||A||_1 * ||v||)`, where `||A||_1` is the maximum
	/// absolute column sum.
	fn relative_residual<T: RealField>(
		mat: MatRef<'_, T>,
		v: ColRef<'_, T>,
		lambda: T,
	) -> T {
		let n = mat.nrows();
		let mut anorm = zero::<T>();
		for j in 0..n {
			let mut col = zero::<T>();
			for i in 0..n {
				col += mat[(i, j)].abs1();
			}
			if col > anorm {
				anorm = col;
			}
		}
		let mut vnorm2 = zero::<T>();
		let mut rnorm2 = zero::<T>();
		for i in 0..n {
			let mut acc = zero::<T>();
			for j in 0..n {
				acc += &mat[(i, j)] * &v[j];
			}
			acc -= &v[i] * &lambda;
			rnorm2 += acc.abs2();
			vnorm2 += v[i].abs2();
		}
		rnorm2.sqrt() / (anorm * vnorm2.sqrt())
	}

	fn evd_real_vectors<T: RealField>(
		mat: MatRef<'_, T>,
		params: Spec<EvdParams, T>,
	) -> (Diag<T>, Diag<T>, Mat<T>, Mat<T>) {
		let n = mat.nrows();
		let mut s_re = Diag::zeros(n);
		let mut s_im = Diag::zeros(n);
		let mut u = Mat::zeros(n, n);
		let mut ul = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(evd_scratch::<T>(
			n,
			ComputeEigenvectors::Yes,
			ComputeEigenvectors::Yes,
			ParShape::Seq,
			params,
		));
		evd_real(
			mat,
			s_re.as_mut(),
			s_im.as_mut(),
			Some(ul.as_mut()),
			Some(u.as_mut()),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
		(s_re, s_im, u, ul)
	}

	/// The Jordan block `2 I + N` with ones on the superdiagonal.
	fn jordan<T: RealField>(n: usize) -> Mat<T> {
		let two = from_f64::<T>(2.0);
		let one = one::<T>();
		Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				two.copy()
			} else if j == i + 1 {
				one.copy()
			} else {
				zero::<T>()
			}
		})
	}

	fn check_jordan<T: RealField>(n: usize, threshold: usize, tol: f64) {
		let params = Spec::new(EvdParams {
			evd_from_schur: EvdFromSchurParams {
				recursion_threshold: threshold,
				..auto!(T)
			},
			..auto!(T)
		});
		let mat = jordan::<T>(n);
		let (s_re, _, u, _) = evd_real_vectors(mat.as_ref(), params);
		let tol = from_f64::<T>(tol);
		for j in 0..n {
			let v = u.col(j);
			assert!(v.iter().all(|x| x.is_finite()));
			assert!((v.norm_l2() - one::<T>()).abs() < from_f64::<T>(1e-5));
			assert!(relative_residual(mat.as_ref(), v, s_re[j].copy()) < tol);
		}
	}

	#[test]
	fn jordan_eigenvectors_are_finite_and_unit_norm() {
		// `threshold = 3` forces the recursive block solver; the default `64`
		// keeps small sizes sequential and exercises the recursion for the
		// larger ones. Both must produce finite, normalized, backward-stable
		// eigenvectors.
		for threshold in [3usize, 64] {
			for n in [2, 4, 8, 20, 26, 30, 64, 65, 100] {
				check_jordan::<f64>(n, threshold, 1e-10);
			}
			for n in [2, 4, 8, 16, 30] {
				check_jordan::<f32>(n, threshold, 1e-3);
			}
		}
	}

	#[test]
	fn conjugate_pair_eigenvector_has_unit_norm() {
		// A real Schur form with four real eigenvalues in front of a 2x2
		// conjugate pair, so the complex-shift quasi-triangular solver gets a
		// prefix large enough for its recursive branch at `threshold = 4`.
		fn run<T: RealField>(threshold: usize) {
			let n = 6;
			let mat = Mat::<T>::from_fn(n, n, |i, j| {
				if i == j {
					if i >= 4 {
						zero::<T>()
					} else {
						from_f64::<T>((i + 1) as f64)
					}
				} else if i == 4 && j == 5 {
					one::<T>()
				} else if i == 5 && j == 4 {
					-one::<T>()
				} else if i + 2 <= j {
					from_f64::<T>(0.25)
				} else {
					zero::<T>()
				}
			});
			let params = Spec::new(EvdParams {
				evd_from_schur: EvdFromSchurParams {
					recursion_threshold: threshold,
					..auto!(T)
				},
				..auto!(T)
			});
			let (s_re, s_im, u, ul) = evd_real_vectors(mat.as_ref(), params);
			let tol = from_f64::<T>(1e-5);
			// Right and left eigenvectors share the same conjugate-pair scaling.
			let mut j = 0;
			while j < n {
				let v = u.col(j);
				let vl = ul.col(j);
				if s_im[j] == zero::<T>() {
					assert!((v.norm_l2() - one::<T>()).abs() < tol);
					assert!((vl.norm_l2() - one::<T>()).abs() < tol);
					assert!(
						relative_residual(mat.as_ref(), v, s_re[j].copy())
							< from_f64::<T>(1e-4)
					);
					j += 1;
				} else {
					let nrm = v.norm_l2().hypot(u.col(j + 1).norm_l2());
					assert!((nrm - one::<T>()).abs() < tol);
					let nrm = vl.norm_l2().hypot(ul.col(j + 1).norm_l2());
					assert!((nrm - one::<T>()).abs() < tol);
					j += 2;
				}
			}
		}
		for threshold in [4usize, 64] {
			run::<f64>(threshold);
			run::<f32>(threshold);
		}
	}

	#[test]
	fn complex_eigenvectors_have_unit_norm() {
		// `threshold = 4` drives the complex solver's recursive branch.
		fn run<T: RealField>(threshold: usize) {
			let n = 6;
			let mat = Mat::<Complex<T>>::from_fn(n, n, |i, j| {
				Complex::new(
					from_f64::<T>(i as f64)
						+ from_f64::<T>(j as f64) * from_f64::<T>(0.1),
					from_f64::<T>(i as f64 - j as f64) * from_f64::<T>(0.3),
				)
			});
			let params = Spec::new(EvdParams {
				evd_from_schur: EvdFromSchurParams {
					recursion_threshold: threshold,
					..auto!(Complex<T>)
				},
				..auto!(Complex<T>)
			});
			let mut s = Diag::zeros(n);
			let mut u = Mat::zeros(n, n);
			let mut mem = MemBuffer::new(evd_scratch::<Complex<T>>(
				n,
				ComputeEigenvectors::No,
				ComputeEigenvectors::Yes,
				ParShape::Seq,
				params,
			));
			evd_cplx(
				mat.as_ref(),
				s.as_mut(),
				None,
				Some(u.as_mut()),
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			)
			.unwrap();
			let tol = from_f64::<T>(1e-5);
			for j in 0..n {
				assert!((u.col(j).norm_l2() - one::<T>()).abs() < tol);
			}
		}
		for threshold in [4usize, 64] {
			run::<f64>(threshold);
			run::<f32>(threshold);
		}
	}
}
#[cfg(test)]
mod range_limit_vector_tests {
	//! Regression tests for `tensor4all/faer#77`: the Schur eigenvector
	//! extraction used the unscaled 1-norm of the Schur form as its backward
	//! error scale, so a finite matrix near the top of the range made the shift
	//! clamp `eps * norm` infinite and returned a wrong direction with `Ok`.
	//! The 2x2 block solve of a conjugate pair still forms products of two
	//! block entries, which overflow at the top of the range; there the call
	//! must fail rather than return a wrong vector.
	//! Residuals are measured on the dimensionless matrix `t / scale`, which is
	//! exact for a power of two.
	use super::*;
	use crate::assert;
	use dyn_stack::MemBuffer;

	/// the reported Schur form `[[1, 1], [0, 1/2]]`
	const SHIFT_2X2: [[f64; 2]; 2] = [[1.0, 1.0], [0.0, 0.5]];
	/// real Schur form with the conjugate pair `[[0, -1], [1, 0]]` in front of
	/// the real eigenvalue `1/2`
	const PAIR_3X3: [[f64; 3]; 3] =
		[[0.0, -1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.5]];
	/// two conjugate pairs, `+-i` and `+-i/2`
	const TWO_PAIRS_4X4: [[f64; 4]; 4] = [
		[0.0, -1.0, 1.0, 0.0],
		[1.0, 0.0, 0.0, 0.0],
		[0.0, 0.0, 0.0, -0.5],
		[0.0, 0.0, 0.5, 0.0],
	];
	/// whose repeated eigenvalue makes the shift clamp matter
	const JORDAN_2X2: [[f64; 2]; 2] = [[1.0, 1.0], [0.0, 1.0]];

	fn unit<T: RealField, const N: usize>(
		mat: &[[f64; N]; N],
	) -> Mat<Complex<T>> {
		Mat::from_fn(N, N, |i, j| {
			Complex::new(from_f64::<T>(mat[i][j]), zero::<T>())
		})
	}

	/// the dimensionless matrix scaled by the power of two `scale`
	fn scaled_real<T: RealField>(
		unit: MatRef<'_, Complex<T>>,
		scale: &T,
	) -> Mat<T> {
		Mat::from_fn(unit.nrows(), unit.ncols(), |i, j| {
			&unit[(i, j)].re * scale
		})
	}

	/// complex counterpart of `scaled_real`
	fn scaled_cplx<T: RealField>(
		unit: MatRef<'_, Complex<T>>,
		scale: &T,
	) -> Mat<Complex<T>> {
		Mat::from_fn(unit.nrows(), unit.ncols(), |i, j| {
			Complex::new(&unit[(i, j)].re * scale, &unit[(i, j)].im * scale)
		})
	}

	/// the complex analogue of `PAIR_3X3`: the imaginary eigenvalue of the pair
	/// sits on the diagonal, and the off-diagonal entries have a large real and
	/// imaginary part, so `abs1 = |re| + |im|` overflows on its own
	fn complex_unit<T: RealField>() -> Mat<Complex<T>> {
		let z = |re: f64, im: f64| {
			Complex::new(from_f64::<T>(re), from_f64::<T>(im))
		};
		Mat::from_fn(3, 3, |i, j| match (i, j) {
			(0, 1) => z(-1.0, 0.5),
			(0, 2) => z(1.0, -1.0),
			(1, 1) => z(0.5, 0.0),
			(2, 2) => z(0.25, 0.0),
			_ => z(0.0, 0.0),
		})
	}

	/// `(||a v - lambda v||_2 / (||a||_1 * ||v||_2), ||v||_2)` for the
	/// dimensionless matrix `a`, so that no reference product overflows
	fn residual<T: RealField>(
		a: MatRef<'_, Complex<T>>,
		v: &[Complex<T>],
		lambda: &Complex<T>,
	) -> (T, T) {
		let n = a.nrows();
		let mut anorm = zero::<T>();
		for j in 0..n {
			let mut col = zero::<T>();
			for i in 0..n {
				col += &a[(i, j)].re.abs() + &a[(i, j)].im.abs();
			}
			anorm = anorm.fmax(col);
		}
		let mut rnorm2 = zero::<T>();
		let mut vnorm2 = zero::<T>();
		for i in 0..n {
			let mut acc = Complex::new(zero::<T>(), zero::<T>());
			for j in 0..n {
				acc += &a[(i, j)] * &v[j];
			}
			acc -= lambda * &v[i];
			rnorm2 += acc.re.abs2() + acc.im.abs2();
			vnorm2 += v[i].re.abs2() + v[i].im.abs2();
		}
		(rnorm2.sqrt() / (anorm * vnorm2.sqrt()), vnorm2.sqrt())
	}

	fn try_real_vectors<T: RealField>(t: MatRef<'_, T>) -> Option<Mat<T>> {
		let n = t.nrows();
		let mut x = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(eigenvectors_from_schur_scratch::<T>(n));
		eigenvectors_from_schur_real(
			t,
			None,
			x.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.ok()?;
		Some(x)
	}

	fn real_vectors<T: RealField>(t: MatRef<'_, T>) -> Mat<T> {
		try_real_vectors(t).unwrap()
	}

	fn cplx_vectors<T: ComplexField>(t: MatRef<'_, T>) -> Mat<T> {
		let n = t.nrows();
		let mut x = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(eigenvectors_from_schur_scratch::<T>(n));
		eigenvectors_from_schur_cplx(
			t,
			None,
			x.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		x
	}

	/// the real column `j` as a complex vector, for the diagonal eigenvalue
	fn real_column<T: RealField>(
		x: MatRef<'_, T>,
		j: usize,
	) -> Vec<Complex<T>> {
		(0..x.nrows())
			.map(|i| Complex::new(x[(i, j)].copy(), zero::<T>()))
			.collect()
	}

	/// the conjugate pair `j`, `j + 1` decoded as `re + i im`
	fn real_pair<T: RealField>(x: MatRef<'_, T>, j: usize) -> Vec<Complex<T>> {
		(0..x.nrows())
			.map(|i| Complex::new(x[(i, j)].copy(), x[(i, j + 1)].copy()))
			.collect()
	}

	fn cplx_column<T: RealField>(
		x: MatRef<'_, Complex<T>>,
		j: usize,
	) -> Vec<Complex<T>> {
		(0..x.nrows()).map(|i| x[(i, j)].copy()).collect()
	}

	fn assert_eigenvector<T: RealField>(
		unit: MatRef<'_, Complex<T>>,
		v: &[Complex<T>],
		lambda: &Complex<T>,
		tol: &T,
	) {
		let (res, nrm) = residual(unit, v, lambda);
		let nrm_err = (&nrm - &one::<T>()).abs();
		assert!(nrm_err <= *tol, "unit 2-norm {nrm:?}, expected 1");
		assert!(res <= *tol, "relative residual {res:?}");
	}

	fn check_shift_2x2<T: RealField>(scale: T, tol: T) {
		let unit = unit::<T, 2>(&SHIFT_2X2);
		let lambda = Complex::new(from_f64::<T>(0.5), zero::<T>());

		let x = real_vectors::<T>(scaled_real(unit.as_ref(), &scale).as_ref());
		let v = real_column(x.as_ref(), 1);
		assert_eigenvector(unit.as_ref(), &v, &lambda, &tol);

		let x = cplx_vectors::<Complex<T>>(
			scaled_cplx(unit.as_ref(), &scale).as_ref(),
		);
		let v = cplx_column(x.as_ref(), 1);
		assert_eigenvector(unit.as_ref(), &v, &lambda, &tol);
	}

	/// `Ok` must carry eigenvectors; at the top of the range the conjugate
	/// pair's 2x2 solve may instead fail with an error.
	fn check_pair_3x3<T: RealField>(scale: T, tol: T, may_fail: bool) {
		let unit = unit::<T, 3>(&PAIR_3X3);
		let Some(x) =
			try_real_vectors::<T>(scaled_real(unit.as_ref(), &scale).as_ref())
		else {
			assert!(may_fail, "extraction failed at scale {scale:?}");
			return;
		};
		// the positive imaginary part comes first
		let lambda = Complex::new(zero::<T>(), one::<T>());
		let v = real_pair(x.as_ref(), 0);
		assert_eigenvector(unit.as_ref(), &v, &lambda, &tol);
		let lambda = Complex::new(from_f64::<T>(0.5), zero::<T>());
		let v = real_column(x.as_ref(), 2);
		assert_eigenvector(unit.as_ref(), &v, &lambda, &tol);
	}

	fn check_cplx_triangular<T: RealField>(scale: T, tol: T) {
		let unit = complex_unit::<T>();
		let t = scaled_cplx(unit.as_ref(), &scale);
		let x = cplx_vectors(t.as_ref());
		for j in 0..3 {
			let lambda = unit[(j, j)].copy();
			let v = cplx_column(x.as_ref(), j);
			assert_eigenvector(unit.as_ref(), &v, &lambda, &tol);
		}
	}

	#[test]
	fn two_by_two_at_the_range_limit() {
		// `f32` and `c32`, then `f64` and `c64`
		for (scale, tol) in [(1.0f32, 1e-4f32), (2.0f32.powi(127), 1e-4)] {
			check_shift_2x2::<f32>(scale, tol);
		}
		for (scale, tol) in [(1.0f64, 1e-12f64), (2.0f64.powi(1023), 1e-12)] {
			check_shift_2x2::<f64>(scale, tol);
		}
	}

	#[test]
	fn complex_triangular_at_the_range_limit() {
		for (scale, tol) in [(1.0f32, 1e-4f32), (2.0f32.powi(127), 1e-4)] {
			check_cplx_triangular::<f32>(scale, tol);
		}
		for (scale, tol) in [(1.0f64, 1e-12f64), (2.0f64.powi(1023), 1e-12)] {
			check_cplx_triangular::<f64>(scale, tol);
		}
	}

	#[test]
	fn conjugate_pair_block_is_never_a_wrong_success() {
		check_pair_3x3::<f32>(1.0, 1e-4, false);
		check_pair_3x3::<f32>(2.0f32.powi(127), 1e-4, true);
		check_pair_3x3::<f64>(1.0, 1e-12, false);
		check_pair_3x3::<f64>(2.0f64.powi(1023), 1e-12, true);
		// the second pair's vector goes through the 2x2 solve of the first
		// pair with a complex shift
		for (scale, tol, may_fail) in
			[(1.0, 1e-12, false), (2.0f64.powi(1023), 1e-12, true)]
		{
			let unit = unit::<f64, 4>(&TWO_PAIRS_4X4);
			let t = scaled_real(unit.as_ref(), &scale);
			match try_real_vectors::<f64>(t.as_ref()) {
				Some(x) => {
					for (j, im) in [(0, 1.0), (2, 0.5)] {
						let v = real_pair(x.as_ref(), j);
						assert_eigenvector(
							unit.as_ref(),
							&v,
							&Complex::new(0.0, im),
							&tol,
						);
					}
				},
				None => assert!(may_fail, "two pairs failed at scale 1"),
			}
		}
		// the shifted diagonal `A[i, i] - p` of the pair overflows here
		let s = 2.0f64.powi(1023);
		let t = crate::mat![[s, -s, 1.0], [s, s, 0.0], [0.0, 0.0, -s]];
		if let Some(x) = try_real_vectors::<f64>(t.as_ref()) {
			let unit =
				Mat::from_fn(3, 3, |i, j| Complex::new(t[(i, j)] / s, 0.0));
			let v = real_pair(x.as_ref(), 0);
			assert_eigenvector(
				unit.as_ref(),
				&v,
				&Complex::new(1.0, 1.0),
				&1e-12,
			);
		}
	}

	/// A pair whose off-diagonal entries span the whole range is solved by the
	/// ordinary block arithmetic, and must stay solved.
	#[test]
	fn conjugate_pair_with_a_wide_dynamic_range() {
		let t = crate::mat![
			[0.0, -2.0f64.powi(1023), 1.0],
			[2.0f64.powi(-1022), 0.0, 0.0],
			[0.0, 0.0, 0.5],
		];
		let x = real_vectors::<f64>(t.as_ref());
		assert!(x.is_all_finite());
		let unit = Mat::from_fn(3, 3, |i, j| Complex::new(t[(i, j)], 0.0));
		let lambda = Complex::new(0.5, 0.0);
		let v = real_column(x.as_ref(), 2);
		assert_eigenvector(unit.as_ref(), &v, &lambda, &1e-12);
	}

	/// #112's relative clamp is small next to a Schur form near the top of the range, so the
	/// back-substituted entries (about `1 / eps`) times the next row's entries overflowed before
	/// the rescaling could run; a Schur form near the bottom of the range had a clamp whose complex
	/// reciprocal overflowed. Both are scaled into range before the substitution now.
	#[test]
	fn jordan_chains_at_both_ends_of_the_range() {
		const CHAIN_3X3: [[f64; 3]; 3] =
			[[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]];
		fn real<T: RealField>(scale: T, tol: T) {
			let unit = unit::<T, 3>(&CHAIN_3X3);
			let x =
				real_vectors::<T>(scaled_real(unit.as_ref(), &scale).as_ref());
			let lambda = Complex::new(one::<T>(), zero::<T>());
			for j in 0..3 {
				let v = real_column(x.as_ref(), j);
				assert_eigenvector(unit.as_ref(), &v, &lambda, &tol);
			}
		}
		fn cplx<T: RealField>(scale: T, tol: T) {
			let unit = unit::<T, 2>(&JORDAN_2X2);
			let x = cplx_vectors(scaled_cplx(unit.as_ref(), &scale).as_ref());
			let lambda = Complex::new(one::<T>(), zero::<T>());
			for j in 0..2 {
				let v = cplx_column(x.as_ref(), j);
				assert_eigenvector(unit.as_ref(), &v, &lambda, &tol);
			}
		}
		real::<f64>(2.0f64.powi(972), 1e-12);
		real::<f32>(2.0f32.powi(105), 1e-4);
		cplx::<f64>(2.0f64.powi(-972), 1e-12);
		cplx::<f32>(2.0f32.powi(-105), 1e-4);
	}

	/// A subnormal Schur form must keep the clamp the plain norm gives: summing
	/// the terms as `eps * |a_ij|` instead rounds the floor to zero and loses
	/// the only eigenvector of a repeated eigenvalue.
	#[test]
	fn subnormal_shift_clamp_is_unchanged() {
		let scale = 2.0f64.powi(-1023);
		let unit = unit::<f64, 2>(&JORDAN_2X2);
		let x =
			real_vectors::<f64>(scaled_real(unit.as_ref(), &scale).as_ref());
		let lambda = Complex::new(1.0, 0.0);
		let v = real_column(x.as_ref(), 1);
		assert_eigenvector(unit.as_ref(), &v, &lambda, &1e-12);
	}
}
#[cfg(test)]
mod self_adjoint_tests {
	use super::*;
	use crate::assert;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use dyn_stack::MemBuffer;
	fn test_self_adjoint_evd<T: ComplexField>(mat: MatRef<'_, T>) {
		let n = mat.nrows();
		let params = Spec::new(SelfAdjointEvdParams {
			recursion_threshold: 8,
			..auto!(T)
		});
		let approx_eq = CwiseMat(
			ApproxEq::<T::Real>::eps()
				* from_f64::<T::Real>(8.0 * n as f64).sqrt(),
		);
		let mut s = Mat::zeros(n, n);
		{
			let mut u = Mat::zeros(n, n);
			self_adjoint_evd(
				mat.as_ref(),
				s.as_mut().diagonal_mut(),
				Some(u.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					self_adjoint_evd_scratch::<T>(
						n,
						ComputeEigenvectors::Yes,
						ParShape::Seq,
						params,
					),
				)),
				params,
			)
			.unwrap();
			let reconstructed = &u * &s * u.adjoint();
			assert!(reconstructed ~ mat);
		}
		{
			let mut s2 = Mat::zeros(n, n);
			self_adjoint_evd(
				mat.as_ref(),
				s2.as_mut().diagonal_mut(),
				None,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					self_adjoint_evd_scratch::<T>(
						n,
						ComputeEigenvectors::No,
						ParShape::Seq,
						params,
					),
				)),
				params,
			)
			.unwrap();
			assert!(s2 ~ s);
		}
	}
	#[test]
	fn test_real() {
		let rng = &mut StdRng::seed_from_u64(1);
		for n in [1, 2, 4, 10, 15, 20, 50, 100, 150] {
			let mat = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			let mat = &mat + mat.adjoint();
			test_self_adjoint_evd(mat.as_ref());
		}
	}
	#[test]
	fn test_cplx() {
		let rng = &mut StdRng::seed_from_u64(1);
		for n in [2, 4, 10, 15, 20, 50, 100, 150] {
			let mat = CwiseMatDistribution {
				nrows: n,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			let mat = &mat + mat.adjoint();
			test_self_adjoint_evd(mat.as_ref());
		}
	}
	#[test]
	fn test_special() {
		for n in [1, 2, 4, 10, 15, 20, 50, 100, 150] {
			test_self_adjoint_evd(Mat::full(n, n, 0.0).as_ref());
			test_self_adjoint_evd(Mat::full(n, n, c64::ZERO).as_ref());
			test_self_adjoint_evd(Mat::full(n, n, 1.0).as_ref());
			test_self_adjoint_evd(Mat::full(n, n, c64::ONE).as_ref());
			test_self_adjoint_evd(Mat::<f64>::identity(n, n).as_ref());
			test_self_adjoint_evd(Mat::<c64>::identity(n, n).as_ref());
		}
	}
	#[test]
	fn test_pinv() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 36;
		let mat = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let mat = &mat + mat.adjoint();
		let pinv = mat
			.self_adjoint_eigen(Side::Lower, Par::Seq)
			.unwrap()
			.pseudoinverse(Par::Seq);
		let err = &mat * &pinv - Mat::<f64>::identity(n, n);
		assert!(err.norm_max() < 1e-10);
	}
}
#[cfg(test)]
mod scale_and_empty_tests {
	//! Regression tests for `tensor4all/faer#42` and `#44`: the 2x2 shortcut
	//! averaged the diagonal as `(a + d) * 0.5`, which overflows for a finite
	//! spectrum near the floating-point limit, and the scratch query computed
	//! `n - 1` on an empty matrix.
	use super::*;
	#[test]
	fn two_by_two_finite_spectrum_at_the_range_limit() {
		let a = crate::mat![[1e308f64, 0.0], [0.0, 1e308]];
		let eig = a.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap();
		assert_eq!(eig.S()[0], 1e308);
		assert_eq!(eig.S()[1], 1e308);
		let a = crate::mat![[1e38f32, 0.0], [0.0, 1e38]];
		let eig = a.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap();
		assert_eq!(eig.S()[0], 1e38);
		assert_eq!(eig.S()[1], 1e38);
	}
	/// halving a subnormal is not exact, so the direct trace form stays in
	/// charge wherever it does not overflow
	#[test]
	fn two_by_two_subnormal_diagonal() {
		let q = f64::from_bits(1);
		let a = Mat::<f64>::from_fn(2, 2, |i, j| if i == j { q } else { 0.0 });
		let eig = a.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap();
		assert_eq!(eig.S()[0], q);
		assert_eq!(eig.S()[1], q);
	}
	#[test]
	fn empty_matrix() {
		let a = Mat::<f64>::zeros(0, 0);
		let eig = a.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap();
		assert_eq!(eig.U().shape(), (0, 0));
		assert_eq!(eig.S().dim(), 0);
	}
	/// the tridiagonal entry point with eigenvectors, for an empty complex
	/// matrix (`tensor4all/faer#31`)
	#[test]
	fn empty_tridiagonal_with_vectors() {
		fn check<T: ComplexField>() {
			let empty = Diag::<T>::zeros(0);
			let mut s = Diag::<T>::zeros(0);
			let mut u = Mat::<T>::zeros(0, 0);
			let params = default();
			let mut mem = dyn_stack::MemBuffer::new(
				tridiagonal_self_adjoint_evd_scratch::<T>(
					0,
					ComputeEigenvectors::Yes,
					ParShape::Seq,
					params,
				),
			);
			tridiagonal_self_adjoint_evd(
				empty.as_ref(),
				empty.as_ref(),
				s.as_mut(),
				Some(u.as_mut()),
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			)
			.unwrap();
		}
		check::<f64>();
		check::<c64>();
		check::<c32>();
	}
}
#[cfg(test)]
mod tridiagonal_range_tests {
	//! Regression tests for `tensor4all/faer#57`: the tridiagonal backend
	//! normalized by the reciprocal of the largest entry, which has no finite
	//! value for a subnormal spectrum, and the divide-and-conquer backend did
	//! not normalize at all, so a spectrum near the top of the range overflowed
	//! instead. Both spectra below are finite and exactly representable.
	use super::*;
	use crate::assert;
	use crate::diag::{DiagMut, DiagRef};
	use crate::dyn_stack::MemBuffer;

	fn tridiagonal_evd(
		diag: &[f64],
		offdiag: &[f64],
		threshold: usize,
	) -> Result<Vec<f64>, EvdError> {
		let n = diag.len();
		let mut s = vec![0.0; n];
		let mut u = Mat::<f64>::zeros(n, n);
		let mut params = Spec::<SelfAdjointEvdParams, f64>::default();

		params.config.recursion_threshold = threshold;
		let mut mem =
			MemBuffer::new(tridiagonal_self_adjoint_evd_scratch::<f64>(
				n,
				ComputeEigenvectors::Yes,
				crate::ParShape::Seq,
				params,
			));
		tridiagonal_self_adjoint_evd(
			DiagRef::from_slice(diag),
			DiagRef::from_slice(offdiag),
			DiagMut::from_slice_mut(&mut s),
			Some(u.as_mut()),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)?;
		Ok(s)
	}

	/// the reported matrix, and the same 2x2 with a coupling that is not
	/// negligible
	#[test]
	fn two_by_two_at_the_range_limit() {
		let s = tridiagonal_evd(&[-1e308, 1e308], &[0.0], usize::MAX).unwrap();
		assert_eq!(s, [-1e308, 1e308]);
		let s =
			tridiagonal_evd(&[-1e308, 1e308], &[1e308], usize::MAX).unwrap();
		let sqrt2 = 2.0f64.sqrt();
		assert_eq!(s[0], -sqrt2 * 1e308);
		assert_eq!(s[1], sqrt2 * 1e308);
	}

	/// the reported subnormal matrix, whose spectrum is `s * (2 - sqrt2, 2,
	/// 2 + sqrt2)`
	#[test]
	fn subnormal_three_by_three() {
		let s = 1e-310f64;
		let sqrt2 = 2.0f64.sqrt();
		let got =
			tridiagonal_evd(&[2.0 * s; 3], &[-s, -s], usize::MAX).unwrap();
		for (got, exact) in
			got.iter()
				.zip([s * (2.0 - sqrt2), 2.0 * s, s * (2.0 + sqrt2)])
		{
			assert!(
				(got - exact).abs() <= 1e-13 * s,
				"got {got:e}, exact {exact:e}"
			);
		}
	}

	/// both backends, at both ends of the range, against the closed form of a
	/// constant tridiagonal matrix
	#[test]
	fn spectrum_at_both_range_limits() {
		let n = 5;
		for scale in [1e308f64, 1e-310] {
			let diag = vec![scale; n];
			let offdiag = vec![0.3 * scale; n - 1];
			// `usize::MAX` keeps the QR fallback in charge, `4` recurses
			for threshold in [usize::MAX, 4] {
				let s = tridiagonal_evd(&diag, &offdiag, threshold).unwrap();
				for (k, x) in s.iter().enumerate() {
					let exact = scale
						* (1.0
							+ 0.6
								* (core::f64::consts::PI * (n - k) as f64
									/ (n + 1) as f64)
									.cos());
					assert!(x.is_finite());
					assert!(
						(x - exact).abs() <= 1e-13 * scale,
						"threshold {threshold}: got {x:e}, exact {exact:e}"
					);
				}
			}
		}
	}
}

#[cfg(test)]
mod geev_scaling_tests {
	//! Regression tests for the input scaling of `evd_imp` (#112). A matrix whose largest entry is
	//! near the bottom of the range went through the Hessenberg reduction and the Schur iteration
	//! in subnormals: a Grcar or random matrix scaled by `2^-120` (`f32`, `c32`) or `2^-1010`
	//! (`f64`, `c64`) had a GET22 ratio of about `1 / eps` (`4e6` and `2e15`). Near the top the
	//! complex Schur iteration lost a factor of three against `cgeev`. Residuals are measured in
	//! `f64` on the dimensionless matrix `a / scale`, exact for a power of two. The left side is
	//! checked as the right eigenvectors of `a^H`; the `u_left` branch of `evd_imp` itself is
	//! exercised by the LAPACK nonsymmetric EVD tests.
	use crate::{Mat, Par, assert, c32, c64};
	use num_complex::Complex64 as Z;

	/// GET22's `||a u - u diag(w)||_1 / (||a||_1 ||u||_1 eps)` for one side
	fn get22(a: &[Vec<Z>], u: &[Vec<Z>], w: &[Z], eps: f64) -> f64 {
		let n = a.len();
		let (mut an, mut un, mut err) = (0.0f64, 0.0f64, 0.0f64);
		for j in 0..n {
			let (mut ac, mut uc, mut ec) = (0.0, 0.0, 0.0);
			for i in 0..n {
				ac += a[i][j].norm();
				uc += u[i][j].norm();
				let mut r = -u[i][j] * w[j];
				for k in 0..n {
					r += a[i][k] * u[k][j];
				}
				ec += r.norm();
			}
			an = an.max(ac);
			un = un.max(uc);
			err = err.max(ec);
		}
		err / an / un / eps
	}

	/// the Grcar matrix (ones on the diagonal and the three superdiagonals, minus one on the
	/// subdiagonal) and a pseudo-random matrix, both with largest entry one
	fn unit(n: usize, cplx: bool) -> [Vec<Vec<Z>>; 2] {
		let grcar = (0..n)
			.map(|i| {
				(0..n)
					.map(|j| match j as isize - i as isize {
						-1 => Z::new(-1.0, 0.0),
						0..=3 => Z::new(1.0, 0.0),
						_ => Z::new(0.0, 0.0),
					})
					.collect()
			})
			.collect();
		let mut state = 0x2545_f491_4f6c_dd1du64;
		let mut next = move || {
			state = state
				.wrapping_mul(6364136223846793005)
				.wrapping_add(1442695040888963407);
			// a multiple of `2^-10` in `[-1, 1)`, exact in every precision
			((state >> 54) as f64 - 512.0) / 512.0
		};
		let rand = (0..n)
			.map(|_| {
				(0..n)
					.map(|_| Z::new(next(), if cplx { next() } else { 0.0 }))
					.collect()
			})
			.collect();
		[grcar, rand]
	}

	macro_rules! check {
		($t:ty, $mk:expr, $z:expr, $eps:expr, $scales:expr, $cplx:expr) => {{
			let n = 32;
			// the GET22 threshold of the LAPACK nonsymmetric EVD tests
			let thresh = 20.0 * f64::max(1.0, (n as f64 / 16.0).sqrt());
			for unit in unit(n, $cplx) {
				for e in $scales {
					let scale = 2.0f64.powi(e);
					let a =
						Mat::<$t>::from_fn(
							n,
							n,
							|i, j| $mk(unit[i][j] * scale),
						);
					for (side, m) in
						[("right", a.clone()), ("left", a.adjoint().to_owned())]
					{
						let dimless: Vec<Vec<Z>> = (0..n)
							.map(|i| {
								(0..n).map(|j| $z(m[(i, j)]) / scale).collect()
							})
							.collect();
						let evd = m.eigen(Par::Seq).unwrap();
						let w: Vec<Z> = (0..n)
							.map(|i| {
								Z::new(
									evd.S()[i].re as f64,
									evd.S()[i].im as f64,
								) / scale
							})
							.collect();
						let u: Vec<Vec<Z>> = (0..n)
							.map(|i| {
								(0..n)
									.map(|j| {
										Z::new(
											evd.U()[(i, j)].re as f64,
											evd.U()[(i, j)].im as f64,
										)
									})
									.collect()
							})
							.collect();
						// `f64::max` drops a NaN, so a nonfinite result is rejected first
						assert!(
							w.iter().all(|w| w.is_finite())
								&& u.iter().flatten().all(|u| u.is_finite())
						);
						let r = get22(&dimless, &u, &w, $eps);
						assert!(
							r <= thresh,
							"{} scale 2^{e} {side}: GET22 {r}",
							stringify!($t)
						);
					}
				}
			}
		}};
	}

	/// A defective double real eigenvalue, whose 2 x 2 block the Schur iteration returned lower
	/// triangular (`[[1, 0], [c, 1]]`) because `lahqr_schur22` lacked `dlanv2`'s `B = 0` case. The
	/// eigenvector back substitution then treated that block as a conjugate pair with a zero
	/// imaginary part: `[[2, 1], [-1, 0]]` returned an eigenvector with `|A v - v| = sqrt(2)`.
	/// `dgeev` gives two nearly parallel eigenvectors with small residuals.
	#[test]
	fn defective_double_eigenvalue_has_small_residuals() {
		let jordan = |a: [[f64; 3]; 3], n: usize| -> Vec<Vec<Z>> {
			(0..n)
				.map(|i| (0..n).map(|j| Z::new(a[i][j], 0.0)).collect())
				.collect()
		};
		let cases = [
			(jordan([[2.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0; 3]], 2)),
			(jordan([[0.0, -1.0, 0.0], [1.0, 2.0, 0.0], [0.0; 3]], 2)),
			(jordan([[0.0, -1.0, 5.0], [1.0, 2.0, 1.0], [0.0, 0.0, 3.0]], 3)),
			(jordan([[2.0, 1.0, -1.0], [-1.0, 0.0, 2.0], [0.0, 0.0, 3.0]], 3)),
		];
		for a in &cases {
			let n = a.len();
			let m = Mat::<f64>::from_fn(n, n, |i, j| a[i][j].re);
			let evd = m.eigen(Par::Seq).unwrap();
			let w: Vec<Z> = (0..n)
				.map(|i| Z::new(evd.S()[i].re, evd.S()[i].im))
				.collect();
			let u: Vec<Vec<Z>> = (0..n)
				.map(|i| {
					(0..n)
						.map(|j| Z::new(evd.U()[(i, j)].re, evd.U()[(i, j)].im))
						.collect()
				})
				.collect();
			assert!(
				w.iter().all(|w| w.is_finite())
					&& u.iter().flatten().all(|u| u.is_finite())
			);
			let r = get22(a, &u, &w, f64::EPSILON);
			assert!(r <= 20.0, "{a:?}: GET22 {r}");
		}
	}

	/// The ends of the range for a complex matrix, where faer's complex modulus overflowed
	/// (`2^1023 + 0i`, `2^127 + 0i`) or underflowed (`2^-1074`, `2^-149`) until
	/// tensor4all/faer#274: the eigenvalues come back exactly.
	#[test]
	fn evd_scaling_at_the_complex_range_ends() {
		let top = c64::new(2.0f64.powi(1023), 0.0);
		let evd = Mat::from_fn(1, 1, |_, _| top).eigen(Par::Seq).unwrap();
		assert!(evd.S()[0] == top);
		let top = c32::new(2.0f32.powi(127), 0.0);
		let evd = Mat::from_fn(1, 1, |_, _| top).eigen(Par::Seq).unwrap();
		assert!(evd.S()[0] == top);
		// a rotation by the smallest subnormal: eigenvalues `+-i m`
		let m = f64::from_bits(1);
		let a = Mat::from_fn(2, 2, |i, j| match (i, j) {
			(0, 1) => c64::new(-m, 0.0),
			(1, 0) => c64::new(m, 0.0),
			_ => c64::new(0.0, 0.0),
		});
		let evd = a.eigen(Par::Seq).unwrap();
		let mut w = [evd.S()[0], evd.S()[1]];
		w.sort_by(|a, b| a.im.partial_cmp(&b.im).unwrap());
		assert!(w == [c64::new(0.0, -m), c64::new(0.0, m)]);
		let m = f32::from_bits(1);
		let a = Mat::from_fn(2, 2, |i, j| match (i, j) {
			(0, 1) => c32::new(-m, 0.0),
			(1, 0) => c32::new(m, 0.0),
			_ => c32::new(0.0, 0.0),
		});
		let evd = a.eigen(Par::Seq).unwrap();
		let mut w = [evd.S()[0], evd.S()[1]];
		w.sort_by(|a, b| a.im.partial_cmp(&b.im).unwrap());
		assert!(w == [c32::new(0.0, -m), c32::new(0.0, m)]);
	}

	#[test]
	fn evd_scales_its_input_into_range() {
		check!(
			f32,
			|z: Z| z.re as f32,
			|x: f32| Z::new(x as f64, 0.0),
			f32::EPSILON as f64,
			[-120, -100, 0, 100, 120],
			false
		);
		check!(
			c32,
			|z: Z| c32::new(z.re as f32, z.im as f32),
			|x: c32| Z::new(x.re as f64, x.im as f64),
			f32::EPSILON as f64,
			[-120, -100, 0, 100, 120],
			true
		);
		check!(
			f64,
			|z: Z| z.re,
			|x: f64| Z::new(x, 0.0),
			f64::EPSILON,
			[-1010, -1000, -960, 0, 960, 1015],
			false
		);
		check!(
			c64,
			|z: Z| c64::new(z.re, z.im),
			|x: c64| Z::new(x.re, x.im),
			f64::EPSILON,
			[-1010, -1000, -960, 0, 960, 1015],
			true
		);
	}
}

#[cfg(test)]
#[path = "tests/mod.rs"]
mod lapack;

#[cfg(test)]
mod dense_range_tests {
	//! Regression tests for `tensor4all/faer#358`: the dense Hermitian
	//! reduction ran on the input as given, so a matrix whose entries sit near
	//! the bottom of the floating-point range lost its couplings in the
	//! Householder step and came back as `Ok(())` with a wrong (all-zero, or
	//! all-equal) spectrum. Every scale below is a power of two, so `A / s` is
	//! exact and the expected values are exact multiples of `s`.
	use super::*;
	use crate::assert;
	use crate::dyn_stack::MemBuffer;
	use crate::{c32, c64};

	/// `f64::MIN_POSITIVE * 2^-1` (just below the normal range, like the
	/// reported `2e-308`) and `f64::MIN_POSITIVE * 2^-30` (deep in the
	/// subnormal range)
	const SCALES: [f64; 2] = [
		f64::MIN_POSITIVE / 2.0,
		f64::MIN_POSITIVE / (1u64 << 30) as f64,
	];
	/// the smallest `f32` subnormal `2^-149`, and `f32::MIN_POSITIVE * 2^-20 =
	/// 2^-146` (`f32::MIN_POSITIVE * 2^-30` is below `2^-149` and rounds to
	/// zero). With these, a scale factor accumulated in `f32` reaches `2^128`,
	/// which is not representable.
	const SCALES_F32: [f32; 2] =
		[f32::from_bits(1), f32::MIN_POSITIVE / (1u32 << 20) as f32];

	/// runs `self_adjoint_evd` on the four paths it has: eigenvalues only
	/// (always the QR backend), eigenvectors through the QR backend
	/// (`recursion_threshold = usize::MAX`), and eigenvectors through the
	/// divide-and-conquer backend at the top split (`recursion_threshold = 2`,
	/// for `n >= 2`; at `n = 1` this run takes the QR backend again) and with
	/// an eight-entry leaf (`recursion_threshold = 8`, for `n > 8`). Returns
	/// the eigenvalues of each run (widened to `f64`, which is exact) along with the
	/// eigenvectors of the runs that computed them.
	fn evd<T: ComplexField>(
		a: MatRef<'_, T>,
	) -> Vec<(String, Vec<f64>, Option<Mat<T>>)>
	where
		T::Real: Into<f64>,
	{
		let n = a.nrows();
		let mut out = Vec::new();
		for (threshold, compute) in [
			(usize::MAX, ComputeEigenvectors::No),
			(usize::MAX, ComputeEigenvectors::Yes),
			(2, ComputeEigenvectors::Yes),
			(8, ComputeEigenvectors::Yes),
		] {
			{
				let mut params = Spec::<SelfAdjointEvdParams, T>::default();

				params.config.recursion_threshold = threshold;
				let mut w = Diag::<T>::zeros(n);
				let mut u = Mat::<T>::zeros(n, n);
				let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<T>(
					n,
					compute,
					ParShape::Seq,
					params,
				));
				self_adjoint_evd(
					a,
					w.as_mut(),
					if compute == ComputeEigenvectors::Yes {
						Some(u.as_mut())
					} else {
						None
					},
					Par::Seq,
					MemStack::new(&mut mem),
					params,
				)
				.unwrap();
				let label = format!("threshold {threshold}, {compute:?}");
				let w = (0..n).map(|i| real(&w[i]).into()).collect();
				out.push((
					label,
					w,
					(compute == ComputeEigenvectors::Yes).then_some(u),
				));
			}
		}
		out
	}

	/// checks that `w / s` is finite and matches `exact` within `tol`, entry
	/// by entry, and, where eigenvectors were computed, that `U` is unitary
	/// and `U^H (A / s) U = diag(w / s)`
	fn check<T: ComplexField>(
		unit: MatRef<'_, T>,
		s: T::Real,
		exact: &[f64],
		tol: f64,
	) where
		T::Real: Into<f64>,
	{
		let n = unit.nrows();
		let a = Mat::<T>::from_fn(n, n, |i, j| unit[(i, j)].mul_real(&s));
		let s: f64 = s.into();
		for (label, w, u) in evd(a.as_ref()) {
			let ratios: Vec<f64> = w.iter().map(|x| x / s).collect();
			for (k, (got, exact)) in ratios.iter().zip(exact).enumerate() {
				assert!(
					got.is_finite() && (got - exact).abs() <= tol,
					"s = {s:e}, {label}: eigenvalue {k}: got {got:?} * s, \
					 exact {exact:?} * s (all: {ratios:?})",
				);
			}
			if let Some(u) = u {
				let gram = u.adjoint() * &u;
				let proj = u.adjoint() * unit * &u;
				for i in 0..n {
					for j in 0..n {
						let id = if i == j { 1.0 } else { 0.0 };
						let d = if i == j { ratios[i] } else { 0.0 };
						let e: f64 =
							abs(&(&gram[(i, j)]
								- from_real::<T>(&from_f64(id))))
							.into();
						assert!(
							e <= tol,
							"s = {s:e}, {label}: (U^H U)[{i}, {j}] = {:?}",
							gram[(i, j)],
						);
						let e: f64 = abs(
							&(&proj[(i, j)] - from_real::<T>(&from_f64(d)))
						)
						.into();
						assert!(
							e <= tol,
							"s = {s:e}, {label}: (U^H (A / s) U)[{i}, {j}] = \
							 {:?}, expected {d:?}",
							proj[(i, j)],
						);
					}
				}
			}
		}
	}

	/// `J - I` of size `n`, with eigenvalues `[-1, ..., -1, n - 1]`
	fn ones_minus_identity<T: ComplexField>(n: usize) -> (Mat<T>, Vec<f64>) {
		let unit =
			Mat::<T>::from_fn(n, n, |i, j| if i == j { zero() } else { one() });
		let mut exact = vec![-1.0; n];
		exact[n - 1] = (n - 1) as f64;
		(unit, exact)
	}

	/// `v v^H` with `v = [1, i, 1]`, with eigenvalues `[0, 0, 3]`
	fn rank_one_hermitian<T: ComplexField>(i: T) -> Mat<T> {
		let v = [one::<T>(), i, one::<T>()];
		Mat::<T>::from_fn(3, 3, |r, c| &v[r] * conj(&v[c]))
	}

	/// sorts `d * s`, which must be exact, into the expected spectrum
	fn sorted_spectrum(d: &[f64], s: f64) -> Vec<f64> {
		let mut sorted: Vec<f64> = d.iter().map(|x| x * s).collect();
		sorted.sort_by(f64::total_cmp);
		sorted
	}

	/// the reported matrix `s * (J - I)`, at `n = 3` and `n = 5`
	#[test]
	fn dense_symmetric_near_underflow() {
		for n in [3, 5] {
			let (unit, exact) = ones_minus_identity::<f64>(n);
			for s in SCALES {
				check(unit.as_ref(), s, &exact, 1e-12);
			}
		}
	}

	/// a full-spectrum fixture at `n = 9` whose eigenvalues are `1 - 2 i / 8`,
	/// scaled to `sqrt(MIN_POSITIVE)`. The dense reduction scales this to the
	/// bottom of the normal range, not to one, so the divide-and-conquer
	/// merge must not treat the coupling `rho` as negligible against an
	/// absolute `eps`. Before the tolerance was made relative to the leaf
	/// eigenvalues only, the merge deflated every entry and returned the
	/// union of the two halves' spectra (a few percent off here).
	#[test]
	fn dense_divide_and_conquer_near_underflow() {
		let n = 9;
		let mut q = Mat::<f64>::identity(n, n);
		for i in 1..n {
			for j in 0..n {
				let (x, y) = (q[(i - 1, j)], q[(i, j)]);
				q[(i - 1, j)] = 0.6 * x - 0.8 * y;
				q[(i, j)] = 0.8 * x + 0.6 * y;
			}
		}
		let exact: Vec<f64> = (0..n)
			.map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
			.collect();
		let d = Mat::<f64>::from_fn(
			n,
			n,
			|i, j| {
				if i == j { exact[i] } else { 0.0 }
			},
		);
		let unit = &q * &d * q.transpose();
		let s = f64::MIN_POSITIVE.sqrt();
		check(unit.as_ref(), s, &exact, 1e-12);
	}

	/// the reported complex matrix `s * v v^H`: eigenvalues `s * [0, 0, 3]`;
	/// the bug returned `[s, s, s]`
	#[test]
	fn complex_hermitian_near_underflow() {
		let unit = rank_one_hermitian(c64::new(0.0, 1.0));
		for s in SCALES {
			check(unit.as_ref(), s, &[0.0, 0.0, 3.0], 1e-12);
		}
	}

	/// control: the same magnitudes on a diagonal matrix round-trip exactly,
	/// which shows the dense reduction, not the storage of the entries, is
	/// what loses them
	#[test]
	fn diagonal_control_round_trips_exactly() {
		let d = [2.0, -1.0, 3.0, 0.5];
		for s in SCALES {
			let sorted = sorted_spectrum(&d, s);
			let a =
				Mat::<f64>::from_fn(
					4,
					4,
					|i, j| {
						if i == j { d[i] * s } else { 0.0 }
					},
				);
			for (label, w, _) in evd(a.as_ref()) {
				assert_eq!(w, sorted, "s = {s:e}, {label}");
			}
			let a = Mat::<c64>::from_fn(4, 4, |i, j| {
				c64::new(if i == j { d[i] * s } else { 0.0 }, 0.0)
			});
			for (label, w, _) in evd(a.as_ref()) {
				assert_eq!(w, sorted, "c64, s = {s:e}, {label}");
			}
		}
	}

	/// an exactly zero matrix still has the all-zero spectrum, with `Ok(())`
	#[test]
	fn zero_matrix_is_ok_with_zero_spectrum() {
		for (label, w, _) in evd(Mat::<f64>::zeros(4, 4).as_ref()) {
			assert_eq!(w, [0.0; 4], "{label}");
		}
		for (label, w, _) in evd(Mat::<f32>::zeros(4, 4).as_ref()) {
			assert_eq!(w, [0.0; 4], "f32, {label}");
		}
	}

	/// `f32` version of `dense_symmetric_near_underflow`, down to the
	/// smallest subnormal
	#[test]
	fn dense_symmetric_near_underflow_f32() {
		for n in [3, 5] {
			let (unit, exact) = ones_minus_identity::<f32>(n);
			for s in SCALES_F32 {
				check(unit.as_ref(), s, &exact, 1e-5);
			}
		}
	}

	/// `c32` version of `complex_hermitian_near_underflow`
	#[test]
	fn complex_hermitian_near_underflow_c32() {
		let unit = rank_one_hermitian(c32::new(0.0, 1.0));
		for s in SCALES_F32 {
			check(unit.as_ref(), s, &[0.0, 0.0, 3.0], 1e-5);
		}
	}

	/// `f32` and `c32` diagonal controls with the same magnitudes must
	/// round-trip bit-exactly (`0.5 * 2^-149` is not representable, so the
	/// fourth entry is `4` here)
	#[test]
	fn diagonal_control_round_trips_exactly_f32() {
		let d = [2.0, -1.0, 3.0, 4.0];
		for s in SCALES_F32 {
			let sorted = sorted_spectrum(&d, s as f64);
			let a = Mat::<f32>::from_fn(4, 4, |i, j| {
				if i == j { d[i] as f32 * s } else { 0.0 }
			});
			for (label, w, _) in evd(a.as_ref()) {
				assert_eq!(w, sorted, "f32, s = {s:e}, {label}");
			}
			let a = Mat::<c32>::from_fn(4, 4, |i, j| {
				c32::new(if i == j { d[i] as f32 * s } else { 0.0 }, 0.0)
			});
			for (label, w, _) in evd(a.as_ref()) {
				assert_eq!(w, sorted, "c32, s = {s:e}, {label}");
			}
		}
	}

	/// `[[2^-149]]` in `f32`: the eigenvalue is the entry itself, and `U = [1]`
	#[test]
	fn smallest_f32_subnormal_one_by_one() {
		let q = f32::from_bits(1);
		let unit = Mat::<f32>::from_fn(1, 1, |_, _| 1.0);
		check(unit.as_ref(), q, &[1.0], 0.0);
	}

	/// the smallest reproduction of the review finding: `diag(2^-149, 0)` in
	/// `f32` must come back as `[0, 2^-149]`, finite and exact
	#[test]
	fn smallest_f32_subnormal_diagonal() {
		let q = f32::from_bits(1);
		let a =
			Mat::<f32>::from_fn(
				2,
				2,
				|i, j| {
					if i == 0 && j == 0 { q } else { 0.0 }
				},
			);
		for (label, w, _) in evd(a.as_ref()) {
			assert_eq!(w, [0.0, q as f64], "{label}");
		}
	}
}
/// tensor4all/colmat-rs#345: with [`BalanceJob::Permute`] a triangular input (in any row and
/// column order) costs O(n²): the permutation search is counted in elementary steps, and the
/// dense kernels (Hessenberg reduction, QR iteration, accumulation, off-block update) get no
/// cell at all, because the active range is empty.
#[cfg(all(test, feature = "std"))]
mod balance_work_tests {
	use super::*;
	use crate::assert;
	use crate::c64;
	use balance::work_counter;
	use dyn_stack::MemBuffer;

	fn lcg(state: &mut u64) -> u64 {
		*state = state
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		*state >> 33
	}

	/// a dense upper triangular matrix under a random symmetric permutation
	fn permuted_upper(n: usize, seed: u64) -> Mat<c64> {
		let mut state = seed;
		let mut perm: Vec<usize> = (0..n).collect();
		for i in (1..n).rev() {
			perm.swap(i, lcg(&mut state) as usize % (i + 1));
		}
		Mat::from_fn(n, n, |i, j| {
			let (i, j) = (perm[i], perm[j]);
			if i <= j {
				c64::new(1.0 + i as f64 + 0.5 * j as f64, 0.25 * (i + j) as f64)
			} else {
				c64::ZERO
			}
		})
	}

	/// lower bidiagonal: the input on which the scan of `balance_in_place_with` reads ~n³/6
	/// entries
	fn lower_bidiagonal(n: usize) -> Mat<c64> {
		Mat::from_fn(n, n, |i, j| {
			if i == j || i == j + 1 {
				c64::new(1.0 + i as f64, -(j as f64))
			} else {
				c64::ZERO
			}
		})
	}

	/// the entries the scan of `balance_in_place_with` (job `P`) reads, for contrast
	fn scan_reads(a: &Mat<c64>) -> usize {
		let mut a = a.clone();
		let n = a.nrows();
		let (mut lo, mut hi, mut reads) = (0, n, 0usize);
		loop {
			let mut isolated = |a: &Mat<c64>, i: usize, row: bool| {
				(lo..hi).all(|j| {
					reads += 1;
					let x = if row { a[(i, j)] } else { a[(j, i)] };
					i == j || x == c64::ZERO
				})
			};
			if let Some(i) = (lo..hi).rev().find(|&i| isolated(&a, i, true)) {
				hi -= 1;
				crate::perm::swap_rows_idx(a.as_mut(), i, hi);
				crate::perm::swap_cols_idx(a.as_mut(), i, hi);
				continue;
			}
			if let Some(j) = (lo..hi).find(|&j| isolated(&a, j, false)) {
				crate::perm::swap_rows_idx(a.as_mut(), j, lo);
				crate::perm::swap_cols_idx(a.as_mut(), j, lo);
				lo += 1;
				continue;
			}
			break;
		}
		reads
	}

	fn evd_work(a: &Mat<c64>, balance: BalanceJob) -> (usize, usize) {
		let n = a.nrows();
		let params = Spec::new(EvdParams {
			balance,
			..auto!(c64)
		});
		let mut mem = MemBuffer::new(evd_scratch::<c64>(
			n,
			ComputeEigenvectors::No,
			ComputeEigenvectors::No,
			ParShape::Seq,
			params,
		));
		let mut s = Diag::<c64>::zeros(n);
		work_counter::take();
		evd_cplx(
			a.as_ref(),
			s.as_mut(),
			None,
			None,
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
		let work = work_counter::take();
		if balance == BalanceJob::Permute {
			// the eigenvalues are the diagonal, exactly, in the balanced order
			let mut d: Vec<(f64, f64)> =
				(0..n).map(|i| (a[(i, i)].re, a[(i, i)].im)).collect();
			let mut e: Vec<(f64, f64)> =
				(0..n).map(|i| (s[i].re, s[i].im)).collect();
			d.sort_by(|x, y| x.partial_cmp(y).unwrap());
			e.sort_by(|x, y| x.partial_cmp(y).unwrap());
			assert!(d == e);
		}
		work
	}

	fn schur_work(a: &Mat<c64>, balance: BalanceJob) -> (usize, usize) {
		let n = a.nrows();
		let params = Spec::new(SchurDecompParams {
			balance,
			..auto!(c64)
		});
		let mut mem = MemBuffer::new(schur_scratch::<c64>(
			n,
			true,
			ParShape::Seq,
			params,
		));
		let mut t = a.clone();
		let mut z = Mat::<c64>::zeros(n, n);
		let mut w = Col::<c64>::zeros(n);
		work_counter::take();
		schur_cplx(
			t.as_mut(),
			Some(z.as_mut()),
			w.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
			params,
		)
		.unwrap();
		let work = work_counter::take();
		let r = (&z * &t * z.adjoint() - a).norm_l2() / a.norm_l2();
		assert!(r < 1e-14);
		work
	}

	#[test]
	fn permute_on_triangular_input_is_quadratic() {
		for n in [32usize, 64, 128, 256] {
			let upper = permuted_upper(n, 0x345 + n as u64);
			let lower = lower_bidiagonal(n);
			for (name, a) in
				[("permuted upper", &upper), ("lower bidiagonal", &lower)]
			{
				let (bal, ker) = evd_work(a, BalanceJob::Permute);
				// one count of the n² entries, then n isolations of at most 8n steps
				assert!(ker == 0 && bal <= 9 * n * n);
				let (bal_s, ker_s) = schur_work(a, BalanceJob::Permute);
				assert!(ker_s == 0 && bal_s == bal);
				let (bal0, ker0) = evd_work(a, BalanceJob::None);
				assert!(bal0 == 0 && ker0 == n * n);
				std::eprintln!(
					"#345 O(n²) {name:>16} n = {n:>3}: Permute: balance steps {bal:>7} \
					 ({:.2} n²), dense-kernel cells {ker}; None: dense-kernel cells {ker0} \
					 (n²); scan of balance_in_place_with: {} reads ({:.2} n²)",
					bal as f64 / (n * n) as f64,
					scan_reads(a),
					scan_reads(a) as f64 / (n * n) as f64,
				);
			}
		}
	}
}

// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (tensor4all/colmat-rs#325): the kernels are ports of LAPACK 3.12.0
// (as shipped in OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// `lapack-netlib/SRC`) `?TRSYL` and `?TRSYL3` for `f32`/`f64`/`c32`/`c64`; the
// arithmetic of both is identical to Reference-LAPACK 3.12.1 `6ec7f2bc`. One
// file per LAPACK routine: `trsyl_real.rs`, `trsyl_cplx.rs`, `trsyl3.rs`, and
// the helpers `lasy2.rs`, `laln2.rs`, `larmm.rs`. The drivers are the
// Bartels-Stewart algorithm (R. H. Bartels and G. W. Stewart, "Solution of the
// matrix equation AX + XB = C", Comm. ACM 15, 1972) with the Hessenberg and
// Schur steps of `evd`.
//! the Sylvester equation $A X + X B = C$ and the continuous Lyapunov equation
//! $A X + X A^H = Q$.
//!
//! [`sylvester`], [`continuous_lyapunov`] and [`continuous_lyapunov_hermitian`]
//! are Bartels-Stewart drivers:
//! Schur-decompose the coefficient matrices, solve the triangular
//! (quasi-triangular for real input) problem with the kernels
//! [`sylvester_from_schur_real`] and [`sylvester_from_schur_cplx`], which
//! mirror LAPACK's `?TRSYL` and `?TRSYL3`, and transform back.
use super::{SchurDecompParams, schur_form, schur_form_scratch};
use crate::internal_prelude::*;
use linalg::evd::hessenberg::HessenbergParams;
use linalg::evd::schur::SchurParams;
use linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};

pub(crate) mod laln2;
pub(crate) mod larmm;
pub(crate) mod lasy2;
mod lyap;
#[cfg(test)]
mod tests;
mod trsyl3;
mod trsyl_cplx;
mod trsyl_real;

/// error of [`sylvester`], [`continuous_lyapunov`] and
/// [`continuous_lyapunov_hermitian`]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SylvesterError {
	/// $A$ and $-B$ (Lyapunov: $A$ and $-A^H$) have common or very close
	/// eigenvalues. LAPACK perturbed the near-singular pivots and solved; `X`
	/// holds that perturbed solution, back-transformed and rescaled.
	NearCommonEigenvalues,
	/// non-finite input, Schur (QR) nonconvergence, or a solution that is not
	/// representable after removing LAPACK's scale factor. `X` is unspecified,
	/// except for non-finite input, where it is not written.
	NoConvergence,
}
impl core::fmt::Display for SylvesterError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NearCommonEigenvalues => f.write_str(
				"Sylvester equation: A and -B (Lyapunov: A and -A^H) have \
				 common or very close eigenvalues; X holds a perturbed \
				 solution",
			),
			Self::NoConvergence => f.write_str(
				"Sylvester solve failed: non-finite input, Schur \
				 nonconvergence, or a solution that is not representable",
			),
		}
	}
}
impl core::error::Error for SylvesterError {}

/// what `?TRSYL`/`?TRSYL3` return besides the solution: the solution written to
/// `C` solves $\mathrm{op}(A) X \pm X \mathrm{op}(B) = \mathrm{scale} \cdot
/// C_\text{original}$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrsylReport<R> {
	/// $0 \le \mathrm{scale} \le 1$, chosen to keep `X` from overflowing (`0`
	/// only from the blocked path, when no representable scaling exists)
	pub scale: R,
	/// LAPACK `info = 1`: perturbed values were used
	pub near_common: bool,
}

/// $\mathrm{op}(\cdot)$ of the kernel: LAPACK `'N'`, or `'T'` (real) / `'C'`
/// (complex)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SylvesterOp {
	/// `'N'`
	Identity,
	/// `'T'` for real input, `'C'` for complex input
	Adjoint,
}

/// `isgn` of the kernel: $\mathrm{op}(A) X + X \mathrm{op}(B)$ or
/// $\mathrm{op}(A) X - X \mathrm{op}(B)$
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SylvesterSign {
	/// `isgn = +1`
	Plus,
	/// `isgn = -1`
	Minus,
}

/// the algorithm of the kernels
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrsylMethod {
	/// [`Blocked`](Self::Blocked) when $\min(m, n) \ge$ `blocked_threshold`, else
	/// [`Unblocked`](Self::Unblocked)
	Auto,
	/// LAPACK `?TRSYL`
	Unblocked,
	/// LAPACK `?TRSYL3`, including its own fallback to `?TRSYL` when either
	/// dimension has one tile
	Blocked,
}

/// kernel tuning parameters
#[derive(Copy, Clone, Debug)]
pub struct TrsylParams {
	/// the algorithm, [`TrsylMethod::Auto`] by default
	pub method: TrsylMethod,
	/// tile size of [`TrsylMethod::Blocked`]; `0` = LAPACK 3.12.0's `ILAENV(1,
	/// '?TRSYL')`, and values below 8 are raised to 8, as in `?TRSYL3`
	pub block_size: usize,
	/// crossover of [`TrsylMethod::Auto`]; provisional default `0` (= always
	/// `?TRSYL3`, i.e. LAPACK's own behaviour) until the faer-benchmark
	/// campaign measures it
	pub blocked_threshold: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}

impl<T: ComplexField> Auto<T> for TrsylParams {
	fn auto() -> Self {
		Self {
			method: TrsylMethod::Auto,
			block_size: 0,
			blocked_threshold: 0,
			non_exhaustive: NonExhaustive(()),
		}
	}
}

/// Sylvester and Lyapunov driver tuning parameters
#[derive(Copy, Clone, Debug)]
pub struct SylvesterParams {
	/// Hessenberg reduction of the coefficient matrices
	pub hessenberg: HessenbergParams,
	/// Schur decomposition of the coefficient matrices
	pub schur: SchurParams,
	/// the triangular solve
	pub trsyl: TrsylParams,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}

impl<T: ComplexField> Auto<T> for SylvesterParams {
	fn auto() -> Self {
		Self {
			hessenberg: <HessenbergParams as Auto<T>>::auto(),
			schur: <SchurParams as Auto<T>>::auto(),
			trsyl: <TrsylParams as Auto<T>>::auto(),
			non_exhaustive: NonExhaustive(()),
		}
	}
}

/// computes the size and alignment of the workspace required by
/// [`sylvester_from_schur_real`] / [`sylvester_from_schur_cplx`] for `A` of
/// shape `m x m` and `B` of shape `n x n`
///
/// # Examples
/// ```
/// use colmat::linalg::evd::sylvester_from_schur_scratch;
/// let req = sylvester_from_schur_scratch::<f64>(
///     4,
///     3,
///     colmat::ParShape::Seq,
///     Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn sylvester_from_schur_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	par: ParShape,
	params: Spec<TrsylParams, T>,
) -> StackReq {
	let _ = par;
	if use_blocked(&params, m, n) {
		trsyl3::trsyl3_scratch::<T>(m, n, params.block_size)
	} else {
		StackReq::EMPTY
	}
}

/// whether the kernel runs `?TRSYL3` for an `m x n` problem
fn use_blocked(params: &TrsylParams, m: usize, n: usize) -> bool {
	match params.method {
		TrsylMethod::Unblocked => false,
		TrsylMethod::Blocked => true,
		TrsylMethod::Auto => Ord::min(m, n) >= params.blocked_threshold,
	}
}

/// solves $\mathrm{op}(A) X \pm X \mathrm{op}(B) = \mathrm{scale} \cdot C$ for
/// upper quasi-triangular `A` (`m x m`) and `B` (`n x n`), mirroring LAPACK's
/// `?TRSYL` / `?TRSYL3`.
///
/// a nonzero subdiagonal entry opens a $2 \times 2$ block; no two consecutive
/// ones; entries below the first subdiagonal are not read. `C` (`m x n`) is
/// overwritten by `X`. Non-finite input gives an unspecified output, without a
/// panic.
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::*;
/// use colmat::{Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[2.0f64]];
/// let b = mat![[1.0f64]];
/// let mut c = mat![[6.0f64]];
/// let mut mem = MemBuffer::new(sylvester_from_schur_scratch::<f64>(
///     1,
///     1,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// let report = sylvester_from_schur_real(
///     SylvesterOp::Identity,
///     SylvesterOp::Identity,
///     SylvesterSign::Plus,
///     a.as_ref(),
///     b.as_ref(),
///     c.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// );
/// assert_eq!(report.scale, 1.0);
/// assert_eq!(c[(0, 0)], 2.0);
/// ```
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
pub fn sylvester_from_schur_real<T: RealField>(
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	A: MatRef<'_, T>,
	B: MatRef<'_, T>,
	C: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<TrsylParams, T>,
) -> TrsylReport<T> {
	let (ta, tb) = (op_a == SylvesterOp::Adjoint, op_b == SylvesterOp::Adjoint);
	if use_blocked(&params, C.nrows(), C.ncols()) {
		trsyl3::trsyl3(
			ta,
			tb,
			sign,
			A,
			B,
			C,
			par,
			stack,
			params.block_size,
			|a, b, c| trsyl_real::trsyl_real(ta, tb, sign, a, b, c),
		)
	} else {
		trsyl_real::trsyl_real(ta, tb, sign, A, B, C)
	}
}

/// complex version of [`sylvester_from_schur_real`]: `A` and `B` are upper
/// triangular (entries below the diagonal are not read).
///
/// # Panics
/// Panics on a real `T`, on incompatible dimensions or on insufficient scratch.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::*;
/// use colmat::{Par, c64, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[c64::new(2.0, 0.0)]];
/// let b = mat![[c64::new(1.0, 0.0)]];
/// let mut c = mat![[c64::new(6.0, 0.0)]];
/// let mut mem = MemBuffer::new(sylvester_from_schur_scratch::<c64>(
///     1,
///     1,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// let report = sylvester_from_schur_cplx(
///     SylvesterOp::Identity,
///     SylvesterOp::Identity,
///     SylvesterSign::Plus,
///     a.as_ref(),
///     b.as_ref(),
///     c.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// );
/// assert_eq!(report.scale, 1.0);
/// assert_eq!(c[(0, 0)], c64::new(2.0, 0.0));
/// ```
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
pub fn sylvester_from_schur_cplx<T: ComplexField>(
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	A: MatRef<'_, T>,
	B: MatRef<'_, T>,
	C: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<TrsylParams, T>,
) -> TrsylReport<T::Real> {
	crate::assert!(!T::IS_REAL);
	let (ta, tb) = (op_a == SylvesterOp::Adjoint, op_b == SylvesterOp::Adjoint);
	if use_blocked(&params, C.nrows(), C.ncols()) {
		trsyl3::trsyl3(
			ta,
			tb,
			sign,
			A,
			B,
			C,
			par,
			stack,
			params.block_size,
			|a, b, c| trsyl_cplx::trsyl_cplx(ta, tb, sign, a, b, c),
		)
	} else {
		trsyl_cplx::trsyl_cplx(ta, tb, sign, A, B, C)
	}
}

/// computes the size and alignment of the workspace required by [`sylvester`]
/// for `A` of shape `m x m` and `B` of shape `n x n`
///
/// # Examples
/// ```
/// use colmat::linalg::evd::sylvester_scratch;
/// let req = sylvester_scratch::<f64>(
///     4,
///     3,
///     colmat::ParShape::Seq,
///     Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn sylvester_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	par: ParShape,
	params: Spec<SylvesterParams, T>,
) -> StackReq {
	driver_scratch::<T>(m, n, false, par, &params)
}

/// solves $A X + X B = C$ ($A$ is `m x m`, $B$ is `n x n`, $C$ and $X$ are `m x
/// n`); real input uses the real Schur form.
///
/// `X` is workspace and is fully overwritten on success.
///
/// # Errors
/// - [`SylvesterError::NearCommonEigenvalues`]: $A$ and $-B$ have common or
///   very close eigenvalues (Lyapunov: $\lambda_i + \bar\lambda_j \approx 0$).
///   LAPACK perturbs the near-singular pivots and solves; `X` holds that
///   perturbed solution, back-transformed and rescaled. This is the only error
///   after which `X` holds a result.
/// - [`SylvesterError::NoConvergence`]: non-finite input, Schur (QR)
///   nonconvergence, or a solution that is not representable after LAPACK's
///   scale factor is removed. `X` is unspecified (for non-finite input it is
///   left untouched).
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[2.0f64, 1.0], [0.0, 3.0]];
/// let b = mat![[1.0f64]];
/// let c = mat![[1.0f64], [2.0]];
/// let mut x = Mat::<f64>::zeros(2, 1);
/// let mut mem = MemBuffer::new(sylvester_scratch::<f64>(
///     2,
///     1,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// sylvester(
///     a.as_ref(),
///     b.as_ref(),
///     c.as_ref(),
///     x.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert!((&a * &x + &x * &b - &c).norm_l2() < 1e-14);
/// ```
pub fn sylvester<T: ComplexField>(
	A: MatRef<'_, T>,
	B: MatRef<'_, T>,
	C: MatRef<'_, T>,
	X: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SylvesterParams, T>,
) -> Result<(), SylvesterError> {
	bartels_stewart(A, Some(B), C, X, par, stack, &params)
}

/// computes the size and alignment of the workspace required by
/// [`continuous_lyapunov`] for `A` of shape `n x n`
///
/// # Examples
/// ```
/// use colmat::linalg::evd::continuous_lyapunov_scratch;
/// let req = continuous_lyapunov_scratch::<f64>(
///     4,
///     colmat::ParShape::Seq,
///     Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn continuous_lyapunov_scratch<T: ComplexField>(
	n: usize,
	par: ParShape,
	params: Spec<SylvesterParams, T>,
) -> StackReq {
	driver_scratch::<T>(n, n, true, par, &params)
}

/// solves $A X + X A^H = Q$ (the SciPy sign convention), with one Schur
/// decomposition of $A$. `X` is not symmetrized.
///
/// For the controllability Gramian $P$ of $\dot x = A x + B_c u$ (Hurwitz $A$),
/// solve $A P + P A^H = -B_c B_c^H$, i.e. pass $Q = -B_c B_c^H$.
///
/// # Errors
/// - [`SylvesterError::NearCommonEigenvalues`]: $A$ and $-A^H$ have common or
///   very close eigenvalues ($\lambda_i + \bar\lambda_j \approx 0$). LAPACK
///   perturbs the near-singular pivots and solves; `X` holds that perturbed
///   solution, back-transformed and rescaled. This is the only error after
///   which `X` holds a result.
/// - [`SylvesterError::NoConvergence`]: non-finite input, Schur (QR)
///   nonconvergence, or a solution that is not representable after LAPACK's
///   scale factor is removed. `X` is unspecified (for non-finite input it is
///   left untouched).
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[-1.0f64]];
/// let q = mat![[-1.0f64]];
/// let mut x = Mat::<f64>::zeros(1, 1);
/// let mut mem = MemBuffer::new(continuous_lyapunov_scratch::<f64>(
///     1,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// continuous_lyapunov(
///     a.as_ref(),
///     q.as_ref(),
///     x.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert!((x[(0, 0)] - 0.5).abs() < 1e-15);
/// ```
pub fn continuous_lyapunov<T: ComplexField>(
	A: MatRef<'_, T>,
	Q: MatRef<'_, T>,
	X: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SylvesterParams, T>,
) -> Result<(), SylvesterError> {
	bartels_stewart(A, None, Q, X, par, stack, &params)
}

/// computes the size and alignment of the workspace required by
/// [`continuous_lyapunov_hermitian`] for `A` of shape `n x n`
///
/// # Examples
/// ```
/// use colmat::linalg::evd::continuous_lyapunov_hermitian_scratch;
/// let req = continuous_lyapunov_hermitian_scratch::<f64>(
///     4,
///     colmat::ParShape::Seq,
///     Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn continuous_lyapunov_hermitian_scratch<T: ComplexField>(
	n: usize,
	par: ParShape,
	params: Spec<SylvesterParams, T>,
) -> StackReq {
	lyapunov_hermitian_scratch::<T>(n, par, &params)
}

/// solves $A X + X A^H = Q$ (the SciPy sign convention) for Hermitian $Q = Q^H$,
/// guaranteeing an exactly Hermitian solution $X = X^H$ bit for bit.
///
/// One Schur decomposition of $A$ is computed; the triangular Lyapunov system
/// and the back-transformation solve the upper triangle and mirror it to the
/// lower triangle, with real diagonal entries. The input `Q` must be Hermitian
/// ($Q = Q^H$); this is not checked at runtime (no $O(n^2)$ check). For
/// non-Hermitian right-hand sides, use [`continuous_lyapunov`].
///
/// For the controllability Gramian $P$ of $\dot x = A x + B_c u$ (Hurwitz $A$),
/// solve $A P + P A^H = -B_c B_c^H$, i.e. pass $Q = -B_c B_c^H$.
///
/// # Errors
/// - [`SylvesterError::NearCommonEigenvalues`]: $A$ and $-A^H$ have common or
///   very close eigenvalues ($\lambda_i + \bar\lambda_j \approx 0$). The
///   near-singular pivots are perturbed and solved; `X` holds that perturbed
///   solution, back-transformed, rescaled and Hermitian bit for bit. This is
///   the only error after which `X` holds a result.
/// - [`SylvesterError::NoConvergence`]: non-finite input, Schur (QR)
///   nonconvergence, or a solution that is not representable after the scale
///   factor is removed. `X` is unspecified (for non-finite input it is left
///   untouched).
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Examples
/// ```
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[-1.0f64, 0.5], [0.0, -2.0]];
/// let q = mat![[-1.0f64, 0.25], [0.25, -2.0]];
/// let mut x = Mat::<f64>::zeros(2, 2);
/// let mut mem = MemBuffer::new(continuous_lyapunov_hermitian_scratch::<f64>(
///     2,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// continuous_lyapunov_hermitian(
///     a.as_ref(),
///     q.as_ref(),
///     x.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert_eq!(x[(0, 1)].to_bits(), x[(1, 0)].to_bits());
/// assert!((&a * &x + &x * a.transpose() - &q).norm_l2() < 1e-14);
/// ```
pub fn continuous_lyapunov_hermitian<T: ComplexField>(
	A: MatRef<'_, T>,
	Q: MatRef<'_, T>,
	X: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SylvesterParams, T>,
) -> Result<(), SylvesterError> {
	bartels_stewart_lyapunov_hermitian(A, Q, X, par, stack, &params)
}

/// `a + i b`
pub(super) fn from_parts<T: ComplexField>(re: T::Real, im: T::Real) -> T {
	// SAFETY: `coerce` asserts that `Complex<T::Real>` and `T` are the same type
	// (and panics otherwise), so this is an identity conversion. The complex
	// paths only run for `T = Complex<T::Real>` (`c32`, `c64`).
	unsafe { crate::hacks::coerce::<Complex<T::Real>, T>(Complex { re, im }) }
}

/// `x / s` for a real `s`, componentwise (no squared denominator, so no
/// underflow for a tiny `s`); one rounding per component
pub(crate) fn div_real<T: ComplexField>(x: &T, s: &T::Real) -> T {
	if T::IS_REAL {
		from_real::<T>(&(real(x) / s))
	} else {
		from_parts::<T>(real(x) / s, imag(x) / s)
	}
}

fn schur_params(params: &SylvesterParams) -> SchurDecompParams {
	SchurDecompParams {
		hessenberg: params.hessenberg,
		schur: params.schur,
		balance: super::BalanceJob::None,
		non_exhaustive: NonExhaustive(()),
	}
}

/// the workspace of [`bartels_stewart`]: `A` is `m x m`; `B` is `n x n`, or `A`
/// itself (Lyapunov)
fn driver_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	lyapunov: bool,
	par: ParShape,
	params: &SylvesterParams,
) -> StackReq {
	if m == 0 || n == 0 {
		return StackReq::EMPTY;
	}
	// the Schur form and vectors of `B` are not kept in the Lyapunov case
	let nb = if lyapunov { 0 } else { n };
	let eig_cols = if T::IS_REAL { 2 } else { 1 };
	let sp = schur_params(params);
	StackReq::all_of(&[
		temp_mat_scratch::<T>(m, m),
		temp_mat_scratch::<T>(m, m),
		temp_mat_scratch::<T>(nb, nb),
		temp_mat_scratch::<T>(nb, nb),
		temp_mat_scratch::<T>(m, n),
		temp_mat_scratch::<T>(Ord::max(m, nb), eig_cols),
		StackReq::any_of(&[
			schur_form_scratch::<T>(m, true, par, &sp),
			schur_form_scratch::<T>(nb, true, par, &sp),
			sylvester_from_schur_scratch::<T>(
				m,
				n,
				par,
				Spec::new(params.trsyl),
			),
		]),
	])
}

/// the kernel, dispatched on the scalar kind
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
#[allow(clippy::missing_transmute_annotations)] // the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
fn kernel<T: ComplexField>(
	op_b: SylvesterOp,
	A: MatRef<'_, T>,
	B: MatRef<'_, T>,
	C: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: &SylvesterParams,
) -> TrsylReport<T::Real> {
	if const { T::IS_REAL } {
		sylvester_from_schur_real::<T::Real>(
			SylvesterOp::Identity,
			op_b,
			SylvesterSign::Plus,
			unsafe { core::mem::transmute(A) },
			unsafe { core::mem::transmute(B) },
			unsafe { core::mem::transmute(C) },
			par,
			stack,
			Spec::new(params.trsyl),
		)
	} else {
		sylvester_from_schur_cplx::<T>(
			SylvesterOp::Identity,
			op_b,
			SylvesterSign::Plus,
			A,
			B,
			C,
			par,
			stack,
			Spec::new(params.trsyl),
		)
	}
}

/// Bartels-Stewart: `A X + X B = C`, or `A X + X A^H = C` when `B` is `None`
fn bartels_stewart<T: ComplexField>(
	A: MatRef<'_, T>,
	B: Option<MatRef<'_, T>>,
	C: MatRef<'_, T>,
	mut X: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
	params: &SylvesterParams,
) -> Result<(), SylvesterError> {
	let lyapunov = B.is_none();
	let m = A.nrows();
	let n = C.ncols();
	crate::assert!(all(
		A.ncols() == m,
		C.nrows() == m,
		X.nrows() == m,
		X.ncols() == n
	));
	if let Some(B) = B {
		crate::assert!(all(B.nrows() == n, B.ncols() == n));
	} else {
		crate::assert!(m == n);
	}
	if m == 0 || n == 0 {
		return Ok(());
	}
	let finite = |M: MatRef<'_, T>| {
		(0..M.ncols()).all(|j| (0..M.nrows()).all(|i| M[(i, j)].is_finite()))
	};
	if !finite(A) || !finite(C) || !B.is_none_or(finite) {
		return Err(SylvesterError::NoConvergence);
	}
	let nb = if lyapunov { 0 } else { n };

	let (mut Ta, stack) = unsafe { temp_mat_uninit::<T, _, _>(m, m, stack) };
	let (mut Ua, stack) = unsafe { temp_mat_uninit::<T, _, _>(m, m, stack) };
	let (mut Tb, stack) = unsafe { temp_mat_uninit::<T, _, _>(nb, nb, stack) };
	let (mut Vb, stack) = unsafe { temp_mat_uninit::<T, _, _>(nb, nb, stack) };
	let (mut tmp, stack) = unsafe { temp_mat_uninit::<T, _, _>(m, n, stack) };
	let eig_cols = if T::IS_REAL { 2 } else { 1 };
	let (mut eig, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(Ord::max(m, nb), eig_cols, stack) };
	let mut Ta = Ta.as_mat_mut();
	let mut Ua = Ua.as_mat_mut();
	let mut Tb = Tb.as_mat_mut();
	let mut Vb = Vb.as_mat_mut();
	let mut tmp = tmp.as_mat_mut();
	let mut eig = eig.as_mat_mut();

	// Schur forms: A = Ua Ta Ua^H, B = Vb Tb Vb^H
	let sp = schur_params(params);
	{
		let (s, s_im) = eig.rb_mut().subrows_mut(0, m).split_at_col_mut(1);
		let s_im = if T::IS_REAL {
			Some(s_im.col_mut(0))
		} else {
			None
		};
		Ta.copy_from(A);
		schur_form(
			Ta.rb_mut(),
			Some(Ua.rb_mut()),
			s.col_mut(0),
			s_im,
			par.reborrow(),
			stack,
			&sp,
		)
		.map_err(|_| SylvesterError::NoConvergence)?;
	}
	if let Some(B) = B {
		let (s, s_im) = eig.rb_mut().subrows_mut(0, n).split_at_col_mut(1);
		let s_im = if T::IS_REAL {
			Some(s_im.col_mut(0))
		} else {
			None
		};
		Tb.copy_from(B);
		schur_form(
			Tb.rb_mut(),
			Some(Vb.rb_mut()),
			s.col_mut(0),
			s_im,
			par.reborrow(),
			stack,
			&sp,
		)
		.map_err(|_| SylvesterError::NoConvergence)?;
	}
	let V = if lyapunov { Ua.rb() } else { Vb.rb() };

	// X <- U^H C V
	let one = one::<T>();
	linalg::matmul::matmul(
		tmp.rb_mut(),
		Accum::Replace,
		Ua.rb().adjoint(),
		C,
		one.copy(),
		par.reborrow(),
	);
	linalg::matmul::matmul(
		X.rb_mut(),
		Accum::Replace,
		tmp.rb(),
		V,
		one.copy(),
		par.reborrow(),
	);

	// Ta Y + Y Tb = X, or Ta Y + Y Ta^H = X
	let report = if lyapunov {
		kernel(
			SylvesterOp::Adjoint,
			Ta.rb(),
			Ta.rb(),
			X.rb_mut(),
			par.reborrow(),
			stack,
			params,
		)
	} else {
		kernel(
			SylvesterOp::Identity,
			Ta.rb(),
			Tb.rb(),
			X.rb_mut(),
			par.reborrow(),
			stack,
			params,
		)
	};

	// X <- U Y V^H
	linalg::matmul::matmul(
		tmp.rb_mut(),
		Accum::Replace,
		Ua.rb(),
		X.rb(),
		one.copy(),
		par.reborrow(),
	);
	linalg::matmul::matmul(
		X.rb_mut(),
		Accum::Replace,
		tmp.rb(),
		V.adjoint(),
		one,
		par.reborrow(),
	);

	// remove LAPACK's scale factor
	let scale = report.scale;
	if scale == zero() {
		return Err(SylvesterError::NoConvergence);
	}
	let unit = scale == self::one::<T::Real>();
	let mut representable = true;
	for j in 0..n {
		for i in 0..m {
			if !unit {
				X[(i, j)] = div_real(&X[(i, j)], &scale);
			}
			representable &= X[(i, j)].is_finite();
		}
	}
	if !representable {
		return Err(SylvesterError::NoConvergence);
	}
	if report.near_common {
		return Err(SylvesterError::NearCommonEigenvalues);
	}
	Ok(())
}

/// workspace of [`bartels_stewart_lyapunov_hermitian`] for `A` of shape `n x n`
fn lyapunov_hermitian_scratch<T: ComplexField>(
	n: usize,
	par: ParShape,
	params: &SylvesterParams,
) -> StackReq {
	if n == 0 {
		return StackReq::EMPTY;
	}
	let eig_cols = if T::IS_REAL { 2 } else { 1 };
	let sp = schur_params(params);
	let kernel_req = if use_blocked(&params.trsyl, n, n) {
		lyap::lyap3_scratch::<T>(n, params.trsyl.block_size)
	} else {
		StackReq::EMPTY
	};
	StackReq::all_of(&[
		temp_mat_scratch::<T>(n, n),
		temp_mat_scratch::<T>(n, n),
		temp_mat_scratch::<T>(n, n),
		temp_mat_scratch::<T>(n, eig_cols),
		StackReq::any_of(&[
			schur_form_scratch::<T>(n, true, par, &sp),
			kernel_req,
		]),
	])
}

/// one-triangle Hermitian Lyapunov kernel, dispatched on scalar kind and
/// blocking parameters
#[allow(clippy::missing_transmute_annotations)]
fn lyap_kernel<T: ComplexField>(
	T_mat: MatRef<'_, T>,
	C: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: &SylvesterParams,
) -> TrsylReport<T::Real> {
	let n = C.nrows();
	let blocked = use_blocked(&params.trsyl, n, n);
	if const { T::IS_REAL } {
		// SAFETY: `T::IS_REAL` says the scalar is real, and the
		// `ComplexField` contract then makes `T::Real` the same type as
		// `T` (`Real = Self`). Only the view's scalar parameter changes:
		// the data pointer, row/column strides, shape and lifetime are
		// unchanged, and `MatRef` / `MatMut` are plain views over that
		// buffer.
		let T_real: MatRef<'_, T::Real> =
			unsafe { core::mem::transmute(T_mat) };
		let C_real: MatMut<'_, T::Real> = unsafe { core::mem::transmute(C) };
		if blocked {
			lyap::lyap3(
				T_real,
				C_real,
				par,
				stack,
				params.trsyl.block_size,
				lyap::lyap_real,
				|a, b, c| {
					trsyl_real::trsyl_real(
						false,
						true,
						SylvesterSign::Plus,
						a,
						b,
						c,
					)
				},
			)
		} else {
			lyap::lyap_real(T_real, C_real)
		}
	} else if blocked {
		lyap::lyap3(
			T_mat,
			C,
			par,
			stack,
			params.trsyl.block_size,
			lyap::lyap_cplx,
			|a, b, c| {
				trsyl_cplx::trsyl_cplx(
					false,
					true,
					SylvesterSign::Plus,
					a,
					b,
					c,
				)
			},
		)
	} else {
		lyap::lyap_cplx(T_mat, C)
	}
}

/// Bartels-Stewart for Hermitian `A X + X A^H = Q`: solves one triangle and
/// mirrors so `X == X^H` bit for bit
fn bartels_stewart_lyapunov_hermitian<T: ComplexField>(
	A: MatRef<'_, T>,
	Q: MatRef<'_, T>,
	mut X: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
	params: &SylvesterParams,
) -> Result<(), SylvesterError> {
	let n = A.nrows();
	crate::assert!(all(
		A.ncols() == n,
		Q.nrows() == n,
		Q.ncols() == n,
		X.nrows() == n,
		X.ncols() == n
	));
	if n == 0 {
		return Ok(());
	}
	let finite = |M: MatRef<'_, T>| {
		(0..M.ncols()).all(|j| (0..M.nrows()).all(|i| M[(i, j)].is_finite()))
	};
	if !finite(A) || !finite(Q) {
		return Err(SylvesterError::NoConvergence);
	}

	// SAFETY: `temp_mat_uninit` requires every element to be written before it
	// is read. `Ta.copy_from(A)` initializes `Ta` before `schur_form` reads it,
	// `schur_form` writes all of `Ua` and the `eig` columns (`s`, and `s_im`
	// when `T::IS_REAL`), and the two `Accum::Replace` matmuls write all of
	// `tmp` before it is read. The stack was sized by
	// `lyapunov_hermitian_scratch`, so each request fits.
	let (mut Ta, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let (mut Ua, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let (mut tmp, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let eig_cols = if T::IS_REAL { 2 } else { 1 };
	let (mut eig, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n, eig_cols, stack) };
	let mut Ta = Ta.as_mat_mut();
	let mut Ua = Ua.as_mat_mut();
	let mut tmp = tmp.as_mat_mut();
	let mut eig = eig.as_mat_mut();

	// Schur form: A = Ua Ta Ua^H
	let sp = schur_params(params);
	{
		let (s, s_im) = eig.rb_mut().split_at_col_mut(1);
		let s_im = if T::IS_REAL {
			Some(s_im.col_mut(0))
		} else {
			None
		};
		Ta.copy_from(A);
		schur_form(
			Ta.rb_mut(),
			Some(Ua.rb_mut()),
			s.col_mut(0),
			s_im,
			par.reborrow(),
			stack,
			&sp,
		)
		.map_err(|_| SylvesterError::NoConvergence)?;
	}

	// X_upper <- upper(Ua^H Q Ua)
	let one = one::<T>();
	linalg::matmul::matmul(
		tmp.rb_mut(),
		Accum::Replace,
		Ua.rb().adjoint(),
		Q,
		one.copy(),
		par.reborrow(),
	);
	tri_matmul(
		X.rb_mut(),
		BlockStructure::TriangularUpper,
		Accum::Replace,
		tmp.rb(),
		BlockStructure::Rectangular,
		Ua.rb(),
		BlockStructure::Rectangular,
		one.copy(),
		par.reborrow(),
	);

	// Ta Y + Y Ta^H = scale * X_upper (one triangle solved, then mirrored)
	let report =
		lyap_kernel(Ta.rb(), X.rb_mut(), par.reborrow(), stack, params);

	// X_upper <- upper(Ua Y Ua^H)
	linalg::matmul::matmul(
		tmp.rb_mut(),
		Accum::Replace,
		Ua.rb(),
		X.rb(),
		one.copy(),
		par.reborrow(),
	);
	tri_matmul(
		X.rb_mut(),
		BlockStructure::TriangularUpper,
		Accum::Replace,
		tmp.rb(),
		BlockStructure::Rectangular,
		Ua.rb().adjoint(),
		BlockStructure::Rectangular,
		one,
		par.reborrow(),
	);

	// remove scale factor, enforce real diagonal, mirror upper -> lower
	let scale = report.scale;
	if scale == zero() {
		return Err(SylvesterError::NoConvergence);
	}
	let unit = scale == self::one::<T::Real>();
	let mut representable = true;
	for j in 0..n {
		for i in 0..j {
			if !unit {
				X[(i, j)] = div_real(&X[(i, j)], &scale);
			}
			representable &= X[(i, j)].is_finite();
			X[(j, i)] = conj(&X[(i, j)]);
		}
		representable &= X[(j, j)].is_finite();
		let mut d = real(&X[(j, j)]);
		if !unit {
			d = &d / &scale;
		}
		representable &= d.is_finite();
		X[(j, j)] = from_real::<T>(&d);
	}
	if !representable {
		return Err(SylvesterError::NoConvergence);
	}
	if report.near_common {
		return Err(SylvesterError::NearCommonEigenvalues);
	}
	Ok(())
}

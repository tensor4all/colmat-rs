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
//! [`sylvester`] and [`continuous_lyapunov`] are Bartels-Stewart drivers:
//! Schur-decompose the coefficient matrices, solve the triangular
//! (quasi-triangular for real input) problem with the kernels
//! [`sylvester_from_schur_real`] and [`sylvester_from_schur_cplx`], which
//! mirror LAPACK's `?TRSYL` and `?TRSYL3`, and transform back.
use crate::internal_prelude::*;
use linalg::evd::hessenberg::HessenbergParams;
use linalg::evd::schur::{self, SchurParams};

pub(crate) mod laln2;
pub(crate) mod larmm;
pub(crate) mod lasy2;
#[cfg(test)]
mod tests;
mod trsyl3;
mod trsyl_cplx;
mod trsyl_real;

/// error of [`sylvester`] and [`continuous_lyapunov`]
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

fn householder_block_size<T: ComplexField>(n: usize) -> usize {
	linalg::qr::no_pivoting::factor::recommended_block_size::<T>(n - 1, n - 1)
}

/// the workspace of [`schur_form`] for an `n x n` matrix
fn schur_form_scratch<T: ComplexField>(
	n: usize,
	par: ParShape,
	params: &SylvesterParams,
) -> StackReq {
	if n == 0 {
		return StackReq::EMPTY;
	}
	let bs = householder_block_size::<T>(n);
	// `schur_form` takes the `bs x (n - 1)` block of the `n - 1` reflectors
	let householder = temp_mat_scratch::<T>(bs, n - 1);
	let apply = linalg::householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<T>(n - 1, bs, n - 1);
	StackReq::any_of(&[
		householder.and(
			linalg::evd::hessenberg::hessenberg_in_place_scratch::<T>(
				n,
				bs,
				par,
				params.hessenberg.into(),
			)
			.or(apply),
		),
		linalg::evd::schur::multishift_qr_scratch::<T>(
			n,
			n,
			true,
			true,
			par,
			params.schur,
		),
	])
}

/// overwrites `H` (a copy of the input) with its real (complex) Schur form and
/// sets `Z` to the Schur vectors, as `evd` does; `s` and `s_im` receive the
/// eigenvalues
#[allow(clippy::missing_transmute_annotations)] // the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
fn schur_form<T: ComplexField>(
	mut H: MatMut<'_, T>,
	mut Z: MatMut<'_, T>,
	mut s: ColMut<'_, T>,
	mut s_im: Option<ColMut<'_, T>>,
	mut par: Par,
	stack: &mut MemStack,
	params: &SylvesterParams,
) -> Result<(), SylvesterError> {
	let n = H.nrows();
	let bs = householder_block_size::<T>(n);
	{
		let (mut householder, stack) =
			unsafe { temp_mat_uninit::<T, _, _>(bs, n - 1, stack) };
		let mut householder = householder.as_mat_mut();
		linalg::evd::hessenberg::hessenberg_in_place(
			H.rb_mut(),
			householder.rb_mut(),
			par.reborrow(),
			stack,
			params.hessenberg.into(),
		);
		Z.fill(zero());
		Z.rb_mut().diagonal_mut().fill(one());
		linalg::householder::apply_block_householder_sequence_on_the_right_in_place_with_conj(
			H.rb().submatrix(1, 0, n - 1, n - 1),
			householder.rb(),
			Conj::No,
			Z.rb_mut().submatrix_mut(1, 1, n - 1, n - 1),
			par.reborrow(),
			stack,
		);
		for j in 0..n {
			for i in j + 2..n {
				H[(i, j)] = zero();
			}
		}
	}
	if const { T::IS_REAL } {
		let (info, _, _) = schur::real_schur::multishift_qr::<T::Real>(
			true,
			unsafe { core::mem::transmute(H.rb_mut()) },
			unsafe { core::mem::transmute(Some(Z.rb_mut())) },
			unsafe { core::mem::transmute(s.rb_mut()) },
			unsafe { core::mem::transmute(s_im.rb_mut().unwrap()) },
			0,
			n,
			par.reborrow(),
			stack,
			params.schur,
		);
		if info != 0 {
			return Err(SylvesterError::NoConvergence);
		}
	} else {
		let (info, _, _) = schur::complex_schur::multishift_qr::<T>(
			true,
			H.rb_mut(),
			Some(Z.rb_mut()),
			s.rb_mut(),
			0,
			n,
			par.reborrow(),
			stack,
			params.schur,
		);
		if info != 0 {
			return Err(SylvesterError::NoConvergence);
		}
	}
	Ok(())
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
	StackReq::all_of(&[
		temp_mat_scratch::<T>(m, m),
		temp_mat_scratch::<T>(m, m),
		temp_mat_scratch::<T>(nb, nb),
		temp_mat_scratch::<T>(nb, nb),
		temp_mat_scratch::<T>(m, n),
		temp_mat_scratch::<T>(Ord::max(m, nb), eig_cols),
		StackReq::any_of(&[
			schur_form_scratch::<T>(m, par, params),
			schur_form_scratch::<T>(nb, par, params),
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
			Ua.rb_mut(),
			s.col_mut(0),
			s_im,
			par.reborrow(),
			stack,
			params,
		)?;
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
			Vb.rb_mut(),
			s.col_mut(0),
			s_im,
			par.reborrow(),
			stack,
			params,
		)?;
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

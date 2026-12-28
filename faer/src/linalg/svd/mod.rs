//! low level implementation of the svd of a matrix
//!
//! the svd of a matrix $A$ of shape $(m, n)$ is a decomposition into three
//! components $U$, $S$, and $V$, such that:
//!
//! - $U$ has shape $(m, m)$ and is a unitary matrix
//! - $V$ has shape $(n, n)$ and is a unitary matrix
//! - $S$ has shape $(m, n)$ and is zero everywhere except the main diagonal
//! - and finally:
//!
//! $$A = U S V^H$$
use crate::assert;
use crate::internal_prelude::*;
use bidiag::BidiagParams;
use linalg::qr::no_pivoting::factor::QrParams;
/// bidiagonalization
pub mod bidiag;
pub(crate) mod bidiag_svd;
pub(crate) mod dqds;
/// whether the singular vectors should be computed
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ComputeSvdVectors {
	/// do not compute singular vectors
	No,
	/// compute the first $\min(\text{nrows}, \text{ncols})$ singular vectors
	Thin,
	/// compute singular vectors
	Full,
}
/// svd error
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SvdError {
	/// the iteration failed to converge or the input or result was nonfinite;
	/// an entry point may also return it for an input condition listed in its
	/// `# Errors` section
	NoConvergence,
}
impl core::fmt::Display for SvdError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NoConvergence => f.write_str(
				"SVD did not converge, or the input or result was not finite",
			),
		}
	}
}
impl core::error::Error for SvdError {}
/// svd tuning parameters
#[derive(Debug, Copy, Clone)]
pub struct SvdParams {
	/// bidiagonalization parameters
	pub bidiag: BidiagParams,
	/// $QR$ parameters
	pub qr: QrParams,
	/// threshold at which the implementation should stop recursing
	///
	/// this is also the QR leaf of the divide-and-conquer bidiagonal SVD, floored
	/// at 4 there but not at the entry gate. see `Auto` below.
	pub recursion_threshold: usize,
	/// threshold at which parallelism should be disabled
	pub qr_ratio_threshold: f64,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: ComplexField> Auto<T> for SvdParams {
	fn auto() -> Self {
		Self {
			// 40, not 128. this field is also the divide-and-conquer QR leaf, so 128
			// meant no size below it ever reached `divide_and_conquer`: a 96-square thin
			// SVD ran one `qr_algorithm` over the whole bidiagonal, which takes no `Par`.
			// the leaf is flat between 33 and 44; the measurements that chose 40, and the
			// MKL comparison, are in docs/worklogs/2026-11-12-svd-dc-threshold.md.
			recursion_threshold: 40,
			qr_ratio_threshold: 11.0 / 6.0,
			bidiag: auto!(T),
			qr: auto!(T),
			non_exhaustive: NonExhaustive(()),
		}
	}
}
/// rows to allocate for an `m`-row work copy of the input.
///
/// a column stride that is a multiple of 1 KiB maps the entries of one row onto a few L1 sets (a 512-row
/// `f64` copy has a 4 KiB stride and every entry of a row lands in the same set), and the
/// bidiagonalisation reads and writes rows at every step. 64 more bytes per column spread a row over
/// the sets; measured on the bidiagonalisation alone at eight threads: 512 18.6 -> 15.3 ms, 256
/// 5.3 -> 4.8 ms, with 500 and 520 at 14.6 and 15.8.
///
/// the decision is taken on the column stride the allocation will have, not on `m`: `temp_mat_uninit`
/// rounds the row count up to its alignment (8 `f64` for a 64-byte alignment), so a 511-row `f64` copy
/// gets a 512-element (4 KiB) stride although `511 * 8` is not a multiple of 1 KiB. the padding is one
/// alignment unit, so the padded stride is the rounded one plus 64 bytes.
fn work_rows<T>(m: usize) -> usize {
	let size = core::mem::size_of::<T>();
	if size == 0 {
		return m;
	}
	let align = crate::mat::matown::align_for(
		size,
		core::mem::align_of::<T>(),
		core::mem::needs_drop::<T>(),
	);
	let stride = if align > size {
		m.msrv_next_multiple_of(align / size)
	} else {
		m
	};
	if (stride * size).is_multiple_of(1024) {
		m + 64usize.div_ceil(size)
	} else {
		m
	}
}
fn svd_imp_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	compute_u: ComputeSvdVectors,
	compute_v: ComputeSvdVectors,
	bidiag_svd_scratch: fn(
		n: usize,
		compute_u: bool,
		compute_v: bool,
		par: ParShape,
		params: SvdParams,
	) -> StackReq,
	params: SvdParams,
	par: ParShape,
) -> StackReq {
	assert!(m >= n);
	let householder_block_size =
		linalg::qr::no_pivoting::factor::recommended_block_size::<T>(m, n);
	let bid = temp_mat_scratch::<T>(work_rows::<T>(m), n);
	let householder_left = temp_mat_scratch::<T>(householder_block_size, n);
	let householder_right = temp_mat_scratch::<T>(householder_block_size, n);
	let compute_bidiag =
		bidiag::bidiag_in_place_scratch::<T>(m, n, par, params.bidiag.into());
	let diag = temp_mat_scratch::<T>(n, 1);
	let subdiag = diag;
	let compute_ub = compute_v != ComputeSvdVectors::No;
	let compute_vb = compute_u != ComputeSvdVectors::No;
	let u_b = temp_mat_scratch::<T>(if compute_ub { n + 1 } else { 2 }, n + 1);
	let v_b = temp_mat_scratch::<T>(n, if compute_vb { n } else { 0 });
	let compute_bidiag_svd =
		bidiag_svd_scratch(n, compute_ub, compute_vb, par, params);
	let apply_householder_u = linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
		m,
		householder_block_size,
		match compute_u {
			ComputeSvdVectors::No => 0,
			ComputeSvdVectors::Thin => n,
			ComputeSvdVectors::Full => m,
		},
	);
	let apply_householder_v = linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
		n - 1,
		householder_block_size,
		match compute_v {
			ComputeSvdVectors::No => 0,
			_ => n,
		},
	);
	StackReq::all_of(&[
		bid,
		householder_left,
		householder_right,
		StackReq::any_of(&[
			compute_bidiag,
			StackReq::all_of(&[
				diag,
				subdiag,
				u_b,
				v_b,
				StackReq::any_of(&[
					compute_bidiag_svd,
					StackReq::all_of(&[
						apply_householder_u,
						apply_householder_v,
					]),
				]),
			]),
		]),
	])
}
fn bidiag_cplx_svd_scratch<T: ComplexField>(
	n: usize,
	compute_u: bool,
	compute_v: bool,
	par: ParShape,
	params: SvdParams,
) -> StackReq {
	StackReq::all_of(&[
		temp_mat_scratch::<T>(n, 1).array(4),
		temp_mat_scratch::<T::Real>(n + 1, if compute_u { n + 1 } else { 0 }),
		temp_mat_scratch::<T::Real>(n, if compute_v { n } else { 0 }),
		bidiag_real_svd_scratch::<T::Real>(
			n, compute_u, compute_v, par, params,
		),
	])
}
fn bidiag_real_svd_scratch<T: RealField>(
	n: usize,
	compute_u: bool,
	compute_v: bool,
	par: ParShape,
	params: SvdParams,
) -> StackReq {
	// the values-only route runs dqds first, and falls through to the paths below when it fails
	let dqds = if compute_u || compute_v {
		StackReq::EMPTY
	} else {
		dqds::singular_values_scratch::<T>(n)
	};
	if n < params.recursion_threshold {
		dqds
	} else {
		StackReq::any_of(&[
			dqds,
			StackReq::all_of(&[
				temp_mat_scratch::<T>(2, if compute_u { 0 } else { n + 1 }),
				bidiag_svd::divide_and_conquer_scratch::<T>(
					n,
					params.recursion_threshold,
					compute_u,
					compute_v,
					par,
				),
			]),
		])
	}
}
fn compute_bidiag_cplx_svd<T: ComplexField>(
	mut diag: ColMut<'_, T, usize, ContiguousFwd>,
	subdiag: ColMut<'_, T, usize, ContiguousFwd>,
	mut u: Option<MatMut<'_, T>>,
	mut v: Option<MatMut<'_, T>>,
	params: SvdParams,
	par: Par,
	stack: &mut MemStack,
) -> Result<(), SvdError> {
	let n = diag.nrows();
	let (mut diag_real, stack) =
		unsafe { temp_mat_uninit::<T::Real, _, _>(n, 1, stack) };
	let (mut subdiag_real, stack) =
		unsafe { temp_mat_uninit::<T::Real, _, _>(n, 1, stack) };
	let (mut u_real, stack) = unsafe {
		temp_mat_uninit::<T::Real, _, _>(
			n + 1,
			if u.is_some() { n + 1 } else { 0 },
			stack,
		)
	};
	let (mut v_real, stack) = unsafe {
		temp_mat_uninit::<T::Real, _, _>(
			n,
			if v.is_some() { n } else { 0 },
			stack,
		)
	};
	let (mut col_mul, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
	let (mut row_mul, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n - 1, 1, stack) };
	let mut u_real = u.rb().map(|_| u_real.as_mat_mut());
	let mut v_real = v.rb().map(|_| v_real.as_mat_mut());
	let mut diag_real = diag_real
		.as_mat_mut()
		.col_mut(0)
		.try_as_col_major_mut()
		.unwrap();
	let mut subdiag_real = subdiag_real
		.as_mat_mut()
		.col_mut(0)
		.try_as_col_major_mut()
		.unwrap();
	let mut col_mul = col_mul.as_mat_mut().col_mut(0);
	let mut row_mul = row_mul.as_mat_mut().col_mut(0);
	let normalized = |x: T| {
		if x == zero() {
			one()
		} else {
			let norm1 = x.real().abs().fmax(x.imag().abs());
			// a subnormal component scale has an infinite reciprocal; rescale it the
			// way reference `dlarfg` does instead of dividing by a zero product
			let shift = &(if norm1 >= min_positive::<T::Real>() {
				from_f64::<T::Real>(1.0)
			} else {
				from_f64::<T::Real>(4503599627370496.0)
			});
			let y = x.mul_real(shift).mul_real((&norm1 * shift).recip());
			y.mul_real(y.abs().recip())
		}
	};
	let magnitude = |x: &T| {
		// `abs` squares components scaled by `sqrt(min_positive)` or
		// `sqrt(max_positive)`, which flushes a magnitude below `min_positive`
		// to zero and overflows above about `max_positive / 2`. Outside
		// `[min_positive, 1 / min_positive]`, rescale by that exact power of
		// two first; other entries keep the historical `abs` bit for bit.
		let sml = min_positive::<T::Real>();
		let big = sml.recip();
		let m = x.real().abs().fmax(x.imag().abs());
		if m < sml && m != zero() {
			x.mul_real(&big).abs() * sml
		} else if m > big && m.is_finite() {
			x.mul_real(&sml).abs() * big
		} else {
			x.abs()
		}
	};
	let mut col_normalized = normalized(diag[0].conj());
	col_mul[0] = col_normalized.copy();
	diag_real[0] = magnitude(&diag[0]);
	subdiag_real[n - 1] = zero();
	for i in 1..n {
		let row_normalized =
			normalized((&subdiag[i - 1] * col_normalized).conj());
		subdiag_real[i - 1] = magnitude(&subdiag[i - 1]);
		row_mul[i - 1] = row_normalized.conj();
		col_normalized = normalized((&diag[i] * row_normalized).conj());
		diag_real[i] = magnitude(&diag[i]);
		col_mul[i] = col_normalized.copy();
	}
	compute_bidiag_real_svd(
		diag_real.rb_mut(),
		subdiag_real.rb_mut(),
		u_real.rb_mut(),
		v_real.rb_mut(),
		params,
		par,
		stack,
	)?;
	for i in 0..n {
		diag[i] = diag_real[i].to_cplx();
	}
	let u_real = u_real.rb();
	let v_real = v_real.rb();
	if let (Some(mut u), Some(u_real)) = (u.rb_mut(), u_real) {
		z!(u.rb_mut().row_mut(0), u_real.row(0))
			.for_each(|uz!(u, r)| *u = r.to_cplx());
		z!(u.rb_mut().row_mut(n), u_real.row(n))
			.for_each(|uz!(u, r)| *u = r.to_cplx());
		for j in 0..u.ncols() {
			let mut u = u.rb_mut().col_mut(j).subrows_mut(1, n - 1);
			let u_real = u_real.rb().col(j).subrows(1, n - 1);
			z!(u.rb_mut(), u_real, row_mul.rb())
				.for_each(|uz!(u, re, f)| *u = f.mul_real(re));
		}
	}
	if let (Some(mut v), Some(v_real)) = (v.rb_mut(), v_real) {
		for j in 0..v.ncols() {
			let mut v = v.rb_mut().col_mut(j);
			let v_real = v_real.rb().col(j);
			z!(v.rb_mut(), v_real, col_mul.rb())
				.for_each(|uz!(v, re, f)| *v = f.mul_real(re));
		}
	}
	Ok(())
}
fn compute_bidiag_real_svd<T: RealField>(
	mut diag: ColMut<'_, T, usize, ContiguousFwd>,
	mut subdiag: ColMut<'_, T, usize, ContiguousFwd>,
	mut u: Option<MatMut<'_, T, usize, usize>>,
	mut v: Option<MatMut<'_, T, usize, usize>>,
	params: SvdParams,
	par: Par,
	stack: &mut MemStack,
) -> Result<(), SvdError> {
	let n = diag.nrows();
	for i in 0..n {
		if !(diag[i].is_finite() && subdiag[i].is_finite()) {
			return Err(SvdError::NoConvergence);
		}
	}
	if u.is_none() && v.is_none() {
		// Values only: dqds applies no rotations, so a sweep costs one division and one
		// multiplication per entry instead of a rotation's hypot and its two-sided update, and it
		// is what LAPACK's values-only route uses at every size (`DBDSDC(compq='N')` ->
		// `DLASDQ` -> `DBDSQR`'s `ROTATE`-false branch -> `DLASQ1`). It is serial, and still
		// cheaper than the threaded divide-and-conquer at every size and budget measured
		// (`docs/worklogs/2026-10-23-dqds-shift.md`: 6.6 ms against 13.3 ms at n = 512 on eight
		// threads, 25 against 43 at 1024). A rank-deficient bidiagonal keeps the rotation path
		// below, because the qd transform divides by the factors.
		//
		// When dqds does not finish, the rotation path below does, as in LAPACK's `DBDSQR`, which
		// falls through to its implicit QR when `DLASQ1` reports that dqds failed. A bidiagonal
		// whose singular values span more than the range of their squares (DCHKBD type 16, entries
		// `eps^U(-2, 2)`: the zero-shift sweep's running pivot underflows) cannot finish in squared
		// units at all (#110). `dqds::singular_values` writes `diag` only on success and never
		// writes `subdiag`, so the rotation path starts from the caller's bidiagonal.
		if !diag.rb().iter().any(|x| *x == zero())
			&& dqds::singular_values(
				diag.rb_mut().as_slice_mut(),
				subdiag.rb_mut().as_slice_mut(),
				stack,
			)
			.is_ok()
		{
			return Ok(());
		}
	}
	if n < params.recursion_threshold {
		if let Some(mut u) = u.rb_mut() {
			u.fill(zero());
			u.diagonal_mut().fill(one());
		}
		if let Some(mut v) = v.rb_mut() {
			v.fill(zero());
			v.diagonal_mut().fill(one());
		}
		bidiag_svd::qr_algorithm(
			diag.rb_mut(),
			subdiag.rb_mut(),
			u.rb_mut().map(|u| u.submatrix_mut(0, 0, n, n)),
			v.rb_mut(),
		)?;
		Ok(())
	} else {
		let (mut u2, stack) = unsafe {
			temp_mat_uninit::<T::Real, _, _>(
				2,
				if u.is_some() { 0 } else { n + 1 },
				stack,
			)
		};
		bidiag_svd::divide_and_conquer(
			diag.as_row_shape_mut(n),
			subdiag.as_row_shape_mut(n),
			match u {
				Some(u) => bidiag_svd::MatU::Full(u),
				None => bidiag_svd::MatU::TwoRowsStorage(u2.as_mat_mut()),
			},
			v.map(|m| m.as_shape_mut(n, n)),
			par,
			stack,
			params.recursion_threshold,
		)
	}
}
/// Scratch for [`bidiagonal_dqds`]. No heap allocation is made by the call.
///
/// # Examples
/// ```
/// use colmat::dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::svd::{bidiagonal_dqds, bidiagonal_dqds_scratch};
/// let mut memory = MemBuffer::new(bidiagonal_dqds_scratch::<f64>(2));
/// let mut d = [3.0f64, -2.0];
/// bidiagonal_dqds(&mut d, &[0.0], MemStack::new(&mut memory))?;
/// assert!((d[0] - 3.0).abs() < 1e-12 && (d[1] - 2.0).abs() < 1e-12);
/// # Ok::<(), colmat::linalg::svd::SvdError>(())
/// ```
pub fn bidiagonal_dqds_scratch<T: RealField>(dim: usize) -> StackReq {
	if dim <= 1 {
		return StackReq::EMPTY;
	}
	StackReq::all_of(&[
		StackReq::new::<T>(dim),
		StackReq::new::<T>(dim - 1),
		dqds::singular_values_scratch::<T>(dim),
	])
}

/// Computes descending singular values of a real square bidiagonal by dqds.
/// Upper and lower bidiagonals with the same diagonal and off-diagonal have
/// the same singular values. On success, `diag` holds the nonnegative values.
/// `offdiag` is never changed; on error, `diag` is unchanged too.
///
/// This is the dqds operation itself: it does not silently finish by QR or
/// divide-and-conquer. Callers needing recovery can retain this bidiagonal
/// and choose another algorithm. For dimension greater than one the dqds
/// factors require a nonzero diagonal. Empty and singleton inputs are accepted.
/// Scratch is linear in the dimension and all working memory comes from `stack`.
///
/// # Errors
/// Returns [`SvdError::NoConvergence`] for nonfinite input, a zero diagonal in
/// dimension greater than one, failure of the dqds iteration (including a
/// squared-factor range limitation), or nonfinite output. The original inputs
/// remain available for recovery; no LAPACK-specific iteration status or
/// intermediate qd-factor representation is promised.
///
/// # Panics
/// Panics if `offdiag.len() != diag.len().saturating_sub(1)` or `stack` is
/// smaller than [`bidiagonal_dqds_scratch`].
///
/// # Examples
/// ```
/// use colmat::dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::svd::{bidiagonal_dqds, bidiagonal_dqds_scratch};
/// let mut d = [-4.0f64, 2.0, 1.0];
/// let e = [0.0, 0.0];
/// let mut memory = MemBuffer::new(bidiagonal_dqds_scratch::<f64>(d.len()));
/// bidiagonal_dqds(&mut d, &e, MemStack::new(&mut memory))?;
/// assert!(d.iter().zip([4.0, 2.0, 1.0]).all(|(x, y)| (x-y).abs() < 1e-12));
/// assert_eq!(e, [0.0, 0.0]);
/// # Ok::<(), colmat::linalg::svd::SvdError>(())
/// ```
pub fn bidiagonal_dqds<T: RealField>(
	diag: &mut [T],
	offdiag: &[T],
	stack: &mut MemStack,
) -> Result<(), SvdError> {
	let n = diag.len();
	assert!(offdiag.len() == n.saturating_sub(1));
	if !diag.iter().chain(offdiag).all(|x| x.is_finite()) {
		return Err(SvdError::NoConvergence);
	}
	if n == 0 {
		return Ok(());
	}
	if n == 1 {
		diag[0] = diag[0].abs();
		return Ok(());
	}
	if diag.iter().any(|x| *x == zero()) {
		return Err(SvdError::NoConvergence);
	}
	let (mut staged_diag, stack) = stack.make_with::<T>(n, |i| diag[i].copy());
	let (mut staged_off, stack) =
		stack.make_with::<T>(n - 1, |i| offdiag[i].copy());
	dqds::singular_values(&mut staged_diag, &mut staged_off, stack)?;
	if !staged_diag.iter().all(|x| x.is_finite() && *x > zero()) {
		return Err(SvdError::NoConvergence);
	}
	diag.clone_from_slice(&staged_diag);
	Ok(())
}

/// Workspace for [`bidiagonal_svd`], including the padded
/// lower-bidiagonal storage used by the existing divide-and-conquer
/// implementation.
///
/// # Examples
/// ```
/// use colmat::Par;
/// use colmat::linalg::svd::bidiagonal_svd_scratch;
/// let _buffer = dyn_stack::MemBuffer::new(bidiagonal_svd_scratch::<f64>(
///     3,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// ```
pub fn bidiagonal_svd_scratch<T: ComplexField>(
	dim: usize,
	par: ParShape,
	params: Spec<SvdParams, T>,
) -> StackReq {
	let n = dim;
	if n == 0 {
		return StackReq::EMPTY;
	}
	StackReq::all_of(&[
		temp_mat_scratch::<T>(n, 1).array(2),
		temp_mat_scratch::<T>(n + 1, n + 1),
		temp_mat_scratch::<T>(n, n),
		bidiag_cplx_svd_scratch::<T>(n, true, true, par, *params),
	])
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// Computes a square bidiagonal SVD `B = U * diag(s) * V.adjoint()`.
/// `diag` is overwritten with nonnegative, descending singular values (with
/// zero imaginary part). `offdiag` has length `n.saturating_sub(1)` and is
/// unchanged. `upper` selects the superdiagonal rather than the subdiagonal.
/// Both `u` and `v` are `n` by `n`; the output is **V**, not its adjoint.
/// Real and complex entries are supported via the existing phase reduction.
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Errors
/// Returns [`SvdError::NoConvergence`] for nonfinite input, iteration
/// failure, or a result that would not be finite (for example when a complex
/// entry's modulus overflows). Finite input never yields `Ok` with nonfinite
/// output. Outputs are unspecified on error; `offdiag` is always unchanged.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::svd::*;
/// use colmat::{Mat, Par};
/// let mut d = [3.0f64, -2.0];
/// let (mut u, mut v) = (Mat::zeros(2, 2), Mat::zeros(2, 2));
/// let mut mem = MemBuffer::new(bidiagonal_svd_scratch::<f64>(
///     2,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// bidiagonal_svd(
///     &mut d,
///     &[0.0],
///     true,
///     u.as_mut(),
///     v.as_mut(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
/// assert_eq!(d, [3.0, 2.0]);
/// ```
pub fn bidiagonal_svd<T: ComplexField>(
	diag: &mut [T],
	offdiag: &[T],
	upper: bool,
	mut u: MatMut<'_, T>,
	mut v: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SvdParams, T>,
) -> Result<(), SvdError> {
	let n = diag.len();
	assert!(offdiag.len() == n.saturating_sub(1));
	assert!(
		u.nrows() == n && u.ncols() == n && v.nrows() == n && v.ncols() == n
	);
	if !diag.iter().chain(offdiag).all(|x| x.is_finite()) {
		return Err(SvdError::NoConvergence);
	}
	if n == 0 {
		return Ok(());
	}
	// SAFETY: Every entry is written below before the kernel reads the
	// diagonal.
	let (mut d, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
	let (mut e, stack) = temp_mat_zeroed::<T, _, _>(n, 1, stack);
	// SAFETY: The phase-reduction kernel fully writes each factor on success;
	// its error path returns before either factor is read here.
	let (mut left, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n + 1, n + 1, stack) };
	// SAFETY: Same full-overwrite contract as the left factor above.
	let (mut right, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
	let mut d = d.as_mat_mut().col_mut(0).try_as_col_major_mut().unwrap();
	let mut e = e.as_mat_mut().col_mut(0).try_as_col_major_mut().unwrap();
	for i in 0..n {
		d[i] = if upper {
			diag[i].conj()
		} else {
			diag[i].copy()
		};
		if i + 1 < n {
			e[i] = if upper {
				offdiag[i].conj()
			} else {
				offdiag[i].copy()
			};
		}
	}
	compute_bidiag_cplx_svd(
		d.rb_mut(),
		e.rb_mut(),
		Some(left.as_mat_mut()),
		Some(right.as_mat_mut()),
		*params,
		par,
		stack,
	)?;
	// Backstop: finite input never reports success with nonfinite output.
	if !(d.rb().is_all_finite()
		&& left.as_mat_ref().submatrix(0, 0, n, n).is_all_finite()
		&& right.as_mat_ref().is_all_finite())
	{
		return Err(SvdError::NoConvergence);
	}
	for i in 0..n {
		diag[i] = d[i].copy();
	}
	if upper {
		u.copy_from(right.as_mat_ref());
		v.copy_from(left.as_mat_ref().submatrix(0, 0, n, n));
	} else {
		u.copy_from(left.as_mat_ref().submatrix(0, 0, n, n));
		v.copy_from(right.as_mat_ref());
	}
	Ok(())
}
/// LAPACK xGESVD's safe interval, using exact powers of two as in `geev_scaling`.
/// `max` must be finite and is the largest real or imaginary component.
fn input_scale<R: RealField>(mut max: R) -> Option<R> {
	let small = sqrt_min_positive::<R>() / eps::<R>();
	let big = small.recip();
	let step = if max > big {
		from_f64::<R>(0.5)
	} else if max < small && max != zero() {
		from_f64::<R>(2.0)
	} else {
		return None;
	};
	let mut scale = one::<R>();
	while max < small || max > big {
		max *= &step;
		scale *= &step;
	}
	Some(scale)
}

fn copy_scaled<T: ComplexField>(
	mut dst: MatMut<'_, T>,
	src: MatRef<'_, T>,
	scale: Option<&T::Real>,
) {
	dst.rb_mut().copy_from(src);
	if let Some(scale) = scale {
		z!(dst).for_each(|uz!(x)| *x = x.mul_pow2(scale));
	}
}

#[allow(clippy::type_complexity)] // faer signature shape, kept explicit to match upstream
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// bidiag -> divide conquer svd / qr algo
fn svd_imp<T: ComplexField>(
	matrix: MatRef<'_, T>,
	scale: Option<&T::Real>,
	s: ColMut<'_, T>,
	u: Option<MatMut<'_, T>>,
	v: Option<MatMut<'_, T>>,
	bidiag_svd: fn(
		diag: ColMut<'_, T, usize, ContiguousFwd>,
		subdiag: ColMut<'_, T, usize, ContiguousFwd>,
		u: Option<MatMut<'_, T, usize, usize>>,
		v: Option<MatMut<'_, T, usize, usize>>,
		params: SvdParams,
		par: Par,
		stack: &mut MemStack,
	) -> Result<(), SvdError>,
	mut par: Par,
	stack: &mut MemStack,
	params: SvdParams,
) -> Result<(), SvdError> {
	assert!(matrix.nrows() >= matrix.ncols());
	let m = matrix.nrows();
	let n = matrix.ncols();
	let bs = linalg::qr::no_pivoting::factor::recommended_block_size::<T>(m, n);
	let (mut bid_store, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(work_rows::<T>(m), n, stack) };
	let mut bid = bid_store.as_mat_mut().subrows_mut(0, m);
	let (mut Hl, stack) = unsafe { temp_mat_uninit::<T, _, _>(bs, n, stack) };
	let (mut Hr, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(bs, n - 1, stack) };
	let mut Hl = Hl.as_mat_mut();
	let mut Hr = Hr.as_mat_mut();
	copy_scaled(bid.rb_mut(), matrix, scale);
	let mut bidiag_params = params.bidiag;
	// the values-only path never reads the compact block factors, and building them is a serial
	// pass over the matrix after the factorization
	bidiag_params.compute_householder_factors = !(u.is_none() && v.is_none());
	bidiag::bidiag_in_place(
		bid.rb_mut(),
		Hl.rb_mut(),
		Hr.rb_mut(),
		par.reborrow(),
		stack,
		bidiag_params.into(),
	);
	let (mut diag, stack) = unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
	let (mut subdiag, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
	let mut diag = diag.as_mat_mut().col_mut(0).try_as_col_major_mut().unwrap();
	let mut subdiag = subdiag
		.as_mat_mut()
		.col_mut(0)
		.try_as_col_major_mut()
		.unwrap();
	let (mut ub, stack) = unsafe {
		temp_mat_uninit::<T, _, _>(
			n + 1,
			if v.is_some() { n + 1 } else { 0 },
			stack,
		)
	};
	let (mut vb, stack) = unsafe {
		temp_mat_uninit::<T, _, _>(n, if u.is_some() { n } else { 0 }, stack)
	};
	let mut ub = ub.as_mat_mut();
	let mut vb = vb.as_mat_mut();
	for i in 0..n {
		diag[i] = bid[(i, i)].conj();
		if i + 1 < n {
			subdiag[i] = bid[(i, i + 1)].conj();
		} else {
			subdiag[i] = zero();
		}
	}
	bidiag_svd(
		diag.rb_mut(),
		subdiag.rb_mut(),
		v.rb().map(|_| ub.rb_mut()),
		u.rb().map(|_| vb.rb_mut()),
		params,
		par.reborrow(),
		stack,
	)?;
	{ s }.copy_from(diag);
	if let Some(mut u) = u {
		let ncols = u.ncols();
		u.rb_mut().submatrix_mut(0, 0, n, n).copy_from(vb.rb());
		u.rb_mut().submatrix_mut(n, 0, m - n, ncols).fill(zero());
		u.rb_mut().submatrix_mut(0, n, n, ncols - n).fill(zero());
		u.rb_mut()
			.submatrix_mut(n, n, ncols - n, ncols - n)
			.diagonal_mut()
			.fill(one());
		linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(bid.rb(), Hl.rb(), Conj::No, u, par.reborrow(), stack);
	}
	if let Some(mut v) = v {
		v.copy_from(ub.rb().submatrix(0, 0, n, n));
		for j in 1..n {
			for i in 0..j {
				bid[(j, i)] = bid[(i, j)].copy();
			}
		}
		linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
			bid.rb().submatrix(1, 0, n - 1, n - 1),
			Hr.rb(),
			Conj::Yes,
			v.subrows_mut(1, n - 1),
			par,
			stack,
		);
	}
	Ok(())
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[allow(clippy::missing_transmute_annotations)] // the cast reinterprets the view scalar type in the `IS_REAL` branch; both sides spelled out would repeat the view type
fn compute_squareish_svd<T: ComplexField>(
	matrix: MatRef<'_, T>,
	scale: Option<&T::Real>,
	s: ColMut<'_, T>,
	u: Option<MatMut<'_, T>>,
	v: Option<MatMut<'_, T>>,
	par: Par,
	stack: &mut MemStack,
	params: SvdParams,
) -> Result<(), SvdError> {
	if const { T::IS_REAL } {
		svd_imp::<T::Real>(
			unsafe { core::mem::transmute(matrix) },
			scale,
			unsafe { core::mem::transmute(s) },
			unsafe { core::mem::transmute(u) },
			unsafe { core::mem::transmute(v) },
			compute_bidiag_real_svd::<T::Real>,
			par,
			stack,
			params,
		)
	} else {
		svd_imp::<T>(
			matrix,
			scale,
			s,
			u,
			v,
			compute_bidiag_cplx_svd::<T>,
			par,
			stack,
			params,
		)
	}
}
/// computes the layout of the workspace required to compute a matrix's svd
pub fn svd_scratch<T: ComplexField>(
	nrows: usize,
	ncols: usize,
	compute_u: ComputeSvdVectors,
	compute_v: ComputeSvdVectors,
	par: ParShape,
	params: Spec<SvdParams, T>,
) -> StackReq {
	let params = params.config;
	let mut m = nrows;
	let mut n = ncols;
	let mut compute_u = compute_u;
	let mut compute_v = compute_v;
	if n > m {
		core::mem::swap(&mut m, &mut n);
		core::mem::swap(&mut compute_u, &mut compute_v);
	}
	if n == 0 {
		return StackReq::EMPTY;
	}
	let bidiag_svd_scratch = if const { T::IS_REAL } {
		bidiag_real_svd_scratch::<T::Real>
	} else {
		bidiag_cplx_svd_scratch::<T>
	};
	if m as f64 / n as f64 <= params.qr_ratio_threshold {
		svd_imp_scratch::<T>(
			m,
			n,
			compute_u,
			compute_v,
			bidiag_svd_scratch,
			params,
			par,
		)
	} else {
		let bs =
			linalg::qr::no_pivoting::factor::recommended_block_size::<T>(m, n);
		StackReq::all_of(&[
			temp_mat_scratch::<T>(m, n),
			temp_mat_scratch::<T>(bs, n),
			StackReq::any_of(&[
				StackReq::all_of(&[
					temp_mat_scratch::<T>(n, n),
					svd_imp_scratch::<T>(n, n, compute_u, compute_v, bidiag_svd_scratch, params, par),
				]),
				linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
					m,
					bs,
					match compute_u {
						ComputeSvdVectors::No => 0,
						ComputeSvdVectors::Thin => n,
						ComputeSvdVectors::Full => m,
					},
				),
			]),
		])
	}
}
/// computes the svd of $A$, with the singular vectors being omitted, thin or
/// full
///
/// the singular are stored in $S$, and the singular vectors in $U$ and $V$ such
/// that the singular values are sorted in nonincreasing order
///
/// # Errors
/// Returns [`SvdError::NoConvergence`] for nonfinite input, iteration failure,
/// or if restoring the original scale would produce a nonfinite singular value.
pub fn svd<T: ComplexField>(
	A: MatRef<'_, T>,
	mut s: DiagMut<'_, T>,
	u: Option<MatMut<'_, T>>,
	v: Option<MatMut<'_, T>>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SvdParams, T>,
) -> Result<(), SvdError> {
	if let Some(scale) = svd_scaled(A, s.rb_mut(), u, v, par, stack, params)? {
		let inv = scale.recip();
		let mut s = s.column_vector_mut();
		z!(s.rb_mut()).for_each(|uz!(x)| *x = x.mul_pow2(&inv));
		if !s.rb().is_all_finite() {
			return Err(SvdError::NoConvergence);
		}
	}
	Ok(())
}

/// [`svd`] without restoring the input scale: the singular values in `s` are those of
/// `scale * A` for the returned power of two `scale` (`None` for one), which [`svd`] then
/// divides out. The singular vectors do not depend on it. For callers that need only a
/// product of the factors, which can be representable when $\sigma_{\max}$ is not.
pub(crate) fn svd_scaled<T: ComplexField>(
	A: MatRef<'_, T>,
	s: DiagMut<'_, T>,
	u: Option<MatMut<'_, T>>,
	v: Option<MatMut<'_, T>>,
	mut par: Par,
	stack: &mut MemStack,
	params: Spec<SvdParams, T>,
) -> Result<Option<T::Real>, SvdError> {
	let params = params.config;
	let (m, n) = A.shape();
	let size = Ord::min(m, n);
	assert!(s.dim() == size);
	let mut s = s.column_vector_mut();
	if let Some(u) = u.rb() {
		assert!(all(
			u.nrows() == A.nrows(),
			any(u.ncols() == A.nrows(), u.ncols() == size),
		));
	}
	if let Some(v) = v.rb() {
		assert!(all(
			v.nrows() == A.ncols(),
			any(v.ncols() == A.ncols(), v.ncols() == size),
		));
	}
	#[cfg(feature = "perf-warn")]
	match (u.rb(), v.rb()) {
		(Some(matrix), _) | (_, Some(matrix)) => {
			if matrix.row_stride().unsigned_abs() != 1
				&& crate::__perf_warn!(QR_WARN)
			{
				if matrix.col_stride().unsigned_abs() == 1 {
					log::warn!(
						target : "faer_perf",
						"SVD prefers column-major singular vector matrices. Found row-major matrix."
					);
				} else {
					log::warn!(
						target : "faer_perf",
						"SVD prefers column-major singular vector matrices. Found matrix with generic strides."
					);
				}
			}
		},
		_ => {},
	}
	let mut u = u;
	let mut v = v;
	let mut matrix = A;
	let do_transpose = n > m;
	if do_transpose {
		matrix = matrix.transpose();
		core::mem::swap(&mut u, &mut v)
	}
	let (m, n) = matrix.shape();
	if n == 0 {
		if let Some(mut u) = u {
			u.fill(zero());
			u.rb_mut().diagonal_mut().fill(one());
		}
		return Ok(None);
	}
	let max = matrix.norm_max();
	if !max.is_finite() {
		return Err(SvdError::NoConvergence);
	}
	let scale = input_scale(max);
	if m as f64 / n as f64 <= params.qr_ratio_threshold {
		compute_squareish_svd(
			matrix,
			scale.as_ref(),
			s.rb_mut(),
			u.rb_mut(),
			v.rb_mut(),
			par,
			stack,
			params,
		)?;
	} else {
		let bs =
			linalg::qr::no_pivoting::factor::recommended_block_size::<T>(m, n);
		let (mut qr, stack) =
			unsafe { temp_mat_uninit::<T, _, _>(m, n, stack) };
		let mut qr = qr.as_mat_mut();
		let (mut householder, stack) =
			unsafe { temp_mat_uninit::<T, _, _>(bs, n, stack) };
		let mut householder = householder.as_mat_mut();
		{
			copy_scaled(qr.rb_mut(), matrix, scale.as_ref());
			linalg::qr::no_pivoting::factor::qr_in_place(
				qr.rb_mut(),
				householder.rb_mut(),
				par.reborrow(),
				stack,
				params.qr.into(),
			);
		}
		{
			let (mut r, stack) =
				unsafe { temp_mat_uninit::<T, _, _>(n, n, stack) };
			let mut r = r.as_mat_mut();
			z!(r.rb_mut()).for_each_triangular_lower(
				linalg::zip::Diag::Skip,
				|uz!(dst)| *dst = zero(),
			);
			z!(r.rb_mut(), qr.rb().submatrix(0, 0, n, n))
				.for_each_triangular_upper(
					linalg::zip::Diag::Include,
					|uz!(dst, src)| *dst = src.copy(),
				);
			compute_squareish_svd(
				r.rb(),
				None, // R already has the input scale.
				s.rb_mut(),
				u.rb_mut().map(|u| u.submatrix_mut(0, 0, n, n)),
				v.rb_mut(),
				par.reborrow(),
				stack,
				params,
			)?;
		}
		if let Some(mut u) = u.rb_mut() {
			u.rb_mut().subrows_mut(n, m - n).fill(zero());
			if u.ncols() == m {
				// the extra columns are `Q * [0; I]`, so their top block has
				// to start at zero instead of at the caller's old entries
				u.rb_mut().submatrix_mut(0, n, n, m - n).fill(zero());
				u.rb_mut()
					.submatrix_mut(n, n, m - n, m - n)
					.diagonal_mut()
					.fill(one());
			}
			linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
				qr.rb(),
				householder.rb(),
				Conj::No,
				u.rb_mut(),
				par,
				stack,
			);
		}
	}
	if do_transpose {
		if let Some(u) = u.rb_mut() {
			z!(u).for_each(|uz!(u)| *u = u.conj())
		}
		if let Some(v) = v.rb_mut() {
			z!(v).for_each(|uz!(v)| *v = v.conj())
		}
	}
	Ok(scale)
}
/// computes the layout of the workspace required to compute the pseudoinverse
/// of an `nrows x ncols` matrix from its svd factors
///
/// [`pseudoinverse_from_svd`] and [`pseudoinverse_from_svd_with_tolerance`]
/// take this workspace for an `nrows x ncols` input and an `ncols x nrows`
/// destination.
pub fn pseudoinverse_from_svd_scratch<T: ComplexField>(
	nrows: usize,
	ncols: usize,
	par: ParShape,
) -> StackReq {
	_ = par;
	let size = Ord::min(nrows, ncols);
	StackReq::all_of(&[
		temp_mat_scratch::<T>(nrows, size),
		temp_mat_scratch::<T>(ncols, size),
	])
}
/// computes the pseudoinverse of a rectangular matrix $A$ of shape $m \times n$,
/// given the svd factors $S$, $U$ and $V$
///
/// `pinv` has shape $n \times m$ and receives the truncated sum
///
/// $$A^+ = \sum_{\sigma_j > \text{tol}} \sigma_j^{-1} v_j u_j^H$$
///
/// over the first $k = \min(m, n)$ singular values $\sigma_j$ from the
/// diagonal of `s`, with $u_j$ and $v_j$ the first $k$ columns of `u` (shape
/// $m \times \ge k$) and `v` (shape $n \times \ge k$). The factors satisfy
/// $A = U S V^H$, so both the full and thin [`svd`] layouts are accepted. The
/// default threshold is
///
/// $$\text{tol} = \max(m, n) \cdot \varepsilon \cdot \sigma_{\max},$$
///
/// where $\sigma_{\max}$ is the largest diagonal entry of `s` in magnitude; a
/// singular value is kept only when it is strictly greater than `tol`. See
/// [`pseudoinverse_from_svd_with_tolerance`] for explicit tolerance
/// parameters and for an example that reuses the factors, workspace and
/// destination with two cutoffs.
pub fn pseudoinverse_from_svd<T: ComplexField>(
	pinv: MatMut<'_, T>,
	s: DiagRef<'_, T>,
	u: MatRef<'_, T>,
	v: MatRef<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	pseudoinverse_from_svd_with_tolerance(
		pinv,
		s,
		u,
		v,
		zero(),
		eps::<T::Real>()
			* from_f64::<T::Real>(Ord::max(u.nrows(), v.nrows()) as f64),
		par,
		stack,
	);
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// computes the pseudoinverse of a rectangular matrix $A$ of shape $m \times n$,
/// given the svd factors $S$, $U$ and $V$ and tolerance parameters for
/// determining zero singular values
///
/// `pinv` has shape $n \times m$ and receives the truncated sum
///
/// $$A^+ = \sum_{\sigma_j > \text{tol}} \sigma_j^{-1} v_j u_j^H,
/// \qquad \text{tol} = \max(\text{abs\_tol}, \text{rel\_tol} \cdot \sigma_{\max}),$$
///
/// over the first $k = \min(m, n)$ singular values $\sigma_j$ from the
/// diagonal of `s`, with $u_j$ and $v_j$ the first $k$ columns of `u` (shape
/// $m \times \ge k$) and `v` (shape $n \times \ge k$). The factors satisfy
/// $A = U S V^H$, so both the full and thin [`svd`] layouts are accepted. A
/// singular value is kept only when it is strictly greater than `tol`, so a
/// value equal to the threshold is dropped; $\sigma_{\max}$ is the largest
/// diagonal entry of `s` in magnitude. [`pseudoinverse_from_svd`] uses
/// `abs_tol = 0` and `rel_tol = max(m, n) * eps`.
///
/// # Panics
///
/// With `m = u.nrows()`, `n = v.nrows()`, and `k = min(m, n)`, panics if
/// `u.ncols() < k`, `v.ncols() < k`, `s.dim() < k`, `pinv` does not have shape
/// $n \times m$, or `stack` has insufficient workspace (see
/// [`pseudoinverse_from_svd_scratch`]).
///
/// # Examples
///
/// Factor a `3 x 2` matrix once, then reuse its factors, one workspace and one
/// destination for the default cutoff and for a cutoff equal to the smaller
/// singular value:
///
/// ```
/// use colmat::dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::svd::{
///     pseudoinverse_from_svd, pseudoinverse_from_svd_scratch,
///     pseudoinverse_from_svd_with_tolerance,
/// };
/// use colmat::{Mat, Par, ParShape};
///
/// let a = Mat::<f64>::from_fn(3, 2, |i, j| match (i, j) {
///     (0, 0) => 4.0,
///     (1, 1) => 1.0,
///     _ => 0.0,
/// });
/// let (m, n) = a.shape();
/// let svd = a.as_ref().thin_svd(Par::Seq).unwrap();
/// let sigma_small = svd.S().column_vector()[1];
///
/// let mut mem = MemBuffer::new(pseudoinverse_from_svd_scratch::<f64>(
///     m,
///     n,
///     ParShape::Seq,
/// ));
/// let mut pinv = Mat::<f64>::zeros(n, m);
///
/// // default threshold: both singular values are kept
/// pseudoinverse_from_svd(
///     pinv.as_mut(),
///     svd.S(),
///     svd.U(),
///     svd.V(),
///     Par::Seq,
///     MemStack::new(&mut mem),
/// );
/// assert!((pinv[(0, 0)] - 0.25).abs() < 1e-12);
/// assert!((pinv[(1, 1)] - 1.0).abs() < 1e-12);
///
/// // cutoff equal to the smaller singular value: it is not > tol, so it drops
/// pseudoinverse_from_svd_with_tolerance(
///     pinv.as_mut(),
///     svd.S(),
///     svd.U(),
///     svd.V(),
///     sigma_small,
///     0.0,
///     Par::Seq,
///     MemStack::new(&mut mem),
/// );
/// assert!((pinv[(0, 0)] - 0.25).abs() < 1e-12);
/// assert!(pinv[(1, 1)].abs() < 1e-12);
/// ```
pub fn pseudoinverse_from_svd_with_tolerance<T: ComplexField>(
	pinv: MatMut<'_, T>,
	s: DiagRef<'_, T>,
	u: MatRef<'_, T>,
	v: MatRef<'_, T>,
	abs_tol: T::Real,
	rel_tol: T::Real,
	par: Par,
	stack: &mut MemStack,
) {
	let mut pinv = pinv;
	let m = u.nrows();
	let n = v.nrows();
	let size = Ord::min(m, n);
	assert!(all(
		u.nrows() == m,
		v.nrows() == n,
		u.ncols() >= size,
		v.ncols() >= size,
		s.dim() >= size
	));
	let s = s.column_vector();
	let u = u.get(.., ..size);
	let v = v.get(.., ..size);
	let smax = s.norm_max();
	let tol = abs_tol.fmax(rel_tol * smax);
	let (mut u_trunc, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(m, size, stack) };
	let (mut vp_trunc, _) =
		unsafe { temp_mat_uninit::<T, _, _>(n, size, stack) };
	let mut u_trunc = u_trunc.as_mat_mut();
	let mut vp_trunc = vp_trunc.as_mat_mut();
	let mut len = 0;
	for j in 0..size {
		let x = s[j].absmax();
		if x > tol {
			let p = &s[j].real().recip();
			u_trunc.rb_mut().col_mut(len).copy_from(u.col(j));
			z!(vp_trunc.rb_mut().col_mut(len), v.col(j))
				.for_each(|uz!(dst, src)| *dst = src.mul_real(p));
			len += 1;
		}
	}
	let u_trunc = u_trunc.get(.., ..len);
	let vp_trunc = vp_trunc.get(.., ..len);
	linalg::matmul::matmul(
		pinv.rb_mut(),
		Accum::Replace,
		vp_trunc,
		u_trunc.adjoint(),
		one(),
		par,
	);
}

/// truncated-svd least squares parameters for [`lstsq_from_svd`] and
/// [`svd_lstsq`]
///
/// # Rank cut-off
///
/// let $k = \min(m, n)$ and $\sigma_j$ the real part of `s[j]` for $j < k$:
/// [`svd`] writes the singular values as real numbers stored in `T`, so an
/// imaginary part is ignored. let $\sigma_\max = \max_{j < k} |\sigma_j|$, the
/// maximum over all `k` entries, not `s[0]`: `s` need not be sorted, there is
/// no precondition and no panic on its order, and computing $\sigma_\max$ costs
/// one extra $O(k)$ pass. the threshold is
///
/// $$\text{tol} = \max(\text{abs\_tol}, \text{rel\_tol} \cdot \sigma_\max)$$
///
/// - `abs_tol` absent counts as `0`; `rel_tol` absent means $\max(m, n) \cdot
///   \varepsilon$, the default of [`pseudoinverse_from_svd`].
/// - the tolerances are `f64` and the comparison is made in `T::Real`:
///   `abs_tol` is rounded to `T::Real`. for $\text{rel\_tol} \cdot
///   \sigma_\max$, the mantissa of `rel_tol` is first rounded to the precision
///   of `T::Real` (its exponent is kept), then multiplied by the mantissa of
///   $\sigma_\max$ in `T::Real` and rounded, and both exponents are applied
///   afterwards (one more rounding if the result is subnormal). so neither an
///   `f64` `rel_tol` below the range of `f32` nor a subnormal $\sigma_\max$
///   loses the threshold, but the threshold is not the correctly rounded
///   product: for `f32`, `rel_tol = 0.5 + 3 * 2^-27` rounds to `0.5` first, so
///   with $\sigma_\max = 1.5$ the threshold is `0.75`, not the `0.75 + 2^-24`
///   the exact product rounds to.
/// - a negative or NaN `abs_tol` counts as `0`; `+inf` stays, and drops every
///   finite $\sigma_j$. the relative term $\text{rel\_tol} \cdot \sigma_\max$
///   counts as `0` when $\sigma_\max$ is not finite (a NaN $\sigma_j$ included)
///   or when the product is negative or NaN (`inf * 0`, a NaN or negative
///   `rel_tol`). so an infinite `rel_tol` drops every finite $\sigma_j$ only
///   when $\sigma_\max$ is finite and positive. so $\text{tol} \ge 0$ always,
///   and a zero singular value is never inverted.
/// - $\sigma_j$ is kept unless $\sigma_j \le \text{tol}$ (strict: a value equal
///   to the threshold is dropped), and [`SvdLstsqInfo::rank`] is the number
///   kept. `rel_tol` is relative to $\sigma_\max$, **not** to the previous
///   singular value.
/// - for non-increasing `s`, as [`svd`] returns it, the kept values are a
///   prefix and `rank` is its length. the routines do not rely on the order: a
///   kept value is used wherever it sits.
/// - non-finite: a NaN $\sigma_j$ is never $\le \text{tol}$, so it is kept and
///   propagates into $X$ rather than silently lowering the rank. a NaN or
///   infinite $\sigma_\max$ does not raise the threshold: it only removes the
///   relative term, and the threshold is then `abs_tol`.
///
/// LAPACK `?gelss` with `rcond < 0` uses $\varepsilon \sigma_1$ (with a
/// safe-minimum floor) instead of this default (`dgelss.f`, LAPACK 3.12.0).
///
/// # Examples
/// ```
/// use colmat::linalg::svd::SvdLstsqParams;
/// use colmat::{Spec, auto};
///
/// // keep singular values above 1e-10 * sigma_max, plus an absolute floor
/// let params: Spec<SvdLstsqParams, f64> = Spec::new(SvdLstsqParams {
///     rel_tol: Some(1e-10),
///     abs_tol: Some(1e-300),
///     ..auto!(f64)
/// });
/// assert_eq!(params.rel_tol, Some(1e-10));
///
/// // the default: abs_tol = 0, rel_tol = max(m, n) * eps
/// let default: Spec<SvdLstsqParams, f64> = Default::default();
/// assert_eq!((default.abs_tol, default.rel_tol), (None, None));
/// ```
#[derive(Copy, Clone, Debug)]
pub struct SvdLstsqParams {
	/// absolute singular value tolerance (see [rank cut-off](SvdLstsqParams#rank-cut-off))
	pub abs_tol: Option<f64>,
	/// singular value tolerance relative to the largest one (see
	/// [rank cut-off](SvdLstsqParams#rank-cut-off))
	pub rel_tol: Option<f64>,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: ComplexField> Auto<T> for SvdLstsqParams {
	#[inline]
	fn auto() -> Self {
		Self {
			abs_tol: None,
			rel_tol: None,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
/// information about a truncated-svd least squares solve
///
/// # Examples
/// ```
/// use colmat::linalg::svd::*;
/// use colmat::{Mat, Par};
/// use dyn_stack::{MemBuffer, MemStack};
///
/// // A = 0: every singular value is dropped, X = 0 and the rank is 0
/// let a = Mat::<f64>::zeros(3, 2);
/// let b = Mat::<f64>::ones(3, 1);
/// let mut x = Mat::<f64>::ones(2, 1);
/// let mut s = colmat::diag::Diag::<f64>::zeros(2);
/// let mut mem = MemBuffer::new(svd_lstsq_scratch::<f64>(
///     3,
///     2,
///     1,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// let info: SvdLstsqInfo = svd_lstsq(
///     a.as_ref(),
///     x.as_mut(),
///     s.as_mut(),
///     b.as_ref(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
///     Default::default(),
/// )?;
/// assert_eq!(info.rank, 0);
/// assert!(x.as_ref().norm_max() == 0.0);
/// # Ok::<(), SvdError>(())
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SvdLstsqInfo {
	/// number of singular values kept (see
	/// [rank cut-off](SvdLstsqParams#rank-cut-off)); `0` when every one is dropped
	/// or when $\min(m, n) = 0$
	pub rank: usize,
}

/// computes the layout of the workspace required by [`lstsq_from_svd`] for an
/// `nrows x ncols` matrix and `rhs_ncols` right-hand sides
///
/// the request is exact: the `k x nrhs` product $U_k^H B$ and one
/// `nrows x 1` rescaled column of `rhs` for the [range](lstsq_from_svd#range)
/// repair; nothing when `min(nrows, ncols) == 0` or `rhs_ncols == 0`, where the
/// solve returns before it takes any.
///
/// # Examples
/// ```
/// use colmat::linalg::svd::lstsq_from_svd_scratch;
/// let req = lstsq_from_svd_scratch::<f64>(5, 3, 2, colmat::ParShape::Seq);
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn lstsq_from_svd_scratch<T: ComplexField>(
	nrows: usize,
	ncols: usize,
	rhs_ncols: usize,
	par: ParShape,
) -> StackReq {
	// the `k x nrhs` product `U_k^H B`, then the `m x 1` power-of-two rescaled
	// copy of one column of `B` that the range repair takes (see
	// `lstsq_from_svd`'s `# Range`); the gemm calls need no scratch. with
	// `k == 0` or `nrhs == 0` the solve returns before it takes any
	_ = par;
	let k = Ord::min(nrows, ncols);
	if k == 0 || rhs_ncols == 0 {
		return StackReq::EMPTY;
	}
	StackReq::all_of(&[
		temp_mat_scratch::<T>(k, rhs_ncols),
		temp_mat_scratch::<T>(nrows, 1),
	])
}

/// `tol * x` for a finite `x >= 0`, with both binary exponents applied after
/// the product of the mantissas, so that neither an `f64` tolerance below the
/// range of `R` (an `f32`, say) nor a subnormal `x` loses the product before
/// its exponent is restored. `tol = m_t 2^e_t` and `x = m_x 2^e_x` with
/// `m_t, m_x in [1, 2)`: `m_x m_t in [1, 4)` is rounded once (after `m_t` is
/// rounded to `R`), and `2^(e_t + e_x)` is applied in exact power-of-two steps,
/// with one rounding if the result is subnormal. a zero, negative, NaN or
/// infinite `tol`, and a zero `x`, are multiplied directly, as before
#[allow(clippy::neg_cmp_op_on_partial_ord)] // `!(tol > 0)` is not `tol <= 0`: it also takes a NaN
fn mul_by_f64_tolerance<R: RealField>(tol: f64, x: &R) -> R {
	use linalg::gevd::{exponent_of, mul_pow2 as scale_pow2};
	if tol == f64::INFINITY && *x > zero::<R>() && x.is_finite() {
		// `inf * x` directly: in double-double arithmetic (`fx128`) the
		// product of an infinity and a finite value is NaN, not `+inf`
		return infinity::<R>();
	}
	if !(tol > 0.0) || !tol.is_finite() || !(*x > zero::<R>()) || !x.is_finite()
	{
		return from_f64::<R>(tol) * x;
	}
	// both splits are exact power-of-two scalings
	let e_t = exponent_of::<f64>(&tol);
	let m_t = scale_pow2::<f64>(&tol, -e_t);
	let e_x = exponent_of(x);
	let m_x = scale_pow2(x, -e_x);
	let product = scale_pow2::<R>(&(m_x * from_f64::<R>(m_t)), e_t + e_x);
	// both factors are finite and positive, so a non-finite product overflowed:
	// it is `+inf` (double-double `fx128` produces NaN instead)
	if product.is_finite() {
		product
	} else {
		infinity::<R>()
	}
}

/// the threshold of the [rank cut-off](SvdLstsqParams#rank-cut-off): `tol >= 0`
/// and never NaN, so that `!(sigma <= tol)` keeps a NaN singular value and
/// drops a zero one
fn lstsq_threshold<T: ComplexField>(
	s: ColRef<'_, T>,
	nrows: usize,
	ncols: usize,
	params: &SvdLstsqParams,
) -> T::Real {
	let abs: T::Real = match params.abs_tol {
		Some(tol) => from_f64::<T::Real>(tol),
		None => zero(),
	};
	// a negative or NaN absolute tolerance counts as 0
	let abs = if abs >= zero::<T::Real>() {
		abs
	} else {
		zero()
	};
	// sigma_max, and whether any singular value is NaN (`fmax` would drop it)
	let mut smax = zero::<T::Real>();
	let mut nan = false;
	for j in 0..Ord::min(nrows, ncols) {
		let x = s[j].real().abs();
		if is_nan(&x) {
			nan = true;
		} else if x > smax {
			smax = x;
		}
	}
	// the relative term counts as 0 when sigma_max is not finite, or when the
	// product is negative or NaN (`inf * 0`)
	let rel_term = if nan || !smax.is_finite() {
		zero()
	} else {
		// an explicit `rel_tol` keeps its exponent until after the product (an
		// `f64` tolerance can lie below the range of an `f32` while the product
		// does not); the default is formed in `T::Real` directly
		let term = match params.rel_tol {
			Some(tol) => mul_by_f64_tolerance::<T::Real>(tol, &smax),
			None => {
				eps::<T::Real>()
					* from_f64::<T::Real>(Ord::max(nrows, ncols) as f64)
					* smax
			},
		};
		if term >= zero::<T::Real>() {
			term
		} else {
			zero()
		}
	};
	if abs >= rel_term { abs } else { rel_term }
}

/// `w_K = U_K^H b`, one product per maximal run of kept indices, so a dropped
/// column of `u` is not read and its row of `w` is not written
fn lstsq_project<T: ComplexField>(
	w: MatMut<'_, T>,
	u: MatRef<'_, T>,
	b: MatRef<'_, T>,
	kept: &impl Fn(usize) -> bool,
	par: Par,
) {
	let mut w = w;
	let mut par = par;
	let k = w.nrows();
	let mut j = 0;
	while j < k {
		if !kept(j) {
			j += 1;
			continue;
		}
		let start = j;
		while j < k && kept(j) {
			j += 1;
		}
		linalg::matmul::matmul(
			w.rb_mut().get_mut(start..j, ..),
			Accum::Replace,
			u.get(.., start..j).adjoint(),
			b,
			one(),
			par.reborrow(),
		);
	}
}

/// divides the kept rows of `w` by `sigma_j`, scaled by `2^q`: `q == 0` is the
/// plain quotient `w_j / sigma_j`; otherwise `w_j 2^(q - e_j) / m_j` with
/// `sigma_j = m_j 2^e_j`, `m_j in [1, 2)`, so the shift is exact. both are a
/// true division, one rounding per component: multiplying by a rounded
/// reciprocal rounds twice, which can carry a quotient just below `MAX` over it
/// and loses low bits of a double-double `fx128` once `1 / sigma` is near the
/// bottom of the range. a subnormal `sigma_j` needs no special case. a dropped
/// row is never read or written
fn lstsq_divide_kept_rows<T: ComplexField>(
	w: MatMut<'_, T>,
	s: ColRef<'_, T>,
	kept: &impl Fn(usize) -> bool,
	q: isize,
) {
	use linalg::evd::sylvester::div_real;
	use linalg::gevd::{exponent_of, mul_pow2 as scale_pow2};
	let mut w = w;
	for j in 0..w.nrows() {
		if !kept(j) {
			continue;
		}
		let sigma = s[j].real();
		if q != 0 {
			let ej = exponent_of(&sigma);
			let m = scale_pow2(&sigma, -ej);
			let shift = q - ej;
			z!(w.rb_mut().row_mut(j))
				.for_each(|uz!(e)| *e = div_real(&scale_pow2(e, shift), &m));
		} else {
			z!(w.rb_mut().row_mut(j))
				.for_each(|uz!(e)| *e = div_real(e, &sigma));
		}
	}
}

/// `x = V_K W_K`, one product per maximal run of kept indices (for the
/// non-increasing output of `svd` that is a single prefix); a dropped row of
/// `w` and the matching column of `v` are never read
fn lstsq_apply_v<T: ComplexField>(
	x: MatMut<'_, T>,
	v: MatRef<'_, T>,
	w: MatRef<'_, T>,
	kept: &impl Fn(usize) -> bool,
	par: Par,
) {
	let mut x = x;
	let mut par = par;
	let k = w.nrows();
	let mut first = true;
	let mut j = 0;
	while j < k {
		if !kept(j) {
			j += 1;
			continue;
		}
		let start = j;
		while j < k && kept(j) {
			j += 1;
		}
		linalg::matmul::matmul(
			x.rb_mut(),
			if first { Accum::Replace } else { Accum::Add },
			v.get(.., start..j),
			w.get(start..j, ..),
			one(),
			par.reborrow(),
		);
		first = false;
	}
}

#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat like pseudoinverse_from_svd_with_tolerance
/// solves $\min \|A X - B\|_2$ with minimum $\|X\|_2$ after truncating the
/// singular values of $A$, given its thin svd factors $S$, $U$ and $V$
/// (`?gelss` from an existing svd)
///
/// with $A = U S V^H$ of shape `(m, n)`, $k = \min(m, n)$ and the kept set $K$
/// of the [rank cut-off](SvdLstsqParams#rank-cut-off), $X$ is overwritten with
///
/// $$X = \sum_{j \in K} v_j \sigma_j^{-1} u_j^H B,$$
///
/// and the number of kept values is returned in [`SvdLstsqInfo::rank`]. a tall,
/// square or wide $A$ is accepted.
///
/// - `x` is `n x nrhs` and is only written, never read: a previous content does
///   not matter.
/// - `rhs` is $B$, `m x nrhs`. a NaN or infinity in `rhs` propagates into `x`
///   when `rank > 0`.
/// - non-finite singular values do not switch the cut-off off. a NaN $\sigma_j$
///   is kept, and a NaN or infinite $\sigma_\max$ only removes the relative
///   term, so $\text{tol} \ge 0$ and a zero $\sigma_j$ is never inverted. this
///   deliberately differs from
///   [`ColPivQrParams`](crate::linalg::qr::col_pivoting::factor::ColPivQrParams),
///   which ignores its tolerances on non-finite input: there that only means
///   not truncating, here it would mean dividing by zero. see the [rank
///   cut-off](SvdLstsqParams#rank-cut-off).
/// - `u` is `m x k'` and `v` is `n x k'` with `k' >= k`, and `s` has at least
///   `k` entries; only the first `k` of each are read, so thin and full factors
///   both work.
/// - `rank == 0` (every value dropped, $A = 0$, `m == 0` or `n == 0`) writes $X
///   = 0$. `nrhs == 0` writes nothing and still reports the rank.
///
/// # Range
/// every right-hand side is first solved with the plain arithmetic, all at
/// once: $W_K = U_K^H B$, each kept row divided by $\sigma_j$ (a true division,
/// one rounding), then $X = V_K W_K$. a column is then solved again on its own
/// when its column of $X$ came out non-finite from a finite `rhs` column, or
/// when that `rhs` column's largest entry is below `sfmin / eps`. the repair:
///
/// - shifts the `rhs` column by the smallest power of two that brings its
///   largest entry into `[sfmin / eps, eps / sfmin)`, the bounds LAPACK
///   `?gelss` rescales $B$ into;
/// - scales that column's quotients $(u_j^H b) / \sigma_j$ down by a power of
///   two only if the largest would leave that range;
/// - undoes both shifts on that column of $X$ once.
///
/// a column never shares a scale with another, and a column the plain
/// arithmetic handles is left exactly as it computed it. magnitudes are
/// `max(|re|, |im|)`, so a finite complex entry near the largest finite value
/// is not mistaken for a non-finite one.
///
/// for a finite `rhs`, finite kept $\sigma_j$ and factors with orthonormal
/// columns, as [`svd`] returns them:
///
/// - no intermediate of a repaired column overflows, so an entry of $X$ is
///   infinite only when its value, up to the rounding of the solve, exceeds the
///   largest finite value;
/// - the error of each column of $X$ is normwise: it is bounded relative to
///   $\|A^+\| \|b\|$ for that column's $b$, where $A^+$ is the truncated
///   pseudoinverse, not relative to each entry's own size.
///
/// within that normwise bound, these are not repaired:
///
/// - in a repaired column shifted down, entries of `rhs` smaller than its
///   largest by more than the exponent range of `T::Real` (about $2^{2045}$ for
///   `f64`, $2^{253}$ for `f32`) underflow, and their contribution, which a
///   tiny $\sigma_j$ can make as large as the other entries of $X$, is lost;
/// - a projection that underflows although the column's largest entry is at
///   least `sfmin / eps` (small entries of `u` against an ordinary `rhs`, say)
///   is not detected.
///
/// a NaN or an infinity in `rhs`, or a non-finite projection that the shift
/// does not cure (a NaN in `u`, say), propagates; a non-finite kept
/// $\sigma_j$ turns the repair off for every column.
///
/// on every call this costs one pass over `rhs` and one over `x`; a repaired
/// column also costs a copy of its `rhs` column and two matrix-vector products.
///
/// the workspace is sized by [`lstsq_from_svd_scratch`] with the same `m`, `n`
/// and `nrhs`. the call makes no allocation of its own. the products go through
/// [`linalg::matmul::matmul`]: its native kernel runs on x86_64 with `std` and
/// AVX-512F or AVX2 with FMA; on other targets, without `std`, or on an x86_64
/// CPU without those features it falls back to the `gemm` crate, which may
/// allocate a packing buffer above its retention cap (tensor4all/faer#56).
///
/// # Panics
/// panics if `u.nrows() != rhs.nrows()`, `v.nrows() != x.nrows()`,
/// `x.ncols() != rhs.ncols()`, `u.ncols() < k`, `v.ncols() < k` or `s.dim() <
/// k`. factors already truncated to `r < k` columns are therefore rejected:
/// pass the thin factors and set the [rank cut-off](SvdLstsqParams#rank-cut-off)
/// instead.
///
/// # Examples
/// ```
/// use colmat::linalg::svd::*;
/// use colmat::{Mat, Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
///
/// // rank 1: the second singular value is zero up to rounding
/// let a = mat![[1.0f64, 1.0], [1.0, 1.0], [0.0, 0.0]];
/// let b = mat![[2.0f64], [2.0], [0.0]];
/// let (m, n) = (a.nrows(), a.ncols());
/// let k = Ord::min(m, n);
///
/// let mut s = colmat::diag::Diag::<f64>::zeros(k);
/// let mut u = Mat::<f64>::zeros(m, k);
/// let mut v = Mat::<f64>::zeros(n, k);
/// let mut mem = MemBuffer::new(svd_scratch::<f64>(
///     m,
///     n,
///     ComputeSvdVectors::Thin,
///     ComputeSvdVectors::Thin,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// svd(
///     a.as_ref(),
///     s.as_mut(),
///     Some(u.as_mut()),
///     Some(v.as_mut()),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// )
/// .unwrap();
///
/// let mut x = Mat::<f64>::zeros(n, 1);
/// let mut mem = MemBuffer::new(lstsq_from_svd_scratch::<f64>(
///     m,
///     n,
///     1,
///     colmat::ParShape::Seq,
/// ));
/// let info = lstsq_from_svd(
///     x.as_mut(),
///     s.as_ref(),
///     u.as_ref(),
///     v.as_ref(),
///     b.as_ref(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// );
/// assert_eq!(info.rank, 1);
/// // the minimum-norm solution of x0 + x1 = 2
/// assert!((x[(0, 0)] - 1.0).abs() < 1e-14 && (x[(1, 0)] - 1.0).abs() < 1e-14);
/// ```
pub fn lstsq_from_svd<T: ComplexField>(
	x: MatMut<'_, T>,
	s: DiagRef<'_, T>,
	u: MatRef<'_, T>,
	v: MatRef<'_, T>,
	rhs: MatRef<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SvdLstsqParams, T>,
) -> SvdLstsqInfo {
	let mut x = x;
	let mut par = par;
	let (m, n) = (u.nrows(), v.nrows());
	let nrhs = rhs.ncols();
	let k = Ord::min(m, n);
	assert!(u.nrows() == rhs.nrows());
	assert!(v.nrows() == x.nrows());
	assert!(x.ncols() == rhs.ncols());
	assert!(u.ncols() >= k);
	assert!(v.ncols() >= k);
	assert!(s.dim() >= k);

	let s = s.column_vector();
	let tol = lstsq_threshold::<T>(s, m, n, &params);
	// keep sigma_j unless sigma_j <= tol: a NaN is kept, a zero never is
	#[allow(clippy::neg_cmp_op_on_partial_ord)]
	// `!(<=)` is not `>`: it keeps a NaN
	let kept = |j: usize| !(s[j].real() <= tol);
	let rank = (0..k).filter(|&j| kept(j)).count();
	if rank == 0 {
		x.fill(zero());
		return SvdLstsqInfo { rank };
	}
	if nrhs == 0 {
		return SvdLstsqInfo { rank };
	}

	let u = u.get(.., ..k);
	let v = v.get(.., ..k);
	// W = U_k^H B, with the kept rows scaled by 1 / sigma_j. a dropped row is
	// never read, so what a dropped column of U holds (a NaN, say) stays there
	//
	// `W` is zero-initialized, not left uninitialized: the stack temporary can
	// only be viewed as an initialized `MatMut`, and the ordinary `matmul` may
	// form `&mut` to a destination element before writing it (the row-major
	// matvec route does), which `temp_mat_uninit` forbids. the overwrite-only
	// `matmul_with_conj_uninit` needs a `MatUninitMut`, which the stack
	// temporaries do not offer. the fill is `O(k nrhs)` against the product's
	// `O(m k nrhs)`.
	let (mut w, stack) = temp_mat_zeroed::<T, _, _>(k, nrhs, stack);
	let mut w = w.as_mat_mut();

	// fast path: the plain arithmetic, every right-hand side at once
	lstsq_project(w.rb_mut(), u, rhs, &kept, par.reborrow());
	lstsq_divide_kept_rows(w.rb_mut(), s, &kept, 0);
	lstsq_apply_v(x.rb_mut(), v, w.rb(), &kept, par.reborrow());

	// range repair (see `# Range`), one right-hand side at a time, so a column
	// never shares a scale with another. a column is redone when its solution
	// came out non-finite from a finite `B` (an intermediate overflowed) or
	// when its largest entry is below `smlnum` (the projection may have
	// underflowed). `smlnum` and `bignum` are the bounds `?gelss` scales `B`
	// into (`dgelss.f` 384-387 and 415-431, LAPACK 3.12.0). magnitudes are
	// `max(|re|, |im|)`, which cannot overflow for a finite entry (`|re| +
	// |im|` can). a non-finite kept `sigma_j` turns the repair off, so it
	// propagates
	use linalg::gevd::{exponent_of, mul_pow2 as scale_pow2};
	let smlnum = min_positive::<T::Real>() / eps::<T::Real>();
	let bignum = smlnum.recip();
	let (e_lo, e_hi) = (exponent_of(&smlnum), exponent_of(&bignum));
	let finite = |e: &T| e.real().is_finite() && e.imag().is_finite();
	let mag = |e: &T| {
		let (re, im) = (e.real().abs(), e.imag().abs());
		if re >= im { re } else { im }
	};
	if (0..k).all(|j| !kept(j) || s[j].real().is_finite()) {
		for c in 0..nrhs {
			let b = rhs.get(.., c..c + 1);
			let mut bmax = zero::<T::Real>();
			let mut b_finite = true;
			z!(b).for_each(|uz!(e)| {
				if !finite(e) {
					b_finite = false;
				} else {
					let a = mag(e);
					if a > bmax {
						bmax = a;
					}
				}
			});
			if !b_finite || bmax == zero::<T::Real>() {
				continue;
			}
			let mut x_finite = true;
			z!(x.rb().get(.., c..c + 1)).for_each(|uz!(e)| {
				if !finite(e) {
					x_finite = false;
				}
			});
			if x_finite && bmax >= smlnum {
				continue;
			}
			// step 1: the smallest power-of-two shift that brings the column's
			// largest entry into `[smlnum, bignum)`, as `?gelss` does for `B`
			let eb = if bmax < smlnum {
				e_lo - exponent_of(&bmax)
			} else if bmax >= bignum {
				e_hi - 1 - exponent_of(&bmax)
			} else {
				0
			};
			let mut wc = w.rb_mut().get_mut(.., c..c + 1);
			if eb != 0 {
				let (mut bs, _) = temp_mat_zeroed::<T, _, _>(m, 1, &mut *stack);
				let mut bs = bs.as_mat_mut();
				z!(bs.rb_mut(), b).for_each(|uz!(d, e)| *d = scale_pow2(e, eb));
				lstsq_project(wc.rb_mut(), u, bs.rb(), &kept, par.reborrow());
			} else {
				lstsq_project(wc.rb_mut(), u, b, &kept, par.reborrow());
			}
			// step 2: the largest quotient of the column is about `2^E`,
			// `E = max_j (exponent(|p_j|) - exponent(sigma_j))`. above `e_hi`
			// the column's quotients are scaled down by `2^(e_hi - E)`, so `V`
			// sums values below `2^(e_hi + 2)`; otherwise they are left as they
			// are
			let mut emax: Option<isize> = None;
			let mut p_finite = true;
			for j in 0..k {
				if !kept(j) {
					continue;
				}
				let p = &wc[(j, 0)];
				if !finite(p) {
					p_finite = false;
					break;
				}
				let a = mag(p);
				if a > zero::<T::Real>() {
					let e = exponent_of(&a) - exponent_of(&s[j].real());
					emax = Some(emax.map_or(e, |me| Ord::max(me, e)));
				}
			}
			if !p_finite {
				// a non-finite projection of a finite `B` that the shift did
				// not cure (a NaN or an infinity in `U`): the fast-path column
				// stands, so it propagates
				continue;
			}
			let q = match emax {
				Some(e) if e > e_hi => e_hi - e,
				_ => 0,
			};
			lstsq_divide_kept_rows(wc.rb_mut(), s, &kept, q);
			// step 3: the column of `X`, and both shifts undone once
			let mut xc = x.rb_mut().get_mut(.., c..c + 1);
			lstsq_apply_v(xc.rb_mut(), v, wc.rb(), &kept, par.reborrow());
			let undo = -(eb + q);
			if undo != 0 {
				z!(xc).for_each(|uz!(e)| *e = scale_pow2(e, undo));
			}
		}
	}
	SvdLstsqInfo { rank }
}

/// computes the layout of the workspace required by [`svd_lstsq`] for an
/// `nrows x ncols` matrix and `rhs_ncols` right-hand sides
///
/// the request is the thin $U$ (`nrows x k`) and $V$ (`ncols x k`) plus the
/// larger of [`svd_scratch`] (thin, thin) and [`lstsq_from_svd_scratch`]. it is
/// sufficient, and the solve part is tight; the [`svd_scratch`] part is a
/// sufficient query inherited from [`svd`], which can be larger than the
/// minimum `svd` needs (a few hundred bytes on small matrices), so the total is
/// not claimed to be the minimum.
///
/// # Examples
/// ```
/// use colmat::linalg::svd::svd_lstsq_scratch;
/// let req = svd_lstsq_scratch::<f64>(
///     5,
///     3,
///     2,
///     colmat::ParShape::Seq,
///     Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn svd_lstsq_scratch<T: ComplexField>(
	nrows: usize,
	ncols: usize,
	rhs_ncols: usize,
	par: ParShape,
	svd_params: Spec<SvdParams, T>,
) -> StackReq {
	let size = Ord::min(nrows, ncols);
	StackReq::all_of(&[
		temp_mat_scratch::<T>(nrows, size),
		temp_mat_scratch::<T>(ncols, size),
		StackReq::any_of(&[
			svd_scratch::<T>(
				nrows,
				ncols,
				ComputeSvdVectors::Thin,
				ComputeSvdVectors::Thin,
				par,
				svd_params,
			),
			lstsq_from_svd_scratch::<T>(nrows, ncols, rhs_ncols, par),
		]),
	])
}

#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat like svd
/// solves $\min \|A X - B\|_2$ with minimum $\|X\|_2$ after truncating the
/// singular values of $A$ (LAPACK `?gelss`): the thin [`svd`] of $A$ followed
/// by [`lstsq_from_svd`], all in one workspace
///
/// - `a` is $A$, `m x n`, tall, square or wide; it is not modified.
/// - `x` is `n x nrhs` and is only written, never read.
/// - `s` receives the `min(m, n)` singular values of $A$ in non-increasing
///   order, as `?gelss` returns them.
/// - `rhs` is $B$, `m x nrhs`. it is not checked: a NaN or infinity in `rhs`
///   propagates into `x` when `rank > 0`; `rank == 0` writes $X = 0$ whatever
///   `rhs` holds.
/// - `params` sets the [rank cut-off](SvdLstsqParams#rank-cut-off); the number
///   of kept singular values is returned in [`SvdLstsqInfo::rank`]. `rank == 0`
///   (including $A = 0$, `m == 0` and `n == 0`) writes $X = 0$ and is `Ok`.
///   `nrhs == 0` writes nothing to `x` and still reports the rank.
///
/// # Range
/// [`svd`] rescales $A$, and the solve repairs a right-hand side whose plain
/// arithmetic over- or underflowed as described under [`lstsq_from_svd`]'s
/// `# Range` (`A = [1e307; 1e307]`, `B = [1.5e308; 1.5e308]`, say, gives a
/// finite $X$, about 15).
///
/// the workspace is sized by [`svd_lstsq_scratch`] with the same `m`, `n`,
/// `nrhs` and `svd_params`. the call makes no allocation of its own. the
/// products may allocate through the `gemm` crate wherever
/// [`linalg::matmul::matmul`] falls back to it (see [`lstsq_from_svd`]). on
/// x86_64 with `std` and AVX-512F or AVX2 with FMA a warm call allocates
/// nothing, on `Par::Seq` or on a team.
///
/// # Errors
/// returns [`SvdError::NoConvergence`] exactly when [`svd`] does on `a`: a
/// non-finite entry in `a`, an svd iteration that fails to converge, or a
/// singular value that is not finite after restoring the input scale. `x` and
/// `s` are then unspecified. no other error is returned: a rank of `0` is `Ok`.
///
/// # Panics
/// panics if `x.nrows() != a.ncols()`, `rhs.nrows() != a.nrows()`,
/// `x.ncols() != rhs.ncols()` or `s.dim() != min(a.nrows(), a.ncols())`.
///
/// # Examples
/// ```
/// use colmat::linalg::svd::*;
/// use colmat::{Mat, Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
///
/// // wide: the minimum-norm solution of an underdetermined system
/// let a = mat![[2.0f64, 0.0, 0.0], [0.0, 1.0, 0.0]];
/// let b = mat![[4.0f64], [3.0]];
/// let (m, n) = (a.nrows(), a.ncols());
///
/// let mut x = Mat::<f64>::zeros(n, 1);
/// let mut s = colmat::diag::Diag::<f64>::zeros(Ord::min(m, n));
/// let mut mem = MemBuffer::new(svd_lstsq_scratch::<f64>(
///     m,
///     n,
///     1,
///     colmat::ParShape::Seq,
///     Default::default(),
/// ));
/// let info = svd_lstsq(
///     a.as_ref(),
///     x.as_mut(),
///     s.as_mut(),
///     b.as_ref(),
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
///     Default::default(),
/// )?;
/// assert_eq!(info.rank, 2);
/// assert!((x[(0, 0)] - 2.0).abs() < 1e-14);
/// assert!((x[(1, 0)] - 3.0).abs() < 1e-14);
/// assert!(x[(2, 0)].abs() < 1e-14);
/// # Ok::<(), SvdError>(())
/// ```
pub fn svd_lstsq<T: ComplexField>(
	a: MatRef<'_, T>,
	x: MatMut<'_, T>,
	s: DiagMut<'_, T>,
	rhs: MatRef<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SvdLstsqParams, T>,
	svd_params: Spec<SvdParams, T>,
) -> Result<SvdLstsqInfo, SvdError> {
	let mut s = s;
	let mut par = par;
	let (m, n) = a.shape();
	assert!(x.nrows() == a.ncols());
	assert!(rhs.nrows() == a.nrows());
	assert!(x.ncols() == rhs.ncols());
	assert!(s.dim() == Ord::min(a.nrows(), a.ncols()));

	let k = Ord::min(m, n);
	// zero-initialized, so that `svd` never sees uninitialized elements
	// whatever route it takes (`O((m + n) k)` against its `O(m n k)`)
	let (mut u, stack) = temp_mat_zeroed::<T, _, _>(m, k, stack);
	let (mut v, stack) = temp_mat_zeroed::<T, _, _>(n, k, stack);
	let mut u = u.as_mat_mut();
	let mut v = v.as_mat_mut();
	svd(
		a,
		s.rb_mut(),
		Some(u.rb_mut()),
		Some(v.rb_mut()),
		par.reborrow(),
		stack,
		svd_params,
	)?;
	Ok(lstsq_from_svd(
		x,
		s.rb(),
		u.rb(),
		v.rb(),
		rhs,
		par,
		stack,
		params,
	))
}
#[cfg(test)]
mod tests {
	mod qr_stall;
	// Instantiate the same cases and checks at each native precision.
	mod lapack_svd_f64 {
		type Real = f64;
		type Scalar = Real;
		const GUARD: Scalar = -12345.0;
		const ROTATION_PHASE: Scalar = 1.0;
		fn diagonal_phase(i: usize) -> Scalar {
			if i.is_multiple_of(2) { 1.0 } else { -1.0 }
		}
		use super::super::{
			bidiag_real_svd_scratch as bidiagonal_scratch,
			compute_bidiag_real_svd as compute_bidiagonal,
		};
		mod lapack {
			include!("tests/lapack.rs");
		}
		mod svd_views {
			include!("tests/svd_views.rs");
		}
		mod route_at_the_gate {
			include!("tests/route_at_the_gate.rs");
		}
	}
	mod lapack_svd_f32 {
		type Real = f32;
		type Scalar = Real;
		const GUARD: Scalar = -12345.0;
		const ROTATION_PHASE: Scalar = 1.0;
		fn diagonal_phase(i: usize) -> Scalar {
			if i.is_multiple_of(2) { 1.0 } else { -1.0 }
		}
		use super::super::{
			bidiag_real_svd_scratch as bidiagonal_scratch,
			compute_bidiag_real_svd as compute_bidiagonal,
		};
		mod lapack {
			include!("tests/lapack.rs");
		}
		mod svd_views {
			include!("tests/svd_views.rs");
		}
		mod route_at_the_gate {
			include!("tests/route_at_the_gate.rs");
		}
		#[test]
		fn f32_fixtures_use_single_precision_limits() {
			let (_, large) = lapack::diagonal_case(2, 2, 6);
			assert_eq!(large[0] as f64, f32::MAX.sqrt() as f64);
			let (_, small) = lapack::diagonal_case(2, 2, 7);
			assert_eq!(small[0] as f64, f32::MIN_POSITIVE.sqrt() as f64);
			let (_, geometric) = lapack::diagonal_case(3, 3, 4);
			assert_eq!(geometric[2] as f64, f32::EPSILON as f64);
			let (_, cluster) = lapack::diagonal_case(4, 4, 9);
			assert_eq!(cluster[3] as f64, (1.0 - 24.0 * f32::EPSILON) as f64);
		}
	}
	mod lapack_svd_c64 {
		type Real = f64;
		type Scalar = crate::c64;
		const GUARD: Scalar = Scalar::new(-12345.0, 6789.0);
		const ROTATION_PHASE: Scalar = Scalar::new(0.0, 1.0);
		fn diagonal_phase(i: usize) -> Scalar {
			match i % 4 {
				0 => Scalar::new(0.0, 1.0),
				1 => Scalar::new(0.6, 0.8),
				2 => Scalar::new(-0.8, 0.6),
				_ => Scalar::new(-1.0, 0.0),
			}
		}
		use super::super::{
			bidiag_cplx_svd_scratch as bidiagonal_scratch,
			compute_bidiag_cplx_svd as compute_bidiagonal,
		};
		mod lapack {
			include!("tests/lapack.rs");
		}
		mod svd_views {
			include!("tests/svd_views.rs");
		}
		mod route_at_the_gate {
			include!("tests/route_at_the_gate.rs");
		}
		mod complex_tests {
			include!("tests/complex.rs");
		}
	}
	mod lapack_svd_c32 {
		type Real = f32;
		type Scalar = crate::c32;
		const GUARD: Scalar = Scalar::new(-12345.0, 6789.0);
		const ROTATION_PHASE: Scalar = Scalar::new(0.0, 1.0);
		fn diagonal_phase(i: usize) -> Scalar {
			match i % 4 {
				0 => Scalar::new(0.0, 1.0),
				1 => Scalar::new(0.6, 0.8),
				2 => Scalar::new(-0.8, 0.6),
				_ => Scalar::new(-1.0, 0.0),
			}
		}
		use super::super::{
			bidiag_cplx_svd_scratch as bidiagonal_scratch,
			compute_bidiag_cplx_svd as compute_bidiagonal,
		};
		mod lapack {
			include!("tests/lapack.rs");
		}
		mod svd_views {
			include!("tests/svd_views.rs");
		}
		mod route_at_the_gate {
			include!("tests/route_at_the_gate.rs");
		}
		mod complex_tests {
			include!("tests/complex.rs");
		}
		#[test]
		fn c32_fixtures_use_single_precision_limits() {
			let (_, large) = lapack::diagonal_case(2, 2, 6);
			assert_eq!(large[0] as f64, f32::MAX.sqrt() as f64);
			let (_, small) = lapack::diagonal_case(2, 2, 7);
			assert_eq!(small[0] as f64, f32::MIN_POSITIVE.sqrt() as f64);
			let (_, geometric) = lapack::diagonal_case(3, 3, 4);
			assert_eq!(geometric[2] as f64, f32::EPSILON as f64);
			let (_, cluster) = lapack::diagonal_case(4, 4, 9);
			assert_eq!(cluster[3] as f64, (1.0 - 24.0 * f32::EPSILON) as f64);
		}
	}
	use super::*;
	use crate::assert;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use dyn_stack::MemBuffer;
	#[track_caller]
	fn test_svd<T: ComplexField>(mat: MatRef<'_, T>) {
		let (m, n) = mat.shape();
		let params = Spec::new(SvdParams {
			recursion_threshold: 8,
			qr_ratio_threshold: 1.0,
			..auto!(T)
		});
		let approx_eq = CwiseMat(
			ApproxEq::<T::Real>::eps()
				* from_f64::<T::Real>(8.0 * Ord::max(m, n) as f64).sqrt(),
		);
		{
			let mut s = Mat::zeros(m, n);
			let mut u = Mat::zeros(m, m);
			let mut v = Mat::zeros(n, n);
			svd(
				mat.as_ref(),
				s.as_mut().diagonal_mut(),
				Some(u.as_mut()),
				Some(v.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					m,
					n,
					ComputeSvdVectors::Full,
					ComputeSvdVectors::Full,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			let reconstructed = &u * &s * v.adjoint();
			assert!(reconstructed ~ mat);
		}
		let size = Ord::min(m, n);
		let mut s = Mat::zeros(size, size);
		let mut u = Mat::zeros(m, size);
		let mut v = Mat::zeros(n, size);
		{
			svd(
				mat.as_ref(),
				s.as_mut().diagonal_mut(),
				Some(u.as_mut()),
				Some(v.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					m,
					n,
					ComputeSvdVectors::Thin,
					ComputeSvdVectors::Thin,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			let reconstructed = &u * &s * v.adjoint();
			assert!(reconstructed ~ mat);
		}
		{
			let mut s2 = Mat::zeros(size, size);
			let mut u2 = Mat::zeros(m, size);
			svd(
				mat.as_ref(),
				s2.as_mut().diagonal_mut(),
				Some(u2.as_mut()),
				None,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					m,
					n,
					ComputeSvdVectors::Thin,
					ComputeSvdVectors::No,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			assert!(s2 ~ s);
			assert!(u2 ~ u);
		}
		{
			let mut s2 = Mat::zeros(size, size);
			let mut v2 = Mat::zeros(n, size);
			svd(
				mat.as_ref(),
				s2.as_mut().diagonal_mut(),
				None,
				Some(v2.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					m,
					n,
					ComputeSvdVectors::No,
					ComputeSvdVectors::Thin,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			assert!(s2 ~ s);
			assert!(v2 ~ v);
		}
		{
			let mut s2 = Mat::zeros(size, size);
			svd(
				mat.as_ref(),
				s2.as_mut().diagonal_mut(),
				None,
				None,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					m,
					n,
					ComputeSvdVectors::No,
					ComputeSvdVectors::No,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			assert!(s2 ~ s);
		}
	}
	fn check_tiny_split<T: ComplexField>(a: MatRef<'_, T>) {
		let (m, n) = a.shape();
		let size = Ord::min(m, n);
		let compute = |threshold, want_u, want_v| {
			let params = Spec::new(SvdParams {
				recursion_threshold: threshold,
				..auto!(T)
			});
			let mut s = Col::zeros(size);
			let mut u = Mat::zeros(m, if want_u { size } else { 0 });
			let mut v = Mat::zeros(n, if want_v { size } else { 0 });
			let vectors = |want| {
				if want {
					ComputeSvdVectors::Thin
				} else {
					ComputeSvdVectors::No
				}
			};
			svd(
				a,
				s.as_mut().as_diagonal_mut(),
				if want_u { Some(u.as_mut()) } else { None },
				if want_v { Some(v.as_mut()) } else { None },
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					m,
					n,
					vectors(want_u),
					vectors(want_v),
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			(s, u, v)
		};
		let (reference, _, _) = compute(usize::MAX, true, true);
		for (want_u, want_v) in
			[(true, true), (false, false), (true, false), (false, true)]
		{
			let (s, u, v) = compute(128, want_u, want_v);
			assert!((&s - &reference).norm_max() < from_f64::<T::Real>(1e-13));
			if want_u {
				assert!(
					(u.adjoint() * &u - Mat::<T>::identity(size, size))
						.norm_l2() < from_f64::<T::Real>(1e-13)
				);
			}
			if want_v {
				assert!(
					(v.adjoint() * &v - Mat::<T>::identity(size, size))
						.norm_l2() < from_f64::<T::Real>(1e-13)
				);
			}
			if want_u && want_v {
				let back = &u * s.as_diagonal() * v.adjoint();
				assert!(
					(&back - a).norm_l2() / a.norm_l2()
						< from_f64::<T::Real>(1e-13)
				);
			}
		}
	}
	#[test]
	fn test_v_only_rank_one_exact_scratch() {
		fn check<T: ComplexField>(entry: T, tol: f64) {
			let n = 8;
			let a = Mat::<T>::from_fn(n, n, |i, j| {
				if i == 0 && j == 0 {
					entry.copy()
				} else {
					zero()
				}
			});
			let mut params = Spec::<SvdParams, T>::default();

			params.config.recursion_threshold = 4;
			let mut s = Col::<T>::zeros(n);
			let mut v = Mat::<T>::zeros(n, n);
			let mut mem = MemBuffer::new(svd_scratch::<T>(
				n,
				n,
				ComputeSvdVectors::No,
				ComputeSvdVectors::Thin,
				ParShape::Seq,
				params,
			));
			svd(
				a.as_ref(),
				s.as_mut().as_diagonal_mut(),
				None,
				Some(v.as_mut()),
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			)
			.unwrap();
			assert!(s.is_all_finite() && v.is_all_finite());
			let expected =
				Col::<T>::from_fn(n, |i| if i == 0 { one() } else { zero() });
			let tol = from_f64::<T::Real>(tol);
			assert!((&s - &expected).norm_max() <= tol.copy());
			assert!(
				(v.adjoint() * &v - Mat::<T>::identity(n, n)).norm_max() <= tol
			);
		}
		check::<f32>(1.0, 1e-5);
		check::<c32>(c32::new(0.0, 1.0), 1e-5);
		check::<f64>(1.0, 1e-13);
		check::<c64>(c64::new(0.0, 1.0), 1e-13);
	}
	/// the column stride of the work copy, as allocated, is never a multiple of 1 KiB; in
	/// particular a 511-row `f64` copy, whose stride is rounded up to 512 elements, is padded.
	#[test]
	fn work_copy_stride_never_aliases_l1_sets() {
		fn stride_bytes<T: ComplexField>(m: usize) -> usize {
			let rows = work_rows::<T>(m);
			let mut mem = MemBuffer::new(temp_mat_scratch::<T>(rows, 2));
			let (work, _) = unsafe {
				temp_mat_uninit::<T, _, _>(rows, 2, MemStack::new(&mut mem))
			};
			let work = work.as_mat_ref();
			assert!(work.nrows() >= m);
			work.col_stride() as usize * core::mem::size_of::<T>()
		}
		fn check<T: ComplexField>() {
			for m in 1..=2100 {
				let bytes = stride_bytes::<T>(m);
				assert!(bytes % 1024 != 0, "m = {m}: stride {bytes} B");
			}
		}
		assert_eq!(stride_bytes::<f64>(511), 520 * 8);
		assert_eq!(stride_bytes::<f64>(500), 504 * 8);
		check::<f32>();
		check::<f64>();
		check::<c32>();
		check::<c64>();
	}
	#[test]
	fn test_tiny_diagonal_at_split() {
		for n in [128, 256] {
			for tiny in [0.0, 1e-15, 1e-13, 1e-10, 1e-6] {
				let a = Mat::<f64>::from_fn(n, n, |i, j| {
					if !(i >= 64 || i != j && j != i + 1) {
						1.0
					} else if i == 64 && j == 64 {
						tiny
					} else {
						0.0
					}
				});
				check_tiny_split(a.as_ref());
				let complex =
					Mat::<c64>::from_fn(n, n, |i, j| c64::new(0.0, a[(i, j)]));
				check_tiny_split(complex.as_ref());
			}
		}
	}
	/// A zero block at a divide-and-conquer split must still hand its parent merge the
	/// identity boundary entry that carries the nonzero part of the spectrum, whatever
	/// singular vectors the caller asked for (#33).
	#[test]
	fn test_zero_block_at_split() {
		fn check<T: ComplexField>(
			n: usize,
			threshold: usize,
			want: (bool, bool),
			tol: f64,
		) {
			let (want_u, want_v) = want;
			let a = Mat::<T>::from_fn(n, n, |i, j| {
				if i == n / 2 && j == n / 2 {
					one()
				} else {
					zero()
				}
			});
			let params = Spec::new(SvdParams {
				recursion_threshold: threshold,
				..auto!(T)
			});
			let vectors = |want| {
				if want {
					ComputeSvdVectors::Full
				} else {
					ComputeSvdVectors::No
				}
			};
			let mut s = Col::<T>::zeros(n);
			let mut u = Mat::<T>::zeros(n, if want_u { n } else { 0 });
			let mut v = Mat::<T>::zeros(n, if want_v { n } else { 0 });
			svd(
				a.as_ref(),
				s.as_mut().as_diagonal_mut(),
				if want_u { Some(u.as_mut()) } else { None },
				if want_v { Some(v.as_mut()) } else { None },
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					n,
					n,
					vectors(want_u),
					vectors(want_v),
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			// `norm_max` skips NaN entries, so finiteness is stated separately
			assert!(s.is_all_finite());
			if want_u {
				assert!(u.is_all_finite());
			}
			if want_v {
				assert!(v.is_all_finite());
			}
			let expected =
				Col::<T>::from_fn(n, |i| if i == 0 { one() } else { zero() });
			let tol = from_f64::<T::Real>(tol);
			assert!((&s - &expected).norm_max() <= tol.copy());
			let identity = Mat::<T>::identity(n, n);
			if want_u && want_v {
				let back = &u * s.as_diagonal() * v.adjoint();
				assert!((&back - &a).norm_max() <= tol.copy());
			}
			if want_u {
				assert!(
					(u.adjoint() * &u - &identity).norm_max() <= tol.copy()
				);
			}
			if want_v {
				assert!(
					(v.adjoint() * &v - &identity).norm_max() <= tol.copy()
				);
			}
		}
		for n in [8usize, 16, 32] {
			for threshold in [4, 8] {
				for want in
					[(true, true), (false, false), (true, false), (false, true)]
				{
					check::<f32>(n, threshold, want, 1e-5);
					check::<c32>(n, threshold, want, 1e-5);
					check::<f64>(n, threshold, want, 1e-13);
					check::<c64>(n, threshold, want, 1e-13);
				}
			}
		}
		// the reported `singular_values()` call runs at the default threshold
		let threshold = <SvdParams as Auto<f64>>::auto().recursion_threshold;
		check::<f64>(256, threshold, (false, false), 1e-13);
	}
	/// An extreme but finite scale must not overflow or underflow the reduction that
	/// bidiagonalisation and the SVD share (#36): the spectrum and the reconstruction
	/// stay finite and accurate.
	#[test]
	fn test_extreme_scale() {
		fn check<T: ComplexField>(s: f64, tol: f64) {
			let scale = from_f64::<T>(s);
			let a = Mat::<T>::from_fn(2, 2, |i, j| match (i, j) {
				(0, 0) => scale.copy(),
				(0, 1) => scale.mul_real(from_f64::<T::Real>(0.5)),
				(1, 1) => scale.copy(),
				_ => zero(),
			});
			let params = Spec::new(SvdParams {
				recursion_threshold: 4,
				..auto!(T)
			});
			let mut sigma = Mat::<T>::zeros(2, 2);
			let mut u = Mat::<T>::zeros(2, 2);
			let mut v = Mat::<T>::zeros(2, 2);
			svd(
				a.as_ref(),
				sigma.as_mut().diagonal_mut(),
				Some(u.as_mut()),
				Some(v.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<T>(
					2,
					2,
					ComputeSvdVectors::Thin,
					ComputeSvdVectors::Thin,
					ParShape::Seq,
					params,
				))),
				params,
			)
			.unwrap();
			let rec = &u * &sigma * v.adjoint();
			let err = (&rec - &a).norm_max();
			assert!(rec.is_all_finite());
			assert!(err <= a.norm_max() * from_f64::<T::Real>(tol));
		}
		for s in [1.0f64, 1e160, 1e-300] {
			check::<f64>(s, 1e-14);
			check::<c64>(s, 1e-14);
		}
		for s in [1.0f64, 1e30, 1e-35] {
			check::<f32>(s, 1e-6);
			check::<c32>(s, 1e-6);
		}
	}
	/// A rank-one matrix's bidiagonalisation cascades down to subnormal entries, where the
	/// row norm's reciprocal (and, for complex input, the phase normalisation's) overflows.
	#[test]
	fn test_rank_one_subnormal_cascade() {
		for n in [16usize, 32, 150] {
			test_svd(Mat::<f32>::full(n, n, 1.0).as_ref());
			test_svd(Mat::<c32>::full(n, n, c32::ONE).as_ref());
		}
		for n in [32usize, 150] {
			test_svd(Mat::<f64>::full(n, n, 1.0).as_ref());
			test_svd(Mat::<c64>::full(n, n, c64::ONE).as_ref());
		}
	}
	#[test]
	fn test_zero_child_at_split() {
		for n in [128, 256] {
			for pos in [0, n / 2, n - 1] {
				let a = Mat::<f64>::from_fn(n, n, |i, j| {
					if i == pos && j == pos { 1.0 } else { 0.0 }
				});
				check_tiny_split(a.as_ref());
				let complex =
					Mat::<c64>::from_fn(n, n, |i, j| c64::new(0.0, a[(i, j)]));
				check_tiny_split(complex.as_ref());
			}
		}
	}
	#[test]
	fn test_real() {
		let rng = &mut StdRng::seed_from_u64(1);
		for (m, n) in [
			(3, 2),
			(2, 2),
			(4, 4),
			(15, 10),
			(10, 10),
			(15, 15),
			(50, 50),
			(100, 100),
			(150, 150),
			(150, 20),
			(20, 150),
		] {
			let mat = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			test_svd(mat.as_ref());
		}
	}
	#[test]
	fn test_cplx() {
		let rng = &mut StdRng::seed_from_u64(1);
		for (m, n) in [
			(1, 1),
			(2, 2),
			(3, 2),
			(2, 2),
			(3, 3),
			(4, 4),
			(15, 10),
			(10, 10),
			(15, 15),
			(16, 16),
			(17, 17),
			(18, 18),
			(19, 19),
			(20, 20),
			(30, 30),
			(50, 50),
			(100, 100),
			(150, 150),
			(150, 20),
			(20, 150),
		] {
			let mat = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			test_svd(mat.as_ref());
		}
	}
	#[test]
	fn test_special() {
		for (m, n) in [
			(3, 2),
			(2, 2),
			(4, 4),
			(15, 10),
			(10, 10),
			(15, 15),
			(50, 50),
			(100, 100),
			(150, 150),
			(150, 20),
			(20, 150),
		] {
			test_svd(Mat::<f64>::zeros(m, n).as_ref());
			test_svd(Mat::<c64>::zeros(m, n).as_ref());
			test_svd(Mat::<f64>::full(m, n, 1.0).as_ref());
			test_svd(Mat::<c64>::full(m, n, c64::ONE).as_ref());
			test_svd(Mat::<f64>::identity(m, n).as_ref());
			test_svd(Mat::<c64>::identity(m, n).as_ref());
		}
	}
	#[test]
	fn test_zink() {
		let diag = [
			-9.931833701529301,
			-10.920807536026027,
			-52.33647796311243,
			2.3685025127736967,
			2.421701994236093,
			-0.5051763005624579,
			-0.04808263896606017,
			-0.003875251886338955,
			-0.0006413264967716465,
			-0.003381944152463707,
			2.981152313236375e-5,
			5.4290648208388795e-6,
			-6.329275972084404e-7,
			-6.879142344209158e-7,
			-5.265228263479126e-9,
			-2.941999902335516e-9,
			-1.3060984997930294e-10,
			7.07516117218088e-12,
			1.8657003929029376e-12,
			-6.216080089659131e-14,
		];
		let subdiag = [
			-57.8029649868477,
			17.67263066467847,
			8.884153814270894,
			-9.01998231080713,
			-1.028638150814966,
			0.22247719217200435,
			0.016389886745811315,
			-0.004090989452162578,
			0.00036818904090536926,
			-0.0031394146217732367,
			-7.571300829706796e-6,
			3.0045718718618155e-6,
			2.1329796886727743e-6,
			9.259701025627789e-8,
			2.2291214755992877e-9,
			-2.3017207713252894e-9,
			6.807967994979358e-11,
			2.1677299575405587e-12,
			-3.07282771050034e-13,
			0.0,
		];
		let n = diag.len();
		let params = SvdParams {
			recursion_threshold: 8,
			qr_ratio_threshold: 1.0,
			..auto!(f64)
		};
		let mut d = ColRef::from_slice(&diag).to_owned();
		let mut s = ColRef::from_slice(&subdiag).to_owned();
		compute_bidiag_real_svd(
			d.as_mut().try_as_col_major_mut().unwrap(),
			s.as_mut().try_as_col_major_mut().unwrap(),
			None,
			None,
			params,
			Par::Seq,
			MemStack::new(&mut MemBuffer::new(bidiag_real_svd_scratch::<f64>(
				n,
				false,
				false,
				ParShape::Seq,
				params,
			))),
		)
		.unwrap();
		assert!(d[n - 1] != 0.0);
	}
	#[test]
	fn test_pinv() {
		let rng = &mut StdRng::seed_from_u64(0);
		let m = 6;
		let n = 36;
		let mat = CwiseMatDistribution {
			nrows: m,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let pinv = mat.svd(Par::Seq).unwrap().pseudoinverse(Par::Seq);
		let err = &mat * &pinv - Mat::<f64>::identity(m, m);
		assert!(err.norm_max() < 1e-10);
	}
	#[test]
	fn test_pinv2() {
		let rng = &mut StdRng::seed_from_u64(0);
		let m = 36;
		let n = 6;
		let mat = CwiseMatDistribution {
			nrows: m,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let pinv = mat.svd(Par::Seq).unwrap().pseudoinverse(Par::Seq);
		let err = &pinv * &mat - Mat::<f64>::identity(n, n);
		assert!(err.norm_max() < 1e-10);
	}
	/// The phase reduction's magnitude and phase helpers outside the normal
	/// range: for an exact power of two `s`, the singular values of `s B` are
	/// `s` times those of `B`. Entries below `min_positive` were flushed to
	/// zero or made `inf`/NaN, entries above `1 / min_positive` overflowed.
	fn cplx_phase_reduction_is_scale_exact<T: ComplexField>(
		make: fn(f64, f64) -> T,
	) {
		let n = 3;
		let base_d = [make(1.8, -0.4), make(-0.3, 0.7), make(0.5, 0.5)];
		let base_e = [make(0.2, 0.6), make(-0.8, 0.1)];
		let params: SvdParams = auto!(T);
		let run = |s: &T::Real| {
			let mut d = Col::<T>::from_fn(n, |i| base_d[i].mul_real(s));
			let mut e = Col::<T>::from_fn(n, |i| {
				if i + 1 < n {
					base_e[i].mul_real(s)
				} else {
					zero()
				}
			});
			let mut u = Mat::<T>::zeros(n + 1, n + 1);
			let mut v = Mat::<T>::zeros(n, n);
			compute_bidiag_cplx_svd(
				d.as_mut().try_as_col_major_mut().unwrap(),
				e.as_mut().try_as_col_major_mut().unwrap(),
				Some(u.as_mut()),
				Some(v.as_mut()),
				params,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					bidiag_cplx_svd_scratch::<T>(
						n,
						true,
						true,
						ParShape::Seq,
						params,
					),
				)),
			)
			.unwrap();
			assert!(u.is_all_finite() && v.is_all_finite());
			d
		};
		let reference = run(&one());
		let sml = min_positive::<T::Real>();
		for s in [sml.recip(), &sml * from_f64::<T::Real>(0.0625)] {
			let d = run(&s);
			for i in 0..n {
				let scaled_back = d[i].real() / &s;
				assert!(
					(scaled_back - reference[i].real()).abs()
						<= from_f64::<T::Real>(1e3)
							* eps::<T::Real>() * reference[0].real()
				);
			}
		}
	}
	#[test]
	fn cplx_phase_reduction_outside_normal_range() {
		cplx_phase_reduction_is_scale_exact::<c64>(c64::new);
		cplx_phase_reduction_is_scale_exact::<c32>(|r, i| {
			c32::new(r as f32, i as f32)
		});
		cplx_phase_reduction_is_scale_exact::<f64>(|r, _| r);
		cplx_phase_reduction_is_scale_exact::<f32>(|r, _| r as f32);
	}
	/// `svd` promises nonnegative singular values in nonincreasing order, for any
	/// finite input. This 128 x 128 matrix with three nonzero entries
	/// bidiagonalises to a cascade whose spectrum reaches the subnormal range; the
	/// divide-and-conquer merge used to classify a nonzero subnormal value with the
	/// deflated zeros and return `[0.596..., 1.9e-310, 0, ..., 6.3e-4, ...]` (#82).
	#[test]
	fn test_sorted_with_subnormal_at_split() {
		let n = 128;
		// (row, column, real part, imaginary part) of each nonzero entry, as
		// reported in #82.
		let entries = [
			(41, 80, -1.3368711811580607e-64, 3.48452997681476e-64),
			(67, 80, -5.871970588424443e-1, -1.065196368760547e-1),
			(5, 112, -2.8153454475366503e-4, 5.652970997533713e-4),
		];
		let mut a = Mat::<c64>::zeros(n, n);
		for (row, col, re, im) in entries {
			a[(row, col)] = c64::new(re, im);
		}
		let svd = a.as_ref().svd(Par::Seq).unwrap();
		let s = svd.S().column_vector();
		let values: std::vec::Vec<f64> =
			(0..s.nrows()).map(|i| s[i].re).collect();
		for i in 0..n {
			assert!(values[i] >= 0.0);
			assert!(s[i].im == 0.0);
			if i + 1 < n {
				assert!(
					values[i] >= values[i + 1],
					"s[{i}] = {:e} < s[{}] = {:e}",
					values[i],
					i + 1,
					values[i + 1],
				);
			}
		}
		// the two nonzero values of the input, as `zgesdd` reports them
		assert!((values[0] - 0.596780377486914).abs() <= 1e-14);
		assert!((values[1] - 6.315239590698253e-4).abs() <= 1e-17);
		let u = svd.U();
		let v = svd.V();
		let rec = u * svd.S() * v.adjoint();
		assert!((&rec - &a).norm_max() <= 1e-14);
		assert!(
			(u.adjoint() * u - Mat::<c64>::identity(n, n)).norm_max() <= 1e-14
		);
		assert!(
			(v.adjoint() * v - Mat::<c64>::identity(n, n)).norm_max() <= 1e-14
		);
	}
	/// full factors must be orthogonal even when the caller's output buffers
	/// hold old entries; the tall/wide QR path used to leave the top-right block
	/// of `U` (and, after transposition, of `V`) as it found it
	#[test]
	fn full_factors_ignore_old_output_entries() {
		for (m, n) in [(4, 2), (2, 4)] {
			let a = Mat::<f64>::identity(m, n);
			let size = Ord::min(m, n);
			let mut s = Diag::<f64>::zeros(size);
			let mut u = Mat::<f64>::full(m, m, 1.0);
			let mut v = Mat::<f64>::full(n, n, 1.0);
			svd(
				a.as_ref(),
				s.as_mut(),
				Some(u.as_mut()),
				Some(v.as_mut()),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(svd_scratch::<f64>(
					m,
					n,
					ComputeSvdVectors::Full,
					ComputeSvdVectors::Full,
					ParShape::Seq,
					default(),
				))),
				default(),
			)
			.unwrap();
			let orth_u =
				(u.transpose() * &u - Mat::<f64>::identity(m, m)).norm_max();
			let orth_v =
				(v.transpose() * &v - Mat::<f64>::identity(n, n)).norm_max();
			assert!(orth_u < 1e-12, "U orthogonality error {orth_u}");
			assert!(orth_v < 1e-12, "V orthogonality error {orth_v}");
			let rec = u.as_ref().get(.., ..size)
				* s.as_ref() * v.as_ref().get(.., ..size).transpose();
			assert!((&rec - &a).norm_max() < 1e-12);
		}
	}
	/// #437: the values-only path used to square the bidiagonal factors and
	/// then form the trailing 2x2 determinant as `d1 * d2 - f2`, cancelling a
	/// small singular value to an exact zero. These fixed 2x2 rotations
	/// `U diag(1, s) W^T` and the reported determinant matrix have their small
	/// value above `eps * sigma_max`, including the last case at about 45 eps.
	#[test]
	fn values_only_keeps_small_singular_values() {
		let (u, w) = ([[0.6, -0.8], [0.8, 0.6]], [[0.28, -0.96], [0.96, 0.28]]);
		let tol = 32.0 * f64::EPSILON;
		for s in [1e-3_f64, 1e-6, 1e-9, 1e-12, 1e-14] {
			let a = Mat::<f64>::from_fn(2, 2, |i, j| {
				(0..2).map(|k| u[i][k] * [1.0, s][k] * w[j][k]).sum::<f64>()
			});
			let got = a.as_ref().singular_values(Par::Seq).unwrap();
			assert!(got[1] > 0.0, "s={s:e}: got {:e}", got[1]);
			assert!((got[1] - s).abs() <= tol, "f64 s={s:e}: got {:e}", got[1]);

			let ac = Mat::<c64>::from_fn(2, 2, |i, j| c64::new(a[(i, j)], 0.0));
			let gotc = ac.as_ref().singular_values(Par::Seq).unwrap();
			assert!(gotc[1] > 0.0, "c64 s={s:e}: got {:e}", gotc[1]);
			assert!(
				(gotc[1] - s).abs() <= tol,
				"c64 s={s:e}: got {:e}",
				gotc[1]
			);
		}

		// n = 5, a dense bidiagonalisation path through the dqds sweeps:
		// A = U diag(1, 0.5, 0.1, 1e-6, s) W^T with fixed Givens rotations.
		let rotate = |m: &mut [[f64; 5]; 5], p: usize, q: usize, angle: f64| {
			let (sn, cs) = angle.sin_cos();
			for row in m.iter_mut() {
				let (x, y) = (row[p], row[q]);
				row[p] = cs * x + sn * y;
				row[q] = -sn * x + cs * y;
			}
		};
		let mut u5 = [[0.0_f64; 5]; 5];
		let mut w5 = [[0.0_f64; 5]; 5];
		for i in 0..5 {
			u5[i][i] = 1.0;
			w5[i][i] = 1.0;
		}
		for (k, (p, q)) in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
			.into_iter()
			.enumerate()
		{
			rotate(&mut u5, p, q, 0.3 + 0.17 * k as f64);
			rotate(&mut w5, p, q, 0.2 + 0.23 * k as f64);
		}
		let d5 = [1.0, 0.5, 0.1, 1e-6, 1e-14];
		let a5 = Mat::<f64>::from_fn(5, 5, |i, j| {
			(0..5).map(|k| u5[i][k] * d5[k] * w5[j][k]).sum::<f64>()
		});
		let got5 = a5.as_ref().singular_values(Par::Seq).unwrap();
		assert!(got5[4] > 0.0, "n=5: got {:e}", got5[4]);
		assert!(
			(got5[4] - 1e-14).abs() <= 256.0 * f64::EPSILON,
			"n=5: got {:e}",
			got5[4]
		);

		// 2 x 2 with determinant 1e-10, so sigma_min ~= 7.071e-11.
		let v = [1.0000000827403711e-10, -1.0, -2.2204462329708427e-26, 1.0];
		let a = Mat::<f64>::from_fn(2, 2, |i, j| v[i + 2 * j]);
		let got = a.as_ref().singular_values(Par::Seq).unwrap();
		let want = 7.071067811865475e-11;
		assert!(got[1] > 0.0, "determinant case: got {:e}", got[1]);
		assert!(
			(got[1] - want).abs() <= 32.0 * f64::EPSILON,
			"determinant case: got {:e} want {want:e}",
			got[1]
		);
	}
	mod lstsq_svd_f32 {
		type Real = f32;
		type Scalar = f32;
		fn cx(re: Real, _im: Real) -> Scalar {
			re
		}
		mod lstsq {
			include!("tests/lstsq.rs");
		}
	}
	mod lstsq_svd_f64 {
		type Real = f64;
		type Scalar = f64;
		fn cx(re: Real, _im: Real) -> Scalar {
			re
		}
		mod lstsq {
			include!("tests/lstsq.rs");
		}
	}
	mod lstsq_svd_c32 {
		type Real = f32;
		type Scalar = crate::c32;
		fn cx(re: Real, im: Real) -> Scalar {
			Scalar::new(re, im)
		}
		mod lstsq {
			include!("tests/lstsq.rs");
		}
	}
	mod lstsq_svd_c64 {
		type Real = f64;
		type Scalar = crate::c64;
		fn cx(re: Real, im: Real) -> Scalar {
			Scalar::new(re, im)
		}
		mod lstsq {
			include!("tests/lstsq.rs");
		}
	}
}

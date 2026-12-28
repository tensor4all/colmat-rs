use crate::assert;
use crate::internal_prelude::*;
use alloc::vec;
use alloc::vec::Vec;
use colmat_traits::ComplexConj;
use dyn_stack::MemBuffer;
pub use linalg::cholesky::ldlt::factor::LdltError;
pub use linalg::cholesky::llt::factor::LltError;
pub use linalg::evd::EvdError;
pub use linalg::gevd::{GevdError, SelfAdjointGevdError};
use linalg::svd::ComputeSvdVectors;
pub use linalg::svd::SvdError;
/// shape info of a linear system solver
pub trait ShapeCore {
	/// returns the number of rows of the matrix
	fn nrows(&self) -> usize;
	/// returns the number of columns of the matrix
	fn ncols(&self) -> usize;
}
/// linear system solver implementation
pub trait SolveCore<T: ComplexField>: ShapeCore {
	/// solves the equation `self × x = rhs`, implicitly conjugating `self` if
	/// needed, and stores the result in `rhs`
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	);
	/// solves the equation `self.transpose() × x = rhs`, implicitly conjugating
	/// `self` if needed, and stores the result in `rhs`
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	);
}
/// least squares linear system solver implementation
pub trait SolveLstsqCore<T: ComplexField>: ShapeCore {
	/// solves the equation `self × x = rhs` in the sense of least squares,
	/// implicitly conjugating `self` if needed, and stores the result in the
	/// top rows of `rhs`
	fn solve_lstsq_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	);
}
/// dense linear system solver
pub trait DenseSolveCore<T: ComplexField>: SolveCore<T> {
	/// returns an approximation of the matrix that was used to create the
	/// decomposition
	fn reconstruct(&self, par: Par<'_>) -> Mat<T>;
	/// returns an approximation of the inverse of the matrix that was used to
	/// create the decomposition
	fn inverse(&self, par: Par<'_>) -> Mat<T>;
}
impl<S: ?Sized + ShapeCore> ShapeCore for &S {
	#[inline]
	fn nrows(&self) -> usize {
		(**self).nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		(**self).ncols()
	}
}
impl<T: ComplexField, S: ?Sized + SolveCore<T>> SolveCore<T> for &S {
	#[inline]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		(**self).solve_in_place_with_conj(conj, rhs, par)
	}

	#[inline]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		(**self).solve_transpose_in_place_with_conj(conj, rhs, par)
	}
}
impl<T: ComplexField, S: ?Sized + SolveLstsqCore<T>> SolveLstsqCore<T> for &S {
	#[inline]
	fn solve_lstsq_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		(**self).solve_lstsq_in_place_with_conj(conj, rhs, par)
	}
}
impl<T: ComplexField, S: ?Sized + DenseSolveCore<T>> DenseSolveCore<T> for &S {
	#[inline]
	fn reconstruct(&self, par: Par<'_>) -> Mat<T> {
		(**self).reconstruct(par)
	}

	#[inline]
	fn inverse(&self, par: Par<'_>) -> Mat<T> {
		(**self).inverse(par)
	}
}
/// [`SolveCore`] extension trait
pub trait Solve<T: ComplexField>: SolveCore<T> {
	#[track_caller]
	#[inline]
	/// solves $A x = b$
	fn solve_in_place(
		&self,
		rhs: impl AsMatMut<T = T, Rows = usize>,
		par: Par<'_>,
	) {
		self.solve_in_place_with_conj(
			Conj::No,
			{ rhs }.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $\bar A x = b$
	fn solve_conjugate_in_place(
		&self,
		rhs: impl AsMatMut<T = T, Rows = usize>,
		par: Par<'_>,
	) {
		self.solve_in_place_with_conj(
			Conj::Yes,
			{ rhs }.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $A^\top x = b$
	fn solve_transpose_in_place(
		&self,
		rhs: impl AsMatMut<T = T, Rows = usize>,
		par: Par<'_>,
	) {
		self.solve_transpose_in_place_with_conj(
			Conj::No,
			{ rhs }.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $A^H x = b$
	fn solve_adjoint_in_place(
		&self,
		rhs: impl AsMatMut<T = T, Rows = usize>,
		par: Par<'_>,
	) {
		self.solve_transpose_in_place_with_conj(
			Conj::Yes,
			{ rhs }.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $x A = b$
	fn rsolve_in_place(
		&self,
		lhs: impl AsMatMut<T = T, Cols = usize>,
		par: Par<'_>,
	) {
		self.solve_transpose_in_place_with_conj(
			Conj::No,
			{ lhs }.as_mat_mut().as_dyn_rows_mut().transpose_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $x \bar A = b$
	fn rsolve_conjugate_in_place(
		&self,
		lhs: impl AsMatMut<T = T, Cols = usize>,
		par: Par<'_>,
	) {
		self.solve_transpose_in_place_with_conj(
			Conj::Yes,
			{ lhs }.as_mat_mut().as_dyn_rows_mut().transpose_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $x A^\top = b$
	fn rsolve_transpose_in_place(
		&self,
		lhs: impl AsMatMut<T = T, Cols = usize>,
		par: Par<'_>,
	) {
		self.solve_in_place_with_conj(
			Conj::No,
			{ lhs }.as_mat_mut().as_dyn_rows_mut().transpose_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $x A^H = b$
	fn rsolve_adjoint_in_place(
		&self,
		lhs: impl AsMatMut<T = T, Cols = usize>,
		par: Par<'_>,
	) {
		self.solve_in_place_with_conj(
			Conj::Yes,
			{ lhs }.as_mat_mut().as_dyn_rows_mut().transpose_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $A x = b$
	fn solve<Rhs: AsMatRef<T = T, Rows = usize>>(
		&self,
		rhs: Rhs,
		par: Par<'_>,
	) -> Rhs::Owned {
		let rhs = rhs.as_mat_ref();
		let mut out = Rhs::Owned::zeros(rhs.nrows(), rhs.ncols());
		out.as_mat_mut().copy_from(rhs);
		self.solve_in_place(&mut out, par);
		out
	}
	#[track_caller]
	#[inline]
	/// solves $\bar A x = b$
	fn solve_conjugate<Rhs: AsMatRef<T = T, Rows = usize>>(
		&self,
		rhs: Rhs,
		par: Par<'_>,
	) -> Rhs::Owned {
		let rhs = rhs.as_mat_ref();
		let mut out = Rhs::Owned::zeros(rhs.nrows(), rhs.ncols());
		out.as_mat_mut().copy_from(rhs);
		self.solve_conjugate_in_place(&mut out, par);
		out
	}
	#[track_caller]
	#[inline]
	/// solves $A^\top x = b$
	fn solve_transpose<Rhs: AsMatRef<T = T, Rows = usize>>(
		&self,
		rhs: Rhs,
		par: Par<'_>,
	) -> Rhs::Owned {
		let rhs = rhs.as_mat_ref();
		let mut out = Rhs::Owned::zeros(rhs.nrows(), rhs.ncols());
		out.as_mat_mut().copy_from(rhs);
		self.solve_transpose_in_place(&mut out, par);
		out
	}
	#[track_caller]
	#[inline]
	/// solves $A^H x = b$
	fn solve_adjoint<Rhs: AsMatRef<T = T, Rows = usize>>(
		&self,
		rhs: Rhs,
		par: Par<'_>,
	) -> Rhs::Owned {
		let rhs = rhs.as_mat_ref();
		let mut out = Rhs::Owned::zeros(rhs.nrows(), rhs.ncols());
		out.as_mat_mut().copy_from(rhs);
		self.solve_adjoint_in_place(&mut out, par);
		out
	}
	#[track_caller]
	#[inline]
	/// solves $x A = b$
	fn rsolve<Lhs: AsMatRef<T = T, Cols = usize>>(
		&self,
		lhs: Lhs,
		par: Par<'_>,
	) -> Lhs::Owned {
		let lhs = lhs.as_mat_ref();
		let mut out = Lhs::Owned::zeros(lhs.nrows(), lhs.ncols());
		out.as_mat_mut().copy_from(lhs);
		self.rsolve_in_place(&mut out, par);
		out
	}
	#[track_caller]
	#[inline]
	/// solves $x \bar A = b$
	fn rsolve_conjugate<Lhs: AsMatRef<T = T, Cols = usize>>(
		&self,
		lhs: Lhs,
		par: Par<'_>,
	) -> Lhs::Owned {
		let lhs = lhs.as_mat_ref();
		let mut out = Lhs::Owned::zeros(lhs.nrows(), lhs.ncols());
		out.as_mat_mut().copy_from(lhs);
		self.rsolve_conjugate_in_place(&mut out, par);
		out
	}
	#[track_caller]
	#[inline]
	/// solves $x A^\top = b$
	fn rsolve_transpose<Lhs: AsMatRef<T = T, Cols = usize>>(
		&self,
		lhs: Lhs,
		par: Par<'_>,
	) -> Lhs::Owned {
		let lhs = lhs.as_mat_ref();
		let mut out = Lhs::Owned::zeros(lhs.nrows(), lhs.ncols());
		out.as_mat_mut().copy_from(lhs);
		self.rsolve_transpose_in_place(&mut out, par);
		out
	}
	#[track_caller]
	#[inline]
	/// solves $x A^H = b$
	fn rsolve_adjoint<Lhs: AsMatRef<T = T, Cols = usize>>(
		&self,
		lhs: Lhs,
		par: Par<'_>,
	) -> Lhs::Owned {
		let lhs = lhs.as_mat_ref();
		let mut out = Lhs::Owned::zeros(lhs.nrows(), lhs.ncols());
		out.as_mat_mut().copy_from(lhs);
		self.rsolve_adjoint_in_place(&mut out, par);
		out
	}
}
impl<
	C: Conjugate,
	Inner: for<'short> Reborrow<'short, Target = mat::Ref<'short, C>>,
> mat::generic::Mat<Inner>
{
	/// assuming `self` is a lower triangular matrix, solves the equation `self
	/// * x = rhs`, and stores the result in `rhs`
	#[track_caller]
	pub fn solve_lower_triangular_in_place(
		&self,
		mut rhs: impl AsMatMut<T = C::Canonical, Rows = usize>,
		par: Par<'_>,
	) {
		linalg::triangular_solve::solve_lower_triangular_in_place(
			self.rb(),
			rhs.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}

	/// assuming `self` is an upper triangular matrix, solves the equation `self
	/// * x = rhs`, and stores the result in `rhs`
	#[track_caller]
	pub fn solve_upper_triangular_in_place(
		&self,
		mut rhs: impl AsMatMut<T = C::Canonical, Rows = usize>,
		par: Par<'_>,
	) {
		linalg::triangular_solve::solve_upper_triangular_in_place(
			self.rb(),
			rhs.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}

	/// assuming `self` is a unit lower triangular matrix, solves the equation
	/// `self * x = rhs`, and stores the result in `rhs`
	#[track_caller]
	pub fn solve_unit_lower_triangular_in_place(
		&self,
		mut rhs: impl AsMatMut<T = C::Canonical, Rows = usize>,
		par: Par<'_>,
	) {
		linalg::triangular_solve::solve_unit_lower_triangular_in_place(
			self.rb(),
			rhs.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}

	/// assuming `self` is a unit upper triangular matrix, solves the equation
	/// `self * x = rhs`, and stores the result in `rhs`
	#[track_caller]
	pub fn solve_unit_upper_triangular_in_place(
		&self,
		mut rhs: impl AsMatMut<T = C::Canonical, Rows = usize>,
		par: Par<'_>,
	) {
		linalg::triangular_solve::solve_unit_upper_triangular_in_place(
			self.rb(),
			rhs.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}

	#[track_caller]
	/// returns the $LU$ decomposition of `self` with partial (row) pivoting
	pub fn partial_piv_lu(&self, par: Par<'_>) -> PartialPivLu<C::Canonical> {
		PartialPivLu::new(self.rb(), par)
	}

	#[track_caller]
	/// returns the $LU$ decomposition of `self` with full pivoting
	pub fn full_piv_lu(&self, par: Par<'_>) -> FullPivLu<C::Canonical> {
		FullPivLu::new(self.rb(), par)
	}

	#[track_caller]
	/// returns the $QR$ decomposition of `self`
	pub fn qr(&self, par: Par<'_>) -> Qr<C::Canonical> {
		Qr::new(self.rb(), par)
	}

	#[track_caller]
	/// returns the $QR$ decomposition of `self` with column pivoting
	pub fn col_piv_qr(&self, par: Par<'_>) -> ColPivQr<C::Canonical> {
		ColPivQr::new(self.rb(), par)
	}

	#[track_caller]
	/// returns the svd of `self`
	///
	/// singular values are nonnegative and sorted in nonincreasing order
	pub fn svd(&self, par: Par<'_>) -> Result<Svd<C::Canonical>, SvdError> {
		Svd::new(self.rb(), par)
	}

	#[track_caller]
	/// returns the thin svd of `self`
	///
	/// singular values are nonnegative and sorted in nonincreasing order
	pub fn thin_svd(
		&self,
		par: Par<'_>,
	) -> Result<Svd<C::Canonical>, SvdError> {
		Svd::new_thin(self.rb(), par)
	}

	#[track_caller]
	/// returns the $L L^\top$ decomposition of `self`
	pub fn llt(
		&self,
		side: Side,
		par: Par<'_>,
	) -> Result<Llt<C::Canonical>, LltError> {
		Llt::new(self.rb(), side, par)
	}

	#[track_caller]
	/// returns the $L D L^\top$ decomposition of `self`
	pub fn ldlt(
		&self,
		side: Side,
		par: Par<'_>,
	) -> Result<Ldlt<C::Canonical>, LdltError> {
		Ldlt::new(self.rb(), side, par)
	}

	#[track_caller]
	/// returns the $LBL^\top$ decomposition of `self`
	pub fn lblt(&self, side: Side, par: Par<'_>) -> Lblt<C::Canonical> {
		Lblt::new(self.rb(), side, par)
	}

	#[track_caller]
	/// returns the eigendecomposition of `self`, assuming it is self-adjoint
	///
	/// eigenvalues sorted in nondecreasing order
	pub fn self_adjoint_eigen(
		&self,
		side: Side,
		par: Par<'_>,
	) -> Result<SelfAdjointEigen<C::Canonical>, EvdError> {
		SelfAdjointEigen::new(self.rb(), side, par)
	}

	#[track_caller]
	/// returns the generalized eigendecomposition of `(self, b)`, assuming
	/// `self` is self-adjoint and `b` is self-adjoint positive definite
	///
	/// only the lower triangles of `self` and `b` are read, and the columns of
	/// $U$ satisfy $U^H B U = I$
	///
	/// eigenvalues sorted in nondecreasing order. `NonPositiveDefinite` is
	/// returned if `b` is not positive definite. The reduced matrix is a
	/// congruence of `self`, so a wildly scaled `b` can overflow even for a
	/// well posed pair
	pub fn self_adjoint_generalized_eigen(
		&self,
		b: impl AsMatRef<T = C::Canonical>,
		mut par: Par<'_>,
	) -> Result<SelfAdjointGeneralizedEigen<C::Canonical>, SelfAdjointGevdError>
	{
		let (l, c) = self_adjoint_gevd_reduce(
			self.rb(),
			b.as_mat_ref().as_dyn(),
			par.reborrow(),
		)?;
		let eigen = c
			.self_adjoint_eigen(Side::Lower, par.reborrow())
			.map_err(|_| SelfAdjointGevdError::NoConvergence)?;
		let values = eigen.S.column_vector().iter().map(|x| x.real()).collect();
		let mut U = eigen.U;
		l.L().adjoint().solve_upper_triangular_in_place(&mut U, par);
		Ok(SelfAdjointGeneralizedEigen { U, values })
	}

	#[track_caller]
	/// returns the eigenvalues of `(self, b)`, assuming `self` is self-adjoint
	/// and `b` is self-adjoint positive definite
	///
	/// only the lower triangles of `self` and `b` are read
	///
	/// eigenvalues sorted in nondecreasing order. `NonPositiveDefinite` is
	/// returned if `b` is not positive definite, and the same overflow caveat
	/// as [`Self::self_adjoint_generalized_eigen`] applies
	pub fn self_adjoint_generalized_eigenvalues(
		&self,
		b: impl AsMatRef<T = C::Canonical>,
		mut par: Par<'_>,
	) -> Result<Vec<Real<C>>, SelfAdjointGevdError> {
		let (_, c) = self_adjoint_gevd_reduce(
			self.rb(),
			b.as_mat_ref().as_dyn(),
			par.reborrow(),
		)?;
		c.self_adjoint_eigenvalues(Side::Lower, par)
			.map_err(|_| SelfAdjointGevdError::NoConvergence)
	}

	#[track_caller]
	/// returns the eigenvalues of `self`, assuming it is self-adjoint
	///
	/// eigenvalues sorted in nondecreasing order
	pub fn self_adjoint_eigenvalues(
		&self,
		side: Side,
		par: Par<'_>,
	) -> Result<Vec<Real<C>>, EvdError> {
		#[track_caller]
		pub fn imp<T: ComplexField>(
			mut A: MatRef<'_, T>,
			side: Side,
			mut par: Par<'_>,
		) -> Result<Vec<T::Real>, EvdError> {
			assert!(A.nrows() == A.ncols());
			if side == Side::Upper {
				A = A.transpose();
			}
			let par_shape = par.shape();
			let n = A.nrows();
			let mut s = Diag::<T>::zeros(n);
			linalg::evd::self_adjoint_evd(
				A,
				s.as_mut(),
				None,
				par.reborrow(),
				MemStack::new(&mut MemBuffer::new(
					linalg::evd::self_adjoint_evd_scratch::<T>(
						n,
						linalg::evd::ComputeEigenvectors::No,
						par_shape,
						default(),
					),
				)),
				default(),
			)?;
			Ok(s.column_vector().iter().map(|x| x.real()).collect())
		}
		imp(self.rb().canonical(), side, par)
	}

	#[track_caller]
	/// returns the singular values of `self`
	///
	/// singular values are nonnegative and sorted in nonincreasing order
	///
	/// # Choosing the width
	/// An explicitly requested [`Par::Team`] can be slower than [`Par::Seq`] for a small
	/// values-only SVD: the call pays for its dispatch, and there is little work to pay it back
	/// with. [tensor4all/colmat-rs#364](https://github.com/tensor4all/colmat-rs/issues/364)
	/// reports, on a shared Zen 5 workstation with team creation outside the timer, medians of 25
	/// warmed calls in ms:
	///
	/// | input | `Par::Seq` | `Team(4)` | `Team(8)` |
	/// | --- | --- | --- | --- |
	/// | f64 `96 x 96` | 0.213 | 0.231 | 0.239 |
	/// | c64 `64 x 64` | 0.130 | 0.138 | 0.141 |
	///
	/// This is a data point, not a guarantee: the magnitude moves with the host, the build and the
	/// run, and the issue's independently built crate reproduced the direction at a larger
	/// magnitude. Size the width from your own measurement of your own input rather than from the
	/// shape alone. The team-width policy is
	/// [tensor4all/colmat-rs#280](https://github.com/tensor4all/colmat-rs/issues/280); the larger f64
	/// sizes are covered by
	/// [tensor4all/colmat-rs#259](https://github.com/tensor4all/colmat-rs/issues/259) and
	/// [tensor4all/colmat-rs#83](https://github.com/tensor4all/colmat-rs/issues/83).
	pub fn singular_values(
		&self,
		par: Par<'_>,
	) -> Result<Vec<Real<C>>, SvdError> {
		pub fn imp<T: ComplexField>(
			A: MatRef<'_, T>,
			mut par: Par<'_>,
		) -> Result<Vec<T::Real>, SvdError> {
			let par_shape = par.shape();
			let m = A.nrows();
			let n = A.ncols();
			let mut s = Diag::<T>::zeros(Ord::min(m, n));
			linalg::svd::svd(
				A,
				s.as_mut(),
				None,
				None,
				par.reborrow(),
				MemStack::new(&mut MemBuffer::new(
					linalg::svd::svd_scratch::<T>(
						m,
						n,
						linalg::svd::ComputeSvdVectors::No,
						linalg::svd::ComputeSvdVectors::No,
						par_shape,
						default(),
					),
				)),
				default(),
			)?;
			Ok(s.column_vector().iter().map(|x| x.real()).collect())
		}
		imp(self.rb().canonical(), par)
	}
}
/// minimum `n` for the in-place reduction on one thread
const GEVD_IN_PLACE_MIN_N_1T: usize = 384;
/// minimum `n` for the in-place reduction on two to four threads
const GEVD_IN_PLACE_MIN_N_2_TO_4T: usize = 512;
/// minimum `n` for the in-place reduction on more than four threads
const GEVD_IN_PLACE_MIN_N_5T_AND_UP: usize = 1024;

/// `n` threshold for the in-place self-adjoint reduction on `nthreads`
///
/// Chosen by the maintainer in tensor4all/colmat-rs#464 from
/// tensor4all/colmat-benchmark#396, #400 and #410 (EVO-X2, width 64, new over
/// old whole solve; two runs per cell for n = 384 to 768, one per type for
/// n = 256, 1024 and 2048):
///
/// | n | 1T | 4T | 8T |
/// |---:|---:|---:|---:|
/// | 256 | 0.96 to 1.01 | 1.10 to 1.13 | 1.15 to 1.16 |
/// | 384 | **0.93 to 0.97** | 1.05 to 1.07 | 1.11 to 1.12 |
/// | 512 | 0.89 to 0.91 | **0.96 to 0.98** | 0.97 to 1.03 |
/// | 768 | 0.91 to 0.92 | 0.95 to 0.99 | 0.98 to 1.02 |
/// | 1024 | 0.89 to 0.90 | 0.91 to 0.93 | **0.92 to 0.95** |
///
/// One thread takes the new path from n = 384, two to four from n = 512, and
/// more than four from n = 1024. Two and sixteen threads were not measured.
fn self_adjoint_gevd_in_place_threshold(nthreads: usize) -> usize {
	match nthreads {
		1 => GEVD_IN_PLACE_MIN_N_1T,
		2..=4 => GEVD_IN_PLACE_MIN_N_2_TO_4T,
		_ => GEVD_IN_PLACE_MIN_N_5T_AND_UP,
	}
}

fn self_adjoint_gevd_uses_in_place(n: usize, nthreads: usize) -> bool {
	n >= self_adjoint_gevd_in_place_threshold(nthreads)
}

#[allow(clippy::type_complexity)] // faer signature shape, kept explicit to match upstream
/// factors $B = L L^H$ and returns $(L, L^{-1} A L^{-H})$
#[track_caller]
fn self_adjoint_gevd_reduce<C: Conjugate>(
	a: MatRef<'_, C>,
	b: MatRef<'_, C::Canonical>,
	mut par: Par<'_>,
) -> Result<(Llt<C::Canonical>, Mat<C::Canonical>), SelfAdjointGevdError> {
	let n = a.nrows();
	assert!(a.ncols() == n && b.nrows() == n && b.ncols() == n);
	let l = Llt::new(b, Side::Lower, par.reborrow())
		.map_err(|_| SelfAdjointGevdError::NonPositiveDefinite)?;
	let mut c = Mat::zeros(n, n);
	c.copy_from_triangular_lower(a);
	if self_adjoint_gevd_uses_in_place(n, par.degree()) {
		let mut mem = MemBuffer::new(
			linalg::gevd::self_adjoint_to_standard_in_place_scratch::<
				C::Canonical,
			>(n, par.shape()),
		);
		linalg::gevd::self_adjoint_to_standard_in_place(
			c.as_mut(),
			l.L(),
			par,
			MemStack::new(&mut mem),
		);
	} else {
		for j in 0..n {
			for i in 0..j {
				c[(i, j)] = c[(j, i)].conj();
			}
		}
		l.L()
			.solve_lower_triangular_in_place(&mut c, par.reborrow());
		// the right solve becomes a left solve on the transposed matrix, and the
		// conjugation is what turns the stored transpose back into $C$
		l.L()
			.conjugate()
			.solve_lower_triangular_in_place(c.as_mut().transpose_mut(), par);
	}
	Ok((l, c))
}

#[cfg(test)]
mod gevd_reduce_tests {
	use super::self_adjoint_gevd_uses_in_place;

	#[test]
	fn in_place_reduction_boundaries_by_thread_count() {
		assert!(!self_adjoint_gevd_uses_in_place(383, 1));
		assert!(self_adjoint_gevd_uses_in_place(384, 1));
		for nthreads in [2, 3, 4] {
			assert!(!self_adjoint_gevd_uses_in_place(511, nthreads));
			assert!(self_adjoint_gevd_uses_in_place(512, nthreads));
		}
		for nthreads in [5, 8, 16, 64] {
			assert!(!self_adjoint_gevd_uses_in_place(1023, nthreads));
			assert!(self_adjoint_gevd_uses_in_place(1024, nthreads));
		}
		// the class boundaries at a fixed n
		assert!(self_adjoint_gevd_uses_in_place(384, 1));
		assert!(!self_adjoint_gevd_uses_in_place(384, 2));
		assert!(self_adjoint_gevd_uses_in_place(512, 4));
		assert!(!self_adjoint_gevd_uses_in_place(512, 5));
		assert!(self_adjoint_gevd_uses_in_place(1023, 4));
		assert!(!self_adjoint_gevd_uses_in_place(1023, 5));
		assert!(self_adjoint_gevd_uses_in_place(1024, 5));
	}
}
impl<C: Conjugate> MatRef<'_, C> {
	#[track_caller]
	fn eigen_imp(&self, par: Par<'_>) -> Result<Eigen<Real<C>>, EvdError> {
		if const { C::Canonical::IS_REAL } {
			Eigen::new_from_real(unsafe { crate::hacks::coerce(*self) }, par)
		} else if const { C::IS_CANONICAL } {
			Eigen::new(
				unsafe {
					crate::hacks::coerce::<_, MatRef<'_, Complex<Real<C>>>>(
						*self,
					)
				},
				par,
			)
		} else {
			Eigen::new(
				unsafe {
					crate::hacks::coerce::<_, MatRef<'_, ComplexConj<Real<C>>>>(
						*self,
					)
				},
				par,
			)
		}
	}

	#[track_caller]
	fn gen_eigen_imp(
		&self,
		B: MatRef<'_, C>,
		par: Par<'_>,
	) -> Result<GeneralizedEigen<Real<C>>, GevdError> {
		if const { C::Canonical::IS_REAL } {
			GeneralizedEigen::new_from_real(
				unsafe { crate::hacks::coerce(*self) },
				unsafe { crate::hacks::coerce(B) },
				par,
			)
		} else if const { C::IS_CANONICAL } {
			GeneralizedEigen::new(
				unsafe {
					crate::hacks::coerce::<_, MatRef<'_, Complex<Real<C>>>>(
						*self,
					)
				},
				unsafe {
					crate::hacks::coerce::<_, MatRef<'_, Complex<Real<C>>>>(B)
				},
				par,
			)
		} else {
			GeneralizedEigen::new(
				unsafe {
					crate::hacks::coerce::<_, MatRef<'_, ComplexConj<Real<C>>>>(
						*self,
					)
				},
				unsafe {
					crate::hacks::coerce::<_, MatRef<'_, ComplexConj<Real<C>>>>(
						B,
					)
				},
				par,
			)
		}
	}

	#[track_caller]
	fn eigenvalues_imp(
		&self,
		mut par: Par<'_>,
	) -> Result<Vec<Complex<Real<C>>>, EvdError> {
		let par_shape = par.shape();
		if const { C::Canonical::IS_REAL } {
			let A = unsafe {
				crate::hacks::coerce::<_, MatRef<'_, Real<C>>>(*self)
			};
			assert!(A.nrows() == A.ncols());
			let n = A.nrows();
			let mut s_re = Diag::<Real<C>>::zeros(n);
			let mut s_im = Diag::<Real<C>>::zeros(n);
			linalg::evd::evd_real(
				A,
				s_re.as_mut(),
				s_im.as_mut(),
				None,
				None,
				par.reborrow(),
				MemStack::new(&mut MemBuffer::new(linalg::evd::evd_scratch::<
					Real<C>,
				>(
					n,
					linalg::evd::ComputeEigenvectors::No,
					linalg::evd::ComputeEigenvectors::No,
					par_shape,
					default(),
				))),
				default(),
			)?;
			Ok(s_re
				.column_vector()
				.iter()
				.zip(s_im.column_vector().iter())
				.map(|(re, im)| Complex::new(re.clone(), im.clone()))
				.collect())
		} else {
			let A = unsafe {
				crate::hacks::coerce::<_, MatRef<'_, Complex<Real<C>>>>(
					self.canonical(),
				)
			};
			assert!(A.nrows() == A.ncols());
			let n = A.nrows();
			let mut s = Diag::<Complex<Real<C>>>::zeros(n);
			linalg::evd::evd_cplx(
				A,
				s.as_mut(),
				None,
				None,
				par.reborrow(),
				MemStack::new(&mut MemBuffer::new(linalg::evd::evd_scratch::<
					Complex<Real<C>>,
				>(
					n,
					linalg::evd::ComputeEigenvectors::No,
					linalg::evd::ComputeEigenvectors::No,
					par_shape,
					default(),
				))),
				default(),
			)?;
			if const { C::IS_CANONICAL } {
				Ok(s.column_vector().iter().cloned().collect())
			} else {
				Ok(s.column_vector().iter().map(conj).collect())
			}
		}
	}
}
impl<
	T: Conjugate,
	Inner: for<'short> Reborrow<'short, Target = mat::Ref<'short, T>>,
> mat::generic::Mat<Inner>
{
	/// returns the generalized_eigendecomposition of `(self, B)`
	#[track_caller]
	pub fn generalized_eigen(
		&self,
		B: impl AsMatRef<T = T, Rows = usize, Cols = usize>,
		par: Par<'_>,
	) -> Result<GeneralizedEigen<Real<T>>, GevdError> {
		self.rb().gen_eigen_imp(B.as_mat_ref(), par)
	}

	/// returns the eigendecomposition of `self`
	#[track_caller]
	pub fn eigen(&self, par: Par<'_>) -> Result<Eigen<Real<T>>, EvdError> {
		self.rb().eigen_imp(par)
	}

	/// returns the eigenvalues of `self`
	#[track_caller]
	pub fn eigenvalues(
		&self,
		par: Par<'_>,
	) -> Result<Vec<Complex<Real<T>>>, EvdError> {
		self.rb().eigenvalues_imp(par)
	}
}
/// [`SolveLstsqCore`] extension trait
pub trait SolveLstsq<T: ComplexField>: SolveLstsqCore<T> {
	#[track_caller]
	#[inline]
	/// solves $A x = b$ in the sense of least squares.
	fn solve_lstsq_in_place(
		&self,
		rhs: impl AsMatMut<T = T, Rows = usize>,
		par: Par<'_>,
	) {
		self.solve_lstsq_in_place_with_conj(
			Conj::No,
			{ rhs }.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $\bar A x = b$ in the sense of least squares.
	fn solve_conjugate_lstsq_in_place(
		&self,
		rhs: impl AsMatMut<T = T, Rows = usize>,
		par: Par<'_>,
	) {
		self.solve_lstsq_in_place_with_conj(
			Conj::Yes,
			{ rhs }.as_mat_mut().as_dyn_cols_mut(),
			par,
		);
	}
	#[track_caller]
	#[inline]
	/// solves $A x = b$ in the sense of least squares.
	fn solve_lstsq<Rhs: AsMatRef<T = T, Rows = usize>>(
		&self,
		rhs: Rhs,
		par: Par<'_>,
	) -> Rhs::Owned {
		let rhs = rhs.as_mat_ref();
		let mut out = Rhs::Owned::zeros(rhs.nrows(), rhs.ncols());
		out.as_mat_mut().copy_from(rhs);
		self.solve_lstsq_in_place(&mut out, par);
		out.truncate(self.ncols(), rhs.ncols());
		out
	}
	#[track_caller]
	#[inline]
	/// solves $\bar A x = b$ in the sense of least squares.
	fn solve_conjugate_lstsq<Rhs: AsMatRef<T = T, Rows = usize>>(
		&self,
		rhs: Rhs,
		par: Par<'_>,
	) -> Rhs::Owned {
		let rhs = rhs.as_mat_ref();
		let mut out = Rhs::Owned::zeros(rhs.nrows(), rhs.ncols());
		out.as_mat_mut().copy_from(rhs);
		self.solve_conjugate_lstsq_in_place(&mut out, par);
		out.truncate(self.ncols(), rhs.ncols());
		out
	}
}
/// [`DenseSolveCore`] extension trait
pub trait DenseSolve<T: ComplexField>: DenseSolveCore<T> {}
impl<T: ComplexField, S: ?Sized + SolveCore<T>> Solve<T> for S {}
impl<T: ComplexField, S: ?Sized + SolveLstsqCore<T>> SolveLstsq<T> for S {}
impl<T: ComplexField, S: ?Sized + DenseSolveCore<T>> DenseSolve<T> for S {}
/// $L L^\top$ decomposition
#[derive(Clone, Debug)]
pub struct Llt<T> {
	L: Mat<T>,
}
/// $L D L^\top$ decomposition
#[derive(Clone, Debug)]
pub struct Ldlt<T> {
	L: Mat<T>,
	D: Diag<T>,
}
/// $LBL^\top$ decomposition
#[derive(Clone, Debug)]
pub struct Lblt<T> {
	L: Mat<T>,
	B_diag: Diag<T>,
	B_subdiag: Diag<T>,
	P: Perm<usize>,
}
/// $LU$ decomposition with partial (row) pivoting
#[derive(Clone, Debug)]
pub struct PartialPivLu<T> {
	/// both factors in one allocation (tensor4all/colmat-rs#191): the packed `m x n` block and
	/// the `size x size` block, in the order [`Self::packed_at`] gives, each at the column stride
	/// its own allocation would have, so nothing about `L`, `U` or the factorization changes
	///
	/// [`Self::factor_into`] keeps it and reallocates it only when a later matrix needs more
	/// elements, which is what makes the pages it has already touched stay resident
	factors: Mat<T>,
	m: usize,
	n: usize,
	/// the row pivoting permutation, forward and inverse: `Vec`s rather than a `Perm` because
	/// `lu_in_place` writes them through `&mut [usize]` and a factorization into a reused buffer
	/// must not allocate them again; [`Self::P`] builds the `PermRef` from them
	perm_fwd: Vec<usize>,
	perm_bwd: Vec<usize>,
}
/// $LU$ decomposition with full pivoting
#[derive(Clone, Debug)]
pub struct FullPivLu<T> {
	L: Mat<T>,
	U: Mat<T>,
	P: Perm<usize>,
	Q: Perm<usize>,
}
/// $QR$ decomposition
#[derive(Clone, Debug)]
pub struct Qr<T> {
	Q_basis: Mat<T>,
	Q_coeff: Mat<T>,
	R: Mat<T>,
}
/// $QR$ decomposition with column pivoting
#[derive(Clone, Debug)]
pub struct ColPivQr<T> {
	Q_basis: Mat<T>,
	Q_coeff: Mat<T>,
	R: Mat<T>,
	P: Perm<usize>,
}
/// svd decomposition (either full or thin)
#[derive(Clone, Debug)]
pub struct Svd<T> {
	U: Mat<T>,
	V: Mat<T>,
	S: Diag<T>,
}
/// self-adjoint eigendecomposition
#[derive(Clone, Debug)]
pub struct SelfAdjointEigen<T> {
	U: Mat<T>,
	S: Diag<T>,
}
/// self-adjoint definite generalized eigendecomposition
#[derive(Clone, Debug)]
pub struct SelfAdjointGeneralizedEigen<T: ComplexField> {
	U: Mat<T>,
	values: Vec<T::Real>,
}
impl<T: ComplexField> SelfAdjointGeneralizedEigen<T> {
	/// returns the factor $U$, whose columns satisfy $U^H B U = I$
	pub fn U(&self) -> MatRef<'_, T> {
		self.U.as_ref()
	}

	/// returns the eigenvalues, sorted in nondecreasing order
	pub fn values(&self) -> &[T::Real] {
		&self.values
	}
}
/// eigendecomposition
#[derive(Clone, Debug)]
pub struct Eigen<T> {
	U: Mat<Complex<T>>,
	S: Diag<Complex<T>>,
}
/// eigendecomposition
#[derive(Clone, Debug)]
pub struct GeneralizedEigen<T> {
	U: Mat<Complex<T>>,
	S_a: Diag<Complex<T>>,
	S_b: Diag<Complex<T>>,
}
impl<T: ComplexField> Llt<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(dim: usize, par: ParShape) -> StackReq {
		linalg::cholesky::llt::factor::cholesky_in_place_scratch::<T>(
			dim,
			par,
			default(),
		)
	}

	/// returns the $L L^\top$ decomposition of $A$
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
	) -> Result<Self, LltError> {
		assert!(all(A.nrows() == A.ncols()));
		let mut mem = MemBuffer::new(Self::new_scratch(A.nrows(), par.shape()));
		Self::new_with_scratch(A, side, par, MemStack::new(&mut mem))
	}

	/// returns the $L L^\top$ decomposition of $A$, using `stack` for temporary
	/// workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, LltError> {
		assert!(all(A.nrows() == A.ncols()));
		let n = A.nrows();
		assert!(stack.can_hold(Self::new_scratch(n, par.shape())));
		let mut L = Mat::zeros(n, n);
		match side {
			Side::Lower => L.copy_from_triangular_lower(A),
			Side::Upper => L.copy_from_triangular_lower(A.adjoint()),
		}
		Self::new_imp(L, par, stack)
	}

	#[track_caller]
	fn new_imp(
		mut L: Mat<T>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, LltError> {
		linalg::cholesky::llt::factor::cholesky_in_place(
			L.as_mut(),
			Default::default(),
			par,
			stack,
			default(),
		)?;
		z!(&mut L)
			.for_each_triangular_upper(linalg::zip::Diag::Skip, |uz!(x)| {
				*x = zero()
			});
		Ok(Self { L })
	}

	/// returns the $L$ factor
	pub fn L(&self) -> MatRef<'_, T> {
		self.L.as_ref()
	}
}
impl<T: ComplexField> Ldlt<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(dim: usize, par: ParShape) -> StackReq {
		linalg::cholesky::ldlt::factor::cholesky_in_place_scratch::<T>(
			dim,
			par,
			default(),
		)
	}

	/// returns the $L D L^\top$ decomposition of $A$
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
	) -> Result<Self, LdltError> {
		assert!(all(A.nrows() == A.ncols()));
		let mut mem = MemBuffer::new(Self::new_scratch(A.nrows(), par.shape()));
		Self::new_with_scratch(A, side, par, MemStack::new(&mut mem))
	}

	/// returns the $L D L^\top$ decomposition of $A$, using `stack` for
	/// temporary workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, LdltError> {
		assert!(all(A.nrows() == A.ncols()));
		let n = A.nrows();
		assert!(stack.can_hold(Self::new_scratch(n, par.shape())));
		let mut L = Mat::zeros(n, n);
		match side {
			Side::Lower => L.copy_from_triangular_lower(A),
			Side::Upper => L.copy_from_triangular_lower(A.adjoint()),
		}
		Self::new_imp(L, par, stack)
	}

	#[track_caller]
	fn new_imp(
		mut L: Mat<T>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, LdltError> {
		let n = L.nrows();
		let mut D = Diag::zeros(n);
		linalg::cholesky::ldlt::factor::cholesky_in_place(
			L.as_mut(),
			Default::default(),
			par,
			stack,
			default(),
		)?;
		D.copy_from(L.diagonal());
		L.diagonal_mut().fill(one());
		z!(&mut L)
			.for_each_triangular_upper(linalg::zip::Diag::Skip, |uz!(x)| {
				*x = zero()
			});
		Ok(Self { L, D })
	}

	/// returns the $L$ factor
	pub fn L(&self) -> MatRef<'_, T> {
		self.L.as_ref()
	}

	/// returns the $D$ factor
	pub fn D(&self) -> DiagRef<'_, T> {
		self.D.as_ref()
	}
}
impl<T: ComplexField> Lblt<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(dim: usize, par: ParShape) -> StackReq {
		linalg::cholesky::lblt::factor::cholesky_in_place_scratch::<usize, T>(
			dim,
			par,
			default(),
		)
	}

	/// returns the $LBL^\top$ decomposition of $A$
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
	) -> Self {
		assert!(all(A.nrows() == A.ncols()));
		let mut mem = MemBuffer::new(Self::new_scratch(A.nrows(), par.shape()));
		Self::new_with_scratch(A, side, par, MemStack::new(&mut mem))
	}

	/// returns the $LBL^\top$ decomposition of $A$, using `stack` for temporary
	/// workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		assert!(all(A.nrows() == A.ncols()));
		let n = A.nrows();
		assert!(stack.can_hold(Self::new_scratch(n, par.shape())));
		let mut L = Mat::zeros(n, n);
		match side {
			Side::Lower => L.copy_from_triangular_lower(A),
			Side::Upper => L.copy_from_triangular_lower(A.adjoint()),
		}
		Self::new_imp(L, par, stack)
	}

	#[track_caller]
	fn new_imp(mut L: Mat<T>, par: Par<'_>, stack: &mut MemStack) -> Self {
		let n = L.nrows();
		let mut diag = Diag::zeros(n);
		let mut subdiag = Diag::zeros(n);
		let mut perm_fwd = vec![0usize; n];
		let mut perm_bwd = vec![0usize; n];
		linalg::cholesky::lblt::factor::cholesky_in_place(
			L.as_mut(),
			subdiag.as_mut(),
			&mut perm_fwd,
			&mut perm_bwd,
			par,
			stack,
			default(),
		);
		diag.copy_from(L.diagonal());
		L.diagonal_mut().fill(one());
		z!(&mut L)
			.for_each_triangular_upper(linalg::zip::Diag::Skip, |uz!(x)| {
				*x = zero()
			});
		Self {
			L,
			B_diag: diag,
			B_subdiag: subdiag,
			P: unsafe {
				Perm::new_unchecked(
					perm_fwd.into_boxed_slice(),
					perm_bwd.into_boxed_slice(),
				)
			},
		}
	}

	/// returns the $L$ factor
	pub fn L(&self) -> MatRef<'_, T> {
		self.L.as_ref()
	}

	/// returns the diagonal of the $B$ factor
	pub fn B_diag(&self) -> DiagRef<'_, T> {
		self.B_diag.as_ref()
	}

	/// returns the subdiagonal of the $B$ factor
	pub fn B_subdiag(&self) -> DiagRef<'_, T> {
		self.B_subdiag.as_ref()
	}

	/// returns the pivoting permutation $P$
	pub fn P(&self) -> PermRef<'_, usize> {
		self.P.as_ref()
	}
}
fn split_LU<T: ComplexField>(LU: Mat<T>) -> (Mat<T>, Mat<T>) {
	let (m, n) = LU.shape();
	let size = Ord::min(m, n);
	let (L, U) = if m >= n {
		let mut L = LU;
		let mut U = Mat::zeros(size, size);
		U.copy_from_triangular_upper(L.get(..size, ..size));
		z!(&mut L)
			.for_each_triangular_upper(linalg::zip::Diag::Skip, |uz!(x)| {
				*x = zero()
			});
		L.diagonal_mut().fill(one());
		(L, U)
	} else {
		let mut U = LU;
		let mut L = Mat::zeros(size, size);
		L.copy_from_strict_triangular_lower(U.get(..size, ..size));
		z!(&mut U)
			.for_each_triangular_lower(linalg::zip::Diag::Skip, |uz!(x)| {
				*x = zero()
			});
		L.diagonal_mut().fill(one());
		(L, U)
	};
	(L, U)
}
impl<T> PartialPivLu<T> {
	/// an empty factorization: it owns no factor storage and reports `0` rows and columns, so the
	/// first [`factor_into`](Self::factor_into) allocates it
	///
	/// This is the way to hold a factor buffer before there is a matrix to factor, e.g. a
	/// per-thread working buffer that the first call fills and every later call reuses.
	#[inline]
	pub fn empty() -> Self {
		Self {
			factors: Mat::new(),
			m: 0,
			n: 0,
			perm_fwd: Vec::new(),
			perm_bwd: Vec::new(),
		}
	}
}
impl<T: ComplexField> PartialPivLu<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`] and [`Self::factor_into_with_scratch`]
	pub fn new_scratch(nrows: usize, ncols: usize, par: ParShape) -> StackReq {
		linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<usize, T>(
			nrows,
			ncols,
			par,
			default(),
		)
	}

	/// returns the layout of the workspace required by
	/// [`Self::factor_into_with_scratch`]
	#[inline]
	pub fn factor_into_scratch(
		nrows: usize,
		ncols: usize,
		par: ParShape,
	) -> StackReq {
		Self::new_scratch(nrows, ncols, par)
	}

	/// returns the $LU$ decomposition of $A$ with partial pivoting
	///
	/// The convenience wrapper: it owns a fresh factor buffer.
	/// [`Self::factor_into`] is the same factorization into a buffer that
	/// already exists.
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> Self {
		let mut factors = Self::empty();
		factors.factor_into(A, par);
		factors
	}

	/// returns the $LU$ decomposition of $A$ with partial pivoting, using
	/// `stack` for temporary workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		let mut factors = Self::empty();
		factors.factor_into_with_scratch(A, par, stack);
		factors
	}

	/// returns the $LU$ decomposition of $A$ with partial pivoting, reusing
	/// this factorization's factor buffer and permutation arrays
	///
	/// # Reuse
	/// The factor buffer is kept, at the same address, when this factorization
	/// already holds enough elements for an `A` of this shape:
	///
	/// ```text
	/// len = col_stride(m) * n + col_stride(size) * size,  size = min(m, n)
	/// ```
	///
	/// where `col_stride` is the column stride an owned matrix with that many
	/// rows has (rounded up to the element alignment). A matrix that needs more
	/// reallocates the buffer once; one that needs no more keeps the pages the
	/// last call touched, and not paying their first touch again is the point
	/// (`docs/worklogs/2026-11-18-lu-factor-buffer.md`). The two permutation
	/// arrays are `Vec`s and keep their storage while `A` has no more rows than
	/// the largest row count factored so far, so a fixed shape allocates
	/// nothing for them either.
	///
	/// The result is bit for bit [`Self::new`]'s for the same `A` and the same
	/// `par`: the copy, the factorization and the split write every element
	/// `L`, `U` and `P` can reach, padding rows included, on every call, so
	/// nothing of the previous factorization survives. A different `A` of the
	/// previous shape, factored into the same buffer, is the same as factoring
	/// it into a fresh one.
	///
	/// The transposition scratch (`min(m, n) * size_of::<usize>()` bytes) is
	/// still allocated per call; a caller that must reuse that workspace too
	/// can call [`Self::factor_into_with_scratch`] (or
	/// [`lu_in_place`](crate::linalg::lu::partial_pivoting::factor::lu_in_place)).
	///
	/// A conjugated `A` (`C` not canonical) is materialised first, as in
	/// [`Self::new`], so that call allocates that copy.
	///
	/// # Panics
	/// If the factorization panics, `self` is left as [`Self::empty`]: no view
	/// into half-written factors or a half-written permutation is produced, and
	/// the buffer is kept for a retry.
	#[track_caller]
	pub fn factor_into<C: Conjugate<Canonical = T>>(
		&mut self,
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> &mut Self {
		let mut mem = MemBuffer::new(Self::factor_into_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		));
		self.factor_into_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// like [`Self::factor_into`], but uses caller-provided `stack` for
	/// temporary workspace
	#[track_caller]
	pub fn factor_into_with_scratch<C: Conjugate<Canonical = T>>(
		&mut self,
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> &mut Self {
		assert!(stack.can_hold(Self::factor_into_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		)));
		// the copy and the split run on `par` (#191): at 1024 on 8 threads they were longer than
		// the factorization while they ran on the caller
		let owned;
		let A = if const { C::IS_CANONICAL } {
			A.canonical()
		} else {
			owned = A.to_owned();
			owned.as_ref()
		};
		Self::factor_imp(self, A, par, stack);
		self
	}

	/// a `rows x cols` block of the factor buffer, `at` elements in, with column stride `ld`
	///
	/// # Safety
	/// `ptr` must be the live base of a buffer holding `at + rows + cols.saturating_sub(1) * ld`
	/// elements, and no other live view may overlap the block
	unsafe fn block<'a>(
		ptr: *mut T,
		at: usize,
		rows: usize,
		cols: usize,
		ld: usize,
	) -> MatMut<'a, T> {
		MatMut::from_raw_parts_mut(ptr.add(at), rows, cols, 1, ld as isize)
	}

	/// the element offset of the packed `m x n` block: first for a tall matrix, after the square
	/// one for a wide matrix
	fn packed_at(m: usize, n: usize) -> usize {
		if m >= n {
			0
		} else {
			let size = Ord::min(m, n);
			linalg::padded_col_stride::<T>(size) * size
		}
	}

	/// the element offset of the `size x size` block, the other way round; both blocks are cut
	/// on a multiple of the column stride, so each starts element-alignment aligned
	fn square_at(m: usize, n: usize) -> usize {
		if m >= n {
			linalg::padded_col_stride::<T>(m) * n
		} else {
			0
		}
	}

	/// the number of elements the two blocks of an `m x n` factorization occupy
	fn factor_len(m: usize, n: usize) -> usize {
		let size = Ord::min(m, n);
		linalg::padded_col_stride::<T>(m) * n
			+ linalg::padded_col_stride::<T>(size) * size
	}

	/// the copy, the factorization and the split of [`Self::factor_into`], into `this`'s buffer
	fn factor_imp(
		this: &mut Self,
		A: MatRef<'_, T>,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) {
		let (m, n) = A.shape();
		let size = Ord::min(m, n);
		let len = Self::factor_len(m, n);
		// the two blocks keep the strides their own allocations had
		let (ld_p, ld_s) = (
			linalg::padded_col_stride::<T>(m),
			linalg::padded_col_stride::<T>(size),
		);
		let (packed_at, square_at) =
			(Self::packed_at(m, n), Self::square_at(m, n));
		// empty first: a panic below then leaves a factorization that owns its buffer but
		// reports no factors, instead of one whose `P` is a half-written permutation
		this.m = 0;
		this.n = 0;
		if this.factors.row_capacity() < len {
			this.factors = Mat::<T>::with_capacity(len, 1);
		}
		this.perm_fwd.resize(m, 0);
		this.perm_bwd.resize(m, 0);
		let base = this.factors.as_ptr_mut();
		// SAFETY: neither block leaves the buffer (`packed_at + ld_p * n` and
		// `square_at + ld_s * size` are both `<= len <= row_capacity()`), and no two of these
		// views are alive at the same time
		unsafe {
			linalg::copy_columns_into(
				Self::block(base, packed_at, m, n, ld_p),
				A,
				par.reborrow(),
			);
			linalg::lu::partial_pivoting::factor::lu_in_place(
				Self::block(base, packed_at, m, n, ld_p),
				&mut this.perm_fwd,
				&mut this.perm_bwd,
				par.reborrow(),
				stack,
				default(),
			);
			linalg::split_lu_in_place(
				Self::block(base, packed_at, m, n, ld_p),
				Self::block(base, square_at, size, size, ld_s),
				par,
			);
		}
		// SAFETY: the two blocks reach `len` between them and the fills above wrote every element
		// of them, padding rows included, so nothing that is now in bounds is uninitialised. This
		// is last on purpose: `set_dims` promises exactly that, and a panic in a fill then leaves a
		// matrix that owns nothing rather than one that drops memory it never wrote.
		unsafe { this.factors.set_dims(len, 1) };
		this.m = m;
		this.n = n;
	}

	/// returns the $L$ factor
	pub fn L(&self) -> MatRef<'_, T> {
		// `L` is the block the buffer starts with, and it is `m x size` either way: the packed
		// block for a tall matrix (`n == size`), the square block for a wide one (`m == size`)
		let size = Ord::min(self.m, self.n);
		let ld = linalg::padded_col_stride::<T>(Ord::max(self.m, size));
		// SAFETY: the buffer covers an `m x size` block from offset 0 with stride `ld`
		unsafe {
			MatRef::from_raw_parts(
				self.factors.as_ptr(),
				self.m,
				size,
				1,
				ld as isize,
			)
		}
	}

	/// returns the $U$ factor
	pub fn U(&self) -> MatRef<'_, T> {
		let size = Ord::min(self.m, self.n);
		let (at, ld) = if self.m >= self.n {
			(
				Self::square_at(self.m, self.n),
				linalg::padded_col_stride::<T>(size),
			)
		} else {
			(
				Self::packed_at(self.m, self.n),
				linalg::padded_col_stride::<T>(self.m),
			)
		};
		// SAFETY: the buffer covers a `size x n` block from `at` with stride `ld`
		unsafe {
			MatRef::from_raw_parts(
				self.factors.as_ptr().add(at),
				size,
				self.n,
				1,
				ld as isize,
			)
		}
	}

	/// returns the row pivoting permutation $P$
	pub fn P(&self) -> PermRef<'_, usize> {
		// SAFETY: the last successful factorization wrote both arrays as mutually inverse
		// permutations of `0..m`; `factor_imp` reports `m = 0` before it writes and after a panic,
		// and the empty slices of a `0 x 0` factorization are the empty permutation
		unsafe {
			PermRef::new_unchecked(
				&self.perm_fwd[..self.m],
				&self.perm_bwd[..self.m],
				self.m,
			)
		}
	}
}
impl<T: ComplexField> FullPivLu<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(nrows: usize, ncols: usize, par: ParShape) -> StackReq {
		linalg::lu::full_pivoting::factor::lu_in_place_scratch::<usize, T>(
			nrows,
			ncols,
			par,
			default(),
		)
	}

	/// returns the $LU$ decomposition of $A$ with full pivoting
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> Self {
		let mut mem = MemBuffer::new(Self::new_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		));
		Self::new_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// returns the $LU$ decomposition of $A$ with full pivoting, using `stack`
	/// for temporary workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		assert!(stack.can_hold(Self::new_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		)));
		let LU = A.to_owned();
		Self::new_imp(LU, par, stack)
	}

	#[track_caller]
	fn new_imp(
		mut LU: Mat<T>,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		let (m, n) = LU.shape();
		let mut row_perm_fwd = vec![0usize; m];
		let mut row_perm_bwd = vec![0usize; m];
		let mut col_perm_fwd = vec![0usize; n];
		let mut col_perm_bwd = vec![0usize; n];
		linalg::lu::full_pivoting::factor::lu_in_place(
			LU.as_mut(),
			&mut row_perm_fwd,
			&mut row_perm_bwd,
			&mut col_perm_fwd,
			&mut col_perm_bwd,
			par.reborrow(),
			stack,
			default(),
		);
		let (L, U) = split_LU(LU);
		Self {
			L,
			U,
			P: unsafe {
				Perm::new_unchecked(
					row_perm_fwd.into_boxed_slice(),
					row_perm_bwd.into_boxed_slice(),
				)
			},
			Q: unsafe {
				Perm::new_unchecked(
					col_perm_fwd.into_boxed_slice(),
					col_perm_bwd.into_boxed_slice(),
				)
			},
		}
	}

	/// returns the factor $L$
	pub fn L(&self) -> MatRef<'_, T> {
		self.L.as_ref()
	}

	/// returns the factor $U$
	pub fn U(&self) -> MatRef<'_, T> {
		self.U.as_ref()
	}

	/// returns the row pivoting permutation $P$
	pub fn P(&self) -> PermRef<'_, usize> {
		self.P.as_ref()
	}

	/// returns the column pivoting permutation $P$
	pub fn Q(&self) -> PermRef<'_, usize> {
		self.Q.as_ref()
	}
}
impl<T: ComplexField> Qr<T> {
	fn qr_policy(
		m: usize,
		n: usize,
	) -> (usize, Spec<linalg::qr::no_pivoting::factor::QrParams, T>) {
		let recommended =
			linalg::qr::no_pivoting::factor::recommended_block_size::<T>(m, n);
		// Small tall QR scan, 2048x256 f64 at 8T (factor/Q ms):
		// block/leaf 16/8: 7.97/5.20, 32/8: 9.36/4.72, 48/12: 11.59/4.92.
		// Regrouping 16-column factors into Q blocks32/64 cost more than it saved.
		// Limit this experiment to n<=256 and aspect>=2, checked at n=128/256
		// and m=512..4096; other shapes retain their original factor policy.
		// Scans and frozen-binary comparison: tensor4all/colmat-rs#195.
		let small_tall =
			n <= 256 && m >= n.saturating_mul(2) && recommended > 16;
		let block_size = if small_tall { 16 } else { recommended };
		let params = Spec::new(linalg::qr::no_pivoting::factor::QrParams {
			recursion_leaf_size: if small_tall { 8 } else { 1 },
			..<linalg::qr::no_pivoting::factor::QrParams as Auto<T>>::auto()
		});
		(block_size, params)
	}

	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(nrows: usize, ncols: usize, par: ParShape) -> StackReq {
		let (block_size, params) = Self::qr_policy(nrows, ncols);
		linalg::qr::no_pivoting::factor::qr_in_place_scratch::<T>(
			nrows, ncols, block_size, par, params,
		)
	}

	/// returns the $QR$ decomposition of $A$
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> Self {
		let mut mem = MemBuffer::new(Self::new_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		));
		Self::new_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// returns the $QR$ decomposition of $A$, using `stack` for temporary
	/// workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		assert!(stack.can_hold(Self::new_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		)));
		let QR = A.to_owned();
		Self::new_imp(QR, par, stack)
	}

	#[track_caller]
	fn new_imp(
		mut QR: Mat<T>,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		let (m, n) = QR.shape();
		let size = Ord::min(m, n);
		let (block_size, params) = Self::qr_policy(m, n);
		let mut Q_coeff = Mat::zeros(block_size, size);
		linalg::qr::no_pivoting::factor::qr_in_place(
			QR.as_mut(),
			Q_coeff.as_mut(),
			par.reborrow(),
			stack,
			params,
		);
		let (Q_basis, R) = split_LU(QR);
		Self {
			Q_basis,
			Q_coeff,
			R,
		}
	}

	/// returns the householder basis of $Q$
	pub fn Q_basis(&self) -> MatRef<'_, T> {
		self.Q_basis.as_ref()
	}

	/// returns the householder coefficients of $Q$
	pub fn Q_coeff(&self) -> MatRef<'_, T> {
		self.Q_coeff.as_ref()
	}

	/// returns the factor $R$
	pub fn R(&self) -> MatRef<'_, T> {
		self.R.as_ref()
	}

	/// returns the upper trapezoidal part of $R$
	pub fn thin_R(&self) -> MatRef<'_, T> {
		let size = Ord::min(self.nrows(), self.ncols());
		self.R.get(..size, ..)
	}

	/// computes the factor $Q$
	pub fn compute_Q(&self, par: Par<'_>) -> Mat<T> {
		let mut Q = Mat::identity(self.nrows(), self.nrows());
		linalg::qr::no_pivoting::unitary::apply_to_identity(
			Q.rb_mut(),
			0,
			self.Q_basis(),
			self.Q_coeff(),
			par,
			MemStack::new(&mut MemBuffer::new(
				linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
					self.nrows(),
					self.Q_coeff.nrows(),
					self.nrows(),
				),
			)),
		);
		Q
	}

	/// computes the first $\min(\text{nrows}, \text{ncols})$ columns of the
	/// factor $Q$
	pub fn compute_thin_Q(&self, par: Par<'_>) -> Mat<T> {
		let size = Ord::min(self.nrows(), self.ncols());
		let mut Q = Mat::identity(self.nrows(), size);
		linalg::qr::no_pivoting::unitary::apply_to_identity(
			Q.rb_mut(),
			0,
			self.Q_basis(),
			self.Q_coeff(),
			par,
			MemStack::new(&mut MemBuffer::new(
				linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(self.nrows(), self.Q_coeff.nrows(), size),
			)),
		);
		Q
	}
}
impl<T: ComplexField> ColPivQr<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(nrows: usize, ncols: usize, par: ParShape) -> StackReq {
		let block_size =
			linalg::qr::no_pivoting::factor::recommended_block_size::<T>(
				nrows, ncols,
			);
		linalg::qr::col_pivoting::factor::qr_in_place_scratch::<usize, T>(
			nrows,
			ncols,
			block_size,
			par,
			default(),
		)
	}

	/// returns the $QR$ decomposition of $A$ with column pivoting
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> Self {
		let mut mem = MemBuffer::new(Self::new_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		));
		Self::new_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// returns the $QR$ decomposition of $A$ with column pivoting, using
	/// `stack` for temporary workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		assert!(stack.can_hold(Self::new_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		)));
		let QR = A.to_owned();
		Self::new_imp(QR, par, stack)
	}

	#[track_caller]
	fn new_imp(
		mut QR: Mat<T>,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Self {
		let (m, n) = QR.shape();
		let size = Ord::min(m, n);
		let mut col_perm_fwd = vec![0usize; n];
		let mut col_perm_bwd = vec![0usize; n];
		let block_size =
			linalg::qr::no_pivoting::factor::recommended_block_size::<T>(m, n);
		let mut Q_coeff = Mat::zeros(block_size, size);
		linalg::qr::col_pivoting::factor::qr_in_place(
			QR.as_mut(),
			Q_coeff.as_mut(),
			&mut col_perm_fwd,
			&mut col_perm_bwd,
			par.reborrow(),
			stack,
			default(),
		);
		let (Q_basis, R) = split_LU(QR);
		Self {
			Q_basis,
			Q_coeff,
			R,
			P: unsafe {
				Perm::new_unchecked(
					col_perm_fwd.into_boxed_slice(),
					col_perm_bwd.into_boxed_slice(),
				)
			},
		}
	}

	/// returns the householder basis of $Q$
	pub fn Q_basis(&self) -> MatRef<'_, T> {
		self.Q_basis.as_ref()
	}

	/// returns the householder coefficients of $Q$
	pub fn Q_coeff(&self) -> MatRef<'_, T> {
		self.Q_coeff.as_ref()
	}

	/// returns the factor $R$
	pub fn R(&self) -> MatRef<'_, T> {
		self.R.as_ref()
	}

	/// returns the upper trapezoidal part of $R$
	pub fn thin_R(&self) -> MatRef<'_, T> {
		let size = Ord::min(self.nrows(), self.ncols());
		self.R.get(..size, ..)
	}

	/// computes the factor $Q$
	pub fn compute_Q(&self, par: Par<'_>) -> Mat<T> {
		let mut Q = Mat::identity(self.nrows(), self.nrows());
		linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			Conj::No,
			Q.rb_mut(),
			par,
			MemStack::new(&mut MemBuffer::new(
				linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
					self.nrows(),
					self.Q_coeff.nrows(),
					self.nrows(),
				),
			)),
		);
		Q
	}

	/// computes the first $\min(\text{nrows}, \text{ncols})$ columns of the
	/// factor $Q$
	pub fn compute_thin_Q(&self, par: Par<'_>) -> Mat<T> {
		let size = Ord::min(self.nrows(), self.ncols());
		let mut Q = Mat::identity(self.nrows(), size);
		linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			Conj::No,
			Q.rb_mut(),
			par,
			MemStack::new(&mut MemBuffer::new(
				linalg::householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(self.nrows(), self.Q_coeff.nrows(), size),
			)),
		);
		Q
	}

	/// returns the column pivoting permutation $P$
	pub fn P(&self) -> PermRef<'_, usize> {
		self.P.as_ref()
	}
}
impl<T: ComplexField> Svd<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(nrows: usize, ncols: usize, par: ParShape) -> StackReq {
		linalg::svd::svd_scratch::<T>(
			nrows,
			ncols,
			ComputeSvdVectors::Full,
			ComputeSvdVectors::Full,
			par,
			default(),
		)
	}

	/// returns the layout of the workspace required by
	/// [`Self::new_thin_with_scratch`]
	pub fn new_thin_scratch(
		nrows: usize,
		ncols: usize,
		par: ParShape,
	) -> StackReq {
		linalg::svd::svd_scratch::<T>(
			nrows,
			ncols,
			ComputeSvdVectors::Thin,
			ComputeSvdVectors::Thin,
			par,
			default(),
		)
	}

	/// returns the svd of $A$
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> Result<Self, SvdError> {
		let mut mem = MemBuffer::new(Self::new_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		));
		Self::new_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// returns the svd of $A$, using `stack` for temporary workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, SvdError> {
		Self::new_imp(A.canonical(), Conj::get::<C>(), false, par, stack)
	}

	/// returns the thin svd of $A$
	#[track_caller]
	pub fn new_thin<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> Result<Self, SvdError> {
		let mut mem = MemBuffer::new(Self::new_thin_scratch(
			A.nrows(),
			A.ncols(),
			par.shape(),
		));
		Self::new_thin_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// returns the thin svd of $A$, using `stack` for temporary workspace
	#[track_caller]
	pub fn new_thin_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, SvdError> {
		Self::new_imp(A.canonical(), Conj::get::<C>(), true, par, stack)
	}

	#[track_caller]
	fn new_imp(
		A: MatRef<'_, T>,
		conj: Conj,
		thin: bool,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, SvdError> {
		let par_shape = par.shape();
		let (m, n) = A.shape();
		let req = if thin {
			Self::new_thin_scratch(m, n, par_shape)
		} else {
			Self::new_scratch(m, n, par_shape)
		};
		assert!(stack.can_hold(req));
		let size = Ord::min(m, n);
		let mut U = Mat::zeros(m, if thin { size } else { m });
		let mut V = Mat::zeros(n, if thin { size } else { n });
		let mut S = Diag::zeros(size);
		linalg::svd::svd(
			A,
			S.as_mut(),
			Some(U.as_mut()),
			Some(V.as_mut()),
			par.reborrow(),
			stack,
			default(),
		)?;
		if conj == Conj::Yes {
			for c in U.col_iter_mut() {
				for x in c.iter_mut() {
					*x = x.conj();
				}
			}
			for c in V.col_iter_mut() {
				for x in c.iter_mut() {
					*x = x.conj();
				}
			}
		}
		Ok(Self { U, V, S })
	}

	/// returns the factor $U$
	pub fn U(&self) -> MatRef<'_, T> {
		self.U.as_ref()
	}

	/// returns the factor $V$
	pub fn V(&self) -> MatRef<'_, T> {
		self.V.as_ref()
	}

	/// returns the factor $S$
	pub fn S(&self) -> DiagRef<'_, T> {
		self.S.as_ref()
	}

	/// returns the pseudoinverse of the original $m \times n$ matrix $A$, with
	/// shape $n \times m$
	///
	/// This allocates a new workspace and destination and calls
	/// [`crate::linalg::svd::pseudoinverse_from_svd`] with its default
	/// threshold `max(m, n) * eps * sigma_max` (i.e. `abs_tol = 0` and
	/// `rel_tol = max(m, n) * eps`). To choose the cutoff or reuse caller-owned
	/// workspace and destination, call
	/// [`crate::linalg::svd::pseudoinverse_from_svd_with_tolerance`] with
	/// [`crate::linalg::svd::pseudoinverse_from_svd_scratch`] and the borrowed
	/// [`Self::U`], [`Self::S`] and [`Self::V`] factors.
	pub fn pseudoinverse(&self, par: Par<'_>) -> Mat<T> {
		let U = self.U();
		let V = self.V();
		let S = self.S();
		let stack = &mut MemBuffer::new(
			linalg::svd::pseudoinverse_from_svd_scratch::<T>(
				self.nrows(),
				self.ncols(),
				par.shape(),
			),
		);
		let mut pinv = Mat::zeros(self.ncols(), self.nrows());
		linalg::svd::pseudoinverse_from_svd(
			pinv.rb_mut(),
			S,
			U,
			V,
			par,
			MemStack::new(stack),
		);
		pinv
	}
}
impl<T: ComplexField> SelfAdjointEigen<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(dim: usize, par: ParShape) -> StackReq {
		linalg::evd::self_adjoint_evd_scratch::<T>(
			dim,
			linalg::evd::ComputeEigenvectors::Yes,
			par,
			default(),
		)
	}

	/// returns the eigendecomposition of $A$, assuming it is self-adjoint
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
	) -> Result<Self, EvdError> {
		assert!(A.nrows() == A.ncols());
		let mut mem = MemBuffer::new(Self::new_scratch(A.nrows(), par.shape()));
		Self::new_with_scratch(A, side, par, MemStack::new(&mut mem))
	}

	/// returns the eigendecomposition of $A$, assuming it is self-adjoint,
	/// using `stack` for temporary workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = T>>(
		A: MatRef<'_, C>,
		side: Side,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, EvdError> {
		assert!(A.nrows() == A.ncols());
		match side {
			Side::Lower => {
				Self::new_imp(A.canonical(), Conj::get::<C>(), par, stack)
			},
			Side::Upper => Self::new_imp(
				A.adjoint().canonical(),
				Conj::get::<C::Conj>(),
				par,
				stack,
			),
		}
	}

	#[track_caller]
	fn new_imp(
		A: MatRef<'_, T>,
		conj: Conj,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, EvdError> {
		let par_shape = par.shape();
		let n = A.nrows();
		assert!(stack.can_hold(Self::new_scratch(n, par_shape)));
		let mut U = Mat::zeros(n, n);
		let mut S = Diag::zeros(n);
		linalg::evd::self_adjoint_evd(
			A,
			S.as_mut(),
			Some(U.as_mut()),
			par.reborrow(),
			stack,
			default(),
		)?;
		if conj == Conj::Yes {
			for c in U.col_iter_mut() {
				for x in c.iter_mut() {
					*x = x.conj();
				}
			}
		}
		Ok(Self { U, S })
	}

	/// returns the factor $U$
	pub fn U(&self) -> MatRef<'_, T> {
		self.U.as_ref()
	}

	/// returns the factor $S$
	pub fn S(&self) -> DiagRef<'_, T> {
		self.S.as_ref()
	}

	/// returns the pseudoinverse of the original matrix $A$.
	pub fn pseudoinverse(&self, par: Par<'_>) -> Mat<T> {
		let U = self.U();
		let S = self.S();
		let stack = &mut MemBuffer::new(
			linalg::evd::pseudoinverse_from_self_adjoint_evd_scratch::<T>(
				self.nrows(),
				par.shape(),
			),
		);
		let mut pinv = Mat::zeros(self.ncols(), self.nrows());
		linalg::evd::pseudoinverse_from_self_adjoint_evd(
			pinv.rb_mut(),
			S,
			U,
			par,
			MemStack::new(stack),
		);
		pinv
	}
}
fn real_to_cplx<T: RealField>(
	mut U: MatMut<'_, Complex<T>>,
	mut S: DiagMut<'_, Complex<T>>,
	U_real: MatRef<'_, T>,
	S_re: DiagRef<'_, T>,
	S_im: DiagRef<'_, T>,
) {
	let n = U.ncols();
	let mut j = 0;
	while j < n {
		if S_im[j] == zero() {
			S[j] = Complex::new(S_re[j].clone(), zero());
			for i in 0..n {
				U[(i, j)] = Complex::new(U_real[(i, j)].clone(), zero());
			}
			j += 1;
		} else {
			S[j] = Complex::new(S_re[j].clone(), S_im[j].clone());
			S[j + 1] = Complex::new(S_re[j].clone(), -(&S_im[j]));
			for i in 0..n {
				U[(i, j)] = Complex::new(
					U_real[(i, j)].clone(),
					U_real[(i, j + 1)].clone(),
				);
				U[(i, j + 1)] = Complex::new(
					U_real[(i, j)].clone(),
					-(&U_real[(i, j + 1)]),
				);
			}
			j += 2;
		}
	}
}
impl<T: RealField> Eigen<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(dim: usize, par: ParShape) -> StackReq {
		linalg::evd::evd_scratch::<Complex<T>>(
			dim,
			linalg::evd::ComputeEigenvectors::No,
			linalg::evd::ComputeEigenvectors::Yes,
			par,
			default(),
		)
	}

	/// returns the layout of the workspace required by
	/// [`Self::new_from_real_with_scratch`]
	pub fn new_from_real_scratch(dim: usize, par: ParShape) -> StackReq {
		StackReq::all_of(&[
			linalg::temp_mat_scratch::<T>(dim, dim),
			linalg::temp_mat_scratch::<T>(dim, 1),
			linalg::temp_mat_scratch::<T>(dim, 1),
			linalg::evd::evd_scratch::<T>(
				dim,
				linalg::evd::ComputeEigenvectors::No,
				linalg::evd::ComputeEigenvectors::Yes,
				par,
				default(),
			),
		])
	}

	/// returns the eigendecomposition of $A$
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = Complex<T>>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
	) -> Result<Self, EvdError> {
		assert!(A.nrows() == A.ncols());
		let mut mem = MemBuffer::new(Self::new_scratch(A.nrows(), par.shape()));
		Self::new_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// returns the eigendecomposition of $A$, using `stack` for temporary
	/// workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = Complex<T>>>(
		A: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, EvdError> {
		assert!(A.nrows() == A.ncols());
		Self::new_imp(A.canonical(), Conj::get::<C>(), par, stack)
	}

	/// returns the eigendecomposition of $A$
	#[track_caller]
	pub fn new_from_real(
		A: MatRef<'_, T>,
		par: Par<'_>,
	) -> Result<Self, EvdError> {
		assert!(A.nrows() == A.ncols());
		let mut mem = MemBuffer::new(Self::new_from_real_scratch(
			A.nrows(),
			par.shape(),
		));
		Self::new_from_real_with_scratch(A, par, MemStack::new(&mut mem))
	}

	/// returns the eigendecomposition of $A$, using `stack` for temporary
	/// workspace
	#[track_caller]
	pub fn new_from_real_with_scratch(
		A: MatRef<'_, T>,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, EvdError> {
		assert!(A.nrows() == A.ncols());
		let par_shape = par.shape();
		let n = A.nrows();
		assert!(stack.can_hold(Self::new_from_real_scratch(n, par_shape)));
		let (mut U_real, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, n, stack);
		let (mut S_re, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let (mut S_im, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let mut U_real = U_real.as_mat_mut();
		let mut S_re = S_re.as_mat_mut().col_mut(0).as_diagonal_mut();
		let mut S_im = S_im.as_mat_mut().col_mut(0).as_diagonal_mut();
		linalg::evd::evd_real(
			A,
			S_re.rb_mut(),
			S_im.rb_mut(),
			None,
			Some(U_real.rb_mut()),
			par.reborrow(),
			stack,
			default(),
		)?;
		let mut U = Mat::zeros(n, n);
		let mut S = Diag::zeros(n);
		real_to_cplx(
			U.as_mut(),
			S.as_mut(),
			U_real.rb(),
			S_re.rb(),
			S_im.rb(),
		);
		Ok(Self { U, S })
	}

	#[track_caller]
	fn new_imp(
		A: MatRef<'_, Complex<T>>,
		conj: Conj,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, EvdError> {
		let par_shape = par.shape();
		let n = A.nrows();
		assert!(stack.can_hold(Self::new_scratch(n, par_shape)));
		let mut U = Mat::zeros(n, n);
		let mut S = Diag::zeros(n);
		linalg::evd::evd_cplx(
			A,
			S.as_mut(),
			None,
			Some(U.as_mut()),
			par.reborrow(),
			stack,
			default(),
		)?;
		if conj == Conj::Yes {
			zip!(&mut U).for_each(|unzip!(c)| *c = c.conj());
			zip!(&mut S).for_each(|unzip!(c)| *c = c.conj());
		}
		Ok(Self { U, S })
	}

	/// returns the factor $U$
	pub fn U(&self) -> MatRef<'_, Complex<T>> {
		self.U.as_ref()
	}

	/// returns the factor $S$
	pub fn S(&self) -> DiagRef<'_, Complex<T>> {
		self.S.as_ref()
	}
}
impl<T: RealField> GeneralizedEigen<T> {
	/// returns the layout of the workspace required by
	/// [`Self::new_with_scratch`]
	pub fn new_scratch(dim: usize, par: ParShape) -> StackReq {
		StackReq::all_of(&[
			linalg::temp_mat_scratch::<Complex<T>>(dim, dim),
			linalg::temp_mat_scratch::<Complex<T>>(dim, dim),
			linalg::gevd::gevd_scratch::<Complex<T>>(
				dim,
				linalg::evd::ComputeEigenvectors::No,
				linalg::evd::ComputeEigenvectors::Yes,
				par,
				default(),
			),
		])
	}

	/// returns the layout of the workspace required by
	/// [`Self::new_from_real_with_scratch`]
	pub fn new_from_real_scratch(dim: usize, par: ParShape) -> StackReq {
		StackReq::all_of(&[
			linalg::temp_mat_scratch::<T>(dim, dim),
			linalg::temp_mat_scratch::<T>(dim, dim),
			linalg::temp_mat_scratch::<T>(dim, dim),
			linalg::temp_mat_scratch::<T>(dim, 1),
			linalg::temp_mat_scratch::<T>(dim, 1),
			linalg::temp_mat_scratch::<T>(dim, 1),
			linalg::gevd::gevd_scratch::<T>(
				dim,
				linalg::evd::ComputeEigenvectors::No,
				linalg::evd::ComputeEigenvectors::Yes,
				par,
				default(),
			),
		])
	}

	/// returns the generalized eigendecomposition of $(A, B)$
	#[track_caller]
	pub fn new<C: Conjugate<Canonical = Complex<T>>>(
		A: MatRef<'_, C>,
		B: MatRef<'_, C>,
		par: Par<'_>,
	) -> Result<Self, GevdError> {
		let n = A.nrows();
		assert!(all(
			A.nrows() == n,
			A.ncols() == n,
			B.nrows() == n,
			B.ncols() == n
		));
		let mut mem = MemBuffer::new(Self::new_scratch(n, par.shape()));
		Self::new_with_scratch(A, B, par, MemStack::new(&mut mem))
	}

	/// returns the generalized eigendecomposition of $(A, B)$, using `stack`
	/// for temporary workspace
	#[track_caller]
	pub fn new_with_scratch<C: Conjugate<Canonical = Complex<T>>>(
		A: MatRef<'_, C>,
		B: MatRef<'_, C>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, GevdError> {
		let n = A.nrows();
		assert!(all(
			A.nrows() == n,
			A.ncols() == n,
			B.nrows() == n,
			B.ncols() == n
		));
		Self::new_imp(A.canonical(), B.canonical(), Conj::get::<C>(), par, stack)
	}

	/// returns the generalized eigendecomposition of $(A, B)$
	#[track_caller]
	pub fn new_from_real(
		A: MatRef<'_, T>,
		B: MatRef<'_, T>,
		par: Par<'_>,
	) -> Result<Self, GevdError> {
		let n = A.nrows();
		assert!(all(
			A.nrows() == n,
			A.ncols() == n,
			B.nrows() == n,
			B.ncols() == n
		));
		let mut mem =
			MemBuffer::new(Self::new_from_real_scratch(n, par.shape()));
		Self::new_from_real_with_scratch(A, B, par, MemStack::new(&mut mem))
	}

	/// returns the generalized eigendecomposition of $(A, B)$, using `stack`
	/// for temporary workspace
	#[track_caller]
	pub fn new_from_real_with_scratch(
		A: MatRef<'_, T>,
		B: MatRef<'_, T>,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, GevdError> {
		let n = A.nrows();
		assert!(all(
			A.nrows() == n,
			A.ncols() == n,
			B.nrows() == n,
			B.ncols() == n
		));
		let par_shape = par.shape();
		assert!(stack.can_hold(Self::new_from_real_scratch(n, par_shape)));
		let (mut A_work, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, n, stack);
		let (mut B_work, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, n, stack);
		let (mut U_real, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, n, stack);
		let (mut S_re, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let (mut S_im, stack) = linalg::temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let (mut S_b_real, stack) =
			linalg::temp_mat_zeroed::<T, _, _>(n, 1, stack);
		let mut A_work = A_work.as_mat_mut();
		let mut B_work = B_work.as_mat_mut();
		let mut U_real = U_real.as_mat_mut();
		let mut S_re = S_re.as_mat_mut().col_mut(0).as_diagonal_mut();
		let mut S_im = S_im.as_mat_mut().col_mut(0).as_diagonal_mut();
		let mut S_b_real = S_b_real.as_mat_mut().col_mut(0).as_diagonal_mut();
		A_work.copy_from(A);
		B_work.copy_from(B);
		linalg::gevd::gevd_real(
			A_work.rb_mut(),
			B_work.rb_mut(),
			S_re.rb_mut(),
			S_im.rb_mut(),
			S_b_real.rb_mut(),
			None,
			Some(U_real.rb_mut()),
			par.reborrow(),
			stack,
			default(),
		)?;
		let mut U = Mat::zeros(n, n);
		let mut S_a = Diag::zeros(n);
		let mut S_b = Diag::zeros(n);
		for i in 0..n {
			S_b[i] = Complex::new(S_b_real[i].clone(), zero());
		}
		real_to_cplx(
			U.as_mut(),
			S_a.as_mut(),
			U_real.rb(),
			S_re.rb(),
			S_im.rb(),
		);
		Ok(Self { U, S_a, S_b })
	}

	#[track_caller]
	fn new_imp(
		A: MatRef<'_, Complex<T>>,
		B: MatRef<'_, Complex<T>>,
		conj: Conj,
		mut par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<Self, GevdError> {
		let par_shape = par.shape();
		let n = A.nrows();
		assert!(stack.can_hold(Self::new_scratch(n, par_shape)));
		let (mut A_work, stack) =
			linalg::temp_mat_zeroed::<Complex<T>, _, _>(n, n, stack);
		let (mut B_work, stack) =
			linalg::temp_mat_zeroed::<Complex<T>, _, _>(n, n, stack);
		let mut A_work = A_work.as_mat_mut();
		let mut B_work = B_work.as_mat_mut();
		A_work.copy_from(A);
		B_work.copy_from(B);
		let mut U = Mat::zeros(n, n);
		let mut S_a = Diag::zeros(n);
		let mut S_b = Diag::zeros(n);
		linalg::gevd::gevd_cplx(
			A_work.rb_mut(),
			B_work.rb_mut(),
			S_a.as_mut(),
			S_b.as_mut(),
			None,
			Some(U.as_mut()),
			par.reborrow(),
			stack,
			default(),
		)?;
		if conj == Conj::Yes {
			zip!(&mut U).for_each(|unzip!(c)| *c = c.conj());
			zip!(&mut S_a).for_each(|unzip!(c)| *c = c.conj());
			zip!(&mut S_b).for_each(|unzip!(c)| *c = c.conj());
		}
		Ok(Self { U, S_a, S_b })
	}

	/// returns the factor $U$
	pub fn U(&self) -> MatRef<'_, Complex<T>> {
		self.U.as_ref()
	}

	/// returns the factor $S_a$
	pub fn S_a(&self) -> DiagRef<'_, Complex<T>> {
		self.S_a.as_ref()
	}

	/// returns the factor $S_b$
	pub fn S_b(&self) -> DiagRef<'_, Complex<T>> {
		self.S_b.as_ref()
	}
}
impl<T: ComplexField> ShapeCore for Llt<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.L().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.L().ncols()
	}
}
impl<T: ComplexField> ShapeCore for Ldlt<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.L().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.L().ncols()
	}
}
impl<T: ComplexField> ShapeCore for Lblt<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.L().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.L().ncols()
	}
}
impl<T: ComplexField> ShapeCore for PartialPivLu<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.m
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.n
	}
}
impl<T: ComplexField> ShapeCore for FullPivLu<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.L().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.U().ncols()
	}
}
impl<T: ComplexField> ShapeCore for Qr<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.Q_basis().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.R().ncols()
	}
}
impl<T: ComplexField> ShapeCore for ColPivQr<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.Q_basis().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.R().ncols()
	}
}
impl<T: ComplexField> ShapeCore for Svd<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.U().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.V().nrows()
	}
}
impl<T: ComplexField> ShapeCore for SelfAdjointEigen<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.U().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.U().nrows()
	}
}
impl<T: RealField> ShapeCore for Eigen<T> {
	#[inline]
	fn nrows(&self) -> usize {
		self.U().nrows()
	}

	#[inline]
	fn ncols(&self) -> usize {
		self.U().nrows()
	}
}
impl<T: ComplexField> SolveCore<T> for Llt<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		let mut mem = MemBuffer::new(
			linalg::cholesky::llt::solve::solve_in_place_scratch::<T>(
				self.L.nrows(),
				rhs.ncols(),
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::llt::solve::solve_in_place_with_conj(
			self.L.as_ref(),
			conj,
			rhs,
			par,
			stack,
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		let mut mem = MemBuffer::new(
			linalg::cholesky::llt::solve::solve_in_place_scratch::<T>(
				self.L.nrows(),
				rhs.ncols(),
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::llt::solve::solve_in_place_with_conj(
			self.L.as_ref(),
			conj.compose(Conj::Yes),
			rhs,
			par,
			stack,
		);
	}
}
fn make_self_adjoint<T: ComplexField>(mut A: MatMut<'_, T>) {
	assert!(A.nrows() == A.ncols());
	let n = A.nrows();
	for j in 0..n {
		A[(j, j)] = A[(j, j)].as_real();
		for i in 0..j {
			A[(i, j)] = A[(j, i)].conj();
		}
	}
}
impl<T: ComplexField> DenseSolveCore<T> for Llt<T> {
	#[track_caller]
	fn reconstruct(&self, par: Par<'_>) -> Mat<T> {
		let n = self.L.nrows();
		let mut out = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(
			linalg::cholesky::llt::reconstruct::reconstruct_scratch::<T>(
				n,
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::llt::reconstruct::reconstruct(
			out.as_mut(),
			self.L(),
			par,
			stack,
		);
		make_self_adjoint(out.as_mut());
		out
	}

	#[track_caller]
	fn inverse(&self, par: Par<'_>) -> Mat<T> {
		let n = self.L.nrows();
		let mut out = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(
			linalg::cholesky::llt::inverse::inverse_scratch::<T>(
				n,
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::llt::inverse::inverse(
			out.as_mut(),
			self.L(),
			par,
			stack,
		);
		make_self_adjoint(out.as_mut());
		out
	}
}
impl<T: ComplexField> SolveCore<T> for Ldlt<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		let mut mem = MemBuffer::new(
			linalg::cholesky::ldlt::solve::solve_in_place_scratch::<T>(
				self.L.nrows(),
				rhs.ncols(),
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::ldlt::solve::solve_in_place_with_conj(
			self.L.as_ref(),
			self.D.as_ref(),
			conj,
			rhs,
			par,
			stack,
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		let mut mem = MemBuffer::new(
			linalg::cholesky::ldlt::solve::solve_in_place_scratch::<T>(
				self.L.nrows(),
				rhs.ncols(),
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::ldlt::solve::solve_in_place_with_conj(
			self.L(),
			self.D(),
			conj.compose(Conj::Yes),
			rhs,
			par,
			stack,
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for Ldlt<T> {
	#[track_caller]
	fn reconstruct(&self, par: Par<'_>) -> Mat<T> {
		let n = self.L.nrows();
		let mut out = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(
			linalg::cholesky::ldlt::reconstruct::reconstruct_scratch::<T>(
				n,
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::ldlt::reconstruct::reconstruct(
			out.as_mut(),
			self.L(),
			self.D(),
			par,
			stack,
		);
		make_self_adjoint(out.as_mut());
		out
	}

	#[track_caller]
	fn inverse(&self, par: Par<'_>) -> Mat<T> {
		let n = self.L.nrows();
		let mut out = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(
			linalg::cholesky::ldlt::inverse::inverse_scratch::<T>(
				n,
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::ldlt::inverse::inverse(
			out.as_mut(),
			self.L(),
			self.D(),
			par,
			stack,
		);
		make_self_adjoint(out.as_mut());
		out
	}
}
impl<T: ComplexField> SolveCore<T> for Lblt<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		let mut mem = MemBuffer::new(
			linalg::cholesky::lblt::solve::solve_in_place_scratch::<usize, T>(
				self.L.nrows(),
				rhs.ncols(),
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::lblt::solve::solve_in_place_with_conj(
			self.L.as_ref(),
			self.B_diag(),
			self.B_subdiag(),
			conj,
			self.P(),
			rhs,
			par,
			stack,
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
	) {
		let mut mem = MemBuffer::new(
			linalg::cholesky::lblt::solve::solve_in_place_scratch::<usize, T>(
				self.L.nrows(),
				rhs.ncols(),
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::lblt::solve::solve_in_place_with_conj(
			self.L(),
			self.B_diag(),
			self.B_subdiag(),
			conj.compose(Conj::Yes),
			self.P(),
			rhs,
			par,
			stack,
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for Lblt<T> {
	#[track_caller]
	fn reconstruct(&self, par: Par<'_>) -> Mat<T> {
		let n = self.L.nrows();
		let mut out = Mat::zeros(n, n);
		let mut mem = MemBuffer::new(
			linalg::cholesky::lblt::reconstruct::reconstruct_scratch::<usize, T>(
				n,
				par.shape(),
			),
		);
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::lblt::reconstruct::reconstruct(
			out.as_mut(),
			self.L(),
			self.B_diag(),
			self.B_subdiag(),
			self.P(),
			par,
			stack,
		);
		make_self_adjoint(out.as_mut());
		out
	}

	#[track_caller]
	fn inverse(&self, par: Par<'_>) -> Mat<T> {
		let n = self.L.nrows();
		let mut out = Mat::zeros(n, n);
		let mut mem =
			MemBuffer::new(linalg::cholesky::lblt::inverse::inverse_scratch::<
				usize,
				T,
			>(n, par.shape()));
		let stack = MemStack::new(&mut mem);
		linalg::cholesky::lblt::inverse::inverse(
			out.as_mut(),
			self.L(),
			self.B_diag(),
			self.B_subdiag(),
			self.P(),
			par,
			stack,
		);
		make_self_adjoint(out.as_mut());
		out
	}
}
impl<T: ComplexField> SolveCore<T> for PartialPivLu<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.nrows() == rhs.nrows(),
		));
		let k = rhs.ncols();
		linalg::lu::partial_pivoting::solve::solve_in_place_with_conj(
			self.L(),
			self.U(),
			self.P(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::lu::partial_pivoting::solve::solve_in_place_scratch::<
					usize,
					T,
				>(self.nrows(), k, par_shape),
			)),
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.ncols() == rhs.nrows(),
		));
		let k = rhs.ncols();
		linalg::lu::partial_pivoting::solve::solve_transpose_in_place_with_conj(
			self.L(),
			self.U(),
			self.P(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::lu::partial_pivoting::solve::solve_transpose_in_place_scratch::<usize, T>(self.nrows(), k, par_shape),
			)),
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for PartialPivLu<T> {
	fn reconstruct(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		let m = self.nrows();
		let n = self.ncols();
		let mut out = Mat::zeros(m, n);
		linalg::lu::partial_pivoting::reconstruct::reconstruct(
			out.as_mut(),
			self.L(),
			self.U(),
			self.P(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::lu::partial_pivoting::reconstruct::reconstruct_scratch::<
					usize,
					T,
				>(m, n, par_shape),
			)),
		);
		out
	}

	#[track_caller]
	fn inverse(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		assert!(self.nrows() == self.ncols());
		let n = self.ncols();
		let mut out = Mat::zeros(n, n);
		linalg::lu::partial_pivoting::inverse::inverse(
			out.as_mut(),
			self.L(),
			self.U(),
			self.P(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::lu::partial_pivoting::inverse::inverse_scratch::<
					usize,
					T,
				>(n, par_shape),
			)),
		);
		out
	}
}
impl<T: ComplexField> SolveCore<T> for FullPivLu<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.nrows() == rhs.nrows(),
		));
		let k = rhs.ncols();
		linalg::lu::full_pivoting::solve::solve_in_place_with_conj(
			self.L(),
			self.U(),
			self.P(),
			self.Q(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::lu::full_pivoting::solve::solve_in_place_scratch::<
					usize,
					T,
				>(self.nrows(), k, par_shape),
			)),
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.ncols() == rhs.nrows(),
		));
		let k = rhs.ncols();
		linalg::lu::full_pivoting::solve::solve_transpose_in_place_with_conj(
			self.L(),
			self.U(),
			self.P(),
			self.Q(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(linalg::lu::full_pivoting::solve::solve_transpose_in_place_scratch::<
				usize,
				T,
			>(self.nrows(), k, par_shape))),
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for FullPivLu<T> {
	fn reconstruct(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		let m = self.nrows();
		let n = self.ncols();
		let mut out = Mat::zeros(m, n);
		linalg::lu::full_pivoting::reconstruct::reconstruct(
			out.as_mut(),
			self.L(),
			self.U(),
			self.P(),
			self.Q(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::lu::full_pivoting::reconstruct::reconstruct_scratch::<
					usize,
					T,
				>(m, n, par_shape),
			)),
		);
		out
	}

	#[track_caller]
	fn inverse(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		assert!(self.nrows() == self.ncols());
		let n = self.ncols();
		let mut out = Mat::zeros(n, n);
		linalg::lu::full_pivoting::inverse::inverse(
			out.as_mut(),
			self.L(),
			self.U(),
			self.P(),
			self.Q(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::lu::full_pivoting::inverse::inverse_scratch::<usize, T>(
					n, par_shape,
				),
			)),
		);
		out
	}
}
impl<T: ComplexField> SolveCore<T> for Qr<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.nrows() == rhs.nrows(),
		));
		let n = self.nrows();
		let block_size = self.Q_coeff().nrows();
		let k = rhs.ncols();
		linalg::qr::no_pivoting::solve::solve_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::no_pivoting::solve::solve_in_place_scratch::<T>(
					n, block_size, k, par_shape,
				),
			)),
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.ncols() == rhs.nrows(),
		));
		let n = self.nrows();
		let block_size = self.Q_coeff().nrows();
		let k = rhs.ncols();
		linalg::qr::no_pivoting::solve::solve_transpose_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::no_pivoting::solve::solve_transpose_in_place_scratch::<T>(n, block_size, k, par_shape),
			)),
		);
	}
}
impl<T: ComplexField> SolveLstsqCore<T> for Qr<T> {
	#[track_caller]
	fn solve_lstsq_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == rhs.nrows(),
			self.nrows() >= self.ncols(),
		));
		let m = self.nrows();
		let n = self.ncols();
		let block_size = self.Q_coeff().nrows();
		let k = rhs.ncols();
		linalg::qr::no_pivoting::solve::solve_lstsq_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::no_pivoting::solve::solve_lstsq_in_place_scratch::<T>(
					m, n, block_size, k, par_shape,
				),
			)),
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for Qr<T> {
	fn reconstruct(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		let m = self.nrows();
		let n = self.ncols();
		let block_size = self.Q_coeff().nrows();
		let mut out = Mat::zeros(m, n);
		linalg::qr::no_pivoting::reconstruct::reconstruct(
			out.as_mut(),
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::no_pivoting::reconstruct::reconstruct_scratch::<T>(
					m, n, block_size, par_shape,
				),
			)),
		);
		out
	}

	fn inverse(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		assert!(self.nrows() == self.ncols());
		let n = self.ncols();
		let block_size = self.Q_coeff().nrows();
		let mut out = Mat::zeros(n, n);
		linalg::qr::no_pivoting::inverse::inverse(
			out.as_mut(),
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::no_pivoting::inverse::inverse_scratch::<T>(
					n, block_size, par_shape,
				),
			)),
		);
		out
	}
}
impl<T: ComplexField> SolveCore<T> for ColPivQr<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.nrows() == rhs.nrows(),
		));
		let n = self.nrows();
		let block_size = self.Q_coeff().nrows();
		let k = rhs.ncols();
		linalg::qr::col_pivoting::solve::solve_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			self.P(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::col_pivoting::solve::solve_in_place_scratch::<
					usize,
					T,
				>(n, block_size, k, par_shape),
			)),
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == self.ncols(),
			self.ncols() == rhs.nrows(),
		));
		let n = self.nrows();
		let block_size = self.Q_coeff().nrows();
		let k = rhs.ncols();
		linalg::qr::col_pivoting::solve::solve_transpose_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			self.P(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(linalg::qr::col_pivoting::solve::solve_transpose_in_place_scratch::<
				usize,
				T,
			>(n, block_size, k, par_shape))),
		);
	}
}
impl<T: ComplexField> SolveLstsqCore<T> for ColPivQr<T> {
	#[track_caller]
	fn solve_lstsq_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		let par_shape = par.shape();
		assert!(all(
			self.nrows() == rhs.nrows(),
			self.nrows() >= self.ncols(),
		));
		let m = self.nrows();
		let n = self.ncols();
		let block_size = self.Q_coeff().nrows();
		let k = rhs.ncols();
		linalg::qr::col_pivoting::solve::solve_lstsq_in_place_with_conj(
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			self.P(),
			conj,
			rhs,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::col_pivoting::solve::solve_lstsq_in_place_scratch::<
					usize,
					T,
				>(m, n, block_size, k, par_shape),
			)),
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for ColPivQr<T> {
	fn reconstruct(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		let m = self.nrows();
		let n = self.ncols();
		let block_size = self.Q_coeff().nrows();
		let mut out = Mat::zeros(m, n);
		linalg::qr::col_pivoting::reconstruct::reconstruct(
			out.as_mut(),
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			self.P(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::col_pivoting::reconstruct::reconstruct_scratch::<
					usize,
					T,
				>(m, n, block_size, par_shape),
			)),
		);
		out
	}

	fn inverse(&self, mut par: Par<'_>) -> Mat<T> {
		let par_shape = par.shape();
		assert!(self.nrows() == self.ncols());
		let n = self.ncols();
		let block_size = self.Q_coeff().nrows();
		let mut out = Mat::zeros(n, n);
		linalg::qr::col_pivoting::inverse::inverse(
			out.as_mut(),
			self.Q_basis(),
			self.Q_coeff(),
			self.R(),
			self.P(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				linalg::qr::col_pivoting::inverse::inverse_scratch::<usize, T>(
					n, block_size, par_shape,
				),
			)),
		);
		out
	}
}
impl<T: ComplexField> SolveCore<T> for Svd<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		assert!(all(
			self.nrows() == self.ncols(),
			self.nrows() == rhs.nrows(),
		));
		let mut rhs = rhs;
		let n = self.nrows();
		let k = rhs.ncols();
		let mut tmp = Mat::zeros(n, k);
		linalg::matmul::matmul_with_conj(
			tmp.as_mut(),
			Accum::Replace,
			self.U().transpose(),
			conj.compose(Conj::Yes),
			rhs.as_ref(),
			Conj::No,
			one(),
			par.reborrow(),
		);
		for j in 0..k {
			for i in 0..n {
				let s = recip(&real(&self.S()[i]));
				tmp[(i, j)] = mul_real(&tmp[(i, j)], &s);
			}
		}
		linalg::matmul::matmul_with_conj(
			rhs.as_mut(),
			Accum::Replace,
			self.V(),
			conj,
			tmp.as_ref(),
			Conj::No,
			one(),
			par,
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		assert!(all(
			self.nrows() == self.ncols(),
			self.ncols() == rhs.nrows(),
		));
		let mut rhs = rhs;
		let n = self.nrows();
		let k = rhs.ncols();
		let mut tmp = Mat::zeros(n, k);
		linalg::matmul::matmul_with_conj(
			tmp.as_mut(),
			Accum::Replace,
			self.V().transpose(),
			conj,
			rhs.as_ref(),
			Conj::No,
			one(),
			par.reborrow(),
		);
		for j in 0..k {
			for i in 0..n {
				let s = recip(&real(&self.S()[i]));
				tmp[(i, j)] = mul_real(&tmp[(i, j)], &s);
			}
		}
		linalg::matmul::matmul_with_conj(
			rhs.as_mut(),
			Accum::Replace,
			self.U(),
			conj.compose(Conj::Yes),
			tmp.as_ref(),
			Conj::No,
			one(),
			par,
		);
	}
}
impl<T: ComplexField> SolveLstsqCore<T> for Svd<T> {
	#[track_caller]
	fn solve_lstsq_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		assert!(all(
			self.nrows() == rhs.nrows(),
			self.nrows() >= self.ncols(),
		));
		let m = self.nrows();
		let n = self.ncols();
		let size = Ord::min(m, n);
		let U = self.U().get(.., ..size);
		let V = self.V().get(.., ..size);
		let k = rhs.ncols();
		let mut tmp = Mat::zeros(size, k);
		linalg::matmul::matmul_with_conj(
			tmp.as_mut(),
			Accum::Replace,
			U.transpose(),
			conj.compose(Conj::Yes),
			rhs.as_ref(),
			Conj::No,
			one(),
			par.reborrow(),
		);
		for j in 0..k {
			for i in 0..size {
				let s = real(&self.S()[i]);
				// a zero direction contributes nothing; its reciprocal would
				// turn a zero projection into NaN
				tmp[(i, j)] = if s == zero() {
					zero()
				} else {
					mul_real(&tmp[(i, j)], &s.recip())
				};
			}
		}
		linalg::matmul::matmul_with_conj(
			rhs.get_mut(..size, ..),
			Accum::Replace,
			V,
			conj,
			tmp.as_ref(),
			Conj::No,
			one(),
			par,
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for Svd<T> {
	fn reconstruct(&self, par: Par<'_>) -> Mat<T> {
		let m = self.nrows();
		let n = self.ncols();
		let size = Ord::min(m, n);
		let U = self.U().get(.., ..size);
		let V = self.V().get(.., ..size);
		let S = self.S();
		let mut UxS = Mat::zeros(m, size);
		for j in 0..size {
			let s = real(&S[j]);
			for i in 0..m {
				UxS[(i, j)] = mul_real(&U[(i, j)], &s);
			}
		}
		let mut out = Mat::zeros(m, n);
		linalg::matmul::matmul(
			out.as_mut(),
			Accum::Replace,
			UxS.as_ref(),
			V.adjoint(),
			one(),
			par,
		);
		out
	}

	#[track_caller]
	fn inverse(&self, par: Par<'_>) -> Mat<T> {
		assert!(self.nrows() == self.ncols());
		let n = self.nrows();
		let U = self.U();
		let V = self.V();
		let S = self.S();
		let mut VxS = Mat::zeros(n, n);
		for j in 0..n {
			let s = recip(&real(&S[j]));
			for i in 0..n {
				VxS[(i, j)] = mul_real(&V[(i, j)], &s);
			}
		}
		let mut out = Mat::zeros(n, n);
		linalg::matmul::matmul(
			out.as_mut(),
			Accum::Replace,
			VxS.as_ref(),
			U.adjoint(),
			one(),
			par,
		);
		out
	}
}
impl<T: ComplexField> SolveCore<T> for SelfAdjointEigen<T> {
	#[track_caller]
	fn solve_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		assert!(all(
			self.nrows() == self.ncols(),
			self.nrows() == rhs.nrows(),
		));
		let mut rhs = rhs;
		let n = self.nrows();
		let k = rhs.ncols();
		let mut tmp = Mat::zeros(n, k);
		linalg::matmul::matmul_with_conj(
			tmp.as_mut(),
			Accum::Replace,
			self.U().transpose(),
			conj.compose(Conj::Yes),
			rhs.as_ref(),
			Conj::No,
			one(),
			par.reborrow(),
		);
		for j in 0..k {
			for i in 0..n {
				let s = recip(&real(&self.S()[i]));
				tmp[(i, j)] = mul_real(&tmp[(i, j)], &s);
			}
		}
		linalg::matmul::matmul_with_conj(
			rhs.as_mut(),
			Accum::Replace,
			self.U(),
			conj,
			tmp.as_ref(),
			Conj::No,
			one(),
			par,
		);
	}

	#[track_caller]
	fn solve_transpose_in_place_with_conj(
		&self,
		conj: Conj,
		rhs: MatMut<'_, T>,
		mut par: Par<'_>,
	) {
		assert!(all(
			self.nrows() == self.ncols(),
			self.ncols() == rhs.nrows(),
		));
		let mut rhs = rhs;
		let n = self.nrows();
		let k = rhs.ncols();
		let mut tmp = Mat::zeros(n, k);
		linalg::matmul::matmul_with_conj(
			tmp.as_mut(),
			Accum::Replace,
			self.U().transpose(),
			conj,
			rhs.as_ref(),
			Conj::No,
			one(),
			par.reborrow(),
		);
		for j in 0..k {
			for i in 0..n {
				let s = recip(&real(&self.S()[i]));
				tmp[(i, j)] = mul_real(&tmp[(i, j)], &s);
			}
		}
		linalg::matmul::matmul_with_conj(
			rhs.as_mut(),
			Accum::Replace,
			self.U(),
			conj.compose(Conj::Yes),
			tmp.as_ref(),
			Conj::No,
			one(),
			par,
		);
	}
}
impl<T: ComplexField> DenseSolveCore<T> for SelfAdjointEigen<T> {
	fn reconstruct(&self, par: Par<'_>) -> Mat<T> {
		let m = self.nrows();
		let n = self.ncols();
		let size = Ord::min(m, n);
		let U = self.U().get(.., ..size);
		let V = self.U().get(.., ..size);
		let S = self.S();
		let mut UxS = Mat::zeros(m, size);
		for j in 0..size {
			let s = real(&S[j]);
			for i in 0..m {
				UxS[(i, j)] = mul_real(&U[(i, j)], &s);
			}
		}
		let mut out = Mat::zeros(m, n);
		linalg::matmul::matmul(
			out.as_mut(),
			Accum::Replace,
			UxS.as_ref(),
			V.adjoint(),
			one(),
			par,
		);
		out
	}

	fn inverse(&self, par: Par<'_>) -> Mat<T> {
		assert!(self.nrows() == self.ncols());
		let n = self.nrows();
		let U = self.U();
		let V = self.U();
		let S = self.S();
		let mut VxS = Mat::zeros(n, n);
		for j in 0..n {
			let s = recip(&real(&S[j]));
			for i in 0..n {
				VxS[(i, j)] = mul_real(&V[(i, j)], &s);
			}
		}
		let mut out = Mat::zeros(n, n);
		linalg::matmul::matmul(
			out.as_mut(),
			Accum::Replace,
			VxS.as_ref(),
			U.adjoint(),
			one(),
			par,
		);
		out
	}
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::assert;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	#[cfg(feature = "threadteam")]
	#[test]
	fn test_small_tall_qr_four_scalars() {
		fn case<T: ComplexField>(
			make: fn(f64, f64) -> T,
			mag: fn(&T) -> f64,
			eps: f64,
		) {
			crate::team::with_team(4, |mut par| {
				for (m, n, block) in [
					(512, 128, 16),
					(514, 129, 16),
					(512, 256, 16),
					(511, 256, 32),
					(1024, 257, 48),
					(128, 512, 32),
					(256, 256, 32),
				] {
					for kind in 0..if n == 128 { 3 } else { 2 } {
						let a = Mat::from_fn(m, n, |i, j| {
							if kind == 2 || (kind == 1 && j % 11 == 0) {
								zero()
							} else {
								let r = |i, j| {
									((i * 7 + j * 13) % 23) as f64 / 23.0 - 0.5
										+ if i == j { 2.0 } else { 0.0 }
								};
								make(r(i, j), r(j + 3, i + 1))
							}
						});
						// A row-major borrowed input also takes the same owning policy.
						let storage = a.transpose().to_owned();
						let f = Qr::new(storage.transpose(), par.reborrow());
						assert!(f.Q_coeff().nrows() == block);
						let q = f.compute_thin_Q(par.reborrow());
						let diff = &q * f.thin_R() - &a;
						for j in 0..n {
							for i in 0..m {
								assert!(
									mag(&diff[(i, j)]) <= eps * (m + n) as f64
								);
							}
						}
						let k = m.min(n);
						let orth = q.adjoint() * &q - Mat::<T>::identity(k, k);
						for j in 0..k {
							for i in 0..k {
								assert!(
									mag(&orth[(i, j)]) <= eps * (m + n) as f64
								);
							}
						}
						if m == 514 && kind == 0 {
							let repeated = f.compute_thin_Q(par.reborrow());
							let diff = &q - repeated;
							for j in 0..k {
								for i in 0..m {
									assert!(mag(&diff[(i, j)]) == 0.0);
								}
							}
						}
					}
				}
			});
		}
		case::<f64>(|r, _| r, |x| x.abs(), 2e-14);
		case::<f32>(|r, _| r as f32, |x| x.abs() as f64, 1e-5);
		case::<crate::c64>(crate::c64::new, |x| x.norm(), 2e-14);
		case::<crate::c32>(
			|r, i| crate::c32::new(r as f32, i as f32),
			|x| x.norm() as f64,
			1e-5,
		);
	}

	/// the shapes the owning `PartialPivLu` tests run: empty, degenerate, square, tall, wide, and
	/// pairs whose two factor blocks need a different number of elements, so reuse, reallocation
	/// and the padding of both strides are all exercised
	const LU_SHAPES: [(usize, usize); 10] = [
		(0, 0),
		(1, 0),
		(0, 1),
		(1, 1),
		(17, 17),
		(100, 100),
		(130, 70),
		(70, 130),
		(257, 33),
		(33, 257),
	];

	/// `PartialPivLu::new` copies and splits on its `par` (#191): the factors and the permutation
	/// must be the serial copy and split of the same `lu_in_place`, bit for bit, for square, tall
	/// and wide shapes, column-major and row-major inputs, a conjugated input (the serial copy) and
	/// teams of 1, 3 and 8 (column ranges that do not divide the width).
	#[test]
	fn partial_piv_lu_new_matches_the_serial_split() {
		let rng = &mut StdRng::seed_from_u64(0x5917);
		for (m, n) in LU_SHAPES {
			let A = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			let At = A.transpose().to_owned();
			let row_major = At.transpose();
			// the reference: the serial copy, the factorization, the serial split
			let reference = |A: MatRef<'_, c64>| {
				let mut LU = A.to_owned();
				let mut fwd = vec![0usize; m];
				let mut bwd = vec![0usize; m];
				linalg::lu::partial_pivoting::factor::lu_in_place(
					LU.as_mut(),
					&mut fwd,
					&mut bwd,
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<usize, c64>(
						m,
						n,
						Par::Seq.shape(),
						default(),
					))),
					default(),
				);
				let (L, U) = split_LU(LU);
				(L, U, fwd)
			};
			let bits = |M: MatRef<'_, c64>| -> Vec<(u64, u64)> {
				(0..M.ncols())
					.flat_map(|j| (0..M.nrows()).map(move |i| (i, j)))
					.map(|(i, j)| {
						(M[(i, j)].re.to_bits(), M[(i, j)].im.to_bits())
					})
					.collect()
			};
			for (label, src) in
				[("col-major", A.as_ref()), ("row-major", row_major)]
			{
				let (L_ref, U_ref, p_ref) = reference(src);
				for width in [1usize, 3, 8] {
					crate::team::with_team(width, |par| {
						let lu = PartialPivLu::new(src, par);
						assert!(
							lu.L().shape() == L_ref.shape(),
							"{label} {m}x{n} width={width}: L shape"
						);
						assert!(
							lu.U().shape() == U_ref.shape(),
							"{label} {m}x{n} width={width}: U shape"
						);
						assert!(
							bits(lu.L()) == bits(L_ref.as_ref()),
							"{label} {m}x{n} width={width}: L bits"
						);
						assert!(
							bits(lu.U()) == bits(U_ref.as_ref()),
							"{label} {m}x{n} width={width}: U bits"
						);
						assert!(
							lu.P().arrays().0 == &p_ref[..],
							"{label} {m}x{n} width={width}: permutation"
						);
					});
				}
			}
			// a conjugated input takes the serial copy; its factors are those of the conjugate
			let conj = A.conjugate();
			let (L_ref, U_ref, _) =
				reference(A.conjugate().to_owned().as_ref());
			crate::team::with_team(3, |par| {
				let lu = PartialPivLu::new(conj, par);
				assert!(
					bits(lu.L()) == bits(L_ref.as_ref()),
					"conjugate {m}x{n}: L bits"
				);
				assert!(
					bits(lu.U()) == bits(U_ref.as_ref()),
					"conjugate {m}x{n}: U bits"
				);
			});
		}
	}
	/// The elements of `M` as raw bytes, in visit order: bit identity, which `PartialEq` is not
	/// (`-0.0 == 0.0` holds and `NaN != NaN` holds, so neither would see the difference these tests
	/// are about).
	fn digest<T: ComplexField>(M: MatRef<'_, T>) -> Vec<u8> {
		let mut out = Vec::with_capacity(
			M.nrows() * M.ncols() * core::mem::size_of::<T>(),
		);
		for j in 0..M.ncols() {
			for i in 0..M.nrows() {
				let v = M[(i, j)].clone();
				// SAFETY: `v` is an initialised `T`, so its bytes are readable
				out.extend_from_slice(unsafe {
					core::slice::from_raw_parts(
						core::ptr::addr_of!(v) as *const u8,
						core::mem::size_of::<T>(),
					)
				});
			}
		}
		out
	}

	/// where the factor buffer and the two permutation arrays are: what a factorization that reuses
	/// them must not move
	fn addresses<T: ComplexField>(lu: &PartialPivLu<T>) -> [usize; 4] {
		let (fwd, bwd) = lu.P().arrays();
		[
			lu.L().as_ptr() as usize,
			lu.U().as_ptr() as usize,
			fwd.as_ptr() as usize,
			bwd.as_ptr() as usize,
		]
	}

	/// a deterministic value, off the diagonal for a pivot worth choosing
	fn lu_value(i: usize, j: usize) -> f64 {
		((i * 7 + j * 13) % 23) as f64 / 23.0 - 0.5
			+ if i == j { 1.5 } else { 0.0 }
	}

	/// `PartialPivLu::factor_into` keeps the factor buffer and the permutation arrays, and says
	/// that reusing them changes no bit: for square, tall and wide shapes, column-major and
	/// row-major input, the three element sizes `padded_col_stride` rounds differently (4, 8 and 16
	/// bytes) and a team of three, the factors, the permutation and the solve must be
	/// `PartialPivLu::new`'s for that matrix, at unchanged addresses. `empty()` + `factor_into` (the
	/// buffer-first route) and `new` must agree as well, which is what one code path means.
	#[test]
	fn partial_piv_lu_factor_into_reuses_the_factors() {
		fn case<T: ComplexField>(
			make: fn(usize, usize) -> T,
			shapes: &[(usize, usize)],
		) {
			for &(m, n) in shapes {
				// two matrices of the same shape: the first sizes the buffer, the second must
				// arrive at the bits `new` gives it
				let A = Mat::<T>::from_fn(m, n, |i, j| make(i + 1, j + 1));
				let B = Mat::<T>::from_fn(m, n, |i, j| make(i + 7, j * 3 + 2));
				let rhs = Mat::<T>::from_fn(Ord::min(m, n), 3, |i, j| {
					make(i + 2, j + 11)
				});
				let Bt = B.transpose().to_owned();
				let B_row_major = Bt.transpose();
				for (label, src) in
					[("col-major", B.as_ref()), ("row-major", B_row_major)]
				{
					let want = PartialPivLu::new(src, Par::Seq);
					crate::team::with_team(3, |mut par| {
						let mut fresh = PartialPivLu::<T>::empty();
						assert!(
							all(
								fresh.nrows() == 0,
								fresh.ncols() == 0,
								fresh.P().len() == 0,
							),
							"{label} {m}x{n}: empty"
						);
						fresh.factor_into(src, par.reborrow());
						assert!(
							digest(fresh.L()) == digest(want.L()),
							"{label} {m}x{n} empty: L bits"
						);
						assert!(
							digest(fresh.U()) == digest(want.U()),
							"{label} {m}x{n} empty: U bits"
						);
						assert!(
							fresh.P().arrays() == want.P().arrays(),
							"{label} {m}x{n} empty: P"
						);
						// a factorization into storage that is already resident: same bits,
						// same addresses
						let mut reused =
							PartialPivLu::new(A.as_ref(), par.reborrow());
						let before = addresses(&reused);
						reused.factor_into(src, par.reborrow());
						assert!(
							addresses(&reused) == before,
							"{label} {m}x{n} reuse: the buffer moved"
						);
						assert!(
							digest(reused.L()) == digest(want.L()),
							"{label} {m}x{n} reuse: L bits"
						);
						assert!(
							digest(reused.U()) == digest(want.U()),
							"{label} {m}x{n} reuse: U bits"
						);
						assert!(
							reused.P().arrays() == want.P().arrays(),
							"{label} {m}x{n} reuse: P"
						);
						// the reused factors solve like the fresh ones
						if m == n && m > 0 {
							let mut got = rhs.clone();
							reused.solve_in_place_with_conj(
								Conj::No,
								got.as_mut(),
								par.reborrow(),
							);
							let mut expected = rhs.clone();
							want.solve_in_place_with_conj(
								Conj::No,
								expected.as_mut(),
								par.reborrow(),
							);
							assert!(
								digest(got.as_ref())
									== digest(expected.as_ref()),
								"{label} {m}x{n} reuse: solve"
							);
						}
					});
				}
			}
		}
		case::<f64>(lu_value, &LU_SHAPES);
		case::<c64>(
			|i, j| c64::new(lu_value(i, j), lu_value(j + 3, i + 1)),
			&LU_SHAPES,
		);
		// the 4-byte element, the third padding class: a square, a tall and a wide shape
		case::<f32>(
			|i, j| lu_value(i, j) as f32,
			&[(17, 17), (130, 70), (70, 130)],
		);
	}

	/// The reuse rule of the `factor_into` doc comment in both directions: a matrix that needs no
	/// more elements keeps the factor buffer, one whose row count does not grow keeps the
	/// permutation arrays, and a matrix that needs more reallocates and is still exact.
	///
	/// A reused buffer keeps its base even when the shape changes; the `L`/`U` *blocks* sit at
	/// offsets that a different shape moves, which is the other test's assertion (there the shape
	/// is fixed).
	#[test]
	fn partial_piv_lu_factor_into_regrows_the_buffer() {
		// `factor_len`: 100x100 = 20000, 70x130 = 14400, 130x70 = 14280, 33x257 = 10440
		for ((fm, fn_), (tm, tn), buffer_kept, perms_kept) in [
			((100usize, 100usize), (70usize, 130usize), true, true),
			((70, 130), (130, 70), true, false),
			((33, 257), (130, 70), false, false),
		] {
			let A = Mat::<c64>::from_fn(fm, fn_, |i, j| {
				c64::new(lu_value(i, j), lu_value(j + 3, i + 1))
			});
			let B = Mat::<c64>::from_fn(tm, tn, |i, j| {
				c64::new(lu_value(i + 1, j + 5), lu_value(j + 2, i))
			});
			let want = PartialPivLu::new(B.as_ref(), Par::Seq);
			let mut lu = PartialPivLu::new(A.as_ref(), Par::Seq);
			let before = lu.factors.row_capacity();
			let base = lu.L().as_ptr() as usize;
			let perms = addresses(&lu);
			lu.factor_into(B.as_ref(), Par::Seq);
			assert!(
				digest(lu.L()) == digest(want.L()),
				"{fm}x{fn_} -> {tm}x{tn}: L bits"
			);
			assert!(
				digest(lu.U()) == digest(want.U()),
				"{fm}x{fn_} -> {tm}x{tn}: U bits"
			);
			assert!(
				lu.P().arrays() == want.P().arrays(),
				"{fm}x{fn_} -> {tm}x{tn}: P"
			);
			// the buffer always holds the elements the new factorization needs, and it grows
			// only when it has to
			assert!(
				lu.factors.row_capacity()
					>= PartialPivLu::<c64>::factor_len(tm, tn),
				"{fm}x{fn_} -> {tm}x{tn}: buffer too small"
			);
			if buffer_kept {
				assert!(
					all(
						lu.factors.row_capacity() == before,
						lu.L().as_ptr() as usize == base,
					),
					"{fm}x{fn_} -> {tm}x{tn}: the buffer moved"
				);
			} else {
				assert!(
					lu.factors.row_capacity() > before,
					"{fm}x{fn_} -> {tm}x{tn}: the buffer did not grow"
				);
			}
			if perms_kept {
				assert!(
					addresses(&lu)[2..] == perms[2..],
					"{fm}x{fn_} -> {tm}x{tn}: the permutation moved"
				);
			}
		}
		// a chain, not just one transition: the buffer grows, the permutation arrays shrink and
		// then have to grow again, and the factorization that follows either one is still exact
		let (a, b, c) = (
			Mat::<c64>::from_fn(130, 70, |i, j| {
				c64::new(lu_value(i, j), lu_value(j, i))
			}),
			Mat::<c64>::from_fn(33, 257, |i, j| {
				c64::new(lu_value(i + 2, j), lu_value(i, j + 4))
			}),
			Mat::<c64>::from_fn(130, 70, |i, j| {
				c64::new(lu_value(i + 9, j + 1), lu_value(j, i + 6))
			}),
		);
		let mut lu = PartialPivLu::new(a.as_ref(), Par::Seq);
		for (label, src) in [
			("130x70 -> 33x257", b.as_ref()),
			("33x257 -> 130x70", c.as_ref()),
		] {
			let want = PartialPivLu::new(src, Par::Seq);
			lu.factor_into(src, Par::Seq);
			assert!(
				digest(lu.L()) == digest(want.L()),
				"{label} chain: L bits"
			);
			assert!(
				digest(lu.U()) == digest(want.U()),
				"{label} chain: U bits"
			);
			assert!(lu.P().arrays() == want.P().arrays(), "{label} chain: P");
		}
	}

	#[track_caller]
	fn test_solver(A: MatRef<'_, c64>, A_dec: impl SolveCore<c64>) {
		#[track_caller]
		fn test_solver_imp(A: MatRef<'_, c64>, A_dec: &dyn SolveCore<c64>) {
			let rng = &mut StdRng::seed_from_u64(0xC0FFEE);
			let n = A.nrows();
			let approx_eq = CwiseMat(ApproxEq::eps() * 128.0 * (n as f64));
			let k = 3;
			let R = &CwiseMatDistribution {
				nrows: n,
				ncols: k,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			let L = &CwiseMatDistribution {
				nrows: k,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			assert!(A * A_dec.solve(R, Par::Seq) ~ R);
			assert!(A.conjugate() * A_dec.solve_conjugate(R, Par::Seq) ~ R);
			assert!(A.transpose() * A_dec.solve_transpose(R, Par::Seq) ~ R);
			assert!(A.adjoint() * A_dec.solve_adjoint(R, Par::Seq) ~ R);
			assert!(A_dec.rsolve(L, Par::Seq) * A ~ L);
			assert!(A_dec.rsolve_conjugate(L, Par::Seq) * A.conjugate() ~ L);
			assert!(A_dec.rsolve_transpose(L, Par::Seq) * A.transpose() ~ L);
			assert!(A_dec.rsolve_adjoint(L, Par::Seq) * A.adjoint() ~ L);
		}
		test_solver_imp(A, &A_dec)
	}
	#[test]
	fn test_all_solvers() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 50;
		let A = &CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: ComplexDistribution::new(StandardNormal, StandardNormal),
		}
		.rand::<Mat<c64>>(rng);
		let A = A.rb();
		test_solver(A, A.partial_piv_lu(Par::Seq));
		test_solver(A, A.full_piv_lu(Par::Seq));
		test_solver(A, A.qr(Par::Seq));
		test_solver(A, A.col_piv_qr(Par::Seq));
		test_solver(A, A.svd(Par::Seq).unwrap());
		{
			let A = &(A * A.adjoint());
			let A = A.rb();
			test_solver(A, A.llt(Side::Lower, Par::Seq).unwrap());
			test_solver(A, A.ldlt(Side::Lower, Par::Seq).unwrap());
		}
		{
			let A = &(A + A.adjoint());
			let A = A.rb();
			test_solver(A, A.lblt(Side::Lower, Par::Seq));
			test_solver(
				A,
				A.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap(),
			);
		}
	}
	#[test]
	fn test_eigen_cplx() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 50;
		let A = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: ComplexDistribution::new(StandardNormal, StandardNormal),
		}
		.rand::<Mat<c64>>(rng);
		let n = A.nrows();
		let approx_eq = CwiseMat(ApproxEq::eps() * 128.0 * (n as f64));
		{
			let evd = A.eigen(Par::Seq).unwrap();
			let e = A.eigenvalues(Par::Seq).unwrap();
			assert!(& A * evd.U() ~ evd.U() * evd.S());
			assert!(evd.S().column_vector() ~ ColRef::from_slice(& e));
		}
		{
			let evd = A.conjugate().eigen(Par::Seq).unwrap();
			let e = A.conjugate().eigenvalues(Par::Seq).unwrap();
			assert!(A.conjugate() * evd.U() ~ evd.U() * evd.S());
			assert!(evd.S().column_vector() ~ ColRef::from_slice(& e));
		}
	}
	#[test]
	fn test_geigen_cplx() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 50;
		let A = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: ComplexDistribution::new(StandardNormal, StandardNormal),
		}
		.rand::<Mat<c64>>(rng);
		let B = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: ComplexDistribution::new(StandardNormal, StandardNormal),
		}
		.rand::<Mat<c64>>(rng);
		let n = A.nrows();
		let approx_eq = CwiseMat(ApproxEq::eps() * 128.0 * (n as f64));
		{
			let evd = A.generalized_eigen(&B, Par::Seq).unwrap();
			let e = zip!(evd.S_a(), evd.S_b()).map(|unzip!(a, b)| a / b);
			assert!(& A * evd.U() ~ & B * evd.U() * e);
		}
		{
			let evd = A
				.conjugate()
				.generalized_eigen(B.conjugate(), Par::Seq)
				.unwrap();
			let e = zip!(evd.S_a(), evd.S_b()).map(|unzip!(a, b)| a / b);
			assert!(A.conjugate() * evd.U() ~ B.conjugate() * evd.U() * e);
		}
	}
	#[test]
	fn test_eigen_real() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 50;
		let A = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let n = A.nrows();
		let approx_eq = CwiseMat(ApproxEq::eps() * 128.0 * (n as f64));
		let evd = A.eigen(Par::Seq).unwrap();
		let e = A.eigenvalues(Par::Seq).unwrap();
		let A = Mat::from_fn(A.nrows(), A.ncols(), |i, j| c64::from(A[(i, j)]));
		assert!(& A * evd.U() ~ evd.U() * evd.S());
		assert!(evd.S().column_vector() ~ ColRef::from_slice(& e));
	}
	#[test]
	fn test_geigen_real() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 50;
		let A = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let B = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: StandardNormal,
		}
		.rand::<Mat<f64>>(rng);
		let n = A.nrows();
		let approx_eq = CwiseMat(ApproxEq::eps() * 128.0 * (n as f64));
		let Ac = zip!(&A).map(|unzip!(x)| c64::new(*x, 0.0));
		let Bc = zip!(&B).map(|unzip!(x)| c64::new(*x, 0.0));
		{
			let evd = A.generalized_eigen(&B, Par::Seq).unwrap();
			let e = zip!(evd.S_a(), evd.S_b()).map(|unzip!(a, b)| a / b);
			assert!(& Ac * evd.U() ~ & Bc * evd.U() * e);
		}
	}
	#[test]
	fn test_svd_solver_for_rectangular_matrix() {
		#[rustfmt::skip]
        let A = crate::mat![
            [4., 5., 7.], [8., 8., 2.], [4., 0., 9.], [2., 6., 2.], [0., 6., 0.],
        ];
		#[rustfmt::skip]
        let B = crate::mat![
            [105., 49.], [98., 54.], [113., 35.], [46., 34.], [12., 24.],
        ];
		#[rustfmt::skip]
        let X_true = crate::mat![[8., 2.], [2., 4.], [9., 3.],];
		let approx_eq = CwiseMat(ApproxEq::eps() * 128.0 * (A.nrows() as f64));
		let svd = A.svd(Par::Seq).unwrap();
		let mut X = B.cloned();
		svd.solve_lstsq_in_place_with_conj(
			crate::Conj::No,
			X.as_mat_mut(),
			Par::Seq,
		);
		assert!(X.get(..X_true.nrows(),..) ~ X_true);
	}

	#[test]
	fn codeberg_295() {
		let a = mat![[1e16, -1e15, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
		let b = mat![[0.0], [0.0], [0.0]];
		let x = a.qr(Par::Seq).solve_lstsq(b.as_ref(), Par::Seq);
		assert!(!x.has_nan());
	}

	#[test]
	fn svd_lstsq_rank_deficient() {
		let a = mat![[1.0f64, 0.0], [0.0, 0.0], [0.0, 0.0]];
		let b = mat![[2.0f64], [0.0], [0.0]];
		let svd = a.svd(Par::Seq).unwrap();
		let x = svd.solve_lstsq(b.as_ref(), Par::Seq);
		let reference = svd.pseudoinverse(Par::Seq) * &b;
		assert!(!x.has_nan());
		let err = &x - &reference;
		assert!(err.norm_max() < 1e-12);
		assert_eq!(x[(0, 0)], 2.0);
		assert_eq!(x[(1, 0)], 0.0);
	}
}

#[cfg(test)]
#[path = "tests/lapack_lstsq.rs"]
mod lapack;

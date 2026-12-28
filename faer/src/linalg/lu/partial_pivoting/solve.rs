use crate::assert;
use crate::internal_prelude::*;
use crate::perm::{permute_rows_in_place, permute_rows_in_place_scratch};
pub fn solve_in_place_scratch<I: Index, T: ComplexField>(
	LU_dim: usize,
	rhs_ncols: usize,
	par: ParShape,
) -> StackReq {
	_ = par;
	permute_rows_in_place_scratch::<I, T>(LU_dim, rhs_ncols)
}
pub fn solve_transpose_in_place_scratch<I: Index, T: ComplexField>(
	LU_dim: usize,
	rhs_ncols: usize,
	par: ParShape,
) -> StackReq {
	_ = par;
	permute_rows_in_place_scratch::<I, T>(LU_dim, rhs_ncols)
}
/// Solves $A X = B$ into `out` given $P A = L U$, preserving `rhs`.
///
/// The factors can share the packed matrix written by
/// [`lu_in_place`](super::factor::lu_in_place). The diagonal of $L$ is
/// implicitly one. The factorization must be square and nonsingular.
///
/// This writes $P B$ directly into `out` before the triangular solves.
/// It requires no caller scratch. If the input may be overwritten, see
/// [`solve_in_place`].
///
/// # Examples
///
/// ```
/// use colmat::dyn_stack::{MemBuffer, MemStack};
/// use colmat::linalg::lu::partial_pivoting::factor::{
///     lu_in_place, lu_in_place_scratch,
/// };
/// use colmat::linalg::lu::partial_pivoting::solve::solve_into;
/// use colmat::{Mat, Par, ParShape};
///
/// let a = colmat::mat![[2.0_f64, 1.0], [1.0, 3.0]];
/// let mut lu = a.clone();
/// let mut perm = [0_usize; 2];
/// let mut perm_inv = [0_usize; 2];
/// let mut mem = MemBuffer::new(lu_in_place_scratch::<usize, f64>(
///     2,
///     2,
///     ParShape::Seq,
///     Default::default(),
/// ));
/// let (_, row_perm) = lu_in_place(
///     lu.as_mut(),
///     &mut perm,
///     &mut perm_inv,
///     Par::Seq,
///     MemStack::new(&mut mem),
///     Default::default(),
/// );
/// let rhs = colmat::mat![[3.0_f64], [4.0]];
/// let mut x = Mat::<f64>::zeros(2, 1);
/// solve_into(
///     x.as_mut(),
///     lu.as_ref(),
///     lu.as_ref(),
///     row_perm,
///     rhs.as_ref(),
///     Par::Seq,
/// );
/// assert!((x[(0, 0)] - 1.0).abs() < 1e-12);
/// assert!((x[(1, 0)] - 1.0).abs() < 1e-12);
/// ```
///
/// # Panics
///
/// Panics unless both factors are square with the same order, the row
/// permutation and both row counts match that order, and `out` and `rhs`
/// have the same number of columns.
#[track_caller]
pub fn solve_into<I: Index, T: ComplexField, C: Conjugate<Canonical = T>>(
	out: MatMut<'_, T>,
	L: MatRef<'_, C>,
	U: MatRef<'_, C>,
	row_perm: PermRef<'_, I>,
	rhs: MatRef<'_, T>,
	par: Par,
) {
	let n = L.nrows();
	assert!(all(
		L.ncols() == n,
		U.nrows() == n,
		U.ncols() == n,
		row_perm.len() == n,
		rhs.nrows() == n,
		out.nrows() == n,
		out.ncols() == rhs.ncols(),
	));
	let mut out = out;
	crate::perm::permute_rows(out.rb_mut(), rhs, row_perm);
	solve_permuted(L.canonical(), U.canonical(), Conj::get::<C>(), out, par);
}

#[track_caller]
pub fn solve_in_place_with_conj<I: Index, T: ComplexField>(
	L: MatRef<'_, T>,
	U: MatRef<'_, T>,
	row_perm: PermRef<'_, I>,
	conj_LU: Conj,
	rhs: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	let n = L.nrows();
	assert!(all(
		L.nrows() == n,
		L.ncols() == n,
		U.nrows() == n,
		U.ncols() == n,
		row_perm.len() == n,
		rhs.nrows() == n,
	));
	let mut rhs = rhs;
	permute_rows_in_place(rhs.rb_mut(), row_perm, stack);
	solve_permuted(L, U, conj_LU, rhs, par);
}

#[inline]
fn solve_permuted<T: ComplexField>(
	L: MatRef<'_, T>,
	U: MatRef<'_, T>,
	conj_LU: Conj,
	mut rhs: MatMut<'_, T>,
	mut par: Par,
) {
	linalg::triangular_solve::solve_unit_lower_triangular_in_place_with_conj(
		L,
		conj_LU,
		rhs.rb_mut(),
		par.reborrow(),
	);
	linalg::triangular_solve::solve_upper_triangular_in_place_with_conj(
		U,
		conj_LU,
		rhs.rb_mut(),
		par,
	);
}
#[track_caller]
pub fn solve_transpose_in_place_with_conj<I: Index, T: ComplexField>(
	L: MatRef<'_, T>,
	U: MatRef<'_, T>,
	row_perm: PermRef<'_, I>,
	conj_LU: Conj,
	rhs: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
) {
	let n = L.nrows();
	assert!(all(
		L.nrows() == n,
		L.ncols() == n,
		U.nrows() == n,
		U.ncols() == n,
		row_perm.len() == n,
		rhs.nrows() == n,
	));
	let mut rhs = rhs;
	linalg::triangular_solve::solve_lower_triangular_in_place_with_conj(
		U.transpose(),
		conj_LU,
		rhs.rb_mut(),
		par.reborrow(),
	);
	linalg::triangular_solve::solve_unit_upper_triangular_in_place_with_conj(
		L.transpose(),
		conj_LU,
		rhs.rb_mut(),
		par,
	);
	permute_rows_in_place(rhs.rb_mut(), row_perm.inverse(), stack);
}
#[track_caller]
pub fn solve_in_place<
	I: Index,
	T: ComplexField,
	C: Conjugate<Canonical = T>,
>(
	L: MatRef<'_, C>,
	U: MatRef<'_, C>,
	row_perm: PermRef<'_, I>,
	rhs: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	solve_in_place_with_conj(
		L.canonical(),
		U.canonical(),
		row_perm,
		Conj::get::<C>(),
		rhs,
		par,
		stack,
	)
}
#[track_caller]
pub fn solve_transpose_in_place<
	I: Index,
	T: ComplexField,
	C: Conjugate<Canonical = T>,
>(
	L: MatRef<'_, C>,
	U: MatRef<'_, C>,
	row_perm: PermRef<'_, I>,
	rhs: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	solve_transpose_in_place_with_conj(
		L.canonical(),
		U.canonical(),
		row_perm,
		Conj::get::<C>(),
		rhs,
		par,
		stack,
	)
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::assert;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use dyn_stack::MemBuffer;
	use linalg::lu::partial_pivoting::*;
	// PA = LU. Use a three-cycle to distinguish P from its inverse, and a non-unit
	// diagonal. Compare against the existing solve, then check the residual.
	fn check_into<T: ComplexField>() {
		let approx_eq = CwiseMat(ApproxEq::<T::Real>::eps());
		let perm = [1_u32, 2, 0];
		let inv = [2_u32, 0, 1];
		let p = PermRef::<u32>::new_checked(&perm, &inv, 3);
		let lu = Mat::from_fn(3, 3, |i, j| {
			from_f64::<T>(
				[[2., 1., -1.], [0.5, 4., 1.], [-0.5, 0.25, 2.]][i][j],
			)
		});
		let a = Mat::from_fn(3, 3, |i, j| {
			from_f64::<T>(
				[[-1., 0.5, 2.75], [2., 1., -1.], [1., 4.5, 0.5]][i][j],
			)
		});
		for k in [0, 1, 17, 65] {
			let b = Mat::from_fn(3, k, |i, j| {
				from_f64::<T>((i + 2 * j % 7) as f64 - 3.)
			});
			let mut expected = b.clone();
			let mut mem = MemBuffer::new(solve_in_place_scratch::<u32, T>(
				3,
				k,
				ParShape::Seq,
			));
			solve_in_place(
				lu.as_ref(),
				lu.as_ref(),
				p,
				expected.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
			);
			let mut x = Mat::from_fn(k, 3, |_, _| nan::<T>());
			solve_into(
				x.transpose_mut(),
				lu.as_ref(),
				lu.as_ref(),
				p,
				b.as_ref(),
				Par::Seq,
			);
			assert!(x.transpose() ~ expected);
			assert!(&a * x.transpose() ~ b);
		}
	}

	#[test]
	fn test_solve_into() {
		let lu = Mat::<f64>::zeros(0, 0);
		let rhs = Mat::<f64>::zeros(0, 3);
		let mut out = rhs.clone();
		let p = PermRef::<usize>::new_checked(&[], &[], 0);
		solve_into(
			out.as_mut(),
			lu.as_ref(),
			lu.as_ref(),
			p,
			rhs.as_ref(),
			Par::Seq,
		);
		check_into::<f32>();
		check_into::<f64>();
		check_into::<c32>();
		check_into::<c64>();
	}

	#[test]
	#[should_panic]
	fn solve_into_rejects_wrong_output_width() {
		let lu = Mat::<f64>::identity(1, 1);
		let mut x = Mat::<f64>::zeros(1, 2);
		let p = PermRef::<usize>::new_checked(&[0], &[0], 1);
		solve_into(
			x.as_mut(),
			lu.as_ref(),
			lu.as_ref(),
			p,
			lu.as_ref(),
			Par::Seq,
		);
	}
	#[test]
	fn test_solve() {
		let rng = &mut StdRng::seed_from_u64(0);
		let n = 50;
		let k = 3;
		let A = CwiseMatDistribution {
			nrows: n,
			ncols: n,
			dist: ComplexDistribution::new(StandardNormal, StandardNormal),
		}
		.rand::<Mat<c64>>(rng);
		let B = CwiseMatDistribution {
			nrows: n,
			ncols: k,
			dist: ComplexDistribution::new(StandardNormal, StandardNormal),
		}
		.rand::<Mat<c64>>(rng);
		let mut LU = A.to_owned();
		let row_perm_fwd = &mut *vec![0usize; n];
		let row_perm_bwd = &mut *vec![0usize; n];
		let row_perm = factor::lu_in_place(
			LU.as_mut(),
			row_perm_fwd,
			row_perm_bwd,
			Par::Seq,
			MemStack::new(&mut {
				MemBuffer::new(factor::lu_in_place_scratch::<usize, c64>(
					n,
					n,
					ParShape::Seq,
					default(),
				))
			}),
			default(),
		)
		.1;
		let approx_eq = CwiseMat(ApproxEq::eps() * 8.0 * (n as f64));
		{
			let mut X = B.to_owned();
			solve::solve_in_place(
				LU.as_ref(),
				LU.as_ref(),
				row_perm,
				X.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					solve::solve_in_place_scratch::<usize, c64>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!(& A * & X ~ B);
		}
		{
			let mut X = B.to_owned();
			solve::solve_transpose_in_place(
				LU.as_ref(),
				LU.as_ref(),
				row_perm,
				X.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					solve::solve_in_place_scratch::<usize, c64>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!(A.transpose() * & X ~ B);
		}
		{
			let mut X = B.to_owned();
			solve::solve_in_place(
				LU.conjugate(),
				LU.conjugate(),
				row_perm,
				X.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					solve::solve_in_place_scratch::<usize, c64>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			let mut Y = Mat::zeros(n, k);
			solve_into(
				Y.as_mut(),
				LU.conjugate(),
				LU.conjugate(),
				row_perm,
				B.as_ref(),
				Par::Seq,
			);
			assert!(Y ~ X);
			assert!(A.conjugate() * & X ~ B);
		}
		{
			let mut X = B.to_owned();
			solve::solve_transpose_in_place(
				LU.conjugate(),
				LU.conjugate(),
				row_perm,
				X.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					solve::solve_in_place_scratch::<usize, c64>(
						n,
						k,
						ParShape::Seq,
					),
				)),
			);
			assert!(A.adjoint() * & X ~ B);
		}
	}
}

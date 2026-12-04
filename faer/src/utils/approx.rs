use crate::internal_prelude::*;
use colmat_traits::Real;
use core::ops::Mul;
extern crate alloc;
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ApproxEq<T> {
	pub abs_tol: T,
	pub rel_tol: T,
}
pub struct CwiseMat<Cmp>(pub Cmp);
impl<T: RealField> ApproxEq<T> {
	#[inline]
	pub fn eps() -> Self {
		Self {
			abs_tol: eps::<T>() * from_f64::<T>(128.0),
			rel_tol: eps::<T>() * from_f64::<T>(128.0),
		}
	}
}
impl<T: RealField> Mul<T> for ApproxEq<T> {
	type Output = ApproxEq<T>;

	#[inline]
	fn mul(self, rhs: Real<T>) -> Self::Output {
		ApproxEq {
			abs_tol: &self.abs_tol * &rhs,
			rel_tol: &self.rel_tol * &rhs,
		}
	}
}
/// the two compared values differ by more than the [`ApproxEq`] tolerance
#[derive(Copy, Clone, Debug)]
pub struct ApproxEqError;
impl core::fmt::Display for ApproxEqError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		f.write_str(
			"approximate comparison: values differ by more than the tolerance",
		)
	}
}
impl core::error::Error for ApproxEqError {}
/// error of an elementwise matrix comparison
#[derive(Clone, Debug)]
pub enum CwiseMatError<Rows: Shape, Cols: Shape, Error> {
	/// the matrix dimensions differ
	DimMismatch,
	/// the elements, at these positions, that differ
	Elements(alloc::vec::Vec<(crate::Idx<Rows>, crate::Idx<Cols>, Error)>),
}
impl<Rows: Shape, Cols: Shape, Error: core::fmt::Debug> core::fmt::Display
	for CwiseMatError<Rows, Cols, Error>
{
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::DimMismatch => {
				f.write_str("matrix comparison: dimensions differ")
			},
			Self::Elements(v) => match v.len() {
				1 => f.write_str("matrix comparison: 1 element differs"),
				n => write!(f, "matrix comparison: {n} elements differ"),
			},
		}
	}
}
impl<Rows: Shape, Cols: Shape, Error: core::fmt::Debug> core::error::Error
	for CwiseMatError<Rows, Cols, Error>
{
}
/// error of an elementwise column comparison
#[derive(Clone, Debug)]
pub enum CwiseColError<Rows: Shape, Error> {
	/// the column dimensions differ
	DimMismatch,
	/// the elements, at these positions, that differ
	Elements(alloc::vec::Vec<(crate::Idx<Rows>, Error)>),
}
impl<Rows: Shape, Error: core::fmt::Debug> core::fmt::Display
	for CwiseColError<Rows, Error>
{
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::DimMismatch => {
				f.write_str("column comparison: dimensions differ")
			},
			Self::Elements(v) => match v.len() {
				1 => f.write_str("column comparison: 1 element differs"),
				n => write!(f, "column comparison: {n} elements differ"),
			},
		}
	}
}
impl<Rows: Shape, Error: core::fmt::Debug> core::error::Error
	for CwiseColError<Rows, Error>
{
}
/// error of an elementwise row comparison
#[derive(Clone, Debug)]
pub enum CwiseRowError<Cols: Shape, Error> {
	/// the row dimensions differ
	DimMismatch,
	/// the elements, at these positions, that differ
	Elements(alloc::vec::Vec<(crate::Idx<Cols>, Error)>),
}
impl<Cols: Shape, Error: core::fmt::Debug> core::fmt::Display
	for CwiseRowError<Cols, Error>
{
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::DimMismatch => {
				f.write_str("row comparison: dimensions differ")
			},
			Self::Elements(v) => match v.len() {
				1 => f.write_str("row comparison: 1 element differs"),
				n => write!(f, "row comparison: {n} elements differ"),
			},
		}
	}
}
impl<Cols: Shape, Error: core::fmt::Debug> core::error::Error
	for CwiseRowError<Cols, Error>
{
}
impl<R: RealField, T: ComplexField<Real = R>> equator::Cmp<T, T>
	for ApproxEq<R>
{
	fn test(&self, lhs: &T, rhs: &T) -> bool {
		let Self { abs_tol, rel_tol } = self;
		let diff = (lhs - rhs).abs();
		let max = lhs.abs().fmax(rhs.abs());
		// `max == zero() && diff <= *abs_tol` is absorbed by the `diff <= *abs_tol` term, so the
		// predicate is the plain tolerance test; NaN in either operand still fails it.
		diff <= *abs_tol || diff <= rel_tol * max
	}
}
impl<
	T: ComplexField,
	Rows: Shape,
	Cols: Shape,
	L: AsMatRef<T = T, Rows = Rows, Cols = Cols>,
	R: AsMatRef<T = T, Rows = Rows, Cols = Cols>,
	Cmp: equator::Cmp<T, T>,
> equator::Cmp<L, R> for CwiseMat<Cmp>
{
	fn test(&self, lhs: &L, rhs: &R) -> bool {
		let lhs = lhs.as_mat_ref();
		let rhs = rhs.as_mat_ref();
		if lhs.nrows() != rhs.nrows() || lhs.ncols() != rhs.ncols() {
			return false;
		}
		for j in 0..lhs.ncols().unbound() {
			let j = lhs.ncols().checked_idx(j);
			for i in 0..lhs.nrows().unbound() {
				let i = lhs.nrows().checked_idx(i);
				if !self.0.test(&lhs[(i, j)], &rhs[(i, j)]) {
					return false;
				}
			}
		}
		true
	}
}

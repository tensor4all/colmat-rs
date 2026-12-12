//! Banded QR (stub).
use crate::internal_prelude::*;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BandedQrError {
	ZeroDiagonal { index: usize },
}
impl core::fmt::Display for BandedQrError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		let Self::ZeroDiagonal { index } = self;
		write!(f, "{index}")
	}
}
impl core::error::Error for BandedQrError {}
#[derive(Debug)]
pub struct BandedQrRef<'a, T> {
	r: MatRef<'a, T>,
	nc: usize,
}
pub fn qr_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}
pub fn solve_in_place_scratch() -> StackReq {
	StackReq::EMPTY
}
pub fn qr_in_place<'a, T: ComplexField>(
	r: MatMut<'a, T>,
	offsets: &[usize],
	nc: usize,
	rhs: MatMut<'_, T>,
	start_row: usize,
	par: Par<'_>,
	stack: &mut MemStack,
) -> BandedQrRef<'a, T> {
	let _ = (offsets, rhs, start_row, par, stack);
	BandedQrRef::new(r.into_const(), nc)
}
impl<'a, T: ComplexField> BandedQrRef<'a, T> {
	pub fn new(r: MatRef<'a, T>, nc: usize) -> Self {
		Self { r, nc }
	}
	pub fn solve_in_place(
		&self,
		rhs: MatMut<'_, T>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<(), BandedQrError> {
		let _ = (rhs, par, stack, &self.r, self.nc);
		todo!()
	}
}

#[cfg(test)]
mod tests;

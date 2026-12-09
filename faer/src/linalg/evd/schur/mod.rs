use super::*;
pub(crate) mod complex_schur;
pub(crate) mod real_schur;
#[derive(Clone, Copy, Debug)]
pub struct SchurParams {
	/// function that returns the number of shifts to use for a given matrix
	/// size
	pub recommended_shift_count: extern "C" fn(
		matrix_dimension: usize,
		active_block_dimension: usize,
	) -> usize,
	/// function that returns the deflation window to use for a given matrix
	/// size
	pub recommended_deflation_window: extern "C" fn(
		matrix_dimension: usize,
		active_block_dimension: usize,
	) -> usize,
	/// optional runtime override for the number of shifts; takes precedence
	/// over [`Self::recommended_shift_count`] when `Some`
	pub shift_count: Option<usize>,
	/// optional runtime override for the deflation window size; takes
	/// precedence over [`Self::recommended_deflation_window`] when `Some`
	pub deflation_window: Option<usize>,
	/// threshold to switch between blocked and unblocked code
	pub blocking_threshold: usize,
	/// threshold of percent of aggressive-early-deflation window that must
	/// converge to skip a sweep
	pub nibble_threshold: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl SchurParams {
	#[inline]
	pub(crate) fn effective_shift_count(
		&self,
		matrix_dimension: usize,
		active_block_dimension: usize,
	) -> usize {
		self.shift_count.unwrap_or_else(|| {
			(self.recommended_shift_count)(
				matrix_dimension,
				active_block_dimension,
			)
		})
	}

	#[inline]
	pub(crate) fn effective_deflation_window(
		&self,
		matrix_dimension: usize,
		active_block_dimension: usize,
	) -> usize {
		self.deflation_window.unwrap_or_else(|| {
			(self.recommended_deflation_window)(
				matrix_dimension,
				active_block_dimension,
			)
		})
	}
}
impl<T: ComplexField> Auto<T> for SchurParams {
	fn auto() -> Self {
		Self {
			recommended_shift_count: default_recommended_shift_count,
			recommended_deflation_window: default_recommended_deflation_window,
			shift_count: None,
			deflation_window: None,
			blocking_threshold: 75,
			nibble_threshold: 50,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
pub fn multishift_qr_scratch<T: ComplexField>(
	n: usize,
	nh: usize,
	want_t: bool,
	want_z: bool,
	parallelism: ParShape,
	params: SchurParams,
) -> StackReq {
	let nsr = params.effective_shift_count(n, nh);
	let _ = want_t;
	let _ = want_z;
	if n <= 3 {
		return StackReq::EMPTY;
	}
	let nw_max = (n - 3) / 3;
	StackReq::any_of(&[
		hessenberg::hessenberg_in_place_scratch::<T>(nw_max, 1, parallelism, Default::default()),
		linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<T>(nw_max, nw_max, nw_max),
		linalg::householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<T>(nw_max, nw_max, nw_max),
		temp_mat_scratch::<T>(3, nsr),
	])
}
/// default heuristic returning the number of shifts for a given matrix
/// dimension and active block dimension
pub extern "C" fn default_recommended_shift_count(
	dim: usize,
	_active_block_dim: usize,
) -> usize {
	let n = dim;
	if n < 30 {
		2
	} else if n < 60 {
		4
	} else if n < 150 {
		12
	} else if n < 590 {
		32
	} else if n < 3000 {
		64
	} else if n < 6000 {
		128
	} else {
		256
	}
}
/// default heuristic returning the aggressive-early-deflation window size for a
/// given matrix dimension and active block dimension
pub extern "C" fn default_recommended_deflation_window(
	dim: usize,
	_active_block_dim: usize,
) -> usize {
	let n = dim;
	if n < 30 {
		2
	} else if n < 60 {
		4
	} else if n < 150 {
		10
	} else if n < 590 {
		#[cfg(feature = "std")]
		{
			(n as f64 / (n as f64).log2()) as usize
		}
		#[cfg(not(feature = "std"))]
		{
			libm::log2(n as f64 / (n as f64)) as usize
		}
	} else if n < 3000 {
		96
	} else if n < 6000 {
		192
	} else {
		384
	}
}
#[cfg(test)]
mod tests {
	use super::*;
	use core::hint::black_box;
	use dyn_stack::MemBuffer;

	fn sample(i: usize, j: usize) -> f64 {
		let mut x = (i as u64 + 7).wrapping_mul(0x9E37_79B9_7F4A_7C15)
			^ (j as u64 + 19);
		x ^= x >> 30;
		x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
		x ^= x >> 27;
		(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
	}

	fn real_hessenberg(n: usize) -> Mat<f64> {
		Mat::from_fn(n, n, |i, j| {
			if i == j {
				1.5 + (i as f64) / (n as f64)
			} else if i == j + 1 {
				0.35
			} else if i < j {
				0.08 * sample(i, j)
			} else {
				0.0
			}
		})
	}

	fn cplx_hessenberg(n: usize) -> Mat<c64> {
		Mat::from_fn(n, n, |i, j| {
			if i == j {
				c64::new(1.5 + (i as f64) / (n as f64), 0.1 * sample(j, i))
			} else if i == j + 1 {
				c64::new(0.35, 0.05)
			} else if i < j {
				c64::new(0.08 * sample(i, j), 0.08 * sample(j + n, i))
			} else {
				c64::new(0.0, 0.0)
			}
		})
	}

	#[test]
	fn real_and_complex_schur_overrides_change_multishift_qr_counts() {
		let n = 42;
		let h_real = real_hessenberg(n);
		let h_cplx = cplx_hessenberg(n);

		let run_real = |shift_count: Option<usize>,
		                deflation_window: Option<usize>|
		 -> (usize, usize) {
			let mut params: SchurParams = auto!(f64);
			params.blocking_threshold = 15;
			params.shift_count = shift_count;
			params.deflation_window = deflation_window;
			assert_eq!(params.shift_count, shift_count);
			assert_eq!(params.deflation_window, deflation_window);
			let mut a = h_real.clone();
			let mut z = Mat::<f64>::identity(n, n);
			let mut w_re = Col::<f64>::zeros(n);
			let mut w_im = Col::<f64>::zeros(n);
			let req = multishift_qr_scratch::<f64>(
				n,
				n,
				true,
				true,
				ParShape::Seq,
				params,
			);
			let mut mem = MemBuffer::new(req);
			let (info, count_aed, count_sweep) = real_schur::multishift_qr(
				true,
				a.as_mut(),
				Some(z.as_mut()),
				w_re.as_mut(),
				w_im.as_mut(),
				0,
				n,
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			);
			assert_eq!(info, 0);
			for j in 0..n {
				for i in j + 2..n {
					a[(i, j)] = 0.0;
				}
			}
			let res = (&h_real - &z * &a * z.transpose()).norm_max();
			core::assert!(res < 1e-10, "real Schur residual too large: {res}");
			(count_aed, count_sweep)
		};

		let run_cplx = |shift_count: Option<usize>,
		                deflation_window: Option<usize>|
		 -> (usize, usize) {
			let mut params: SchurParams = auto!(c64);
			params.blocking_threshold = 15;
			params.shift_count = shift_count;
			params.deflation_window = deflation_window;
			assert_eq!(params.shift_count, shift_count);
			assert_eq!(params.deflation_window, deflation_window);
			let mut a = h_cplx.clone();
			let mut z = Mat::<c64>::identity(n, n);
			let mut w = Col::<c64>::zeros(n);
			let req = multishift_qr_scratch::<c64>(
				n,
				n,
				true,
				true,
				ParShape::Seq,
				params,
			);
			let mut mem = MemBuffer::new(req);
			let (info, count_aed, count_sweep) = complex_schur::multishift_qr(
				true,
				a.as_mut(),
				Some(z.as_mut()),
				w.as_mut(),
				0,
				n,
				Par::Seq,
				MemStack::new(&mut mem),
				params,
			);
			assert_eq!(info, 0);
			for j in 0..n {
				for i in j + 1..n {
					a[(i, j)] = c64::new(0.0, 0.0);
				}
			}
			let res = (&h_cplx - &z * &a * z.adjoint()).norm_max();
			core::assert!(
				res < 1e-10,
				"complex Schur residual too large: {res}"
			);
			(count_aed, count_sweep)
		};

		// Changing deflation_window changes AED count on the same fixed input.
		let r_win_small = run_real(Some(black_box(4)), Some(black_box(2)));
		let r_win_large = run_real(Some(black_box(4)), Some(black_box(12)));
		assert_ne!(
			r_win_small, r_win_large,
			"real Schur deflation_window override must change AED/sweep counts",
		);

		let c_win_small = run_cplx(Some(black_box(4)), Some(black_box(2)));
		let c_win_large = run_cplx(Some(black_box(4)), Some(black_box(12)));
		assert_ne!(
			c_win_small, c_win_large,
			"complex Schur deflation_window override must change AED/sweep counts",
		);

		// Changing shift_count changes sweep/AED counts on the same fixed input.
		let r_sh_small = run_real(Some(black_box(2)), Some(black_box(12)));
		let r_sh_large = run_real(Some(black_box(6)), Some(black_box(12)));
		assert_ne!(
			r_sh_small, r_sh_large,
			"real Schur shift_count override must change AED/sweep counts",
		);

		let c_sh_small = run_cplx(Some(black_box(2)), Some(black_box(12)));
		let c_sh_large = run_cplx(Some(black_box(6)), Some(black_box(12)));
		assert_ne!(
			c_sh_small, c_sh_large,
			"complex Schur shift_count override must change AED/sweep counts",
		);
	}
}

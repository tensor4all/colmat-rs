//! Complex GEMM through four real GEMMs on NEON machines without FCMA.
//!
//! Component views retain the input strides. Two bounded real output tiles
//! avoid per-call allocation; the real GEMM owns its usual packing buffers.
use core::any::TypeId;
use num_complex::Complex;

fn selected<E: 'static>(neon: bool, fcma: bool) -> bool {
	neon && !fcma
		&& (TypeId::of::<E>() == TypeId::of::<Complex<f32>>()
			|| TypeId::of::<E>() == TypeId::of::<Complex<f64>>())
}

#[inline]
pub(crate) fn enabled<E: 'static>() -> bool {
	#[cfg(all(target_arch = "aarch64", feature = "std"))]
	{
		selected::<E>(
			std::arch::is_aarch64_feature_detected!("neon"),
			std::arch::is_aarch64_feature_detected!("fcma"),
		)
	}
	#[cfg(not(all(target_arch = "aarch64", feature = "std")))]
	{
		selected::<E>(false, false)
	}
}

/// Sequential GEMM, with the same pointer/stride contract and coefficient
/// convention as `gemm::gemm`: `dst = alpha * dst + beta * lhs * rhs`.
/// The destination is not read when `read_dst` is false or `alpha` is zero.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm<E: 'static + Copy>(
	m: usize,
	n: usize,
	k: usize,
	dst: *mut E,
	dst_cs: isize,
	dst_rs: isize,
	read_dst: bool,
	lhs: *const E,
	lhs_cs: isize,
	lhs_rs: isize,
	rhs: *const E,
	rhs_cs: isize,
	rhs_rs: isize,
	alpha: E,
	beta: E,
	conj_lhs: bool,
	conj_rhs: bool,
) {
	if enabled::<E>() {
		macro_rules! call {
			($real:ty, $kernel:ident) => {
				if TypeId::of::<E>() == TypeId::of::<Complex<$real>>() {
					// SAFETY: the type identity check establishes all casts.
					$kernel(
						m,
						n,
						k,
						dst.cast(),
						dst_cs,
						dst_rs,
						read_dst,
						lhs.cast(),
						lhs_cs,
						lhs_rs,
						rhs.cast(),
						rhs_cs,
						rhs_rs,
						core::mem::transmute_copy(&alpha),
						core::mem::transmute_copy(&beta),
						conj_lhs,
						conj_rhs,
					);
					return;
				}
			};
		}
		call!(f32, gemm_c32);
		call!(f64, gemm_c64);
	}
	gemm::gemm(
		m,
		n,
		k,
		dst,
		dst_cs,
		dst_rs,
		read_dst,
		lhs,
		lhs_cs,
		lhs_rs,
		rhs,
		rhs_cs,
		rhs_rs,
		alpha,
		beta,
		false,
		conj_lhs,
		conj_rhs,
		gemm::Parallelism::None,
	);
}

const TILE: usize = 32;

macro_rules! kernel {
	($name:ident, $real:ty) => {
		#[allow(clippy::too_many_arguments)]
		unsafe fn $name(
			m: usize,
			n: usize,
			k: usize,
			dst: *mut Complex<$real>,
			dst_cs: isize,
			dst_rs: isize,
			read_dst: bool,
			lhs: *const Complex<$real>,
			lhs_cs: isize,
			lhs_rs: isize,
			rhs: *const Complex<$real>,
			rhs_cs: isize,
			rhs_rs: isize,
			alpha: Complex<$real>,
			beta: Complex<$real>,
			conj_lhs: bool,
			conj_rhs: bool,
		) {
			if m == 0 || n == 0 {
				return;
			}
			let zero = Complex::new(0.0, 0.0);
			let read_dst = read_dst && alpha != zero;
			// Unused strides may have arbitrary values, including isize::MAX.
			let dst_rs = if m > 1 { dst_rs } else { 0 };
			let dst_cs = if n > 1 { dst_cs } else { 0 };
			if k == 0 {
				for j in 0..n {
					for i in 0..m {
						let d = dst
							.offset(i as isize * dst_rs + j as isize * dst_cs);
						*d = if read_dst { alpha * *d } else { zero };
					}
				}
				return;
			}
			let lhs_rs = if m > 1 { 2 * lhs_rs } else { 0 };
			let lhs_cs = if k > 1 { 2 * lhs_cs } else { 0 };
			let rhs_rs = if k > 1 { 2 * rhs_rs } else { 0 };
			let rhs_cs = if n > 1 { 2 * rhs_cs } else { 0 };
			let sl = if conj_lhs { -1.0 } else { 1.0 };
			let sr = if conj_rhs { -1.0 } else { 1.0 };
			let mut re = [0.0 as $real; TILE * TILE];
			let mut im = [0.0 as $real; TILE * TILE];
			for j0 in (0..n).step_by(TILE) {
				for i0 in (0..m).step_by(TILE) {
					let mt = (m - i0).min(TILE);
					let nt = (n - j0).min(TILE);
					// num_complex::Complex is repr(C), with real then
					// imaginary. k > 0, so both component pointers address
					// existing elements.
					let ar = lhs.cast::<$real>().offset(i0 as isize * lhs_rs);
					let ai = ar.add(1);
					let br = rhs.cast::<$real>().offset(j0 as isize * rhs_cs);
					let bi = br.add(1);
					let product = |out: *mut $real, a, b, add, scale| {
						gemm::gemm(
							mt,
							nt,
							k,
							out,
							TILE as isize,
							1,
							add,
							a,
							lhs_cs,
							lhs_rs,
							b,
							rhs_cs,
							rhs_rs,
							if add { 1.0 } else { 0.0 },
							scale,
							false,
							false,
							false,
							gemm::Parallelism::None,
						);
					};
					// Separate partial products can exceed the real type's MAX and
					// yield NaN where scalar complex accumulation gave 0 + 0i.
					// Neither result is guaranteed in that overflow regime; do not
					// clamp or scale merely to preserve the scalar path's zero.
					product(re.as_mut_ptr(), ar, br, false, 1.0);
					product(re.as_mut_ptr(), ai, bi, true, -sl * sr);
					product(im.as_mut_ptr(), ar, bi, false, sr);
					product(im.as_mut_ptr(), ai, br, true, sl);
					for j in 0..nt {
						for i in 0..mt {
							let d = dst.offset(
								(i0 + i) as isize * dst_rs
									+ (j0 + j) as isize * dst_cs,
							);
							let value = beta
								* Complex::new(
									re[i + j * TILE],
									im[i + j * TILE],
								);
							*d = if read_dst {
								alpha * *d + value
							} else {
								value
							};
						}
					}
				}
			}
		}
	};
}
kernel!(gemm_c32, f32);
kernel!(gemm_c64, f64);

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn overflowing_partial_products_give_nan() {
		let h = 0.3 * f64::MAX;
		let a: Vec<_> = (0..8)
			.flat_map(|p| {
				core::iter::repeat_n(
					Complex::new(h, if p % 2 == 0 { h } else { -h }),
					33,
				)
			})
			.collect();
		let b: Vec<_> = (0..33)
			.flat_map(|_| {
				(0..8).map(|p| {
					Complex::new(1.0, if p % 2 == 0 { 1.0 } else { -1.0 })
				})
			})
			.collect();
		let mut dst = vec![Complex::new(0.0, 0.0); 33 * 33];
		unsafe {
			gemm_c64(
				33,
				33,
				8,
				dst.as_mut_ptr(),
				33,
				1,
				false,
				a.as_ptr(),
				33,
				1,
				b.as_ptr(),
				8,
				1,
				Complex::new(0.0, 0.0),
				Complex::new(1.0, 0.0),
				false,
				false,
			);
		}
		// This records overflow behavior, not an accuracy guarantee. Accuracy
		// comparisons below deliberately use normal-range inputs.
		assert!(dst.iter().all(|z| z.re.is_nan() && z.im.is_nan()));
	}

	#[test]
	fn dispatch_requires_neon_without_fcma_and_native_complex() {
		for neon in [false, true] {
			for fcma in [false, true] {
				assert_eq!(selected::<Complex<f32>>(neon, fcma), neon && !fcma);
				assert_eq!(selected::<Complex<f64>>(neon, fcma), neon && !fcma);
				assert!(!selected::<f32>(neon, fcma));
				assert!(!selected::<f64>(neon, fcma));
			}
		}
	}

	#[test]
	fn dispatch_matches_runtime_features() {
		#[cfg(all(target_arch = "aarch64", feature = "std"))]
		{
			let neon = std::arch::is_aarch64_feature_detected!("neon");
			let fcma = std::arch::is_aarch64_feature_detected!("fcma");
			assert_eq!(enabled::<Complex<f32>>(), neon && !fcma);
			assert_eq!(enabled::<Complex<f64>>(), neon && !fcma);
		}
		#[cfg(not(all(target_arch = "aarch64", feature = "std")))]
		{
			assert!(!enabled::<Complex<f32>>());
			assert!(!enabled::<Complex<f64>>());
		}
	}

	macro_rules! check {
		($name:ident, $real:ty, $kernel:ident, $tol:expr) => {
			#[test]
			fn $name() {
				let z = Complex::<$real>::new;
				// Cross both output tile boundaries; depth is deliberately odd.
				for (m, n, k) in [(35, 33, 7), (1, 1, 1), (3, 2, 0)] {
					let a: Vec<_> = (0..m * k)
						.map(|x| {
							z(
								(x % 7) as $real / 4.0,
								(x % 5) as $real / 8.0 - 0.25,
							)
						})
						.collect();
					let b: Vec<_> = (0..k * n)
						.map(|x| {
							z(
								(x % 3) as $real / 2.0 - 0.5,
								(x % 11) as $real / 8.0,
							)
						})
						.collect();
					for cl in [false, true] {
						for cr in [false, true] {
							for reverse in [false, true] {
								for (read, alpha) in [
									(false, z(2.0, -1.0)),
									(true, z(0.0, 0.0)),
									(true, z(0.5, -0.25)),
								] {
									let beta = z(-0.75, 0.5);
									let initial =
										if read && alpha != z(0.0, 0.0) {
											z(0.25, -0.5)
										} else {
											z(<$real>::NAN, <$real>::NAN)
										};
									// Padded row-major output, column-major
									// lhs, row-major rhs.
									let mut d = vec![initial; m * (n + 2)];
									let rs = (n + 2) as isize;
									let (ap, dp, ars, drs) = if reverse {
										(
											a.as_ptr().wrapping_add(if k > 0 {
												m - 1
											} else {
												0
											}),
											d.as_mut_ptr().wrapping_add(
												(m - 1) * (n + 2),
											),
											-1,
											-rs,
										)
									} else {
										(a.as_ptr(), d.as_mut_ptr(), 1, rs)
									};
									unsafe {
										$kernel(
											m,
											n,
											k,
											dp,
											1,
											drs,
											read,
											ap,
											m as isize,
											ars,
											b.as_ptr(),
											1,
											n as isize,
											alpha,
											beta,
											cl,
											cr,
										);
									}
									for j in 0..n {
										for i in 0..m {
											let row = if reverse {
												m - 1 - i
											} else {
												i
											};
											let mut sum = z(0.0, 0.0);
											for p in 0..k {
												let av = a[row + p * m];
												let bv = b[p * n + j];
												sum += (if cl {
													av.conj()
												} else {
													av
												}) * (if cr {
													bv.conj()
												} else {
													bv
												});
											}
											let expected = beta * sum
												+ if read
													&& alpha != z(0.0, 0.0)
												{
													alpha * initial
												} else {
													z(0.0, 0.0)
												};
											assert!(
												(d[row * (n + 2) + j]
													- expected)
													.norm() <= $tol,
												"{m} {n} {k} {i} {j}"
											);
										}
									}
								}
							}
						}
					}
				}
				// Strided transposed operands: lhs row-major (`m x k`) and rhs
				// row-major (`k x n`), both padded with NaN, and a padded
				// row-major destination. Only the logical elements may be read.
				let (m, n, k) = (11usize, 7usize, 13usize);
				let (mld, nld) = (k + 2, n + 2);
				let mut a = vec![z(<$real>::NAN, <$real>::NAN); m * mld];
				for i in 0..m {
					for p in 0..k {
						a[i * mld + p] = z(
							((i * 5 + p) % 9) as $real / 9.0 - 0.4,
							((i + p * 3) % 17) as $real / 17.0,
						);
					}
				}
				let mut b = vec![z(<$real>::NAN, <$real>::NAN); k * nld];
				for p in 0..k {
					for j in 0..n {
						b[p * nld + j] = z(
							((p + 2 * j) % 6) as $real / 6.0,
							((p * 2 + j) % 15) as $real / 15.0 - 0.1,
						);
					}
				}
				let dld = n + 3;
				for cl in [false, true] {
					for cr in [false, true] {
						let mut d =
							vec![z(<$real>::NAN, <$real>::NAN); m * dld];
						unsafe {
							$kernel(
								m,
								n,
								k,
								d.as_mut_ptr(),
								1,
								dld as isize,
								false,
								a.as_ptr(),
								1,
								mld as isize,
								b.as_ptr(),
								1,
								nld as isize,
								z(0.0, 0.0),
								z(1.0, 0.0),
								cl,
								cr,
							);
						}
						for j in 0..n {
							for i in 0..m {
								let mut sum = z(0.0, 0.0);
								for p in 0..k {
									let av = a[i * mld + p];
									let bv = b[p * nld + j];
									sum += (if cl { av.conj() } else { av })
										* (if cr { bv.conj() } else { bv });
								}
								assert!(
									(d[i * dld + j] - sum).norm() <= $tol,
									"{m} {n} {k} {i} {j}"
								);
							}
						}
					}
				}
				// Arbitrary singleton strides must not overflow during
				// conversion.
				let a = z(1.0, 2.0);
				let b = z(3.0, -1.0);
				let mut d = z(0.0, 0.0);
				unsafe {
					$kernel(
						1,
						1,
						1,
						&mut d,
						isize::MAX,
						isize::MAX,
						false,
						&a,
						isize::MAX,
						isize::MAX,
						&b,
						isize::MAX,
						isize::MAX,
						z(0.0, 0.0),
						z(1.0, 0.0),
						false,
						false,
					);
				}
				assert_eq!(d, a * b);
				// Empty outputs must not dereference any pointer.
				for (m, n) in [(0, 2), (2, 0)] {
					unsafe {
						$kernel(
							m,
							n,
							3,
							core::ptr::null_mut(),
							0,
							0,
							false,
							core::ptr::null(),
							0,
							0,
							core::ptr::null(),
							0,
							0,
							z(0.0, 0.0),
							z(1.0, 0.0),
							false,
							false,
						);
					}
				}
			}
		};
	}
	check!(
		split_c32_matches_fixed_scalar_products,
		f32,
		gemm_c32,
		2.0e-5
	);
	check!(
		split_c64_matches_fixed_scalar_products,
		f64,
		gemm_c64,
		1.0e-12
	);

	macro_rules! check_routed {
		($name:ident, $real:ty, $tol:expr) => {
			#[test]
			fn $name() {
				let z = Complex::<$real>::new;
				for (m, n, k) in [
					(7usize, 5usize, 3usize),
					(13, 9, 17),
					(35, 33, 7),
					(1, 1, 1),
				] {
					let a = |i: usize, p: usize| {
						z(
							((i * 3 + p) % 7) as $real / 4.0,
							((i + 2 * p) % 5) as $real / 8.0 - 0.25,
						)
					};
					let b = |p: usize, j: usize| {
						z(
							((2 * p + j) % 3) as $real / 2.0 - 0.5,
							((p + j) % 11) as $real / 8.0,
						)
					};
					let scalar = |cl: bool, cr: bool, i: usize, j: usize| {
						let mut sum = z(0.0, 0.0);
						for p in 0..k {
							let av = a(i, p);
							let bv = b(p, j);
							sum += (if cl { av.conj() } else { av })
								* (if cr { bv.conj() } else { bv });
						}
						sum
					};
					// Packed column-major operands and destination.
					let mut ac = vec![z(0.0, 0.0); m * k];
					for p in 0..k {
						for i in 0..m {
							ac[i + p * m] = a(i, p);
						}
					}
					let mut bc = vec![z(0.0, 0.0); k * n];
					for j in 0..n {
						for p in 0..k {
							bc[p + j * k] = b(p, j);
						}
					}
					for cl in [false, true] {
						for cr in [false, true] {
							let mut d =
								vec![z(<$real>::NAN, <$real>::NAN); m * n];
							unsafe {
								super::gemm::<Complex<$real>>(
									m,
									n,
									k,
									d.as_mut_ptr(),
									m as isize,
									1,
									false,
									ac.as_ptr(),
									m as isize,
									1,
									bc.as_ptr(),
									k as isize,
									1,
									z(0.0, 0.0),
									z(1.0, 0.0),
									cl,
									cr,
								);
							}
							for j in 0..n {
								for i in 0..m {
									assert!(
										(d[i + j * m] - scalar(cl, cr, i, j))
											.norm() <= $tol,
										"{m} {n} {k} {i} {j}"
									);
								}
							}
						}
					}
					// Strided transposed operands: lhs row-major (`m x k`) and
					// rhs row-major (`k x n`), both padded with NaN, with a
					// padded row-major destination.
					let (mld, nld) = (k + 2, n + 2);
					let mut at = vec![z(<$real>::NAN, <$real>::NAN); m * mld];
					for i in 0..m {
						for p in 0..k {
							at[i * mld + p] = a(i, p);
						}
					}
					let mut bt = vec![z(<$real>::NAN, <$real>::NAN); k * nld];
					for p in 0..k {
						for j in 0..n {
							bt[p * nld + j] = b(p, j);
						}
					}
					let dld = n + 3;
					for cl in [false, true] {
						for cr in [false, true] {
							let mut d =
								vec![z(<$real>::NAN, <$real>::NAN); m * dld];
							unsafe {
								super::gemm::<Complex<$real>>(
									m,
									n,
									k,
									d.as_mut_ptr(),
									1,
									dld as isize,
									false,
									at.as_ptr(),
									1,
									mld as isize,
									bt.as_ptr(),
									1,
									nld as isize,
									z(0.0, 0.0),
									z(1.0, 0.0),
									cl,
									cr,
								);
							}
							for j in 0..n {
								for i in 0..m {
									assert!(
										(d[i * dld + j] - scalar(cl, cr, i, j))
											.norm() <= $tol,
										"{m} {n} {k} {i} {j}"
									);
								}
							}
						}
					}
				}
			}
		};
	}
	check_routed!(routed_c32_matches_fixed_scalar_products, f32, 2.0e-5);
	check_routed!(routed_c64_matches_fixed_scalar_products, f64, 1.0e-12);
}

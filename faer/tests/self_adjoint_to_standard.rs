//! #462: in-place reduction of a self-adjoint definite pair to standard form.
mod common;
use colmat::linalg::gevd::{
	self_adjoint_to_standard_in_place,
	self_adjoint_to_standard_in_place_scratch,
};
use colmat::{MatMut, mat};
use common::*;

fn reduce<T: ComplexField>(a: MatMut<'_, T>, l: MatRef<'_, T>, par: Par<'_>) {
	// exactly the queried size
	let mut mem = MemBuffer::new(
		self_adjoint_to_standard_in_place_scratch::<T>(a.nrows(), par.shape()),
	);
	self_adjoint_to_standard_in_place(a, l, par, MemStack::new(&mut mem));
}

#[test]
fn hand_computed_real() {
	let mut a = mat![[4.0, 99.0], [6.0, 17.0f64]];
	let l = mat![[2.0, 99.0], [1.0, 1.0f64]];
	reduce(a.as_mut(), l.as_ref(), Par::Seq);
	assert_eq!(a, mat![[1.0, 99.0], [2.0, 12.0]]);
}

/// `A = L C L^H` with `L = [[2, 0], [1 + i, 1]]`, `C = [[1, 2 - i], [2 + i,
/// 3]]`
#[test]
fn hand_computed_complex() {
	let c = c64::new;
	let skip = c(99.0, 99.0);
	// the imaginary parts of the diagonal of `a` are ignored
	let mut a = mat![[c(4.0, 5.0), skip], [c(6.0, 4.0), c(11.0, -7.0)]];
	let l = mat![[c(2.0, 0.0), skip], [c(1.0, 1.0), c(1.0, 0.0)]];
	reduce(a.as_mut(), l.as_ref(), Par::Seq);
	assert_eq!(a, mat![[c(1.0, 0.0), skip], [c(2.0, 1.0), c(3.0, 0.0)]]);
}

macro_rules! suite {
	(
		$module:ident,
		$scalar:ty,
		$make:expr,
		$bits:expr,
		$tiny_l_exp:expr,
		$tiny_a_exp:expr
	) => {
		mod $module {
			use super::*;

			type T = $scalar;
			type R = <T as ComplexField>::Real;

			fn make(r: f64, i: f64) -> T {
				let make: fn(f64, f64) -> T = $make;
				make(r, i)
			}
			fn bits(x: T) -> (u64, u64) {
				let bits: fn(T) -> (u64, u64) = $bits;
				bits(x)
			}

			/// block size of the kernel is 64
			const N: [usize; 10] = [0, 1, 2, 3, 63, 64, 65, 129, 193, 300];

			/// Hermitian `a`, lower triangular well conditioned `l`
			fn pair(n: usize) -> (Mat<T>, Mat<T>) {
				let x = Mat::from_fn(n, n, |i, j| {
					make(sample(i, j), sample(j + 31, i + 17))
				});
				let a = Mat::from_fn(n, n, |i, j| {
					(x[(i, j)] + x[(j, i)].conj()) * make(0.5, 0.0)
				});
				let l = Mat::from_fn(n, n, |i, j| {
					if i == j {
						make(1.5 + sample(i + 3, j + 5), 0.0)
					} else if i > j {
						let s = 1.0 / n as f64;
						make(s * sample(i + 71, j), s * sample(j + 53, i))
					} else {
						make(0.0, 0.0)
					}
				});
				(a, l)
			}

			/// the input with NaN in the strict upper triangle
			fn poisoned(a: &Mat<T>) -> Mat<T> {
				Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
					if i < j {
						make(f64::NAN, f64::NAN)
					} else {
						a[(i, j)]
					}
				})
			}

			fn hermitian_from_lower(c: MatRef<'_, T>) -> Mat<T> {
				Mat::from_fn(c.nrows(), c.ncols(), |i, j| {
					if i >= j { c[(i, j)] } else { c[(j, i)].conj() }
				})
			}

			/// the reduction by two full triangular solves, as
			/// `self_adjoint_generalized_eigen` does it
			fn two_solves(a: &Mat<T>, l: &Mat<T>) -> Mat<T> {
				let mut c = a.clone();
				l.as_ref().solve_lower_triangular_in_place(&mut c, Par::Seq);
				l.as_ref().conjugate().solve_lower_triangular_in_place(
					c.as_mut().transpose_mut(),
					Par::Seq,
				);
				c
			}

			fn bound(n: usize) -> R {
				eps::<R>() * from_f64::<R>(20.0 * n.max(1) as f64)
			}

			/// properties of the output `out` of the reduction of `(a, l)`
			fn check(a: &Mat<T>, l: &Mat<T>, out: MatRef<'_, T>) {
				let n = a.nrows();
				let nan = make(f64::NAN, f64::NAN);
				for j in 0..n {
					for i in 0..j {
						assert_eq!(bits(out[(i, j)]), bits(nan), "({i}, {j})");
					}
					assert_eq!(out[(j, j)].imag(), zero::<R>(), "n = {n}");
				}
				if n == 0 {
					return;
				}
				let c = hermitian_from_lower(out);
				let back = &(l * &c) * l.adjoint();
				let scale = l.norm_l2() * l.norm_l2() * c.norm_l2();
				let residual = (&back - a).norm_l2();
				assert!(
					residual <= bound(n) * scale,
					"n = {n}: residual {residual:?}, scale {scale:?}"
				);
				let expected = two_solves(a, l);
				let difference = (&c - &expected).norm_l2();
				assert!(
					difference <= bound(n) * expected.norm_l2(),
					"n = {n}: differs from two solves by {difference:?}"
				);
			}

			#[test]
			fn sequential() {
				for n in N {
					let (a, l) = pair(n);
					let mut c = poisoned(&a);
					reduce(c.as_mut(), poisoned(&l).as_ref(), Par::Seq);
					check(&a, &l, c.as_ref());
				}
			}

			#[cfg(feature = "threadteam")]
			#[test]
			fn team() {
				colmat::team::with_team(4, |mut par| {
					for n in N {
						let (a, l) = pair(n);
						let mut c = poisoned(&a);
						reduce(
							c.as_mut(),
							poisoned(&l).as_ref(),
							par.reborrow(),
						);
						check(&a, &l, c.as_ref());
					}
				});
			}

			/// row-major, reversed (negative strides) and gapped views
			#[test]
			fn strides() {
				for n in [2, 65, 129] {
					let (a, l) = pair(n);
					let a_nan = poisoned(&a);
					let l_nan = poisoned(&l);

					let mut t = a_nan.transpose().to_owned();
					let lt = l_nan.transpose().to_owned();
					reduce(
						t.as_mut().transpose_mut(),
						lt.transpose(),
						Par::Seq,
					);
					check(&a, &l, t.transpose());

					let mut r = a_nan.reverse_rows_and_cols().to_owned();
					let lr = l_nan.reverse_rows_and_cols().to_owned();
					reduce(
						r.as_mut().reverse_rows_and_cols_mut(),
						lr.reverse_rows_and_cols(),
						Par::Seq,
					);
					check(&a, &l, r.reverse_rows_and_cols());

					// every other row, with a column stride past the column
					let (rs, cs) = (2usize, 2 * n + 3);
					let filler = make(-3.0, 8.0);
					let mut data = vec![filler; cs * n];
					for j in 0..n {
						for i in 0..n {
							data[i * rs + j * cs] = a_nan[(i, j)];
						}
					}
					// SAFETY: the largest offset is
					// `(n - 1) * (rs + cs) < data.len()`, the elements are
					// distinct since `cs > (n - 1) * rs`, and `data` is not
					// used while the view lives
					let view = unsafe {
						MatMut::from_raw_parts_mut(
							data.as_mut_ptr(),
							n,
							n,
							rs as isize,
							cs as isize,
						)
					};
					reduce(view, l_nan.as_ref(), Par::Seq);
					let out = Mat::from_fn(n, n, |i, j| data[i * rs + j * cs]);
					check(&a, &l, out.as_ref());
					for (idx, &x) in data.iter().enumerate() {
						let (i, j) = (idx % cs, idx / cs);
						if i % rs != 0 || i / rs >= n || j >= n {
							assert_eq!(x, filler, "wrote between elements");
						}
					}
				}
			}

			/// the documented route for an upper-stored pair
			#[test]
			fn upper_triangle() {
				for n in [1, 2, 65, 129] {
					let (a, l) = pair(n);
					// `B = U^H U` with `U = L^H`
					let u = l.adjoint().to_owned();
					let mut upper = Mat::from_fn(n, n, |i, j| {
						if i > j {
							make(f64::NAN, f64::NAN)
						} else {
							a[(i, j)]
						}
					});
					reduce(
						upper.as_mut().transpose_mut(),
						u.transpose(),
						Par::Seq,
					);
					// `U^-H A U^-1 = L^-1 A L^-H`
					let expected = two_solves(&a, &l);
					let got = Mat::from_fn(n, n, |i, j| {
						if i <= j {
							upper[(i, j)]
						} else {
							upper[(j, i)].conj()
						}
					});
					let difference = (&got - &expected).norm_l2();
					assert!(
						difference <= bound(n) * expected.norm_l2(),
						"n = {n}: {difference:?}"
					);
					for j in 0..n {
						for i in j + 1..n {
							assert!(upper[(i, j)].real().is_nan());
						}
					}
				}
			}

			/// tiny nonzero pivot whose reciprocal overflows to infinity
			#[test]
			fn tiny_pivot_1x1() {
				let l_val = 2.0_f64.powi($tiny_l_exp);
				let a_val = 2.0_f64.powi($tiny_a_exp);
				let c_val = 2.0_f64.powi($tiny_a_exp - 2 * $tiny_l_exp);
				let l_scalar = make(l_val, 0.0);
				assert!(l_scalar.real() > zero::<R>());
				assert!(!l_scalar.real().recip().is_finite());

				let mut a = mat![[make(a_val, 0.0)]];
				let l = mat![[l_scalar]];
				reduce(a.as_mut(), l.as_ref(), Par::Seq);
				assert_eq!(a[(0, 0)], make(c_val, 0.0));
			}

			/// tiny pivot with zero and nonzero column entries (no `0 * inf`)
			#[test]
			fn tiny_pivot_column_scaling() {
				let l_val = 2.0_f64.powi($tiny_l_exp);
				let a_val = 2.0_f64.powi($tiny_a_exp);
				let c_val = 2.0_f64.powi($tiny_a_exp - 2 * $tiny_l_exp);
				let q_val = 2.0_f64.powi($tiny_a_exp - $tiny_l_exp);
				let skip = make(99.0, 99.0);

				// zero column entry must stay zero, not become NaN from 0 * inf
				let mut a = mat![
					[make(a_val, 0.0), skip],
					[make(0.0, 0.0), make(3.0, 0.0)],
				];
				let l = mat![
					[make(l_val, 0.0), skip],
					[make(0.0, 0.0), make(1.0, 0.0)],
				];
				reduce(a.as_mut(), l.as_ref(), Par::Seq);
				assert_eq!(a[(0, 0)], make(c_val, 0.0));
				assert_eq!(a[(1, 0)], make(0.0, 0.0));
				assert_eq!(a[(1, 1)], make(3.0, 0.0));
				assert_eq!(bits(a[(0, 1)]), bits(skip));

				// nonzero column entry (and zero real part with nonzero imag part for complex)
				let mut a = mat![
					[make(a_val, 0.0), skip],
					[make(a_val, 2.0 * a_val), make(3.0, 0.0)],
				];
				reduce(a.as_mut(), l.as_ref(), Par::Seq);
				assert_eq!(a[(0, 0)], make(c_val, 0.0));
				assert_eq!(a[(1, 0)], make(q_val, 2.0 * q_val));
				assert_eq!(a[(1, 1)], make(3.0, 0.0));

				let mut a = mat![
					[make(a_val, 0.0), skip],
					[make(0.0, a_val), make(3.0, 0.0)],
				];
				reduce(a.as_mut(), l.as_ref(), Par::Seq);
				assert_eq!(a[(0, 0)], make(c_val, 0.0));
				assert_eq!(a[(1, 0)], make(0.0, q_val));
				assert_eq!(a[(1, 1)], make(3.0, 0.0));

				// coupled 2x2 with tiny pivots on both diagonals and nonzero L10
				let a11_coeff = if T::IS_REAL { 8.0 } else { 11.0 };
				let mut a = mat![
					[make(a_val, 0.0), skip],
					[
						make(3.0 * a_val, 2.0 * a_val),
						make(a11_coeff * a_val, 0.0),
					],
				];
				let l = mat![
					[make(l_val, 0.0), skip],
					[make(l_val, l_val), make(l_val, 0.0)],
				];
				reduce(a.as_mut(), l.as_ref(), Par::Seq);
				assert_eq!(a[(0, 0)], make(c_val, 0.0));
				assert_eq!(a[(1, 0)], make(2.0 * c_val, c_val));
				assert_eq!(a[(1, 1)], make(3.0 * c_val, 0.0));
				assert_eq!(bits(a[(0, 1)]), bits(skip));
			}

			#[test]
			#[should_panic(expected = "diagonal of l must be nonzero")]
			fn zero_pivot_panics() {
				let mut a = mat![
					[make(1.0, 0.0), make(0.0, 0.0)],
					[make(0.0, 0.0), make(1.0, 0.0)],
				];
				let l = mat![
					[make(1.0, 0.0), make(0.0, 0.0)],
					[make(0.0, 0.0), make(0.0, 0.0)],
				];
				reduce(a.as_mut(), l.as_ref(), Par::Seq);
			}
		}
	};
}

suite!(
	real32,
	f32,
	|r, _| r as f32,
	|x| (x.to_bits() as u64, 0),
	-129,
	-140
);
suite!(real64, f64, |r, _| r, |x| (x.to_bits(), 0), -1025, -1050);
suite!(
	cplx32,
	c32,
	|r, i| c32::new(r as f32, i as f32),
	|x| (x.re.to_bits() as u64, x.im.to_bits() as u64),
	-129,
	-140
);
suite!(
	cplx64,
	c64,
	c64::new,
	|x| (x.re.to_bits(), x.im.to_bits()),
	-1025,
	-1050
);

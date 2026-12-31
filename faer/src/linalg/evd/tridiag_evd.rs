use super::EvdError;
mod repair;
pub(super) mod secular;
use crate::internal_prelude::*;
use crate::perm::swap_cols_idx;
use crate::utils::thread::join_raw;
use linalg::householder::*;
use linalg::jacobi::JacobiRotation;
use linalg::matmul::{dot, matmul};
use linalg::svd::bidiag_svd::secular_eq_root_finder;
/// Scales `(diag, offdiag)` into the range where the algorithm's squares and
/// reciprocals stay finite, and returns the factor that takes the computed
/// eigenvalues back to the input scale. LAPACK's `dsteqr` rescales `anorm` the
/// same way: a spectrum that is finite can still overflow a shift or underflow
/// a reciprocal.
fn normalize_range<T: RealField>(
	diag: &mut ColMut<'_, T, usize, ContiguousFwd>,
	offdiag: &mut ColMut<'_, T, usize, ContiguousFwd>,
) -> T {
	let anorm = &diag.rb().norm_max().fmax(offdiag.rb().norm_max());
	// below `lo` the square of an entry of size `eps * anorm` underflows, above
	// `hi` the sweep overflows. `hi` is DSTERF's `SSFMAX = SQRT(SAFMAX) / THREE` (`SRC/dsterf.f`,
	// the `ANORM .GT. SSFMAX` rescale): the bare `sqrt(max_positive)` only keeps an entry squared
	// finite, but a sweep forms `gamma^2` with `gamma` up to `2 anorm`, then `p + e^2` (up to
	// `5 anorm^2`), so the factor 3 is what keeps those finite (colmat-rs#312: `Err` at 5e153,
	// wrong eigenvalues at 6e153 without it).
	let lo = &(min_positive::<T>().sqrt() / eps::<T>());
	let hi = &(max_positive::<T>().sqrt() / from_f64::<T>(3.0));
	if *anorm == zero() || (*anorm > *lo && *anorm < *hi) {
		return one();
	}
	// dividing by `anorm` also works where its reciprocal has no finite value,
	// which is what a subnormal norm would ask for
	for x in diag.rb_mut().iter_mut() {
		*x = x.copy() / anorm;
	}
	for x in offdiag.rb_mut().iter_mut() {
		*x = x.copy() / anorm;
	}
	anorm.copy()
}
/// Applies the rotations of one implicit QR sweep to `u` from the right: rotation `j` mixes columns
/// `j + 1` and `j` exactly as `JacobiRotation { c: c[j], s: s[j] }.apply_on_the_right_in_place(
/// u.two_cols_mut(j + 1, j))` would, element for element (the same fused operations, and the
/// identity rotation skipped), so the result is bit for bit the one of the rotation-at-a-time loop.
///
/// The loop order is what differs: a strip of rows stays in registers while the whole sequence
/// is applied to it, so a column is loaded and stored once per sweep instead of twice, and the
/// per-rotation call (dispatch, SIMD context, head and tail) is paid once per sweep. At f64
/// n = 128 one thread the rotation-at-a-time loop spent about 1.2 ms of the 2.4 ms `eigh` call
/// there (tensor4all/colmat-rs#234).
fn apply_rotation_sequence<T: RealField>(
	u: MatMut<'_, T, usize, usize, ContiguousFwd>,
	c: &[T],
	s: &[T],
) {
	// `ComplexField`, as `dispatch!` instantiates it for every scalar; only real ones reach it
	struct Impl<'a, 'N, T: ComplexField> {
		u: MatMut<'a, T, Dim<'N>, usize, ContiguousFwd>,
		c: &'a [T],
		s: &'a [T],
	}
	#[inline(always)]
	fn strip<
		'N,
		T: ComplexField,
		S: pulp::Simd,
		I: crate::utils::simd::SimdIndex<'N, T, S> + Copy,
		const B: usize,
	>(
		simd: &SimdCtx<'N, T, S>,
		u: &mut MatMut<'_, T, Dim<'N>, usize, ContiguousFwd>,
		c: &[T],
		s: &[T],
		idx: [I; B],
	) {
		let mut carry: [T::SimdVec<S>; B] =
			core::array::from_fn(|b| simd.read((*u).rb().col(0), idx[b]));
		for j in 0..c.len() {
			let mut next: [T::SimdVec<S>; B] = core::array::from_fn(|b| {
				simd.read((*u).rb().col(j + 1), idx[b])
			});
			// the rotation `apply_on_the_right_in_place` applies on the left of the transposed
			// pair: `(c, -s)`, skipped when it is the identity
			let (cj, sj) = (&c[j], &-&s[j]);
			if !(*cj == one::<T>() && *sj == zero::<T>()) {
				let cr = simd.splat_real(cj.real());
				let sv = simd.splat(sj);
				for b in 0..B {
					let (xx, yy) = (next[b], carry[b]);
					next[b] = simd.conj_mul_add(
						simd.neg(sv),
						yy,
						simd.mul_real(xx, cr),
					);
					carry[b] = simd.mul_add(sv, xx, simd.mul_real(yy, cr));
				}
			}
			for b in 0..B {
				simd.write(u.rb_mut().col_mut(j), idx[b], carry[b]);
			}
			carry = next;
		}
		for b in 0..B {
			simd.write(u.rb_mut().col_mut(c.len()), idx[b], carry[b]);
		}
	}
	impl<T: ComplexField> pulp::WithSimd for Impl<'_, '_, T> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self { mut u, c, s } = self;
			let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), u.nrows());
			let (head, body, items, tail) = simd.batch_indices::<4>();
			if let Some(i) = head {
				strip(&simd, &mut u, c, s, [i]);
			}
			for i in body {
				strip(&simd, &mut u, c, s, i);
			}
			for i in items {
				strip(&simd, &mut u, c, s, [i]);
			}
			if let Some(i) = tail {
				strip(&simd, &mut u, c, s, [i]);
			}
		}
	}
	let n = c.len();
	crate::debug_assert!(all(s.len() == n, u.ncols() == n + 1));
	with_dim!(N, u.nrows());
	dispatch!(
		Impl {
			u: u.as_row_shape_mut(N),
			c,
			s
		},
		Impl,
		T
	)
}
/// Rotations of a sweep applied to `u` together by [`apply_rotation_sequence`]: a strip of rows
/// walks `ROTATION_CHUNK + 1` columns per call. In a D&C leaf `u` is a block of the whole matrix's
/// `u`, so those columns can be 4 KiB apart and share an L1 set; a chunk keeps the strip's column
/// streams within the associativity of an L1 (eight ways or more) and within the streams a
/// prefetcher follows. `eigh` f64, one thread, ms (tensor4all/colmat-rs#234, CPU 4 of the
/// development host; the whole sweep in one call is the last column):
///
/// | n   | 2      | 4      | 8      | 16     | 32     | sweep  | before |
/// |-----|--------|--------|--------|--------|--------|--------|--------|
/// | 64  | 0.484  | 0.474  | 0.459  | 0.453  | 0.455  | 0.460  | 0.505  |
/// | 128 | 2.374  | 2.228  | 2.180  | 2.154  | 2.163  | 2.179  | 2.378  |
/// | 256 | 10.087 | 9.856  | 9.705  | 9.778  | 9.694  | 9.814  | 10.076 |
/// | 512 | 49.47  | 50.12  | 48.97  | 50.21  | 54.44  | 58.02  | 50.42  |
const ROTATION_CHUNK: usize = 8;
/// Room for one QR sweep's rotations: the cosines and the sines, at least `n - 1` each.
pub(crate) type SweepRotations<'a, T> = (
	ColMut<'a, T, usize, ContiguousFwd>,
	ColMut<'a, T, usize, ContiguousFwd>,
);
/// The implicit QR iteration (DSTEQR's QR branch) on a symmetric tridiagonal matrix, with the
/// rotations accumulated into `u` when it is given.
///
/// `rotations` is room for one sweep's rotations (two columns of at least `n - 1` entries). With
/// it and a column-major `u` of a SIMD scalar, a sweep's rotations are applied to `u` together
/// once the sweep is chased ([`apply_rotation_sequence`]); otherwise each is applied as it is
/// made. The two give the same bits.
pub(crate) fn qr_algorithm<T: RealField>(
	diag: ColMut<'_, T, usize, ContiguousFwd>,
	offdiag: ColMut<'_, T, usize, ContiguousFwd>,
	u: Option<MatMut<'_, T, usize, usize>>,
	rotations: Option<SweepRotations<'_, T>>,
) -> Result<(), EvdError> {
	let n = diag.nrows();
	let mut u = u;
	let mut diag = diag;
	let mut offdiag = offdiag;
	if let Some(mut u) = u.rb_mut() {
		u.fill(zero());
		u.diagonal_mut().fill(one());
	}
	if n <= 1 {
		return Ok(());
	}
	let eps = &eps::<T>();
	let sml = &min_positive::<T>();
	let scale = &normalize_range(&mut diag, &mut offdiag);
	if n == 2 {
		let a = &diag[0].copy();
		let d = &diag[1].copy();
		let b = &offdiag[0].copy();
		let half = &from_f64::<T>(0.5);
		let t0 = &(a - d).hypot(b.mul_pow2(from_f64::<T>(2.0))).mul_pow2(half);
		let sum = &(a + d);
		// halve before summing only when the trace overflows: halving a
		// subnormal is not exact, so the direct form is kept where it works
		let t1 = &(if sum.is_finite() {
			sum.mul_pow2(half)
		} else {
			a.mul_pow2(half) + d.mul_pow2(half)
		});
		let r0 = &(t1 - t0);
		let r1 = &(t1 + t0);
		let tol = &(r0.abs().fmax(r1.abs()) * eps);
		if let Some(mut u) = u.rb_mut() {
			if r1 - r0 <= *tol {
				u[(0, 0)] = one();
				u[(1, 0)] = zero();
				u[(0, 1)] = zero();
				u[(1, 1)] = one();
			} else if b.abs() <= *tol {
				if diag[0] < diag[1] {
					u[(0, 0)] = one();
					u[(1, 0)] = zero();
					u[(0, 1)] = zero();
					u[(1, 1)] = one();
				} else {
					u[(0, 0)] = zero();
					u[(1, 0)] = one();
					u[(0, 1)] = one();
					u[(1, 1)] = zero();
				}
			} else {
				let tau = ((d - a) / b).mul_pow2(half);
				let mut t = (tau.abs() + tau.hypot(one::<T>())).recip();
				if tau < zero() {
					t = -t;
				}
				let c = &t.hypot(one::<T>());
				let s = &(c * t);
				let r = &c.hypot(s);
				let c = &(c / r);
				let s = &(s / r);
				let r0_r = &((c * a - s * b) / c);
				if (r0 - r0_r).abs() < r1 - r0_r {
					u[(0, 0)] = c.copy();
					u[(1, 0)] = -s;
					u[(0, 1)] = s.copy();
					u[(1, 1)] = c.copy();
				} else {
					u[(0, 1)] = c.copy();
					u[(1, 1)] = -s;
					u[(0, 0)] = s.copy();
					u[(1, 0)] = c.copy();
				}
			}
		}
		diag[0] = r0 * scale;
		diag[1] = r1 * scale;
		return Ok(());
	}
	let mut end = n - 1;
	let mut start = 0;
	// a sweep's rotations, applied to `u` together after the chase
	let mut deferred = match (u.rb_mut(), rotations) {
		(Some(u), Some((rc, rs)))
			if const { T::SIMD_CAPABILITIES.is_simd() }
				&& u.row_stride() == 1
				&& rc.nrows() + 1 >= n
				&& rs.nrows() + 1 >= n =>
		{
			Some((rc, rs))
		},
		_ => None,
	};
	let max_iters = Ord::max(30, nbits::<T>() / 2)
		.saturating_mul(n)
		.saturating_mul(n);
	for iter in 0..max_iters {
		for i in start..end {
			if offdiag[i].abs() < *sml
				|| offdiag[i].abs() < eps * &diag[i].hypot(&diag[i + 1])
			{
				offdiag[i] = zero();
			}
		}
		while end > 0 && (offdiag[end - 1] == zero()) {
			end -= 1;
		}
		if end == 0 {
			break;
		}
		if iter + 1 == max_iters {
			for x in diag.rb_mut().iter_mut() {
				*x *= scale;
			}
			for x in offdiag.rb_mut().iter_mut() {
				*x *= scale;
			}
			return Err(EvdError::NoConvergence);
		}
		start = end - 1;
		while start > 0 && !(offdiag[start - 1] == zero()) {
			start -= 1;
		}
		{
			// The shift and the implicit QR step below translate the QR branch
			// (labels 90-140) of DSTEQR, `SRC/dsteqr.f` of Reference-LAPACK
			// release v3.12.1, commit 6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca
			// (https://github.com/Reference-LAPACK/lapack). Material changes:
			// faer's block splitting, deflation test, ordering and eigenvector
			// update are kept, and `make_givens` replaces DLARTG. LAPACK's
			// copyright notice and license terms are in
			// `faer/COPYING.LAPACK.BSD` (see `NOTICE`).
			//
			// Shift `g = diag[start] - mu`, where `mu` is the eigenvalue of the
			// trailing 2x2 block that is nearest to `diag[end]`.
			let p0 = diag[end].copy();
			let e = &offdiag[end - 1].copy();
			let g0 = (&diag[end - 1] - &p0) / (e + e);
			let r0 = g0.hypot(one::<T>());
			let sgn = &(if g0 >= zero() { r0.copy() } else { -r0 });
			// implicit QR step, chased from `start` to `end`. `p` carries the
			// correction that the previous rotation applied to the entry being
			// visited, so a diagonal is updated as `g + p` instead of being
			// re-rounded as `c^2 d - 2 c s e + s^2 d'` on every rotation (#76).
			let two = &from_f64::<T>(2.0);
			let mut g = &diag[start] - &p0 + e / (g0 + sgn);
			let mut c = one::<T>();
			let mut s = one::<T>();
			let mut p = zero::<T>();
			for k in start..end {
				let ek = &offdiag[k].copy();
				let f = &(&s * ek);
				let b = &(&c * ek);
				let rot = JacobiRotation::make_givens(g.copy(), f.copy());
				if k > start {
					offdiag[k - 1] = &rot.c * &g - &rot.s * f;
				}
				// `make_givens` and `dlartg` describe the same rotation but
				// carry opposite signs for its sine; the update below is the
				// `dlartg` one.
				s = -&rot.s;
				c = rot.c.copy();
				g = &diag[k] - &p;
				let r = &((&diag[k + 1] - &g) * &s + (&c * b).mul_pow2(two));
				p = &s * r;
				diag[k] = &g + &p;
				g = &c * r - b;
				if let Some((rc, rs)) = deferred.as_mut() {
					rc[k - start] = rot.c.copy();
					rs[k - start] = rot.s.copy();
				} else if let Some(u) = u.rb_mut() {
					rot.apply_on_the_right_in_place(u.two_cols_mut(k + 1, k));
				}
			}
			diag[end] = &diag[end] - &p;
			offdiag[end - 1] = g;
			if let (Some((rc, rs)), Some(mut u)) =
				(deferred.as_mut(), u.rb_mut())
			{
				let len = end - start;
				let rc = &rc.rb_mut().as_slice_mut()[..len];
				let rs = &rs.rb_mut().as_slice_mut()[..len];
				let mut j = 0;
				while j < len {
					let k = Ord::min(ROTATION_CHUNK, len - j);
					apply_rotation_sequence(
						u.rb_mut()
							.get_mut(.., start + j..start + j + k + 1)
							.try_as_col_major_mut()
							.unwrap(),
						&rc[j..j + k],
						&rs[j..j + k],
					);
					j += k;
				}
			}
		}
	}
	for i in 0..n - 1 {
		let mut idx = i;
		let mut min = diag[i].copy();
		for k in i + 1..n {
			if diag[k] < min {
				idx = k;
				min = diag[k].copy();
			}
		}
		if idx != i {
			let (a, b) = (diag[i].copy(), diag[idx].copy());
			diag[i] = b;
			diag[idx] = a;
			if let Some(mut u) = u.rb_mut() {
				swap_cols_idx(u.rb_mut(), i, idx);
			}
		}
	}
	for x in diag.rb_mut().iter_mut() {
		*x *= scale;
	}
	Ok(())
}

/// Eigenvalues of `[[a, b], [b, c]]` (DLAE2): the one of larger magnitude first.
fn eig2_values<T: RealField>(a: &T, b: &T, c: &T) -> (T, T) {
	let sm = &(a + c);
	let df = &(a - c);
	let adf = &df.abs();
	let tb = &(b + b);
	let ab = &tb.abs();
	let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
	let (big, small) = if adf > ab { (adf, ab) } else { (ab, adf) };
	let rt = &(if *big == zero() {
		zero::<T>()
	} else {
		let q = &(small / big);
		big * (q * q + one::<T>()).sqrt()
	});
	let half = &from_f64::<T>(0.5);
	if *sm < zero() {
		let rt1 = (sm - rt) * half;
		let rt2 = (acmx / &rt1) * acmn - (b / &rt1) * b;
		(rt1, rt2)
	} else if *sm > zero() {
		let rt1 = (sm + rt) * half;
		let rt2 = (acmx / &rt1) * acmn - (b / &rt1) * b;
		(rt1, rt2)
	} else {
		(rt * half, -(rt * half))
	}
}
/// Eigenvalues only of a symmetric tridiagonal matrix by the Pal-Walker-Kahan variant of the
/// implicit QL/QR iteration (DSTERF's formulation, `SRC/dsterf.f` of Reference-LAPACK; LAPACK's
/// copyright notice and license terms are in `faer/COPYING.LAPACK.BSD`, see `NOTICE`).
///
/// The iteration runs on the squares of the off-diagonal entries and forms no rotation: a step is
/// a handful of multiply-adds and divisions with no square root and no `hypot`, which is what
/// [`qr_algorithm`] pays per rotation (`make_givens`) when it has no vectors to accumulate.
/// Results are not bit for bit those of [`qr_algorithm`] (the two round differently).
pub(crate) fn sterf<T: RealField>(
	diag: ColMut<'_, T, usize, ContiguousFwd>,
	offdiag: ColMut<'_, T, usize, ContiguousFwd>,
) -> Result<(), EvdError> {
	let n = diag.nrows();
	let mut d = diag;
	let mut e = offdiag;
	if n <= 1 {
		return Ok(());
	}
	let eps = &eps::<T>();
	let eps2 = &(eps * eps);
	let scale = &normalize_range(&mut d, &mut e);
	let two = &from_f64::<T>(2.0);
	let nmaxit = n.saturating_mul(30);
	let mut jtot = 0usize;
	let mut l1 = 0usize;
	let mut failed = false;
	// `e[i]` joins `d[i]` and `d[i + 1]`; the entries of a block are squared when it is taken up
	'blocks: while l1 < n {
		if l1 > 0 {
			e[l1 - 1] = zero();
		}
		let mut m = n - 1;
		for i in l1..n - 1 {
			let tst = e[i].abs();
			if tst <= d[i].abs().sqrt() * d[i + 1].abs().sqrt() * eps {
				e[i] = zero();
				m = i;
				break;
			}
		}
		let (lsv, lendsv) = (l1, m);
		l1 = m + 1;
		if lendsv == lsv {
			continue;
		}
		for i in lsv..lendsv {
			e[i] = &e[i] * &e[i];
		}
		// the end with the smaller diagonal entry is chased towards: QL (`l <= lend`) or QR
		let (mut l, lend) = if d[lendsv].abs() < d[lsv].abs() {
			(lendsv as isize, lsv as isize)
		} else {
			(lsv as isize, lendsv as isize)
		};
		if lend >= l {
			// QL iteration
			loop {
				let mut m = lend;
				if l != lend {
					for i in l..lend {
						let iu = i as usize;
						if e[iu].abs() <= eps2 * d[iu].abs() * d[iu + 1].abs() {
							m = i;
							break;
						}
					}
				}
				if m < lend {
					e[m as usize] = zero();
				}
				let lu = l as usize;
				let mut p = d[lu].copy();
				if m == l {
					d[lu] = p;
					l += 1;
					if l <= lend {
						continue;
					}
					break;
				}
				if m == l + 1 {
					let rte = e[lu].sqrt();
					let (rt1, rt2) = eig2_values(&d[lu], &rte, &d[lu + 1]);
					d[lu] = rt1;
					d[lu + 1] = rt2;
					e[lu] = zero();
					l += 2;
					if l <= lend {
						continue;
					}
					break;
				}
				if jtot == nmaxit {
					failed = true;
					break;
				}
				jtot += 1;
				let mu = m as usize;
				let rte = &e[lu].sqrt();
				let sigma0 = (&d[lu + 1] - &p) / (rte * two);
				let r = sigma0.hypot(one::<T>());
				let sgn = if sigma0 >= zero() { r } else { -r };
				let sigma = &(&p - rte / (&sigma0 + sgn));
				let mut c = one::<T>();
				let mut s = zero::<T>();
				let mut gamma = &d[mu] - sigma;
				p = &gamma * &gamma;
				for i in (lu..mu).rev() {
					let bb = e[i].copy();
					let r = &p + &bb;
					if i != mu - 1 {
						e[i + 1] = &s * &r;
					}
					let oldc = c.copy();
					c = &p / &r;
					s = &bb / &r;
					let oldgam = gamma.copy();
					let alpha = d[i].copy();
					gamma = &c * (&alpha - sigma) - &s * &oldgam;
					d[i + 1] = &oldgam + (&alpha - &gamma);
					p = if c != zero() {
						(&gamma * &gamma) / &c
					} else {
						&oldc * &bb
					};
				}
				e[lu] = &s * &p;
				d[lu] = sigma + &gamma;
			}
		} else {
			// QR iteration
			loop {
				let mut m = lend;
				if l != lend {
					let mut i = l;
					while i > lend {
						let iu = i as usize;
						if e[iu - 1].abs()
							<= eps2 * d[iu].abs() * d[iu - 1].abs()
						{
							m = i;
							break;
						}
						i -= 1;
					}
				}
				if m > lend {
					e[m as usize - 1] = zero();
				}
				let lu = l as usize;
				let mut p = d[lu].copy();
				if m == l {
					d[lu] = p;
					l -= 1;
					if l >= lend {
						continue;
					}
					break;
				}
				if m == l - 1 {
					let rte = e[lu - 1].sqrt();
					let (rt1, rt2) = eig2_values(&d[lu], &rte, &d[lu - 1]);
					d[lu] = rt1;
					d[lu - 1] = rt2;
					e[lu - 1] = zero();
					l -= 2;
					if l >= lend {
						continue;
					}
					break;
				}
				if jtot == nmaxit {
					failed = true;
					break;
				}
				jtot += 1;
				let mu = m as usize;
				let rte = &e[lu - 1].sqrt();
				let sigma0 = (&d[lu - 1] - &p) / (rte * two);
				let r = sigma0.hypot(one::<T>());
				let sgn = if sigma0 >= zero() { r } else { -r };
				let sigma = &(&p - rte / (&sigma0 + sgn));
				let mut c = one::<T>();
				let mut s = zero::<T>();
				let mut gamma = &d[mu] - sigma;
				p = &gamma * &gamma;
				for i in mu..lu {
					let bb = e[i].copy();
					let r = &p + &bb;
					if i != mu {
						e[i - 1] = &s * &r;
					}
					let oldc = c.copy();
					c = &p / &r;
					s = &bb / &r;
					let oldgam = gamma.copy();
					let alpha = d[i + 1].copy();
					gamma = &c * (&alpha - sigma) - &s * &oldgam;
					d[i] = &oldgam + (&alpha - &gamma);
					p = if c != zero() {
						(&gamma * &gamma) / &c
					} else {
						&oldc * &bb
					};
				}
				e[lu - 1] = &s * &p;
				d[lu] = sigma + &gamma;
			}
		}
		if failed {
			break 'blocks;
		}
	}
	for x in d.rb_mut().iter_mut() {
		*x *= scale;
	}
	if failed {
		for x in e.rb_mut().iter_mut() {
			*x = x.sqrt() * scale;
		}
		return Err(EvdError::NoConvergence);
	}
	// ascending order (selection sort, as `qr_algorithm`'s)
	for i in 0..n - 1 {
		let mut idx = i;
		let mut min = d[i].copy();
		for k in i + 1..n {
			if d[k] < min {
				idx = k;
				min = d[k].copy();
			}
		}
		if idx != i {
			let (a, b) = (d[i].copy(), d[idx].copy());
			d[i] = b;
			d[idx] = a;
		}
	}
	Ok(())
}
#[allow(clippy::toplevel_ref_arg)] // `ref` parameter keeps the upstream signature; the body wants `&T` without derefing each use
fn secular_eq<T: RealField>(
	ref shift: T,
	ref mu: T,
	d: ColRef<'_, T, usize, ContiguousFwd>,
	z: ColRef<'_, T, usize, ContiguousFwd>,
	rho_recip: T,
) -> T {
	with_dim!(n, d.nrows());
	let d = d.as_row_shape(n);
	let z = z.as_row_shape(n);
	let mut res = rho_recip;
	for i in n.indices() {
		let d = &d[i].copy();
		let z = &z[i].copy();
		res += z * (z / ((d - shift) - mu));
	}
	res
}
#[allow(clippy::toplevel_ref_arg)] // `ref` parameter keeps the upstream signature; the body wants `&T` without derefing each use
fn batch_secular_eq<const N: usize, T: RealField>(
	shift: &[T; N],
	mu: &[T; N],
	d: ColRef<'_, T, usize, ContiguousFwd>,
	z: ColRef<'_, T, usize, ContiguousFwd>,
	ref rho_recip: T,
) -> [T; N] {
	with_dim!(n, d.nrows());
	let d = d.as_row_shape(n);
	let z = z.as_row_shape(n);
	let mut res = [(); N].map(|_| rho_recip.copy());
	for i in n.indices() {
		let d = &d[i].copy();
		let z = &z[i].copy();
		for ((res, mu), shift) in
			res.iter_mut().zip(mu.iter()).zip(shift.iter())
		{
			*res += z * (z / ((d - shift) - mu));
		}
	}
	res
}
/// The width the root loop of a merge with `k` non deflated poles runs at on `par` (1:
/// serial): the widest width that pays for the loop's estimated serial time, `k^2` units of
/// [`secular_roots`](crate::utils::cost::rate::secular_roots), one section, never more than `k`.
///
/// It is a function of `k`, the degree of `par` and the host's cost table only, never of
/// scheduling. A `Par::Seq` or a one-thread team gives 1.
fn secular_width<T: RealField>(par: &Par, k: usize) -> usize {
	crate::utils::cost::par_width_upto_region::<T>(
		par,
		k.saturating_mul(k),
		crate::utils::cost::rate::secular_roots(),
		1,
		k,
	)
}

/// One root of the secular equation of a merge: the root in `(d[i], d[i + 1])`, or above
/// `d[n - 1]` for the last one, as `(shift, mu)` with the root equal to `shift + mu`. Reads only
/// `d`, `z` and `rho`, so every root is independent of every other.
#[inline(always)]
fn secular_root<T: RealField, const SHIFT_LAST: bool>(
	i: usize,
	d: ColRef<'_, T, usize, ContiguousFwd>,
	z: ColRef<'_, T, usize, ContiguousFwd>,
	rho: &T,
	rho_recip: &T,
	n: usize,
) -> (T, T) {
	let last = i == n - 1;
	let shifted = SHIFT_LAST && last;
	if shifted && n == 1 {
		return (d[0].copy(), (rho * &z[0]) * &z[0]);
	}
	let left = if shifted { zero() } else { d[i].copy() };
	let right = if last {
		&left + rho * z.squared_norm_l2()
	} else {
		d[i + 1].copy()
	};
	let d = d.subrows(0, n);
	let z = z.subrows(0, n);
	// For the public last root, keep the bound separate from the last pole.
	let (shift, mu) = secular_eq_root_finder(
		&|shift, mu| {
			if shifted {
				secular_eq(d[i].copy(), shift + mu, d, z, rho_recip.copy())
			} else {
				secular_eq(shift, mu, d, z, rho_recip.copy())
			}
		},
		&|shift, mu| {
			if shifted {
				let shifts = [(); 4].map(|_| d[i].copy());
				let offsets = core::array::from_fn(|j| &shift[j] + &mu[j]);
				batch_secular_eq(&shifts, &offsets, d, z, rho_recip.copy())
			} else {
				batch_secular_eq(shift, mu, d, z, rho_recip.copy())
			}
		},
		left,
		right,
		last,
	);
	(if shifted { d[i].copy() } else { shift }, mu)
}

/// Solves the `non_deflated` roots of the secular equation into `(shifts, mus)` and writes the
/// deflated entries as `(0, d[i])`.
///
/// With a team, the roots are dealt out in contiguous blocks over [`secular_width`]
/// participants (tensor4all/faer#391). Each root is computed by [`secular_root`] alone, with no
/// arithmetic shared between roots, so its bits do not depend on which participant computes it
/// or on how the roots are split: the output is bitwise identical to the serial loop for every
/// width and every thread count. Without a team, or when the split does not pay, the loop is
/// the serial one.
fn compute_eigenvalues<T: RealField>(
	mut mus: ColMut<'_, T, usize, ContiguousFwd>,
	mut shifts: ColMut<'_, T, usize, ContiguousFwd>,
	d: ColRef<'_, T, usize, ContiguousFwd>,
	z: ColRef<'_, T, usize, ContiguousFwd>,
	rho: T,
	non_deflated: usize,
	par: Par,
) {
	let n = non_deflated;
	let full_n = d.nrows();
	let width = secular_width::<T>(&par, n);
	if const { T::IS_NATIVE_F64 } {
		// SAFETY: `T::IS_NATIVE_F64` guarantees `T` is `f64`.
		let d_slice: &[f64] =
			unsafe { crate::hacks::coerce(d.subrows(0, n).as_slice()) };
		let z_slice: &[f64] =
			unsafe { crate::hacks::coerce(z.subrows(0, n).as_slice()) };
		let mus_slice: &mut [f64] = unsafe {
			crate::hacks::coerce(mus.rb_mut().subrows_mut(0, n).as_slice_mut())
		};
		let shifts_slice: &mut [f64] = unsafe {
			crate::hacks::coerce(
				shifts.rb_mut().subrows_mut(0, n).as_slice_mut(),
			)
		};
		let rho_f64: f64 = unsafe { crate::hacks::coerce(rho) };
		secular::compute_eigenvalues_f64(
			mus_slice,
			shifts_slice,
			d_slice,
			z_slice,
			rho_f64,
			width,
			par,
		);
	} else if const { T::IS_NATIVE_F32 } {
		// SAFETY: `T::IS_NATIVE_F32` guarantees `T` is `f32`.
		let d_slice: &[f32] =
			unsafe { crate::hacks::coerce(d.subrows(0, n).as_slice()) };
		let z_slice: &[f32] =
			unsafe { crate::hacks::coerce(z.subrows(0, n).as_slice()) };
		let mus_slice: &mut [f32] = unsafe {
			crate::hacks::coerce(mus.rb_mut().subrows_mut(0, n).as_slice_mut())
		};
		let shifts_slice: &mut [f32] = unsafe {
			crate::hacks::coerce(
				shifts.rb_mut().subrows_mut(0, n).as_slice_mut(),
			)
		};
		let rho_f32: f32 = unsafe { crate::hacks::coerce(rho) };
		secular::compute_eigenvalues_f32(
			mus_slice,
			shifts_slice,
			d_slice,
			z_slice,
			rho_f32,
			width,
			par,
		);
	} else {
		let rho = &rho;
		let rho_recip = &rho.recip();
		if width < 2 {
			for i in 0..n {
				let (shift, mu) =
					secular_root::<T, false>(i, d, z, rho, rho_recip, n);
				shifts[i] = shift;
				mus[i] = mu;
			}
		} else {
			#[cfg(feature = "rayon")]
			{
				use rayon::prelude::*;
				let mus = mus.rb_mut().subrows_mut(0, n).as_slice_mut();
				let shifts = shifts.rb_mut().subrows_mut(0, n).as_slice_mut();
				crate::utils::thread::with_width(par, width, |par| {
					crate::utils::thread::for_each(
						par,
						width,
						mus.par_iter_mut()
							.zip(shifts.par_iter_mut())
							.enumerate(),
						|(i, (mu, shift))| {
							let (s, m) = secular_root::<T, false>(
								i, d, z, rho, rho_recip, n,
							);
							*shift = s;
							*mu = m;
						},
					)
				});
			}
			#[cfg(not(feature = "rayon"))]
			unreachable!("a width of two or more needs a team");
		}
	}
	for i in n..full_n {
		shifts[i] = zero();
		mus[i] = d[i].copy();
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn divide_and_conquer_recurse<T: RealField>(
	mut diag: ColMut<'_, T, usize, ContiguousFwd>,
	mut offdiag: ColMut<'_, T, usize, ContiguousFwd>,
	mut u: MatMut<'_, T, usize, usize>,
	mut par: Par,
	pl_before: &mut [usize],
	pl_after: &mut [usize],
	pr: &mut [usize],
	run_info: &mut [usize],
	mut z: ColMut<'_, T, usize, ContiguousFwd>,
	mut permuted_diag: ColMut<'_, T, usize, ContiguousFwd>,
	mut permuted_z: ColMut<'_, T, usize, ContiguousFwd>,
	mut householder: ColMut<'_, T, usize, ContiguousFwd>,
	mut mus: ColMut<'_, T, usize, ContiguousFwd>,
	mut shifts: ColMut<'_, T, usize, ContiguousFwd>,
	mut repaired_u: MatMut<'_, T, usize, usize, ContiguousFwd>,
	mut tmp: MatMut<'_, T, usize, usize, ContiguousFwd>,
	qr_fallback_threshold: usize,
) -> Result<(), EvdError> {
	let n = diag.nrows();
	let qr_fallback_threshold = Ord::max(qr_fallback_threshold, 4);
	if n <= qr_fallback_threshold {
		// `mus` and `shifts` are the merge's, unused below a leaf: room for a sweep's rotations
		return qr_algorithm(diag, offdiag, Some(u), Some((mus, shifts)));
	}
	let n1 = n / 2;
	let mut rho = offdiag[n1 - 1].copy();
	let (mut diag0, mut diag1) = diag.rb_mut().split_at_row_mut(n1);
	let (offdiag0, offdiag1) = offdiag.rb_mut().split_at_row_mut(n1 - 1);
	let offdiag1 = offdiag1.split_at_row_mut(1).1;
	diag0[n1 - 1] -= rho.abs();
	diag1[0] -= rho.abs();
	let (mut u0, _, _, mut u1) = u.rb_mut().split_at_mut(n1, n1);
	{
		let (pl_before0, pl_before1) = pl_before.split_at_mut(n1);
		let (pl_after0, pl_after1) = pl_after.split_at_mut(n1);
		let (pr0, pr1) = pr.split_at_mut(n1);
		let (run_info0, run_info1) = run_info.split_at_mut(n1);
		let (z0, z1) = z.rb_mut().split_at_row_mut(n1);
		let (permuted_diag0, permuted_diag1) =
			permuted_diag.rb_mut().split_at_row_mut(n1);
		let (permuted_z0, permuted_z1) =
			permuted_z.rb_mut().split_at_row_mut(n1);
		let (householder0, householder1) =
			householder.rb_mut().split_at_row_mut(n1);
		let (mus0, mus1) = mus.rb_mut().split_at_row_mut(n1);
		let (shift0, shift1) = shifts.rb_mut().split_at_row_mut(n1);
		let (repaired_u0, _, _, repaired_u1) =
			repaired_u.rb_mut().split_at_mut(n1, n1);
		let (tmp0, _, _, tmp1) = tmp.rb_mut().split_at_mut(n1, n1);
		let mut r0 = Ok(());
		let mut r1 = Ok(());
		// one section for the join of the two halves, each a whole solve of size `n / 2`
		let join_par = if crate::utils::cost::halves_pays::<T>(
			&par,
			n,
			crate::utils::cost::rate::tridiag_evd_dc(),
			2,
		) {
			par.reborrow()
		} else {
			Par::Seq
		};
		join_raw(
			|par| {
				r0 = divide_and_conquer_recurse(
					diag0,
					offdiag0,
					u0.rb_mut(),
					par,
					pl_before0,
					pl_after0,
					pr0,
					run_info0,
					z0,
					permuted_diag0,
					permuted_z0,
					householder0,
					mus0,
					shift0,
					repaired_u0,
					tmp0,
					qr_fallback_threshold,
				);
			},
			|par| {
				r1 = divide_and_conquer_recurse(
					diag1,
					offdiag1,
					u1.rb_mut(),
					par,
					pl_before1,
					pl_after1,
					pr1,
					run_info1,
					z1,
					permuted_diag1,
					permuted_z1,
					householder1,
					mus1,
					shift1,
					repaired_u1,
					tmp1,
					qr_fallback_threshold,
				);
			},
			join_par,
		);
		r0?;
		r1?;
	}
	let mut repaired_u = repaired_u.subrows_mut(0, n);
	let mut tmp = tmp.subrows_mut(0, n);
	let (mut z0, mut z1) = z.rb_mut().split_at_row_mut(n1);
	z0.copy_from(u0.rb().row(n1 - 1).transpose());
	if rho < zero() {
		z!(z1.rb_mut(), u1.rb().row(0).transpose())
			.for_each(|uz!(z, u)| *z = -u);
	} else {
		z1.copy_from(u1.rb().row(0).transpose());
	}
	let inv_sqrt2 = &from_f64::<T>(0.5).sqrt();
	z!(z.rb_mut()).for_each(|uz!(x)| *x *= inv_sqrt2);
	rho = rho.abs().mul_pow2(from_f64::<T>(2.0));
	{
		let mut i = 0usize;
		let mut j = 0usize;
		for p in &mut *pl_before {
			if i == n1 {
				*p = n1 + j;
				j += 1;
			} else if (j == n - n1) || diag[i] < diag[n1 + j] {
				*p = i;
				i += 1;
			} else {
				*p = n1 + j;
				j += 1;
			}
		}
	}
	for (i, &pl_before) in pl_before.iter().enumerate() {
		permuted_diag[i] = diag[pl_before].copy();
	}
	for (i, &pl_before) in pl_before.iter().enumerate() {
		permuted_z[i] = z[pl_before].copy();
	}
	let dmax = &permuted_diag.norm_max();
	let zmax = &permuted_z.norm_max();
	let eps = &eps::<T>();
	let tol = &(from_f64::<T>(8.0) * eps * dmax);
	if &rho * zmax <= *tol {
		let (mut tmp_tl, mut tmp_tr, mut tmp_bl, mut tmp_br) =
			tmp.rb_mut().split_at_mut(n1, n1);
		tmp_tl.copy_from(u0.rb());
		tmp_br.copy_from(u1.rb());
		tmp_tr.fill(zero());
		tmp_bl.fill(zero());
		for (j, &pl_before) in pl_before.iter().enumerate() {
			u.rb_mut().col_mut(j).copy_from(tmp.rb().col(pl_before));
		}
		for (j, diag) in diag.iter_mut().enumerate() {
			*diag = permuted_diag[j].copy();
		}
		return Ok(());
	}
	for i in 0..n {
		let zi = &permuted_z[i].copy();
		if (&rho * zi).abs() <= *tol {
			permuted_z[i] = zero();
		}
	}
	let mut applied_householder = false;
	let mut idx = 0;
	while idx < n {
		let mut run_len = 1;
		let d_prev = &permuted_diag[idx].copy();
		while idx + run_len < n {
			if &permuted_diag[idx + run_len] - d_prev <= *tol {
				permuted_diag[idx + run_len] = d_prev.copy();
				run_len += 1;
			} else {
				break;
			}
		}
		run_info[idx..][..run_len].fill(run_len);
		if run_len > 1 {
			applied_householder = true;
			let mut householder =
				householder.rb_mut().subrows_mut(idx, run_len);
			let mut permuted_z = permuted_z.rb_mut().subrows_mut(idx, run_len);
			householder.copy_from(permuted_z.rb());
			let (tail, head) =
				householder.rb_mut().split_at_row_mut(run_len - 1);
			let head = head.at_mut(0);
			let HouseholderInfo { tau, .. } = make_householder_in_place(
				head,
				tail.as_dyn_stride_mut().reverse_rows_mut(),
			);
			permuted_z.fill(zero());
			permuted_z[run_len - 1] = head.copy();
			*head = tau;
		}
		idx += run_len;
	}
	let mut writer_deflated = 0;
	let mut writer_non_deflated = 0;
	for reader in 0..n {
		let z = permuted_z[reader].copy();
		let d = permuted_diag[reader].copy();
		if z == zero() {
			diag[writer_deflated] = d;
			pr[writer_deflated] = reader;
			writer_deflated += 1;
		} else {
			permuted_z[writer_non_deflated] = z;
			permuted_diag[writer_non_deflated] = d;
			pl_after[writer_non_deflated] = reader;
			writer_non_deflated += 1;
		}
	}
	let non_deflated = writer_non_deflated;
	let deflated = writer_deflated;
	for i in 0..deflated {
		permuted_diag[non_deflated + i] = diag[i].copy();
		pl_after[non_deflated + i] = pr[i];
	}
	compute_eigenvalues(
		mus.rb_mut(),
		shifts.rb_mut(),
		permuted_diag.rb(),
		permuted_z.rb(),
		rho.copy(),
		non_deflated,
		par.reborrow(),
	);
	repair::weights(
		permuted_z.rb_mut(),
		permuted_diag.rb(),
		mus.rb(),
		shifts.rb(),
		non_deflated,
		par.reborrow(),
	);

	let mut eigenvals = z;
	for i in 0..n {
		eigenvals[i] = &mus[i] + &shifts[i];
	}
	for (i, p) in pr.iter_mut().enumerate() {
		*p = i;
	}
	pr.sort_unstable_by(|&i, &j| {
		match PartialOrd::partial_cmp(&eigenvals[i], &eigenvals[j]) {
			Some(ord) => ord,
			None => {
				if eigenvals[i].is_nan() && eigenvals[j].is_nan() {
					core::cmp::Ordering::Equal
				} else if eigenvals[i].is_nan() {
					core::cmp::Ordering::Greater
				} else {
					core::cmp::Ordering::Less
				}
			},
		}
	});
	if !applied_householder {
		for p in pl_after.iter_mut() {
			*p = pl_before[*p];
		}
	}
	repair::vectors(
		repaired_u.rb_mut(),
		pr,
		pl_after,
		permuted_diag.rb(),
		permuted_z.rb(),
		mus.rb(),
		shifts.rb(),
		non_deflated,
		deflated,
		par.reborrow(),
	);

	if applied_householder {
		let mut idx = 0;
		while idx < n {
			let run_len = run_info[idx];
			if run_len > 1 {
				let mut householder =
					householder.rb_mut().subrows_mut(idx, run_len);
				let tau = householder[run_len - 1].copy();
				householder[run_len - 1] = one();
				let householder = householder.rb();
				let mut repaired_u =
					repaired_u.rb_mut().subrows_mut(idx, run_len);
				let tau_inv = &tau.recip();
				for j in 0..n {
					let mut col = repaired_u.rb_mut().col_mut(j);
					let inner = dot::inner_prod(
						householder.as_dyn_stride().transpose(),
						Conj::No,
						col.rb().as_dyn_stride(),
						Conj::No,
					);
					let dot = &(tau_inv * inner);
					z!(col.rb_mut(), householder)
						.for_each(|uz!(u, h)| *u -= dot * h);
				}
			}
			idx += run_len;
		}
		for j in 0..n {
			for (i, &pl_before) in pl_before.iter().enumerate() {
				tmp[(pl_before, j)] = repaired_u[(i, j)].copy();
			}
		}
		core::mem::swap(&mut repaired_u, &mut tmp);
	}
	let (repaired_u_top, repaired_u_bot) = repaired_u.rb().split_at_row(n1);
	let (tmp_top, tmp_bot) = tmp.rb_mut().split_at_row_mut(n1);
	// one section; the two products `n1 x n1` and `(n - n1) x (n - n1)` against `n` columns
	let join_par = if crate::utils::cost::join_pays::<T>(
		&par,
		(n1 * n1 + (n - n1) * (n - n1)).saturating_mul(n),
		crate::utils::cost::rate::gemm_mac(),
		1,
	) {
		par
	} else {
		Par::Seq
	};
	crate::utils::thread::join_raw(
		|par| {
			matmul(tmp_top, Accum::Replace, u0.rb(), repaired_u_top, one(), par)
		},
		|par| {
			matmul(tmp_bot, Accum::Replace, u1.rb(), repaired_u_bot, one(), par)
		},
		join_par,
	);
	u.copy_from(tmp.rb());
	for i in 0..n {
		diag[i] = &mus[pr[i]] + &shifts[pr[i]];
	}
	Ok(())
}
pub(crate) fn divide_and_conquer<T: RealField>(
	mut diag: ColMut<'_, T, usize, ContiguousFwd>,
	mut offdiag: ColMut<'_, T, usize, ContiguousFwd>,
	u: MatMut<'_, T, usize, usize>,
	par: Par,
	stack: &mut MemStack,
	qr_fallback_threshold: usize,
) -> Result<(), EvdError> {
	let n = diag.nrows();
	let scale = &normalize_range(&mut diag, &mut offdiag);
	let (mut pl_before, stack) = stack.make_with(n, |_| 0usize);
	let (mut pl_after, stack) = stack.make_with(n, |_| 0usize);
	let (mut pr, stack) = stack.make_with(n, |_| 0usize);
	let (mut run_info, stack) = stack.make_with(n, |_| 0usize);
	let (mut z, stack) = unsafe { temp_mat_uninit(n, 1, stack) };
	let (mut permuted_diag, stack) = unsafe { temp_mat_uninit(n, 1, stack) };
	let (mut permuted_z, stack) = unsafe { temp_mat_uninit(n, 1, stack) };
	let (mut householder, stack) = unsafe { temp_mat_uninit(n, 1, stack) };
	let (mut mus, stack) = unsafe { temp_mat_uninit(n, 1, stack) };
	let (mut shifts, stack) = unsafe { temp_mat_uninit(n, 1, stack) };
	let (mut repaired_u, stack) = unsafe { temp_mat_uninit(n, n, stack) };
	let (mut tmp, _) = unsafe { temp_mat_uninit(n, n, stack) };
	let res = divide_and_conquer_recurse(
		diag.rb_mut(),
		offdiag.rb_mut(),
		u,
		par,
		&mut pl_before,
		&mut pl_after,
		&mut pr,
		&mut run_info,
		z.as_mat_mut().col_mut(0).try_as_col_major_mut().unwrap(),
		permuted_diag
			.as_mat_mut()
			.col_mut(0)
			.try_as_col_major_mut()
			.unwrap(),
		permuted_z
			.as_mat_mut()
			.col_mut(0)
			.try_as_col_major_mut()
			.unwrap(),
		householder
			.as_mat_mut()
			.col_mut(0)
			.try_as_col_major_mut()
			.unwrap(),
		mus.as_mat_mut().col_mut(0).try_as_col_major_mut().unwrap(),
		shifts
			.as_mat_mut()
			.col_mut(0)
			.try_as_col_major_mut()
			.unwrap(),
		repaired_u.as_mat_mut().try_as_col_major_mut().unwrap(),
		tmp.as_mat_mut().try_as_col_major_mut().unwrap(),
		qr_fallback_threshold,
	);
	for x in diag.iter_mut() {
		*x *= scale;
	}
	res
}
pub(crate) fn divide_and_conquer_scratch<T: ComplexField>(
	n: usize,
	par: ParShape,
) -> StackReq {
	let _ = par;
	StackReq::all_of(&[
		StackReq::new::<usize>(n).array(4),
		temp_mat_scratch::<T>(n, 1).array(6),
		temp_mat_scratch::<T>(n, n).array(2),
	])
}
#[cfg(test)]
mod evd_qr_tests {
	use super::*;
	use crate::utils::approx::*;
	use crate::{ColMut, Mat, assert};
	use dyn_stack::MemBuffer;
	/// A sweep's rotations applied together (`apply_rotation_sequence`, in chunks) give the bits of
	/// the rotation-at-a-time loop: sizes across the chunk and the SIMD strip boundaries, a `u`
	/// that is a block of a larger matrix with a 4 KiB column stride (a D&C leaf's), and spectra
	/// that deflate early (zeros on the off-diagonal) so sweeps start past column 0
	/// (tensor4all/colmat-rs#234).
	#[test]
	fn rotation_sequence_matches_rotation_at_a_time() {
		let mut x = 0x2345_u64;
		let mut rnd = move || {
			x = x
				.wrapping_mul(6364136223846793005)
				.wrapping_add(1442695040888963407);
			(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
		};
		for n in [3usize, 4, 5, 8, 9, 10, 17, 31, 64, 65, 100] {
			for split in [false, true] {
				let diag0: Vec<f64> = (0..n).map(|_| rnd()).collect();
				let mut offdiag0: Vec<f64> = (0..n).map(|_| rnd()).collect();
				offdiag0[n - 1] = 0.0;
				if split {
					offdiag0[n / 3] = 0.0;
				}
				let run = |deferred: bool| {
					let mut diag = diag0.clone();
					let mut offdiag = offdiag0.clone();
					let mut big = Mat::<f64>::full(512, n + 3, f64::NAN);
					let mut rot = Mat::<f64>::zeros(n, 2);
					let (rc, rs) = rot.as_mut().two_cols_mut(0, 1);
					qr_algorithm(
						ColMut::from_slice_mut(&mut diag)
							.try_as_col_major_mut()
							.unwrap(),
						ColMut::from_slice_mut(&mut offdiag)
							.try_as_col_major_mut()
							.unwrap(),
						Some(big.as_mut().submatrix_mut(5, 2, n, n)),
						deferred.then(|| {
							(
								rc.try_as_col_major_mut().unwrap(),
								rs.try_as_col_major_mut().unwrap(),
							)
						}),
					)
					.unwrap();
					(diag, big.as_ref().submatrix(5, 2, n, n).to_owned())
				};
				let (d0, u0) = run(false);
				let (d1, u1) = run(true);
				for i in 0..n {
					assert!(d0[i].to_bits() == d1[i].to_bits());
					for j in 0..n {
						assert!(
							u0[(i, j)].to_bits() == u1[(i, j)].to_bits(),
							"n {n} split {split} at ({i}, {j})"
						);
					}
				}
			}
		}
	}
	#[track_caller]
	fn test_qr(diag: &[f64], offdiag: &[f64]) {
		let n = diag.len();
		let mut u = Mat::full(n, n, f64::NAN);
		let s = {
			let mut diag = diag.to_vec();
			let mut offdiag = offdiag.to_vec();
			qr_algorithm(
				ColMut::from_slice_mut(&mut diag)
					.try_as_col_major_mut()
					.unwrap(),
				ColMut::from_slice_mut(&mut offdiag)
					.try_as_col_major_mut()
					.unwrap(),
				Some(u.as_mut()),
				None,
			)
			.unwrap();
			Mat::from_fn(n, n, |i, j| if i == j { diag[i] } else { 0.0 })
		};
		let reconstructed = &u * &s * u.transpose();
		for j in 0..n {
			for i in 0..n {
				let target = if i == j {
					diag[j]
				} else if i == j + 1 {
					offdiag[j]
				} else if j == i + 1 {
					offdiag[i]
				} else {
					0.0
				};
				let approx_eq = ApproxEq::<f64>::eps();
				assert!(reconstructed[(i, j)] ~ target);
			}
		}
	}
	#[track_caller]
	fn test_dc(diag: &[f64], offdiag: &[f64]) {
		let n = diag.len();
		let mut u = Mat::full(n, n, f64::NAN);
		let s = {
			let mut diag = diag.to_vec();
			let mut offdiag = offdiag.to_vec();
			divide_and_conquer(
				ColMut::from_slice_mut(&mut diag)
					.try_as_col_major_mut()
					.unwrap(),
				ColMut::from_slice_mut(&mut offdiag)
					.try_as_col_major_mut()
					.unwrap(),
				u.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					divide_and_conquer_scratch::<f64>(n, ParShape::Seq),
				)),
				4,
			)
			.unwrap();
			Mat::from_fn(n, n, |i, j| if i == j { diag[i] } else { 0.0 })
		};
		let reconstructed = &u * &s * u.transpose();
		for j in 0..n {
			for i in 0..n {
				let target = if i == j {
					diag[j]
				} else if i == j + 1 {
					offdiag[j]
				} else if j == i + 1 {
					offdiag[i]
				} else {
					0.0
				};
				let approx_eq = ApproxEq::<f64>::eps();
				assert!(reconstructed[(i, j)] ~ target);
			}
		}
	}
	#[test]
	fn test_evd_2_0() {
		let diag = [1.0, 1.0];
		let offdiag = [0.0];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
	#[test]
	fn test_evd_2_1() {
		let diag = [1.0, 1.0];
		let offdiag = [0.5213289];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
	#[test]
	fn test_evd_3() {
		let diag = [1.79069356, 1.20930644, 1.0];
		let offdiag = [-4.06813537e-01, 0.0];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
	#[test]
	fn test_evd_5() {
		let diag = [1.95069537, 2.44845332, 2.56957029, 3.03128102, 1.0];
		let offdiag = [-7.02200909e-01, -1.11661820e+00, -6.81418803e-01, 0.0];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
	#[test]
	fn test_evd_wilkinson() {
		let diag = [3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0];
		let offdiag = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
	#[test]
	fn test_glued_wilkinson() {
		let diag = [
			3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0,
			3.0,
		];
		let x = 1e-6;
		let offdiag = [
			1.0, 1.0, 1.0, 1.0, 1.0, 1.0, x, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
		];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
	/// The Pal-Walker-Kahan eigenvalue-only iteration ([`sterf`]) agrees with the QR iteration
	/// ([`qr_algorithm`]) to a normwise `4 n eps ||T||`, on both of its branches (a chase towards
	/// the top end and towards the bottom end: graded in each direction), 2x2 blocks, split
	/// matrices, and spectra at the two ends of the range `normalize_range` rescales. Results are
	/// compared with that bound, not bit for bit: the two round differently.
	#[test]
	fn sterf_matches_qr_algorithm() {
		type Col<'a> = ColMut<'a, f64, usize, ContiguousFwd>;
		fn cases() -> Vec<(Vec<f64>, Vec<f64>)> {
			let mut x = 0x9E37_79B9_u64;
			let mut rnd = move || {
				x ^= x << 13;
				x ^= x >> 7;
				x ^= x << 17;
				(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
			};
			let mut out: Vec<(Vec<f64>, Vec<f64>)> = vec![
				(vec![1.0, 2.0], vec![0.5]),
				(vec![2.0, 1.0, 3.0], vec![1.0, 1.0]),
				(vec![0.0; 5], vec![1.0; 4]),
				(vec![3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0], vec![1.0; 6]),
				(vec![1.0; 6], vec![0.0; 5]),
				(vec![-1.0, 4.0, -2.0, 0.5], vec![0.0, 1.0, 0.0]),
			];
			for &n in &[3usize, 5, 17, 64, 200] {
				let d: Vec<f64> = (0..n).map(|_| rnd()).collect();
				let e: Vec<f64> = (0..n - 1).map(|_| rnd()).collect();
				out.push((d.clone(), e.clone()));
				// graded up and down: the two chase directions
				let up: Vec<f64> = (0..n)
					.map(|i| 10f64.powf(-6.0 * (i as f64) / n as f64))
					.collect();
				let ue: Vec<f64> = (0..n - 1)
					.map(|i| 0.1 * 10f64.powf(-6.0 * (i as f64) / n as f64))
					.collect();
				out.push((up.clone(), ue.clone()));
				out.push((
					up.iter().rev().copied().collect(),
					ue.iter().rev().copied().collect(),
				));
				// split in the middle, clustered diagonal
				let mut e2 = e.clone();
				e2[n / 2 - 1] = 0.0;
				out.push((vec![1.0; n], e2));
				for &sc in &[1e-300, 1e-150, 1e150, 1e300] {
					out.push((
						d.iter().map(|x| x * sc).collect(),
						e.iter().map(|x| x * sc).collect(),
					));
				}
			}
			out
		}
		for (diag, offdiag) in cases() {
			let n = diag.len();
			let run = |f: &dyn Fn(Col<'_>, Col<'_>)| {
				let mut d = diag.clone();
				let mut e = offdiag.clone();
				e.push(0.0);
				f(
					ColMut::from_slice_mut(&mut d)
						.try_as_col_major_mut()
						.unwrap(),
					ColMut::from_slice_mut(&mut e)
						.try_as_col_major_mut()
						.unwrap(),
				);
				d
			};
			let a = run(&|d, e| sterf(d, e).unwrap());
			let b = run(&|d, e| qr_algorithm(d, e, None, None).unwrap());
			let norm = diag
				.iter()
				.chain(&offdiag)
				.fold(0.0f64, |m, x| m.max(x.abs()));
			for i in 0..n {
				assert!(a[i].is_finite());
				assert!(
					(a[i] - b[i]).abs() <= 4.0 * n as f64 * f64::EPSILON * norm,
					"n = {n}, i = {i}: {} vs {}",
					a[i],
					b[i]
				);
			}
			assert!(a.windows(2).all(|w| w[0] <= w[1]));
		}
	}
	/// tensor4all/colmat-rs#312: `[[0, s, 0], [s, 0, s], [0, s, s]]` is `s` times a matrix whose
	/// spectrum is the roots of `x^3 - x^2 - 2x + 1`, so every eigenvalue is finite for `s` up to
	/// about `DBL_MAX / 2`. The iteration squares entries and adds them, so near `sqrt(DBL_MAX)`
	/// it overflows unless `normalize_range` has rescaled the problem first. Each magnitude must
	/// return `Ok` with finite eigenvalues equal to `s * roots`; the bound is the normwise
	/// `4 n eps ||T||` of `sterf_matches_qr_algorithm`, with `||T|| < 2 s` here, which is the
	/// right bound for a backward-stable iteration and not widened for this case.
	#[test]
	fn sterf_finite_spectrum_near_sqrt_dbl_max() {
		let roots = [
			-1.246979603717467_f64,
			0.445041867912629,
			1.801937735804838,
		];
		let mut failures = Vec::new();
		// `normalize_range` is shared: the vector QR and divide-and-conquer paths take the same
		// rescale, so all three routines are driven through the same magnitudes
		for routine in ["sterf", "qr_algorithm", "divide_and_conquer"] {
			for &s in &[1e150_f64, 3e153, 5e153, 6e153, 1e154, 1e155, 1e160, 1e300] {
				let mut d = [0.0, 0.0, s];
				let mut e = [s, s, 0.0];
				let mut u = Mat::<f64>::zeros(3, 3);
				let (dm, em) = (
					ColMut::from_slice_mut(&mut d)
						.try_as_col_major_mut()
						.unwrap(),
					ColMut::from_slice_mut(&mut e)
						.try_as_col_major_mut()
						.unwrap(),
				);
				let r = match routine {
					"sterf" => sterf(dm, em),
					"qr_algorithm" => qr_algorithm(dm, em, Some(u.as_mut()), None),
					_ => divide_and_conquer(
						dm,
						em,
						u.as_mut(),
						Par::Seq,
						MemStack::new(&mut MemBuffer::new(
							divide_and_conquer_scratch::<f64>(3, ParShape::Seq),
						)),
						4,
					),
				};
				if r.is_err() {
					failures.push(format!("{routine}, s = {s:e}: returned {r:?}"));
					continue;
				}
				if let Some(x) = d.iter().find(|x| !x.is_finite()) {
					failures.push(format!(
						"{routine}, s = {s:e}: non-finite eigenvalue {x}, d = {d:?}"
					));
					continue;
				}
				if routine != "sterf" && !u.as_ref().norm_max().is_finite() {
					failures.push(format!("{routine}, s = {s:e}: non-finite eigenvectors"));
				}
				// the vector paths do not promise ascending order, `sterf` does
				d.sort_by(|a, b| a.partial_cmp(b).unwrap());
				for i in 0..3 {
					let err = (d[i] / s - roots[i]).abs();
					if err > 4.0 * 3.0 * f64::EPSILON * 2.0 {
						failures.push(format!(
							"{routine}, s = {s:e}, i = {i}: {} vs {}",
							d[i] / s,
							roots[i]
						));
					}
				}
			}
		}
		assert!(failures.is_empty(), "{failures:#?}");
	}
	#[test]
	fn test_gh_82() {
		let diag = [
			0.0,
			0.0,
			1.0769230769230773,
			-0.4290761869709236,
			-0.8278050499098524,
			0.07994922044020283,
			-0.35579623371016944,
			0.6487378508167678,
			-0.9347442346214521,
			-0.08624745233962683,
			-0.4999243909534632,
			1.3708277457481026,
			-0.2592167303689501,
			-0.5929351972647323,
			-0.5863220906879729,
			0.15069873027683844,
			0.2449309426221532,
			0.5599151389028441,
			0.440084861097156,
			9.811634162559901e-17,
		];
		let offdiag = [
			1.7320508075688772,
			2.081665999466133,
			2.0303418353670932,
			1.2463948607107287,
			1.5895840148470526,
			1.3810057029812097,
			1.265168346300635,
			0.8941431038915991,
			1.007512301091709,
			0.5877505835309086,
			1.0370970338888965,
			0.8628932798233644,
			1.1935059937001073,
			1.1614143449715744,
			0.41040224297074174,
			0.561318309959268,
			3.1807090401145072e-15,
			0.4963971959331084,
			1.942890293094024e-16,
		];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
	#[test]
	fn test_gh_82_mini() {
		let diag = [1.0000000000000002, 1.0000000000000002];
		let offdiag = [7.216449660063518e-16];
		test_qr(&diag, &offdiag);
		test_dc(&diag, &offdiag);
	}
}
#[cfg(test)]
mod secular_split_tests {
	//! tensor4all/faer#391: the root loop of a merge split across a team.
	//!
	//! What is claimed: every root is computed by the same serial code from read-only inputs, so
	//! the `(shifts, mus)` of a merge are bitwise identical for any split, and therefore for any
	//! thread count, `Par::Seq` included. This is narrower than the public routine: the rest of
	//! the merge (the two `matmul`s) is not claimed to be identical across thread counts
	//! (`docs/reproducibility.md`), only at a fixed one, which the last test pins.
	use super::*;
	use crate::{ColMut, Mat, assert};
	use dyn_stack::MemBuffer;

	fn lcg(st: &mut u64) -> f64 {
		*st = st
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		((*st >> 11) as f64) / ((1u64 << 53) as f64)
	}

	/// The inputs of one merge: `full` sorted poles of which the first `k` are not deflated,
	/// and a unit `z`.
	fn merge_input(
		full: usize,
		k: usize,
		seed: u64,
	) -> (Vec<f64>, Vec<f64>, f64) {
		let mut st = seed;
		let mut d: Vec<f64> =
			(0..full).map(|_| 4.0 * lcg(&mut st) - 2.0).collect();
		d[..k].sort_by(f64::total_cmp);
		let mut z: Vec<f64> = (0..full).map(|_| lcg(&mut st) + 0.05).collect();
		let norm = z[..k].iter().map(|x| x * x).sum::<f64>().sqrt();
		z.iter_mut().for_each(|x| *x /= norm);
		(d, z, 0.75)
	}

	/// `(shifts, mus)` as bits.
	fn roots(
		par: Par,
		d: &[f64],
		z: &[f64],
		rho: f64,
		k: usize,
	) -> Vec<(u64, u64)> {
		let full = d.len();
		let mut mus = vec![f64::NAN; full];
		let mut shifts = vec![f64::NAN; full];
		compute_eigenvalues(
			ColMut::from_slice_mut(&mut mus)
				.try_as_col_major_mut()
				.unwrap(),
			ColMut::from_slice_mut(&mut shifts)
				.try_as_col_major_mut()
				.unwrap(),
			ColRef::from_slice(d).try_as_col_major().unwrap(),
			ColRef::from_slice(z).try_as_col_major().unwrap(),
			rho,
			k,
			par,
		);
		shifts
			.iter()
			.zip(&mus)
			.map(|(s, m)| (s.to_bits(), m.to_bits()))
			.collect()
	}

	#[test]
	fn serial_without_a_team() {
		assert!(secular_width::<f64>(&Par::Seq, 128) == 1);
		assert!(secular_width::<f64>(&Par::Seq, 0) == 1);
	}

	/// The roots are solved, i.e. every one lies in its interval and is finite.
	#[test]
	fn serial_roots_interlace() {
		let (d, z, rho) = merge_input(70, 64, 0x391);
		let r = roots(Par::Seq, &d, &z, rho, 64);
		for i in 0..64 {
			let lambda = f64::from_bits(r[i].0) + f64::from_bits(r[i].1);
			assert!(lambda.is_finite());
			assert!(lambda >= d[i]);
			if i + 1 < 64 {
				assert!(lambda <= d[i + 1]);
			}
		}
		// the deflated tail is `(0, d[i])`
		for i in 64..70 {
			assert!(r[i] == (0.0f64.to_bits(), d[i].to_bits()));
		}
	}

	#[cfg(feature = "threadteam")]
	#[test]
	fn split_roots_are_bitwise_identical_at_every_width() {
		for (full, k) in [(128, 128), (100, 96), (70, 64), (33, 32)] {
			let (d, z, rho) = merge_input(full, k, 0x391 + k as u64);
			let seq = roots(Par::Seq, &d, &z, rho, k);
			for threads in [2usize, 3, 8] {
				let (first, second, width) =
					crate::team::with_team(threads, |mut par| {
						(
							roots(par.reborrow(), &d, &z, rho, k),
							roots(par.reborrow(), &d, &z, rho, k),
							secular_width::<f64>(&par, k),
						)
					});
				// same thread count, same split: same bits
				assert!(first == second, "k = {k}, {threads} threads");
				// the split changes nothing, so a different thread count, or none, does not either
				assert!(
					first == seq,
					"k = {k}, {threads} threads against Par::Seq"
				);
				// the gate is the cost model's, at most `k` participants and at most the team
				assert!(width <= Ord::min(k, threads));
			}
		}
		// the loop of the top merge at the record's sizes is split on a team of 8 (the work is
		// `k^2` at the host's `secular_roots` rate against one width-8 section)
		crate::team::with_team(8, |par| {
			assert!(secular_width::<f64>(&par, 128) >= 2);
		});
	}

	/// The whole divide and conquer on a team, run twice at the same thread count: same bits
	/// (`docs/reproducibility.md`). Against `Par::Seq` it is compared by its residual only.
	#[allow(clippy::needless_range_loop)] // index loop kept as written: the body indexes parallel buffers
	#[cfg(feature = "threadteam")]
	#[test]
	fn divide_and_conquer_on_a_team_is_reproducible() {
		let n = 128;
		let mut st = 0x391u64;
		let diag: Vec<f64> = (0..n).map(|_| 2.0 * lcg(&mut st) - 1.0).collect();
		let offdiag: Vec<f64> =
			(0..n - 1).map(|_| 2.0 * lcg(&mut st) - 1.0).collect();
		let run = |par: Par| {
			let mut d = diag.clone();
			let mut e = offdiag.clone();
			let mut u = Mat::<f64>::zeros(n, n);
			divide_and_conquer(
				ColMut::from_slice_mut(&mut d)
					.try_as_col_major_mut()
					.unwrap(),
				ColMut::from_slice_mut(&mut e)
					.try_as_col_major_mut()
					.unwrap(),
				u.as_mut(),
				par,
				MemStack::new(&mut MemBuffer::new(
					divide_and_conquer_scratch::<f64>(n, ParShape::Seq),
				)),
				16,
			)
			.unwrap();
			(d, u)
		};
		let bits = |(d, u): &(Vec<f64>, Mat<f64>)| {
			let mut v: Vec<u64> = d.iter().map(|x| x.to_bits()).collect();
			for j in 0..n {
				for i in 0..n {
					v.push(u[(i, j)].to_bits());
				}
			}
			v
		};
		let (a, b) = crate::team::with_team(8, |mut par| {
			(run(par.reborrow()), run(par.reborrow()))
		});
		assert!(bits(&a) == bits(&b));
		// residual and orthogonality of the team result
		let (s, u) = &a;
		let t = Mat::from_fn(n, n, |i, j| {
			if i == j {
				diag[i]
			} else if i == j + 1 {
				offdiag[j]
			} else if j == i + 1 {
				offdiag[i]
			} else {
				0.0
			}
		});
		let lam = Mat::from_fn(n, n, |i, j| if i == j { s[i] } else { 0.0 });
		let tol = n as f64 * f64::EPSILON;
		let res = (&t * u - u * &lam).norm_max() / t.norm_max();
		let orth = (u.transpose() * u - Mat::<f64>::identity(n, n)).norm_max();
		assert!(res < tol, "{res}");
		assert!(orth < tol, "{orth}");
		let seq = run(Par::Seq);
		for i in 0..n {
			assert!((seq.0[i] - s[i]).abs() <= tol * t.norm_max());
		}
	}
}

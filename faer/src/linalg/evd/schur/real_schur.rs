use super::*;
use crate::{assert, debug_assert};
use linalg::householder::*;
use linalg::jacobi::JacobiRotation;
use linalg::matmul::matmul;
fn lahqr_eig22<T: RealField>(
	a00: T,
	a01: T,
	a10: T,
	a11: T,
) -> ((T, T), (T, T)) {
	let half = from_f64::<T>(0.5);
	let s = &(a00.abs() + a01.abs() + a10.abs() + a11.abs());
	if *s == zero() {
		return ((zero(), zero()), (zero(), zero()));
	}
	let a00 = &(a00 / s);
	let a01 = &(a01 / s);
	let a10 = &(a10 / s);
	let a11 = &(a11 / s);
	let tr = &((a00 + a11) * half);
	let det = &((a00 - tr).abs2() + a01 * a10);
	if *det >= zero() {
		let rtdisc = &det.sqrt();
		((s * (tr + rtdisc), zero()), (s * (tr - rtdisc), zero()))
	} else {
		let rtdisc = &(-det).sqrt();
		let re = s * tr;
		let im = s * rtdisc;
		((re.copy(), im.copy()), (re, -im))
	}
}
fn lasy2<T: RealField>(
	tl: MatRef<'_, T>,
	tr: MatRef<'_, T>,
	b: MatRef<'_, T>,
	x: MatMut<'_, T>,
) -> T {
	let mut x = x;
	let mut info = 0;
	assert!(all(
		tl.nrows() == 2,
		tr.nrows() == 2,
		tl.ncols() == 2,
		tr.ncols() == 2,
	));
	let eps = &eps::<T>();
	let smlnum = &(min_positive::<T>() / eps);
	stack_mat!(btmp, 4, 1, T);
	stack_mat!(tmp, 4, 1, T);
	stack_mat!(t16, 4, 4, T);
	let mut jpiv = [0usize; 4];
	let smin = tr[(0, 0)]
		.abs1()
		.fmax(tr[(0, 1)].abs1())
		.fmax(tr[(1, 0)].abs1())
		.fmax(tr[(1, 1)].abs1())
		.fmax(tl[(0, 0)].abs1())
		.fmax(tl[(0, 1)].abs1())
		.fmax(tl[(1, 0)].abs1())
		.fmax(tl[(1, 1)].abs1());
	let smin = (eps * smin).fmax(smlnum);
	t16[(0, 0)] = &tl[(0, 0)] - &tr[(0, 0)];
	t16[(1, 1)] = &tl[(1, 1)] - &tr[(0, 0)];
	t16[(2, 2)] = &tl[(0, 0)] - &tr[(1, 1)];
	t16[(3, 3)] = &tl[(1, 1)] - &tr[(1, 1)];
	t16[(0, 1)] = tl[(0, 1)].copy();
	t16[(1, 0)] = tl[(1, 0)].copy();
	t16[(2, 3)] = tl[(0, 1)].copy();
	t16[(3, 2)] = tl[(1, 0)].copy();
	t16[(0, 2)] = -&tr[(1, 0)];
	t16[(1, 3)] = -&tr[(1, 0)];
	t16[(2, 0)] = -&tr[(0, 1)];
	t16[(3, 1)] = -&tr[(0, 1)];
	btmp[(0, 0)] = b[(0, 0)].copy();
	btmp[(1, 0)] = b[(1, 0)].copy();
	btmp[(2, 0)] = b[(0, 1)].copy();
	btmp[(3, 0)] = b[(1, 1)].copy();
	let (mut ipsv, mut jpsv);
	#[allow(clippy::needless_range_loop)]
	// index loop kept as written: the body indexes parallel buffers and strided views
	for i in 0..3usize {
		ipsv = i;
		jpsv = i;
		let mut xmax = zero();
		for ip in i..4 {
			for jp in i..4 {
				if t16[(ip, jp)].abs1() >= xmax {
					xmax = t16[(ip, jp)].abs1();
					ipsv = ip;
					jpsv = jp;
				}
			}
		}
		if ipsv != i {
			crate::perm::swap_rows_idx(t16.rb_mut(), ipsv, i);
			let temp = btmp[(i, 0)].copy();
			btmp[(i, 0)] = btmp[(ipsv, 0)].copy();
			btmp[(ipsv, 0)] = temp;
		}
		if jpsv != i {
			crate::perm::swap_cols_idx(t16.rb_mut(), jpsv, i);
		}
		jpiv[i] = jpsv;
		if t16[(i, i)].abs1() < smin {
			info = 1;
			t16[(i, i)] = smin.copy();
		}
		for j in i + 1..4 {
			t16[(j, i)] = &t16[(j, i)] / &t16[(i, i)];
			btmp[(j, 0)] = &btmp[(j, 0)] - &t16[(j, i)] * &btmp[(i, 0)];
			for k in i + 1..4 {
				t16[(j, k)] = &t16[(j, k)] - &t16[(j, i)] * &t16[(i, k)];
			}
		}
	}
	if t16[(3, 3)].abs1() < smin {
		info = 1;
		t16[(3, 3)] = smin.copy();
	}
	let mut scale = one::<T>();
	let eight = &from_f64::<T>(8.0);
	if (eight * smlnum) * btmp[(0, 0)].abs1() > t16[(0, 0)].abs1()
		|| (eight * smlnum) * btmp[(1, 0)].abs1() > t16[(1, 1)].abs1()
		|| (eight * smlnum) * btmp[(2, 0)].abs1() > t16[(2, 2)].abs1()
		|| (eight * smlnum) * btmp[(3, 0)].abs1() > t16[(3, 3)].abs1()
	{
		scale = from_f64::<T>(0.125)
			/ btmp[(0, 0)]
				.abs1()
				.fmax(btmp[(1, 0)].abs1())
				.fmax(btmp[(2, 0)].abs1())
				.fmax(btmp[(3, 0)].abs1());
		btmp[(0, 0)] *= &scale;
		btmp[(1, 0)] *= &scale;
		btmp[(2, 0)] *= &scale;
		btmp[(3, 0)] *= &scale;
	}
	for i in 0..4usize {
		let k = 3 - i;
		let temp = &t16[(k, k)].recip();
		tmp[(k, 0)] = &btmp[(k, 0)] * temp;
		for j in k + 1..4 {
			tmp[(k, 0)] = &tmp[(k, 0)] - temp * &t16[(k, j)] * &tmp[(j, 0)];
		}
	}
	for i in 0..3usize {
		if jpiv[2 - i] != 2 - i {
			let temp = tmp[(2 - i, 0)].copy();
			tmp[(2 - i, 0)] = tmp[(jpiv[2 - i], 0)].copy();
			tmp[(jpiv[2 - i], 0)] = temp;
		}
	}
	x[(0, 0)] = tmp[(0, 0)].copy();
	x[(1, 0)] = tmp[(1, 0)].copy();
	x[(0, 1)] = tmp[(2, 0)].copy();
	x[(1, 1)] = tmp[(3, 0)].copy();
	let _ = info;
	scale
}
#[allow(clippy::type_complexity)] // faer signature shape, kept explicit to match upstream
#[inline(never)]
fn lahqr_schur22<T: RealField>(
	mut a: T,
	mut b: T,
	mut c: T,
	mut d: T,
) -> ((T, T, T, T), (T, T), (T, T), (T, T)) {
	let half = &from_f64::<T>(0.5);
	let one = one::<T>();
	let multpl = &from_f64::<T>(4.0);
	let eps = &eps::<T>();
	let safmin = &min_positive::<T>();
	let safmn2 = &(safmin / eps).sqrt();
	let safmx2 = &safmn2.recip();
	let mut cs;
	let mut sn;
	if c == zero() {
		cs = one;
		sn = zero();
	} else if b == zero() {
		cs = zero();
		sn = one;
		core::mem::swap(&mut d, &mut a);
		b = -&c;
		c = zero();
	} else if a == d && (b > zero()) != (c > zero()) {
		cs = one;
		sn = zero();
	} else {
		let mut temp = &a - &d;
		let mut p = &temp * half;
		let bcmax = &b.abs().fmax(c.abs());
		let mut bcmin = b.abs().fmin(c.abs());
		if (b > zero()) != (c > zero()) {
			bcmin = -bcmin;
		}
		let bcmin = &bcmin;
		let mut scale = p.abs().fmax(bcmax);
		let mut z = (&p / &scale) * &p + (bcmax / &scale) * bcmin;
		if z >= multpl * eps {
			let mut __tmp = scale.sqrt() * z.sqrt();
			if p < zero() {
				__tmp = -__tmp;
			}
			z = &p + __tmp;
			a = &d + &z;
			d -= (bcmax / &z) * bcmin;
			let mut tau = (c.abs2() + z.abs2()).sqrt();
			if !(tau.is_finite() && tau >= *safmn2) {
				// LAPACK `dlanv2` uses the scaled `dlapy2` here; the squares
				// overflow (or underflow) for extreme `c`, `z`, which made
				// `cs = sn = 0`. Other inputs keep the historical arithmetic.
				tau = lapy2(&c, &z);
			}
			let tau = &tau;
			cs = &z / tau;
			sn = &c / tau;
			b -= c;
			c = zero();
		} else {
			let mut sigma = &b + &c;
			for _ in 0..20 {
				scale = temp.abs().fmax(sigma.abs());
				if scale >= *safmx2 {
					sigma *= safmn2;
					temp *= safmn2;
					continue;
				}
				if scale <= *safmn2 {
					sigma *= safmx2;
					temp *= safmx2;
					continue;
				}
				break;
			}
			p = temp.mul_pow2(half);
			let mut tau = (sigma.abs2() + temp.abs2()).sqrt();
			cs = (one + sigma.abs() / &tau).mul_pow2(half).sqrt();
			sn = -p / (&tau * &cs);
			if sigma < zero() {
				sn = -sn;
			}
			let aa = &(&a * &cs + &b * &sn);
			let bb = &(-&a * &sn + &b * &cs);
			let cc = &(&c * &cs + &d * &sn);
			let dd = &(-&c * &sn + &d * &cs);
			a = aa * &cs + cc * &sn;
			b = bb * &cs + dd * &sn;
			c = -aa * &sn + cc * &cs;
			d = -bb * &sn + dd * &cs;
			temp = (a + d).mul_pow2(half);
			a = temp.copy();
			d = temp.copy();
			if c != zero() && b != zero() && (b > zero()) == (c > zero()) {
				let sab = &b.abs().sqrt();
				let sac = &c.abs().sqrt();
				p = if c > zero() { sab * sac } else { -sab * sac };
				tau = (&b + &c).abs().sqrt().recip();
				a = &temp + &p;
				d = &temp - &p;
				b -= &c;
				c = zero();
				let cs1 = &(sab * &tau);
				let sn1 = &(sac * &tau);
				temp = &cs * cs1 - &sn * sn1;
				sn = &cs * sn1 + &sn * cs1;
				cs = temp;
			} else if c != zero() && b == zero() {
				// `dlanv2`'s `B = 0` case: the rotation left a lower
				// triangular block with equal diagonal entries (a double
				// real eigenvalue). Swap rows and columns so that it is
				// upper triangular, as LAPACK does; without this the block
				// was returned with `c != 0` and `b == 0`, which is not in
				// standard form.
				b = -c;
				c = zero();
				temp = cs.copy();
				cs = -sn;
				sn = temp;
			}
		}
	}
	let (s1, s2) = if c != zero() {
		let temp = b.abs().sqrt() * c.abs().sqrt();
		((a.copy(), temp.copy()), (d.copy(), -temp))
	} else {
		((a.copy(), zero()), (d.copy(), zero()))
	};
	((a, b, c, d), s1, s2, (cs, sn))
}
#[inline(always)]
fn lahqr_shiftcolumn<T: RealField>(
	h: MatRef<'_, T>,
	mut v: ColMut<'_, T>,
	s1: (T, T),
	s2: (T, T),
) {
	debug_assert!(h.nrows() == h.ncols());
	let n = h.nrows();
	debug_assert!(v.nrows() == n);
	if n == 2 {
		let s = &((&h[(0, 0)] - &s2.0).abs() + &s2.1.abs() + &h[(1, 0)].abs());
		if *s == zero() {
			v[0] = zero();
			v[1] = zero();
		} else {
			let h10s = &(&h[(1, 0)] / s);
			let v0 = h10s * &h[(0, 1)]
				+ (&h[(0, 0)] - &s1.0) * ((&h[(0, 0)] - &s2.0) / s)
				- &s1.1 * (&s2.1 / s);
			let v1 = h10s * (&h[(0, 0)] + &h[(1, 1)] - &s1.0 - &s2.0);
			v[0] = v0;
			v[1] = v1;
		}
	} else {
		let s = &((&h[(0, 0)] - &s2.0).abs()
			+ s2.1.abs()
			+ &h[(1, 0)].abs()
			+ &h[(2, 0)].abs());
		if *s == zero() {
			v[0] = zero();
			v[1] = zero();
			v[2] = zero();
		} else {
			let h10s = &(&h[(1, 0)] / s);
			let h20s = &(&h[(2, 0)] / s);
			let v0 = (&h[(0, 0)] - &s1.0) * ((&h[(0, 0)] - &s2.0) / s)
				- &s1.1 * (&s2.1 / s)
				+ &h[(0, 1)] * h10s
				+ &h[(0, 2)] * h20s;
			let v1 = h10s * (&h[(0, 0)] + &h[(1, 1)] - &s1.0 - &s2.0)
				+ &h[(1, 2)] * h20s;
			let v2 = h20s * (&h[(0, 0)] + &h[(2, 2)] - &s1.0 - &s2.0)
				+ &h[(2, 1)] * h10s;
			v[0] = v0;
			v[1] = v1;
			v[2] = v2;
		}
	}
}
fn schur_move<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	mut ifst: usize,
	ilst: &mut usize,
) -> isize {
	let n = a.nrows();
	if n == 0 {
		return 0;
	}
	if ifst > 0 && (a[(ifst, ifst - 1)] != zero()) {
		ifst -= 1;
	}
	let mut nbf = 1;
	if ifst < n - 1 && (a[(ifst + 1, ifst)] != zero()) {
		nbf = 2;
	}
	if *ilst > 0 && (a[(*ilst, *ilst - 1)] != zero()) {
		*ilst -= 1;
	}
	let mut nbl = 1;
	if (*ilst < n - 1) && (a[(*ilst + 1, *ilst)] != zero()) {
		nbl = 2;
	}
	let mut here = ifst;
	if ifst < *ilst {
		if nbf == 2 && nbl == 1 {
			*ilst -= 1;
		}
		if nbf == 1 && nbl == 2 {
			*ilst += 1;
		}
		while here != *ilst {
			let mut nbnext = 1;
			if (here + nbf + 1 < n)
				&& (a[(here + nbf + 1, here + nbf)] != zero())
			{
				nbnext = 2;
			}
			let ierr = schur_swap(a.rb_mut(), q.rb_mut(), here, nbf, nbnext);
			if ierr != 0 {
				*ilst = here;
				return 1;
			}
			here += nbnext;
		}
	} else {
		while here != *ilst {
			let mut nbnext = 1;
			if here > 1 && (a[(here - 1, here - 2)] != zero()) {
				nbnext = 2;
			}
			let ierr =
				schur_swap(a.rb_mut(), q.rb_mut(), here - nbnext, nbnext, nbf);
			if ierr != 0 {
				*ilst = here;
				return 1;
			}
			here -= nbnext;
		}
	}
	0
}
pub(crate) fn schur_swap_11<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	j0: usize,
) -> isize {
	let n = a.nrows();
	let j1 = j0 + 1;
	let j2 = j0 + 2;
	let t00 = a[(j0, j0)].copy();
	let t11 = a[(j1, j1)].copy();
	let temp = a[(j0, j1)].copy();
	let temp2 = &t11 - &t00;
	let (rot, _) = JacobiRotation::rotg(temp, temp2);
	a[(j1, j1)] = t00;
	a[(j0, j0)] = t11;
	if j2 < n {
		rot.adjoint().apply_on_the_right_in_place(
			a.rb_mut()
				.transpose_mut()
				.get_mut(j2.., ..)
				.two_cols_mut(j0, j1),
		);
	}
	if j0 > 0 {
		rot.adjoint().apply_on_the_right_in_place(
			a.rb_mut().get_mut(..j0, ..).two_cols_mut(j0, j1),
		);
	}
	if let Some(q) = q.rb_mut() {
		rot.adjoint()
			.apply_on_the_right_in_place(q.two_cols_mut(j0, j1));
	}
	0
}
pub(crate) fn schur_swap_12<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	j0: usize,
) -> isize {
	let n = a.nrows();
	let j1 = j0 + 1;
	let j2 = j0 + 2;
	let j3 = j0 + 3;
	stack_mat!(b, 3, 2, T);
	b[(0, 0)] = a[(j0, j1)].copy();
	b[(1, 0)] = &a[(j1, j1)] - &a[(j0, j0)];
	b[(2, 0)] = a[(j2, j1)].copy();
	b[(0, 1)] = a[(j0, j2)].copy();
	b[(1, 1)] = a[(j1, j2)].copy();
	b[(2, 1)] = &a[(j2, j2)] - &a[(j0, j0)];
	let mut v1 = b.rb_mut().col_mut(0);
	let (head, tail) = v1.rb_mut().split_at_row_mut(1);
	let HouseholderInfo { tau: tau1, .. } =
		make_householder_in_place(head.at_mut(0), tail);
	let tau1 = &tau1.recip();
	let v11 = &b[(1, 0)].copy();
	let v12 = &b[(2, 0)].copy();
	let sum = &(&b[(0, 1)] + v11 * &b[(1, 1)] + v12 * &b[(2, 1)]);
	b[(0, 1)] -= sum * tau1;
	b[(1, 1)] -= sum * tau1 * v11;
	b[(2, 1)] -= sum * tau1 * v12;
	let mut v2 = b.rb_mut().col_mut(1).subrows_mut(1, 2);
	let (head, tail) = v2.rb_mut().split_at_row_mut(1);
	let HouseholderInfo { tau: tau2, .. } =
		make_householder_in_place(head.at_mut(0), tail);
	let tau2 = &tau2.recip();
	let v21 = &v2[1].copy();
	for j in j0..n {
		let sum = &(&a[(j0, j)] + v11 * &a[(j1, j)] + v12 * &a[(j2, j)]);
		a[(j0, j)] -= sum * tau1;
		a[(j1, j)] -= sum * tau1 * v11;
		a[(j2, j)] -= sum * tau1 * v12;
		let sum = &(&a[(j1, j)] + v21 * &a[(j2, j)]);
		a[(j1, j)] -= sum * tau2;
		a[(j2, j)] -= sum * tau2 * v21;
	}
	for j in 0..j3 {
		let sum = &(&a[(j, j0)] + v11 * &a[(j, j1)] + v12 * &a[(j, j2)]);
		a[(j, j0)] -= sum * tau1;
		a[(j, j1)] -= sum * tau1 * v11;
		a[(j, j2)] -= sum * tau1 * v12;
		let sum = &(&a[(j, j1)] + v21 * &a[(j, j2)]);
		a[(j, j1)] -= sum * tau2;
		a[(j, j2)] -= sum * tau2 * v21;
	}
	if let Some(mut q) = q.rb_mut() {
		for j in 0..n {
			let sum = &(&q[(j, j0)] + v11 * &q[(j, j1)] + v12 * &q[(j, j2)]);
			q[(j, j0)] -= sum * tau1;
			q[(j, j1)] -= sum * tau1 * v11;
			q[(j, j2)] -= sum * tau1 * v12;
			let sum = &(&q[(j, j1)] + v21 * &q[(j, j2)]);
			q[(j, j1)] -= sum * tau2;
			q[(j, j2)] -= sum * tau2 * v21;
		}
	}
	a[(j2, j0)] = zero();
	a[(j2, j1)] = zero();
	0
}
pub(crate) fn schur_swap_21<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	j0: usize,
) -> isize {
	let n = a.nrows();
	let j1 = j0 + 1;
	let j2 = j0 + 2;
	let j3 = j0 + 3;
	stack_mat!(b, 3, 2, T);
	b[(0, 0)] = a[(j1, j2)].copy();
	b[(1, 0)] = &a[(j1, j1)] - &a[(j2, j2)];
	b[(2, 0)] = a[(j1, j0)].copy();
	b[(0, 1)] = a[(j0, j2)].copy();
	b[(1, 1)] = a[(j0, j1)].copy();
	b[(2, 1)] = &a[(j0, j0)] - &a[(j2, j2)];
	let mut v1 = b.rb_mut().col_mut(0);
	let (head, tail) = v1.rb_mut().split_at_row_mut(1);
	let HouseholderInfo { tau: tau1, .. } =
		make_householder_in_place(head.at_mut(0), tail);
	let tau1 = &tau1.recip();
	let v11 = &v1[1].copy();
	let v12 = &v1[2].copy();
	let sum = &(&b[(0, 1)] + v11 * &b[(1, 1)] + v12 * &b[(2, 1)]);
	b[(0, 1)] -= sum * tau1;
	b[(1, 1)] -= sum * tau1 * v11;
	b[(2, 1)] -= sum * tau1 * v12;
	let mut v2 = b.rb_mut().col_mut(1).subrows_mut(1, 2);
	let (head, tail) = v2.rb_mut().split_at_row_mut(1);
	let HouseholderInfo { tau: tau2, .. } =
		make_householder_in_place(head.at_mut(0), tail);
	let tau2 = &tau2.recip();
	let v21 = &v2[1].copy();
	for j in j0..n {
		let sum = &(&a[(j2, j)] + v11 * &a[(j1, j)] + v12 * &a[(j0, j)]);
		a[(j2, j)] -= sum * tau1;
		a[(j1, j)] -= sum * tau1 * v11;
		a[(j0, j)] -= sum * tau1 * v12;
		let sum = &(&a[(j1, j)] + v21 * &a[(j0, j)]);
		a[(j1, j)] -= sum * tau2;
		a[(j0, j)] -= sum * tau2 * v21;
	}
	for j in 0..j3 {
		let sum = &(&a[(j, j2)] + v11 * &a[(j, j1)] + v12 * &a[(j, j0)]);
		a[(j, j2)] -= sum * tau1;
		a[(j, j1)] -= sum * tau1 * v11;
		a[(j, j0)] -= sum * tau1 * v12;
		let sum = &(&a[(j, j1)] + v21 * &a[(j, j0)]);
		a[(j, j1)] -= sum * tau2;
		a[(j, j0)] -= sum * tau2 * v21;
	}
	if let Some(mut q) = q.rb_mut() {
		for j in 0..n {
			let sum = &(&q[(j, j2)] + v11 * &q[(j, j1)] + v12 * &q[(j, j0)]);
			q[(j, j2)] -= sum * tau1;
			q[(j, j1)] -= sum * tau1 * v11;
			q[(j, j0)] -= sum * tau1 * v12;
			let sum = &(&q[(j, j1)] + v21 * &q[(j, j0)]);
			q[(j, j1)] -= sum * tau2;
			q[(j, j0)] -= sum * tau2 * v21;
		}
	}
	a[(j1, j0)] = zero();
	a[(j2, j0)] = zero();
	0
}
pub(crate) fn schur_swap_22<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	j0: usize,
) -> isize {
	let n = a.nrows();
	let epsilon = &eps::<T>();
	let zero_threshold = &min_positive::<T>();
	let j1 = j0 + 1;
	let j2 = j0 + 2;
	let j3 = j0 + 3;
	stack_mat!(d, 4, 4, T);
	let ad_slice = a.rb().submatrix(j0, j0, 4, 4);
	d.copy_from(ad_slice);
	let mut dnorm = zero::<T>();
	z!(d.rb()).for_each(|unzip!(d)| dnorm = dnorm.fmax(d.abs()));
	let eps = epsilon;
	let small_num = &(zero_threshold / eps);
	let thresh = (from_f64::<T>(10.0) * eps * dnorm).fmax(small_num);
	stack_mat!(v, 4, 2, T);
	let mut x = v.rb_mut().submatrix_mut(0, 0, 2, 2);
	let (tl, b, _, tr) = d.rb().split_at(2, 2);
	let scale = &lasy2(tl, tr, b, x.rb_mut());
	v[(2, 0)] = -scale;
	v[(2, 1)] = zero();
	v[(3, 0)] = zero();
	v[(3, 1)] = -scale;
	let mut v1 = v.rb_mut().col_mut(0);
	let (head, tail) = v1.rb_mut().split_at_row_mut(1);
	let HouseholderInfo { tau: tau1, .. } =
		make_householder_in_place(head.at_mut(0), tail);
	let tau1 = &tau1.recip();
	let v11 = &v1[1].copy();
	let v12 = &v1[2].copy();
	let v13 = &v1[3].copy();
	let sum =
		&(&v[(0, 1)] + v11 * &v[(1, 1)] + v12 * &v[(2, 1)] + v13 * &v[(3, 1)]);
	v[(0, 1)] -= sum * tau1;
	v[(1, 1)] -= sum * tau1 * v11;
	v[(2, 1)] -= sum * tau1 * v12;
	v[(3, 1)] -= sum * tau1 * v13;
	let mut v2 = v.rb_mut().col_mut(1).subrows_mut(1, 3);
	let (head, tail) = v2.rb_mut().split_at_row_mut(1);
	let HouseholderInfo { tau: tau2, .. } =
		make_householder_in_place(head.at_mut(0), tail);
	let tau2 = &tau2.recip();
	let v21 = &v2[1];
	let v22 = &v2[2];
	for j in 0..4 {
		let sum = &(&d[(0, j)]
			+ v11 * &d[(1, j)]
			+ v12 * &d[(2, j)]
			+ v13 * &d[(3, j)]);
		d[(0, j)] -= sum * tau1;
		d[(1, j)] -= sum * tau1 * v11;
		d[(2, j)] -= sum * tau1 * v12;
		d[(3, j)] -= sum * tau1 * v13;
		let sum = &(&d[(1, j)] + v21 * &d[(2, j)] + v22 * &d[(3, j)]);
		d[(1, j)] -= sum * tau2;
		d[(2, j)] -= sum * tau2 * v21;
		d[(3, j)] -= sum * tau2 * v22;
	}
	for j in 0..4 {
		let sum = &(&d[(j, 0)]
			+ v11 * &d[(j, 1)]
			+ v12 * &d[(j, 2)]
			+ v13 * &d[(j, 3)]);
		d[(j, 0)] -= sum * tau1;
		d[(j, 1)] -= sum * tau1 * v11;
		d[(j, 2)] -= sum * tau1 * v12;
		d[(j, 3)] -= sum * tau1 * v13;
		let sum = &(&d[(j, 1)] + v21 * &d[(j, 2)] + v22 * &d[(j, 3)]);
		d[(j, 1)] -= sum * tau2;
		d[(j, 2)] -= sum * tau2 * v21;
		d[(j, 3)] -= sum * tau2 * v22;
	}
	if d[(2, 0)]
		.abs()
		.fmax(d[(2, 1)].abs())
		.fmax(d[(3, 0)].abs())
		.fmax(d[(3, 1)].abs())
		> thresh
	{
		return 1;
	}
	for j in j0..n {
		let sum = &(&a[(j0, j)]
			+ v11 * &a[(j1, j)]
			+ v12 * &a[(j2, j)]
			+ v13 * &a[(j3, j)]);
		a[(j0, j)] -= sum * tau1;
		a[(j1, j)] -= sum * tau1 * v11;
		a[(j2, j)] -= sum * tau1 * v12;
		a[(j3, j)] -= sum * tau1 * v13;
		let sum = &(&a[(j1, j)] + v21 * &a[(j2, j)] + v22 * &a[(j3, j)]);
		a[(j1, j)] -= sum * tau2;
		a[(j2, j)] -= sum * tau2 * v21;
		a[(j3, j)] -= sum * tau2 * v22;
	}
	for j in 0..j0 + 4 {
		let sum = &(&a[(j, j0)]
			+ v11 * &a[(j, j1)]
			+ v12 * &a[(j, j2)]
			+ v13 * &a[(j, j3)]);
		a[(j, j0)] -= sum * tau1;
		a[(j, j1)] -= sum * tau1 * v11;
		a[(j, j2)] -= sum * tau1 * v12;
		a[(j, j3)] -= sum * tau1 * v13;
		let sum = &(&a[(j, j1)] + v21 * &a[(j, j2)] + v22 * &a[(j, j3)]);
		a[(j, j1)] -= sum * tau2;
		a[(j, j2)] -= sum * tau2 * v21;
		a[(j, j3)] -= sum * tau2 * v22;
	}
	if let Some(mut q) = q.rb_mut() {
		for j in 0..n {
			let sum = &(&q[(j, j0)]
				+ v11 * &q[(j, j1)]
				+ v12 * &q[(j, j2)]
				+ v13 * &q[(j, j3)]);
			q[(j, j0)] -= sum * tau1;
			q[(j, j1)] -= sum * tau1 * v11;
			q[(j, j2)] -= sum * tau1 * v12;
			q[(j, j3)] -= sum * tau1 * v13;
			let sum = &(&q[(j, j1)] + v21 * &q[(j, j2)] + v22 * &q[(j, j3)]);
			q[(j, j1)] -= sum * tau2;
			q[(j, j2)] -= sum * tau2 * v21;
			q[(j, j3)] -= sum * tau2 * v22;
		}
	}
	a[(j2, j0)] = zero();
	a[(j2, j1)] = zero();
	a[(j3, j0)] = zero();
	a[(j3, j1)] = zero();
	0
}
// The functions from `lapy2` through `laexc_21` are Rust translations of
// routines of Reference-LAPACK (https://github.com/Reference-LAPACK/lapack),
// release v3.12.1 (commit 6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca), files
// `SRC/dlapy2.f` (DLAPY2), `SRC/dlasy2.f` (DLASY2), `SRC/dlarfx.f` (DLARFX,
// order-3 case) and `SRC/dlaexc.f` (DLAEXC, `n1 + n2 = 3` cases); the
// fallback in `lahqr_schur22` follows `SRC/dlanv2.f` (DLANV2) in using DLAPY2.
// Material changes: DLASY2 is restricted to the 1x2 / 2x1 cases with
// `isgn = -1` and no transposes; DLARFG is replaced by faer's
// `make_householder_in_place`, converted to LAPACK's `tau`; DLARFX gains a
// power-of-two rescaled recomputation for a column whose direct update
// overflows; DLAEXC's acceptance test also rejects NaN. Standardization of the
// swapped 2x2 blocks reuses faer's `lahqr_schur22`. LAPACK's copyright notice
// and license terms are in `faer/COPYING.LAPACK.BSD`, which ships with the
// crate (see `NOTICE`).

/// LAPACK `dlapy2`: `sqrt(x^2 + y^2)` without unnecessary overflow, as
/// `w sqrt(1 + (z / w)^2)` with `w = max(|x|, |y|)`, `z = min(|x|, |y|)`.
/// faer's generic `hypot` squared scaled components and overflowed near
/// `max_positive / 2` until tensor4all/faer#274.
fn lapy2<T: RealField>(x: &T, y: &T) -> T {
	if x.is_nan() {
		return x.copy();
	}
	if y.is_nan() {
		return y.copy();
	}
	let (x, y) = (x.abs(), y.abs());
	let (w, z) = if x > y { (x, y) } else { (y, x) };
	if z == zero() || !w.is_finite() {
		w
	} else {
		let r = &(&z / &w);
		w * (one::<T>() + r * r).sqrt()
	}
}
/// LAPACK `dlasy2` restricted to the 1x2 (`n1 == 1`) and 2x1 (`n1 == 2`)
/// cases with `isgn = -1` and no transposes: solves `tl x - x tr = scale b`
/// for the `3 x 3` swap window `d` by complete pivoting. Returns
/// `(scale, x[0], x[1])`.
fn lasy2_12_21<T: RealField>(n1: usize, d: MatRef<'_, T>) -> (T, T, T) {
	const LOCU12: [usize; 4] = [2, 3, 0, 1];
	const LOCL21: [usize; 4] = [1, 0, 3, 2];
	const LOCU22: [usize; 4] = [3, 2, 1, 0];
	const XSWPIV: [bool; 4] = [false, false, true, true];
	const BSWPIV: [bool; 4] = [false, true, false, true];
	let eps = &eps::<T>();
	let smlnum = &(min_positive::<T>() / eps);
	let (smin, tmp, mut btmp) = if n1 == 1 {
		let tl = &d[(0, 0)];
		let tr = d.submatrix(1, 1, 2, 2);
		let max = tl
			.abs()
			.fmax(tr[(0, 0)].abs())
			.fmax(tr[(0, 1)].abs())
			.fmax(tr[(1, 0)].abs())
			.fmax(tr[(1, 1)].abs());
		(
			(eps * max).fmax(smlnum.copy()),
			[
				tl - &tr[(0, 0)],
				-&tr[(0, 1)],
				-&tr[(1, 0)],
				tl - &tr[(1, 1)],
			],
			[d[(0, 1)].copy(), d[(0, 2)].copy()],
		)
	} else {
		let tl = d.submatrix(0, 0, 2, 2);
		let tr = &d[(2, 2)];
		let max = tr
			.abs()
			.fmax(tl[(0, 0)].abs())
			.fmax(tl[(0, 1)].abs())
			.fmax(tl[(1, 0)].abs())
			.fmax(tl[(1, 1)].abs());
		(
			(eps * max).fmax(smlnum.copy()),
			[
				&tl[(0, 0)] - tr,
				tl[(1, 0)].copy(),
				tl[(0, 1)].copy(),
				&tl[(1, 1)] - tr,
			],
			[d[(0, 2)].copy(), d[(1, 2)].copy()],
		)
	};
	let mut ipiv = 0;
	for i in 1..4 {
		if tmp[i].abs() > tmp[ipiv].abs() {
			ipiv = i;
		}
	}
	let mut u11 = tmp[ipiv].copy();
	if u11.abs() <= smin {
		u11 = smin.copy();
	}
	let u12 = &tmp[LOCU12[ipiv]].copy();
	let l21 = &(&tmp[LOCL21[ipiv]] / &u11);
	let mut u22 = &tmp[LOCU22[ipiv]] - u12 * l21;
	if u22.abs() <= smin {
		u22 = smin.copy();
	}
	if BSWPIV[ipiv] {
		let temp = btmp[1].copy();
		btmp[1] = &btmp[0] - l21 * &temp;
		btmp[0] = temp;
	} else {
		btmp[1] = &btmp[1] - l21 * &btmp[0];
	}
	let mut scale = one::<T>();
	let two_smlnum = &(from_f64::<T>(2.0) * smlnum);
	if two_smlnum * btmp[1].abs() > u22.abs()
		|| two_smlnum * btmp[0].abs() > u11.abs()
	{
		scale = from_f64::<T>(0.5) / btmp[0].abs().fmax(btmp[1].abs());
		btmp[0] = &btmp[0] * &scale;
		btmp[1] = &btmp[1] * &scale;
	}
	let x1 = &btmp[1] / &u22;
	let x0 = &btmp[0] / &u11 - (u12 / &u11) * &x1;
	if XSWPIV[ipiv] {
		(scale, x1, x0)
	} else {
		(scale, x0, x1)
	}
}
/// LAPACK `dlarfg` for an order-3 reflector, via faer's generator: returns
/// the two computed entries of `v` and LAPACK's `tau`, so that
/// `(I - tau v v^T) (alpha, x0, x1)^T = (beta, 0, 0)^T` with `v[alpha] = 1`.
fn larfg3<T: RealField>(alpha: T, x0: T, x1: T) -> (T, T, T) {
	stack_mat!(tail, 2, 1, T);
	tail[(0, 0)] = x0;
	tail[(1, 0)] = x1;
	let mut head = alpha;
	let HouseholderInfo { tau, .. } =
		make_householder_in_place(&mut head, tail.rb_mut().col_mut(0));
	(tail[(0, 0)].copy(), tail[(1, 0)].copy(), tau.recip())
}
/// Applies `I - tau v v^T` (order 3, `|v_i| <= 1`, `tau <= 2`, as produced
/// by [`larfg3`]) to the vector `c`, with DLARFX's arithmetic. When an
/// intermediate overflows, the vector is recomputed scaled by the exact power
/// of two `1 / 8`, which bounds every intermediate by `max_positive`; the
/// result then overflows only if the reflected vector itself is not
/// representable. Other vectors keep DLARFX's arithmetic bit for bit.
fn larfx3_vec<T: RealField>(c: [&T; 3], v: &[T; 3], t: &[T; 3]) -> [T; 3] {
	let sum = &(&v[0] * c[0] + &v[1] * c[1] + &v[2] * c[2]);
	let out = [c[0] - sum * &t[0], c[1] - sum * &t[1], c[2] - sum * &t[2]];
	if out.iter().all(|x| x.is_finite()) || !c.iter().all(|x| x.is_finite()) {
		return out;
	}
	let down = &from_f64::<T>(0.125);
	let up = &from_f64::<T>(8.0);
	let c = [c[0] * down, c[1] * down, c[2] * down];
	let sum = &(&v[0] * &c[0] + &v[1] * &c[1] + &v[2] * &c[2]);
	[
		(&c[0] - sum * &t[0]) * up,
		(&c[1] - sum * &t[1]) * up,
		(&c[2] - sum * &t[2]) * up,
	]
}
/// LAPACK `dlarfx` with an order-3 reflector `I - tau v v^T` from the left.
fn larfx3_left<T: RealField>(mut c: MatMut<'_, T>, v: &[T; 3], tau: &T) {
	let t = &[tau * &v[0], tau * &v[1], tau * &v[2]];
	for j in 0..c.ncols() {
		let [c0, c1, c2] =
			larfx3_vec([&c[(0, j)], &c[(1, j)], &c[(2, j)]], v, t);
		c[(0, j)] = c0;
		c[(1, j)] = c1;
		c[(2, j)] = c2;
	}
}
/// LAPACK `dlarfx` with an order-3 reflector `I - tau v v^T` from the right.
fn larfx3_right<T: RealField>(mut c: MatMut<'_, T>, v: &[T; 3], tau: &T) {
	let t = &[tau * &v[0], tau * &v[1], tau * &v[2]];
	for j in 0..c.nrows() {
		let [c0, c1, c2] =
			larfx3_vec([&c[(j, 0)], &c[(j, 1)], &c[(j, 2)]], v, t);
		c[(j, 0)] = c0;
		c[(j, 1)] = c1;
		c[(j, 2)] = c2;
	}
}
/// `dlaexc`'s acceptance threshold `max(10 eps |d|_max, safmin / eps)`.
fn laexc_thresh<T: RealField>(d: MatRef<'_, T>) -> T {
	let eps = &eps::<T>();
	let mut dnorm = zero::<T>();
	for j in 0..d.ncols() {
		for i in 0..d.nrows() {
			dnorm = dnorm.fmax(d[(i, j)].abs());
		}
	}
	(from_f64::<T>(10.0) * eps * dnorm).fmax(min_positive::<T>() / eps)
}
/// Mirrors LAPACK `dlaexc` for `n1 = 1, n2 = 2`: the swap is performed
/// provisionally on a copy of the `3 x 3` window and rejected (status 1,
/// `a`/`q` untouched) when the entries that must vanish or reproduce the moved
/// singleton exceed the threshold; otherwise it is applied to `a` and `q`.
/// Unlike LAPACK, a NaN test entry also rejects.
fn laexc_12<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	j0: usize,
) -> isize {
	let n = a.nrows();
	let (j1, j2) = (j0 + 1, j0 + 2);
	stack_mat!(d, 3, 3, T);
	d.copy_from(a.rb().submatrix(j0, j0, 3, 3));
	let thresh = &laexc_thresh(d.rb());
	let (scale, x11, x12) = lasy2_12_21(1, d.rb());
	// ( scale, x11, x12 ) H = ( 0, 0, * )
	let (v0, v1, tau) = larfg3(x12, scale, x11);
	let v = &[v0, v1, one()];
	let t11 = &a[(j0, j0)].copy();
	larfx3_left(d.rb_mut(), v, &tau);
	larfx3_right(d.rb_mut(), v, &tau);
	let test = [d[(2, 0)].abs(), d[(2, 1)].abs(), (&d[(2, 2)] - t11).abs()];
	if !test.iter().all(|x| x <= thresh) {
		return 1;
	}
	larfx3_left(a.rb_mut().submatrix_mut(j0, j0, 3, n - j0), v, &tau);
	larfx3_right(a.rb_mut().submatrix_mut(0, j0, j2, 3), v, &tau);
	a[(j2, j0)] = zero();
	a[(j2, j1)] = zero();
	a[(j2, j2)] = t11.copy();
	if let Some(q) = q.rb_mut() {
		let nq = q.nrows();
		larfx3_right(q.submatrix_mut(0, j0, nq, 3), v, &tau);
	}
	0
}
/// Mirrors LAPACK `dlaexc` for `n1 = 2, n2 = 1`; see [`laexc_12`].
fn laexc_21<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	j0: usize,
) -> isize {
	let n = a.nrows();
	let (j1, j2) = (j0 + 1, j0 + 2);
	stack_mat!(d, 3, 3, T);
	d.copy_from(a.rb().submatrix(j0, j0, 3, 3));
	let thresh = &laexc_thresh(d.rb());
	let (scale, x11, x21) = lasy2_12_21(2, d.rb());
	// H ( -x11, -x21, scale )^T = ( *, 0, 0 )^T
	let (v1, v2, tau) = larfg3(-x11, -x21, scale);
	let v = &[one(), v1, v2];
	let t33 = &a[(j2, j2)].copy();
	larfx3_left(d.rb_mut(), v, &tau);
	larfx3_right(d.rb_mut(), v, &tau);
	let test = [d[(1, 0)].abs(), d[(2, 0)].abs(), (&d[(0, 0)] - t33).abs()];
	if !test.iter().all(|x| x <= thresh) {
		return 1;
	}
	larfx3_right(a.rb_mut().submatrix_mut(0, j0, j0 + 3, 3), v, &tau);
	larfx3_left(a.rb_mut().submatrix_mut(j0, j1, 3, n - j1), v, &tau);
	a[(j0, j0)] = t33.copy();
	a[(j1, j0)] = zero();
	a[(j2, j0)] = zero();
	if let Some(q) = q.rb_mut() {
		let nq = q.nrows();
		larfx3_right(q.submatrix_mut(0, j0, nq, 3), v, &tau);
	}
	0
}
pub(crate) fn schur_swap<T: RealField>(
	a: MatMut<T>,
	q: Option<MatMut<T>>,
	j0: usize,
	n1: usize,
	n2: usize,
) -> isize {
	// Preserve the internal dispatcher's historical kernels and handling of
	// rejected swaps.
	let _ = schur_swap_checked(a, q, j0, n1, n2, false);
	0
}
/// Swaps adjacent real Schur blocks and returns the swap status. With
/// `laexc`, the 1x2 and 2x1 cases use the [`laexc_12`]/[`laexc_21`] ports of
/// LAPACK `dlaexc`, which can reject; otherwise faer's historical kernels,
/// which always report success, are used.
pub(crate) fn schur_swap_checked<T: RealField>(
	mut a: MatMut<T>,
	mut q: Option<MatMut<T>>,
	j0: usize,
	n1: usize,
	n2: usize,
	laexc: bool,
) -> isize {
	let n = a.nrows();
	let j1 = j0 + 1;
	let j2 = j0 + 2;
	if n1 == 2 && (a[(j1, j0)] == zero()) {
		let first =
			schur_swap_checked(a.rb_mut(), q.rb_mut(), j1, 1, n2, laexc);
		if first != 0 {
			return first;
		}
		return schur_swap_checked(a.rb_mut(), q.rb_mut(), j0, 1, n2, laexc);
	}
	if n2 == 2 && (a[(j0 + n1 + 1, j0 + n1)] == zero()) {
		let first =
			schur_swap_checked(a.rb_mut(), q.rb_mut(), j0, n1, 1, laexc);
		if first != 0 {
			return first;
		}
		return schur_swap_checked(a.rb_mut(), q.rb_mut(), j1, n1, 1, laexc);
	}
	let schur_swap_impl = match (n1, n2) {
		(1, 1) => schur_swap_11::<T>,
		(2, 1) if laexc => laexc_21::<T>,
		(1, 2) if laexc => laexc_12::<T>,
		(2, 1) => schur_swap_21::<T>,
		(1, 2) => schur_swap_12::<T>,
		(2, 2) => schur_swap_22::<T>,
		_ => panic!(),
	};
	let status = schur_swap_impl(a.rb_mut(), q.rb_mut(), j0);
	if status != 0 {
		// DLAEXC: a rejected swap returns with T and Q unchanged. The kernels
		// reject before writing, so the standardization below must not run
		// either: it re-standardized both unswapped blocks of a rejected 2x2
		// swap (LAPACK `dget34`, tensor4all/faer#31).
		return status;
	}
	if n2 == 2 {
		let ((a00, a01, a10, a11), _, _, (cs, sn)) = lahqr_schur22(
			a[(j0, j0)].copy(),
			a[(j0, j1)].copy(),
			a[(j1, j0)].copy(),
			a[(j1, j1)].copy(),
		);
		let rot = JacobiRotation { c: cs, s: sn };
		a[(j0, j0)] = a00;
		a[(j0, j1)] = a01;
		a[(j1, j0)] = a10;
		a[(j1, j1)] = a11;
		if j2 < n {
			rot.apply_on_the_right_in_place(
				a.rb_mut()
					.transpose_mut()
					.get_mut(j2.., ..)
					.two_cols_mut(j0, j1),
			);
		}
		if j0 > 0 {
			rot.apply_on_the_right_in_place(
				a.rb_mut().get_mut(..j0, ..).two_cols_mut(j0, j1),
			);
		}
		if let Some(q) = q.rb_mut() {
			rot.apply_on_the_right_in_place(q.two_cols_mut(j0, j1));
		}
	}
	if n1 == 2 {
		let j0 = j0 + n2;
		let j1 = j1 + n2;
		let j2 = j2 + n2;
		let ((a00, a01, a10, a11), _, _, (cs, sn)) = lahqr_schur22(
			a[(j0, j0)].copy(),
			a[(j0, j1)].copy(),
			a[(j1, j0)].copy(),
			a[(j1, j1)].copy(),
		);
		let rot = JacobiRotation { c: cs, s: sn };
		a[(j0, j0)] = a00;
		a[(j0, j1)] = a01;
		a[(j1, j0)] = a10;
		a[(j1, j1)] = a11;
		if j2 < n {
			rot.apply_on_the_right_in_place(
				a.rb_mut()
					.transpose_mut()
					.get_mut(j2.., ..)
					.two_cols_mut(j0, j1),
			);
		}
		if j0 > 0 {
			rot.apply_on_the_right_in_place(
				a.rb_mut().get_mut(..j0, ..).two_cols_mut(j0, j1),
			);
		}
		if let Some(q) = q.rb_mut() {
			rot.apply_on_the_right_in_place(q.two_cols_mut(j0, j1));
		}
	}
	status
}
// The blocked (multishift) path inside is short-circuited on purpose: it arrived from upstream as
// `if true || jw < params.blocking_threshold` (04ef63628, 2024-12-04) and upstream has shipped it
// that way since, exactly like `ldlt/factor.rs`'s left-looking driver. The fork keeps it for update
// parity, so the constant condition is allowed rather than removed.
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[allow(clippy::overly_complex_bool_expr)] // both operands are kept as written: the constant records an upstream construction that is under review
fn aggressive_early_deflation<T: RealField>(
	want_t: bool,
	mut a: MatMut<'_, T>,
	mut z: Option<MatMut<'_, T>>,
	mut s_re: ColMut<'_, T>,
	mut s_im: ColMut<'_, T>,
	ilo: usize,
	ihi: usize,
	nw: usize,
	mut par: Par,
	mut stack: &mut MemStack,
	params: SchurParams,
) -> (usize, usize) {
	let n = a.nrows();
	let epsilon = eps::<T>();
	let zero_threshold = min_positive::<T>();
	let nw_max = (n - 3) / 3;
	let eps = &epsilon;
	let small_num = &(zero_threshold / eps * from_f64::<T>(n as f64));
	let jw = Ord::min(Ord::min(nw, ihi - ilo), nw_max);
	let kwtop = ihi - jw;
	let mut s_spike = if kwtop == ilo {
		zero()
	} else {
		a[(kwtop, kwtop - 1)].copy()
	};
	if kwtop + 1 == ihi {
		s_re[kwtop] = a[(kwtop, kwtop)].copy();
		s_im[kwtop] = zero();
		let mut ns = 1;
		let mut nd = 0;
		if s_spike.abs() <= (eps * a[(kwtop, kwtop)].abs()).fmax(small_num) {
			ns = 0;
			nd = 1;
			if kwtop > ilo {
				a[(kwtop, kwtop - 1)] = zero();
			}
		}
		return (ns, nd);
	}
	let mut v = unsafe { a.rb().submatrix(n - jw, 0, jw, jw).const_cast() };
	let mut tw = unsafe { a.rb().submatrix(n - jw, jw, jw, jw).const_cast() };
	let mut wh = unsafe {
		a.rb()
			.submatrix(n - jw, jw, jw, n - 2 * jw - 3)
			.const_cast()
	};
	let mut wv =
		unsafe { a.rb().submatrix(jw + 3, 0, n - 2 * jw - 3, jw).const_cast() };
	let mut a = unsafe { a.rb().const_cast() };
	let a_window = a.rb().submatrix(kwtop, kwtop, ihi - kwtop, ihi - kwtop);
	let mut s_re_window =
		unsafe { s_re.rb().subrows(kwtop, ihi - kwtop).const_cast() };
	let mut s_im_window =
		unsafe { s_im.rb().subrows(kwtop, ihi - kwtop).const_cast() };
	z!(tw.rb_mut())
		.for_each_triangular_lower(linalg::zip::Diag::Include, |unzip!(x)| {
			*x = zero()
		});
	for j in 0..jw {
		for i in 0..Ord::min(j + 2, jw) {
			tw[(i, j)] = a_window[(i, j)].copy();
		}
	}
	v.fill(zero());
	v.rb_mut().diagonal_mut().fill(one::<T>());
	let infqr = if true || jw < params.blocking_threshold {
		lahqr(
			true,
			tw.rb_mut(),
			Some(v.rb_mut()),
			s_re_window.rb_mut(),
			s_im_window.rb_mut(),
			0,
			jw,
		)
	} else {
		let infqr = multishift_qr(
			true,
			tw.rb_mut(),
			Some(v.rb_mut()),
			s_re_window.rb_mut(),
			s_im_window.rb_mut(),
			0,
			jw,
			par.reborrow(),
			stack.rb_mut(),
			params,
		)
		.0;
		for j in 0..jw {
			for i in j + 2..jw {
				tw[(i, j)] = zero();
			}
		}
		infqr
	};
	let infqr = infqr as usize;
	let mut ns = jw;
	let nd;
	let mut ilst = infqr;
	while ilst < ns {
		let s_spike = &s_spike;
		let mut bulge = false;
		if ns > 1 && (tw[(ns - 1, ns - 2)] != zero()) {
			bulge = true;
		}
		if !bulge {
			let mut __tmp = tw[(ns - 1, ns - 1)].abs();
			if __tmp == zero() {
				__tmp = s_spike.abs();
			}
			if s_spike.abs() * v[(0, ns - 1)].abs()
				<= (eps * __tmp).fmax(small_num)
			{
				ns -= 1;
			} else {
				let ifst = ns - 1;
				schur_move(tw.rb_mut(), Some(v.rb_mut()), ifst, &mut ilst);
				ilst += 1;
			}
		} else {
			let mut __tmp = tw[(ns - 1, ns - 1)].abs()
				+ tw[(ns - 1, ns - 2)].abs().sqrt()
					* tw[(ns - 2, ns - 1)].abs().sqrt();
			if __tmp == zero() {
				__tmp = s_spike.abs();
			}
			if (s_spike * &v[(0, ns - 1)])
				.abs()
				.fmax((s_spike * &v[(0, ns - 2)]).abs())
				<= (eps * __tmp).fmax(small_num)
			{
				ns -= 2;
			} else {
				let ifst = ns - 2;
				schur_move(tw.rb_mut(), Some(v.rb_mut()), ifst, &mut ilst);
				ilst += 2;
			}
		}
	}
	if ns == 0 {
		s_spike = zero();
	}
	if ns == jw {
		nd = jw - ns;
		ns -= infqr;
		return (ns, nd);
	}
	// Sort the undeflated eigenvalues `tw[infqr..ns]` by decreasing magnitude,
	// as LAPACK `dlaqr3` does. Each pass ends at `kend`, one before where the
	// previous pass stopped, so the window shrinks by at least one per pass and
	// the sort ends even when a swap leaves a pair out of order.
	let ev = |tw: &MatMut<'_, T>, i: usize, n: usize| -> T {
		if n == 1 {
			tw[(i, i)].abs()
		} else {
			tw[(i, i)].abs()
				+ tw[(i + 1, i)].abs().sqrt() * tw[(i, i + 1)].abs().sqrt()
		}
	};
	// Size of the block starting at `i` when the window ends at `kend`.
	let block = |tw: &MatMut<'_, T>, i: usize, kend: usize| -> usize {
		if i >= kend || tw[(i + 1, i)] == zero() {
			1
		} else {
			2
		}
	};
	let mut sorted = false;
	let mut i = ns;
	while !sorted && i > infqr {
		sorted = true;
		let kend = i - 1;
		i = infqr;
		let mut k = i + block(&tw, i, kend);
		while k <= kend {
			let n1 = k - i;
			let n2 = block(&tw, k, kend);
			if ev(&tw, i, n1) >= ev(&tw, k, n2) {
				i = k;
			} else {
				sorted = false;
				let ierr = schur_swap_checked(
					tw.rb_mut(),
					Some(v.rb_mut()),
					i,
					n1,
					n2,
					true,
				);
				if ierr == 0 {
					i += n2;
				} else {
					i = k;
				}
			}
			k = i + block(&tw, i, kend);
		}
	}
	let mut i = 0;
	while i < jw {
		let mut n1 = 1;
		if i + 1 < jw && (tw[(i + 1, i)] != zero()) {
			n1 = 2;
		}
		if n1 == 1 {
			s_re[kwtop + i] = tw[(i, i)].copy();
			s_im[kwtop + i] = zero();
		} else {
			let ((s1_re, s1_im), (s2_re, s2_im)) = lahqr_eig22(
				tw[(i, i)].copy(),
				tw[(i, i + 1)].copy(),
				tw[(i + 1, i)].copy(),
				tw[(i + 1, i + 1)].copy(),
			);
			s_re[kwtop + i] = s1_re;
			s_im[kwtop + i] = s1_im;
			s_re[kwtop + i + 1] = s2_re;
			s_im[kwtop + i + 1] = s2_im;
		}
		i += n1;
	}
	if s_spike != zero() {
		{
			let mut vv = wv.rb_mut().col_mut(0).subrows_mut(0, ns);
			for i in 0..ns {
				vv[i] = v[(0, i)].copy();
			}
			let mut head = vv[0].copy();
			let tail = vv.rb_mut().subrows_mut(1, ns - 1);
			let HouseholderInfo { tau, .. } =
				make_householder_in_place(&mut head, tail);
			let beta = head.copy();
			vv[0] = one::<T>();
			let tau = &tau.recip();
			{
				let mut tw_slice = tw.rb_mut().submatrix_mut(0, 0, ns, jw);
				let (mut tmp, _) = unsafe { temp_mat_uninit(jw, 1, stack) };
				let mut tmp = tmp.as_mat_mut().transpose_mut();
				matmul(
					tmp.rb_mut(),
					Accum::Replace,
					vv.rb().adjoint().as_mat(),
					tw_slice.rb(),
					one::<T>(),
					par.reborrow(),
				);
				matmul(
					tw_slice.rb_mut(),
					Accum::Add,
					vv.rb().as_mat(),
					tmp.as_ref(),
					-tau,
					par.reborrow(),
				);
			}
			{
				let mut tw_slice2 = tw.rb_mut().submatrix_mut(0, 0, jw, ns);
				let (mut tmp, _) = unsafe { temp_mat_uninit(jw, 1, stack) };
				let mut tmp = tmp.as_mat_mut();
				matmul(
					tmp.rb_mut(),
					Accum::Replace,
					tw_slice2.rb(),
					vv.rb().as_mat(),
					one::<T>(),
					par.reborrow(),
				);
				matmul(
					tw_slice2.rb_mut(),
					Accum::Add,
					tmp.as_ref(),
					vv.rb().adjoint().as_mat(),
					-tau,
					par.reborrow(),
				);
			}
			{
				let mut v_slice = v.rb_mut().submatrix_mut(0, 0, jw, ns);
				let (mut tmp, _) = unsafe { temp_mat_uninit(jw, 1, stack) };
				let mut tmp = tmp.as_mat_mut();
				matmul(
					tmp.rb_mut(),
					Accum::Replace,
					v_slice.rb(),
					vv.rb().as_mat(),
					one::<T>(),
					par.reborrow(),
				);
				matmul(
					v_slice.rb_mut(),
					Accum::Add,
					tmp.as_ref(),
					vv.rb().adjoint().as_mat(),
					-tau,
					par.reborrow(),
				);
			}
			vv[0] = beta;
		}
		{
			let mut householder = wv.rb_mut().col_mut(0).subrows_mut(0, ns - 1);
			hessenberg::hessenberg_in_place(
				tw.rb_mut().submatrix_mut(0, 0, ns, ns),
				householder.rb_mut().as_mat_mut().transpose_mut(),
				par.reborrow(),
				stack.rb_mut(),
				Default::default(),
			);
			apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
				tw.rb().submatrix(1, 0, ns - 1, ns - 1),
				householder.rb().transpose().as_mat(),
				Conj::Yes,
				unsafe { tw.rb().submatrix(1, ns, ns - 1, jw - ns).const_cast() },
				par.reborrow(),
				stack.rb_mut(),
			);
			apply_block_householder_sequence_on_the_right_in_place_with_conj(
				tw.rb().submatrix(1, 0, ns - 1, ns - 1),
				householder.rb().transpose().as_mat(),
				Conj::No,
				v.rb_mut().submatrix_mut(0, 1, jw, ns - 1),
				par.reborrow(),
				stack.rb_mut(),
			);
		}
	}
	if kwtop > 0 {
		a[(kwtop, kwtop - 1)] = &s_spike * &v[(0, 0)];
	}
	for j in 0..jw {
		for i in 0..Ord::min(j + 2, jw) {
			a[(kwtop + i, kwtop + j)] = tw[(i, j)].copy();
		}
	}
	nd = jw - ns;
	ns -= infqr;
	let (istart_m, istop_m);
	if want_t {
		istart_m = 0;
		istop_m = n;
	} else {
		istart_m = ilo;
		istop_m = ihi;
	}
	if ihi < istop_m {
		let mut i = ihi;
		while i < istop_m {
			let iblock = Ord::min(istop_m - i, wh.ncols());
			let mut a_slice =
				a.rb_mut().submatrix_mut(kwtop, i, ihi - kwtop, iblock);
			let mut wh_slice = wh.rb_mut().submatrix_mut(
				0,
				0,
				a_slice.nrows(),
				a_slice.ncols(),
			);
			matmul(
				wh_slice.rb_mut(),
				Accum::Replace,
				v.rb().adjoint(),
				a_slice.rb(),
				one::<T>(),
				par.reborrow(),
			);
			a_slice.copy_from(wh_slice.rb());
			i += iblock;
		}
	}
	if istart_m < kwtop {
		let mut i = istart_m;
		while i < kwtop {
			let iblock = Ord::min(kwtop - i, wv.nrows());
			let mut a_slice =
				a.rb_mut().submatrix_mut(i, kwtop, iblock, ihi - kwtop);
			let mut wv_slice = wv.rb_mut().submatrix_mut(
				0,
				0,
				a_slice.nrows(),
				a_slice.ncols(),
			);
			matmul(
				wv_slice.rb_mut(),
				Accum::Replace,
				a_slice.rb(),
				v.rb(),
				one::<T>(),
				par.reborrow(),
			);
			a_slice.copy_from(wv_slice.rb());
			i += iblock;
		}
	}
	if let Some(mut z) = z.rb_mut() {
		let mut i = 0;
		while i < n {
			let iblock = Ord::min(n - i, wv.nrows());
			let mut z_slice =
				z.rb_mut().submatrix_mut(i, kwtop, iblock, ihi - kwtop);
			let mut wv_slice = wv.rb_mut().submatrix_mut(
				0,
				0,
				z_slice.nrows(),
				z_slice.ncols(),
			);
			matmul(
				wv_slice.rb_mut(),
				Accum::Replace,
				z_slice.rb(),
				v.rb(),
				one::<T>(),
				par.reborrow(),
			);
			z_slice.copy_from(wv_slice.rb());
			i += iblock;
		}
	}
	(ns, nd)
}
fn move_bulge<T: RealField>(
	mut h: MatMut<'_, T>,
	mut v: ColMut<'_, T>,
	s1: (T, T),
	s2: (T, T),
) {
	let epsilon = &eps::<T>();
	let v0 = &v[0].copy();
	let v1 = &v[1].copy();
	let v2 = &v[2].copy();
	let refsum = &(v2.mul_real(v0) * &h[(3, 2)]);
	h[(3, 0)] = -refsum;
	h[(3, 1)] = -refsum * v1;
	h[(3, 2)] -= refsum * v2;
	v[0] = h[(1, 0)].copy();
	v[1] = h[(2, 0)].copy();
	v[2] = h[(3, 0)].copy();
	let mut beta = v[0].copy();
	let tail = v.rb_mut().subrows_mut(1, 2);
	let HouseholderInfo { tau, .. } =
		make_householder_in_place(&mut beta, tail);
	v[0] = tau.recip();
	if h[(3, 0)] != zero() || h[(3, 1)] != zero() || h[(3, 2)] != zero() {
		h[(1, 0)] = beta;
		h[(2, 0)] = zero();
		h[(3, 0)] = zero();
	} else {
		stack_mat!(vt, 3, 1, T);
		let mut vt = vt.rb_mut().col_mut(0);
		let h2 = h.rb().submatrix(1, 1, 3, 3);
		lahqr_shiftcolumn(h2, vt.rb_mut(), s1, s2);
		let mut beta_unused = vt[0].copy();
		let tail = vt.rb_mut().subrows_mut(1, 2);
		let HouseholderInfo { tau, .. } =
			make_householder_in_place(&mut beta_unused, tail);
		vt[0] = tau.recip();
		let vt0 = &vt[0].copy();
		let vt1 = &vt[1].copy();
		let vt2 = &vt[2].copy();
		let refsum = &(vt0 * &h[(1, 0)] + vt1 * &h[(2, 0)]);
		if (&h[(2, 0)] - refsum * vt1).abs1() + (refsum * vt2).abs1()
			> epsilon * (h[(0, 0)].abs1() + h[(1, 1)].abs1() + h[(2, 2)].abs1())
		{
			h[(1, 0)] = beta;
			h[(2, 0)] = zero();
			h[(3, 0)] = zero();
		} else {
			h[(1, 0)] -= refsum;
			h[(2, 0)] = zero();
			h[(3, 0)] = zero();
			v[0] = vt[0].copy();
			v[1] = vt[1].copy();
			v[2] = vt[2].copy();
		}
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn multishift_qr_sweep<T: RealField>(
	want_t: bool,
	a: MatMut<T>,
	mut z: Option<MatMut<T>>,
	s_re: ColMut<T>,
	s_im: ColMut<T>,
	ilo: usize,
	ihi: usize,
	mut par: Par,
	stack: &mut MemStack,
) {
	let n = a.nrows();
	assert!(n >= 12);
	let (mut v, _stack) =
		crate::linalg::temp_mat_zeroed(3, s_re.nrows() / 2, stack);
	let mut v = v.as_mat_mut();
	let n_block_max = (n - 3) / 3;
	let n_shifts_max =
		Ord::min(ihi - ilo - 1, Ord::max(2, 3 * (n_block_max / 4)));
	let mut n_shifts = Ord::min(s_re.nrows(), n_shifts_max);
	if n_shifts % 2 == 1 {
		n_shifts -= 1;
	}
	let n_bulges = n_shifts / 2;
	let n_block_desired = Ord::min(2 * n_shifts, n_block_max);
	let mut u = unsafe {
		a.rb()
			.submatrix(n - n_block_desired, 0, n_block_desired, n_block_desired)
			.const_cast()
	};
	let mut wh = unsafe {
		a.rb()
			.submatrix(
				n - n_block_desired,
				n_block_desired,
				n_block_desired,
				n - 2 * n_block_desired - 3,
			)
			.const_cast()
	};
	let mut wv = unsafe {
		a.rb()
			.submatrix(
				n_block_desired + 3,
				0,
				n - 2 * n_block_desired - 3,
				n_block_desired,
			)
			.const_cast()
	};
	let mut a = unsafe { a.rb().const_cast() };
	let mut i_pos_block = 0;
	introduce_bulges(
		ilo,
		ihi,
		n_block_desired,
		n_bulges,
		n_shifts,
		want_t,
		a.rb_mut(),
		z.rb_mut(),
		u.rb_mut(),
		v.rb_mut(),
		wh.rb_mut(),
		wv.rb_mut(),
		s_re.rb(),
		s_im.rb(),
		&mut i_pos_block,
		par.reborrow(),
	);
	move_bulges_down(
		ilo,
		ihi,
		n_block_desired,
		n_bulges,
		n_shifts,
		want_t,
		a.rb_mut(),
		z.rb_mut(),
		u.rb_mut(),
		v.rb_mut(),
		wh.rb_mut(),
		wv.rb_mut(),
		s_re.rb(),
		s_im.rb(),
		&mut i_pos_block,
		par.reborrow(),
	);
	remove_bulges(
		ilo,
		ihi,
		n_bulges,
		n_shifts,
		want_t,
		a.rb_mut(),
		z.rb_mut(),
		u.rb_mut(),
		v.rb_mut(),
		wh.rb_mut(),
		wv.rb_mut(),
		s_re.rb(),
		s_im.rb(),
		&mut i_pos_block,
		par,
	);
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[inline(never)]
fn introduce_bulges<T: RealField>(
	ilo: usize,
	ihi: usize,
	n_block_desired: usize,
	n_bulges: usize,
	n_shifts: usize,
	want_t: bool,
	mut a: MatMut<'_, T>,
	mut z: Option<MatMut<'_, T>>,
	mut u: MatMut<'_, T>,
	mut v: MatMut<'_, T>,
	mut wh: MatMut<'_, T>,
	mut wv: MatMut<'_, T>,
	s_re: ColRef<'_, T>,
	s_im: ColRef<'_, T>,
	i_pos_block: &mut usize,
	mut parallelism: Par,
) {
	let n = a.nrows();
	let eps = &eps::<T>();
	let small_num = &(min_positive::<T>() / eps * from_f64::<T>(n as f64));
	let n_block = Ord::min(n_block_desired, ihi - ilo);
	let mut istart_m = ilo;
	let mut istop_m = ilo + n_block;
	let mut u2 = u.rb_mut().submatrix_mut(0, 0, n_block, n_block);
	u2.fill(zero());
	u2.rb_mut().diagonal_mut().fill(one::<T>());
	for i_pos_last in ilo..ilo + n_block - 2 {
		let n_active_bulges = Ord::min(n_bulges, ((i_pos_last - ilo) / 2) + 1);
		for i_bulge in 0..n_active_bulges {
			let i_pos = i_pos_last - 2 * i_bulge;
			let mut v = v.rb_mut().col_mut(i_bulge);
			if i_pos == ilo {
				let h = a.rb().submatrix(ilo, ilo, 3, 3);
				let s1_re = s_re[s_re.nrows() - 1 - 2 * i_bulge].copy();
				let s1_im = s_im[s_im.nrows() - 1 - 2 * i_bulge].copy();
				let s2_re = s_re[s_re.nrows() - 1 - 2 * i_bulge - 1].copy();
				let s2_im = s_im[s_im.nrows() - 1 - 2 * i_bulge - 1].copy();
				lahqr_shiftcolumn(
					h,
					v.rb_mut(),
					(s1_re, s1_im),
					(s2_re, s2_im),
				);
				debug_assert!(v.nrows() == 3);
				let mut head = v[0].copy();
				let tail = v.rb_mut().subrows_mut(1, 2);
				let HouseholderInfo { tau, .. } =
					make_householder_in_place(&mut head, tail);
				v[0] = tau.recip();
			} else {
				let mut h =
					a.rb_mut().submatrix_mut(i_pos - 1, i_pos - 1, 4, 4);
				let s1_re = s_re[s_re.nrows() - 1 - 2 * i_bulge].copy();
				let s1_im = s_im[s_im.nrows() - 1 - 2 * i_bulge].copy();
				let s2_re = s_re[s_re.nrows() - 1 - 2 * i_bulge - 1].copy();
				let s2_im = s_im[s_im.nrows() - 1 - 2 * i_bulge - 1].copy();
				move_bulge(
					h.rb_mut(),
					v.rb_mut(),
					(s1_re, s1_im),
					(s2_re, s2_im),
				);
			}
			let v0 = &v[0].copy();
			let v1 = &v[1];
			let v2 = &v[2];
			for j in istart_m..i_pos + 3 {
				let sum = &(&a[(j, i_pos)]
					+ v1 * &a[(j, i_pos + 1)]
					+ v2 * &a[(j, i_pos + 2)]);
				a[(j, i_pos)] -= sum.mul_real(v0);
				a[(j, i_pos + 1)] -= sum.mul_real(v0) * v1;
				a[(j, i_pos + 2)] -= sum.mul_real(v0) * v2;
			}
			let sum = &(&a[(i_pos, i_pos)]
				+ v1 * &a[(i_pos + 1, i_pos)]
				+ v2 * &a[(i_pos + 2, i_pos)]);
			a[(i_pos, i_pos)] -= sum.mul_real(v0);
			a[(i_pos + 1, i_pos)] -= sum.mul_real(v0) * v1;
			a[(i_pos + 2, i_pos)] -= sum.mul_real(v0) * v2;
			if i_pos > ilo && (a[(i_pos, i_pos - 1)] != zero()) {
				let mut tst1 =
					a[(i_pos - 1, i_pos - 1)].abs1() + a[(i_pos, i_pos)].abs1();
				if tst1 == zero() {
					if i_pos > ilo + 1 {
						tst1 += a[(i_pos - 1, i_pos - 2)].abs1();
					}
					if i_pos > ilo + 2 {
						tst1 += a[(i_pos - 1, i_pos - 3)].abs1();
					}
					if i_pos > ilo + 3 {
						tst1 += a[(i_pos - 1, i_pos - 4)].abs1();
					}
					if i_pos < ihi - 1 {
						tst1 += a[(i_pos + 1, i_pos)].abs1();
					}
					if i_pos < ihi - 2 {
						tst1 += a[(i_pos + 2, i_pos)].abs1();
					}
					if i_pos < ihi - 3 {
						tst1 += a[(i_pos + 3, i_pos)].abs1();
					}
				}
				if a[(i_pos, i_pos - 1)].abs1() < (eps * tst1).fmax(small_num) {
					let ab = &a[(i_pos, i_pos - 1)]
						.abs1()
						.fmax(a[(i_pos - 1, i_pos)].abs1());
					let ba = &a[(i_pos, i_pos - 1)]
						.abs1()
						.fmin(a[(i_pos - 1, i_pos)].abs1());
					let aa = &a[(i_pos, i_pos)].abs1().fmax(
						(&a[(i_pos, i_pos)] - &a[(i_pos - 1, i_pos - 1)])
							.abs1(),
					);
					let bb = &a[(i_pos, i_pos)].abs1().fmin(
						(&a[(i_pos, i_pos)] - &a[(i_pos - 1, i_pos - 1)])
							.abs1(),
					);
					let s = &(aa + ab);
					if (ba * (ab / s))
						<= (eps * (bb * (aa / s))).fmax(small_num)
					{
						a[(i_pos, i_pos - 1)] = zero();
					}
				}
			}
		}
		for i_bulge in 0..n_active_bulges {
			let i_pos = i_pos_last - 2 * i_bulge;
			let v = v.rb_mut().col_mut(i_bulge);
			let v0 = &v[0].copy();
			let v1 = &v[1];
			let v2 = &v[2];
			for j in i_pos + 1..istop_m {
				let sum = &(&a[(i_pos, j)]
					+ v1 * &a[(i_pos + 1, j)]
					+ v2 * &a[(i_pos + 2, j)]);
				a[(i_pos, j)] -= sum.mul_real(v0);
				a[(i_pos + 1, j)] -= sum.mul_real(v0) * v1;
				a[(i_pos + 2, j)] -= sum.mul_real(v0) * v2;
			}
		}
		for i_bulge in 0..n_active_bulges {
			let i_pos = i_pos_last - 2 * i_bulge;
			let v = v.rb_mut().col_mut(i_bulge);
			let v0 = &v[0].copy();
			let v1 = &v[1];
			let v2 = &v[2];
			let i1 = 0;
			let i2 = Ord::min(
				u2.nrows(),
				(i_pos_last - ilo) + (i_pos_last - ilo) + 3,
			);
			for j in i1..i2 {
				let sum = &(&u2[(j, i_pos - ilo)]
					+ v1 * &u2[(j, i_pos - ilo + 1)]
					+ v2 * &u2[(j, i_pos - ilo + 2)]);
				u2[(j, i_pos - ilo)] -= sum.mul_real(v0);
				u2[(j, i_pos - ilo + 1)] -= sum.mul_real(v0) * v1;
				u2[(j, i_pos - ilo + 2)] -= sum.mul_real(v0) * v2;
			}
		}
	}
	if want_t {
		istart_m = 0;
		istop_m = n;
	} else {
		istart_m = ilo;
		istop_m = ihi;
	}
	if ilo + n_shifts + 1 < istop_m {
		let mut i = ilo + n_block;
		while i < istop_m {
			let iblock = Ord::min(istop_m - i, wh.ncols());
			let mut a_slice = a.rb_mut().submatrix_mut(ilo, i, n_block, iblock);
			let mut wh_slice = wh.rb_mut().submatrix_mut(
				0,
				0,
				a_slice.nrows(),
				a_slice.ncols(),
			);
			matmul(
				wh_slice.rb_mut(),
				Accum::Replace,
				u2.rb().adjoint(),
				a_slice.rb(),
				one::<T>(),
				parallelism.reborrow(),
			);
			a_slice.copy_from(wh_slice.rb());
			i += iblock;
		}
	}
	if istart_m < ilo {
		let mut i = istart_m;
		while i < ilo {
			let iblock = Ord::min(ilo - i, wv.nrows());
			let mut a_slice = a.rb_mut().submatrix_mut(i, ilo, iblock, n_block);
			let mut wv_slice = wv.rb_mut().submatrix_mut(
				0,
				0,
				a_slice.nrows(),
				a_slice.ncols(),
			);
			matmul(
				wv_slice.rb_mut(),
				Accum::Replace,
				a_slice.rb(),
				u2.rb(),
				one::<T>(),
				parallelism.reborrow(),
			);
			a_slice.copy_from(wv_slice.rb());
			i += iblock;
		}
	}
	if let Some(mut z) = z.rb_mut() {
		let mut i = 0;
		while i < n {
			let iblock = Ord::min(n - i, wv.nrows());
			let mut z_slice = z.rb_mut().submatrix_mut(i, ilo, iblock, n_block);
			let mut wv_slice = wv.rb_mut().submatrix_mut(
				0,
				0,
				z_slice.nrows(),
				z_slice.ncols(),
			);
			matmul(
				wv_slice.rb_mut(),
				Accum::Replace,
				z_slice.rb(),
				u2.rb(),
				one::<T>(),
				parallelism.reborrow(),
			);
			z_slice.copy_from(wv_slice.rb());
			i += iblock;
		}
	}
	*i_pos_block = ilo + n_block - n_shifts;
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[inline(never)]
fn move_bulges_down<T: RealField>(
	ilo: usize,
	ihi: usize,
	n_block_desired: usize,
	n_bulges: usize,
	n_shifts: usize,
	want_t: bool,
	mut a: MatMut<'_, T>,
	mut z: Option<MatMut<'_, T>>,
	mut u: MatMut<'_, T>,
	mut v: MatMut<'_, T>,
	mut wh: MatMut<'_, T>,
	mut wv: MatMut<'_, T>,
	s_re: ColRef<'_, T>,
	s_im: ColRef<'_, T>,
	i_pos_block: &mut usize,
	mut parallelism: Par,
) {
	let n = a.nrows();
	let eps = &eps::<T>();
	let small_num = &(min_positive::<T>() / eps * from_f64::<T>(n as f64));
	while *i_pos_block + n_block_desired < ihi {
		let n_pos = Ord::min(
			n_block_desired - n_shifts,
			ihi - n_shifts - 1 - *i_pos_block,
		);
		let n_block = n_shifts + n_pos;
		let mut u2 = u.rb_mut().submatrix_mut(0, 0, n_block, n_block);
		u2.fill(zero());
		u2.rb_mut().diagonal_mut().fill(one::<T>());
		let mut istart_m = *i_pos_block;
		let mut istop_m = *i_pos_block + n_block;
		for i_pos_last in
			*i_pos_block + n_shifts - 2..*i_pos_block + n_shifts - 2 + n_pos
		{
			for i_bulge in 0..n_bulges {
				let i_pos = i_pos_last - 2 * i_bulge;
				let mut v = v.rb_mut().col_mut(i_bulge);
				let mut h =
					a.rb_mut().submatrix_mut(i_pos - 1, i_pos - 1, 4, 4);
				let s1_re = s_re[s_re.nrows() - 1 - 2 * i_bulge].copy();
				let s1_im = s_im[s_im.nrows() - 1 - 2 * i_bulge].copy();
				let s2_re = s_re[s_re.nrows() - 1 - 2 * i_bulge - 1].copy();
				let s2_im = s_im[s_im.nrows() - 1 - 2 * i_bulge - 1].copy();
				move_bulge(
					h.rb_mut(),
					v.rb_mut(),
					(s1_re, s1_im),
					(s2_re, s2_im),
				);
				let v0 = &v[0].copy();
				let v1 = &v[1];
				let v2 = &v[2];
				for j in istart_m..i_pos + 3 {
					let sum = &(&a[(j, i_pos)]
						+ v1 * &a[(j, i_pos + 1)]
						+ v2 * &a[(j, i_pos + 2)]);
					a[(j, i_pos)] -= sum.mul_real(v0);
					a[(j, i_pos + 1)] -= sum.mul_real(v0) * v1;
					a[(j, i_pos + 2)] -= sum.mul_real(v0) * v2;
				}
				let sum = &(&a[(i_pos, i_pos)]
					+ v1 * &a[(i_pos + 1, i_pos)]
					+ v2 * &a[(i_pos + 2, i_pos)]);
				a[(i_pos, i_pos)] -= sum.mul_real(v0);
				a[(i_pos + 1, i_pos)] -= sum.mul_real(v0) * v1;
				a[(i_pos + 2, i_pos)] -= sum.mul_real(v0) * v2;
				if i_pos > ilo && a[(i_pos, i_pos - 1)] != zero() {
					let mut tst1 = a[(i_pos - 1, i_pos - 1)].abs1()
						+ a[(i_pos, i_pos)].abs1();
					if tst1 == zero() {
						if i_pos > ilo + 1 {
							tst1 += a[(i_pos - 1, i_pos - 2)].abs1();
						}
						if i_pos > ilo + 2 {
							tst1 += a[(i_pos - 1, i_pos - 3)].abs1();
						}
						if i_pos > ilo + 3 {
							tst1 += a[(i_pos - 1, i_pos - 4)].abs1();
						}
						if i_pos < ihi - 1 {
							tst1 += a[(i_pos + 1, i_pos)].abs1();
						}
						if i_pos < ihi - 2 {
							tst1 += a[(i_pos + 2, i_pos)].abs1();
						}
						if i_pos < ihi - 3 {
							tst1 += a[(i_pos + 3, i_pos)].abs1();
						}
					}
					if a[(i_pos, i_pos - 1)].abs1()
						< (eps * tst1).fmax(small_num)
					{
						let ab = &a[(i_pos, i_pos - 1)]
							.abs1()
							.fmax(a[(i_pos - 1, i_pos)].abs1());
						let ba = &a[(i_pos, i_pos - 1)]
							.abs1()
							.fmin(a[(i_pos - 1, i_pos)].abs1());
						let aa = &a[(i_pos, i_pos)].abs1().fmax(
							(&a[(i_pos, i_pos)] - &a[(i_pos - 1, i_pos - 1)])
								.abs1(),
						);
						let bb = &a[(i_pos, i_pos)].abs1().fmin(
							(&a[(i_pos, i_pos)] - &a[(i_pos - 1, i_pos - 1)])
								.abs1(),
						);
						let s = &(aa + ab);
						if (ba * (ab / s))
							<= (eps * (bb * (aa / s))).fmax(small_num)
						{
							a[(i_pos, i_pos - 1)] = zero();
						}
					}
				}
			}
			for i_bulge in 0..n_bulges {
				let i_pos = i_pos_last - 2 * i_bulge;
				let v = v.rb_mut().col_mut(i_bulge);
				let v0 = &v[0].copy();
				let v1 = &v[1];
				let v2 = &v[2];
				for j in i_pos + 1..istop_m {
					let sum = &(&a[(i_pos, j)]
						+ v1 * &a[(i_pos + 1, j)]
						+ v2 * &a[(i_pos + 2, j)]);
					a[(i_pos, j)] -= sum.mul_real(v0);
					a[(i_pos + 1, j)] -= sum.mul_real(v0) * v1;
					a[(i_pos + 2, j)] -= sum.mul_real(v0) * v2;
				}
			}
			for i_bulge in 0..n_bulges {
				let i_pos = i_pos_last - 2 * i_bulge;
				let v = v.rb_mut().col_mut(i_bulge);
				let v0 = &v[0].copy();
				let v1 = &v[1];
				let v2 = &v[2];
				let i1 = (i_pos - *i_pos_block)
					- (i_pos_last + 2 - *i_pos_block - n_shifts);
				let i2 = Ord::min(
					u2.nrows(),
					(i_pos_last - *i_pos_block)
						+ (i_pos_last + 2 - *i_pos_block - n_shifts)
						+ 3,
				);
				for j in i1..i2 {
					let sum = &(&u2[(j, i_pos - *i_pos_block)]
						+ v1 * &u2[(j, i_pos - *i_pos_block + 1)]
						+ v2 * &u2[(j, i_pos - *i_pos_block + 2)]);
					u2[(j, i_pos - *i_pos_block)] -= sum.mul_real(v0);
					u2[(j, i_pos - *i_pos_block + 1)] -= sum.mul_real(v0) * v1;
					u2[(j, i_pos - *i_pos_block + 2)] -= sum.mul_real(v0) * v2;
				}
			}
		}
		if want_t {
			istart_m = 0;
			istop_m = n;
		} else {
			istart_m = ilo;
			istop_m = ihi;
		}
		if *i_pos_block + n_block < istop_m {
			let mut i = *i_pos_block + n_block;
			while i < istop_m {
				let iblock = Ord::min(istop_m - i, wh.ncols());
				let mut a_slice =
					a.rb_mut().submatrix_mut(*i_pos_block, i, n_block, iblock);
				let mut wh_slice = wh.rb_mut().submatrix_mut(
					0,
					0,
					a_slice.nrows(),
					a_slice.ncols(),
				);
				matmul(
					wh_slice.rb_mut(),
					Accum::Replace,
					u2.rb().adjoint(),
					a_slice.rb(),
					one::<T>(),
					parallelism.reborrow(),
				);
				a_slice.copy_from(wh_slice.rb());
				i += iblock;
			}
		}
		if istart_m < *i_pos_block {
			let mut i = istart_m;
			while i < *i_pos_block {
				let iblock = Ord::min(*i_pos_block - i, wv.nrows());
				let mut a_slice =
					a.rb_mut().submatrix_mut(i, *i_pos_block, iblock, n_block);
				let mut wv_slice = wv.rb_mut().submatrix_mut(
					0,
					0,
					a_slice.nrows(),
					a_slice.ncols(),
				);
				matmul(
					wv_slice.rb_mut(),
					Accum::Replace,
					a_slice.rb(),
					u2.rb(),
					one::<T>(),
					parallelism.reborrow(),
				);
				a_slice.copy_from(wv_slice.rb());
				i += iblock;
			}
		}
		if let Some(mut z) = z.rb_mut() {
			let mut i = 0;
			while i < n {
				let iblock = Ord::min(n - i, wv.nrows());
				let mut z_slice =
					z.rb_mut().submatrix_mut(i, *i_pos_block, iblock, n_block);
				let mut wv_slice = wv.rb_mut().submatrix_mut(
					0,
					0,
					z_slice.nrows(),
					z_slice.ncols(),
				);
				matmul(
					wv_slice.rb_mut(),
					Accum::Replace,
					z_slice.rb(),
					u2.rb(),
					one::<T>(),
					parallelism.reborrow(),
				);
				z_slice.copy_from(wv_slice.rb());
				i += iblock;
			}
		}
		*i_pos_block += n_pos;
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[inline(never)]
fn remove_bulges<T: RealField>(
	ilo: usize,
	ihi: usize,
	n_bulges: usize,
	n_shifts: usize,
	want_t: bool,
	mut a: MatMut<'_, T>,
	mut z: Option<MatMut<'_, T>>,
	mut u: MatMut<'_, T>,
	mut v: MatMut<'_, T>,
	mut wh: MatMut<'_, T>,
	mut wv: MatMut<'_, T>,
	s_re: ColRef<'_, T>,
	s_im: ColRef<'_, T>,
	i_pos_block: &mut usize,
	mut parallelism: Par,
) {
	let n = a.nrows();
	let eps = &eps::<T>();
	let small_num = &(min_positive::<T>() / eps * from_f64::<T>(n as f64));
	{
		let n_block = ihi - *i_pos_block;
		let mut u2 = u.rb_mut().submatrix_mut(0, 0, n_block, n_block);
		u2.fill(zero());
		u2.rb_mut().diagonal_mut().fill(one::<T>());
		let mut istart_m = *i_pos_block;
		let mut istop_m = ihi;
		for i_pos_last in *i_pos_block + n_shifts - 2..ihi + n_shifts - 1 {
			let mut i_bulge_start = if i_pos_last + 3 > ihi {
				(i_pos_last + 3 - ihi) / 2
			} else {
				0
			};
			for i_bulge in i_bulge_start..n_bulges {
				let i_pos = i_pos_last - 2 * i_bulge;
				if i_pos == ihi - 2 {
					let mut v = v.rb_mut().subrows_mut(0, 2).col_mut(i_bulge);
					let mut h =
						a.rb_mut().subrows_mut(i_pos, 2).col_mut(i_pos - 1);
					let mut beta = h[0].copy();
					let tail = h.rb_mut().subrows_mut(1, 1);
					let HouseholderInfo { tau, .. } =
						make_householder_in_place(&mut beta, tail);
					v[0] = tau.recip();
					v[1] = h[1].copy();
					h[0] = beta;
					h[1] = zero();
					let t0 = &v[0];
					let v1 = &v[1];
					let t1 = &(t0 * v1);
					for j in istart_m..i_pos + 2 {
						let sum = &(&a[(j, i_pos)] + v1 * &a[(j, i_pos + 1)]);
						a[(j, i_pos)] -= sum * t0;
						a[(j, i_pos + 1)] -= sum * t1;
					}
					for j in i_pos..istop_m {
						let sum = &(&a[(i_pos, j)] + v1 * &a[(i_pos + 1, j)]);
						a[(i_pos, j)] -= sum * t0;
						a[(i_pos + 1, j)] -= sum * t1;
					}
					for j in 0..u2.nrows() {
						let sum = &(&u2[(j, i_pos - *i_pos_block)]
							+ v1 * &u2[(j, i_pos - *i_pos_block + 1)]);
						u2[(j, i_pos - *i_pos_block)] -= sum * t0;
						u2[(j, i_pos - *i_pos_block + 1)] -= sum * t1;
					}
				} else {
					let mut v = v.rb_mut().col_mut(i_bulge);
					let mut h =
						a.rb_mut().submatrix_mut(i_pos - 1, i_pos - 1, 4, 4);
					let s1_re = s_re[s_re.nrows() - 1 - 2 * i_bulge].copy();
					let s1_im = s_im[s_im.nrows() - 1 - 2 * i_bulge].copy();
					let s2_re = s_re[s_re.nrows() - 1 - 2 * i_bulge - 1].copy();
					let s2_im = s_im[s_im.nrows() - 1 - 2 * i_bulge - 1].copy();
					move_bulge(
						h.rb_mut(),
						v.rb_mut(),
						(s1_re, s1_im),
						(s2_re, s2_im),
					);
					{
						let t0 = &v[0];
						let v1 = &v[1];
						let t1 = &(t0 * v1);
						let v2 = &v[2];
						let t2 = &(t0 * v2);
						for j in istart_m..i_pos + 3 {
							let sum = &(&a[(j, i_pos)]
								+ v1 * &a[(j, i_pos + 1)]
								+ v2 * &a[(j, i_pos + 2)]);
							a[(j, i_pos)] -= sum * t0;
							a[(j, i_pos + 1)] -= sum * t1;
							a[(j, i_pos + 2)] -= sum * t2;
						}
					}
					let v0 = &v[0].copy();
					let v1 = &v[1];
					let v2 = &v[2];
					let sum = &(&a[(i_pos, i_pos)]
						+ v1 * &a[(i_pos + 1, i_pos)]
						+ v2 * &a[(i_pos + 2, i_pos)]);
					a[(i_pos, i_pos)] -= sum.mul_real(v0);
					a[(i_pos + 1, i_pos)] -= sum.mul_real(v0) * v1;
					a[(i_pos + 2, i_pos)] -= sum.mul_real(v0) * v2;
					if i_pos > ilo && a[(i_pos, i_pos - 1)] != zero() {
						let mut tst1 = a[(i_pos - 1, i_pos - 1)].abs1()
							+ a[(i_pos, i_pos)].abs1();
						if tst1 == zero() {
							if i_pos > ilo + 1 {
								tst1 += a[(i_pos - 1, i_pos - 2)].abs1();
							}
							if i_pos > ilo + 2 {
								tst1 += a[(i_pos - 1, i_pos - 3)].abs1();
							}
							if i_pos > ilo + 3 {
								tst1 += a[(i_pos - 1, i_pos - 4)].abs1();
							}
							if i_pos < ihi - 1 {
								tst1 += a[(i_pos + 1, i_pos)].abs1();
							}
							if i_pos < ihi - 2 {
								tst1 += a[(i_pos + 2, i_pos)].abs1();
							}
							if i_pos < ihi - 3 {
								tst1 += a[(i_pos + 3, i_pos)].abs1();
							}
						}
						if a[(i_pos, i_pos - 1)].abs1()
							< (eps * tst1).fmax(small_num)
						{
							let ab = &a[(i_pos, i_pos - 1)]
								.abs1()
								.fmax(a[(i_pos - 1, i_pos)].abs1());
							let ba = &a[(i_pos, i_pos - 1)]
								.abs1()
								.fmin(a[(i_pos - 1, i_pos)].abs1());
							let aa = &a[(i_pos, i_pos)].abs1().fmax(
								(&a[(i_pos, i_pos)]
									- &a[(i_pos - 1, i_pos - 1)])
									.abs1(),
							);
							let bb = &a[(i_pos, i_pos)].abs1().fmin(
								(&a[(i_pos, i_pos)]
									- &a[(i_pos - 1, i_pos - 1)])
									.abs1(),
							);
							let s = &(aa + ab);
							if (ba * (ab / s))
								<= (eps * (bb * (aa / s))).fmax(small_num)
							{
								a[(i_pos, i_pos - 1)] = zero();
							}
						}
					}
				}
			}
			i_bulge_start = if i_pos_last + 4 > ihi {
				(i_pos_last + 4 - ihi) / 2
			} else {
				0
			};
			for i_bulge in i_bulge_start..n_bulges {
				let i_pos = i_pos_last - 2 * i_bulge;
				let v = v.rb_mut().col_mut(i_bulge);
				let v0 = &v[0].copy();
				let v1 = &v[1];
				let v2 = &v[2];
				for j in i_pos + 1..istop_m {
					let sum = &(&a[(i_pos, j)]
						+ v1 * &a[(i_pos + 1, j)]
						+ v2 * &a[(i_pos + 2, j)]);
					a[(i_pos, j)] -= sum.mul_real(v0);
					a[(i_pos + 1, j)] -= sum.mul_real(v0) * v1;
					a[(i_pos + 2, j)] -= sum.mul_real(v0) * v2;
				}
			}
			for i_bulge in i_bulge_start..n_bulges {
				let i_pos = i_pos_last - 2 * i_bulge;
				let v = v.rb_mut().col_mut(i_bulge);
				let v0 = &v[0].copy();
				let v1 = &v[1];
				let v2 = &v[2];
				let i1 = (i_pos - *i_pos_block)
					- (i_pos_last + 2 - *i_pos_block - n_shifts);
				let i2 = Ord::min(
					u2.nrows(),
					(i_pos_last - *i_pos_block)
						+ (i_pos_last + 2 - *i_pos_block - n_shifts)
						+ 3,
				);
				for j in i1..i2 {
					let sum = &(&u2[(j, i_pos - *i_pos_block)]
						+ v1 * &u2[(j, i_pos - *i_pos_block + 1)]
						+ v2 * &u2[(j, i_pos - *i_pos_block + 2)]);
					u2[(j, i_pos - *i_pos_block)] -= sum.mul_real(v0);
					u2[(j, i_pos - *i_pos_block + 1)] -= sum.mul_real(v0) * v1;
					u2[(j, i_pos - *i_pos_block + 2)] -= sum.mul_real(v0) * v2;
				}
			}
		}
		if want_t {
			istart_m = 0;
			istop_m = n;
		} else {
			istart_m = ilo;
			istop_m = ihi;
		}
		debug_assert!(*i_pos_block + n_block == ihi);
		if ihi < istop_m {
			let mut i = ihi;
			while i < istop_m {
				let iblock = Ord::min(istop_m - i, wh.ncols());
				let mut a_slice =
					a.rb_mut().submatrix_mut(*i_pos_block, i, n_block, iblock);
				let mut wh_slice = wh.rb_mut().submatrix_mut(
					0,
					0,
					a_slice.nrows(),
					a_slice.ncols(),
				);
				matmul(
					wh_slice.rb_mut(),
					Accum::Replace,
					u2.rb().adjoint(),
					a_slice.rb(),
					one::<T>(),
					parallelism.reborrow(),
				);
				a_slice.copy_from(wh_slice.rb());
				i += iblock;
			}
		}
		if istart_m < *i_pos_block {
			let mut i = istart_m;
			while i < *i_pos_block {
				let iblock = Ord::min(*i_pos_block - i, wv.nrows());
				let mut a_slice =
					a.rb_mut().submatrix_mut(i, *i_pos_block, iblock, n_block);
				let mut wv_slice = wv.rb_mut().submatrix_mut(
					0,
					0,
					a_slice.nrows(),
					a_slice.ncols(),
				);
				matmul(
					wv_slice.rb_mut(),
					Accum::Replace,
					a_slice.rb(),
					u2.rb(),
					one::<T>(),
					parallelism.reborrow(),
				);
				a_slice.copy_from(wv_slice.rb());
				i += iblock;
			}
		}
		if let Some(mut z) = z.rb_mut() {
			let mut i = 0;
			while i < n {
				let iblock = Ord::min(n - i, wv.nrows());
				let mut z_slice =
					z.rb_mut().submatrix_mut(i, *i_pos_block, iblock, n_block);
				let mut wv_slice = wv.rb_mut().submatrix_mut(
					0,
					0,
					z_slice.nrows(),
					z_slice.ncols(),
				);
				matmul(
					wv_slice.rb_mut(),
					Accum::Replace,
					z_slice.rb(),
					u2.rb(),
					one::<T>(),
					parallelism.reborrow(),
				);
				z_slice.copy_from(wv_slice.rb());
				i += iblock;
			}
		}
	}
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
pub fn multishift_qr<T: RealField>(
	want_t: bool,
	a: MatMut<'_, T>,
	z: Option<MatMut<'_, T>>,
	w_re: ColMut<'_, T>,
	w_im: ColMut<'_, T>,
	ilo: usize,
	ihi: usize,
	mut parallelism: Par,
	stack: &mut MemStack,
	params: SchurParams,
) -> (isize, usize, usize) {
	assert!(a.nrows() == a.ncols());
	assert!(ilo <= ihi);
	let n = a.nrows();
	let nh = ihi - ilo;
	assert!(w_re.nrows() == n);
	assert!(w_im.nrows() == n);
	if let Some(z) = z.rb() {
		assert!(z.nrows() == n);
		assert!(z.ncols() == n);
	}
	let mut a = a;
	let mut z = z;
	let mut w_re = w_re;
	let mut w_im = w_im;
	let mut stack = stack;
	let non_convergence_limit_window = 5;
	let non_convergence_limit_shift = 6;
	let dat1 = &from_f64::<T>(0.75);
	let dat2 = &from_f64::<T>(-0.4375);
	let nmin = Ord::max(15, params.blocking_threshold);
	let nibble = params.nibble_threshold;
	let nsr = params.effective_shift_count(n, nh);
	let nsr = Ord::min(Ord::min(nsr, n.saturating_sub(3) / 6), ihi - ilo - 1);
	let nsr = Ord::max(nsr / 2 * 2, 2);
	let nwr = params.effective_deflation_window(n, nh);
	let nwr = Ord::max(nwr, 2);
	let nwr = Ord::min(Ord::min(nwr, n.saturating_sub(1) / 3), ihi - ilo);
	if n < nmin {
		let err = lahqr(want_t, a, z, w_re, w_im, ilo, ihi);
		return (err, 0, 0);
	}
	if nh == 0 {
		return (0, 0, 0);
	}
	let nw_max = (n - 3) / 3;
	let itmax = 30 * Ord::max(10, nh);
	let mut k_defl = 0;
	let mut istop = ihi;
	let mut info = 0;
	let mut nw = 0;
	let mut count_aed = 0;
	let mut count_sweep = 0;
	for iter in 0..itmax + 1 {
		if iter == itmax {
			info = istop as isize;
			break;
		}
		if ilo + 1 >= istop {
			if ilo + 1 == istop {
				w_re[ilo] = a[(ilo, ilo)].copy();
				w_im[ilo] = zero();
			}
			break;
		}
		let mut istart = ilo;
		for i in (ilo + 1..istop).rev() {
			if a[(i, i - 1)] == zero() {
				istart = i;
				break;
			}
		}
		let nh = istop - istart;
		let nwupbd = Ord::min(nh, nw_max);
		if k_defl < non_convergence_limit_window {
			nw = Ord::min(nwupbd, nwr);
		} else {
			nw = Ord::min(nwupbd, 2 * nw);
		}
		if nh <= 4 {
			nw = nh;
		}
		if nw < nw_max {
			if nw + 1 >= nh {
				nw = nh;
			}
			let kwtop = istop - nw;
			if kwtop > istart + 2
				&& a[(kwtop, kwtop - 1)].abs1()
					> a[(kwtop - 1, kwtop - 2)].abs1()
			{
				nw += 1;
			}
		}
		let (ls, ld) = aggressive_early_deflation(
			want_t,
			a.rb_mut(),
			z.rb_mut(),
			w_re.rb_mut(),
			w_im.rb_mut(),
			istart,
			istop,
			nw,
			parallelism.reborrow(),
			stack.rb_mut(),
			params,
		);
		count_aed += 1;
		istop -= ld;
		if ld > 0 {
			k_defl = 0;
		}
		if ld > 0
			&& (100 * ld > nwr * nibble
				|| (istop - istart) <= Ord::min(nmin, nw_max))
		{
			continue;
		}
		k_defl += 1;
		let mut ns = Ord::min(nh - 1, Ord::min(Ord::max(2, ls), nsr));
		ns = ns / 2 * 2;
		let mut i_shifts = istop - ls;
		if k_defl % non_convergence_limit_shift == 0 {
			for i in (i_shifts + 1..istop).rev().step_by(2) {
				if i >= ilo + 2 {
					let ss = &(a[(i, i - 1)].abs1() + a[(i - 1, i - 2)].abs1());
					let aa = dat1 * ss + &a[(i, i)];
					let bb = ss.copy();
					let cc = dat2 * ss;
					let dd = aa.copy();
					let (s1, s2) = lahqr_eig22(aa, bb, cc, dd);
					w_re[i - 1] = s1.0;
					w_im[i - 1] = s1.1;
					w_re[i] = s2.0;
					w_im[i] = s2.1;
				} else {
					w_re[i] = a[(i, i)].copy();
					w_re[i - 1] = a[(i, i)].copy();
					w_im[i] = zero();
					w_im[i - 1] = zero();
				}
			}
		} else {
			if ls <= ns / 2 {
				let mut temp = a.rb_mut().submatrix_mut(n - ns, 0, ns, ns);
				let mut shifts_re = w_re.rb_mut().subrows_mut(istop - ns, ns);
				let mut shifts_im = w_im.rb_mut().subrows_mut(istop - ns, ns);
				let ierr = lahqr(
					false,
					temp.rb_mut(),
					None,
					shifts_re.rb_mut(),
					shifts_im.rb_mut(),
					0,
					ns,
				) as usize;
				ns -= ierr;
				if ns < 2 {
					let aa = a[(istop - 2, istop - 2)].copy();
					let bb = a[(istop - 2, istop - 1)].copy();
					let cc = a[(istop - 1, istop - 2)].copy();
					let dd = a[(istop - 1, istop - 1)].copy();
					let (s1, s2) = lahqr_eig22(aa, bb, cc, dd);
					w_re[istop - 2] = s1.0;
					w_im[istop - 2] = s1.1;
					w_re[istop - 1] = s2.0;
					w_im[istop - 1] = s2.1;
					ns = 2;
				}
				i_shifts = istop - ns;
			}
			let mut sorted = false;
			let mut k = istop;
			while !sorted && k > i_shifts {
				sorted = true;
				for i in i_shifts..k - 1 {
					if (w_re[i].abs() + w_im[i].abs())
						< (w_re[i + 1].abs() + w_im[i + 1].abs())
					{
						sorted = false;
						let wi = (w_re[i].copy(), w_im[i].copy());
						let wip1 = (w_re[i + 1].copy(), w_im[i + 1].copy());
						w_re[i] = wip1.0;
						w_im[i] = wip1.1;
						w_re[i + 1] = wi.0;
						w_im[i + 1] = wi.1;
					}
				}
				k -= 1;
			}
			for i in (i_shifts + 2..istop).rev().step_by(2) {
				if w_im[i] != -&w_im[i - 1] {
					let tmp = (w_re[i].copy(), w_im[i].copy());
					w_re[i] = w_re[i - 1].copy();
					w_im[i] = w_im[i - 1].copy();
					w_re[i - 1] = w_re[i - 2].copy();
					w_im[i - 1] = w_im[i - 2].copy();
					w_re[i - 2] = tmp.0;
					w_im[i - 2] = tmp.1;
				}
			}
			if ns > 1 && ns % 2 == 1 {
				ns -= 1;
			}
			i_shifts = istop - ns;
		}
		if ns == 2 && (w_im[i_shifts] == zero()) {
			if (&w_re[i_shifts] - &a[(istop - 1, istop - 1)]).abs()
				< (&w_re[i_shifts + 1] - &a[(istop - 1, istop - 1)]).abs()
			{
				w_re[i_shifts + 1] = w_re[i_shifts].copy();
				w_im[i_shifts + 1] = w_im[i_shifts].copy();
			} else {
				w_re[i_shifts] = w_re[i_shifts + 1].copy();
				w_im[i_shifts] = w_im[i_shifts + 1].copy();
			}
		}
		let mut shifts_re = w_re.rb_mut().subrows_mut(i_shifts, ns);
		let mut shifts_im = w_im.rb_mut().subrows_mut(i_shifts, ns);
		multishift_qr_sweep(
			want_t,
			a.rb_mut(),
			z.rb_mut(),
			shifts_re.rb_mut(),
			shifts_im.rb_mut(),
			istart,
			istop,
			parallelism.reborrow(),
			stack.rb_mut(),
		);
		count_sweep += 1;
	}
	(info, count_aed, count_sweep)
}
/// [`make_householder_in_place`] for a real tail of `N = 1` or `2` entries held in registers,
/// returning its `tau` (faer's convention, the reciprocal of LAPACK's). `lahqr` builds one such
/// reflector per backward `istart2` probe and per bulge step; the generic generator costs a
/// SIMD dispatch, a three-accumulator `norm_l2` and two `zip!` passes for at most two entries
/// (tensor4all/colmat-rs#390).
///
/// Bit-identical to the generic generator, not just close to it: for `f32`/`f64` `norm_l2`
/// places each of the at most two squares in its own SIMD lane (every other lane is zero), so
/// its middle accumulator is exactly `x0^2` or `x0^2 + x1^2` whatever the instruction set, and
/// everything after the norm is the same scalar expression sequence as
/// `make_householder_imp`. Any other type, a sum of squares outside `norm_l2`'s unscaled range
/// (or NaN), and a head above the generator's `x / 4` rescaling threshold take the generic
/// generator itself.
#[inline(always)]
fn make_householder_small<T: RealField, const N: usize>(
	head: &mut T,
	tail: &mut [T; N],
) -> T {
	const { core::assert!(N == 1 || N == 2) };
	#[inline(never)]
	fn generic<T: RealField, const N: usize>(
		head: &mut T,
		tail: &mut [T; N],
	) -> T {
		stack_mat!(buf, 2, 1, T);
		let mut buf = buf.rb_mut().col_mut(0).subrows_mut(0, N);
		for k in 0..N {
			buf[k] = tail[k].copy();
		}
		let HouseholderInfo { tau, .. } =
			make_householder_in_place(head, buf.rb_mut());
		for k in 0..N {
			tail[k] = buf[k].copy();
		}
		tau
	}
	if const { !(T::IS_NATIVE_F32 || T::IS_NATIVE_F64) } {
		return generic(head, tail);
	}
	let acc_med = if N == 1 {
		tail[0].abs2()
	} else {
		tail[0].abs2() + tail[1].abs2()
	};
	// `norm_l2` takes the unscaled accumulator exactly on this range; NaN fails it too.
	if !(acc_med >= sqrt_min_positive::<T>()
		&& acc_med < sqrt_max_positive::<T>())
	{
		return generic(head, tail);
	}
	let tail_norm = acc_med.sqrt();
	let mut head_norm = head.abs();
	// `tail_norm <= sqrt_max_positive^(1/2)` is far below the rescaling threshold; the head
	// is not.
	if head_norm > max_positive::<T>() {
		return generic(head, tail);
	}
	if head_norm < min_positive::<T>() {
		*head = zero();
		head_norm = zero();
	}
	// `tail_norm >= min_positive^(1/4)`, so the generator's identity-reflector exit
	// (`tail_norm < min_positive`) cannot be taken here.
	let head_norm = &head_norm;
	let one_half = &from_f64::<T>(0.5);
	let norm = head_norm.hypot(&tail_norm);
	let sign = if *head_norm != zero() {
		head.mul_real(head_norm.recip())
	} else {
		one()
	};
	let signed_norm = &(sign * norm);
	let head_with_beta = &(&*head + signed_norm);
	let head_with_beta_inv = head_with_beta.recip();
	for x in tail.iter_mut() {
		*x *= &head_with_beta_inv;
	}
	*head = -signed_norm;
	one_half * (one::<T>() + (tail_norm * head_with_beta_inv.abs()).abs2())
}
/// Applies the 3-element reflector `(1, v2, v3)` with coefficient `t1` to the three columns of
/// `m`: for every row, `sum = m0 + v2*m1 + v3*m2; m0 -= sum*t1; m1 -= sum*t2; m2 -= sum*t3`.
/// Same operation order as the scalar loop it replaces, so results are bit-identical; the
/// zipped traversal drops the per-element bounds checks.
///
/// Columns with unit row stride of a native `f32`/`f64` take [`reflector3_cols_f64`] /
/// [`reflector3_cols_f32`], which run the same expression lane-wise in SIMD registers
/// (tensor4all/colmat-rs#285): separate multiplies and adds, no fused multiply-add and no
/// reordering, so every entry gets the same bits as from the scalar loop.
#[inline(always)]
fn apply_reflector3_to_cols<T: RealField>(
	m: MatMut<'_, T>,
	coeffs: (&T, &T, &T, &T, &T),
) {
	let (v2, v3, t1, t2, t3) = coeffs;
	if const { T::IS_NATIVE_F64 || T::IS_NATIVE_F32 } && m.row_stride() == 1 {
		let n = m.nrows();
		let cs = m.col_stride();
		let p = m.as_ptr_mut();
		// SAFETY: `m` has three columns of `n` entries with unit row stride (checked by the
		// zipped split below in debug builds), and they do not overlap since `m` is a `MatMut`.
		let (c0, c1, c2) = unsafe {
			debug_assert!(m.ncols() == 3);
			(
				core::slice::from_raw_parts_mut(p, n),
				core::slice::from_raw_parts_mut(p.offset(cs), n),
				core::slice::from_raw_parts_mut(p.offset(2 * cs), n),
			)
		};
		if const { T::IS_NATIVE_F64 } {
			// SAFETY: `T::IS_NATIVE_F64` guarantees `T` is `f64`.
			unsafe {
				reflector3_cols_f64(
					crate::hacks::coerce(c0),
					crate::hacks::coerce(c1),
					crate::hacks::coerce(c2),
					[
						crate::hacks::coerce(v2.copy()),
						crate::hacks::coerce(v3.copy()),
						crate::hacks::coerce(t1.copy()),
						crate::hacks::coerce(t2.copy()),
						crate::hacks::coerce(t3.copy()),
					],
				)
			};
		} else {
			// SAFETY: `T::IS_NATIVE_F32` guarantees `T` is `f32`.
			unsafe {
				reflector3_cols_f32(
					crate::hacks::coerce(c0),
					crate::hacks::coerce(c1),
					crate::hacks::coerce(c2),
					[
						crate::hacks::coerce(v2.copy()),
						crate::hacks::coerce(v3.copy()),
						crate::hacks::coerce(t1.copy()),
						crate::hacks::coerce(t2.copy()),
						crate::hacks::coerce(t3.copy()),
					],
				)
			};
		}
		return;
	}
	let (c0, rest) = m.split_at_col_mut(1);
	let (c1, c2) = rest.split_at_col_mut(1);
	z!(c0, c1, c2).for_each(|unzip!(x0, x1, x2)| {
		let sum = &(&*x0 + v2 * &*x1 + v3 * &*x2);
		*x0 -= sum * t1;
		*x1 -= sum * t2;
		*x2 -= sum * t3;
	});
}
/// Two-column variant of [`apply_reflector3_to_cols`].
#[inline(always)]
fn apply_reflector2_to_cols<T: RealField>(
	m: MatMut<'_, T>,
	coeffs: (&T, &T, &T),
) {
	let (v2, t1, t2) = coeffs;
	if const { T::IS_NATIVE_F64 || T::IS_NATIVE_F32 } && m.row_stride() == 1 {
		let n = m.nrows();
		let cs = m.col_stride();
		let p = m.as_ptr_mut();
		// SAFETY: as in `apply_reflector3_to_cols`, with two columns.
		let (c0, c1) = unsafe {
			debug_assert!(m.ncols() == 2);
			(
				core::slice::from_raw_parts_mut(p, n),
				core::slice::from_raw_parts_mut(p.offset(cs), n),
			)
		};
		if const { T::IS_NATIVE_F64 } {
			// SAFETY: `T::IS_NATIVE_F64` guarantees `T` is `f64`.
			unsafe {
				reflector2_cols_f64(
					crate::hacks::coerce(c0),
					crate::hacks::coerce(c1),
					[
						crate::hacks::coerce(v2.copy()),
						crate::hacks::coerce(t1.copy()),
						crate::hacks::coerce(t2.copy()),
					],
				)
			};
		} else {
			// SAFETY: `T::IS_NATIVE_F32` guarantees `T` is `f32`.
			unsafe {
				reflector2_cols_f32(
					crate::hacks::coerce(c0),
					crate::hacks::coerce(c1),
					[
						crate::hacks::coerce(v2.copy()),
						crate::hacks::coerce(t1.copy()),
						crate::hacks::coerce(t2.copy()),
					],
				)
			};
		}
		return;
	}
	let (c0, c1) = m.split_at_col_mut(1);
	z!(c0, c1).for_each(|unzip!(x0, x1)| {
		let sum = &(&*x0 + v2 * &*x1);
		*x0 -= sum * t1;
		*x1 -= sum * t2;
	});
}
/// The SIMD bodies of [`apply_reflector3_to_cols`] / [`apply_reflector2_to_cols`] for one
/// native type: `coeffs` is `[v2, v3, t1, t2, t3]` / `[v2, t1, t2]`, the slices have equal
/// lengths, and each lane (and the scalar tail) evaluates
/// `sum = (x0 + v2 * x1) + v3 * x2; x0 = x0 - sum * t1; ...` exactly as the scalar loop does.
macro_rules! lahqr_reflector_cols_simd {
	(
		$name3:ident,
		$name2:ident,
		$t:ty,
		$as_mut_simd:ident,
		$splat:ident,
		$add:ident,
		$sub:ident,
		$mul:ident $(,)?
	) => {
		fn $name3(
			c0: &mut [$t],
			c1: &mut [$t],
			c2: &mut [$t],
			coeffs: [$t; 5],
		) {
			struct Impl<'a> {
				c0: &'a mut [$t],
				c1: &'a mut [$t],
				c2: &'a mut [$t],
				coeffs: [$t; 5],
			}
			impl pulp::WithSimd for Impl<'_> {
				type Output = ();

				#[inline(always)]
				fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
					let Self { c0, c1, c2, coeffs } = self;
					let [v2, v3, t1, t2, t3] = coeffs;
					let n = c0.len();
					let (c1, c2) = (&mut c1[..n], &mut c2[..n]);
					let (h0, r0) = S::$as_mut_simd(c0);
					let (h1, r1) = S::$as_mut_simd(c1);
					let (h2, r2) = S::$as_mut_simd(c2);
					let (sv2, sv3) = (simd.$splat(v2), simd.$splat(v3));
					let (st1, st2, st3) =
						(simd.$splat(t1), simd.$splat(t2), simd.$splat(t3));
					for ((x0, x1), x2) in
						h0.iter_mut().zip(h1.iter_mut()).zip(h2.iter_mut())
					{
						let sum = simd.$add(
							simd.$add(*x0, simd.$mul(sv2, *x1)),
							simd.$mul(sv3, *x2),
						);
						*x0 = simd.$sub(*x0, simd.$mul(sum, st1));
						*x1 = simd.$sub(*x1, simd.$mul(sum, st2));
						*x2 = simd.$sub(*x2, simd.$mul(sum, st3));
					}
					for ((x0, x1), x2) in
						r0.iter_mut().zip(r1.iter_mut()).zip(r2.iter_mut())
					{
						let sum = *x0 + v2 * *x1 + v3 * *x2;
						*x0 -= sum * t1;
						*x1 -= sum * t2;
						*x2 -= sum * t3;
					}
				}
			}
			<$t as ComplexField>::Arch::default().dispatch(Impl {
				c0,
				c1,
				c2,
				coeffs,
			});
		}
		fn $name2(c0: &mut [$t], c1: &mut [$t], coeffs: [$t; 3]) {
			struct Impl<'a> {
				c0: &'a mut [$t],
				c1: &'a mut [$t],
				coeffs: [$t; 3],
			}
			impl pulp::WithSimd for Impl<'_> {
				type Output = ();

				#[inline(always)]
				fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
					let Self { c0, c1, coeffs } = self;
					let [v2, t1, t2] = coeffs;
					let n = c0.len();
					let c1 = &mut c1[..n];
					let (h0, r0) = S::$as_mut_simd(c0);
					let (h1, r1) = S::$as_mut_simd(c1);
					let sv2 = simd.$splat(v2);
					let (st1, st2) = (simd.$splat(t1), simd.$splat(t2));
					for (x0, x1) in h0.iter_mut().zip(h1.iter_mut()) {
						let sum = simd.$add(*x0, simd.$mul(sv2, *x1));
						*x0 = simd.$sub(*x0, simd.$mul(sum, st1));
						*x1 = simd.$sub(*x1, simd.$mul(sum, st2));
					}
					for (x0, x1) in r0.iter_mut().zip(r1.iter_mut()) {
						let sum = *x0 + v2 * *x1;
						*x0 -= sum * t1;
						*x1 -= sum * t2;
					}
				}
			}
			<$t as ComplexField>::Arch::default().dispatch(Impl {
				c0,
				c1,
				coeffs,
			});
		}
	};
}
lahqr_reflector_cols_simd!(
	reflector3_cols_f64,
	reflector2_cols_f64,
	f64,
	as_mut_simd_f64s,
	splat_f64s,
	add_f64s,
	sub_f64s,
	mul_f64s,
);
lahqr_reflector_cols_simd!(
	reflector3_cols_f32,
	reflector2_cols_f32,
	f32,
	as_mut_simd_f32s,
	splat_f32s,
	add_f32s,
	sub_f32s,
	mul_f32s,
);
pub fn lahqr<T: RealField>(
	want_t: bool,
	a: MatMut<'_, T>,
	z: Option<MatMut<'_, T>>,
	w_re: ColMut<'_, T>,
	w_im: ColMut<'_, T>,
	ilo: usize,
	ihi: usize,
) -> isize {
	let epsilon = eps::<T>();
	let zero_threshold = min_positive::<T>();
	assert!(a.nrows() == a.ncols());
	assert!(ilo <= ihi);
	let n = a.nrows();
	let nh = ihi - ilo;
	assert!(w_re.nrows() == n);
	assert!(w_im.nrows() == n);
	assert!(w_re.ncols() == 1);
	assert!(w_im.ncols() == 1);
	if let Some(z) = z.rb() {
		assert!(z.nrows() == n);
		assert!(z.ncols() == n);
	}
	let mut a = a;
	let mut z = z;
	let mut w_re = w_re;
	let mut w_im = w_im;
	let one = &one::<T>();
	let eps = &epsilon;
	let small_num = &(zero_threshold / eps);
	let non_convergence_limit = 10;
	let dat1 = &from_f64::<T>(0.75);
	let dat2 = &from_f64::<T>(-0.4375);
	if nh == 0 {
		return 0;
	}
	if nh == 1 {
		w_re[ilo] = a[(ilo, ilo)].copy();
		w_im[ilo] = zero();
	}
	let itmax = 30 * Ord::max(10, nh);
	let mut k_defl = 0usize;
	let mut istop = ihi;
	let mut istart = ilo;
	stack_mat!(v, 3, 1, T);
	let mut v = v.rb_mut().col_mut(0);
	for iter in 0..itmax + 1 {
		if iter == itmax {
			return istop as isize;
		}
		if istart + 1 >= istop {
			if istart + 1 == istop {
				w_re[istart] = a[(istart, istart)].copy();
				w_im[istart] = zero();
			}
			break;
		}
		let istart_m;
		let istop_m;
		if !want_t {
			istart_m = istart;
			istop_m = istop;
		} else {
			istart_m = 0;
			istop_m = n;
		}
		for i in (istart + 1..istop).rev() {
			if a[(i, i - 1)].abs() < *small_num {
				a[(i, i - 1)] = zero();
				istart = i;
				break;
			}
			let mut tst = a[(i - 1, i - 1)].abs() + a[(i, i)].abs();
			if tst == zero() {
				if i >= ilo + 2 {
					tst += a[(i - 1, i - 2)].abs();
				}
				if i + 1 < ihi {
					tst += a[(i + 1, i)].abs();
				}
			}
			if a[(i, i - 1)].abs() <= (eps * tst) {
				let ab = &a[(i, i - 1)].abs().fmax(a[(i - 1, i)].abs());
				let ba = &a[(i, i - 1)].abs().fmin(a[(i - 1, i)].abs());
				let aa = &a[(i, i)]
					.abs()
					.fmax((&a[(i, i)] - &a[(i - 1, i - 1)]).abs());
				let bb = &a[(i, i)]
					.abs()
					.fmin((&a[(i, i)] - &a[(i - 1, i - 1)]).abs());
				let s = &(aa + ab);
				if ba * (ab / s) <= (eps * (bb * (aa / s))).fmax(small_num) {
					a[(i, i - 1)] = zero();
					istart = i;
					break;
				}
			}
		}
		if istart + 2 >= istop {
			if istart + 1 == istop {
				k_defl = 0;
				w_re[istart] = a[(istart, istart)].copy();
				w_im[istart] = zero();
				istop = istart;
				istart = ilo;
				continue;
			}
			if istart + 2 == istop {
				let (
					(a00, a01, a10, a11),
					(s1_re, s1_im),
					(s2_re, s2_im),
					(cs, sn),
				) = lahqr_schur22(
					a[(istart, istart)].copy(),
					a[(istart, istart + 1)].copy(),
					a[(istart + 1, istart)].copy(),
					a[(istart + 1, istart + 1)].copy(),
				);
				let rot = JacobiRotation { c: cs, s: sn };
				a[(istart, istart)] = a00;
				a[(istart, istart + 1)] = a01;
				a[(istart + 1, istart)] = a10;
				a[(istart + 1, istart + 1)] = a11;
				w_re[istart] = s1_re;
				w_im[istart] = s1_im;
				w_re[istart + 1] = s2_re;
				w_im[istart + 1] = s2_im;
				if want_t {
					if istart + 2 < istop_m {
						rot.apply_on_the_right_in_place(
							a.rb_mut()
								.transpose_mut()
								.get_mut(istart + 2..istop_m, ..)
								.two_cols_mut(istart, istart + 1),
						);
					}
					rot.apply_on_the_right_in_place(
						a.rb_mut()
							.get_mut(istart_m..istart, ..)
							.two_cols_mut(istart, istart + 1),
					);
				}
				if let Some(z) = z.rb_mut() {
					rot.apply_on_the_right_in_place(
						z.two_cols_mut(istart, istart + 1),
					);
				}
				k_defl = 0;
				istop = istart;
				istart = ilo;
				continue;
			}
		}
		let (a00, a01, a10, a11);
		k_defl += 1;
		if k_defl.is_multiple_of(non_convergence_limit) {
			let mut s = a[(istop - 1, istop - 2)].abs();
			if istop > ilo + 2 {
				s += a[(istop - 2, istop - 3)].abs();
			}
			a00 = dat1 * &s + &a[(istop - 1, istop - 1)];
			a01 = dat2 * &s;
			a10 = s;
			a11 = a00.copy();
		} else {
			a00 = a[(istop - 2, istop - 2)].copy();
			a10 = a[(istop - 1, istop - 2)].copy();
			a01 = a[(istop - 2, istop - 1)].copy();
			a11 = a[(istop - 1, istop - 1)].copy();
		}
		let (mut s1, mut s2) = lahqr_eig22(a00, a01, a10, a11);
		if s1.1 == zero() && s2.1 == zero() {
			if (&s1.0 - &a[(istop - 1, istop - 1)]).abs()
				<= (&s2.0 - &a[(istop - 1, istop - 1)]).abs()
			{
				s2 = ((s1.0).copy(), (s1.1).copy());
			} else {
				s1 = ((s2.0).copy(), (s2.1).copy());
			}
		}
		let mut istart2 = istart;
		if istart + 3 < istop {
			for i in (istart + 1..istop - 2).rev() {
				let h = a.rb().submatrix(i, i, 3, 3);
				lahqr_shiftcolumn(
					h,
					v.rb_mut(),
					((s1.0).copy(), (s1.1).copy()),
					((s2.0).copy(), (s2.1).copy()),
				);
				let mut head = v[0].copy();
				let mut ess = [v[1].copy(), v[2].copy()];
				let tau = &make_householder_small(&mut head, &mut ess).recip();
				let v0 = tau;
				let [v1, v2] = &ess;
				let refsum = &(v0 * &a[(i, i - 1)] + v1 * &a[(i + 1, i - 1)]);
				if (&a[(i + 1, i - 1)] - refsum * v1).abs()
					+ (refsum * v2).abs()
					<= eps
						* ((a[(i, i - 1)].abs() + a[(i, i + 1)].abs())
							+ a[(i + 1, i + 2)].abs())
				{
					istart2 = i;
					break;
				}
			}
		}
		for i in istart2..istop - 1 {
			let nr = Ord::min(3, istop - i);
			// `(1, v2, v3)` and LAPACK's `t1`; `v3` is unused when `nr == 2`.
			let (t1, v2, v3);
			if i == istart2 {
				let h = a.rb().submatrix(i, i, nr, nr);
				lahqr_shiftcolumn(
					h,
					v.rb_mut().subrows_mut(0, nr),
					((s1.0).copy(), (s1.1).copy()),
					((s2.0).copy(), (s2.1).copy()),
				);
				let mut beta = v[0].copy();
				if nr == 3 {
					let mut ess = [v[1].copy(), v[2].copy()];
					t1 = make_householder_small(&mut beta, &mut ess).recip();
					[v2, v3] = ess;
				} else {
					let mut ess = [v[1].copy()];
					t1 = make_householder_small(&mut beta, &mut ess).recip();
					[v2] = ess;
					v3 = zero();
				}
				if i > istart {
					a[(i, i - 1)] *= one - &t1;
				}
			} else {
				let mut beta = a[(i, i - 1)].copy();
				if nr == 3 {
					let mut ess =
						[a[(i + 1, i - 1)].copy(), a[(i + 2, i - 1)].copy()];
					t1 = make_householder_small(&mut beta, &mut ess).recip();
					[v2, v3] = ess;
					a[(i + 2, i - 1)] = zero();
				} else {
					let mut ess = [a[(i + 1, i - 1)].copy()];
					t1 = make_householder_small(&mut beta, &mut ess).recip();
					[v2] = ess;
					v3 = zero();
				}
				a[(i, i - 1)] = beta;
				a[(i + 1, i - 1)] = zero();
			}
			let (t1, v2, v3) = (&t1, &v2, &v3);
			let t2 = &(t1 * v2);
			if nr == 3 {
				let t3 = &(t1 * v3);
				let c = (v2, v3, t1, t2, t3);
				apply_reflector3_to_cols(
					a.rb_mut().get_mut(i..i + 3, i..istop_m).transpose_mut(),
					c,
				);
				apply_reflector3_to_cols(
					a.rb_mut()
						.get_mut(istart_m..Ord::min(i + 4, istop), i..i + 3),
					c,
				);
				if let Some(z) = z.rb_mut() {
					apply_reflector3_to_cols(z.get_mut(.., i..i + 3), c);
				}
			} else {
				let c = (v2, t1, t2);
				apply_reflector2_to_cols(
					a.rb_mut().get_mut(i..i + 2, i..istop_m).transpose_mut(),
					c,
				);
				apply_reflector2_to_cols(
					a.rb_mut()
						.get_mut(istart_m..Ord::min(i + 3, istop), i..i + 2),
					c,
				);
				if let Some(z) = z.rb_mut() {
					apply_reflector2_to_cols(z.get_mut(.., i..i + 2), c);
				}
			}
		}
	}
	0
}
#[cfg(test)]
mod tests {
	use super::{lahqr, multishift_qr};
	use crate::assert;
	use crate::linalg::evd::schur::multishift_qr_scratch;
	use crate::prelude::*;
	use crate::utils::approx::*;
	use dyn_stack::{MemBuffer, MemStack};
	#[test]
	fn test_5() {
		let h = [
			[-0.417, -0.056, -2.136, 1.64, -1.793],
			[-0.842, 0.503, -1.245, -1.058, -0.909],
			[0., 2.292, 0.042, -1.118, 0.539],
			[0., 0., 1.175, -0.748, 0.009],
			[0., 0., 0., -0.989, -0.339],
		];
		let h = MatRef::from_row_major_array(&h);
		let mut q = [
			[1.0, 0.0, 0.0, 0.0, 0.0],
			[0.0, 1.0, 0.0, 0.0, 0.0],
			[0.0, 0.0, 1.0, 0.0, 0.0],
			[0.0, 0.0, 0.0, 1.0, 0.0],
			[0.0, 0.0, 0.0, 0.0, 1.0],
		];
		let mut q = MatMut::from_row_major_array_mut(&mut q);
		let mut w_re = Col::zeros(5);
		let mut w_im = Col::zeros(5);
		let mut t = h.cloned();
		lahqr(
			true,
			t.as_mut(),
			Some(q.as_mut()),
			w_re.as_mut(),
			w_im.as_mut(),
			0,
			5,
		);
		let h_reconstructed = &q * &t * q.transpose();
		let approx_eq = CwiseMat(ApproxEq::<f64>::eps());
		assert!(h ~ h_reconstructed);
	}
	#[test]
	fn test_5_2() {
		let h = [
			[0.10, 0.97, 0.19, 0.21, 0.84],
			[0.19, 0.21, 0.05, 0.83, 0.15],
			[0.00, 0.13, 0.05, 0.20, 0.14],
			[0.00, 0.00, 0.45, 0.44, 0.67],
			[0.00, 0.00, 0.00, 0.78, 0.27],
		];
		let h = MatRef::from_row_major_array(&h);
		let mut q = [
			[1.0, 0.0, 0.0, 0.0, 0.0],
			[0.0, 1.0, 0.0, 0.0, 0.0],
			[0.0, 0.0, 1.0, 0.0, 0.0],
			[0.0, 0.0, 0.0, 1.0, 0.0],
			[0.0, 0.0, 0.0, 0.0, 1.0],
		];
		let mut q = MatMut::from_row_major_array_mut(&mut q);
		let mut w_re = Col::zeros(5);
		let mut w_im = Col::zeros(5);
		let mut t = h.cloned();
		lahqr(
			true,
			t.as_mut(),
			Some(q.as_mut()),
			w_re.as_mut(),
			w_im.as_mut(),
			0,
			5,
		);
		let h_reconstructed = &q * &t * q.transpose();
		let approx_eq = CwiseMat(ApproxEq::<f64>::eps());
		assert!(h ~ h_reconstructed);
	}
	#[test]
	fn test_n() {
		use rand::prelude::*;
		let rng = &mut StdRng::seed_from_u64(0);
		for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 32, 128, 256] {
			let mut h = Mat::zeros(n, n);
			for j in 0..n {
				for i in 0..n {
					if i <= j + 1 {
						h[(i, j)] = rng.random::<f64>();
					}
				}
			}
			if n <= 128 {
				let mut q = Mat::zeros(n, n);
				for i in 0..n {
					q[(i, i)] = 1.0;
				}
				let mut w_re = Col::zeros(n);
				let mut w_im = Col::zeros(n);
				let mut t = h.as_ref().cloned();
				lahqr(
					true,
					t.as_mut(),
					Some(q.as_mut()),
					w_re.as_mut(),
					w_im.as_mut(),
					0,
					n,
				);
				let h_reconstructed = &q * &t * q.transpose();
				let approx_eq = CwiseMat(ApproxEq::<f64>::eps());
				assert!(h ~ h_reconstructed);
			}
			{
				let mut q = Mat::zeros(n, n);
				for i in 0..n {
					q[(i, i)] = 1.0;
				}
				let mut w_re = Col::zeros(n);
				let mut w_im = Col::zeros(n);
				let mut t = h.as_ref().cloned();
				multishift_qr(
					true,
					t.as_mut(),
					Some(q.as_mut()),
					w_re.as_mut(),
					w_im.as_mut(),
					0,
					n,
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						multishift_qr_scratch::<f64>(
							n,
							n,
							true,
							true,
							ParShape::Seq,
							auto!(f64),
						),
					)),
					auto!(f64),
				);
				for j in 0..n {
					for i in 0..n {
						if i > j + 1 {
							t[(i, j)] = 0.0;
						}
					}
				}
				let h_reconstructed = &q * &t * q.transpose();
				let approx_eq = CwiseMat(ApproxEq::<f64>::eps());
				assert!(h ~ h_reconstructed);
			}
		}
	}
	/// The three reflector applications of the sweep (rows, columns, `Z`), for the window
	/// bounds of both `want_t` modes: the Schur factors must reproduce `H`, `Z` must be
	/// orthogonal, and the values-only run (`istart_m = istart`) must give the very same
	/// eigenvalues as the full run (`istart_m = 0`), bit for bit, since both do the same
	/// arithmetic on the active window.
	#[test]
	fn lahqr_sweep_updates_and_values_only_mode() {
		use rand::prelude::*;
		let rng = &mut StdRng::seed_from_u64(285);
		for n in [3, 4, 7, 16, 33, 64, 75] {
			let h = Mat::from_fn(n, n, |i, j| {
				if i <= j + 1 {
					rng.random::<f64>() - 0.5
				} else {
					0.0
				}
			});
			let mut q = Mat::<f64>::identity(n, n);
			let mut t = h.clone();
			let mut re = Col::<f64>::zeros(n);
			let mut im = Col::<f64>::zeros(n);
			assert!(
				lahqr(
					true,
					t.as_mut(),
					Some(q.as_mut()),
					re.as_mut(),
					im.as_mut(),
					0,
					n
				) == 0
			);
			let approx_eq = CwiseMat(ApproxEq::<f64>::eps());
			let h_reconstructed = &q * &t * q.transpose();
			assert!(h ~ h_reconstructed);
			let qtq = q.transpose() * &q;
			assert!(qtq ~ Mat::<f64>::identity(n, n));
			let mut v = h.clone();
			let mut re_v = Col::<f64>::zeros(n);
			let mut im_v = Col::<f64>::zeros(n);
			assert!(
				lahqr(
					false,
					v.as_mut(),
					None,
					re_v.as_mut(),
					im_v.as_mut(),
					0,
					n
				) == 0
			);
			for k in 0..n {
				assert!(re_v[k].to_bits() == re[k].to_bits());
				assert!(im_v[k].to_bits() == im[k].to_bits());
			}
		}
	}
	/// tensor4all/colmat-rs#390: `lahqr`'s register-held 2/3-entry reflector generator returns
	/// the generic generator's `beta`, essential part and `tau` bit for bit, across the
	/// magnitudes where `norm_l2` and the generator switch to their rescaled paths, with signed
	/// zeros, subnormals, infinities and NaN.
	#[test]
	fn small_reflector_is_bit_identical_to_the_generic_generator() {
		use super::*;
		use crate::assert;
		use rand::prelude::*;

		fn same<T: RealField>(a: &T, b: &T) -> bool {
			(a.is_nan() && b.is_nan()) || (a == b && (a.recip() == b.recip()))
		}
		fn check<T: RealField + Copy, const N: usize>(head: T, tail: [T; N]) {
			let mut col = Col::<T>::from_fn(N, |k| tail[k]);
			let mut h_ref = head;
			let HouseholderInfo { tau, .. } =
				make_householder_in_place(&mut h_ref, col.as_mut());
			let mut h_new = head;
			let mut t_new = tail;
			let tau_new = make_householder_small(&mut h_new, &mut t_new);
			assert!(same(&tau, &tau_new));
			assert!(same(&h_ref, &h_new));
			for k in 0..N {
				assert!(same(&col[k], &t_new[k]));
			}
		}
		fn run<T: RealField + Copy>(
			from: impl Fn(f64) -> T,
			exponents: core::ops::RangeInclusive<i32>,
		) {
			let rng = &mut StdRng::seed_from_u64(390);
			let mut values = vec![
				0.0,
				-0.0,
				1.0,
				-1.0,
				f64::INFINITY,
				f64::NEG_INFINITY,
				f64::NAN,
				f64::MIN_POSITIVE,
				f64::from_bits(1),
				f64::MAX,
			];
			for e in exponents.clone().step_by(7) {
				values.push(2.0f64.powi(e));
				values.push(-1.5 * 2.0f64.powi(e));
			}
			for &a in &values {
				for &b in &values {
					check(from(a), [from(b)]);
					for &c in &values {
						check(from(a), [from(b), from(c)]);
					}
				}
			}
			for _ in 0..20_000 {
				let mut x = || {
					let e = rng.random_range(exponents.clone());
					from((rng.random::<f64>() - 0.5) * 2.0f64.powi(e))
				};
				check(x(), [x()]);
				check(x(), [x(), x()]);
			}
		}
		run::<f64>(|x| x, -1100..=1030);
		run::<f32>(|x| x as f32, -160..=135);
	}
	/// The SIMD path of `apply_reflector{3,2}_to_cols` (unit row stride, native `f32`/`f64`,
	/// tensor4all/colmat-rs#285) gives the scalar loop's bits on every entry, for column
	/// lengths around each SIMD width (so both the vector body and the scalar tail run) and on
	/// values with signed zeros, a subnormal, infinities and a NaN; a row-major view takes the
	/// scalar path and must agree too.
	#[test]
	fn simd_reflector_apply_is_bit_identical_to_the_scalar_loop() {
		use super::*;
		use crate::assert;

		fn same<T: RealField>(a: &T, b: &T) -> bool {
			(a.is_nan() && b.is_nan()) || (a == b && (a.recip() == b.recip()))
		}
		fn check<T: RealField + Copy>(from: impl Fn(f64) -> T) {
			let special = [
				0.0,
				-0.0,
				1.0e-310,
				f64::INFINITY,
				f64::NEG_INFINITY,
				f64::NAN,
			];
			let coeffs = [
				[0.3, -0.7, 1.25, 0.375, -0.875],
				[-1.0e-3, 2.5e2, 1.9, -1.9e-3, 4.75e2],
			];
			for len in 0..=19usize {
				for (case, c) in coeffs.iter().enumerate() {
					let x = |i: usize, j: usize| -> f64 {
						let k = (i * 3 + j) as u64
							+ 17 * len as u64 + 101 * case as u64;
						if case == 1 && (i + j).is_multiple_of(5) {
							special[(i + 2 * j) % special.len()]
						} else {
							((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11)
								as f64 / (1u64 << 53) as f64
								- 0.5) * 4.0
						}
					};
					let [v2, v3, t1, t2, t3] = c.map(&from);
					// reference: the scalar loop, entry by entry
					let mut r = Mat::<T>::from_fn(len, 3, |i, j| from(x(i, j)));
					for i in 0..len {
						let sum = r[(i, 0)] + v2 * r[(i, 1)] + v3 * r[(i, 2)];
						r[(i, 0)] -= sum * t1;
						r[(i, 1)] -= sum * t2;
						r[(i, 2)] -= sum * t3;
					}
					let mut m = Mat::<T>::from_fn(len, 3, |i, j| from(x(i, j)));
					apply_reflector3_to_cols(
						m.as_mut(),
						(&v2, &v3, &t1, &t2, &t3),
					);
					// the same columns through a row-major (scalar) view
					let mut mt =
						Mat::<T>::from_fn(3, len, |j, i| from(x(i, j)));
					apply_reflector3_to_cols(
						mt.as_mut().transpose_mut(),
						(&v2, &v3, &t1, &t2, &t3),
					);
					for i in 0..len {
						for j in 0..3 {
							assert!(same(&m[(i, j)], &r[(i, j)]));
							assert!(same(&mt[(j, i)], &r[(i, j)]));
						}
					}

					let mut r = Mat::<T>::from_fn(len, 2, |i, j| from(x(i, j)));
					for i in 0..len {
						let sum = r[(i, 0)] + v2 * r[(i, 1)];
						r[(i, 0)] -= sum * t1;
						r[(i, 1)] -= sum * t2;
					}
					let mut m = Mat::<T>::from_fn(len, 2, |i, j| from(x(i, j)));
					apply_reflector2_to_cols(m.as_mut(), (&v2, &t1, &t2));
					let mut mt =
						Mat::<T>::from_fn(2, len, |j, i| from(x(i, j)));
					apply_reflector2_to_cols(
						mt.as_mut().transpose_mut(),
						(&v2, &t1, &t2),
					);
					for i in 0..len {
						for j in 0..2 {
							assert!(same(&m[(i, j)], &r[(i, j)]));
							assert!(same(&mt[(j, i)], &r[(i, j)]));
						}
					}
				}
			}
		}
		check::<f64>(|x| x);
		check::<f32>(|x| x as f32);
	}
	mod lapack_ports {
		use super::super::*;
		use crate::{Mat, assert};

		fn rel<T: RealField>(a: &T, b: &T) -> T {
			(a - b).abs() / b.abs()
		}
		#[test]
		fn lapy2_avoids_overflow_and_underflow() {
			// faer's generic `hypot` returned `inf` for the first input until
			// tensor4all/faer#274.
			assert!(rel(&lapy2(&1e308f64, &1e297), &1e308) <= 1e-15);
			assert!(rel(&lapy2(&-3e-320f64, &4e-320), &5e-320) <= 1e-3);
			assert!(rel(&lapy2(&3e38f32, &-4e37), &3.026549e38) <= 1e-6);
			assert!(rel(&lapy2(&3e-44f32, &4e-44), &5e-44) <= 0.2);
			assert_eq!(lapy2(&0.0f64, &-2.0), 2.0);
			assert!(lapy2(&f64::MAX, &f64::MAX).is_infinite());
			assert!(lapy2(&f64::NAN, &1.0).is_nan());
			assert!(lapy2(&1.0f32, &f32::NAN).is_nan());
		}
		/// The `dlanv2` branch of `lahqr_schur22` for real eigenvalues with an
		/// off-diagonal near overflow: `sqrt(c^2 + z^2)` and faer's `hypot`
		/// (until tensor4all/faer#274) overflowed and made `cs = sn = 0`.
		/// `lahqr_schur22` returns a standardized block (`c == 0`, or equal
		/// diagonal entries and off-diagonal entries of opposite signs) that
		/// is the rotation of its input. `[[0, -1], [1, 2]]`, a double
		/// eigenvalue 1, came back as `[[1, 0], [2, 1]]` before `dlanv2`'s
		/// `B = 0` case was added; LAPACK's `dget34` 2x2 swaps reach it.
		#[test]
		fn lahqr_schur22_standardizes_a_lower_triangular_result() {
			let vals = [
				0.0f64, 1.0, -1.0, 2.0, 0.5, 1e-8, -1e-8, 1e-16, -1e-16, 3.0,
				1e-300, -1e-300, 1e150,
			];
			let mut checked = 0;
			for &a in &vals {
				for &b in &vals {
					for &c in &vals {
						for &d in &vals {
							let ((a2, b2, c2, d2), _, _, (cs, sn)) =
								lahqr_schur22(a, b, c, d);
							assert!(
								c2 == 0.0
									|| (a2 == d2
										&& b2 != 0.0 && (b2 > 0.0)
										!= (c2 > 0.0)),
								"({a:e}, {b:e}, {c:e}, {d:e}) -> \
								 ({a2:e}, {b2:e}, {c2:e}, {d2:e})"
							);
							// [a b; c d] = [cs -sn; sn cs] [a2 b2; c2 d2] [cs sn; -sn cs]
							let r = [[cs, -sn], [sn, cs]];
							let m = [[a2, b2], [c2, d2]];
							let input = [[a, b], [c, d]];
							let scale = f64::max(
								f64::max(f64::abs(a), f64::abs(b)),
								f64::max(f64::abs(c), f64::abs(d)),
							);
							for i in 0..2 {
								for j in 0..2 {
									let mut x = 0.0;
									for k in 0..2 {
										for l in 0..2 {
											x += r[i][k] * m[k][l] * r[j][l];
										}
									}
									assert!(
										f64::abs(x - input[i][j])
											<= 16.0 * f64::EPSILON * scale,
										"({a:e}, {b:e}, {c:e}, {d:e}): \
										 entry ({i}, {j}) {x:e}"
									);
								}
							}
							checked += 1;
						}
					}
				}
			}
			assert_eq!(checked, 13 * 13 * 13 * 13);
			let ((a2, b2, c2, d2), _, _, _) =
				lahqr_schur22(0.0, -1.0, 1.0, 2.0);
			assert_eq!((c2, a2 == d2), (0.0, true));
			assert!(f64::abs(b2 + 2.0) <= 4.0 * f64::EPSILON);
		}
		#[test]
		fn lahqr_schur22_scaled_norm() {
			fn check<T: RealField>(a: f64, b: f64, c: f64, d: f64) {
				let f = |x: f64| from_f64::<T>(x);
				let ((a2, _, c2, d2), _, _, (cs, sn)) =
					lahqr_schur22(f(a), f(b), f(c), f(d));
				assert!(cs.is_finite() && sn.is_finite());
				assert!(
					(&cs * &cs + &sn * &sn - one::<T>()).abs()
						<= from_f64::<T>(8.0) * eps::<T>()
				);
				assert!(c2 == zero::<T>());
				// The trace is preserved; the eigenvalues are about
				// `±sqrt(b c)`.
				let scale = f(b.abs().max(c.abs()));
				assert!(
					((&a2 + &d2) / &scale - f(a + d) / &scale).abs()
						<= from_f64::<T>(64.0) * eps::<T>()
				);
				let root = f(b.abs().sqrt() * c.abs().sqrt());
				assert!(rel(&a2.abs(), &root) <= from_f64::<T>(1e-3));
			}
			check::<f64>(1e300, 1e300, 1e308, 0.0);
			check::<f32>(1e30, 1e30, 3e38, 0.0);
		}
		#[test]
		fn lasy2_solves_the_1x2_and_2x1_sylvester_equations() {
			let d = MatRef::from_row_major_array(&[
				[0.7, 2.0, 0.3],
				[0.0, 1.0, -0.5],
				[0.0, 0.8, 1.0],
			]);
			// n1 = 1: d00 x - x d[1..3, 1..3] = scale d[0, 1..3].
			let (scale, x0, x1) = lasy2_12_21(1, d);
			assert!(scale > 0.0 && scale <= 1.0);
			let r0 = 0.7 * x0 - (x0 * 1.0 + x1 * 0.8) - scale * 2.0;
			let r1 = 0.7 * x1 - (x0 * -0.5 + x1 * 1.0) - scale * 0.3;
			assert!(r0.abs() <= 1e-14 && r1.abs() <= 1e-14);
			let d = MatRef::from_row_major_array(&[
				[1.0, 2.0, 0.3],
				[-0.5, 1.0, -0.7],
				[0.0, 0.0, 4.0],
			]);
			// n1 = 2: d[0..2, 0..2] x - x d22 = scale d[0..2, 2].
			let (scale, x0, x1) = lasy2_12_21(2, d);
			let r0 = (1.0 * x0 + 2.0 * x1) - x0 * 4.0 - scale * 0.3;
			let r1 = (-0.5 * x0 + 1.0 * x1) - x1 * 4.0 - scale * -0.7;
			assert!(r0.abs() <= 1e-14 && r1.abs() <= 1e-14);
		}
		#[test]
		fn larfg3_and_larfx3_annihilate_and_rescale() {
			let (v1, v2, tau) = larfg3(3.0f64, 4.0, -12.0);
			let v = [1.0, v1, v2];
			let t = [tau * v[0], tau * v[1], tau * v[2]];
			let y = larfx3_vec([&3.0, &4.0, &-12.0], &v, &t);
			assert!((y[0].abs() - 13.0).abs() <= 1e-14);
			assert!(y[1].abs() <= 1e-14 && y[2].abs() <= 1e-14);
			// A column whose direct update overflows before cancellation is
			// recomputed scaled by 1/8; compare with the reflection of the
			// column scaled by 2^-10 (exact in both directions).
			// Here `v^T c = 2e308` overflows; the reflected column is about
			// `(-1.46e308, 0.38e308, 0.85e308)`.
			let c = [1e308, 1e308, -1e308];
			let y = larfx3_vec([&c[0], &c[1], &c[2]], &v, &t);
			let s = 2f64.powi(-10);
			let ys =
				larfx3_vec([&(c[0] * s), &(c[1] * s), &(c[2] * s)], &v, &t);
			for i in 0..3 {
				assert!(y[i].is_finite());
				assert!((y[i] * s - ys[i]).abs() <= 1e-15 * 1e308 * s);
			}
			// The same reflection of a column scaled into the normal range
			// takes the direct path, bit for bit.
			let c = [0.5, -0.25, 2.0];
			let sum = v[0] * c[0] + v[1] * c[1] + v[2] * c[2];
			let y = larfx3_vec([&c[0], &c[1], &c[2]], &v, &t);
			for i in 0..3 {
				assert_eq!(y[i], c[i] - sum * t[i]);
			}
			// In f32 as well.
			let (v1, v2, tau) = larfg3(3.0f32, 4.0, -12.0);
			let v = [1.0f32, v1, v2];
			let t = [tau * v[0], tau * v[1], tau * v[2]];
			let y = larfx3_vec([&2e38f32, &2e38, &-2e38], &v, &t);
			assert!(y.iter().all(|x| x.is_finite()));
			assert!((y[0] / -2.923077e38 - 1.0).abs() <= 1e-5);
		}
		#[test]
		fn laexc_thresh_is_dlaexc_threshold() {
			let d = MatRef::from_row_major_array(&[[2.0f64, -4.0], [0.5, 1.0]]);
			assert_eq!(laexc_thresh(d), 10.0 * f64::EPSILON * 4.0);
			let d = MatRef::from_row_major_array(&[[0.0f64, 0.0], [0.0, 0.0]]);
			assert_eq!(laexc_thresh(d), f64::MIN_POSITIVE / f64::EPSILON);
		}
		fn swap_is_similarity<T: RealField>(
			rows: [[f64; 3]; 3],
			kernel: fn(MatMut<T>, Option<MatMut<T>>, usize) -> isize,
		) {
			let original =
				Mat::<T>::from_fn(3, 3, |i, j| from_f64::<T>(rows[i][j]));
			let mut a = original.clone();
			let mut q = Mat::<T>::identity(3, 3);
			assert!(kernel(a.as_mut(), Some(q.as_mut()), 0) == 0);
			let err = (&q * &a * q.transpose() - &original).norm_l2();
			assert!(
				err <= from_f64::<T>(32.0) * eps::<T>() * original.norm_l2()
			);
			let orth =
				(q.transpose() * &q - Mat::<T>::identity(3, 3)).norm_l2();
			assert!(orth <= from_f64::<T>(32.0) * eps::<T>());
		}
		#[test]
		fn laexc_12_and_21_swap_with_a_similarity() {
			let pair_first =
				[[1.0, 2.0, 0.3], [-0.5, 1.0, -0.7], [0.0, 0.0, 4.0]];
			let single_first =
				[[4.0, 0.3, -0.7], [0.0, 1.0, 2.0], [0.0, -0.5, 1.0]];
			swap_is_similarity::<f64>(pair_first, laexc_21::<f64>);
			swap_is_similarity::<f32>(pair_first, laexc_21::<f32>);
			swap_is_similarity::<f64>(single_first, laexc_12::<f64>);
			swap_is_similarity::<f32>(single_first, laexc_12::<f32>);
		}
		/// Unlike LAPACK, a NaN in the acceptance test rejects the swap and
		/// leaves `a` and `q` untouched.
		#[test]
		fn laexc_rejects_nan_without_touching_inputs() {
			for (rows, kernel) in [
				(
					[[1.0, 2.0, 0.3], [-0.5, 1.0, f64::NAN], [0.0, 0.0, 4.0]],
					laexc_21::<f64>
						as fn(MatMut<f64>, Option<MatMut<f64>>, usize) -> isize,
				),
				(
					[[4.0, f64::NAN, -0.7], [0.0, 1.0, 2.0], [0.0, -0.5, 1.0]],
					laexc_12::<f64>,
				),
			] {
				let original = Mat::<f64>::from_fn(3, 3, |i, j| rows[i][j]);
				let mut a = original.clone();
				let mut q = Mat::<f64>::identity(3, 3);
				assert!(kernel(a.as_mut(), Some(q.as_mut()), 0) == 1);
				for j in 0..3 {
					for i in 0..3 {
						assert!(
							a[(i, j)].to_bits() == original[(i, j)].to_bits()
						);
					}
				}
				assert!(q == Mat::<f64>::identity(3, 3));
			}
		}
	}
	/// tensor4all/faer#144: the deflation-window sort must finish when a swap
	/// is rejected. `J_n + 1e-6 G` (Jordan block with eigenvalue 1), divided by
	/// its largest entry and scaled by `2^-100`, made the sort compare the same
	/// pair forever in `f32` at n = 128 and 257. Each run is bounded by a
	/// timeout and checked for a similarity: at `2^-100` the input is below
	/// LAPACK's negligibility level `smlnum = safmin * n / eps`, so the residual
	/// is held to that absolute level; the same matrix at `2^-80` is held to
	/// the usual relative bound.
	#[test]
	fn aed_sort_terminates_when_a_swap_fails() {
		use crate::linalg::evd::hessenberg::{
			hessenberg_in_place, hessenberg_in_place_scratch,
		};
		use crate::linalg::evd::{
			hessenberg_schur_real, hessenberg_schur_scratch,
		};
		use rand::prelude::*;
		use rand_distr::StandardNormal;
		use std::sync::mpsc;
		use std::time::Duration;

		/// Returns `max |h - q t q^T|`, `max |h|` and `max |q^T q - I|`.
		fn run(n: usize, exponent: i32) -> (f32, f32, f32) {
			let rng = &mut StdRng::seed_from_u64(112);
			let mut a = Mat::<f32>::from_fn(n, n, |i, j| {
				let g: f32 = rng.sample(StandardNormal);
				let jordan = if i == j || i + 1 == j { 1.0 } else { 0.0 };
				jordan + 1e-6 * g
			});
			let scale = 2.0f32.powi(exponent) / a.norm_max();
			a *= Scale(scale);
			let mut householder = Mat::<f32>::zeros(1, n - 1);
			hessenberg_in_place(
				a.as_mut(),
				householder.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					hessenberg_in_place_scratch::<f32>(
						n,
						1,
						ParShape::Seq,
						Default::default(),
					),
				)),
				Default::default(),
			);
			let h = Mat::<f32>::from_fn(n, n, |i, j| {
				if i > j + 1 { 0.0 } else { a[(i, j)] }
			});
			let mut t = h.clone();
			let mut q = Mat::<f32>::identity(n, n);
			let mut wr = Col::<f32>::zeros(n);
			let mut wi = Col::<f32>::zeros(n);
			hessenberg_schur_real(
				t.as_mut(),
				Some(q.as_mut()),
				wr.as_mut(),
				wi.as_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(hessenberg_schur_scratch::<
					f32,
				>(
					n,
					true,
					ParShape::Seq,
					Default::default(),
				))),
				Default::default(),
			)
			.unwrap();
			assert!(t.is_all_finite() && q.is_all_finite());
			let residual = (&h - &q * &t * q.transpose()).norm_max();
			let orthogonality =
				(q.transpose() * &q - Mat::<f32>::identity(n, n)).norm_max();
			(residual, h.norm_max(), orthogonality)
		}

		for n in [128, 257] {
			let n_eps = n as f32 * f32::EPSILON;
			let smlnum = f32::MIN_POSITIVE * (n as f32 / f32::EPSILON);
			for exponent in [-100, -80] {
				let (send, recv) = mpsc::channel();
				std::thread::spawn(move || {
					send.send(run(n, exponent)).unwrap()
				});
				let (residual, norm, orthogonality) = recv
					.recv_timeout(Duration::from_secs(120))
					.unwrap_or_else(|_| {
						panic!(
							"n = {n}, 2^{exponent}: real Schur did not finish"
						)
					});
				let bound = if exponent == -100 {
					smlnum
				} else {
					10.0 * n_eps * norm
				};
				assert!(
					residual <= bound,
					"n = {n}, 2^{exponent}: residual {residual}, bound {bound}"
				);
				assert!(
					orthogonality <= 10.0 * n_eps,
					"n = {n}, 2^{exponent}: orthogonality {orthogonality}"
				);
			}
		}
	}
}

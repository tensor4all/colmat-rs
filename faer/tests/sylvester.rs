//! Public contract and physical properties of the Sylvester and continuous
//! Lyapunov solvers (`linalg::evd::{sylvester, continuous_lyapunov}`,
//! colmat-rs#325): the residual at the shared sizes, a Kronecker cross-check,
//! normal coefficients with known eigenvectors, linearity, adjoint duality,
//! similarity invariance, the Lyapunov solution against the Sylvester one,
//! Hermitian-ness, controllability Gramians with closed forms, Hankel singular
//! values, the error contract (near-common eigenvalues, `scale < 1`,
//! unrepresentable solutions, non-finite input), empty and tiny problems,
//! views, reused outputs, `Par::Seq` against teams, exact scratch and the
//! dispatch boundaries of `Auto`.
//!
//! Red-test stage: every test reaches a `todo!()` stub and panics. The checks
//! gate on the **residual**, which Bartels-Stewart keeps small, and not on the
//! backward error, which it does not (Higham, Accuracy and Stability of
//! Numerical Algorithms, the chapter on the Sylvester equation). A forward
//! error is asserted only where the separation is known in closed form (P3,
//! P10) or through the condition number of the Kronecker operator (P2, P10).
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
	SylvesterError, SylvesterParams, TrsylMethod, TrsylParams,
	continuous_lyapunov, continuous_lyapunov_hermitian,
	continuous_lyapunov_hermitian_scratch, continuous_lyapunov_scratch,
	sylvester, sylvester_scratch,
};
use colmat::linalg::solvers::{DenseSolveCore, Solve};
use colmat::{Auto, Mat, MatMut, MatRef, Par, ParShape, Side, c32, c64};
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub};
mod common;
use common::*;

/// A scalar built from a real and an imaginary part (the imaginary part is
/// dropped for a real type), so that the complex cases are not real matrices in
/// disguise, with its precision.
trait Scalar:
	ComplexField
	+ Copy
	+ Add<Output = Self>
	+ Sub<Output = Self>
	+ Mul<Output = Self>
	+ Div<Output = Self>
	+ Neg<Output = Self>
	+ AddAssign
{
	const EPS: f64;
	const MAX: f64;
	const MIN_POSITIVE: f64;
	const REAL: bool;
	fn make(re: f64, im: f64) -> Self;
	fn parts(&self) -> (f64, f64);
}
macro_rules! real {
	($t:ty) => {
		impl Scalar for $t {
			const EPS: f64 = <$t>::EPSILON as f64;
			const MAX: f64 = <$t>::MAX as f64;
			const MIN_POSITIVE: f64 = <$t>::MIN_POSITIVE as f64;
			const REAL: bool = true;

			fn make(re: f64, _: f64) -> Self {
				re as $t
			}

			fn parts(&self) -> (f64, f64) {
				(*self as f64, 0.0)
			}
		}
	};
}
macro_rules! complex {
	($t:ty, $r:ty) => {
		impl Scalar for $t {
			const EPS: f64 = <$r>::EPSILON as f64;
			const MAX: f64 = <$r>::MAX as f64;
			const MIN_POSITIVE: f64 = <$r>::MIN_POSITIVE as f64;
			const REAL: bool = false;

			fn make(re: f64, im: f64) -> Self {
				<$t>::new(re as $r, im as $r)
			}

			fn parts(&self) -> (f64, f64) {
				(self.re as f64, self.im as f64)
			}
		}
	};
}
real!(f32);
real!(f64);
complex!(c32, f32);
complex!(c64, f64);

/// `f::<f32>(..); f::<f64>(..); f::<c32>(..); f::<c64>(..)`
macro_rules! each {
	($f:ident($($arg:expr),*)) => {{
		$f::<f32>($($arg),*);
		$f::<f64>($($arg),*);
		$f::<c32>($($arg),*);
		$f::<c64>($($arg),*);
	}};
}

// ---- helpers
// ---------------------------------------------------------------------------------

/// `common::tolerance`, as an `f64`: `200 n eps`
fn tol<T: Scalar>(n: usize) -> f64 {
	200.0 * n.max(1) as f64 * T::EPS
}
fn modulus<T: Scalar>(x: T) -> f64 {
	let (re, im) = x.parts();
	re.hypot(im)
}
/// the Frobenius norm
fn fro<T: Scalar>(a: MatRef<'_, T>) -> f64 {
	let mut s = 0.0;
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			let x = modulus(a[(i, j)]);
			s += x * x;
		}
	}
	s.sqrt()
}
/// `||a - b||_F`
fn dfro<T: Scalar>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> f64 {
	assert_eq!(a.shape(), b.shape());
	let mut s = 0.0;
	for j in 0..a.ncols() {
		for i in 0..a.nrows() {
			let x = modulus(a[(i, j)] - b[(i, j)]);
			s += x * x;
		}
	}
	s.sqrt()
}
fn finite<T: Scalar>(a: MatRef<'_, T>) -> bool {
	(0..a.ncols())
		.all(|j| (0..a.nrows()).all(|i| modulus(a[(i, j)]).is_finite()))
}
fn same_bits<T: Scalar>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> bool {
	a.shape() == b.shape()
		&& (0..a.ncols()).all(|j| {
			(0..a.nrows()).all(|i| {
				let (x, y) = (a[(i, j)].parts(), b[(i, j)].parts());
				x.0.to_bits() == y.0.to_bits() && x.1.to_bits() == y.1.to_bits()
			})
		})
}
fn zero_t<T: Scalar>() -> T {
	T::make(0.0, 0.0)
}
/// a dense `m x n` matrix with entries from the shared `sample` hash
fn rnd<T: Scalar>(m: usize, n: usize, seed: usize) -> Mat<T> {
	Mat::from_fn(m, n, |i, j| {
		T::make(sample(i + m * j, 2 * seed), sample(i + m * j, 2 * seed + 1))
	})
}
/// `sqrt(n)`-scaled shift that makes the spectrum of `rnd(n, _) + shift I` lie
/// in the open right half plane: the spectral radius of `rnd` is below its
/// 2-norm, about `0.82 sqrt(n)` for the complex entries
fn shift(n: usize) -> f64 {
	1.0 + 0.9 * (n as f64).sqrt()
}
/// separated from `-B`: `rnd + shift I`, so that all eigenvalue sums have real
/// part above 2
fn shifted<T: Scalar>(n: usize, seed: usize) -> Mat<T> {
	let r = rnd::<T>(n, n, seed);
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			r[(i, j)] + T::make(shift(n), 0.0)
		} else {
			r[(i, j)]
		}
	})
}
/// Hurwitz: `rnd - shift I`
fn hurwitz<T: Scalar>(n: usize, seed: usize) -> Mat<T> {
	let r = rnd::<T>(n, n, seed);
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			r[(i, j)] - T::make(shift(n), 0.0)
		} else {
			r[(i, j)]
		}
	})
}
fn mm<T: Scalar>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> Mat<T> {
	a * b
}
fn adj<T: Scalar>(a: MatRef<'_, T>) -> Mat<T> {
	a.adjoint().to_owned()
}
/// `alpha * a`
fn scl<T: Scalar>(alpha: T, a: MatRef<'_, T>) -> Mat<T> {
	Mat::from_fn(a.nrows(), a.ncols(), |i, j| alpha * a[(i, j)])
}
fn axpy<T: Scalar>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> Mat<T> {
	Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + b[(i, j)])
}
fn hermitian_part<T: Scalar>(a: MatRef<'_, T>) -> Mat<T> {
	let h = T::make(0.5, 0.0);
	Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
		h * (a[(i, j)] + conj(&a[(j, i)]))
	})
}
/// a Hermitian matrix from `rnd`
fn hermitian<T: Scalar>(n: usize, seed: usize) -> Mat<T> {
	hermitian_part(rnd::<T>(n, n, seed).as_ref())
}
/// the Householder reflector `I - 2 v v^H / v^H v`: unitary and Hermitian
fn householder<T: Scalar>(n: usize, seed: usize) -> Mat<T> {
	let v = rnd::<T>(n, 1, seed);
	let s: f64 = (0..n).map(|i| modulus(v[(i, 0)]).powi(2)).sum();
	Mat::from_fn(n, n, |i, j| {
		let d = if i == j { 1.0 } else { 0.0 };
		T::make(d, 0.0) - v[(i, 0)] * conj(&v[(j, 0)]) * T::make(2.0 / s, 0.0)
	})
}
/// `||A X + X B - C||_F`
fn residual<T: Scalar>(
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	x: MatRef<'_, T>,
	c: MatRef<'_, T>,
) -> f64 {
	let ax = mm(a, x);
	let xb = mm(x, b);
	let mut s = 0.0;
	for j in 0..c.ncols() {
		for i in 0..c.nrows() {
			let r = modulus(ax[(i, j)] + xb[(i, j)] - c[(i, j)]);
			s += r * r;
		}
	}
	s.sqrt()
}
/// P1's gate: `||A X + X B - C||_F <= tolerance(max(m, n)) (||A||_F + ||B||_F)
/// ||X||_F`
fn assert_residual<T: Scalar>(
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	x: MatRef<'_, T>,
	c: MatRef<'_, T>,
	tag: &str,
) {
	let n = a.nrows().max(b.nrows());
	let r = residual(a, b, x, c);
	let bound = tol::<T>(n) * (fro(a) + fro(b)) * fro(x);
	assert!(
		r.is_finite() && r <= bound,
		"{tag}: residual {r:e}, bound {bound:e}"
	);
}
/// `||a - b||_F <= tolerance(n) max(||a||_F, ||b||_F)`
fn assert_close<T: Scalar>(
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	n: usize,
	tag: &str,
) {
	let d = dfro(a, b);
	let bound = tol::<T>(n) * fro(a).max(fro(b));
	assert!(
		d.is_finite() && d <= bound,
		"{tag}: difference {d:e}, bound {bound:e}"
	);
}

fn auto_params<T: Scalar>() -> SylvesterParams {
	<SylvesterParams as Auto<T>>::auto()
}
/// `sylvester` into `x` at the exact scratch size
fn run_sylvester<T: Scalar>(
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	c: MatRef<'_, T>,
	x: MatMut<'_, T>,
	par: Par<'_>,
	params: SylvesterParams,
) -> Result<(), SylvesterError> {
	let (m, n) = c.shape();
	let params = params.into();
	let mut mem =
		MemBuffer::new(sylvester_scratch::<T>(m, n, par.shape(), params));
	sylvester(a, b, c, x, par, MemStack::new(&mut mem), params)
}
/// `continuous_lyapunov` into `x` at the exact scratch size
fn run_lyapunov<T: Scalar>(
	a: MatRef<'_, T>,
	q: MatRef<'_, T>,
	x: MatMut<'_, T>,
	par: Par<'_>,
	params: SylvesterParams,
) -> Result<(), SylvesterError> {
	let params = params.into();
	let mut mem = MemBuffer::new(continuous_lyapunov_scratch::<T>(
		a.nrows(),
		par.shape(),
		params,
	));
	continuous_lyapunov(a, q, x, par, MemStack::new(&mut mem), params)
}
/// `continuous_lyapunov_hermitian` into `x` at the exact scratch size
fn run_lyapunov_hermitian<T: Scalar>(
	a: MatRef<'_, T>,
	q: MatRef<'_, T>,
	x: MatMut<'_, T>,
	par: Par<'_>,
	params: SylvesterParams,
) -> Result<(), SylvesterError> {
	let params = params.into();
	let mut mem = MemBuffer::new(continuous_lyapunov_hermitian_scratch::<T>(
		a.nrows(),
		par.shape(),
		params,
	));
	continuous_lyapunov_hermitian(a, q, x, par, MemStack::new(&mut mem), params)
}
/// the solution of `A X + X A^H = Q` via `continuous_lyapunov_hermitian`,
/// which must be `Ok`
fn lyap_herm<T: Scalar>(a: &Mat<T>, q: &Mat<T>) -> Mat<T> {
	let mut x = Mat::<T>::zeros(a.nrows(), a.nrows());
	run_lyapunov_hermitian::<T>(
		a.as_ref(),
		q.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	)
	.expect("a well-separated Hermitian Lyapunov equation");
	x
}
/// asserts `x == x^H` bit for bit (and exact `+0.0` imaginary part on the
/// diagonal for complex scalars)
fn assert_bit_hermitian<T: Scalar>(x: MatRef<'_, T>, tag: &str) {
	let n = x.nrows();
	assert_eq!(x.ncols(), n, "{tag}: not square");
	for j in 0..n {
		let (_, di) = x[(j, j)].parts();
		assert_eq!(
			di.to_bits(),
			0.0f64.to_bits(),
			"{tag}: diagonal ({j}, {j}) imaginary part {di:e} is not +0.0"
		);
		for i in 0..j {
			let (r1, i1) = x[(i, j)].parts();
			let (r2, i2) = x[(j, i)].parts();
			assert_eq!(
				r1.to_bits(),
				r2.to_bits(),
				"{tag}: ({i}, {j}) real parts differ bit for bit: {r1:e} vs \
				 {r2:e}"
			);
			if T::REAL {
				assert_eq!(
					i1.to_bits(),
					i2.to_bits(),
					"{tag}: real ({i}, {j}) imag parts differ"
				);
			} else {
				assert_eq!(
					(-i1).to_bits(),
					i2.to_bits(),
					"{tag}: ({i}, {j}) imag parts are not bit-exact \
					 conjugates: {i1:e} vs {i2:e}"
				);
			}
		}
	}
}
/// the solution of `A X + X B = C`, which must be `Ok`
fn sylv<T: Scalar>(a: &Mat<T>, b: &Mat<T>, c: &Mat<T>) -> Mat<T> {
	let mut x = Mat::<T>::zeros(c.nrows(), c.ncols());
	run_sylvester::<T>(
		a.as_ref(),
		b.as_ref(),
		c.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	)
	.expect("a well-separated Sylvester equation");
	x
}
/// the solution of `A X + X A^H = Q`, which must be `Ok`
fn lyap<T: Scalar>(a: &Mat<T>, q: &Mat<T>) -> Mat<T> {
	let mut x = Mat::<T>::zeros(a.nrows(), a.nrows());
	run_lyapunov::<T>(
		a.as_ref(),
		q.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	)
	.expect("a well-separated Lyapunov equation");
	x
}
/// the solution of `A X + X B = C` from the Kronecker form `(I (x) A + B^T (x)
/// I) vec X = vec C` by colmat's full-pivot LU, with the condition number of
/// that operator from its SVD
fn kron_solve<T: Scalar>(
	a: MatRef<'_, T>,
	b: MatRef<'_, T>,
	c: MatRef<'_, T>,
) -> (Mat<T>, f64) {
	let (m, n) = c.shape();
	let k = Mat::<T>::from_fn(m * n, m * n, |r, s| {
		let (i, j) = (r % m, r / m);
		let (p, l) = (s % m, s / m);
		let mut v = zero_t::<T>();
		if j == l {
			v += a[(i, p)];
		}
		if i == p {
			v += b[(l, j)];
		}
		v
	});
	let rhs = Mat::<T>::from_fn(m * n, 1, |r, _| c[(r % m, r / m)]);
	let x = k.full_piv_lu(Par::Seq).solve(&rhs, Par::Seq);
	let sigma = k.singular_values(Par::Seq).unwrap();
	let hi = from_real::<T>(&sigma[0]).parts().0;
	let lo = from_real::<T>(&sigma[sigma.len() - 1]).parts().0;
	(Mat::from_fn(m, n, |i, j| x[(i + m * j, 0)]), hi / lo)
}
/// a diagonal matrix
fn diag<T: Scalar>(d: &[T]) -> Mat<T> {
	Mat::from_fn(
		d.len(),
		d.len(),
		|i, j| if i == j { d[i] } else { zero_t() },
	)
}

// ---- P1-P8: contract and properties
// ----------------------------------------------------------

/// P1: the residual at every `(m, n)` of `SIZES`, including `m != n`
fn p1<T: Scalar>() {
	for m in SIZES {
		for n in SIZES {
			let a = shifted::<T>(m, 1);
			let b = shifted::<T>(n, 2);
			let c = rnd::<T>(m, n, 3);
			let x = sylv(&a, &b, &c);
			assert_residual(
				a.as_ref(),
				b.as_ref(),
				x.as_ref(),
				c.as_ref(),
				&format!("{} {m}x{n}", core::any::type_name::<T>()),
			);
		}
	}
}
#[test]
fn p1_residual_at_sizes() {
	each!(p1());
}

/// P2: against the Kronecker solve, within `tolerance * cond` (the condition
/// number of the operator is the amplification of backward-stable solves)
fn p2<T: Scalar>() {
	for (m, n) in [(1, 1), (2, 3), (3, 2), (4, 4), (6, 5), (5, 6)] {
		let a = shifted::<T>(m, 4);
		let b = shifted::<T>(n, 5);
		let c = rnd::<T>(m, n, 6);
		let x = sylv(&a, &b, &c);
		let (reference, cond) = kron_solve(a.as_ref(), b.as_ref(), c.as_ref());
		let d = dfro(x.as_ref(), reference.as_ref());
		let bound = tol::<T>(m.max(n)) * cond * fro(reference.as_ref());
		assert!(d <= bound, "{m}x{n}: |X - X_kron| = {d:e}, bound {bound:e}");
	}
}
#[test]
fn p2_agrees_with_the_kronecker_solve() {
	each!(p2());
}

/// P3: normal `A`, `B` with known eigenvectors: `X* = Q_A [C^_ij / (l_i + m_j)]
/// Q_B^H` with `C^ = Q_A^H C Q_B`; the forward error is bounded by `tolerance
/// (||A|| + ||B||) / sep ||X*||`, with `sep = min |l_i + m_j|` exact for normal
/// matrices (`||.||_F` bounds the 2-norm)
fn p3<T: Scalar>() {
	for (m, n) in [(3, 5), (8, 8), (33, 17), (100, 40)] {
		let eig = |k: usize, phase: f64| -> Vec<T> {
			(0..k)
				.map(|i| {
					T::make(
						1.0 + 2.0 * i as f64 / k.max(2) as f64,
						if T::REAL {
							0.0
						} else {
							0.4 * (i as f64 + phase).sin()
						},
					)
				})
				.collect()
		};
		let (lam, mu) = (eig(m, 0.0), eig(n, 1.5));
		let qa = householder::<T>(m, 7);
		let qb = householder::<T>(n, 8);
		let a = mm(
			mm(qa.as_ref(), diag(&lam).as_ref()).as_ref(),
			adj(qa.as_ref()).as_ref(),
		);
		let b = mm(
			mm(qb.as_ref(), diag(&mu).as_ref()).as_ref(),
			adj(qb.as_ref()).as_ref(),
		);
		let c = rnd::<T>(m, n, 9);
		let c_hat = mm(
			mm(adj(qa.as_ref()).as_ref(), c.as_ref()).as_ref(),
			qb.as_ref(),
		);
		let y =
			Mat::<T>::from_fn(m, n, |i, j| c_hat[(i, j)] / (lam[i] + mu[j]));
		let x_star = mm(
			mm(qa.as_ref(), y.as_ref()).as_ref(),
			adj(qb.as_ref()).as_ref(),
		);
		let sep = lam
			.iter()
			.flat_map(|&l| mu.iter().map(move |&u| modulus(l + u)))
			.fold(f64::INFINITY, f64::min);
		let x = sylv(&a, &b, &c);
		let d = dfro(x.as_ref(), x_star.as_ref());
		let bound = tol::<T>(m.max(n)) * (fro(a.as_ref()) + fro(b.as_ref()))
			/ sep
			* fro(x_star.as_ref());
		assert!(d <= bound, "{m}x{n}: |X - X*| = {d:e}, bound {bound:e}");
	}
}
#[test]
fn p3_normal_coefficients_have_a_closed_form() {
	each!(p3());
}

/// P4: linearity in `C`
fn p4<T: Scalar>() {
	let (m, n) = (13, 9);
	let a = shifted::<T>(m, 10);
	let b = shifted::<T>(n, 11);
	let (c1, c2) = (rnd::<T>(m, n, 12), rnd::<T>(m, n, 13));
	let (alpha, beta) = (T::make(1.5, -0.7), T::make(-0.5, 2.0));
	let c = axpy(
		scl(alpha, c1.as_ref()).as_ref(),
		scl(beta, c2.as_ref()).as_ref(),
	);
	let lhs = sylv(&a, &b, &c);
	let rhs = axpy(
		scl(alpha, sylv(&a, &b, &c1).as_ref()).as_ref(),
		scl(beta, sylv(&a, &b, &c2).as_ref()).as_ref(),
	);
	assert_close(lhs.as_ref(), rhs.as_ref(), m.max(n), "linearity");
}
#[test]
fn p4_is_linear_in_the_right_hand_side() {
	each!(p4());
}

/// P5: `sylvester(B^H, A^H, C^H) = sylvester(A, B, C)^H`
fn p5<T: Scalar>() {
	for (m, n) in [(7, 4), (4, 7), (12, 12)] {
		let a = shifted::<T>(m, 14);
		let b = shifted::<T>(n, 15);
		let c = rnd::<T>(m, n, 16);
		let x = sylv(&a, &b, &c);
		let y = sylv(&adj(b.as_ref()), &adj(a.as_ref()), &adj(c.as_ref()));
		assert_close(
			y.as_ref(),
			adj(x.as_ref()).as_ref(),
			m.max(n),
			"adjoint duality",
		);
	}
}
#[test]
fn p5_adjoint_duality() {
	each!(p5());
}

/// P6: `sylvester(Q^H A Q, B, Q^H C) = Q^H sylvester(A, B, C)` for unitary `Q`
fn p6<T: Scalar>() {
	let (m, n) = (11, 6);
	let a = shifted::<T>(m, 17);
	let b = shifted::<T>(n, 18);
	let c = rnd::<T>(m, n, 19);
	let q = householder::<T>(m, 20);
	let qa = mm(
		mm(adj(q.as_ref()).as_ref(), a.as_ref()).as_ref(),
		q.as_ref(),
	);
	let qc = mm(adj(q.as_ref()).as_ref(), c.as_ref());
	let lhs = sylv(&qa, &b, &qc);
	let rhs = mm(adj(q.as_ref()).as_ref(), sylv(&a, &b, &c).as_ref());
	assert_close(
		lhs.as_ref(),
		rhs.as_ref(),
		m.max(n),
		"similarity invariance",
	);
}
#[test]
fn p6_similarity_invariance() {
	each!(p6());
}

/// P7: `continuous_lyapunov(A, Q) = sylvester(A, A^H, Q)`
fn p7<T: Scalar>() {
	for n in [1, 5, 17] {
		let a = shifted::<T>(n, 21);
		let q = rnd::<T>(n, n, 22);
		let x = lyap(&a, &q);
		let y = sylv(&a, &adj(a.as_ref()), &q);
		assert_close(x.as_ref(), y.as_ref(), n, "Lyapunov against Sylvester");
	}
}
#[test]
fn p7_lyapunov_is_the_sylvester_equation_with_the_adjoint() {
	each!(p7());
}

/// P8: a Hermitian `Q` gives a Hermitian `X`, within `tolerance`, never bitwise
fn p8<T: Scalar>() {
	for n in [2, 9, 33] {
		let a = hurwitz::<T>(n, 23);
		let q = hermitian::<T>(n, 24);
		let x = lyap(&a, &q);
		let d = dfro(x.as_ref(), adj(x.as_ref()).as_ref());
		let bound = tol::<T>(n) * fro(x.as_ref());
		assert!(d <= bound, "n = {n}: |X - X^H| = {d:e}, bound {bound:e}");
	}
}
#[test]
fn p8_lyapunov_solution_is_hermitian() {
	each!(p8());
}

// ---- P9-P11: control-theoretic checks
// --------------------------------------------------------

/// P9: the controllability Gramian `A P + P A^H = -B B^H` of a Hurwitz `A` is
/// Hermitian and positive semidefinite (`Q = -B B^H`, the SciPy sign
/// convention)
fn p9<T: Scalar>() {
	for (n, k) in [(5, 2), (17, 3), (40, 1)] {
		let a = hurwitz::<T>(n, 25);
		let bc = rnd::<T>(n, k, 26);
		let q = scl(
			T::make(-1.0, 0.0),
			mm(bc.as_ref(), adj(bc.as_ref()).as_ref()).as_ref(),
		);
		let p = lyap(&a, &q);
		let bound = tol::<T>(n) * fro(p.as_ref());
		assert!(
			dfro(p.as_ref(), adj(p.as_ref()).as_ref()) <= bound,
			"n = {n}: P not Hermitian"
		);
		let lambda = hermitian_part(p.as_ref())
			.self_adjoint_eigenvalues(Side::Lower, Par::Seq)
			.unwrap();
		let min = from_real::<T>(&lambda[0]).parts().0;
		assert!(
			min >= -bound,
			"n = {n}: lambda_min(P) = {min:e}, bound {bound:e}"
		);
	}
}
#[test]
fn p9_controllability_gramian_is_positive_semidefinite() {
	each!(p9());
}

/// P10: closed-form Gramians. A wrong formula or a wrong sign shows up as a
/// disagreement with the closed form and with the Kronecker solve of the same
/// equation. The bound of each case is `tolerance(2) * kappa`, with `kappa` the
/// condition number of the Lyapunov operator `I (x) A + conj(A) (x) I`, from
/// its SVD (`kron_solve`): the amplification of a backward-stable solve. For
/// (b) it grows like `1/zeta` and with the scaling of the companion matrix
/// (`omega`); where the bound exceeds 0.1 it is vacuous in the working
/// precision and the case is skipped.
fn p10<T: Scalar>() {
	// (a) G = 1/(s + a): A = [-a], b = c = 1, P = 1/(2a)
	for a in [2f64.powi(-8), 1.0, 2f64.powi(8)] {
		let am = Mat::<T>::from_fn(1, 1, |_, _| T::make(-a, 0.0));
		let q = Mat::<T>::from_fn(1, 1, |_, _| T::make(-1.0, 0.0));
		let p = lyap(&am, &q);
		let want = 1.0 / (2.0 * a);
		let got = p[(0, 0)].parts();
		assert!(
			(got.0 - want).abs() <= tol::<T>(1) * want
				&& got.1.abs() <= tol::<T>(1) * want,
			"(a) a = {a}: P = {got:?}, want {want}"
		);
	}
	// (b) G = 1/(s^2 + 2 zeta omega s + omega^2): companion A = [[0, 1],
	// [-omega^2, -2 zeta omega]], b = [0, 1]^T, c = [1, 0]. A P + P A^T + b b^T
	// = 0 with P = diag(p, q) gives, from the (1, 2) entry, q = omega^2 p and,
	// from the (2, 2) entry, -4 zeta omega q + 1 = 0: q = 1/(4 zeta omega), p =
	// 1/(4 zeta omega^3). H2^2 = c P c^T = p
	for zeta in [0.01, 0.7, 5.0] {
		for omega in [2f64.powi(-8), 1.0, 2f64.powi(8)] {
			let am = Mat::<T>::from_fn(2, 2, |i, j| {
				T::make(
					[[0.0, 1.0], [-omega * omega, -2.0 * zeta * omega]][i][j],
					0.0,
				)
			});
			let q = Mat::<T>::from_fn(2, 2, |i, j| {
				T::make(if (i, j) == (1, 1) { -1.0 } else { 0.0 }, 0.0)
			});
			let (kron, kappa) =
				kron_solve(am.as_ref(), adj(am.as_ref()).as_ref(), q.as_ref());
			let bound = tol::<T>(2) * kappa;
			if bound > 0.1 {
				continue;
			}
			let p = lyap(&am, &q);
			let star = Mat::<T>::from_fn(2, 2, |i, j| {
				T::make(
					match (i, j) {
						(0, 0) => 1.0 / (4.0 * zeta * omega.powi(3)),
						(1, 1) => 1.0 / (4.0 * zeta * omega),
						_ => 0.0,
					},
					0.0,
				)
			});
			let tag = format!("(b) zeta = {zeta}, omega = {omega}");
			let d = dfro(p.as_ref(), star.as_ref());
			assert!(
				d <= bound * fro(star.as_ref()),
				"{tag}: |P - closed form| = {d:e}, bound {bound:e}"
			);
			let dk = dfro(p.as_ref(), kron.as_ref());
			assert!(
				dk <= bound * fro(kron.as_ref()),
				"{tag}: |P - Kronecker| = {dk:e}"
			);
			let h2 = p[(0, 0)].parts().0;
			assert!(
				(h2 - 1.0 / (4.0 * zeta * omega.powi(3))).abs()
					<= bound * fro(star.as_ref())
			);
		}
	}
	// (c) A = diag(-l_i), Q full: X_ij = -Q_ij / (l_i + conj(l_j))
	let n = 4;
	let l: Vec<T> = (0..n)
		.map(|i| {
			T::make(
				1.0 + i as f64,
				if T::REAL { 0.0 } else { 0.3 * i as f64 - 0.4 },
			)
		})
		.collect();
	let am = diag(&l.iter().map(|&v| -v).collect::<Vec<_>>());
	let q = rnd::<T>(n, n, 27);
	let x = lyap(&am, &q);
	let star =
		Mat::<T>::from_fn(n, n, |i, j| -q[(i, j)] / (l[i] + conj(&l[j])));
	assert_close(x.as_ref(), star.as_ref(), n, "(c) diagonal A");
	let (kron, _) =
		kron_solve(am.as_ref(), adj(am.as_ref()).as_ref(), q.as_ref());
	assert_close(
		x.as_ref(),
		kron.as_ref(),
		n,
		"(c) against the Kronecker solve",
	);
}
#[test]
fn p10_closed_form_gramians() {
	each!(p10());
}

/// P11: Hankel singular values (`sqrt(eig(P W))`) do not change under a
/// similarity `(T^-1 A T, T^-1 B, C T)`, within `tolerance * cond(T)^2`
fn p11<T: Scalar>() {
	let n = 4;
	let a = hurwitz::<T>(n, 28);
	let b = rnd::<T>(n, 2, 29);
	let c = rnd::<T>(2, n, 30);
	let t = Mat::<T>::from_fn(n, n, |i, j| {
		let r = rnd::<T>(n, n, 31)[(i, j)];
		if i == j {
			r + T::make(1.5, 0.0)
		} else {
			r * T::make(0.3, 0.0)
		}
	});
	let sigma = t.singular_values(Par::Seq).unwrap();
	let cond = from_real::<T>(&sigma[0]).parts().0
		/ from_real::<T>(&sigma[sigma.len() - 1]).parts().0;
	let hankel = |a: &Mat<T>, b: &Mat<T>, c: &Mat<T>| -> Vec<f64> {
		let neg = T::make(-1.0, 0.0);
		let p = lyap(
			a,
			&scl(neg, mm(b.as_ref(), adj(b.as_ref()).as_ref()).as_ref()),
		);
		let w = lyap(
			&adj(a.as_ref()),
			&scl(neg, mm(adj(c.as_ref()).as_ref(), c.as_ref()).as_ref()),
		);
		let pw = mm(p.as_ref(), w.as_ref());
		let pw = Mat::<c64>::from_fn(n, n, |i, j| {
			let (re, im) = pw[(i, j)].parts();
			c64::new(re, im)
		});
		let mut s: Vec<f64> = pw
			.eigenvalues(Par::Seq)
			.unwrap()
			.iter()
			.map(|l| l.re.max(0.0).sqrt())
			.collect();
		s.sort_by(|x, y| y.partial_cmp(x).unwrap());
		s
	};
	let ti = t.full_piv_lu(Par::Seq).inverse(Par::Seq);
	let a2 = mm(mm(ti.as_ref(), a.as_ref()).as_ref(), t.as_ref());
	let b2 = mm(ti.as_ref(), b.as_ref());
	let c2 = mm(c.as_ref(), t.as_ref());
	let (s1, s2) = (hankel(&a, &b, &c), hankel(&a2, &b2, &c2));
	let bound = tol::<T>(n) * cond * cond * s1[0];
	for (x, y) in s1.iter().zip(&s2) {
		assert!(
			(x - y).abs() <= bound,
			"Hankel singular values {s1:?} against {s2:?}, bound {bound:e}"
		);
	}
}
#[test]
fn p11_hankel_singular_values_are_similarity_invariant() {
	each!(p11());
}

// ---- P12-P17: the error contract
// -------------------------------------------------------------

fn embed<T: Scalar>(rows: &[&[f64]]) -> Mat<T> {
	Mat::from_fn(rows.len(), rows[0].len(), |i, j| T::make(rows[i][j], 0.0))
}

/// P12: common eigenvalues of `A` and `-B` (Lyapunov: of `A` and `-A^H`) are
/// reported, and `X` holds the perturbed, back-transformed and finite solution
fn p12<T: Scalar>() {
	let a = embed::<T>(&[&[1.0, 0.0], &[0.0, 2.0]]);
	let b = embed::<T>(&[&[-1.0, 0.0], &[0.0, 5.0]]);
	let c = rnd::<T>(2, 2, 32);
	let mut x = Mat::<T>::zeros(2, 2);
	let r = run_sylvester::<T>(
		a.as_ref(),
		b.as_ref(),
		c.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	);
	assert_eq!(r, Err(SylvesterError::NearCommonEigenvalues), "sylvester");
	assert!(
		finite(x.as_ref()),
		"sylvester: X must hold the perturbed solution"
	);
	// Lyapunov: lambda_1 + lambda_2 = 1 + (-1) = 0
	for a in [
		embed::<T>(&[&[1.0, 0.0], &[0.0, -1.0]]),
		// lambda = +-i, so lambda + conj(lambda) = 0
		embed::<T>(&[&[0.0, 1.0], &[-1.0, 0.0]]),
	] {
		let q = hermitian::<T>(2, 33);
		let mut x = Mat::<T>::zeros(2, 2);
		let r = run_lyapunov::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		);
		assert_eq!(
			r,
			Err(SylvesterError::NearCommonEigenvalues),
			"lyapunov {a:?}"
		);
		assert!(
			finite(x.as_ref()),
			"lyapunov: X must hold the perturbed solution"
		);
	}
}
#[test]
fn p12_near_common_eigenvalues_are_reported() {
	each!(p12());
}

/// P13: eigenvalue sums of `2^10 eps ||.||` are close but not singular: `Ok`,
/// and the residual gate of P1 holds (no forward-error assertion)
fn p13<T: Scalar>() {
	let (m, n) = (5, 4);
	let da: Vec<T> = (0..m).map(|i| T::make(1.0 + i as f64, 0.0)).collect();
	let norm = (m as f64).sqrt() * m as f64 + (n as f64).sqrt() * 5.0;
	let delta = 1024.0 * T::EPS * norm;
	// the sum of the first eigenvalue of A and the first of B is delta
	let db: Vec<T> = (0..n)
		.map(|i| {
			T::make(if i == 0 { -1.0 + delta } else { 2.0 + i as f64 }, 0.0)
		})
		.collect();
	let (qa, qb) = (householder::<T>(m, 34), householder::<T>(n, 35));
	let a = mm(
		mm(qa.as_ref(), diag(&da).as_ref()).as_ref(),
		adj(qa.as_ref()).as_ref(),
	);
	let b = mm(
		mm(qb.as_ref(), diag(&db).as_ref()).as_ref(),
		adj(qb.as_ref()).as_ref(),
	);
	let c = rnd::<T>(m, n, 36);
	let mut x = Mat::<T>::zeros(m, n);
	let r = run_sylvester::<T>(
		a.as_ref(),
		b.as_ref(),
		c.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	);
	assert_eq!(r, Ok(()), "close but nonsingular spectra");
	assert_residual(
		a.as_ref(),
		b.as_ref(),
		x.as_ref(),
		c.as_ref(),
		"close spectra",
	);
}
#[test]
fn p13_close_but_nonsingular_spectra_are_solved() {
	each!(p13());
}

/// The right-hand side that trips LAPACK's overflow guard of `?trsyl` (the
/// branch with `DA11 < 1`, `DB > 1` and `DB` above `BIGNUM * DA11`) for `a_11 =
/// 2^-7`, `b_11 = 0`, in an `m x n` problem: `bignum` depends on the size,
/// `SMLNUM = sfmin m n / eps`, `BIGNUM = 1 / SMLNUM`. Returns `c = 2^k` with
/// `c` above `bignum a_11` and `c / a_11` below `MAX / 4`, so that the solution
/// is representable.
fn overflowing_rhs<T: Scalar>(m: usize, n: usize) -> f64 {
	let a11 = 2f64.powi(-7);
	let bignum = T::EPS / (T::MIN_POSITIVE * (m * n) as f64);
	let k = (bignum * a11).log2().ceil() as i32 + 2;
	let c = 2f64.powi(k);
	assert!(
		c > bignum * a11 && c / a11 < T::MAX / 4.0,
		"the construction needs a larger exponent range"
	);
	c
}
/// P14: `scale < 1` inside the kernel is applied before the driver returns:
/// `Ok`, `X = c / a_11`, no scale visible to the caller; for 1x1 and for a 3x3
/// with its own exponent
fn p14<T: Scalar>() {
	let a11 = 2f64.powi(-7);
	// 1x1
	let c = overflowing_rhs::<T>(1, 1);
	let (a, b, cm) = (
		embed::<T>(&[&[a11]]),
		embed::<T>(&[&[0.0]]),
		embed::<T>(&[&[c]]),
	);
	let mut x = Mat::<T>::zeros(1, 1);
	let r = run_sylvester::<T>(
		a.as_ref(),
		b.as_ref(),
		cm.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	);
	assert_eq!(r, Ok(()), "1x1");
	let want = c / a11;
	assert!(
		(x[(0, 0)].parts().0 - want).abs() <= 4.0 * T::EPS * want,
		"1x1: X = {:?}, want {want:e}",
		x[(0, 0)].parts()
	);
	// 3x3: A = diag(2^-7, 1, 1), B = diag(0, 1, 1), C = ones except c_11
	let c = overflowing_rhs::<T>(3, 3);
	let a = diag(&[T::make(a11, 0.0), T::make(1.0, 0.0), T::make(1.0, 0.0)]);
	let b = diag(&[T::make(0.0, 0.0), T::make(1.0, 0.0), T::make(1.0, 0.0)]);
	let cm = Mat::<T>::from_fn(3, 3, |i, j| {
		T::make(if (i, j) == (0, 0) { c } else { 1.0 }, 0.0)
	});
	let mut x = Mat::<T>::zeros(3, 3);
	let r = run_sylvester::<T>(
		a.as_ref(),
		b.as_ref(),
		cm.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	);
	assert_eq!(r, Ok(()), "3x3");
	for i in 0..3 {
		for j in 0..3 {
			let (ai, bj) = (a[(i, i)].parts().0, b[(j, j)].parts().0);
			let want = cm[(i, j)].parts().0 / (ai + bj);
			let rel = if (i, j) == (0, 0) {
				4.0 * T::EPS
			} else {
				tol::<T>(3)
			};
			assert!(
				(x[(i, j)].parts().0 - want).abs() <= rel * want.abs(),
				"3x3 ({i}, {j}): X = {:?}, want {want:e}",
				x[(i, j)].parts()
			);
		}
	}
}
#[test]
fn p14_rescaled_solutions_are_returned_unscaled() {
	each!(p14());
}

/// P15: a solution above `T::MAX` is not representable once LAPACK's scale
/// factor is removed: `Err(NoConvergence)`, the contents of `X` unspecified
/// (pending Q1 of the PR)
fn p15<T: Scalar>() {
	let a11 = 2f64.powi(-7);
	// c / a_11 = 32 MAX
	let c = T::MAX / 4.0;
	let (a, b, cm) = (
		embed::<T>(&[&[a11]]),
		embed::<T>(&[&[0.0]]),
		embed::<T>(&[&[c]]),
	);
	let mut x = Mat::<T>::zeros(1, 1);
	let r = run_sylvester::<T>(
		a.as_ref(),
		b.as_ref(),
		cm.as_ref(),
		x.as_mut(),
		Par::Seq,
		auto_params::<T>(),
	);
	assert_eq!(r, Err(SylvesterError::NoConvergence));
}
#[test]
fn p15_unrepresentable_solution_is_an_error() {
	each!(p15());
}

/// P16: non-finite input is refused before `X` is written
fn p16<T: Scalar>() {
	let n = 4;
	let sentinel = T::make(7.5, -3.25);
	let bad = [
		T::make(f64::NAN, 0.0),
		T::make(f64::INFINITY, 0.0),
		T::make(0.0, f64::NAN),
	];
	for (k, &v) in bad.iter().enumerate() {
		if T::REAL && k == 2 {
			continue;
		}
		for which in 0..3 {
			let (mut a, mut b, mut c) =
				(shifted::<T>(n, 37), shifted::<T>(n, 38), rnd::<T>(n, n, 39));
			match which {
				0 => a[(1, 2)] = v,
				1 => b[(1, 2)] = v,
				_ => c[(1, 2)] = v,
			}
			let mut x = Mat::<T>::full(n, n, sentinel);
			let r = run_sylvester::<T>(
				a.as_ref(),
				b.as_ref(),
				c.as_ref(),
				x.as_mut(),
				Par::Seq,
				auto_params::<T>(),
			);
			assert_eq!(
				r,
				Err(SylvesterError::NoConvergence),
				"sylvester, input {which}, value {k}"
			);
			assert!(
				same_bits(x.as_ref(), Mat::<T>::full(n, n, sentinel).as_ref()),
				"sylvester: X was written, input {which}"
			);
		}
		for which in 0..2 {
			let (mut a, mut q) = (hurwitz::<T>(n, 40), hermitian::<T>(n, 41));
			if which == 0 {
				a[(1, 2)] = v;
			} else {
				q[(1, 2)] = v;
			}
			let mut x = Mat::<T>::full(n, n, sentinel);
			let r = run_lyapunov::<T>(
				a.as_ref(),
				q.as_ref(),
				x.as_mut(),
				Par::Seq,
				auto_params::<T>(),
			);
			assert_eq!(
				r,
				Err(SylvesterError::NoConvergence),
				"lyapunov, input {which}, value {k}"
			);
			assert!(
				same_bits(x.as_ref(), Mat::<T>::full(n, n, sentinel).as_ref()),
				"lyapunov: X was written, input {which}"
			);
		}
	}
}
#[test]
fn p16_non_finite_input_is_rejected_without_writing() {
	each!(p16());
}

/// P17: empty and tiny problems
fn p17<T: Scalar>() {
	// empty: `Ok`, whatever the other dimension
	for (m, n) in [(0, 0), (0, 3), (3, 0)] {
		let (a, b, c) =
			(shifted::<T>(m, 42), shifted::<T>(n, 43), rnd::<T>(m, n, 44));
		let mut x = Mat::<T>::zeros(m, n);
		let r = run_sylvester::<T>(
			a.as_ref(),
			b.as_ref(),
			c.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		);
		assert_eq!(r, Ok(()), "sylvester {m}x{n}");
	}
	{
		let (a, q) = (Mat::<T>::zeros(0, 0), Mat::<T>::zeros(0, 0));
		let mut x = Mat::<T>::zeros(0, 0);
		let r = run_lyapunov::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		);
		assert_eq!(r, Ok(()), "lyapunov 0x0");
	}
	// 1x1: 3 x + x = 8 gives x = 2 exactly
	let x = sylv(
		&embed::<T>(&[&[3.0]]),
		&embed::<T>(&[&[1.0]]),
		&embed::<T>(&[&[8.0]]),
	);
	assert_eq!(x[(0, 0)].parts(), (2.0, 0.0), "1x1");
	// a real 2x2 with a complex pair: the solution is real
	let a = embed::<T>(&[&[1.0, -2.0], &[2.0, 1.0]]);
	let b = embed::<T>(&[&[2.0, 0.5], &[0.0, 3.0]]);
	let c = embed::<T>(&[&[1.0, 2.0], &[-1.0, 0.5]]);
	let x = sylv(&a, &b, &c);
	assert_residual(
		a.as_ref(),
		b.as_ref(),
		x.as_ref(),
		c.as_ref(),
		"2x2 with a complex pair",
	);
	for j in 0..2 {
		for i in 0..2 {
			assert!(
				x[(i, j)].parts().1.abs() <= tol::<T>(2) * fro(x.as_ref()),
				"the solution of real data has an imaginary part"
			);
		}
	}
}
#[test]
fn p17_empty_and_tiny_problems() {
	each!(p17());
}

// ---- P18-P23
// ---------------------------------------------------------------------------------

/// P18: non-unit strides for `A`, `B`, `C`, and `X` a submatrix of a larger
/// NaN-filled matrix
fn p18<T: Scalar>() {
	let (m, n) = (11, 7);
	let a = shifted::<T>(m, 45);
	let b = shifted::<T>(n, 46);
	let c = rnd::<T>(m, n, 47);
	let want = sylv(&a, &b, &c);
	// row-major copies: the views are the transposes of column-major owners
	let (ar, br, cr) = (adj_t(&a), adj_t(&b), adj_t(&c));
	// C also inside a larger matrix
	let mut big_c = Mat::<T>::full(m + 3, n + 3, T::make(-3.0, 1.0));
	big_c
		.as_mut()
		.submatrix_mut(2, 1, m, n)
		.copy_from(c.as_ref());
	let nan = T::make(f64::NAN, f64::NAN);
	for (label, c_view) in [
		("row-major C", cr.as_ref().transpose()),
		("submatrix C", big_c.as_ref().submatrix(2, 1, m, n)),
	] {
		let mut big_x = Mat::<T>::full(m + 3, n + 4, nan);
		run_sylvester::<T>(
			ar.as_ref().transpose(),
			br.as_ref().transpose(),
			c_view,
			big_x.as_mut().submatrix_mut(1, 2, m, n),
			Par::Seq,
			auto_params::<T>(),
		)
		.unwrap();
		let got = big_x.as_ref().submatrix(1, 2, m, n).to_owned();
		assert_close(got.as_ref(), want.as_ref(), m.max(n), label);
		for j in 0..big_x.ncols() {
			for i in 0..big_x.nrows() {
				let inside = (1..1 + m).contains(&i) && (2..2 + n).contains(&j);
				assert!(
					inside || is_nan(&big_x[(i, j)]),
					"{label}: guard ({i}, {j}) overwritten"
				);
			}
		}
	}
}
/// the matrix stored row-major: its transpose, owned, so that `.transpose()` of
/// it is the matrix
fn adj_t<T: Scalar>(a: &Mat<T>) -> Mat<T> {
	a.as_ref().transpose().to_owned()
}
#[test]
fn p18_views_with_arbitrary_strides() {
	each!(p18());
}

/// P19: `X` is workspace: whatever it held (NaN, a previous solution), the
/// result is bitwise the one from a zero `X`
fn p19<T: Scalar>() {
	for (m, n) in [(9, 6), (1, 5), (8, 8)] {
		let a = shifted::<T>(m, 48);
		let b = shifted::<T>(n, 49);
		let c = rnd::<T>(m, n, 50);
		let reference = sylv(&a, &b, &c);
		let previous = sylv(&a, &b, &rnd::<T>(m, n, 51));
		for (label, mut x) in [
			("NaN", Mat::<T>::full(m, n, T::make(f64::NAN, f64::NAN))),
			("previous solution", previous),
			(
				"infinity",
				Mat::<T>::full(m, n, T::make(f64::INFINITY, 0.0)),
			),
		] {
			run_sylvester::<T>(
				a.as_ref(),
				b.as_ref(),
				c.as_ref(),
				x.as_mut(),
				Par::Seq,
				auto_params::<T>(),
			)
			.unwrap();
			assert!(
				same_bits(x.as_ref(), reference.as_ref()),
				"{m}x{n}: X pre-filled with {label} differs from a fresh X"
			);
		}
		// the same for Lyapunov
		if m == n {
			let (ha, q) = (hurwitz::<T>(m, 52), hermitian::<T>(m, 53));
			let reference = lyap(&ha, &q);
			let mut x = Mat::<T>::full(m, m, T::make(f64::NAN, f64::NAN));
			run_lyapunov::<T>(
				ha.as_ref(),
				q.as_ref(),
				x.as_mut(),
				Par::Seq,
				auto_params::<T>(),
			)
			.unwrap();
			assert!(
				same_bits(x.as_ref(), reference.as_ref()),
				"{m}: Lyapunov X pre-filled with NaN differs"
			);
		}
	}
}
#[test]
fn p19_reused_output_is_fully_overwritten() {
	each!(p19());
}

/// P20: `Par::Seq` against teams of 2 and 4, and two runs at width 4 bitwise
/// equal (bitwise only at a fixed thread count, docs/reproducibility.md)
#[cfg(feature = "threadteam")]
fn p20<T: Scalar>() {
	let n = 100;
	let a = shifted::<T>(n, 54);
	let b = shifted::<T>(n, 55);
	let c = rnd::<T>(n, n, 56);
	let go = |par: Par<'_>| {
		let mut x = Mat::<T>::zeros(n, n);
		run_sylvester::<T>(
			a.as_ref(),
			b.as_ref(),
			c.as_ref(),
			x.as_mut(),
			par,
			auto_params::<T>(),
		)
		.unwrap();
		x
	};
	let seq = go(Par::Seq);
	let t2 = colmat::team::with_team(2, go);
	let t4 = colmat::team::with_team(4, go);
	let t4b = colmat::team::with_team(4, go);
	assert_close(t2.as_ref(), seq.as_ref(), n, "team 2");
	assert_close(t4.as_ref(), seq.as_ref(), n, "team 4");
	assert!(
		same_bits(t4.as_ref(), t4b.as_ref()),
		"two runs at width 4 differ"
	);
}
#[cfg(feature = "threadteam")]
#[test]
fn p20_sequential_and_team_agree() {
	each!(p20());
}

/// P21: the scratch queries are exact: `dyn_stack` panics on an overrun, so a
/// call at the queried size is its own check; `m != n`, `Par::Seq` and a team
fn p21<T: Scalar>() {
	let shapes = |mut par: Par<'_>| {
		for (m, n) in [(5, 3), (3, 5), (1, 7), (40, 17)] {
			let a = shifted::<T>(m, 57);
			let b = shifted::<T>(n, 58);
			let c = rnd::<T>(m, n, 59);
			let mut x = Mat::<T>::zeros(m, n);
			run_sylvester::<T>(
				a.as_ref(),
				b.as_ref(),
				c.as_ref(),
				x.as_mut(),
				par.reborrow(),
				auto_params::<T>(),
			)
			.unwrap();
			assert_residual(
				a.as_ref(),
				b.as_ref(),
				x.as_ref(),
				c.as_ref(),
				"exact scratch",
			);
		}
		for n in [1, 7, 33] {
			let (a, q) = (hurwitz::<T>(n, 60), hermitian::<T>(n, 61));
			let mut x = Mat::<T>::zeros(n, n);
			run_lyapunov::<T>(
				a.as_ref(),
				q.as_ref(),
				x.as_mut(),
				par.reborrow(),
				auto_params::<T>(),
			)
			.unwrap();
		}
	};
	shapes(Par::Seq);
	#[cfg(feature = "threadteam")]
	colmat::team::with_team(2, shapes);
	assert_eq!(Par::Seq.shape(), ParShape::Seq);
}
#[test]
fn p21_scratch_queries_are_exact() {
	each!(p21());
}

/// `ILAENV(1, 'xTRSYL', ...)` of LAPACK 3.12.0 (`ilaenv.f:487-495`), raised to
/// 8 as `xTRSYL3` does (`dtrsyl3.f:250`): the tile size of `Blocked` with
/// `block_size = 0` for `min(m, n) = k`
fn tile<T: Scalar>(k: usize) -> usize {
	let nb = if T::REAL {
		(k * 16 / 100).clamp(48, 240)
	} else {
		(k * 8 / 100).clamp(24, 80)
	};
	nb.max(8)
}
/// P22: the dispatch boundaries. (a) `xTRSYL3`'s own switch: `min(m, n)` equal
/// to the tile size (one tile, so it falls back to `xTRSYL`) and one above (two
/// tiles); (b) when `Auto` has a nonzero `blocked_threshold`, `thr - 1`, `thr`
/// and `thr + 1`. The sizes come from the formula and the parameters, never
/// from literals. `Auto`, forced `Unblocked` and forced `Blocked` agree.
fn p22<T: Scalar>() {
	let threshold = <TrsylParams as Auto<T>>::auto().blocked_threshold;
	// the tile size for `min(m, n) = nb` is `nb` itself (the formula is flat
	// below 300)
	let nb = tile::<T>(1);
	assert_eq!(tile::<T>(nb), nb);
	let mut mins = vec![nb, nb + 1];
	if threshold > 0 {
		mins.extend([threshold - 1, threshold, threshold + 1]);
	}
	for k in mins.into_iter().filter(|&k| k > 0) {
		for (m, n) in [(k, k), (k + 1, k), (k, k + 1)] {
			let a = shifted::<T>(m, 62);
			let b = shifted::<T>(n, 63);
			let c = rnd::<T>(m, n, 64);
			let solve = |method: TrsylMethod| {
				let mut p = auto_params::<T>();
				p.trsyl.method = method;
				let mut x = Mat::<T>::zeros(m, n);
				run_sylvester::<T>(
					a.as_ref(),
					b.as_ref(),
					c.as_ref(),
					x.as_mut(),
					Par::Seq,
					p,
				)
				.unwrap();
				x
			};
			let auto = solve(TrsylMethod::Auto);
			let unblocked = solve(TrsylMethod::Unblocked);
			let blocked = solve(TrsylMethod::Blocked);
			let tag = format!("{m}x{n} (tile size {})", tile::<T>(m.min(n)));
			assert_close(
				auto.as_ref(),
				unblocked.as_ref(),
				m.max(n),
				&format!("{tag}: Auto against Unblocked"),
			);
			assert_close(
				blocked.as_ref(),
				unblocked.as_ref(),
				m.max(n),
				&format!("{tag}: Blocked against Unblocked"),
			);
		}
	}
}
#[test]
fn p22_dispatch_boundaries() {
	each!(p22());
}

/// P23: a real `A` with complex eigenvalues (2x2 blocks in its real Schur
/// form): `X` real, Hermitian, and the residual gate of P1
fn p23<T: Scalar>() {
	let n = 6;
	let r = rnd::<T>(n, n, 65);
	let a = Mat::<T>::from_fn(n, n, |i, j| {
		let block = [[-1.0, 3.0], [-3.0, -1.0]][i % 2][j % 2]
			* (1.0 + 0.2 * (i / 2) as f64);
		let coupling = if i / 2 == j / 2 {
			0.0
		} else {
			0.1 * r[(i, j)].parts().0
		};
		T::make(block + coupling, 0.0)
	});
	let q = Mat::<T>::from_fn(n, n, |i, j| {
		T::make(
			sample(i.min(j), i.max(j)) + if i == j { 0.5 } else { 0.0 },
			0.0,
		)
	});
	let x = lyap(&a, &q);
	assert_residual(
		a.as_ref(),
		adj(a.as_ref()).as_ref(),
		x.as_ref(),
		q.as_ref(),
		"real Lyapunov with 2x2 blocks",
	);
	assert!(
		dfro(x.as_ref(), adj(x.as_ref()).as_ref())
			<= tol::<T>(n) * fro(x.as_ref()),
		"X is not Hermitian"
	);
	for j in 0..n {
		for i in 0..n {
			assert!(
				x[(i, j)].parts().1.abs() <= tol::<T>(n) * fro(x.as_ref()),
				"X of real data is not real"
			);
		}
	}
}
#[test]
fn p23_real_lyapunov_with_complex_eigenvalues() {
	each!(p23());
}

/// P24: colmat-rs#345: `bartels_stewart` routes through the shared `schur_form`
/// with `geev_scaling`, so `sylvester` and `continuous_lyapunov` stay accurate
/// at extreme power-of-two scales (including `2^-960` for 64-bit, where
/// unscaled Schur previously failed with ~1e-4 relative error).
fn p24<T: Scalar>(exps: &[i32]) {
	let n = 6;
	let a0 = shifted::<T>(n, 71);
	let b0 = shifted::<T>(n, 72);
	let c0 = rnd::<T>(n, n, 73);
	let q0 = Mat::<T>::from_fn(n, n, |i, j| {
		let re = sample(i.min(j), i.max(j)) + if i == j { 0.5 } else { 0.0 };
		let im = if i == j {
			0.0
		} else if i < j {
			0.2 * sample(i, j + 1)
		} else {
			-0.2 * sample(j, i + 1)
		};
		T::make(re, im)
	});

	for &exp in exps {
		let s = 2.0f64.powi(exp);
		let scale = |m: &Mat<T>| {
			Mat::<T>::from_fn(m.nrows(), m.ncols(), |i, j| {
				let (re, im) = m[(i, j)].parts();
				T::make(re * s, im * s)
			})
		};
		let a = scale(&a0);
		let b = scale(&b0);
		let c = scale(&c0);
		let q = scale(&q0);

		let x_syl = sylv(&a, &b, &c);
		assert_residual(
			a0.as_ref(),
			b0.as_ref(),
			x_syl.as_ref(),
			c0.as_ref(),
			&format!("scaled sylvester s=2^{exp}"),
		);

		let x_lyap = lyap(&a, &q);
		assert_residual(
			a0.as_ref(),
			adj(a0.as_ref()).as_ref(),
			x_lyap.as_ref(),
			q0.as_ref(),
			&format!("scaled continuous_lyapunov s=2^{exp}"),
		);
	}
}
#[test]
fn p24_scaled_sylvester_and_lyapunov() {
	p24::<f64>(&[-960, -500, 500, 960]);
	p24::<c64>(&[-960, -500, 500, 960]);
	p24::<f32>(&[-90, -50, 50, 90]);
	p24::<c32>(&[-90, -50, 50, 90]);
}

/// P25: `continuous_lyapunov_hermitian` returns `X == X^H` bit for bit on
/// Hermitian `Q` across sizes (including 0, 1, 2, `SIZES`, multi-tile, and
/// real matrices with 2x2 complex-eigenvalue Schur blocks), satisfies the
/// residual bound, and agrees with `(X_gen + X_gen^H) / 2` from
/// `continuous_lyapunov` to rounding for Unblocked, Blocked and Auto.
fn p25<T: Scalar>() {
	for &n in &[0usize, 1, 2, 3, 4, 7, 17, 25] {
		let a = hurwitz::<T>(n, 81 + n);
		let q = hermitian::<T>(n, 91 + n);
		let x_gen = lyap(&a, &q);
		let x_gen_sym = hermitian_part(x_gen.as_ref());

		for (label, method, block_size) in [
			("auto", TrsylMethod::Auto, 0usize),
			("unblocked", TrsylMethod::Unblocked, 0),
			("blocked-default", TrsylMethod::Blocked, 0),
			("blocked-tile8", TrsylMethod::Blocked, 8),
		] {
			let mut params = auto_params::<T>();
			params.trsyl.method = method;
			params.trsyl.block_size = block_size;
			let mut x = Mat::<T>::zeros(n, n);
			run_lyapunov_hermitian::<T>(
				a.as_ref(),
				q.as_ref(),
				x.as_mut(),
				Par::Seq,
				params,
			)
			.unwrap();
			let tag = format!("lyap_herm n={n} {label}");
			assert_bit_hermitian(x.as_ref(), &tag);
			if n > 0 {
				assert_residual(
					a.as_ref(),
					adj(a.as_ref()).as_ref(),
					x.as_ref(),
					q.as_ref(),
					&tag,
				);
				assert_close(x.as_ref(), x_gen_sym.as_ref(), n, &tag);
			}
		}
	}

	// Real A with complex-conjugate eigenvalues (2x2 Schur blocks)
	let n = 10;
	let r = rnd::<T>(n, n, 105);
	let a = Mat::<T>::from_fn(n, n, |i, j| {
		let block = [[-1.0, 3.0], [-3.0, -1.0]][i % 2][j % 2]
			* (1.0 + 0.15 * (i / 2) as f64);
		let coupling = if i / 2 == j / 2 {
			0.0
		} else {
			0.08 * r[(i, j)].parts().0
		};
		T::make(block + coupling, 0.0)
	});
	let q = hermitian::<T>(n, 106);
	let x_gen_sym = hermitian_part(lyap(&a, &q).as_ref());
	for (label, method, block_size) in [
		("unblocked", TrsylMethod::Unblocked, 0usize),
		("blocked-tile8", TrsylMethod::Blocked, 8),
	] {
		let mut params = auto_params::<T>();
		params.trsyl.method = method;
		params.trsyl.block_size = block_size;
		let mut x = Mat::<T>::zeros(n, n);
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			params,
		)
		.unwrap();
		let tag = format!("lyap_herm 2x2-blocks {label}");
		assert_bit_hermitian(x.as_ref(), &tag);
		assert_residual(
			a.as_ref(),
			adj(a.as_ref()).as_ref(),
			x.as_ref(),
			q.as_ref(),
			&tag,
		);
		assert_close(x.as_ref(), x_gen_sym.as_ref(), n, &tag);
	}
}
#[test]
fn p25_lyapunov_hermitian_exact_and_matches_general() {
	each!(p25());
}

/// P26: error contract, overflow scaling (`scale < 1`), unrepresentable
/// overflow, non-finite inputs, and extreme power-of-two scaling of
/// `continuous_lyapunov_hermitian`.
fn p26<T: Scalar>() {
	// NearCommonEigenvalues: perturbed X is finite AND bit-for-bit Hermitian
	for a in [
		embed::<T>(&[&[1.0, 0.0], &[0.0, -1.0]]),
		embed::<T>(&[&[0.0, 1.0], &[-1.0, 0.0]]),
	] {
		let q = hermitian::<T>(2, 111);
		let mut x = Mat::<T>::zeros(2, 2);
		let r = run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		);
		assert_eq!(r, Err(SylvesterError::NearCommonEigenvalues));
		assert!(finite(x.as_ref()));
		assert_bit_hermitian(x.as_ref(), "lyap_herm near_common");
	}

	// Non-finite A or Q: NoConvergence and X untouched
	let a_ok = hurwitz::<T>(3, 112);
	let q_ok = hermitian::<T>(3, 113);
	let sentinel = Mat::<T>::from_fn(3, 3, |i, j| {
		T::make(10.0 + (i * 3 + j) as f64, -2.0 - j as f64)
	});
	for bad in [f64::NAN, f64::INFINITY] {
		let mut a_bad = a_ok.clone();
		a_bad[(1, 0)] = T::make(bad, 0.0);
		let mut x = sentinel.clone();
		assert_eq!(
			run_lyapunov_hermitian::<T>(
				a_bad.as_ref(),
				q_ok.as_ref(),
				x.as_mut(),
				Par::Seq,
				auto_params::<T>(),
			),
			Err(SylvesterError::NoConvergence)
		);
		assert!(same_bits(x.as_ref(), sentinel.as_ref()));

		let mut q_bad = q_ok.clone();
		q_bad[(0, 2)] = T::make(bad, 0.0);
		let mut x = sentinel.clone();
		assert_eq!(
			run_lyapunov_hermitian::<T>(
				a_ok.as_ref(),
				q_bad.as_ref(),
				x.as_mut(),
				Par::Seq,
				auto_params::<T>(),
			),
			Err(SylvesterError::NoConvergence)
		);
		assert!(same_bits(x.as_ref(), sentinel.as_ref()));
	}

	// Representable overflow guard (`scale < 1` rescaled back internally)
	let a11 = 2f64.powi(-8);
	let c = overflowing_rhs::<T>(1, 1);
	let a = embed::<T>(&[&[a11]]);
	let q = embed::<T>(&[&[c]]);
	let mut x = Mat::<T>::zeros(1, 1);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x.as_ref(), "lyap_herm rescaled 1x1");
	let want = c / (2.0 * a11);
	assert!(
		(x[(0, 0)].parts().0 - want).abs() <= 4.0 * T::EPS * want,
		"1x1 rescaled: got {:?}, want {want:e}",
		x[(0, 0)].parts()
	);

	// Unrepresentable overflow -> Err(NoConvergence)
	let a_small = embed::<T>(&[&[2f64.powi(-8)]]);
	let q_huge = embed::<T>(&[&[T::MAX / 4.0]]);
	let mut x = Mat::<T>::zeros(1, 1);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a_small.as_ref(),
			q_huge.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Err(SylvesterError::NoConvergence)
	);

	// Regression for the `2*t` coefficient overflow (#325 review): a
	// diagonal `t` above `MAX/2` used to form `2*t = inf` and return 0
	// instead of `c/(2t) = -1/2`.
	let t_big = -0.75 * T::MAX;
	let q_half = 0.75 * T::MAX;
	let a = embed::<T>(&[&[t_big]]);
	let q = embed::<T>(&[&[q_half]]);
	let mut x = Mat::<T>::zeros(1, 1);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x.as_ref(), "2*t overflow 1x1");
	assert!(
		(x[(0, 0)].parts().0 + 0.5).abs() <= 8.0 * T::EPS
			&& x[(0, 0)].parts().1 == 0.0,
		"2*t overflow 1x1: got {:?}, want -0.5",
		x[(0, 0)].parts()
	);

	// Off-diagonal `t_kk + t_ll` overflow (`|t| > MAX/2`) on 2x2 diagonal A.
	let a2 = embed::<T>(&[&[t_big, 0.0], &[0.0, t_big]]);
	let q2 = embed::<T>(&[&[q_half, q_half], &[q_half, q_half]]);
	let mut x2 = Mat::<T>::zeros(2, 2);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a2.as_ref(),
			q2.as_ref(),
			x2.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x2.as_ref(), "t_kk+t_ll overflow 2x2");
	for j in 0..2 {
		for i in 0..2 {
			let (re, im) = x2[(i, j)].parts();
			assert!(
				(re + 0.5).abs() <= 8.0 * T::EPS && im.abs() <= 8.0 * T::EPS,
				"t_kk+t_ll overflow 2x2 at ({i},{j}): got ({re:e}, {im:e}), \
				 want -0.5"
			);
		}
	}

	// Regression for the doubled accumulated RHS (#325 review):
	// `t01*y01 + y01*t10 = 2*q01` used to overflow when `2*q01 > MAX`,
	// although `X = [[-q01, -q01/2], [-q01/2, 0]]` is representable.
	let qbig = 0.75 * T::MAX;
	let a = embed::<T>(&[&[-1.0, 2.0], &[0.0, -1.0]]);
	let q = embed::<T>(&[&[0.0, qbig], &[qbig, 0.0]]);
	let mut x = Mat::<T>::zeros(2, 2);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x.as_ref(), "doubled RHS 2x2");
	let tol = 16.0 * T::EPS * qbig.abs();
	for (got, want) in [
		(x[(0, 0)].parts(), -qbig),
		(x[(0, 1)].parts(), -0.5 * qbig),
		(x[(1, 0)].parts(), -0.5 * qbig),
		(x[(1, 1)].parts(), 0.0),
	] {
		assert!(
			(got.0 - want).abs() <= tol && got.1.abs() <= tol,
			"doubled RHS 2x2: got ({:e}, {:e}), want {want:e}",
			got.0,
			got.1
		);
	}

	// Regression for the elimination overflow (#325 review): the third
	// pivot update used to reach about 1.33*q before the post-hoc scaling.
	// `X = -q/2 I` is representable for a `t` with the 2x2 block
	// `[[-1, 1], [-1, -1]]`.
	let qdiag = 0.9 * T::MAX;
	let a = embed::<T>(&[&[-1.0, 1.0], &[-1.0, -1.0]]);
	let q = embed::<T>(&[&[qdiag, 0.0], &[0.0, qdiag]]);
	let mut x = Mat::<T>::zeros(2, 2);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x.as_ref(), "elimination overflow 2x2");
	let want = -0.5 * qdiag;
	let tol = 32.0 * T::EPS * qdiag.abs();
	for i in 0..2 {
		for j in 0..2 {
			let (got, im) = x[(i, j)].parts();
			let target = if i == j { want } else { 0.0 };
			assert!(
				(got - target).abs() <= tol && im.abs() <= tol,
				"elimination overflow 2x2: X[{i},{j}] = ({got:e}, {im:e}), \
				 want {target:e}"
			);
		}
	}

	// Regression: 2x2 real Schur block with `|t| > MAX/2` in `solve_sym_2x2`.
	let big_half = if T::MAX > 1e100 { 1.0e308 } else { 2.0e38 };
	let a = embed::<T>(&[&[-big_half, big_half], &[-big_half, -big_half]]);
	let q = embed::<T>(&[&[big_half, 0.0], &[0.0, big_half]]);
	let mut x = Mat::<T>::zeros(2, 2);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x.as_ref(), "2x2 Schur |t|>MAX/2");
	for i in 0..2 {
		for j in 0..2 {
			let (re, im) = x[(i, j)].parts();
			let target = if i == j { -0.5 } else { 0.0 };
			assert!(
				(re - target).abs() <= 16.0 * T::EPS
					&& im.abs() <= 16.0 * T::EPS,
				"2x2 Schur |t|>MAX/2 at ({i},{j}): got ({re:e}, {im:e}), want \
				 {target:e}"
			);
		}
	}

	// Regression for pre-guard product overflow (#409 review):
	// `A = [[-2, 8], [0, -2]]`, `Q = [[0, 1e308], [1e308, 0]]` (scaled for
	// f32/c32) has exact `X[0,1] = -0.25*q`, `X[0,0] = -q`; `8 * X[0,1]`
	// overflows unless scaled before the multiplication/accumulation.
	let q_prod = if T::MAX > 1e100 { 1.0e308 } else { 2.0e38 };
	let a = embed::<T>(&[&[-2.0, 8.0], &[0.0, -2.0]]);
	let q = embed::<T>(&[&[0.0, q_prod], &[q_prod, 0.0]]);
	let mut x = Mat::<T>::zeros(2, 2);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x.as_ref(), "product overflow 2x2");
	let tol = 16.0 * T::EPS * q_prod;
	for (got, want) in [
		(x[(0, 0)].parts(), -q_prod),
		(x[(0, 1)].parts(), -0.25 * q_prod),
		(x[(1, 0)].parts(), -0.25 * q_prod),
		(x[(1, 1)].parts(), 0.0),
	] {
		assert!(
			(got.0 - want).abs() <= tol && got.1.abs() <= tol,
			"product overflow 2x2: got ({:e}, {:e}), want {want:e}",
			got.0,
			got.1
		);
	}

	// Regression for pre-guard product overflow into a 2x2 real Schur block:
	// `16 * X[0,2] = -3.2*q_prod` overflows before summing, while `X` is
	// representable (`X[0,0] = -q_prod`, `X[0,1] = 0.6*q_prod`,
	// `X[1,1] = -0.6*q_prod`, `X[0,2] = -0.2*q_prod`, `X[1,2] = 0.1*q_prod`).
	let a3 = embed::<T>(&[
		&[-2.0, 2.0, 16.0],
		&[-2.0, -2.0, 0.0],
		&[0.0, 0.0, -2.0],
	]);
	let q3 = embed::<T>(&[
		&[0.0, 0.0, q_prod],
		&[0.0, 0.0, 0.0],
		&[q_prod, 0.0, 0.0],
	]);
	let mut x3 = Mat::<T>::zeros(3, 3);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a3.as_ref(),
			q3.as_ref(),
			x3.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x3.as_ref(), "product overflow 3x3 2x2-block");
	let want3 = [
		[-q_prod, 0.6 * q_prod, -0.2 * q_prod],
		[0.6 * q_prod, -0.6 * q_prod, 0.1 * q_prod],
		[-0.2 * q_prod, 0.1 * q_prod, 0.0],
	];
	let tol3 = 64.0 * T::EPS * q_prod;
	for i in 0..3 {
		for j in 0..3 {
			let (re, im) = x3[(i, j)].parts();
			assert!(
				(re - want3[i][j]).abs() <= tol3 && im.abs() <= tol3,
				"product overflow 3x3 at ({i},{j}): got ({re:e}, {im:e}), \
				 want {:e}",
				want3[i][j]
			);
		}
	}

	// Regression for subnormal RHS preservation (#409 review):
	// For f64/c64: `A = [[-2^-500]]`, `Q = [[2^-1074]]` -> exact
	// `X = [[-2^-575]]` (unconditional `c * 0.5` would flush `Q` to 0).
	// Also covers 2x2 real Schur diagonal and 2x2 off-diagonal subnormal RHS.
	let (a_sub, q_sub, want_sub) = if T::MAX > 1e100 {
		(-2.0f64.powi(-500), f64::from_bits(1), -2.0f64.powi(-575))
	} else {
		(
			-2.0f64.powi(-60),
			f32::from_bits(1) as f64,
			-2.0f64.powi(-90),
		)
	};
	let tol_sub = 8.0 * T::EPS * want_sub.abs();

	let a_s1 = embed::<T>(&[&[a_sub]]);
	let q_s1 = embed::<T>(&[&[q_sub]]);
	let mut x_s1 = Mat::<T>::zeros(1, 1);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a_s1.as_ref(),
			q_s1.as_ref(),
			x_s1.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x_s1.as_ref(), "subnormal RHS 1x1");
	let (re, im) = x_s1[(0, 0)].parts();
	assert!(
		(re - want_sub).abs() <= tol_sub && im == 0.0,
		"subnormal RHS 1x1: got ({re:e}, {im:e}), want {want_sub:e}"
	);

	if T::IS_REAL {
		let a_s2 = embed::<T>(&[&[a_sub, -a_sub], &[a_sub, a_sub]]);
		let q_s2 = embed::<T>(&[&[q_sub, 0.0], &[0.0, q_sub]]);
		let mut x_s2 = Mat::<T>::zeros(2, 2);
		assert_eq!(
			run_lyapunov_hermitian::<T>(
				a_s2.as_ref(),
				q_s2.as_ref(),
				x_s2.as_mut(),
				Par::Seq,
				auto_params::<T>(),
			),
			Ok(())
		);
		assert_bit_hermitian(x_s2.as_ref(), "subnormal RHS 2x2 Schur");
		for i in 0..2 {
			for j in 0..2 {
				let (re, im) = x_s2[(i, j)].parts();
				let target = if i == j { want_sub } else { 0.0 };
				assert!(
					(re - target).abs() <= tol_sub && im.abs() <= tol_sub,
					"subnormal RHS 2x2 Schur at ({i},{j}): got ({re:e}, \
					 {im:e}), want {target:e}"
				);
			}
		}
	}

	let a_so = embed::<T>(&[&[a_sub, 0.0], &[0.0, a_sub]]);
	let q_so = embed::<T>(&[&[0.0, q_sub], &[q_sub, 0.0]]);
	let mut x_so = Mat::<T>::zeros(2, 2);
	assert_eq!(
		run_lyapunov_hermitian::<T>(
			a_so.as_ref(),
			q_so.as_ref(),
			x_so.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		),
		Ok(())
	);
	assert_bit_hermitian(x_so.as_ref(), "subnormal RHS 2x2 offdiag");
	for i in 0..2 {
		for j in 0..2 {
			let (re, im) = x_so[(i, j)].parts();
			let target = if i != j { want_sub } else { 0.0 };
			assert!(
				(re - target).abs() <= tol_sub && im.abs() <= tol_sub,
				"subnormal RHS 2x2 offdiag at ({i},{j}): got ({re:e}, {im:e}), \
				 want {target:e}"
			);
		}
	}
}
#[test]
fn p26_lyapunov_hermitian_error_and_scaling_contract() {
	each!(p26());
	// Extreme power-of-two scaling (as in P24)
	fn scaled<T: Scalar>(exps: &[i32]) {
		let n = 6;
		let a0 = hurwitz::<T>(n, 114);
		let q0 = hermitian::<T>(n, 115);
		for &exp in exps {
			let s = 2.0f64.powi(exp);
			let scale = |m: &Mat<T>| {
				Mat::<T>::from_fn(n, n, |i, j| {
					let (re, im) = m[(i, j)].parts();
					T::make(re * s, im * s)
				})
			};
			let a = scale(&a0);
			let q = scale(&q0);
			let x = lyap_herm(&a, &q);
			let tag = format!("scaled lyap_herm s=2^{exp}");
			assert_bit_hermitian(x.as_ref(), &tag);
			assert_residual(
				a0.as_ref(),
				adj(a0.as_ref()).as_ref(),
				x.as_ref(),
				q0.as_ref(),
				&tag,
			);
		}
	}
	scaled::<f64>(&[-960, -500, 500, 960]);
	scaled::<c64>(&[-960, -500, 500, 960]);
	scaled::<f32>(&[-90, -50, 50, 90]);
	scaled::<c32>(&[-90, -50, 50, 90]);
}

/// P27: strided/row-major views, NaN-poisoned reused output, exact scratch
/// query, and `Par::Seq` vs `Par::Team` (2 and 4 threads, bitwise reproducible
/// at fixed width) for `continuous_lyapunov_hermitian`.
fn p27<T: Scalar>() {
	let n = 9;
	let a = hurwitz::<T>(n, 121);
	let q = hermitian::<T>(n, 122);
	let reference = lyap_herm(&a, &q);
	assert_bit_hermitian(reference.as_ref(), "lyap_herm ref");

	// Reused output poisoned with NaN / infinity / previous solution
	let previous = lyap_herm(&a, &hermitian::<T>(n, 123));
	for (label, mut x) in [
		("NaN", Mat::<T>::full(n, n, T::make(f64::NAN, f64::NAN))),
		("previous", previous),
		(
			"inf",
			Mat::<T>::full(n, n, T::make(f64::INFINITY, f64::NAN)),
		),
	] {
		run_lyapunov_hermitian::<T>(
			a.as_ref(),
			q.as_ref(),
			x.as_mut(),
			Par::Seq,
			auto_params::<T>(),
		)
		.unwrap();
		assert_bit_hermitian(x.as_ref(), label);
		assert!(
			same_bits(x.as_ref(), reference.as_ref()),
			"lyap_herm reused output ({label}) differs from fresh X"
		);
	}

	// Row-major and submatrix views with sentinel guards
	let a_rm = adj_t(&a);
	let q_rm = adj_t(&q);
	let mut big_x = Mat::<T>::full(n + 3, n + 4, T::make(f64::NAN, f64::NAN));
	run_lyapunov_hermitian::<T>(
		a_rm.as_ref().transpose(),
		q_rm.as_ref().transpose(),
		big_x.as_mut().submatrix_mut(1, 2, n, n),
		Par::Seq,
		auto_params::<T>(),
	)
	.unwrap();
	let got = big_x.as_ref().submatrix(1, 2, n, n).to_owned();
	assert_bit_hermitian(got.as_ref(), "lyap_herm strided");
	assert_close(got.as_ref(), reference.as_ref(), n, "lyap_herm strided");
	for j in 0..big_x.ncols() {
		for i in 0..big_x.nrows() {
			let inside = (1..1 + n).contains(&i) && (2..2 + n).contains(&j);
			assert!(
				inside || is_nan(&big_x[(i, j)]),
				"lyap_herm strided: guard ({i}, {j}) overwritten"
			);
		}
	}

	// Exact scratch query for n = 0
	assert_eq!(
		continuous_lyapunov_hermitian_scratch::<T>(
			0,
			ParShape::Seq,
			auto_params::<T>().into(),
		),
		colmat::dyn_stack::StackReq::EMPTY
	);

	// Par::Seq vs Par::Team on multi-tile problem
	#[cfg(feature = "threadteam")]
	{
		let n = 60;
		let a = hurwitz::<T>(n, 124);
		let q = hermitian::<T>(n, 125);
		let mut params = auto_params::<T>();
		params.trsyl.method = TrsylMethod::Blocked;
		params.trsyl.block_size = 16;
		let go = |par: Par<'_>| {
			let mut x = Mat::<T>::zeros(n, n);
			run_lyapunov_hermitian::<T>(
				a.as_ref(),
				q.as_ref(),
				x.as_mut(),
				par,
				params,
			)
			.unwrap();
			assert_bit_hermitian(x.as_ref(), "lyap_herm team");
			x
		};
		let seq = go(Par::Seq);
		let t2 = colmat::team::with_team(2, go);
		let t4a = colmat::team::with_team(4, go);
		let t4b = colmat::team::with_team(4, go);
		assert_close(t2.as_ref(), seq.as_ref(), n, "lyap_herm team 2");
		assert_close(t4a.as_ref(), seq.as_ref(), n, "lyap_herm team 4");
		assert!(
			same_bits(t4a.as_ref(), t4b.as_ref()),
			"lyap_herm: two runs at width 4 differ"
		);
	}
}
#[test]
fn p27_lyapunov_hermitian_views_reuse_scratch_and_team() {
	each!(p27());
}

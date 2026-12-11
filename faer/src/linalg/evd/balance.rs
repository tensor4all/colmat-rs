use super::*;
use crate::assert;
use crate::perm::{swap_cols_idx, swap_rows_idx};

/// Balancing failed because the input contains a nonfinite entry.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::Par;
/// use colmat::linalg::evd::*;
/// let mut a = colmat::mat![[f64::NAN]];
/// let mut mem = MemBuffer::new(balance_scratch());
/// assert_eq!(
///     balance_in_place(
///         a.as_mut(),
///         &mut [0],
///         &mut [1.0],
///         Par::Seq,
///         MemStack::new(&mut mem)
///     ),
///     Err(BalanceError::NonFiniteInput)
/// );
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BalanceError {
	/// NaN or infinity in the input; the matrix is unchanged.
	NonFiniteInput,
}
impl core::fmt::Display for BalanceError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NonFiniteInput => {
				f.write_str("balancing input contains NaN or infinity")
			},
		}
	}
}
impl core::error::Error for BalanceError {}

/// Which parts of the balancing to run, like the `job` argument of LAPACK's `xGEBAL`.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::Par;
/// use colmat::linalg::evd::*;
/// let a = colmat::mat![[1.0f64, 1024.0], [1.0 / 1024.0, 2.0]];
/// // scaling alone leaves the permutation at the identity
/// let (mut perm, mut scale) = ([0; 2], [0.0; 2]);
/// let mut mem = MemBuffer::new(balance_scratch());
/// balance_in_place_with(
///     a.cloned().as_mut(),
///     &mut perm,
///     &mut scale,
///     BalanceJob::Scale,
///     Par::Seq,
///     MemStack::new(&mut mem),
/// )
/// .unwrap();
/// assert_eq!(perm, [0, 1]);
/// assert_ne!(scale, [1.0, 1.0]);
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BalanceJob {
	/// neither permute nor scale (`xGEBAL` job `N`)
	None,
	/// permute only (`xGEBAL` job `P`)
	Permute,
	/// scale only (`xGEBAL` job `S`)
	Scale,
	/// permute and scale (`xGEBAL` job `B`), what [`balance_in_place`] does
	Both,
}

/// Workspace for [`balance_in_place`]; all metadata is supplied by the caller.
///
/// # Examples
/// ```
/// assert_eq!(colmat::linalg::evd::balance_scratch().size_bytes(), 0);
/// ```
pub fn balance_scratch() -> StackReq {
	StackReq::EMPTY
}

/// Permutes and balances a square matrix in place, like `xGEBAL(job=B)`.
/// Returns the zero-based, half-open active range `ilo..ihi`. Outside this
/// range the permutation isolates eigenvalues in triangular blocks.
///
/// On return `b[i,j] = a[perm[i],perm[j]] * scale[j] / scale[i]`:
/// `perm[i]` is the original index now at row/column `i`, and `scale` holds
/// positive powers of two (one outside the active range). Scaling is accepted
/// only if it reduces the sum of the active row/column 2-norms (including the
/// diagonal) by at least 5%, subject to safe-range guards. This is the LAPACK
/// 3.5+ criterion, rather than the older 1-norm rule.
///
/// Use [`balance_eigenvectors_in_place`] for right eigenvectors. For a matrix
/// function such as `exp`, undo by `f(a)[perm[i],perm[j]] =
/// scale[i] * f(b)[i,j] / scale[j]`. Powers of two introduce no rounding when
/// the scaled values stay normal; underflow can prevent bit-for-bit recovery.
///
/// # Panics
/// Panics unless `a` is square and both metadata slices have length `n`.
///
/// # Errors
/// Returns [`BalanceError::NonFiniteInput`] before modifying any output if an
/// entry is NaN or infinite.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::Par;
/// use colmat::linalg::evd::*;
/// let mut a = colmat::mat![[1.0f64, 1024.0], [1.0 / 1024.0, 2.0]];
/// let (mut perm, mut scale) = ([0; 2], [0.0; 2]);
/// let mut mem = MemBuffer::new(balance_scratch());
/// let active = balance_in_place(
///     a.as_mut(),
///     &mut perm,
///     &mut scale,
///     Par::Seq,
///     MemStack::new(&mut mem),
/// )
/// .unwrap();
/// assert_eq!(active, 0..2);
/// let row = a.row(0).norm_l2();
/// let col = a.col(0).norm_l2();
/// assert!(row <= 2.0 * col && col <= 2.0 * row);
/// assert_eq!(a[(0, 1)] * scale[0] / scale[1], 1024.0);
/// ```
pub fn balance_in_place<T: ComplexField>(
	a: MatMut<'_, T>,
	perm: &mut [usize],
	scale: &mut [T::Real],
	par: Par,
	stack: &mut MemStack,
) -> Result<core::ops::Range<usize>, BalanceError> {
	balance_in_place_with(a, perm, scale, BalanceJob::Both, par, stack)
}

/// Permutes and/or scales a square matrix in place, like `xGEBAL` with the job `job`.
/// Returns the zero-based, half-open active range `ilo..ihi`. Outside this range the
/// permutation (when `job` includes it) isolates eigenvalues in triangular blocks.
///
/// [`BalanceJob::None`] returns `0..n`, leaves the matrix alone and sets the metadata to
/// the identity; [`BalanceJob::Scale`] scales without permuting (the metadata keeps the
/// identity permutation) and also returns `0..n`; [`BalanceJob::Permute`] and
/// [`BalanceJob::Both`] return the isolated range.
///
/// On return `b[i,j] = a[perm[i],perm[j]] * scale[j] / scale[i]`:
/// `perm[i]` is the original index now at row/column `i`, and `scale` holds
/// positive powers of two (one outside the active range). Scaling is accepted
/// only if it reduces the sum of the active row/column 2-norms (including the
/// diagonal) by at least 5%, subject to safe-range guards. This is the LAPACK
/// 3.5+ criterion, rather than the older 1-norm rule.
///
/// Use [`balance_eigenvectors_in_place`] for right eigenvectors. For a matrix
/// function such as `exp`, undo by `f(a)[perm[i],perm[j]] =
/// scale[i] * f(b)[i,j] / scale[j]`. Powers of two introduce no rounding when
/// the scaled values stay normal; underflow can prevent bit-for-bit recovery.
///
/// # Panics
/// Panics unless `a` is square and both metadata slices have length `n`.
///
/// # Errors
/// Returns [`BalanceError::NonFiniteInput`] before modifying any output if an
/// entry is NaN or infinite, whatever `job` is.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::Par;
/// use colmat::linalg::evd::*;
/// let mut a = colmat::mat![[1.0f64, 1024.0], [1.0 / 1024.0, 2.0]];
/// let original = a.clone();
/// let (mut perm, mut scale) = ([0; 2], [0.0; 2]);
/// let mut mem = MemBuffer::new(balance_scratch());
/// // permute only: the entries move, the scales stay one
/// let active = balance_in_place_with(
///     a.as_mut(),
///     &mut perm,
///     &mut scale,
///     BalanceJob::Permute,
///     Par::Seq,
///     MemStack::new(&mut mem),
/// )
/// .unwrap();
/// assert_eq!(active, 0..2);
/// assert_eq!(scale, [1.0, 1.0]);
/// for i in 0..2 {
///     for j in 0..2 {
///         assert_eq!(a[(i, j)], original[(perm[i], perm[j])]);
///     }
/// }
/// ```
pub fn balance_in_place_with<T: ComplexField>(
	mut a: MatMut<'_, T>,
	perm: &mut [usize],
	scale: &mut [T::Real],
	job: BalanceJob,
	_par: Par,
	_stack: &mut MemStack,
) -> Result<core::ops::Range<usize>, BalanceError> {
	let n = a.nrows();
	assert!(a.ncols() == n && perm.len() == n && scale.len() == n);
	if !a.is_all_finite() {
		return Err(BalanceError::NonFiniteInput);
	}
	for i in 0..n {
		perm[i] = i;
		scale[i] = one();
	}
	let mut lo = 0;
	let mut hi = n;
	// `N` and `S` do not isolate: the active range is the whole matrix (`xGEBAL` sets
	// `ilo = 1`, `ihi = n` unless the job permutes).
	let permute = matches!(job, BalanceJob::Permute | BalanceJob::Both);
	let rescale = matches!(job, BalanceJob::Scale | BalanceJob::Both);
	if permute {
		loop {
			let row = (lo..hi)
				.rev()
				.find(|&i| (lo..hi).all(|j| i == j || a[(i, j)] == zero()));
			if let Some(i) = row {
				hi -= 1;
				swap_rows_idx(a.rb_mut(), i, hi);
				swap_cols_idx(a.rb_mut(), i, hi);
				perm.swap(i, hi);
				continue;
			}
			let col = (lo..hi)
				.find(|&j| (lo..hi).all(|i| i == j || a[(i, j)] == zero()));
			if let Some(j) = col {
				swap_rows_idx(a.rb_mut(), j, lo);
				swap_cols_idx(a.rb_mut(), j, lo);
				perm.swap(j, lo);
				lo += 1;
				continue;
			}
			break;
		}
	}
	if rescale {
		scale_active(a, scale, lo, hi);
	}
	Ok(lo..hi)
}

/// The scaling step of [`balance_in_place_with`] on the active range `lo..hi` of
/// `a`, whose `scale` entries are one on entry.
fn scale_active<T: ComplexField>(
	mut a: MatMut<'_, T>,
	scale: &mut [T::Real],
	lo: usize,
	hi: usize,
) {
	let n = a.nrows();
	// Own implementation of Parlett-Reinsch balancing (Numer. Math. 13,
	// 293-304, 1969), using the 2-norm convergence rule of LAPACK >= 3.5
	// xGEBAL (James-Langou-Lowery, arXiv:1401.5766). No LAPACK source is
	// copied.
	let two = from_f64::<T::Real>(2.0);
	let half = from_f64::<T::Real>(0.5);
	let factor = from_f64::<T::Real>(0.95);
	let small = min_positive::<T::Real>() / eps::<T::Real>();
	let large = small.recip();
	loop {
		let mut changed = false;
		for i in lo..hi {
			let mut c = zero::<T::Real>();
			let mut r = zero::<T::Real>();
			for j in lo..hi {
				c = c.hypot(a[(j, i)].abs());
				r = r.hypot(a[(i, j)].abs());
			}
			if c == zero() || r == zero() || !c.is_finite() || !r.is_finite() {
				continue;
			}
			let mut ca = zero::<T::Real>();
			let mut ra = zero::<T::Real>();
			for j in 0..n {
				ca = ca.fmax(a[(j, i)].abs());
				ra = ra.fmax(a[(i, j)].abs());
			}
			let original = c.mul_pow2(half.copy()) + r.mul_pow2(half.copy());
			let mut f = one::<T::Real>();
			while c < r.mul_pow2(half.copy())
				&& c < large.mul_pow2(half.copy())
				&& ca < large.mul_pow2(half.copy())
				&& r > &small * &two
				&& ra > &small * &two
				&& f < large.mul_pow2(half.copy())
			{
				c *= &two;
				r *= &half;
				ca *= &two;
				ra *= &half;
				f *= &two;
			}
			while r <= c.mul_pow2(half.copy())
				&& r < large.mul_pow2(half.copy())
				&& ra < large.mul_pow2(half.copy())
				&& c > &small * &two
				&& ca > &small * &two
				&& f > &small * &two
			{
				c *= &half;
				r *= &two;
				ca *= &half;
				ra *= &two;
				f *= &half;
			}
			if c.mul_pow2(half.copy()) + r.mul_pow2(half.copy())
				>= &factor * &original
			{
				continue;
			}
			if (f < one() && scale[i] < &small / &f)
				|| (f > one() && scale[i] > &large / &f)
			{
				continue;
			}
			scale[i] *= &f;
			let inv = f.recip();
			for j in 0..n {
				if j != i {
					a[(i, j)] = a[(i, j)].mul_pow2(inv.copy());
					a[(j, i)] = a[(j, i)].mul_pow2(f.copy());
				}
			}
			changed = true;
		}
		if !changed {
			break;
		}
	}
}

/// Workspace of [`balance_counted`]: the two count arrays of the permutation
/// search.
pub(super) fn balance_counted_scratch(dim: usize) -> StackReq {
	StackReq::new::<usize>(dim).and(StackReq::new::<usize>(dim))
}

/// [`balance_in_place_with`] for the drivers: the same output (matrix, `perm`,
/// `scale` and range, for every `job`), with a permutation search that is O(n²)
/// in the worst case. The search of [`balance_in_place_with`] rescans the rows
/// and columns of the active range after every isolation, which is O(n³) on
/// some triangular inputs (a lower bidiagonal matrix reads ~n³/6 entries); here
/// the off-diagonal nonzeros of every active row and column are counted once
/// and decremented when an index leaves the range, so each isolation costs
/// O(n). The input must be finite (the drivers check it first).
pub(super) fn balance_counted<T: ComplexField>(
	mut a: MatMut<'_, T>,
	perm: &mut [usize],
	scale: &mut [T::Real],
	job: BalanceJob,
	stack: &mut MemStack,
) -> core::ops::Range<usize> {
	let n = a.nrows();
	assert!(a.ncols() == n && perm.len() == n && scale.len() == n);
	for i in 0..n {
		perm[i] = i;
		scale[i] = one();
	}
	let mut lo = 0;
	let mut hi = n;
	let permute = matches!(job, BalanceJob::Permute | BalanceJob::Both);
	let rescale = matches!(job, BalanceJob::Scale | BalanceJob::Both);
	if permute {
		let (mut row_nnz, stack) = stack.make_with(n, |_| 0usize);
		let (mut col_nnz, _) = stack.make_with(n, |_| 0usize);
		let (lo_, hi_) =
			isolate_counted(a.rb_mut(), perm, &mut row_nnz, &mut col_nnz);
		lo = lo_;
		hi = hi_;
	}
	if rescale {
		scale_active(a, scale, lo, hi);
	}
	lo..hi
}

/// The permutation search of [`balance_counted`]. `row_nnz[i]` (`col_nnz[j]`)
/// is the number of nonzero off-diagonal entries of row `i` (column `j`) inside
/// the active range; a row (column) is isolated when its count is zero. The
/// order of the search is that of [`balance_in_place_with`]: the last isolated
/// row first, else the first isolated column, so the permutation is the same.
fn isolate_counted<T: ComplexField>(
	mut a: MatMut<'_, T>,
	perm: &mut [usize],
	row_nnz: &mut [usize],
	col_nnz: &mut [usize],
) -> (usize, usize) {
	let n = a.nrows();
	// elementary steps: matrix entries read or moved, and count entries
	// visited
	let mut cells = n * n;
	for j in 0..n {
		for i in 0..n {
			if i != j && a[(i, j)] != zero() {
				row_nnz[i] += 1;
				col_nnz[j] += 1;
			}
		}
	}
	let mut lo = 0;
	let mut hi = n;
	loop {
		cells += hi - lo;
		if let Some(i) = (lo..hi).rev().find(|&i| row_nnz[i] == 0) {
			hi -= 1;
			swap_rows_idx(a.rb_mut(), i, hi);
			swap_cols_idx(a.rb_mut(), i, hi);
			perm.swap(i, hi);
			row_nnz.swap(i, hi);
			col_nnz.swap(i, hi);
			// index `hi` leaves the range: drop its column from the row
			// counts and its row from the column counts
			for k in lo..hi {
				if a[(k, hi)] != zero() {
					row_nnz[k] -= 1;
				}
				if a[(hi, k)] != zero() {
					col_nnz[k] -= 1;
				}
			}
			cells += 4 * n + 2 * (hi - lo);
			continue;
		}
		cells += hi - lo;
		if let Some(j) = (lo..hi).find(|&j| col_nnz[j] == 0) {
			swap_rows_idx(a.rb_mut(), j, lo);
			swap_cols_idx(a.rb_mut(), j, lo);
			perm.swap(j, lo);
			row_nnz.swap(j, lo);
			col_nnz.swap(j, lo);
			for k in lo + 1..hi {
				if a[(k, lo)] != zero() {
					row_nnz[k] -= 1;
				}
				if a[(lo, k)] != zero() {
					col_nnz[k] -= 1;
				}
			}
			cells += 4 * n + 2 * (hi - lo - 1);
			lo += 1;
			continue;
		}
		break;
	}
	#[cfg(all(test, feature = "std"))]
	work_counter::add_balance(cells);
	#[cfg(not(all(test, feature = "std")))]
	let _ = cells;
	(lo, hi)
}

/// Per-thread counters of the work the EVD and Schur drivers hand to their
/// kernels, for the tests that show the O(n²) bound of a balanced triangular
/// input (tensor4all/colmat-rs#345). Only compiled for the unit tests.
#[cfg(all(test, feature = "std"))]
pub(super) mod work_counter {
	use core::cell::Cell;
	std::thread_local! {
		static BALANCE: Cell<usize> = const { Cell::new(0) };
		static KERNEL: Cell<usize> = const { Cell::new(0) };
	}
	/// Adds the elementary steps of a permutation search.
	pub fn add_balance(cells: usize) {
		BALANCE.with(|c| c.set(c.get() + cells));
	}
	/// Adds the cells of an operand handed to a dense (Hessenberg, QR,
	/// accumulation or off-block update) kernel.
	pub fn add_kernel(cells: usize) {
		KERNEL.with(|c| c.set(c.get() + cells));
	}
	/// Returns `(balance, kernel)` and resets both to zero.
	pub fn take() -> (usize, usize) {
		(
			BALANCE.with(|c| c.replace(0)),
			KERNEL.with(|c| c.replace(0)),
		)
	}
}

/// Workspace for [`balance_eigenvectors_in_place`].
///
/// # Examples
/// ```
/// let _buffer = dyn_stack::MemBuffer::new(
///     colmat::linalg::evd::balance_eigenvectors_scratch::<f64>(3),
/// );
/// ```
pub fn balance_eigenvectors_scratch<T: ComplexField>(dim: usize) -> StackReq {
	temp_mat_scratch::<T>(dim, 1)
}

/// Back-transforms columns of right eigenvectors: `x_original = P D
/// x_balanced`. Accepts any number of columns, including the real/imaginary
/// pair encoding. The columns are not renormalized. `perm` and `scale` are the
/// metadata from [`balance_in_place`].
///
/// # Panics
/// Panics on incompatible lengths, a non-permutation, a nonpositive/nonfinite
/// scale, or insufficient scratch. Metadata must describe the balanced input.
///
/// # Examples
/// ```
/// use dyn_stack::{MemBuffer, MemStack};
/// use colmat::Par;
/// use colmat::linalg::evd::*;
/// let mut x = colmat::mat![[1.0f64], [2.0]];
/// let mut mem = MemBuffer::new(balance_eigenvectors_scratch::<f64>(2));
/// balance_eigenvectors_in_place(
///     x.as_mut(),
///     &[1, 0],
///     &[2.0, 0.5],
///     Par::Seq,
///     MemStack::new(&mut mem),
/// );
/// assert_eq!(x, colmat::mat![[1.0], [2.0]]);
/// ```
pub fn balance_eigenvectors_in_place<T: ComplexField>(
	mut x: MatMut<'_, T>,
	perm: &[usize],
	scale: &[T::Real],
	_par: Par,
	stack: &mut MemStack,
) {
	let n = x.nrows();
	assert!(perm.len() == n && scale.len() == n);
	let (mut tmp, _) = temp_mat_zeroed::<T, _, _>(n, 1, stack);
	let mut tmp = tmp.as_mat_mut().col_mut(0);
	// Use the output-sized workspace to validate the permutation once.
	for &i in perm {
		assert!(i < n && tmp[i] == zero());
		tmp[i] = one();
	}
	assert!(scale.iter().all(|s| s.is_finite() && *s > zero()));
	for j in 0..x.ncols() {
		for i in 0..n {
			tmp[perm[i]] = x[(i, j)].mul_pow2(scale[i].copy());
		}
		x.rb_mut().col_mut(j).copy_from(tmp.rb());
	}
}

#[cfg(all(test, feature = "std"))]
mod counted_tests {
	use super::*;
	use crate::assert;
	use crate::{Mat, c64};
	use dyn_stack::MemBuffer;

	fn lcg(state: &mut u64) -> u64 {
		*state = state
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		*state >> 33
	}

	/// The counted search gives the matrix, metadata and range of the scan of
	/// `balance_in_place_with`, bit for bit, for every job.
	fn same_as_scan<T: ComplexField>(a: &Mat<T>) {
		let n = a.nrows();
		for job in [
			BalanceJob::None,
			BalanceJob::Permute,
			BalanceJob::Scale,
			BalanceJob::Both,
		] {
			let mut b0 = a.clone();
			let (mut p0, mut s0) = (vec![0; n], vec![zero::<T::Real>(); n]);
			let r0 = balance_in_place_with(
				b0.as_mut(),
				&mut p0,
				&mut s0,
				job,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(balance_scratch())),
			)
			.unwrap();
			let mut b1 = a.clone();
			let (mut p1, mut s1) = (vec![0; n], vec![zero::<T::Real>(); n]);
			let r1 = balance_counted(
				b1.as_mut(),
				&mut p1,
				&mut s1,
				job,
				MemStack::new(&mut MemBuffer::new(balance_counted_scratch(n))),
			);
			assert!(r0 == r1);
			assert!(p0 == p1);
			assert!(s0 == s1);
			assert!(b0 == b1);
		}
	}

	#[test]
	fn counted_search_matches_scan() {
		let mut state = 0x345u64;
		for n in [0usize, 1, 2, 3, 5, 8, 13, 24] {
			for density in [0u64, 5, 15, 40, 70, 100] {
				for _ in 0..4 {
					let a = Mat::<f64>::from_fn(n, n, |_, _| {
						if lcg(&mut state) % 100 < density {
							(lcg(&mut state) % 2001) as f64 / 1000.0 - 1.0
						} else {
							0.0
						}
					});
					same_as_scan(&a);
					let c = Mat::<c64>::from_fn(n, n, |i, j| {
						c64::new(
							a[(i, j)],
							if i == j { 0.0 } else { a[(j, i)] },
						)
					});
					same_as_scan(&c);
				}
			}
			// permuted upper triangular and lower bidiagonal
			let mut perm: alloc::vec::Vec<usize> = (0..n).collect();
			for i in (1..n).rev() {
				perm.swap(i, lcg(&mut state) as usize % (i + 1));
			}
			let tri = Mat::<f64>::from_fn(n, n, |i, j| {
				let (i, j) = (perm[i], perm[j]);
				if i <= j { (1 + i + 2 * j) as f64 } else { 0.0 }
			});
			same_as_scan(&tri);
			let bidiag = Mat::<f64>::from_fn(n, n, |i, j| {
				if i == j || i == j + 1 {
					1.0 + i as f64
				} else {
					0.0
				}
			});
			same_as_scan(&bidiag);
		}
	}
}

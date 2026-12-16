use crate::assert;
use crate::internal_prelude::*;
use crate::utils::cost::{ParThreshold, rate};
use crate::utils::thread::with_width;
use linalg::householder::*;
use linalg::matmul::{dot, matmul};

/// width of one blocked panel: `BLOCK_SIZE` columns and rows are reduced with level-2 work
/// against deferred corrections, then the trailing block is brought up to date once with two
/// level-3 products: the block reduction of Dongarra, Hammarling and Sorensen, *Block reduction of
/// matrices to condensed forms for eigenvalue computations* (J. Comput. Appl. Math. 27, 1989), the
/// algorithm LAPACK's `dlabrd`/`dgebrd` implement. the recurrences here are derived from this
/// crate's reflector conventions, not translated from any implementation.
///
/// measured (`docs/worklogs/2026-10-23-blocked-bidiag.md`): the per-step recurrence costs grow
/// with the width while the update's cost shrinks with it, and 8 to 16 is flat at every size
/// and budget tried, with 32 and 48 slower.
const BLOCK_SIZE: usize = 16;
/// the blocked loop runs while the remaining dimension `min(m - p, n - p)` exceeds this floor;
/// the tail below it, and every input with `min(m, n) <= BLOCK_FLOOR`, keeps the unblocked
/// per-step update exactly as it was.
const BLOCK_FLOOR: usize = 128;

/// computes the layout of the workspace required to compute a matrix's
/// bidiagonalization
pub fn bidiag_in_place_scratch<T: ComplexField>(
	nrows: usize,
	ncols: usize,
	par: ParShape,
	params: Spec<BidiagParams, T>,
) -> StackReq {
	_ = par;
	_ = params;
	let tail = StackReq::all_of(&[
		temp_mat_scratch::<T>(nrows, 1),
		temp_mat_scratch::<T>(ncols, 1),
		temp_mat_scratch::<T>(ncols, 1),
		temp_mat_scratch::<T>(ncols, 1),
	]);
	// the compact-factor upgrade runs after both phases, so it shares their stack
	let upgrade = linalg::householder::upgrade_householder_factor_scratch::<T>(
		linalg::qr::no_pivoting::factor::recommended_block_size::<T>(
			nrows, ncols,
		),
		par.degree(),
	);
	let tail = StackReq::any_of(&[tail, upgrade]);
	if Ord::min(nrows, ncols) > BLOCK_FLOOR {
		// the correction matrices live through a panel and its trailing update, and are dead
		// before the tail allocates its own pair, so the two phases share the stack
		let blocked = StackReq::all_of(&[
			temp_mat_scratch::<T>(nrows, 2 * BLOCK_SIZE),
			temp_mat_scratch::<T>(ncols, 2 * BLOCK_SIZE),
			temp_mat_scratch::<T>(BLOCK_SIZE, 2),
			temp_mat_scratch::<T>(ncols, BLOCK_SIZE),
			temp_mat_scratch::<T>(ncols, 1),
		]);
		StackReq::any_of(&[blocked, tail])
	} else {
		tail
	}
}
/// bidiagonalization tuning parameters.
#[derive(Debug, Copy, Clone)]
pub struct BidiagParams {
	/// whether the compact block factors (`H_left`/`H_right`) are built at the end. The
	/// singular-value-only SVD path never reads them, and the upgrade is a serial pass over the
	/// matrix; every other caller needs the default.
	#[doc(hidden)]
	pub compute_householder_factors: bool,
	/// floor of the parallel regions: [`ParThreshold::Derived`] (the default) runs a step in
	/// parallel when its serial time pays for its two sections; [`ParThreshold::Fixed`] counts
	/// elements of the trailing block `(m-k-1)*(n-k-1)`
	pub par_threshold: ParThreshold,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}
impl<T: ComplexField> Auto<T> for BidiagParams {
	fn auto() -> Self {
		Self {
			compute_householder_factors: true,
			par_threshold: ParThreshold::Derived,
			non_exhaustive: NonExhaustive(()),
		}
	}
}
/// computes a matrix $A$'s bidiagonalization such that $A = U B V^H$
///
/// $B$ is a bidiagonal matrix stored in $A$'s diagonal and superdiagonal
///
/// $U$ is a sequence of householder reflections stored in the unit lower
/// triangular half of $A$, with the householder coefficients being stored in
/// `H_left`
///
/// $V$ is a sequence of householder reflections stored in the unit upper
/// triangular half of $A$ (excluding the diagonal), with the householder
/// coefficients being stored in `H_right`
pub fn bidiag_in_place<T: ComplexField>(
	A: MatMut<'_, T>,
	H_left: MatMut<'_, T>,
	H_right: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<BidiagParams, T>,
) {
	let params = params.config;
	let m = A.nrows();
	let n = A.ncols();
	let size = Ord::min(m, n);
	let bl = H_left.nrows();
	let br = H_right.nrows();
	assert!(H_left.ncols() == size);
	assert!(H_right.ncols() == size.saturating_sub(1));
	let mut A = A;
	let mut Hl = H_left;
	let mut Hr = H_right;
	let mut par = par;
	// `Never` keeps the whole call sequential, the compact-factor upgrades included
	if matches!(params.par_threshold, ParThreshold::Never) {
		par = Par::Seq;
	}
	// blocked phase: whole panels while the remaining dimension clears the floor. its regions are
	// two vector products per step and one update per panel, and they run fastest when the caller
	// holds a team around the call (see the crate docs): spinning members that keep their column
	// range of the trailing block. the library takes no reservation itself; measured at n = 512,
	// 8T: 19.2 ms with the team held against 25.5 ms with members woken per region.
	let compute_factors = params.compute_householder_factors;
	let mut p = 0;
	if size > BLOCK_FLOOR {
		p = bidiag_blocked_phase(
			A.rb_mut(),
			Hl.rb_mut().row_mut(0),
			Hr.rb_mut().row_mut(0),
			par.reborrow(),
			params.par_threshold,
			stack,
			compute_factors,
		);
	}

	// unblocked tail: the trailing block is already current, so it starts with fresh local
	// indexing and no pending deferred pair
	bidiag_unblocked(
		A.rb_mut().get_mut(p.., p..),
		Hl.rb_mut().row_mut(0).get_mut(p..),
		Hr.rb_mut().row_mut(0).get_mut(p..),
		par.reborrow(),
		stack,
		params.par_threshold,
		p,
	);

	// the compact factors are only built when a caller will read them; the values-only SVD skips
	// this serial pass
	if compute_factors {
		// scratch is sized for the recommended block size; a caller's wider blocks allocate
		let scratch_ok = Ord::max(bl, br)
			<= linalg::qr::no_pivoting::factor::recommended_block_size::<T>(
				m, n,
			);
		let mut j = 0;
		while j < size {
			let bl = Ord::min(bl, size - j);
			let mut Hl = Hl.rb_mut().get_mut(..bl, j..j + bl);
			for k in 0..bl {
				Hl[(k, k)] = Hl[(0, k)].copy();
			}
			upgrade_in(
				Hl.rb_mut(),
				A.rb().get(j.., j..j + bl),
				bl,
				1,
				par.reborrow(),
				stack,
				scratch_ok,
			);
			j += bl;
		}
		if size > 0 {
			let size = size - 1;
			let A = A.rb().get(..size, 1..);
			let mut Hr = Hr.rb_mut().get_mut(.., ..size);
			let mut j = 0;
			while j < size {
				let br = Ord::min(br, size - j);
				let mut Hr = Hr.rb_mut().get_mut(..br, j..j + br);
				for k in 0..br {
					Hr[(k, k)] = Hr[(0, k)].copy();
				}
				upgrade_in(
					Hr.rb_mut(),
					A.transpose().get(j.., j..j + br),
					br,
					1,
					par.reborrow(),
					stack,
					scratch_ok,
				);
				j += br;
			}
		}
	}
}

/// one block's compact-factor upgrade, with the partials of its threaded reduction on the
/// caller's stack when the scratch was sized for them
fn upgrade_in<T: ComplexField>(
	factor: MatMut<'_, T>,
	basis: MatRef<'_, T>,
	block: usize,
	prev: usize,
	par: Par,
	stack: &mut MemStack,
	scratch_ok: bool,
) {
	if scratch_ok {
		upgrade_householder_factor_with_scratch(
			factor, basis, block, prev, par, stack,
		)
	} else {
		upgrade_householder_factor(factor, basis, block, prev, par)
	}
}

/// the blocked phase: whole panels of `BLOCK_SIZE` while the remaining dimension exceeds
/// `BLOCK_FLOOR`. returns the offset at which the unblocked tail starts.
fn bidiag_blocked_phase<T: ComplexField>(
	A: MatMut<'_, T>,
	Hl: RowMut<'_, T>,
	Hr: RowMut<'_, T>,
	mut par: Par,
	par_threshold: ParThreshold,
	stack: &mut MemStack,
	scatter: bool,
) -> usize {
	let mut A = A;
	let mut Hl = Hl;
	let mut Hr = Hr;
	let m = A.nrows();
	let n = A.ncols();
	let size = Ord::min(m, n);
	let (mut X, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(m, 2 * BLOCK_SIZE, stack) };
	let (mut Y, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n, 2 * BLOCK_SIZE, stack) };
	let (mut de, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(BLOCK_SIZE, 2, stack) };
	// the panel's reflected rows, one per column so that each row is contiguous; the correction
	// recurrences and the trailing update read them here instead of the strided rows of `A`.
	let (mut rows, stack) =
		unsafe { temp_mat_uninit::<T, _, _>(n, BLOCK_SIZE, stack) };
	let (mut w, _) = unsafe { temp_mat_uninit::<T, _, _>(n, 1, stack) };
	let mut X = X.as_mat_mut();
	let mut Y = Y.as_mat_mut();
	let mut de = de.as_mat_mut();
	let mut rows = rows.as_mat_mut();
	let mut w = w.as_mat_mut();
	let mut p = 0;
	while size - p > BLOCK_FLOOR {
		// the decision is made on the full remaining area, never latched by a panel. It is the
		// floor of the panel only: the panel's own products choose their widths, so a paying
		// panel keeps the whole `par` rather than capping them at this estimate's width
		let width = par_threshold.region_width::<T>(
			&par,
			(m - p) * (n - p),
			rate::bidiag(),
			2,
		);
		let width = if width > 1 { par.degree() } else { 1 };
		with_width(par.reborrow(), width, |par| {
			bidiag_blocked_panel(
				A.rb_mut().get_mut(p.., p..),
				Hl.rb_mut().get_mut(p..p + BLOCK_SIZE),
				Hr.rb_mut().get_mut(p..p + BLOCK_SIZE),
				X.rb_mut().get_mut(p.., ..),
				Y.rb_mut().get_mut(p.., ..),
				de.rb_mut(),
				rows.rb_mut().get_mut(p.., ..),
				w.rb_mut().col_mut(0).get_mut(p..),
				scatter,
				par,
			);
		});
		p += BLOCK_SIZE;
	}
	p
}

#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
/// reduces the first `ib` columns and rows of `A` (`ib = X.ncols() / 2`), then updates the trailing
/// block `A[ib.., ib..]` once with a level-3 product of width `2 ib`.
///
/// conventions, the ones the rest of this file uses: the left reflector of step `i` is the column
/// `u_i = A[i.., i]` with unit head and `H_i = I - u_i u_i^H / tl_i`; the right one is the row
/// `r_i = A[i, i + 1..]` with unit head and `G_i = I - r_i^H r_i / tr_i`. after `ib` steps
///
/// `A_new = A - V Y^H - X R`
///
/// where `V = [u_0 .. u_ib-1]`, `Y[.., i] = A_i^H u_i / tl_i` (`A_i` is the matrix after `i`
/// full steps), `R = [r_0; ..; r_ib-1]` and `X[.., i] = A_i' r_i^H / tr_i` (`A_i'` is `A_i` after
/// the left reflection of step `i`). `Y[.., i]` is meaningful at rows `> i`, `X[.., i]` at rows
/// `> i`; the rows at or above the diagonal hold the recurrence's short temporaries, as in
/// LAPACK's `dlabrd`. the reflector heads stay `1` in `A` during the panel and the update, and
/// the diagonal and superdiagonal they replace are kept in `de` and written back at the end.
///
/// the row of each step is gathered into the contiguous `w` (length `n`) for its update, its
/// reflector and the products it is the vector of, and scattered back once: a row of `A` has a
/// stride of `m` elements, and both the vector products and the reflector norm want a contiguous
/// operand.
fn bidiag_blocked_panel<T: ComplexField>(
	A: MatMut<'_, T>,
	Hl: RowMut<'_, T>,
	Hr: RowMut<'_, T>,
	X: MatMut<'_, T>,
	Y: MatMut<'_, T>,
	de: MatMut<'_, T>,
	mut rows: MatMut<'_, T>,
	w: ColMut<'_, T>,
	scatter: bool,
	mut par: Par,
) {
	let mut A = A;
	let mut w = w;
	let mut Hl = Hl;
	let mut Hr = Hr;
	let mut X = X;
	let mut Y = Y;
	let mut de = de;
	let m = A.nrows();
	let n = A.ncols();
	let ib = X.ncols() / 2;
	assert!(all(
		Y.ncols() == 2 * ib,
		X.nrows() == m,
		Y.nrows() == n,
		Ord::min(m, n) > ib,
		Hl.ncols() == ib,
		Hr.ncols() == ib,
	));

	for i in 0..ib {
		// 1. column i, rows i.., against the corrections of the steps before it:
		//    A[i.., i] -= V[i.., ..i] Y[i, ..i]^H + X[i.., ..i] R[..i, i]
		let tl = {
			let (left, right) = A.rb_mut().split_at_col_mut(i);
			let (_, mut col) = right.col_mut(0).split_at_row_mut(i);
			if i > 0 {
				matmul(
					col.rb_mut(),
					Accum::Add,
					left.rb().get(i.., ..),
					Y.rb().row(i).get(..i).adjoint(),
					-one::<T>(),
					Par::Seq,
				);
				matmul(
					col.rb_mut(),
					Accum::Add,
					X.rb().get(i.., ..i),
					rows.rb().row(i).get(..i).transpose(),
					-one::<T>(),
					Par::Seq,
				);
			}
			// 2. left reflector
			let (mut head, tail) = col.split_at_row_mut(1);
			let head = &mut head[0];
			let HouseholderInfo { tau: tl, .. } =
				make_householder_in_place(head, tail);
			de[(i, 0)] = head.copy();
			*head = one();
			Hl[i] = tl.to_cplx();
			tl
		};
		let tl_inv = &tl.recip();

		// the values-only route on one thread streams the stored trailing block once per step
		// instead of twice: `y = A^H u` and `x = A r^H` read the same `A[i.., i+1..]`, and the
		// only part of `r` that depends on `y` is the `y` term of its own entry, so one pass
		// forms `y_j`, finishes `w_j` with it and accumulates `A[.., j] conj(w_j)` while the
		// column is in L1 (`bidiag_panel_fused_pass`). the reflector's scaling of `w` is applied
		// to the accumulated product afterwards, unless it amplifies rounding/underflow or the
		// product overflowed: then recompute with the finished, normalized reflector. the vectors
		// route and threaded products keep their two passes (tensor4all/colmat-rs#259).
		let fused = !scatter
			&& par.degree() == 1
			&& const { T::SIMD_CAPABILITIES.is_simd() }
			&& A.row_stride() == 1;

		// 3. Y[i+1.., i] = A_i[i.., i+1..]^H u_i / tl_i, with A_i expressed through the stored
		//    A and the corrections:
		//    A[i.., i+1..]^H u - Y[i+1.., ..i] (V[i.., ..i]^H u) - R[..i, i+1..]^H (X[i.., ..i]^H u)
		// The step is not parallel -- every `matmul` below is `Par::Seq` -- so the `rayon`
		// gate that used to sit here silently dropped the whole Y update from non-`rayon`
		// builds, leaving `Y[i+1.., i]` at whatever the caller's scratch held (#203).
		{
			let u = A.rb().col(i).get(i..);
			let (y_prev, y_i) = Y.rb_mut().split_at_col_mut(i);
			let (mut t, mut y) = y_i.col_mut(0).split_at_row_mut(i + 1);
			// fused: `y` starts as the corrections alone and the pass adds the product and scales
			if fused {
				if i == 0 {
					y.fill(zero());
				}
			} else {
				matmul(
					y.rb_mut(),
					Accum::Replace,
					A.rb().get(i.., i + 1..).adjoint(),
					u,
					one(),
					par.reborrow(),
				);
			}
			if i > 0 {
				let mut t = t.rb_mut().get_mut(..i);
				matmul(
					t.rb_mut(),
					Accum::Replace,
					A.rb().get(i.., ..i).adjoint(),
					u,
					one(),
					Par::Seq,
				);
				matmul(
					y.rb_mut(),
					if fused { Accum::Replace } else { Accum::Add },
					y_prev.rb().get(i + 1.., ..),
					t.rb(),
					-one::<T>(),
					Par::Seq,
				);
				matmul(
					t.rb_mut(),
					Accum::Replace,
					X.rb().get(i.., ..i).adjoint(),
					u,
					one(),
					Par::Seq,
				);
				matmul(
					y.rb_mut(),
					Accum::Add,
					rows.rb().get(i + 1.., ..i).conjugate(),
					t.rb(),
					-one::<T>(),
					Par::Seq,
				);
			}
			if !fused {
				z!(y.rb_mut()).for_each(|uz!(y)| *y = y.mul_real(tl_inv));
			}
		}

		// 4. row i, columns i+1.., after the left reflection of this step and the corrections
		//    of the steps before it, computed on the contiguous gather `w = A[i, i+1..]^T`:
		//    w -= conj(Y[i+1.., ..i+1]) V[i, ..i+1]^T + R[..i, i+1..]^T X[i, ..i]^T
		//    fused: the `conj(Y[i+1.., i])` term (`V[i, i]` is the unit head) is left to the pass,
		//    which also forms `X[i.., i] = A[i.., i+2..] conj(w[1..])` before the reflector
		let (tr, w_scale) = {
			let (left, row) = A.rb().row(i).split_at_col(i + 1);
			let mut w = w.rb_mut().get_mut(i + 1..);
			if fused {
				if i == 0 {
					w.fill(zero());
				}
			} else {
				w.copy_from(row.transpose());
			}
			let done = if fused { i } else { i + 1 };
			if done > 0 {
				matmul(
					w.rb_mut(),
					if fused { Accum::Replace } else { Accum::Add },
					Y.rb().get(i + 1.., ..done).conjugate(),
					left.get(..done).transpose(),
					-one::<T>(),
					Par::Seq,
				);
			}
			if i > 0 {
				matmul(
					w.rb_mut(),
					Accum::Add,
					rows.rb().get(i + 1.., ..i),
					X.rb().row(i).get(..i).transpose(),
					-one::<T>(),
					Par::Seq,
				);
			}
			if fused {
				bidiag_panel_fused_pass(
					A.rb().get(i.., i + 1..),
					A.rb().col(i).get(i..),
					Y.rb_mut().col_mut(i).get_mut(i + 1..),
					w.rb_mut(),
					X.rb_mut().col_mut(i).get_mut(i..),
					tl_inv,
				);
			}
			// 5. right reflector, on the gather, then scattered back into the row
			let (mut head, tail) = w.rb_mut().split_at_row_mut(1);
			let head = &mut head[0];
			let HouseholderInfo {
				tau: tr,
				head_with_beta_inv,
				..
			} = make_householder_in_place(head, tail);
			de[(i, 1)] = head.copy();
			*head = one();
			Hr[i] = tr.to_cplx();
			rows.rb_mut().col_mut(i).get_mut(i + 1..).copy_from(w.rb());
			if scatter {
				A.rb_mut()
					.row_mut(i)
					.get_mut(i + 1..)
					.transpose_mut()
					.copy_from(w.rb());
			}
			// the factor the reflector applied to the tail of `w`: none for the identity
			// reflector, which leaves the tail as it was
			let w_scale = if tr == infinity() {
				one::<T>()
			} else {
				head_with_beta_inv
			};
			(tr, w_scale)
		};
		let tr_inv = &tr.recip();

		// 6. X[i+1.., i] = A_i'[i+1.., i+1..] r_i^H / tr_i, with `r^H = conj(w)`:
		//    A[i+1.., i+1..] r^H - V[i+1.., ..i+1] (Y[i+1.., ..i+1]^H r^H) - X[i+1.., ..i] (R[..i, i+1..] r^H)
		{
			let r = w.rb().get(i + 1..).conjugate();
			let (x_prev, x_i) = X.rb_mut().split_at_col_mut(i);
			let (mut t, mut x) = x_i.col_mut(0).split_at_row_mut(i + 1);
			if fused {
				bidiag_panel_finish_product(
					A.rb().get(i + 1.., i + 1..),
					w.rb().get(i + 1..),
					x.rb_mut(),
					&w_scale,
				);
			} else {
				matmul(
					x.rb_mut(),
					Accum::Replace,
					A.rb().get(i + 1.., i + 1..),
					r,
					one(),
					par.reborrow(),
				);
			}
			matmul(
				t.rb_mut(),
				Accum::Replace,
				Y.rb().get(i + 1.., ..i + 1).adjoint(),
				r,
				one(),
				Par::Seq,
			);
			matmul(
				x.rb_mut(),
				Accum::Add,
				A.rb().get(i + 1.., ..i + 1),
				t.rb(),
				-one::<T>(),
				Par::Seq,
			);
			if i > 0 {
				let mut t = t.rb_mut().get_mut(..i);
				matmul(
					t.rb_mut(),
					Accum::Replace,
					rows.rb().get(i + 1.., ..i).transpose(),
					r,
					one(),
					Par::Seq,
				);
				matmul(
					x.rb_mut(),
					Accum::Add,
					x_prev.rb().get(i + 1.., ..),
					t.rb(),
					-one::<T>(),
					Par::Seq,
				);
			}
			z!(x.rb_mut()).for_each(|uz!(x)| *x = x.mul_real(tr_inv));
		}
	}

	// trailing update, once per panel: A[ib.., ib..] -= V[ib.., ..] Y[ib.., ..]^H + X[ib.., ..] R[.., ib..]
	{
		let (_, bot) = A.rb_mut().split_at_row_mut(ib);
		let (v, mut a22) = bot.split_at_col_mut(ib);
		// One product of width `2 ib` instead of two of width `ib`: `W = [V | X]` and
		// `Z = [R^H | Y]` are assembled in the second half of the correction storage, so the
		// trailing block is read and written once per panel instead of twice.
		let mut x_full = X.rb_mut().get_mut(ib.., ..);
		let (_, mut v_slot) = x_full.rb_mut().split_at_col_mut(ib);
		v_slot.copy_from(v.rb());
		let mut y_full = Y.rb_mut().get_mut(ib.., ..);
		let (mut z_head, mut z_tail) = y_full.rb_mut().split_at_col_mut(ib);
		z_tail.copy_from(z_head.rb());
		let top_h = rows.rb().get(ib.., ..ib);
		z_head.copy_from(top_h.rb().conjugate());
		matmul(
			a22.rb_mut(),
			Accum::Add,
			X.rb().get(ib.., ..),
			Y.rb().get(ib.., ..).adjoint(),
			-one::<T>(),
			par.reborrow(),
		);
	}
	// the heads were 1 for the products; put the bidiagonal back
	for i in 0..ib {
		A[(i, i)] = de[(i, 0)].copy();
		A[(i, i + 1)] = de[(i, 1)].copy();
	}
}

#[cfg(test)]
std::thread_local! {
	/// recomputed products of this thread, for the test that pins when the fused one is kept
	static FINISH_RECOMPUTES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}
/// Finish the speculative unnormalized product with this reflector's own scale. An
/// amplifying scale can expose products already lost to underflow; a non-finite
/// accumulator can have overflowed before normalization. Recompute those products
/// from the finished reflector rather than trying to repair lost information.
///
/// Underflow costs each of the `ncols` terms at most `min_positive * eps` (absolute, the
/// spacing of the subnormals), so after the amplification by `|s|` the error is below
/// `eps * max |x|` unless the finished product is itself as small as
/// `|s| * ncols * min_positive`; only then is it recomputed (with headroom 4 for `abs1` and the
/// two real products of a complex term). An amplifying scale is the common case -- it is any
/// reflected row of norm below one, about nine steps in ten of a values-only SVD of a matrix with
/// entries in `[-0.5, 0.5]` at `n = 1024` -- and the unconditional recompute it used to trigger
/// was a second pass over the trailing block in each of them (tensor4all/colmat-rs#259).
fn bidiag_panel_finish_product<T: ComplexField>(
	B: MatRef<'_, T>,
	w: ColRef<'_, T>,
	mut x: ColMut<'_, T>,
	w_scale: &T,
) {
	let s_abs = w_scale.abs();
	let amplifies = s_abs > one::<T::Real>();
	let s = w_scale.conj();
	let mut recompute = false;
	let mut max = zero::<T::Real>();
	z!(x.rb_mut(), B.col(0)).for_each(|uz!(x, a)| {
		recompute |= !x.is_finite();
		*x = &s * &*x + a;
		recompute |= !x.is_finite();
		let abs = x.abs1();
		if abs > max {
			max = abs;
		}
	});
	if amplifies && !recompute {
		let floor = s_abs
			* from_f64::<T::Real>(4.0 * B.ncols() as f64)
			* min_positive::<T::Real>();
		// `max` is finite here: a non-finite entry has already asked for the recompute
		recompute = max < floor;
	}
	#[cfg(test)]
	if recompute {
		FINISH_RECOMPUTES.with(|c| c.set(c.get() + 1));
	}
	if recompute {
		matmul(x, Accum::Replace, B, w.conjugate(), one(), Par::Seq);
	}
}

/// one pass over the stored trailing block of a blocked panel step, for the values-only route
/// on one thread (`bidiag_blocked_panel`). for each column `j` of `B = A[i.., i+1..]`:
///
/// `y_j = (y_j + B[.., j]^H u) * tl_inv`, `w_j = (w_j + B[0, j]) - conj(y_j)`, and for `j > 0`
/// `acc += B[.., j] conj(w_j)`,
///
/// so that `B` is read from memory once for both products of the step and the strided row gather
/// of `B[0, ..]` is absorbed into the same pass. Two columns are pipelined at a time: while the
/// dot products of columns `(j, j + 1)` stream from L2/L3, the accumulation into `acc` runs on
/// the previous pair `(j - 2, j - 1)` while those two columns stay hot in L1/L2, halving the
/// passes over `u` and `acc` and overlapping L1 axpy work with L3 miss latency. `acc` has `B`'s
/// rows; its first entry is a by-product the caller overwrites.
fn bidiag_panel_fused_pass<T: ComplexField>(
	B: MatRef<'_, T>,
	u: ColRef<'_, T>,
	y: ColMut<'_, T>,
	w: ColMut<'_, T>,
	acc: ColMut<'_, T>,
	tl_inv: &T::Real,
) {
	let mut acc = acc;
	acc.fill(zero());
	if B.ncols() == 0 || B.nrows() == 0 {
		return;
	}
	let (Some(B), Some(u), Some(y), Some(w), Some(acc)) = (
		B.try_as_col_major(),
		u.try_as_col_major(),
		y.try_as_col_major_mut(),
		w.try_as_col_major_mut(),
		acc.try_as_col_major_mut(),
	) else {
		unreachable!("the fused pass is only taken on contiguous columns")
	};
	struct Impl<'a, 'M, T: ComplexField> {
		B: MatRef<'a, T, Dim<'M>, usize, ContiguousFwd>,
		u: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		y: ColMut<'a, T, usize, ContiguousFwd>,
		w: ColMut<'a, T, usize, ContiguousFwd>,
		acc: ColMut<'a, T, Dim<'M>, ContiguousFwd>,
		tl_inv: &'a T::Real,
	}
	impl<'a, 'M, T: ComplexField> pulp::WithSimd for Impl<'a, 'M, T> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				B,
				u,
				mut y,
				mut w,
				mut acc,
				tl_inv,
			} = self;
			let m = B.nrows();
			let n = B.ncols();
			let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), m);
			let idx4 = simd.batch_indices::<4>();
			let idx2 = simd.batch_indices::<2>();
			let zero_row = m.check(0);

			// Column 0: dot product and row entry update only (not accumulated into `acc`).
			{
				let col = B.col(0);
				let mut dot = [simd.zero(); 4];
				simd_iter!(for (IDX, k) in [idx4; 4] {
					dot[IDX] = simd.conj_mul_add(
						simd.read(col, k),
						simd.read(u, k),
						dot[IDX],
					);
				});
				let d = simd
					.add(simd.add(dot[0], dot[1]), simd.add(dot[2], dot[3]));
				let y0 = (&y[0] + simd.reduce_sum(d)).mul_real(tl_inv);
				let w0 = (&w[0] + &col[zero_row]) - y0.conj();
				y[0] = y0;
				w[0] = w0;
			}
			if n == 1 {
				return;
			}
			if n == 2 {
				let col = B.col(1);
				let mut dot = [simd.zero(); 4];
				simd_iter!(for (IDX, k) in [idx4; 4] {
					dot[IDX] = simd.conj_mul_add(
						simd.read(col, k),
						simd.read(u, k),
						dot[IDX],
					);
				});
				let d = simd
					.add(simd.add(dot[0], dot[1]), simd.add(dot[2], dot[3]));
				let y1 = (&y[1] + simd.reduce_sum(d)).mul_real(tl_inv);
				let w1 = (&w[1] + &col[zero_row]) - y1.conj();
				let s1 = simd.splat(w1.conj());
				y[1] = y1;
				w[1] = w1;
				simd_iter!(for (_, k) in [idx4; 4] {
					let a = simd.mul_add(
						simd.read(col, k),
						s1,
						simd.read(acc.rb(), k),
					);
					simd.write(acc.rb_mut(), k, a);
				});
				return;
			}

			// Prime the pipeline with columns 1 and 2 (dot products only).
			let mut p0 = B.col(1);
			let mut p1 = B.col(2);
			let (mut s0, mut s1) = {
				let mut d0 = [simd.zero(); 2];
				let mut d1 = [simd.zero(); 2];
				simd_iter!(for (IDX, k) in [idx2; 2] {
					let uk = simd.read(u, k);
					d0[IDX] = simd.conj_mul_add(simd.read(p0, k), uk, d0[IDX]);
					d1[IDX] = simd.conj_mul_add(simd.read(p1, k), uk, d1[IDX]);
				});
				let y1 = (&y[1] + simd.reduce_sum(simd.add(d0[0], d0[1])))
					.mul_real(tl_inv);
				let y2 = (&y[2] + simd.reduce_sum(simd.add(d1[0], d1[1])))
					.mul_real(tl_inv);
				let w1 = (&w[1] + &p0[zero_row]) - y1.conj();
				let w2 = (&w[2] + &p1[zero_row]) - y2.conj();
				let s = (simd.splat(w1.conj()), simd.splat(w2.conj()));
				y[1] = y1;
				y[2] = y2;
				w[1] = w1;
				w[2] = w2;
				s
			};

			// Pipelined main loop: dot on (j, j + 1) overlapped with axpy on (p0, p1).
			let mut j = 3usize;
			while j + 2 <= n {
				let c0 = B.col(j);
				let c1 = B.col(j + 1);
				let mut d0 = [simd.zero(); 2];
				let mut d1 = [simd.zero(); 2];
				simd_iter!(for (IDX, k) in [idx2; 2] {
					let uk = simd.read(u, k);
					d0[IDX] = simd.conj_mul_add(simd.read(c0, k), uk, d0[IDX]);
					d1[IDX] = simd.conj_mul_add(simd.read(c1, k), uk, d1[IDX]);
					let a = simd.mul_add(
						simd.read(p0, k),
						s0,
						simd.read(acc.rb(), k),
					);
					let a = simd.mul_add(simd.read(p1, k), s1, a);
					simd.write(acc.rb_mut(), k, a);
				});
				let yj0 = (&y[j] + simd.reduce_sum(simd.add(d0[0], d0[1])))
					.mul_real(tl_inv);
				let yj1 = (&y[j + 1] + simd.reduce_sum(simd.add(d1[0], d1[1])))
					.mul_real(tl_inv);
				let wj0 = (&w[j] + &c0[zero_row]) - yj0.conj();
				let wj1 = (&w[j + 1] + &c1[zero_row]) - yj1.conj();
				s0 = simd.splat(wj0.conj());
				s1 = simd.splat(wj1.conj());
				y[j] = yj0;
				y[j + 1] = yj1;
				w[j] = wj0;
				w[j + 1] = wj1;
				p0 = c0;
				p1 = c1;
				j += 2;
			}

			// Optional single tail column overlapped with draining (p0, p1), then drain tail.
			if j < n {
				let c0 = B.col(j);
				let mut d0 = [simd.zero(); 2];
				simd_iter!(for (IDX, k) in [idx2; 2] {
					let uk = simd.read(u, k);
					d0[IDX] = simd.conj_mul_add(simd.read(c0, k), uk, d0[IDX]);
					let a = simd.mul_add(
						simd.read(p0, k),
						s0,
						simd.read(acc.rb(), k),
					);
					let a = simd.mul_add(simd.read(p1, k), s1, a);
					simd.write(acc.rb_mut(), k, a);
				});
				let yj0 = (&y[j] + simd.reduce_sum(simd.add(d0[0], d0[1])))
					.mul_real(tl_inv);
				let wj0 = (&w[j] + &c0[zero_row]) - yj0.conj();
				let sj0 = simd.splat(wj0.conj());
				y[j] = yj0;
				w[j] = wj0;
				simd_iter!(for (_, k) in [idx4; 4] {
					let a = simd.mul_add(
						simd.read(c0, k),
						sj0,
						simd.read(acc.rb(), k),
					);
					simd.write(acc.rb_mut(), k, a);
				});
			} else {
				// Drain the last pair (p0, p1) into `acc`.
				simd_iter!(for (_, k) in [idx2; 2] {
					let a = simd.mul_add(
						simd.read(p0, k),
						s0,
						simd.read(acc.rb(), k),
					);
					let a = simd.mul_add(simd.read(p1, k), s1, a);
					simd.write(acc.rb_mut(), k, a);
				});
			}
		}
	}
	with_dim!(M, B.nrows());
	dispatch!(
		Impl {
			B: B.as_row_shape(M),
			u: u.as_row_shape(M),
			y,
			w,
			acc: acc.as_row_shape_mut(M),
			tl_inv,
		},
		Impl,
		T
	)
}

/// the unblocked bidiagonalization of `A`, one reflector pair per step with the trailing update
/// deferred by one step and fused with the next step's product. `row_offset` is `A`'s row
/// position in the matrix it is a tail of, used only as a SIMD alignment hint.
///
/// the row of each step lives in a contiguous buffer while it is worked on: a row of `A` has a
/// stride of `m`, and the deferred update, the norm, the scaling, the right reflector and the
/// inner product each walk it once. `w` holds the current row (columns `k + 1..`), `wp` the
/// previous step's row reflector, which the deferred update and the fused product read; the row
/// is gathered once at the start of the step and scattered back once at its end.
fn bidiag_unblocked<T: ComplexField>(
	A: MatMut<'_, T>,
	Hl: RowMut<'_, T>,
	Hr: RowMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	par_threshold: ParThreshold,
	row_offset: usize,
) {
	let m = A.nrows();
	let n = A.ncols();
	let size = Ord::min(m, n);
	alloca!('stack: {
		let mut y = unsafe { row![uninit::<T>, n] };
		let mut z = unsafe { col![uninit::<T>, m] };
		let mut w0 = unsafe { row![uninit::<T>, n] };
		let mut w1 = unsafe { row![uninit::<T>, n] };
	});
	let mut A = A;
	let mut Hl = Hl;
	let mut Hr = Hr;
	let mut par = par;
	// `Never` keeps the whole call sequential (the steps decide their own width otherwise)
	if matches!(par_threshold, ParThreshold::Never) {
		par = Par::Seq;
	}
	let mut w = w0.rb_mut();
	let mut wp = w1.rb_mut();
	for k in 0..size {
		let mut A = A.rb_mut();
		let (_, _, A10, A11) = A.rb_mut().split_at_mut(k, k);
		let (A10, A20) = A10.split_first_row_mut().unwrap();
		let (mut A11, A12, A21, mut A22) = A11.split_at_mut(1, 1);
		let mut A12 = A12.row_mut(0);
		let mut A21 = A21.col_mut(0);
		let a11 = &mut A11[(0, 0)];
		let (y1, mut y2) = y.rb_mut().split_at_col_mut(k).1.split_at_col_mut(1);
		let (z1, mut z2) = z.rb_mut().split_at_row_mut(k).1.split_at_row_mut(1);
		// the row of this step, contiguous, and the previous step's row reflector
		let mut wk = w.rb_mut().split_at_col_mut(k + 1).1;
		wk.copy_from(A12.rb());
		let vp = wp.rb().split_at_col(k + 1).1;
		if k > 0 {
			let y1 = &y1[0].copy();
			let z1 = &z1[0].copy();
			let k1 = k - 1;
			let up0 = &A10[k1];
			let up = A20.rb().col(k1);
			*a11 -= up0 * y1 + z1;
			z!(A21.rb_mut(), up.rb(), z2.rb()).for_each(
				|uz!(a, u, z): Zip!(&mut T, &T, &T)| *a -= u * y1 + z,
			);
			z!(wk.rb_mut(), y2.rb(), vp).for_each(
				|uz!(a, y, v): Zip!(&mut T, &T, &T)| {
					*a -= up0 * y + z1 * v;
				},
			);
		}
		let HouseholderInfo { tau: tl, .. } =
			make_householder_in_place(a11, A21.rb_mut());
		let tl_inv = &tl.recip();
		Hl[k] = tl.to_cplx();
		// the step's two products run at the widest width that pays, decided per step
		let width = par_threshold.region_width::<T>(
			&par,
			(m - k - 1) * (n - k - 1),
			rate::bidiag(),
			2,
		);
		if k > 0 {
			let k1 = k - 1;
			let up = A20.rb().col(k1);
			with_width(par.reborrow(), width, |mut par| match par.reborrow() {
				Par::Seq => bidiag_fused_op(
					A22.rb_mut(),
					A21.rb(),
					up.rb(),
					z2.rb(),
					y2.rb_mut(),
					vp,
					simd_align(row_offset + k + 1),
				),
				#[cfg(feature = "rayon")]
				_ => {
					use rayon::prelude::*;
					let nthreads = core::num::NonZeroUsize::new(par.degree())
						.unwrap()
						.get();
					crate::utils::thread::for_each(
						par.reborrow(),
						nthreads,
						A22.rb_mut()
							.par_col_partition_mut(nthreads)
							.zip_eq(y2.rb_mut().par_partition_mut(nthreads))
							.zip_eq(vp.par_partition(nthreads)),
						|((A22, y2), vp)| {
							bidiag_fused_op(
								A22,
								A21.rb(),
								up.rb(),
								z2.rb(),
								y2,
								vp.rb(),
								simd_align(row_offset + k + 1),
							);
						},
					);
				},
			});
		} else {
			with_width(par.reborrow(), width, |par| {
				matmul(
					y2.rb_mut(),
					Accum::Replace,
					A21.rb().adjoint(),
					A22.rb(),
					one(),
					par,
				);
			});
		}
		z!(y2.rb_mut(), wk.rb_mut()).for_each(|uz!(y, a)| {
			*y = (&*y + &*a).mul_real(tl_inv);
			*a -= &*y;
		});
		// a subnormal row norm has an infinite reciprocal, so rescale the row first: reference
		// `dlarfg` does the same when its normaliser underflows (main's fix, carried onto the
		// contiguous row). the row's own norm is kept for the head's restoration below.
		let norm = wk.rb().norm_l2();
		if norm != zero() {
			let norm_inv = &(if norm >= min_positive() {
				norm.recip()
			} else {
				let shift = &from_f64::<T::Real>(4503599627370496.0);
				z!(wk.rb_mut()).for_each(|uz!(a)| *a = a.mul_real(shift));
				(&norm * shift).recip()
			});
			z!(wk.rb_mut()).for_each(|uz!(a)| *a = a.mul_real(norm_inv));
		}
		with_width(par.reborrow(), width, |par| {
			matmul(
				z2.rb_mut(),
				Accum::Replace,
				A22.rb(),
				wk.rb().adjoint(),
				one(),
				par,
			);
		});
		if k + 1 == size {
			A12.copy_from(wk.rb());
			break;
		}
		let (mut wk_a, mut wk_b) = wk.rb_mut().split_at_col_mut(1);
		let A22_a = A22.rb().col(0);
		let (y2_a, y2_b) = y2.rb().split_at_col(1);
		let y2_a = &y2_a[0];
		let a12_a = &mut wk_a[0];
		let HouseholderInfo {
			tau: tr,
			head_with_beta_inv: m,
			..
		} = make_householder_in_place(a12_a, wk_b.rb_mut().transpose_mut());
		let tr_inv = &tr.recip();
		Hr[k] = tr.to_cplx();
		let beta = a12_a.copy();
		*a12_a = a12_a.mul_real(norm);
		let b = &(y2_a
			+ dot::inner_prod(
				y2_b,
				Conj::No,
				wk_b.rb().transpose(),
				Conj::Yes,
			));
		if m != infinity() {
			z!(z2.rb_mut(), A21.rb(), A22_a.rb()).for_each(
				|uz!(z, u, a): Zip!(&mut T, &T, &T)| {
					let w = &*z - a * beta.conj();
					let w = w * m.conj();
					let w = w - u * b;
					*z = w.mul_real(tr_inv);
				},
			);
		} else {
			z!(z2.rb_mut(), A21.rb(), A22_a.rb()).for_each(
				|uz!(z, u, a): Zip!(&mut T, &T, &T)| {
					let w = a - u * b;
					*z = w.mul_real(tr_inv);
				},
			);
		}
		// the row goes back into `A`, where it is the stored right reflector; the next step reads
		// it from `wp`
		A12.copy_from(wk.rb());
		core::mem::swap(&mut w, &mut wp);
	}
}
fn bidiag_fused_op<T: ComplexField>(
	A22: MatMut<'_, T>,
	u: ColRef<'_, T>,
	up: ColRef<'_, T>,
	z: ColRef<'_, T>,
	y: RowMut<'_, T>,
	vp: RowRef<'_, T>,
	align: usize,
) {
	let mut A22 = A22;
	if const { T::SIMD_CAPABILITIES.is_simd() } {
		if let (Some(A22), Some(u), Some(up), Some(z)) = (
			A22.rb_mut().try_as_col_major_mut(),
			u.try_as_col_major(),
			up.try_as_col_major(),
			z.try_as_col_major(),
		) {
			bidiag_fused_op_simd(A22, u, up, z, y, vp, align);
		} else {
			bidiag_fused_op_fallback(A22, u, up, z, y, vp);
		}
	} else {
		bidiag_fused_op_fallback(A22, u, up, z, y, vp);
	}
}
fn bidiag_fused_op_fallback<T: ComplexField>(
	A22: MatMut<'_, T>,
	u: ColRef<'_, T>,
	up: ColRef<'_, T>,
	z: ColRef<'_, T>,
	y: RowMut<'_, T>,
	vp: RowRef<'_, T>,
) {
	let mut A22 = A22;
	let mut y = y;
	matmul(A22.rb_mut(), Accum::Add, up, y.rb(), -one::<T>(), Par::Seq);
	matmul(A22.rb_mut(), Accum::Add, z, vp, -one::<T>(), Par::Seq);
	matmul(
		y.rb_mut(),
		Accum::Replace,
		u.adjoint(),
		A22.rb(),
		one(),
		Par::Seq,
	);
}
#[allow(clippy::extra_unused_lifetimes)] // the lifetime appears inside `Dim<'M>` argument types
fn bidiag_fused_op_simd<'M, 'N, T: ComplexField>(
	A22: MatMut<'_, T, usize, usize, ContiguousFwd>,
	u: ColRef<'_, T, usize, ContiguousFwd>,
	up: ColRef<'_, T, usize, ContiguousFwd>,
	z: ColRef<'_, T, usize, ContiguousFwd>,
	y: RowMut<'_, T, usize>,
	vp: RowRef<'_, T, usize>,
	align: usize,
) {
	struct Impl<'a, 'M, 'N, T: ComplexField> {
		A22: MatMut<'a, T, Dim<'M>, Dim<'N>, ContiguousFwd>,
		u: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		up: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		z: ColRef<'a, T, Dim<'M>, ContiguousFwd>,
		y: RowMut<'a, T, Dim<'N>>,
		vp: RowRef<'a, T, Dim<'N>>,
		align: usize,
	}
	impl<'a, 'M, 'N, T: ComplexField> pulp::WithSimd for Impl<'a, 'M, 'N, T> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				mut A22,
				u,
				up,
				z,
				mut y,
				vp,
				align,
			} = self;
			let m = A22.nrows();
			let n = A22.ncols();
			let simd = SimdCtx::<T, S>::new_align(T::simd_ctx(simd), m, align);
			let indices = simd.batch_indices::<4>();
			for j in n.indices() {
				let mut A = A22.rb_mut().col_mut(j);
				let mut acc = [simd.zero(); 4];
				let yj = simd.splat(-&y[j]);
				let vj = simd.splat(-&vp[j]);
				simd_iter!(for (IDX, i) in [indices; 4] {
					let mut a = simd.read(A.rb(), i);
					a = simd.mul_add(simd.read(up, i), yj, a);
					a = simd.mul_add(simd.read(z, i), vj, a);
					simd.write(A.rb_mut(), i, a);
					acc[IDX] = simd.conj_mul_add(simd.read(u, i), a, acc[IDX]);
				});
				let acc0 = simd.add(acc[0], acc[1]);
				let acc2 = simd.add(acc[2], acc[3]);
				let acc0 = simd.add(acc0, acc2);
				y[j] = simd.reduce_sum(acc0);
			}
		}
	}
	with_dim!(M, A22.nrows());
	with_dim!(N, A22.ncols());
	dispatch!(
		Impl {
			A22: A22.as_shape_mut(M, N),
			u: u.as_row_shape(M),
			up: up.as_row_shape(M),
			z: z.as_row_shape(M),
			y: y.as_col_shape_mut(N),
			vp: vp.as_col_shape(N),
			align,
		},
		Impl,
		T
	)
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::stats::prelude::*;
	use crate::utils::approx::*;
	use crate::{Mat, assert, c64};
	use dyn_stack::MemBuffer;

	/// bidiagonalizes `A` and rebuilds it from the factors
	fn reconstruct<T: ComplexField>(
		A: &Mat<T>,
		mut par: Par,
		params: BidiagParams,
	) -> (Mat<T>, Mat<T>) {
		let m = A.nrows();
		let n = A.ncols();
		let size = Ord::min(m, n);
		let bl = 4;
		let br = 3;
		let mut Hl = Mat::zeros(bl, size);
		let mut Hr = Mat::zeros(br, size - 1);
		let mut UV = A.clone();
		let mut mem = MemBuffer::new(bidiag_in_place_scratch::<T>(
			m,
			n,
			par.shape(),
			params.into(),
		));
		bidiag_in_place(
			UV.rb_mut(),
			Hl.rb_mut(),
			Hr.rb_mut(),
			par.reborrow(),
			MemStack::new(&mut mem),
			params.into(),
		);
		let mut B = A.clone();
		let mut B = B.as_mut();
		apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
			UV.rb().get(.., ..size),
			Hl.rb(),
			Conj::Yes,
			B.rb_mut(),
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<T>(
					n - 1, 1, m,
				),
			)),
		);
		let V = UV.rb().get(..size - 1, 1..size);
		let B1 = B.rb_mut().get_mut(.., 1..size);
		apply_block_householder_sequence_on_the_right_in_place_with_conj(
			V.transpose(),
			Hr.rb(),
			Conj::Yes,
			B1,
			par.reborrow(),
			MemStack::new(&mut MemBuffer::new(
				apply_block_householder_sequence_on_the_right_in_place_scratch::<
					T,
				>(n - 1, 1, m),
			)),
		);
		for j in 0..n {
			for i in 0..m {
				if i > j || j > i + 1 {
					UV[(i, j)] = zero();
				}
			}
		}
		(UV, B.to_owned())
	}

	/// the shapes the tests cover: the two historical small ones (unblocked), and three that
	/// cross at least two blocked panels before the unblocked tail
	const SHAPES: [(usize, usize); 5] =
		[(8, 4), (8, 8), (300, 300), (400, 300), (200, 200)];

	/// The sequential budget, then the threaded one on a team of four.
	fn for_each_budget(mut f: impl FnMut(Par<'_>, BidiagParams)) {
		f(Par::Seq, <BidiagParams as Auto<f64>>::auto());
		// the default floor (`ParThreshold::Derived`) leaves a small trailing area sequential, so
		// the threaded case pins it to zero to exercise the threaded panel update and tail
		let mut threaded = <BidiagParams as Auto<f64>>::auto();
		threaded.par_threshold = ParThreshold::Fixed(0);
		crate::team::with_team(4, |par| f(par, threaded));
	}

	#[test]
	fn test_bidiag_real() {
		let rng = &mut StdRng::seed_from_u64(0);
		for (m, n) in SHAPES {
			let A = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			for_each_budget(|par, params| {
				let (UV, B) = reconstruct(&A, par, params);
				let approx_eq =
					CwiseMat(ApproxEq::<f64>::eps() * ((m * n) as f64).sqrt());
				assert!(UV ~ B);
			});
		}
	}
	/// The parallel route must produce the same factorization as the sequential one, for the
	/// complex scalars too: `A = Hl B Hr^H` up to the tolerance of the reflectors. The floor is
	/// forced (`Fixed(1)`) so every step takes the team path, at sizes that split into fewer
	/// columns than the team has members.
	#[test]
	fn bidiag_on_a_team_reconstructs() {
		fn check<T: crate::ComplexField<Real = f64>>(
			a: Mat<T>,
			bl: usize,
			br: usize,
		) {
			let (m, n) = a.shape();
			let size = Ord::min(m, n);
			let mut params: BidiagParams = crate::Auto::<T>::auto();
			params.par_threshold = crate::utils::cost::ParThreshold::Fixed(1);
			if size < 2 {
				return;
			}
			let mut hl = Mat::<T>::zeros(bl, size);
			let mut hr = Mat::<T>::zeros(br, size - 1);
			let mut uv = a.clone();
			crate::team::with_team(4, |par| {
				bidiag_in_place(
					uv.rb_mut(),
					hl.rb_mut(),
					hr.rb_mut(),
					par,
					MemStack::new(&mut MemBuffer::new(
						bidiag_in_place_scratch::<T>(
							m,
							n,
							ParShape::team(4),
							params.into(),
						),
					)),
					params.into(),
				);
			});
			let mut rebuilt = a.clone();
			let mut rebuilt = rebuilt.as_mut();
			apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
				uv.rb().get(.., ..size),
				hl.rb(),
				Conj::Yes,
				rebuilt.rb_mut(),
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<T>(n - 1, bl, m),
				)),
			);
			let v = uv.rb().get(..size - 1, 1..size);
			let a1 = rebuilt.rb_mut().get_mut(.., 1..size);
			apply_block_householder_sequence_on_the_right_in_place_with_conj(
				v.transpose(),
				hr.as_ref(),
				Conj::Yes,
				a1,
				Par::Seq,
				MemStack::new(&mut MemBuffer::new(
					apply_block_householder_sequence_on_the_right_in_place_scratch::<T>(n - 1, br, m),
				)),
			);
			for j in 0..n {
				for i in 0..m {
					if i > j || j > i + 1 {
						uv[(i, j)] = T::zero();
					}
				}
			}
			let mut err = 0.0f64;
			let mut nonfinite = false;
			for j in 0..n {
				for i in 0..m {
					let d =
						(uv[(i, j)].clone() - rebuilt[(i, j)].clone()).abs();
					nonfinite |=
						!d.is_finite() || !uv[(i, j)].abs().is_finite();
					if d.is_finite() {
						err = err.max(d);
					}
				}
			}
			core::assert!(
				!nonfinite,
				"{m}x{n}: a non-finite factor or difference"
			);
			let scale = (0..n)
				.flat_map(|j| (0..m).map(move |i| (i, j)))
				.fold(0.0f64, |m, (i, j)| m.max(a[(i, j)].abs()));
			core::assert!(
				err <= 1e-10 * scale.max(1.0),
				"{m}x{n}: {err} {scale}"
			);
		}
		let rng = &mut StdRng::seed_from_u64(11);
		// the fixture of the cost tests: a real-valued matrix in the complex dtype, where the
		// parallel route takes a different but valid factorization from the sequential one
		let real_as_c64 = Mat::<c64>::from_fn(96, 96, |i, j| {
			let h = (i * 2654435761usize)
				.wrapping_add(j * 40503)
				.wrapping_add(977)
				% 1009;
			c64::new(h as f64 / 504.0 - 1.0, 0.0)
		});
		check::<c64>(real_as_c64, 8, 8);
		for (bl, br) in [(4usize, 3usize), (8, 8)] {
			for (m, n) in
				[(8usize, 4usize), (8, 8), (40, 40), (96, 96), (37, 13)]
			{
				check::<f64>(
					Mat::from_fn(m, n, |_, _| rand::Rng::random::<f64>(rng)),
					bl,
					br,
				);
				check::<c64>(
					Mat::from_fn(m, n, |_, _| {
						c64::new(
							rand::Rng::random::<f64>(rng),
							rand::Rng::random::<f64>(rng),
						)
					}),
					bl,
					br,
				);
			}
		}
	}
	/// The values-only SVD (`compute_householder_factors = false`) on one thread takes the
	/// fused one-pass panel products (#259); the thin route keeps the two passes. Their
	/// singular values must agree to the backward error of the bidiagonalisation, including on
	/// an input whose zero trailing columns produce identity reflectors inside the panels. The
	/// bidiagonal entries themselves are not compared: deep in a panel they move by more than
	/// the rounding of `A` while the singular values do not.
	#[test]
	fn values_only_panel_matches_two_pass() {
		use crate::linalg::svd::{ComputeSvdVectors, svd, svd_scratch};
		fn check<T: ComplexField>(a: Mat<T>, tol_scale: f64)
		where
			T::Real: Into<f64>,
		{
			let (m, n) = a.shape();
			let size = Ord::min(m, n);
			let run = |vectors: bool| -> Vec<f64> {
				let job = if vectors {
					ComputeSvdVectors::Thin
				} else {
					ComputeSvdVectors::No
				};
				let mut s = crate::diag::Diag::<T>::zeros(size);
				let mut u = Mat::<T>::zeros(m, size);
				let mut v = Mat::<T>::zeros(n, size);
				let mut mem = MemBuffer::new(svd_scratch::<T>(
					m,
					n,
					job,
					job,
					Par::Seq.shape(),
					Default::default(),
				));
				svd(
					a.as_ref(),
					s.as_mut(),
					vectors.then(|| u.as_mut()),
					vectors.then(|| v.as_mut()),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap();
				s.column_vector().iter().map(|x| x.real().into()).collect()
			};
			let fused = run(false);
			let two_pass = run(true);
			let tol = tol_scale * (Ord::max(m, n) as f64) * two_pass[0];
			assert!(two_pass[0] > 0.0);
			for (x, y) in fused.iter().zip(&two_pass) {
				assert!((x - y).abs() <= tol);
			}
		}
		let rng = &mut StdRng::seed_from_u64(259);
		// the last input keeps columns 150.. at zero: identity reflectors inside the panels
		for (m, n, zero_from) in [
			(300usize, 300usize, 300usize),
			(400, 300, 300),
			(300, 400, 400),
			(300, 300, 150),
		] {
			let real = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: StandardNormal,
			}
			.rand::<Mat<f64>>(rng);
			check(
				Mat::from_fn(m, n, |i, j| {
					if j < zero_from { real[(i, j)] } else { 0.0 }
				}),
				f64::EPSILON,
			);
			let cplx = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			check(
				Mat::from_fn(m, n, |i, j| {
					if j < zero_from {
						cplx[(i, j)]
					} else {
						c64::new(0.0, 0.0)
					}
				}),
				f64::EPSILON,
			);
		}
		// single-precision real and complex across two blocked panels (161 > 128 + 2*16)
		// with odd column count to exercise the pipeline's single-column tail
		for (m, n) in [(161usize, 161usize), (165, 160)] {
			let real32 = Mat::<f32>::from_fn(m, n, |i, j| {
				(((i * 31 + j * 17) % 97) as f32 / 97.0) - 0.5
			});
			check(real32, (f32::EPSILON as f64) * 4.0);
			let cplx32 = Mat::<c32>::from_fn(m, n, |i, j| {
				c32::new(
					(((i * 31 + j * 17) % 97) as f32 / 97.0) - 0.5,
					(((i * 13 + j * 29) % 89) as f32 / 89.0) - 0.5,
				)
			});
			check(cplx32, (f32::EPSILON as f64) * 4.0);
		}
	}

	#[test]
	fn fused_reflector_extreme_scale() {
		let mut passed = true;
		for scale in [1e200_f64, 1e-200, 1.0] {
			let b = Mat::from_fn(2, 2, |_, _| scale);
			let u = Col::<f64>::zeros(2);
			let mut y = Col::<f64>::zeros(2);
			let mut w = Col::<f64>::zeros(2);
			let mut acc = Col::<f64>::zeros(2);
			bidiag_panel_fused_pass(
				b.as_ref(),
				u.as_ref(),
				y.as_mut(),
				w.as_mut(),
				acc.as_mut(),
				&1.0,
			);
			let (mut head, tail) = w.as_mut().split_at_row_mut(1);
			let info = make_householder_in_place(&mut head[0], tail);
			head[0] = 1.0;
			bidiag_panel_finish_product(
				b.as_ref(),
				w.as_ref(),
				acc.as_mut(),
				&info.head_with_beta_inv,
			);
			let fused = acc[1];
			let two_pass = b[(1, 0)] + b[(1, 1)] * w[1];
			let relative_error = ((fused - two_pass) / two_pass).abs();
			eprintln!(
				"scale={scale:e} fused={fused:e} two_pass={two_pass:e} relative_error={relative_error:e}"
			);
			passed &= relative_error <= 4.0 * f64::EPSILON;
		}
		assert!(passed);
	}

	/// An amplifying reflector scale keeps the fused product when it is far above the underflow
	/// floor (a row of norm below one, the common case), and recomputes it when the products
	/// underflowed (tensor4all/colmat-rs#259).
	#[test]
	fn fused_product_recomputes_only_near_underflow() {
		for (scale, recomputes) in
			[(0.05_f64, false), (1e-3, false), (1e-200, true)]
		{
			let b =
				Mat::from_fn(3, 3, |i, j| scale * (1.0 + (i + 2 * j) as f64));
			let u = Col::<f64>::zeros(3);
			let mut y = Col::<f64>::zeros(3);
			let mut w = Col::<f64>::zeros(3);
			let mut acc = Col::<f64>::zeros(3);
			bidiag_panel_fused_pass(
				b.as_ref(),
				u.as_ref(),
				y.as_mut(),
				w.as_mut(),
				acc.as_mut(),
				&1.0,
			);
			let (mut head, tail) = w.as_mut().split_at_row_mut(1);
			let info = make_householder_in_place(&mut head[0], tail);
			head[0] = 1.0;
			assert!(info.head_with_beta_inv.abs() > 1.0, "scale={scale:e}");
			let before = FINISH_RECOMPUTES.with(|c| c.get());
			bidiag_panel_finish_product(
				b.as_ref(),
				w.as_ref(),
				acc.as_mut(),
				&info.head_with_beta_inv,
			);
			let recomputed = FINISH_RECOMPUTES.with(|c| c.get()) - before;
			assert_eq!(recomputed == 1, recomputes, "scale={scale:e}");
			for k in 1..3 {
				let two_pass = b[(k, 0)] + b[(k, 1)] * w[1] + b[(k, 2)] * w[2];
				let err = ((acc[k] - two_pass) / two_pass).abs();
				assert!(
					err <= 8.0 * f64::EPSILON,
					"scale={scale:e} k={k}: {err:e}"
				);
			}
		}
	}

	#[test]
	fn fused_reflector_normalization_dtypes() {
		fn check<T: ComplexField>(value: T, tol: f64)
		where
			T::Real: Into<f64>,
		{
			for n in 1..=6 {
				let b = Mat::from_fn(3, n, |_, _| value.copy());
				let u = Col::<T>::zeros(3);
				let mut y = Col::<T>::zeros(n);
				let mut w = Col::<T>::zeros(n);
				let mut acc = Col::<T>::zeros(3);
				bidiag_panel_fused_pass(
					b.as_ref(),
					u.as_ref(),
					y.as_mut(),
					w.as_mut(),
					acc.as_mut(),
					&one::<T::Real>(),
				);
				let (mut head, tail) = w.as_mut().split_at_row_mut(1);
				let info = make_householder_in_place(&mut head[0], tail);
				head[0] = one();
				let scale = if info.tau == infinity() {
					one()
				} else {
					info.head_with_beta_inv
				};
				bidiag_panel_finish_product(
					b.as_ref(),
					w.as_ref(),
					acc.as_mut(),
					&scale,
				);
				let mut expected = Col::<T>::zeros(3);
				matmul(
					expected.as_mut(),
					Accum::Replace,
					b.as_ref(),
					w.as_ref().conjugate(),
					one(),
					Par::Seq,
				);
				let magnitude: f64 = value.abs().into();
				for i in 0..3 {
					let error: f64 = (&acc[i] - &expected[i]).abs().into();
					assert!(acc[i].is_finite());
					assert!(error <= tol * magnitude);
				}
			}
		}
		for scale in [0.0, 1.0, 0.01, 1e200, 1e-200] {
			check(scale, 32.0 * f64::EPSILON);
			check(c64::new(scale, scale), 32.0 * f64::EPSILON);
		}
		for scale in [0.0_f32, 1.0, 0.01, 1e30, 1e-30] {
			check(scale, 32.0 * f32::EPSILON as f64);
			check(c32::new(scale, scale), 32.0 * f32::EPSILON as f64);
		}
	}

	#[test]
	fn values_only_uniform_extreme_scale() {
		use crate::linalg::svd::{ComputeSvdVectors, svd, svd_scratch};
		let n = 200;
		let rng = &mut StdRng::seed_from_u64(410);
		let input = Mat::<f64>::from_fn(n, n, |_, _| {
			rand::Rng::random::<f64>(rng) - 0.5
		});
		for scale in [1.0, 1e200, 1e-200] {
			let run = |factors| {
				let mut a = Mat::from_fn(n, n, |i, j| input[(i, j)] * scale);
				let mut hl = Mat::<f64>::zeros(16, n);
				let mut hr = Mat::<f64>::zeros(16, n - 1);
				let mut params: BidiagParams = crate::Auto::<f64>::auto();
				params.compute_householder_factors = factors;
				bidiag_in_place(
					a.as_mut(),
					hl.as_mut(),
					hr.as_mut(),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(
						bidiag_in_place_scratch::<f64>(
							n,
							n,
							ParShape::Seq,
							params.into(),
						),
					)),
					params.into(),
				);
				// Compare spectra, not individual bidiagonal entries: equivalent
				// reductions can choose different reflector signs after rounding.
				let b = Mat::from_fn(n, n, |i, j| {
					if j == i || j == i + 1 {
						a[(i, j)] / scale
					} else {
						0.0
					}
				});
				assert!(
					b.col_iter().all(|col| col.iter().all(|x| x.is_finite()))
				);
				let mut s = crate::diag::Diag::<f64>::zeros(n);
				let mut u = Mat::<f64>::zeros(n, n);
				let mut v = Mat::<f64>::zeros(n, n);
				let job = ComputeSvdVectors::Thin;
				svd(
					b.as_ref(),
					s.as_mut(),
					Some(u.as_mut()),
					Some(v.as_mut()),
					Par::Seq,
					MemStack::new(&mut MemBuffer::new(svd_scratch::<f64>(
						n,
						n,
						job,
						job,
						Par::Seq.shape(),
						Default::default(),
					))),
					Default::default(),
				)
				.unwrap();
				s.column_vector().iter().copied().collect::<Vec<_>>()
			};
			let fused = run(false);
			let two_pass = run(true);
			let error = fused
				.iter()
				.zip(&two_pass)
				.map(|(x, y)| (x - y).abs())
				.fold(0.0_f64, f64::max)
				/ two_pass[0];
			eprintln!(
				"uniform 200x200 scale={scale:e} spectral_relative_error={error:e}"
			);
			assert!(error <= 200.0 * f64::EPSILON);
		}
	}

	/// Direct unit test of `bidiag_panel_fused_pass` against scalar reference arithmetic
	/// across all four SIMD dtypes (`f32`, `f64`, `c32`, `c64`), every pipeline edge case
	/// (`ncols = 0..=8, 13`), and SIMD-lane tail row counts (`nrows = 1, 3, 5, 17, 32`).
	#[test]
	fn bidiag_panel_fused_pass_matches_direct() {
		fn check<T: ComplexField>(
			m: usize,
			n: usize,
			mk: impl Fn(usize, usize) -> T,
			tl_inv: T::Real,
			tol: f64,
		) where
			T::Real: Into<f64>,
		{
			let B = Mat::from_fn(m, n, |i, j| mk(i + 1, j + 1));
			let u = Col::from_fn(m, |i| mk(i + 3, 7));
			let y_init = Col::from_fn(n, |j| mk(11, j + 5));
			let w_init = Col::from_fn(n, |j| mk(13, j + 2));

			let mut y_got = y_init.clone();
			let mut w_got = w_init.clone();
			let mut acc_got = Col::<T>::from_fn(m, |_| mk(19, 23));
			bidiag_panel_fused_pass(
				B.as_ref(),
				u.as_ref(),
				y_got.as_mut(),
				w_got.as_mut(),
				acc_got.as_mut(),
				&tl_inv,
			);

			let mut y_ref = y_init;
			let mut w_ref = w_init;
			let mut acc_ref = Col::<T>::zeros(m);
			for j in 0..n {
				let mut dot = zero::<T>();
				for i in 0..m {
					dot += B[(i, j)].conj() * &u[i];
				}
				let yj = (&y_ref[j] + dot).mul_real(&tl_inv);
				let wj = (&w_ref[j] + &B[(0, j)]) - yj.conj();
				if j > 0 {
					let c = wj.conj();
					for i in 0..m {
						acc_ref[i] += &B[(i, j)] * &c;
					}
				}
				y_ref[j] = yj;
				w_ref[j] = wj;
			}
			for j in 0..n {
				let dy: f64 = (&y_got[j] - &y_ref[j]).abs().into();
				let dw: f64 = (&w_got[j] - &w_ref[j]).abs().into();
				assert!(dy <= tol);
				assert!(dw <= tol);
			}
			for i in 0..m {
				let da: f64 = (&acc_got[i] - &acc_ref[i]).abs().into();
				assert!(da <= tol);
			}
		}
		for m in [1usize, 3, 5, 17, 32] {
			for n in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 13] {
				check(
					m,
					n,
					|a, b| (((a * 29 + b * 17) % 53) as f64 / 53.0) - 0.5,
					0.37f64,
					1e-12,
				);
				check(
					m,
					n,
					|a, b| (((a * 29 + b * 17) % 53) as f32 / 53.0) - 0.5,
					0.37f32,
					1e-4,
				);
				check(
					m,
					n,
					|a, b| {
						c64::new(
							(((a * 29 + b * 17) % 53) as f64 / 53.0) - 0.5,
							(((a * 11 + b * 31) % 47) as f64 / 47.0) - 0.5,
						)
					},
					0.37f64,
					1e-12,
				);
				check(
					m,
					n,
					|a, b| {
						c32::new(
							(((a * 29 + b * 17) % 53) as f32 / 53.0) - 0.5,
							(((a * 11 + b * 31) % 47) as f32 / 47.0) - 0.5,
						)
					},
					0.37f32,
					1e-4,
				);
			}
		}
	}
	#[test]
	fn test_bidiag_cplx() {
		let rng = &mut StdRng::seed_from_u64(0);
		for (m, n) in SHAPES {
			let A = CwiseMatDistribution {
				nrows: m,
				ncols: n,
				dist: ComplexDistribution::new(StandardNormal, StandardNormal),
			}
			.rand::<Mat<c64>>(rng);
			for_each_budget(|par, params| {
				let (UV, B) = reconstruct(&A, par, params);
				let approx_eq =
					CwiseMat(ApproxEq::<f64>::eps() * ((m * n) as f64).sqrt());
				assert!(UV ~ B);
			});
		}
	}
}

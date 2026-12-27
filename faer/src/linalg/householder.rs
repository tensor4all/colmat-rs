//! block householder transformations
//!
//! a householder reflection is linear transformation that describes a
//! reflection about a hyperplane that crosses the origin of the space
//!
//! let $v$ be a unit vector that is orthogonal to the hyperplane. then the
//! corresponding householder transformation in matrix form is $I - 2vv^H$,
//! where $I$ is the identity matrix
//!
//! in practice, a non unit vector $v$ is used, so the transformation is written
//! as $$H = I - \frac{vv^H}{\tau}$$
//!
//! a block householder transformation is a sequence of such transformations
//! $H_0, H_1, \dots, H_{b -1 }$ applied one after the other, with the
//! restriction that the first $i$ components of the vector $v_i$ of the $i$-th
//! transformation are zero, and the component at index $i$ is one
//!
//! the matrix $V = [v_0\ v_1\ \dots\ v_{b-1}]$ is thus a lower trapezoidal
//! matrix with unit diagonal. we call it the householder basis
//!
//! there exists a unique upper triangular matrix $T$, that we call the
//! householder factor, such that $$H_0 \times \dots \times H_{b-1} = I -
//! VT^{-1}V^H$$
//!
//! a block householder sequence is a sequence of such transformations, composed
//! of two matrices:
//! - a lower trapezoidal matrix with unit diagonal, which is the horizontal
//!   concatenation of the
//!   bases of each block householder transformation,
//! - a horizontal concatenation of the householder factors.
//!
//! examples on how to create and manipulate block householder sequences are
//! provided in the documentation of the $QR$ module.
use crate::assert;
use crate::internal_prelude::*;
use crate::linalg::matmul::triangular::{self, BlockStructure};
use crate::linalg::matmul::{dot, matmul, matmul_with_conj};
use crate::linalg::triangular_solve;
use crate::utils::simd::SimdCtx;
use crate::utils::thread::join_raw;
/// Householder information
#[derive(Clone, Debug)]
pub struct HouseholderInfo<T: ComplexField> {
	/// The tau value of the householder transformation
	pub tau: T::Real,
	/// The reciprocal of head with beta added
	pub head_with_beta_inv: T,
	/// The norm
	pub norm: T::Real,
}
/// computes the householder reflection $I - \frac{v v^H}{\tau}$ such that when
/// multiplied by $x$ from the left, the result is $\beta e_0$. $\tau$ and
/// $(\text{head} - \beta)^{-1}$ are returned and $\tau$ is real-valued. $\beta$
/// is stored in `head`
///
/// $x$ is determined by $x_0$, contained in `head`, and $|x_{1\dots}|$,
/// contained in `tail_norm`. the vector $v$ is such that $v_0 = 1$ and
/// $v_{1\dots}$ is stored in `essential` (when provided)
fn make_householder_imp<T: ComplexField, const PRESERVE_TINY: bool>(
	head: &mut T,
	mut out: ColMut<'_, T>,
	mut input: Option<ColRef<'_, T>>,
) -> HouseholderInfo<T> {
	let tail = input.unwrap_or(out.rb());
	let mut tail_norm = tail.norm_l2();
	let mut head_norm = (*head).abs();
	let min = min_positive::<T::Real>();
	// `head + sign * norm` has modulus `|head| + norm`, up to `(1 + sqrt(2)) max(|head|, |tail|)`,
	// which overflows while `norm` itself is finite (tensor4all/colmat-rs#265): its reciprocal
	// is then zero and the reflector is `I - 2 e_0 e_0^H`, the wrong one. below `MAX / 4` the sum
	// is at most `0.61 MAX`. above it, form the reflector on `x / 4`, which is enough exactly
	// when `norm <= MAX` (`|head| + norm <= 2 MAX`); a larger norm is not representable, so
	// `beta` is `inf` as it must be. the essential part
	// `x_tail / (x_0 + beta)` and `tau` are invariant under the scaling, and `beta` and the
	// reciprocal are scaled back exactly (powers of two)
	// `max_positive` is `1 / min_positive`, a quarter of the largest finite value
	let big = max_positive::<T::Real>();
	let scales = if head_norm > big || tail_norm > big {
		Some((from_f64::<T::Real>(0.25), from_f64::<T::Real>(4.0)))
	} else if PRESERVE_TINY {
		let safmin = &min / eps::<T::Real>();
		// As in LAPACK xLARFG, lift a tiny reflector before forming its ratios.
		// Check the entries if the initial norm rounded to zero.
		if head_norm < safmin
			&& tail_norm < safmin
			&& (tail_norm != zero() || tail.iter().any(|x| *x != zero()))
		{
			Some((safmin.recip(), safmin))
		} else {
			None
		}
	} else {
		None
	};
	if let Some((scale, _)) = &scales {
		*head = head.mul_pow2(scale);
		match input.take() {
			None => zip!(out.rb_mut()).for_each(|unzip!(x)| {
				*x = x.mul_pow2(scale);
			}),
			Some(input) => {
				zip!(out.rb_mut(), input).for_each(|unzip!(o, x)| {
					*o = x.mul_pow2(scale);
				})
			},
		}
		head_norm = (*head).abs();
		tail_norm = out.norm_l2();
	}
	if head_norm < min && !(PRESERVE_TINY && tail_norm < min) {
		*head = zero();
		head_norm = zero();
	}
	if tail_norm < min {
		// the identity reflector: `head`, the tail and the norm come back at the input's scale
		let norm = match &scales {
			Some((_, unscale)) => {
				*head = head.mul_pow2(unscale);
				zip!(out.rb_mut())
					.for_each(|unzip!(x)| *x = x.mul_pow2(unscale));
				head_norm * unscale
			},
			None => head_norm,
		};
		return HouseholderInfo {
			tau: infinity(),
			head_with_beta_inv: infinity(),
			norm,
		};
	}
	let head_norm = &head_norm;
	let one_half = &from_f64::<T::Real>(0.5);
	let norm = head_norm.hypot(&tail_norm);
	let sign = if *head_norm != zero() {
		head.mul_real(head_norm.recip())
	} else {
		one()
	};
	let signed_norm = &(sign * norm.to_cplx::<T>());
	let head_with_beta = &(&*head + signed_norm);
	let head_with_beta_inv = head_with_beta.recip();
	match input {
		None => zip!(out).for_each(|unzip!(e)| {
			*e *= &head_with_beta_inv;
		}),
		Some(input) => {
			zip!(out, input).for_each(|unzip!(o, e): Zip!(&mut T, &T)| {
				*o = e * &head_with_beta_inv;
			})
		},
	}
	*head = -signed_norm;
	let tau = one_half
		* (one::<T::Real>() + (tail_norm * head_with_beta_inv.abs()).abs2());
	if let Some((scale, safmin)) = scales {
		*head = head.mul_pow2(&safmin);
		return HouseholderInfo {
			tau,
			head_with_beta_inv: head_with_beta_inv.mul_pow2(scale),
			norm: norm * safmin,
		};
	}
	HouseholderInfo {
		tau,
		head_with_beta_inv,
		norm,
	}
}
/// computes the householder reflection $I - \frac{v v^H}{\tau}$ such that when
/// multiplied by $x$ from the left, the result is $\beta e_0$. $\tau$ and
/// $(\text{head} - \beta)^{-1}$ are returned and $\tau$ is real-valued. $\beta$
/// is stored in `head`
///
/// $x$ is determined by $x_0$, contained in `head`, and $|x_{1\dots}|$,
/// contained in `tail_norm`. the vector $v$ is such that $v_0 = 1$ and
/// $v_{1\dots}$ is stored in `essential` (when provided)
#[inline]
pub fn make_householder_in_place<T: ComplexField>(
	head: &mut T,
	tail: ColMut<'_, T>,
) -> HouseholderInfo<T> {
	make_householder_imp::<T, false>(head, tail, None)
}

// QR consumes the normalized reflector and tau, not the original-scale
// inverse, which the fused SVD bidiagonalization needs to be representable.
#[inline]
pub(super) fn make_qr_householder<T: ComplexField>(
	head: &mut T,
	out: ColMut<'_, T>,
	input: Option<ColRef<'_, T>>,
) -> HouseholderInfo<T> {
	make_householder_imp::<T, true>(head, out, input)
}
#[doc(hidden)]
/// bases up to this width have their `V^H V` formed as inner products on the calling thread
/// (see `upgrade_householder_factor`)
const NARROW_BASIS: usize = 8;
pub fn upgrade_householder_factor<T: ComplexField>(
	householder_factor: MatMut<'_, T>,
	essentials: MatRef<'_, T>,
	block_size: usize,
	prev_block_size: usize,
	par: Par,
) {
	upgrade_impl(
		householder_factor,
		essentials,
		block_size,
		prev_block_size,
		par,
		None,
	)
}
/// workspace [`upgrade_householder_factor_with_scratch`] draws from the caller's stack for a
/// factor of `block_size` columns on a team of up to `threads` threads: one `block_size x
/// block_size` partial per thread
pub(crate) fn upgrade_householder_factor_scratch<T: ComplexField>(
	block_size: usize,
	threads: usize,
) -> StackReq {
	temp_mat_scratch::<T>(block_size * block_size, threads)
}
/// [`upgrade_householder_factor`] for a factor that is a single block (`block_size` equal to
/// its size): the per-thread partials of the threaded `V^H V` reduction come from `stack`
/// (see [`upgrade_householder_factor_scratch`]) instead of the heap. A factor of several
/// blocks recurses through allocating calls.
pub(crate) fn upgrade_householder_factor_with_scratch<T: ComplexField>(
	householder_factor: MatMut<'_, T>,
	essentials: MatRef<'_, T>,
	block_size: usize,
	prev_block_size: usize,
	par: Par,
	stack: &mut MemStack,
) {
	upgrade_impl(
		householder_factor,
		essentials,
		block_size,
		prev_block_size,
		par,
		Some(stack),
	)
}
/// In-place binary-tree reduction of `n_chunks` column-major `n x n` partial
/// matrices into `householder_factor`'s strict upper triangle (`O(n^2 * log p)`
/// parallel depth). Used when `threads` exceeds the `n * (n - 1) / 2` entries
/// of the strict upper triangle.
#[cfg(feature = "rayon")]
fn reduce_strict_upper_tree<T: ComplexField>(
	mut householder_factor: MatMut<'_, T>,
	partials: &mut [T],
	n: usize,
	n_chunks: usize,
	mut par: Par,
) {
	use rayon::prelude::*;
	let stride = n * n;
	let mut active = n_chunks;
	while active > 1 {
		let half = active.div_ceil(2);
		let pairs = active - half;
		let (left_buf, right_buf) =
			partials[..active * stride].split_at_mut(half * stride);
		crate::utils::thread::for_each(
			par.reborrow(),
			pairs,
			left_buf[..pairs * stride]
				.par_chunks_mut(stride)
				.zip_eq(right_buf.par_chunks(stride)),
			|(dst_part, src_part)| {
				for col in 1..n {
					let base = col * n;
					for row in 0..col {
						dst_part[base + row] += &src_part[base + row];
					}
				}
			},
		);
		active = half;
	}
	let root = &partials[..stride];
	for col in 1..n {
		let base = col * n;
		for row in 0..col {
			householder_factor[(row, col)] += &root[base + row];
		}
	}
}
fn upgrade_impl<T: ComplexField>(
	householder_factor: MatMut<'_, T>,
	essentials: MatRef<'_, T>,
	block_size: usize,
	prev_block_size: usize,
	par: Par,
	stack: Option<&mut MemStack>,
) {
	assert!(all(
		householder_factor.nrows() == householder_factor.ncols(),
		essentials.ncols() == householder_factor.ncols(),
	));
	if block_size == prev_block_size
		|| householder_factor.nrows().unbound() <= prev_block_size
	{
		return;
	}
	let n = essentials.ncols();
	// Below, this function threads its `V^H V` products, and its own `deep` predicate states when
	// the reduction has the shape to pay for that: deep against its `n x n` output, over a work
	// floor, with at least one row per thread. Below that floor the same products still open a
	// region each -- and a blocked factorisation calls this function once per block, at a block
	// size the recursion halves every level, so a `128 x 128` QR pays the fork-join cost of
	// `n`-wide reductions ~50 times for work the floor itself calls too small to split. The
	// decision here is the floor, asked once: no region at all when the products below would not
	// split either. Two of the three conditions are shapes, not costs, and stay as such: the
	// reduction must be deep against its `n x n` output (`2 * n`, else the partials are not
	// small against the basis) and give every thread at least four rows (`4 * threads`). The
	// third is the cost rule: `deep_rows * n * n` multiply-adds at the GEMM rate must pay for the
	// two sections of the split (the row-split product and the reduction of its partials).
	// The width is the widest that pays, with at least four rows per participant; a narrower
	// width than the token's reruns this call on a sub-team of that width, where the same
	// decision then takes the whole sub-team.
	let deep_rows = essentials.nrows().unbound().saturating_sub(n);
	#[cfg(feature = "par-trace")]
	crate::utils::cost::trace::shape("upgrade_above_floor", deep_rows, n, n);
	let width = if deep_rows >= 2 * n {
		crate::utils::cost::par_width_upto::<T>(
			&par,
			deep_rows.saturating_mul(n).saturating_mul(n),
			crate::utils::cost::rate::gemm_mac(),
			2,
			deep_rows / 4,
		)
	} else {
		1
	};
	#[cfg(feature = "par-trace")]
	crate::utils::cost::trace::shape("", 0, 0, 0);
	if width >= 2 && width < par.degree() {
		return crate::utils::thread::with_width(par, width, |par| {
			upgrade_impl(
				householder_factor,
				essentials,
				block_size,
				prev_block_size,
				par,
				stack,
			)
		});
	}
	let mut par = if width >= 2 { par } else { Par::Seq };
	let mut householder_factor = householder_factor;
	assert!(householder_factor.nrows() == householder_factor.ncols());
	let block_count = householder_factor.nrows().msrv_div_ceil(block_size);
	if block_count > 1 {
		assert!(all(
			block_size > prev_block_size,
			block_size % prev_block_size == 0,
		));
		// a column offset on a block boundary, so neither half cuts through a target block
		// (tensor4all/faer#265: `block_count / 2` alone counts blocks, not columns)
		let mid = (block_count / 2) * block_size;
		let (tau_tl, _, _, tau_br) = householder_factor.split_at_mut(mid, mid);
		let (basis_left, basis_right) = essentials.split_at_col(mid);
		let basis_right = basis_right.split_at_row(mid).1;
		join_raw(
			|parallelism| {
				upgrade_impl(
					tau_tl,
					basis_left,
					block_size,
					prev_block_size,
					parallelism,
					None,
				)
			},
			|parallelism| {
				upgrade_impl(
					tau_br,
					basis_right,
					block_size,
					prev_block_size,
					parallelism,
					None,
				)
			},
			par,
		);
		return;
	}
	if prev_block_size < 8 {
		let (basis_top, basis_bot) = essentials.split_at_row(n);
		let acc_structure = BlockStructure::UnitTriangularUpper;
		triangular::matmul(
			householder_factor.rb_mut(),
			acc_structure,
			Accum::Replace,
			basis_top.adjoint(),
			BlockStructure::UnitTriangularUpper,
			basis_top,
			BlockStructure::UnitTriangularLower,
			one(),
			par.reborrow(),
		);
		// `T += V_bot^H V_bot` reduces over every row below the basis' diagonal, so on a tall panel
		// it is one serial kernel per task with an `n x n` output -- the same shape as the reduction
		// the block apply splits, and it does not scale for the same reason: 0.271 ms at eight
		// threads for `m = 4096, n = 16`, against 0.040 when its rows are split. The partials are
		// `n x n` each, tiny against the basis, and only the strict upper triangle is stored (the
		// diagonal is the caller's `tau`), so the split costs almost nothing. A caller that holds
		// scratch (`upgrade_householder_factor_with_scratch`, the SVD's bidiagonalization) lends
		// the partials from its stack, so a warm call allocates nothing (colmat-rs#375).
		let rows = basis_bot.nrows().unbound();
		// shape conditions (`2 * n`, four rows per participant) as above, then the widest width
		// that pays
		#[cfg(feature = "par-trace")]
		crate::utils::cost::trace::shape("upgrade_deep", rows, n, n);
		let threads = if rows >= 2 * n {
			crate::utils::cost::par_width_upto::<T>(
				&par,
				rows.saturating_mul(n).saturating_mul(n),
				crate::utils::cost::rate::gemm_mac(),
				2,
				rows / 4,
			)
		} else {
			1
		};
		let deep = threads > 1;
		#[cfg(feature = "par-trace")]
		crate::utils::cost::trace::shape("", 0, 0, 0);
		if n <= NARROW_BASIS {
			// a narrow basis: its `n (n - 1) / 2` inner products on the calling thread. the gemm
			// kernel runs this `n x rows x n` shape at 7 GB/s, and the split above pulls the basis
			// the leaf just wrote out of this core's cache into the workers' for less work than
			// the transfer costs (measured in the recursive QR at 4096 rows, n = 3: 23 us per call
			// split, 13 us as one gemm, 3 us as inner products)
			for col in 1..n {
				for row in 0..col {
					let s = crate::linalg::matmul::dot::inner_prod(
						basis_bot.col(row).transpose(),
						Conj::Yes,
						basis_bot.col(col),
						Conj::No,
					);
					householder_factor[(row, col)] =
						householder_factor[(row, col)].clone() + s;
				}
			}
		} else if deep {
			#[cfg(feature = "rayon")]
			{
				use rayon::prelude::*;
				// exactly `threads` balanced row ranges (at least four rows each), so the split runs
				// at the width the gate chose
				let n_chunks = threads;
				let mut heap;
				let partials: &mut [T] = match stack {
					Some(stack) if n_chunks * n * n > 0 => {
						// SAFETY: every partial is written whole (`Accum::Replace`) before it is
						// read below
						let (mut buf, _) = unsafe {
							temp_mat_uninit::<T, _, _>(n * n, n_chunks, stack)
						};
						let buf = buf.as_mat_mut();
						// SAFETY: the stack's column-major `n^2 x n_chunks` block is contiguous
						unsafe {
							core::slice::from_raw_parts_mut(
								buf.as_ptr_mut(),
								n_chunks * n * n,
							)
						}
					},
					_ => {
						heap = alloc::vec![T::zero(); n_chunks * n * n];
						&mut heap
					},
				};
				let source = basis_bot;
				crate::utils::thread::with_width(
					par,
					threads,
					|mut par| {
						crate::utils::thread::for_each(
							par.reborrow(),
							n_chunks,
							partials.par_chunks_mut(n * n).enumerate(),
							|(index, part)| {
								let (lo, len) =
									crate::utils::thread::par_split_indices(
										rows, index, n_chunks,
									);
								let hi = lo + len;
								let mut part =
									MatMut::from_column_major_slice_mut(
										part, n, n,
									);
								matmul_with_conj(
									part.rb_mut(),
									Accum::Replace,
									source.subrows(lo, hi - lo).transpose(),
									Conj::Yes,
									source.subrows(lo, hi - lo),
									Conj::No,
									one(),
									Par::Seq,
								);
							},
						);
						// Reduce the per-chunk partials in parallel over the strict upper
						// triangle (`upper_len = n * (n - 1) / 2` entries):
						// - When `upper_len >= threads`, partition `0..upper_len` evenly across
						//   all `threads` in one parallel section (`O(n^2)` work per thread,
						//   balanced across the triangular shape and active even when `n < threads`),
						//   summing chunks in `0..n_chunks` order so the result is bitwise the same.
						// - When `upper_len < threads`, run an in-place binary-tree reduction over
						//   the `n_chunks` partials (`O(n^2 * log p)` tail) and add the root.
						let upper_len = n * n.saturating_sub(1) / 2;
						if upper_len >= threads {
							let parts: &[T] = &partials[..];
							let factor = householder_factor
								.rb_mut()
								.submatrix_mut(0, 0, n, n);
							let factor_ref = factor.rb();
							crate::utils::thread::for_each(
								par,
								threads,
								(0..threads).into_par_iter(),
								|tid| {
									let (lo, len) =
										crate::utils::thread::par_split_indices(
											upper_len, tid, threads,
										);
									if len == 0 {
										return;
									}
									let mut col = (((1.0
										+ libm::sqrt(1.0 + 8.0 * lo as f64))
										* 0.5) as usize)
										.max(1);
									while col * (col - 1) / 2 > lo {
										col -= 1;
									}
									while col * (col + 1) / 2 <= lo {
										col += 1;
									}
									let mut row = lo - col * (col - 1) / 2;
									let mut rem = len;
									while rem > 0 {
										let take = rem.min(col - row);
										// SAFETY: the linear ranges `[lo, lo + len)` partition
										// `0..upper_len` disjointly across `tid in 0..threads`,
										// so each `(row..row + take, col)` sub-column is disjoint.
										let mut dst = unsafe {
											factor_ref
												.col(col)
												.subrows(row, take)
												.const_cast()
										};
										for index in 0..n_chunks {
											let base =
												index * n * n + col * n + row;
											let src =
												&parts[base..base + take];
											for r in 0..take {
												dst[r] += &src[r];
											}
										}
										rem -= take;
										col += 1;
										row = 0;
									}
								},
							);
						} else if upper_len > 0 {
							reduce_strict_upper_tree(
								householder_factor.rb_mut(),
								partials,
								n,
								n_chunks,
								par,
							);
						}
					},
				);
			}
		} else {
			triangular::matmul(
				householder_factor.rb_mut(),
				acc_structure,
				Accum::Add,
				basis_bot.adjoint(),
				BlockStructure::Rectangular,
				basis_bot,
				BlockStructure::Rectangular,
				one(),
				par,
			);
		}
	} else {
		let prev_block_count =
			householder_factor.nrows().msrv_div_ceil(prev_block_size);
		let mid = (prev_block_count / 2) * prev_block_size;
		let (tau_tl, mut tau_tr, _, tau_br) =
			householder_factor.split_at_mut(mid, mid);
		let (basis_left, basis_right) = essentials.split_at_col(mid);
		let basis_right = basis_right.split_at_row(mid).1;
		join_raw(
			|parallelism| {
				join_raw(
					|parallelism| {
						upgrade_impl(
							tau_tl,
							basis_left,
							block_size,
							prev_block_size,
							parallelism,
							None,
						)
					},
					|parallelism| {
						upgrade_impl(
							tau_br,
							basis_right,
							block_size,
							prev_block_size,
							parallelism,
							None,
						)
					},
					parallelism,
				);
			},
			|mut parallelism| {
				let basis_left = basis_left.split_at_row(mid).1;
				let row_mid = basis_right.ncols();
				let (basis_left_top, basis_left_bot) =
					basis_left.split_at_row(row_mid);
				let (basis_right_top, basis_right_bot) =
					basis_right.split_at_row(row_mid);
				triangular::matmul(
					tau_tr.rb_mut(),
					BlockStructure::Rectangular,
					Accum::Replace,
					basis_left_top.adjoint(),
					BlockStructure::Rectangular,
					basis_right_top,
					BlockStructure::UnitTriangularLower,
					one(),
					parallelism.reborrow(),
				);
				matmul(
					tau_tr.rb_mut(),
					Accum::Add,
					basis_left_bot.adjoint(),
					basis_right_bot,
					one(),
					parallelism,
				);
			},
			par,
		);
	}
}
/// computes the layout of required workspace for applying a block householder
/// transformation to a right-hand-side matrix in place
pub fn apply_block_householder_on_the_left_in_place_scratch<T: ComplexField>(
	householder_basis_nrows: usize,
	block_size: usize,
	rhs_ncols: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, rhs_ncols)
}
/// computes the layout of required workspace for applying the transpose of a
/// block householder transformation to a right-hand-side matrix in place
pub fn apply_block_householder_transpose_on_the_left_in_place_scratch<
	T: ComplexField,
>(
	householder_basis_nrows: usize,
	block_size: usize,
	rhs_ncols: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, rhs_ncols)
}
/// computes the layout of required workspace for applying a block householder
/// transformation to a left-hand-side matrix in place
pub fn apply_block_householder_on_the_right_in_place_scratch<
	T: ComplexField,
>(
	householder_basis_nrows: usize,
	block_size: usize,
	lhs_nrows: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, lhs_nrows)
}
/// computes the layout of required workspace for applying the transpose of a
/// block householder transformation to a left-hand-side matrix in place
pub fn apply_block_householder_transpose_on_the_right_in_place_scratch<
	T: ComplexField,
>(
	householder_basis_nrows: usize,
	block_size: usize,
	lhs_nrows: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, lhs_nrows)
}
/// computes the layout of required workspace for applying the transpose of a
/// sequence of block householder transformations to a right-hand-side matrix in
/// place
pub fn apply_block_householder_sequence_transpose_on_the_left_in_place_scratch<
	T: ComplexField,
>(
	householder_basis_nrows: usize,
	block_size: usize,
	rhs_ncols: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, rhs_ncols)
}
/// computes the layout of required workspace for applying a sequence of block
/// householder transformations to a right-hand-side matrix in place
pub fn apply_block_householder_sequence_on_the_left_in_place_scratch<
	T: ComplexField,
>(
	householder_basis_nrows: usize,
	block_size: usize,
	rhs_ncols: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, rhs_ncols)
}
/// computes the layout of required workspace for applying the transpose of a
/// sequence of block householder transformations to a left-hand-side matrix in
/// place
pub fn apply_block_householder_sequence_transpose_on_the_right_in_place_scratch<
	T: ComplexField,
>(
	householder_basis_nrows: usize,
	block_size: usize,
	lhs_nrows: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, lhs_nrows)
}
/// computes the layout of required workspace for applying a sequence of block
/// householder transformations to a left-hand-side matrix in place
pub fn apply_block_householder_sequence_on_the_right_in_place_scratch<
	T: ComplexField,
>(
	householder_basis_nrows: usize,
	block_size: usize,
	lhs_nrows: usize,
) -> StackReq {
	let _ = householder_basis_nrows;
	temp_mat_scratch::<T>(block_size, lhs_nrows)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
#[track_caller]
fn apply_block_householder_on_the_left_in_place_generic<
	'M,
	'N,
	'K,
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T, Dim<'M>, Dim<'N>>,
	householder_factor: MatRef<'_, T, Dim<'N>, Dim<'N>>,
	conj_lhs: Conj,
	matrix: MatMut<'_, T, Dim<'M>, Dim<'K>>,
	forward: bool,
	row_major_tmp: bool,
	mut par: Par,
	stack: &mut MemStack,
) {
	assert!(all(
		householder_factor.nrows() == householder_factor.ncols(),
		householder_basis.ncols() == householder_factor.nrows(),
		matrix.nrows() == householder_basis.nrows(),
	));
	let mut matrix = matrix;
	let M = householder_basis.nrows();
	let N = householder_basis.ncols();
	// An empty block Householder transformation is the identity, so there is nothing to apply. A
	// column block that adds no rank reaches this with `N == 0`: the QR factor keeps only the
	// nonzero columns of each block, and a block that is exactly zero keeps none.
	if N.unbound() == 0 {
		return;
	}
	// The floor of the whole apply, asked once. Every parallel decision below (the rank-one split, the
	// column split, and the gates inside the products and the triangular steps) is
	// over a part of the work of the two products and the streaming of the target, at one section or
	// more, so none can pay when the whole apply does not at one section of the cheapest width (`min_cost`): the sequential path is the
	// result of all of them, and the nested calls need not ask. A QR 128 applies 59 blocks, and
	// asking each product's gate for a token that cannot pay costs 0.3 to 0.9 us per apply
	// (`Par::Team` against `Par::Seq`, 10 to 20 % of the factorization).
	if par.degree() > 1
		&& !crate::utils::cost::par_can_pay_time(
			&par,
			crate::utils::cost::block_apply_estimate::<T>(
				M.unbound(),
				N.unbound(),
				matrix.ncols().unbound(),
			),
			1,
		) {
		par = Par::Seq;
	}
	make_guard!(TAIL);
	let midpoint = M.head_partition(N, TAIL);
	// The N == 1 kernel below is one sequential rank-one update per target column, and a panel of a
	// tall blocked QR is made almost entirely of those. When the caller asks for parallelism and
	// there is enough work to pay for its temporaries, the generic path below is the better one: it
	// partitions the target's columns and threads its two matrix products, which this one cannot.
	// "Enough work" is the cost rule: one section (the column split of the generic path), the
	// unit an element of the target.
	#[cfg(feature = "par-trace")]
	crate::utils::cost::trace::shape(
		"big_rank_one",
		householder_basis.nrows().unbound(),
		N.unbound(),
		matrix.ncols().unbound(),
	);
	let big_rank_one = crate::utils::cost::par_width::<T>(
		&par,
		householder_basis
			.nrows()
			.unbound()
			.saturating_mul(matrix.ncols().unbound()),
		crate::utils::cost::rate::householder_rank_one(),
		1,
	) > 1;
	let use_simd = N.unbound() == 1
		&& T::SIMD_CAPABILITIES.is_simd()
		&& !(crate::utils::thread::parallelism_degree(&par) > 1
			&& big_rank_one);
	if let (Some(householder_basis), Some(matrix), true) = (
		householder_basis.try_as_col_major(),
		matrix.rb_mut().try_as_col_major_mut(),
		use_simd,
	) {
		struct ApplyOnLeft<'a, 'TAIL, 'K, T: ComplexField, const CONJ: bool> {
			tau_inv: &'a T,
			essential: ColRef<'a, T, Dim<'TAIL>, ContiguousFwd>,
			rhs0: RowMut<'a, T, Dim<'K>>,
			rhs: MatMut<'a, T, Dim<'TAIL>, Dim<'K>, ContiguousFwd>,
		}
		impl<'TAIL, 'K, T: ComplexField, const CONJ: bool> pulp::WithSimd
			for ApplyOnLeft<'_, 'TAIL, 'K, T, CONJ>
		{
			type Output = ();

			#[inline(always)]
			fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
				let Self {
					tau_inv,
					essential,
					mut rhs,
					mut rhs0,
				} = self;
				if rhs.nrows().unbound() == 0 {
					return;
				}
				let N = rhs.nrows();
				let K = rhs.ncols();
				let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), N);
				let indices = simd.indices();
				for idx in K.indices() {
					let col0 = rhs0.rb_mut().at_mut(idx);
					let mut col = rhs.rb_mut().col_mut(idx);
					let dot = if const { CONJ } {
						&*col0
							+ dot::inner_prod_no_conj_simd(
								simd,
								essential.rb(),
								col.rb(),
							)
					} else {
						&*col0
							+ dot::inner_prod_conj_lhs_simd(
								simd,
								essential.rb(),
								col.rb(),
							)
					};
					let k = &(-dot * tau_inv);
					*col0 += k;
					let k = simd.splat(k);

					simd_iter!(for i in [indices] {
						let mut a = simd.read(col.rb(), i);
						let b = simd.read(essential.rb(), i);
						if const { CONJ } {
							a = simd.conj_mul_add(b, k, a);
						} else {
							a = simd.mul_add(b, k, a);
						}
						simd.write(col.rb_mut(), i, a);
					});
				}
			}
		}
		let N0 = N.check(0);
		let essential = householder_basis.col(N0).split_rows_with(midpoint).1;
		let (rhs0, rhs) = matrix.split_rows_with_mut(midpoint);
		let rhs0 = rhs0.row_mut(N0);
		let tau_inv: T = householder_factor[(N0, N0)].real().recip().to_cplx();
		if const { T::IS_REAL } {
			type Apply<'a, 'TAIL, 'K, T> = ApplyOnLeft<'a, 'TAIL, 'K, T, false>;
			dispatch!(
				Apply {
					tau_inv: &tau_inv,
					essential,
					rhs,
					rhs0,
				},
				Apply,
				T
			);
		} else if matches!(conj_lhs, Conj::No) {
			type Apply<'a, 'TAIL, 'K, T> = ApplyOnLeft<'a, 'TAIL, 'K, T, false>;
			dispatch!(
				Apply {
					tau_inv: &tau_inv,
					essential,
					rhs,
					rhs0,
				},
				Apply,
				T
			);
		} else {
			type Apply<'a, 'TAIL, 'K, T> = ApplyOnLeft<'a, 'TAIL, 'K, T, true>;
			dispatch!(
				Apply {
					tau_inv: &tau_inv,
					essential,
					rhs,
					rhs0,
				},
				Apply,
				T
			);
		}
	} else {
		let (essentials_top, essentials_bot) =
			householder_basis.split_rows_with(midpoint);
		let M = matrix.nrows();
		let K = matrix.ncols();
		// `row_major_tmp`: the `N x K` temporary is the transpose of a column-major `K x N` one
		let (tmp_rows, tmp_cols) = if row_major_tmp {
			(K.unbound(), N.unbound())
		} else {
			(N.unbound(), K.unbound())
		};
		let (mut tmp, _) = unsafe {
			temp_mat_uninit::<T, usize, usize>(tmp_rows, tmp_cols, stack)
		};
		let tmp = tmp.as_mat_mut();
		let mut tmp = if row_major_tmp {
			tmp.transpose_mut()
		} else {
			tmp
		}
		.as_shape_mut(N, K);
		let threads = crate::utils::thread::parallelism_degree(&par);
		// The column split is the only parallelism when the rows are not split, so it takes
		// the whole budget and leaves `inner_parallelism` at one thread: the block apply a
		// blocked QR performs is short and wide (`N` columns of basis against the whole
		// trailing block), and capping the split at four tasks made the rest nest a second
		// region inside each -- `512 x 512` `qr_in_place` f64 at eight threads: 5.27 ms with
		// the cap, 4.74 ms with eight tasks, and `1024 x 1024`: 20.5 -> 16.9 ms.
		let mut n_tasks = Ord::min(threads, K.unbound());
		let mut split_width = threads;
		// The column split is one section over `n_tasks` participants; its work is the reduction
		// plus the two products of the update, `2 * M * N * K` multiply-adds, plus the streaming
		// of the `M * K` target
		// (`cost::block_apply_estimate`). With the multiply-adds alone this estimate was 0.6 to
		// 0.8 of the measured serial time of an `N = 8` block (`QR 128`).
		if n_tasks > 1 {
			let est = crate::utils::cost::block_apply_estimate::<T>(
				M.unbound(),
				N.unbound(),
				K.unbound(),
			);
			// the split: the widest number of tasks (at most `K`) that pays for its one section;
			// the region: the widest width that pays, shared out among the tasks
			let tasks =
				crate::utils::cost::par_width_time_upto(&par, est, 1, n_tasks);
			let width = crate::utils::cost::par_width_time(&par, est, 1);
			#[cfg(feature = "par-trace")]
			#[cfg(feature = "rayon")]
			{
				crate::utils::cost::trace::shape(
					"n_tasks",
					M.unbound(),
					N.unbound(),
					K.unbound(),
				);
				let w = core::num::NonZeroUsize::new(width.max(2)).unwrap();
				crate::utils::cost::trace_pub(
					M.unbound() * N.unbound() * K.unbound(),
					1,
					est,
					par.shape().dispatch_cost(w),
					width,
					width > 1,
					core::panic::Location::caller(),
				);
			}
			#[cfg(feature = "par-trace")]
			let (tasks, width) = match crate::utils::cost::trace::N_TASKS_MODE
				.load(core::sync::atomic::Ordering::Relaxed)
			{
				1 => {
					if (M.unbound() * K.unbound())
						.saturating_mul(4 * M.unbound())
						>= gemm::get_threading_threshold()
					{
						(n_tasks, threads)
					} else {
						(1, 1)
					}
				},
				2 => (n_tasks, threads),
				3 => (1, 1),
				_ => (tasks, width),
			};
			n_tasks = if width > 1 { tasks } else { 1 };
			split_width = width;
		}
		let func = |(mut tmp, mut matrix): (
			MatMut<'_, T, Dim<'N>>,
			MatMut<'_, T, Dim<'M>>,
		),
		            mut inner_parallelism: Par| {
			let (mut top, mut bot) =
				matrix.rb_mut().split_rows_with_mut(midpoint);
			{
				triangular::matmul_with_conj(
					tmp.rb_mut(),
					BlockStructure::Rectangular,
					Accum::Replace,
					essentials_top.transpose(),
					BlockStructure::UnitTriangularUpper,
					Conj::Yes.compose(conj_lhs),
					top.rb(),
					BlockStructure::Rectangular,
					Conj::No,
					one(),
					inner_parallelism.reborrow(),
				);
				matmul_with_conj(
					tmp.rb_mut(),
					Accum::Add,
					essentials_bot.transpose(),
					Conj::Yes.compose(conj_lhs),
					bot.rb(),
					Conj::No,
					one(),
					inner_parallelism.reborrow(),
				);
			}
			if forward {
				triangular_solve::solve_lower_triangular_in_place_with_conj(
					householder_factor.transpose(),
					Conj::Yes.compose(conj_lhs),
					tmp.rb_mut(),
					inner_parallelism.reborrow(),
				);
			} else {
				triangular_solve::solve_upper_triangular_in_place_with_conj(
					householder_factor,
					Conj::No.compose(conj_lhs),
					tmp.rb_mut(),
					inner_parallelism.reborrow(),
				);
			}
			triangular::matmul_with_conj(
				top.rb_mut(),
				BlockStructure::Rectangular,
				Accum::Add,
				essentials_top,
				BlockStructure::UnitTriangularLower,
				Conj::No.compose(conj_lhs),
				tmp.rb(),
				BlockStructure::Rectangular,
				Conj::No,
				-one::<T>(),
				inner_parallelism.reborrow(),
			);
			matmul_with_conj(
				bot.rb_mut(),
				Accum::Add,
				essentials_bot,
				Conj::No.compose(conj_lhs),
				tmp.rb(),
				Conj::No,
				-one::<T>(),
				inner_parallelism,
			);
		};
		// Which dimension of the target the tasks share. A column task reads the whole basis, so the
		// column split moves `2 * n_tasks * M * N` elements of `V`; a row task reads only its own
		// rows of `V`, so the row split moves `2 * M * N` whatever the task count
		// (tensor4all/colmat-rs#40), and pays `n_tasks` partials of `V^H C` (`N x K`) written,
		// summed and read back by every task instead. Both sides grow with `n_tasks * N`, times
		// `M` for one and `K` for the other: the rows are split while the target is much deeper
		// than it is wide. Row tasks intersecting the unit-triangular top `N` rows slice
		// `essentials_top` into its lower rectangular and diagonal triangular blocks, so `M /
		// n_tasks < N` does not fall back to the column split. The split takes three sections where
		// the column split takes one. A small basis stays in cache however many tasks read it, so
		// it keeps the column split (`ROW_SPLIT_MIN_BASIS_BYTES`).
		#[cfg(feature = "std")]
		let split_rows = should_split_rows::<T>(
			M.unbound(),
			N.unbound(),
			K.unbound(),
			n_tasks,
			&par,
		);
		#[cfg(not(feature = "std"))]
		let split_rows = false;
		#[cfg(feature = "std")]
		let grid_split = if split_rows {
			None
		} else {
			should_split_grid::<T>(
				M.unbound(),
				N.unbound(),
				K.unbound(),
				n_tasks,
				&par,
			)
		};
		#[cfg(not(feature = "std"))]
		let grid_split: Option<(usize, usize)> = None;
		if n_tasks <= 1 {
			func((tmp.as_dyn_cols_mut(), matrix.as_dyn_cols_mut()), par);
		} else if split_rows {
			#[cfg(all(feature = "rayon", feature = "std"))]
			apply_row_split(
				essentials_top.as_dyn_rows().as_dyn_cols(),
				essentials_bot.as_dyn_rows().as_dyn_cols(),
				householder_factor.as_dyn_rows().as_dyn_cols(),
				conj_lhs,
				forward,
				row_major_tmp,
				tmp.as_dyn_rows_mut().as_dyn_cols_mut(),
				matrix.as_dyn_rows_mut().as_dyn_cols_mut(),
				n_tasks,
				split_width,
				par,
			);
			#[cfg(not(all(feature = "rayon", feature = "std")))]
			unreachable!("no parallel route in this build")
		} else if let Some((row_blocks, col_blocks)) = grid_split {
			#[cfg(all(feature = "rayon", feature = "std"))]
			apply_block_split(
				essentials_top.as_dyn_rows().as_dyn_cols(),
				essentials_bot.as_dyn_rows().as_dyn_cols(),
				householder_factor.as_dyn_rows().as_dyn_cols(),
				conj_lhs,
				forward,
				row_major_tmp,
				tmp.as_dyn_rows_mut().as_dyn_cols_mut(),
				matrix.as_dyn_rows_mut().as_dyn_cols_mut(),
				row_blocks,
				col_blocks,
				split_width,
				par,
			);
			#[cfg(not(all(feature = "rayon", feature = "std")))]
			{
				let _ = (row_blocks, col_blocks);
				unreachable!("no parallel route in this build")
			}
		} else {
			#[cfg(feature = "rayon")]
			{
				use rayon::prelude::*;
				crate::utils::thread::with_width(par, split_width, |par| {
					crate::utils::thread::for_each_with_par(
						par,
						n_tasks,
						tmp.rb_mut().par_col_partition_mut(n_tasks).zip_eq(
							matrix.rb_mut().par_col_partition_mut(n_tasks),
						),
						func,
					)
				});
			}
			#[cfg(not(feature = "rayon"))]
			{
				let _ = (n_tasks, split_width, func);
				unreachable!("no parallel route in this build")
			}
		}
	}
}
/// the block apply splits the target's rows, not its columns, when the target has at least this
/// many rows per column: the row split's extra traffic is `N x K` per task against the column
/// split's `M x N`, and it takes two more sections
#[cfg(feature = "std")]
const ROW_SPLIT_MIN_DEPTH: usize = 4;
/// the smallest basis (bytes) whose rows are split: about a core's private L2. Below it the
/// re-reads are served from cache and the short row blocks cost more than they save
/// (row split / column split time, f64, 8T, i9-13900HX, column-major / row-major operands; basis /
/// target columns):
///
/// | basis | size | F | C |
/// | --- | --- | --- | --- |
/// | 512x16 / 128 | 64 KiB | 1.86 | 0.79 |
/// | 768x48 / 192 | 288 KiB | 1.26 | 0.83 |
/// | 1024x64 / 256 | 512 KiB | 1.22 | 0.76 |
/// | 4096x16 / 240 | 512 KiB | 1.03 | 0.52 |
/// | 4096x64 / 192 | 2 MiB | 0.76 | 0.72 |
/// | 2048x256 / 512 | 4 MiB | 0.96 | 0.84 |
/// | 16384x256 / 256 | 32 MiB | 0.61 | 0.84 |
#[cfg(feature = "std")]
const ROW_SPLIT_MIN_BASIS_BYTES: usize = 1 << 20;
/// Whether the block apply splits rows rather than columns for an `m x n` basis on an `m x k`
/// target with `n_tasks` tasks.
#[cfg(feature = "std")]
fn should_split_rows<T: ComplexField>(
	m: usize,
	n: usize,
	k: usize,
	n_tasks: usize,
	par: &Par,
) -> bool {
	n_tasks > 1
		&& m.saturating_mul(n)
			.saturating_mul(core::mem::size_of::<T>())
			>= ROW_SPLIT_MIN_BASIS_BYTES
		&& m >= ROW_SPLIT_MIN_DEPTH.saturating_mul(k)
		&& crate::utils::cost::par_width_time_upto(
			par,
			crate::utils::cost::block_apply_estimate::<T>(m, n, k),
			3,
			n_tasks,
		) > 1
}
/// The number of target column blocks of the two-dimensional split for an `m x k` target: one
/// for a deep target (`m >= ROW_SPLIT_MIN_DEPTH * k`, the row split), otherwise the smallest
/// number of blocks whose width is at most `(m / ROW_SPLIT_MIN_DEPTH).max(1)`, capped at `k`.
/// Each block therefore satisfies the row split's depth condition on its own (one column per
/// block when `m < ROW_SPLIT_MIN_DEPTH`), and `V` is read once per column block in each product
/// whatever the task count.
#[cfg(feature = "std")]
fn split_column_blocks(m: usize, k: usize) -> usize {
	if k <= 1 || m >= ROW_SPLIT_MIN_DEPTH.saturating_mul(k) {
		return 1;
	}
	let max_block_cols = (m / ROW_SPLIT_MIN_DEPTH).max(1);
	k.div_ceil(max_block_cols).clamp(2, k)
}
/// The row and column block counts of the two-dimensional block apply for an `m x k` target
/// with `tasks` tasks, or `None` when the column split is kept (a deep target, or at most one
/// row block). With `(r, c)`, each task reads `m / r` rows of `V` in each product and the basis
/// is read `c` times per product (`2 * c` times per call), independent of the task count.
#[cfg(feature = "std")]
fn grid_split_shape(m: usize, k: usize, tasks: usize) -> Option<(usize, usize)> {
	let c = split_column_blocks(m, k);
	if c <= 1 || tasks <= c {
		return None;
	}
	let r = tasks.div_ceil(c);
	(r > 1).then_some((r, c))
}
/// The block that owns column `idx` of `0..n` split by `par_split_indices` into `blocks`
/// contiguous blocks (`blocks <= n`).
#[cfg(all(feature = "rayon", feature = "std"))]
fn split_block_of(n: usize, blocks: usize, idx: usize) -> usize {
	let chunk = n / blocks;
	let rem = n % blocks;
	let split = rem * (chunk + 1);
	if idx < split {
		idx / (chunk + 1)
	} else {
		rem + (idx - split) / chunk
	}
}
/// Whether the block apply splits the target into row and column blocks for an `m x n` basis
/// on an `m x k` target with `tasks` tasks. The basis-size floor and the three-section cost gate
/// are the row split's; the column blocks come from [`grid_split_shape`].
#[cfg(feature = "std")]
fn should_split_grid<T: ComplexField>(
	m: usize,
	n: usize,
	k: usize,
	tasks: usize,
	par: &Par,
) -> Option<(usize, usize)> {
	if tasks <= 1
		|| m.saturating_mul(n)
			.saturating_mul(core::mem::size_of::<T>())
			< ROW_SPLIT_MIN_BASIS_BYTES
	{
		return None;
	}
	let (rows, cols) = grid_split_shape(m, k, tasks)?;
	(crate::utils::cost::par_width_time_upto(
		par,
		crate::utils::cost::block_apply_estimate::<T>(m, n, k),
		3,
		tasks,
	) > 1)
		.then_some((rows, cols))
}
#[cfg(all(test, feature = "rayon", feature = "std"))]
std::thread_local! {
	/// row-split applies started by this thread, so a test can tell which route it took
	static ROW_SPLITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
	/// two-dimensional (row and column) split applies started by this thread
	static GRID_SPLITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}
/// the row-split form of the block apply: `tmp = V^H matrix` as one partial per row task, then
/// the partials summed and solved against the factor over `tmp`'s columns, then
/// `matrix -= V tmp` by the same row tasks. Every element of `V` (including the unit-triangular
/// top `N` rows) is read by one task in each of the two products, so the basis traffic does not
/// depend on `n_tasks`.
///
/// `tmp` is the `N x K` temporary (which may come from `temp_mat_uninit` and is initialized in
/// full before being read), and `row_major_tmp` states its layout, which the partials share.
/// They live in the calling thread's reusable panel, so a warm call allocates nothing.
/// The caller guarantees `n_tasks <= K` and `M >= N`.
#[cfg(all(feature = "rayon", feature = "std"))]
#[allow(clippy::too_many_arguments)] // the kernel's operands, as its caller holds them
fn apply_row_split<T: ComplexField>(
	essentials_top: MatRef<'_, T>,
	essentials_bot: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_lhs: Conj,
	forward: bool,
	row_major_tmp: bool,
	tmp: MatMut<'_, T>,
	matrix: MatMut<'_, T>,
	n_tasks: usize,
	split_width: usize,
	par: Par,
) {
	apply_block_split(
		essentials_top,
		essentials_bot,
		householder_factor,
		conj_lhs,
		forward,
		row_major_tmp,
		tmp,
		matrix,
		n_tasks,
		1,
		split_width,
		par,
	);
}
/// the two-dimensional form of the row-split block apply: `row_blocks x col_blocks` tasks
/// partition the target into row blocks and column blocks. Each task computes its
/// `N x (K / c)` contribution to `V^H matrix` for one `(row block, column block)` pair into its
/// own partial; the partials are summed over the row blocks and solved column by column; then
/// each task updates its target block with `V_i tmp_j`. Every element of `V` is read once per
/// column block in each product (`col_blocks` times per product, `2 * col_blocks` per call),
/// independent of the task count.
///
/// `tmp` is the `N x K` temporary (which may come from `temp_mat_uninit` and is initialized in
/// full before being read), and `row_major_tmp` states its layout, which the partials share.
/// They live in the calling thread's reusable panel, so a warm call allocates nothing.
/// Asserts `col_blocks <= K`, `row_blocks <= M`, both block counts are non-zero, and `M >= N`.
/// With `col_blocks == 1` the products, reduction order and writes are those of the row split.
#[cfg(all(feature = "rayon", feature = "std"))]
#[allow(clippy::too_many_arguments)] // the kernel's operands, as its caller holds them
fn apply_block_split<T: ComplexField>(
	essentials_top: MatRef<'_, T>,
	essentials_bot: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_lhs: Conj,
	forward: bool,
	row_major_tmp: bool,
	tmp: MatMut<'_, T>,
	matrix: MatMut<'_, T>,
	row_blocks: usize,
	col_blocks: usize,
	split_width: usize,
	par: Par,
) {
	use crate::utils::thread::{
		for_each_with_par, par_split_indices, with_width,
	};
	use rayon::prelude::*;
	#[cfg(test)]
	if col_blocks > 1 {
		GRID_SPLITS.with(|count| count.set(count.get() + 1));
	} else {
		ROW_SPLITS.with(|count| count.set(count.get() + 1));
	}
	let mut tmp = tmp;
	let m = matrix.nrows();
	let n = tmp.nrows();
	let k = tmp.ncols();
	assert!(row_blocks > 0);
	assert!(col_blocks > 0);
	assert!(col_blocks <= k);
	assert!(row_blocks <= m);
	assert!(m >= n);
	let logical_tasks = row_blocks * col_blocks;
	let block_cols = k.div_ceil(col_blocks);
	let (rows, cols) = if row_major_tmp {
		(block_cols, n)
	} else {
		(n, block_cols)
	};
	let req = temp_mat_scratch::<T>(rows, cols * logical_tasks);
	crate::linalg::matmul::with_thread_panel(req, |mem| {
		let stack = MemStack::new(mem);
		let (mut partials, _) =
			temp_mat_zeroed::<T, _, _>(rows, cols * logical_tasks, stack);
		let mut partials = partials.as_mat_mut();
		with_width(par, split_width, |mut par| {
			// `partial_{i,j} = V_i^H matrix_{i,j}`
			let source = matrix.rb();
			for_each_with_par(
				par.reborrow(),
				logical_tasks,
				partials.rb_mut().par_col_partition_mut(logical_tasks).enumerate(),
				|(index, part), mut inner| {
					let row_index = index / col_blocks;
					let col_index = index % col_blocks;
					let (lo, len) = par_split_indices(m, row_index, row_blocks);
					let (col_lo, col_len) =
						par_split_indices(k, col_index, col_blocks);
					let hi = lo + len;
					let mut part = if row_major_tmp {
						part.transpose_mut()
					} else {
						part
					};
					let mut out =
						part.rb_mut().submatrix_mut(0, 0, n, col_len);
					let conj = Conj::Yes.compose(conj_lhs);
					let block = source.submatrix(lo, col_lo, len, col_len);
					if lo >= n {
						matmul_with_conj(
							out,
							Accum::Replace,
							essentials_bot.subrows(lo - n, len).transpose(),
							conj,
							block,
							Conj::No,
							one(),
							inner,
						);
					} else {
						let top_end = hi.min(n);
						let top_len = top_end - lo;
						let bot_len = hi - top_end;
						let (top, bot) = block.split_at_row(top_len);
						if lo > 0 {
							matmul_with_conj(
								out.rb_mut().subrows_mut(0, lo),
								Accum::Replace,
								essentials_top
									.submatrix(lo, 0, top_len, lo)
									.transpose(),
								conj,
								top,
								Conj::No,
								one(),
								inner.reborrow(),
							);
						}
						triangular::matmul_with_conj(
							out.rb_mut().subrows_mut(lo, top_len),
							BlockStructure::Rectangular,
							Accum::Replace,
							essentials_top
								.submatrix(lo, lo, top_len, top_len)
								.transpose(),
							BlockStructure::UnitTriangularUpper,
							conj,
							top,
							BlockStructure::Rectangular,
							Conj::No,
							one(),
							inner.reborrow(),
						);
						// Rows `top_end..n` remain zero from `temp_mat_zeroed`.
						if bot_len > 0 {
							matmul_with_conj(
								out,
								Accum::Add,
								essentials_bot.subrows(0, bot_len).transpose(),
								conj,
								bot,
								Conj::No,
								one(),
								inner,
							);
						}
					}
				},
			);
			// `tmp = T^-1 sum_i partial_{i,j}`, column by column
			let partials = partials.rb();
			let reduce_tasks = Ord::min(logical_tasks, k).max(1);
			for_each_with_par(
				par.reborrow(),
				reduce_tasks,
				tmp.rb_mut().par_col_partition_mut(reduce_tasks).enumerate(),
				|(index, mut out), inner| {
					let (col_start, col_len) =
						par_split_indices(k, index, reduce_tasks);
					if row_major_tmp {
						for j in 0..col_len {
							let col = col_start + j;
							let col_index =
								split_block_of(k, col_blocks, col);
							let (block_col_lo, _) =
								par_split_indices(k, col_index, col_blocks);
							let local_col = col - block_col_lo;
							for i in 0..n {
								let mut sum = partials
									[(local_col, col_index * n + i)]
									.clone();
								for task in 1..row_blocks {
									let partial_index =
										task * col_blocks + col_index;
									sum += partials[(
										local_col,
										partial_index * n + i,
									)]
									.clone();
								}
								if const { core::mem::needs_drop::<T>() } {
									out[(i, j)] = sum;
								} else {
									// SAFETY: `i < n == out.nrows()`,
									// `j < out.ncols()`, `out` is uniquely
									// borrowed by this task, and
									// `!needs_drop::<T>()`, so a raw write
									// initializes `tmp` (`temp_mat_uninit`)
									// without forming `&mut T` to
									// uninitialized memory.
									unsafe {
										out.ptr_inbounds_at_mut(i, j)
											.write(sum);
									}
								}
							}
						}
					} else {
						for j in 0..col_len {
							let col = col_start + j;
							let col_index =
								split_block_of(k, col_blocks, col);
							let (block_col_lo, _) =
								par_split_indices(k, col_index, col_blocks);
							let local_col = col - block_col_lo;
							for i in 0..n {
								let mut sum = partials[(
									i,
									col_index * block_cols + local_col,
								)]
								.clone();
								for task in 1..row_blocks {
									let partial_index =
										task * col_blocks + col_index;
									sum += partials[(
										i,
										partial_index * block_cols
											+ local_col,
									)]
									.clone();
								}
								if const { core::mem::needs_drop::<T>() } {
									out[(i, j)] = sum;
								} else {
									// SAFETY: `i < n == out.nrows()`,
									// `j < out.ncols()`, `out` is uniquely
									// borrowed by this task, and
									// `!needs_drop::<T>()`, so a raw write
									// initializes `tmp` (`temp_mat_uninit`)
									// without forming `&mut T` to
									// uninitialized memory.
									unsafe {
										out.ptr_inbounds_at_mut(i, j)
											.write(sum);
									}
								}
							}
						}
					}
					if forward {
						triangular_solve::solve_lower_triangular_in_place_with_conj(
							householder_factor.transpose(),
							Conj::Yes.compose(conj_lhs),
							out,
							inner,
						);
					} else {
						triangular_solve::solve_upper_triangular_in_place_with_conj(
							householder_factor,
							Conj::No.compose(conj_lhs),
							out,
							inner,
						);
					}
				},
			);
			// `matrix_{i,j} -= V_i tmp_j`
			let tmp = tmp.rb();
			let row_stride = matrix.row_stride();
			let col_stride = matrix.col_stride();
			let matrix_ptr = crate::utils::thread::Ptr(matrix.as_ptr_mut());
			let matrix_ptr = &matrix_ptr;
			for_each_with_par(
				par,
				logical_tasks,
				(0..logical_tasks).into_par_iter(),
				|index, mut inner| {
					let row_index = index / col_blocks;
					let col_index = index % col_blocks;
					let (lo, len) = par_split_indices(m, row_index, row_blocks);
					let (col_lo, col_len) =
						par_split_indices(k, col_index, col_blocks);
					let hi = lo + len;
					// SAFETY: the entry assertions guarantee `row_blocks <= m` and
					// `col_blocks <= k`, so each logical task `index` owns the
					// disjoint target block `[lo, hi) x [col_lo, col_lo + col_len)`;
					// the blocks partition the matrix, no other task or later read
					// touches it, and the strides are the matrix's.
					let block = unsafe {
						MatMut::from_raw_parts_mut(
							matrix_ptr.0.offset(
								lo as isize * row_stride
									+ col_lo as isize * col_stride,
							),
							len,
							col_len,
							row_stride,
							col_stride,
						)
					};
					let tmp_col = tmp.submatrix(0, col_lo, n, col_len);
					let conj = Conj::No.compose(conj_lhs);
					if lo >= n {
						matmul_with_conj(
							block,
							Accum::Add,
							essentials_bot.subrows(lo - n, len),
							conj,
							tmp_col,
							Conj::No,
							-one::<T>(),
							inner,
						);
					} else {
						let top_end = hi.min(n);
						let top_len = top_end - lo;
						let bot_len = hi - top_end;
						let (mut top, bot) = block.split_at_row_mut(top_len);
						triangular::matmul_with_conj(
							top.rb_mut(),
							BlockStructure::Rectangular,
							Accum::Add,
							essentials_top.submatrix(lo, lo, top_len, top_len),
							BlockStructure::UnitTriangularLower,
							conj,
							tmp_col.subrows(lo, top_len),
							BlockStructure::Rectangular,
							Conj::No,
							-one::<T>(),
							inner.reborrow(),
						);
						if lo > 0 {
							matmul_with_conj(
								top,
								Accum::Add,
								essentials_top.submatrix(lo, 0, top_len, lo),
								conj,
								tmp_col.subrows(0, lo),
								Conj::No,
								-one::<T>(),
								inner.reborrow(),
							);
						}
						if bot_len > 0 {
							matmul_with_conj(
								bot,
								Accum::Add,
								essentials_bot.subrows(0, bot_len),
								conj,
								tmp_col,
								Conj::No,
								-one::<T>(),
								inner,
							);
						}
					}
				},
			);
		});
	});
}
/// computes the product of the matrix, multiplied by the given block
/// householder transformation, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_on_the_right_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_rhs: Conj,
	matrix: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	apply_block_householder_transpose_on_the_left_in_place_with_conj(
		householder_basis,
		householder_factor,
		conj_rhs,
		matrix.transpose_mut(),
		par,
		stack,
	)
}
/// computes the product of the matrix, multiplied by the transpose of the given
/// block householder transformation, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_transpose_on_the_right_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_rhs: Conj,
	matrix: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	apply_block_householder_on_the_left_in_place_with_conj(
		householder_basis,
		householder_factor,
		conj_rhs,
		matrix.transpose_mut(),
		par,
		stack,
	)
}
/// computes the product of the given block householder transformation,
/// multiplied by `matrix`, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_on_the_left_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_lhs: Conj,
	matrix: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	make_guard!(M);
	make_guard!(N);
	make_guard!(K);
	let M = householder_basis.nrows().bind(M);
	let N = householder_basis.ncols().bind(N);
	let K = matrix.ncols().bind(K);
	apply_block_householder_on_the_left_in_place_generic(
		householder_basis.as_shape(M, N).as_dyn_stride(),
		householder_factor.as_shape(N, N).as_dyn_stride(),
		conj_lhs,
		matrix.as_shape_mut(M, K).as_dyn_stride_mut(),
		false,
		false,
		par,
		stack,
	)
}
/// computes the product of the transpose of the given block householder
/// transformation, multiplied by `matrix`, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_transpose_on_the_left_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_lhs: Conj,
	matrix: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	with_dim!(M, householder_basis.nrows());
	with_dim!(N, householder_basis.ncols());
	with_dim!(K, matrix.ncols());
	apply_block_householder_on_the_left_in_place_generic(
		householder_basis.as_shape(M, N).as_dyn_stride(),
		householder_factor.as_shape(N, N).as_dyn_stride(),
		conj_lhs.compose(Conj::Yes),
		matrix.as_shape_mut(M, K).as_dyn_stride_mut(),
		true,
		false,
		par,
		stack,
	)
}
/// [`apply_block_householder_transpose_on_the_left_in_place_with_conj`] for a `matrix` whose rows
/// are its contiguous direction, with the `V^H matrix` temporary row-major too: the two products
/// then read `matrix` along its rows, and a column-major basis is walked along its columns. With a
/// column-major temporary the reduction `V^H matrix` runs down the strided columns of `matrix`,
/// which the GEMM does not pack, and at a power-of-two row stride every step of it lands in one L1
/// set: the reduction of a `4032 x 960` transposed view of a matrix with a 1024-element leading
/// dimension against a contiguous 64-column basis is 13.4 ms with a column-major temporary and 6.4
/// ms with a row-major one at one thread, against 5.9 ms for the column-major problem (Zen 5); at
/// a 1000-element leading dimension the three are within 5%. The arithmetic is the same; the
/// scratch is `temp_mat_scratch::<T>(matrix.ncols(), block_size)`.
#[track_caller]
pub(crate) fn apply_block_householder_transpose_on_the_left_in_place_with_conj_row_major_tmp<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_lhs: Conj,
	matrix: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	with_dim!(M, householder_basis.nrows());
	with_dim!(N, householder_basis.ncols());
	with_dim!(K, matrix.ncols());
	apply_block_householder_on_the_left_in_place_generic(
		householder_basis.as_shape(M, N).as_dyn_stride(),
		householder_factor.as_shape(N, N).as_dyn_stride(),
		conj_lhs.compose(Conj::Yes),
		matrix.as_shape_mut(M, K).as_dyn_stride_mut(),
		true,
		true,
		par,
		stack,
	)
}
/// `[rhs0; rhs] <- (I - v v^H / tau) [rhs0; rhs]` for one reflector whose implicit unit head
/// meets `rhs0` and whose `essential` part meets the rows of `rhs`, in one SIMD dispatch. Four
/// target columns at a time share every load of `essential` and run four independent reduction
/// chains, so a short column is not one dependent dot, reduce and update after another.
#[allow(clippy::int_plus_one)] // `block!(1)`: one macro serves every column width
pub(crate) fn apply_reflector_small<'TAIL, T: ComplexField>(
	tau_inv: &T,
	essential: ColRef<'_, T, Dim<'TAIL>, ContiguousFwd>,
	rhs0: RowMut<'_, T>,
	rhs: MatMut<'_, T, Dim<'TAIL>, usize, ContiguousFwd>,
) {
	struct Impl<'a, 'TAIL, T: ComplexField> {
		tau_inv: &'a T,
		essential: ColRef<'a, T, Dim<'TAIL>, ContiguousFwd>,
		rhs0: RowMut<'a, T>,
		rhs: MatMut<'a, T, Dim<'TAIL>, usize, ContiguousFwd>,
	}
	impl<'TAIL, T: ComplexField> pulp::WithSimd for Impl<'_, 'TAIL, T> {
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				tau_inv,
				essential,
				mut rhs0,
				mut rhs,
			} = self;
			let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), rhs.nrows());
			let indices = simd.indices();
			let ncols = rhs.ncols();
			let mut j = 0;
			while j + 4 <= ncols {
				let (c0, rest) =
					rhs.rb_mut().get_mut(.., j..j + 4).split_at_col_mut(1);
				let (c1, rest) = rest.split_at_col_mut(1);
				let (c2, c3) = rest.split_at_col_mut(1);
				let (mut c0, mut c1, mut c2, mut c3) = (
					c0.col_mut(0),
					c1.col_mut(0),
					c2.col_mut(0),
					c3.col_mut(0),
				);
				let mut acc = [simd.zero(); 4];
				simd_iter!(for i in [indices] {
					let e = simd.read(essential, i);
					acc[0] =
						simd.conj_mul_add(e, simd.read(c0.rb(), i), acc[0]);
					acc[1] =
						simd.conj_mul_add(e, simd.read(c1.rb(), i), acc[1]);
					acc[2] =
						simd.conj_mul_add(e, simd.read(c2.rb(), i), acc[2]);
					acc[3] =
						simd.conj_mul_add(e, simd.read(c3.rb(), i), acc[3]);
				});
				let mut k = [simd.zero(); 4];
				for t in 0..4 {
					let dot = &rhs0[j + t] + simd.reduce_sum(acc[t]);
					let kt = -dot * tau_inv;
					rhs0[j + t] += &kt;
					k[t] = simd.splat(&kt);
				}
				simd_iter!(for i in [indices] {
					let e = simd.read(essential, i);
					let a = simd.mul_add(e, k[0], simd.read(c0.rb(), i));
					simd.write(c0.rb_mut(), i, a);
					let a = simd.mul_add(e, k[1], simd.read(c1.rb(), i));
					simd.write(c1.rb_mut(), i, a);
					let a = simd.mul_add(e, k[2], simd.read(c2.rb(), i));
					simd.write(c2.rb_mut(), i, a);
					let a = simd.mul_add(e, k[3], simd.read(c3.rb(), i));
					simd.write(c3.rb_mut(), i, a);
				});
				j += 4;
			}
			while j < ncols {
				let mut c = rhs.rb_mut().col_mut(j);
				let mut acc = simd.zero();
				simd_iter!(for i in [indices] {
					acc = simd.conj_mul_add(
						simd.read(essential, i),
						simd.read(c.rb(), i),
						acc,
					);
				});
				let dot = &rhs0[j] + simd.reduce_sum(acc);
				let kt = -dot * tau_inv;
				rhs0[j] += &kt;
				let k = simd.splat(&kt);
				simd_iter!(for i in [indices] {
					let a = simd.mul_add(
						simd.read(essential, i),
						k,
						simd.read(c.rb(), i),
					);
					simd.write(c.rb_mut(), i, a);
				});
				j += 1;
			}
		}
	}
	dispatch!(
		Impl {
			tau_inv,
			essential,
			rhs0,
			rhs,
		},
		Impl,
		T
	)
}
/// Two consecutive reflectors applied from the left in one pass: `v_1 = [1; e10; e1]` from row `r`
/// and `v_2 = [0; 1; e2]`, so `row0` and `row1` are the target's rows `r` and `r + 1` and `rhs` its
/// rows from `r + 2`, which both `e1` and `e2` meet. Per column `a = v_1^H c` and `b = v_2^H c` are
/// reduced together, then, applying `H_1` first (the factorization, `qr::no_pivoting::factor`'s small path),
/// `k_1 = -a / tau_1` and `k_2 = -(b + s k_1) / tau_2` with `s = v_2^H v_1` (the second reflector meets
/// the column after the first has updated it); applying `H_2` first (`reverse`, forming `Q`),
/// `k_2 = -b / tau_2` and `k_1 = -(a + s k_2) / tau_1` with `s = v_1^H v_2`. Then
/// `c += v_1 k_1 + v_2 k_2`. The reflectors are Hermitian (`tau` is real), so a pair and its adjoint
/// differ only in that order.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::int_plus_one)] // `block!(1)`: one macro serves every column width
pub(crate) fn apply_reflector_pair_small<
	'TAIL,
	T: ComplexField,
	const REVERSE: bool,
>(
	tau_inv: [&T; 2],
	s: &T,
	e10: &T,
	e1: ColRef<'_, T, Dim<'TAIL>, ContiguousFwd>,
	e2: ColRef<'_, T, Dim<'TAIL>, ContiguousFwd>,
	row0: RowMut<'_, T>,
	row1: RowMut<'_, T>,
	rhs: MatMut<'_, T, Dim<'TAIL>, usize, ContiguousFwd>,
) {
	struct Impl<'a, 'TAIL, T: ComplexField, const REVERSE: bool> {
		tau_inv: [&'a T; 2],
		s: &'a T,
		e10: &'a T,
		e1: ColRef<'a, T, Dim<'TAIL>, ContiguousFwd>,
		e2: ColRef<'a, T, Dim<'TAIL>, ContiguousFwd>,
		row0: RowMut<'a, T>,
		row1: RowMut<'a, T>,
		rhs: MatMut<'a, T, Dim<'TAIL>, usize, ContiguousFwd>,
	}
	impl<'TAIL, T: ComplexField, const REVERSE: bool> pulp::WithSimd
		for Impl<'_, 'TAIL, T, REVERSE>
	{
		type Output = ();

		#[inline(always)]
		fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
			let Self {
				tau_inv,
				s,
				e10,
				e1,
				e2,
				mut row0,
				mut row1,
				mut rhs,
			} = self;
			let simd = SimdCtx::<T, S>::new(T::simd_ctx(simd), rhs.nrows());
			let indices = simd.indices();
			let ncols = rhs.ncols();
			let e10_conj = e10.conj();
			let mut j = 0;
			macro_rules! block {
				($w:literal) => {
					while j + $w <= ncols {
						let mut cols = rhs.rb_mut().get_mut(.., j..j + $w);
						let mut acc1 = [simd.zero(); $w];
						let mut acc2 = [simd.zero(); $w];
						simd_iter!(for i in [indices] {
							let x1 = simd.read(e1, i);
							let x2 = simd.read(e2, i);
							for t in 0..$w {
								let c = simd.read(cols.rb().col(t), i);
								acc1[t] = simd.conj_mul_add(x1, c, acc1[t]);
								acc2[t] = simd.conj_mul_add(x2, c, acc2[t]);
							}
						});
						let mut k1 = [simd.zero(); $w];
						let mut k2 = [simd.zero(); $w];
						for t in 0..$w {
							let a = &row0[j + t]
								+ &e10_conj * &row1[j + t]
								+ simd.reduce_sum(acc1[t]);
							let b = &row1[j + t] + simd.reduce_sum(acc2[t]);
							let (k1t, k2t) = if const { REVERSE } {
								let k2t = -b * tau_inv[1];
								(-(a + s * &k2t) * tau_inv[0], k2t)
							} else {
								let k1t = -a * tau_inv[0];
								let k2t = -(b + s * &k1t) * tau_inv[1];
								(k1t, k2t)
							};
							row0[j + t] += &k1t;
							row1[j + t] += e10 * &k1t + &k2t;
							k1[t] = simd.splat(&k1t);
							k2[t] = simd.splat(&k2t);
						}
						simd_iter!(for i in [indices] {
							let x1 = simd.read(e1, i);
							let x2 = simd.read(e2, i);
							for t in 0..$w {
								let c = simd.read(cols.rb().col(t), i);
								let c = simd.mul_add(x1, k1[t], c);
								let c = simd.mul_add(x2, k2[t], c);
								simd.write(cols.rb_mut().col_mut(t), i, c);
							}
						});
						j += $w;
					}
				};
			}
			block!(4);
			block!(1);
		}
	}
	macro_rules! run {
		($rev:literal) => {{
			type Pair<'a, 'TAIL, T> = Impl<'a, 'TAIL, T, $rev>;
			dispatch!(
				Pair {
					tau_inv,
					s,
					e10,
					e1,
					e2,
					row0,
					row1,
					rhs,
				},
				Pair,
				T
			)
		}};
	}
	if const { REVERSE } {
		run!(true)
	} else {
		run!(false)
	}
}
/// Largest target (`nrows * ncols`) for [`apply_sequence_on_the_left_small`]. The sweep applies
/// every reflector to every column, so it gives back what it saves on calls sooner than the
/// factorization's small path, which only meets the trailing columns: on an identity target, f64
/// at one thread, `24 x 24` 5.1 us against 6.6 for the blocked sequence, `32 x 32` 8.8 against
/// 10.9, `40 x 40` 13.8 against 13.1 and `64 x 64` 39.5 against 35.1.
const SMALL_SEQUENCE_MAX_AREA: usize = 32 * 32;
/// Widest block factor for which a team still takes [`apply_sequence_on_the_left_small`]. A wide
/// block is one product the team splits: a single 32-reflector block on a `32 x 32` target takes
/// 6.1 us at eight participants against 8.4 at one, and 8.1 on the small path (f64), while the
/// blocks of 4 or 8 a small QR leaves are products too small to split, and the small path wins on
/// a team as it does on one thread.
const SMALL_SEQUENCE_TEAM_MAX_BLOCK: usize = 8;
/// [`apply_block_householder_sequence_on_the_left_in_place_with_conj`] for a small column-major
/// target, one reflector at a time from the last, two at a time where two remain
/// ([`apply_reflector_pair_small`] in its `reverse` order), instead of one block apply of a few
/// columns per block: at these sizes the block apply's products are calls whose fixed cost is the
/// whole of their time (tensor4all/colmat-rs#269). Only the diagonal of each block factor is read.
fn apply_sequence_on_the_left_small<T: ComplexField>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	matrix: MatMut<'_, T>,
) {
	let mut matrix = matrix;
	let block_size = householder_factor.nrows();
	let m = householder_basis.nrows();
	let tau_inv = |k: usize| -> T {
		householder_factor[(k % block_size, k)]
			.real()
			.recip()
			.to_cplx()
	};
	let mut end = householder_factor.ncols();
	while end > 0 {
		let k = end - 1;
		if k >= 1 && k + 1 < m {
			let r = k - 1;
			let (t1, t2) = (tau_inv(r), tau_inv(k));
			let e10 = householder_basis[(k, r)].clone();
			with_dim!(TAIL, m - k - 1);
			let e1 = householder_basis.col(r).subrows(k + 1, m - k - 1);
			let e2 = householder_basis.col(k).subrows(k + 1, m - k - 1);
			let s = e10.conj()
				+ dot::inner_prod(e1.transpose(), Conj::Yes, e2, Conj::No);
			let target = matrix.rb_mut().get_mut(r.., ..);
			let (rows01, rhs) = target.split_at_row_mut(2);
			let (r0, r1) = rows01.split_at_row_mut(1);
			apply_reflector_pair_small::<_, true>(
				[&t1, &t2],
				&s,
				&e10,
				e1.as_row_shape(TAIL).try_as_col_major().unwrap(),
				e2.as_row_shape(TAIL).try_as_col_major().unwrap(),
				r0.row_mut(0),
				r1.row_mut(0),
				rhs.as_row_shape_mut(TAIL).try_as_col_major_mut().unwrap(),
			);
			end -= 2;
		} else {
			let t = tau_inv(k);
			with_dim!(TAIL, m - k - 1);
			let essential = householder_basis.col(k).subrows(k + 1, m - k - 1);
			let target = matrix.rb_mut().get_mut(k.., ..);
			let (rhs0, rhs) = target.split_at_row_mut(1);
			apply_reflector_small(
				&t,
				essential.as_row_shape(TAIL).try_as_col_major().unwrap(),
				rhs0.row_mut(0),
				rhs.as_row_shape_mut(TAIL).try_as_col_major_mut().unwrap(),
			);
			end -= 1;
		}
	}
}
/// computes the product of a sequence of block householder transformations
/// given by `householder_basis` and `householder_factor`, multiplied by
/// `matrix`, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_sequence_on_the_left_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_lhs: Conj,
	matrix: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
) {
	let mut matrix = matrix;
	let mut stack = stack;
	let m = householder_basis.nrows();
	let n = householder_basis.ncols();
	assert!(all(
		householder_factor.nrows() > 0,
		householder_factor.ncols() == Ord::min(m, n),
	));
	let size = householder_factor.ncols();
	if T::SIMD_CAPABILITIES.is_simd()
		&& (T::IS_REAL || conj_lhs == Conj::No)
		&& householder_basis.row_stride() == 1
		&& matrix.row_stride() == 1
		&& m.saturating_mul(matrix.ncols()) <= SMALL_SEQUENCE_MAX_AREA
		&& (crate::utils::thread::parallelism_degree(&par) == 1
			|| householder_factor.nrows() <= SMALL_SEQUENCE_TEAM_MAX_BLOCK)
	{
		return apply_sequence_on_the_left_small(
			householder_basis.get(.., ..size),
			householder_factor,
			matrix,
		);
	}
	let mut j = size;
	let mut block_size = size % householder_factor.nrows();
	if block_size == 0 {
		block_size = householder_factor.nrows();
	}
	while j > 0 {
		let j_prev = j - block_size;
		block_size = householder_factor.nrows();
		let essentials = householder_basis.get(j_prev.., j_prev..j);
		let householder =
			householder_factor.get(.., j_prev..j).subrows(0, j - j_prev);
		let matrix = matrix.rb_mut().get_mut(j_prev.., ..);
		apply_block_householder_on_the_left_in_place_with_conj(
			essentials,
			householder,
			conj_lhs,
			matrix,
			par.reborrow(),
			stack.rb_mut(),
		);
		j = j_prev;
	}
}
/// computes the product of the transpose of a sequence block householder
/// transformations given by `householder_basis` and `householder_factor`,
/// multiplied by `matrix`, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_lhs: Conj,
	matrix: MatMut<'_, T>,
	mut par: Par,
	stack: &mut MemStack,
) {
	let mut matrix = matrix;
	let mut stack = stack;
	let block_size = householder_factor.nrows();
	let m = householder_basis.nrows();
	let n = householder_basis.ncols();
	assert!(all(
		householder_factor.nrows() > 0,
		householder_factor.ncols() == Ord::min(m, n),
	));
	let size = householder_factor.ncols();
	let mut j = 0;
	while j < size {
		let block_size = Ord::min(block_size, size - j);
		let essentials = householder_basis.get(j.., j..j + block_size);
		let householder = householder_factor
			.get(.., j..j + block_size)
			.subrows(0, block_size);
		let matrix = matrix.rb_mut().get_mut(j.., ..);
		apply_block_householder_transpose_on_the_left_in_place_with_conj(
			essentials,
			householder,
			conj_lhs,
			matrix,
			par.reborrow(),
			stack.rb_mut(),
		);
		j += block_size;
	}
}
/// computes the product of `matrix`, multiplied by a sequence of block
/// householder transformations given by `householder_basis` and
/// `householder_factor`, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_sequence_on_the_right_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_rhs: Conj,
	matrix: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
		householder_basis,
		householder_factor,
		conj_rhs,
		matrix.transpose_mut(),
		par,
		stack,
	)
}
/// computes the product of `matrix`, multiplied by the transpose of a sequence
/// of block householder transformations given by `householder_basis` and
/// `householder_factor`, and stores the result in `matrix`
#[track_caller]
pub fn apply_block_householder_sequence_transpose_on_the_right_in_place_with_conj<
	T: ComplexField,
>(
	householder_basis: MatRef<'_, T>,
	householder_factor: MatRef<'_, T>,
	conj_rhs: Conj,
	matrix: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
) {
	apply_block_householder_sequence_on_the_left_in_place_with_conj(
		householder_basis,
		householder_factor,
		conj_rhs,
		matrix.transpose_mut(),
		par,
		stack,
	)
}

#[cfg(test)]
mod tests {
	use super::{
		apply_block_householder_transpose_on_the_left_in_place_scratch,
		apply_block_householder_transpose_on_the_left_in_place_with_conj,
		make_householder_in_place, upgrade_householder_factor,
	};
	use crate::dyn_stack::{MemBuffer, MemStack};
	use crate::{Conj, Mat, Par};
	use num_complex::ComplexFloat;
	use reborrow::ReborrowMut;

	#[test]
	fn tiny_householder_keeps_its_reflector() {
		use super::make_qr_householder;
		use crate::Col;

		let ordinary_tail = Col::from_fn(2, |i| [4.0f64, -8.0][i]);
		let mut expected = ordinary_tail.clone();
		let normal = make_householder_in_place(&mut 3.0, expected.as_mut());
		for scale in [f64::MIN_POSITIVE / 16.0, f64::from_bits(1)] {
			let input = Col::from_fn(2, |i| ordinary_tail[i] * scale);
			let mut out = Col::zeros(2);
			let mut head = 3.0 * scale;
			let info = make_qr_householder(
				&mut head,
				out.as_mut(),
				Some(input.as_ref()),
			);
			assert!((info.tau - normal.tau).abs() < 4.0 * f64::EPSILON);
			assert!(head < 0.0 && info.norm > 0.0);
			for i in 0..2 {
				assert!((out[i] - expected[i]).abs() < 4.0 * f64::EPSILON);
				assert_eq!(input[i], ordinary_tail[i] * scale);
			}
		}
		let mut head = f64::from_bits(1);
		let mut tail = Col::<f64>::zeros(2);
		let info = make_qr_householder(&mut head, tail.as_mut(), None);
		assert_eq!(head, f64::from_bits(1));
		assert_eq!(info.tau, f64::INFINITY);
	}

	/// The `N == 1` kernel is one sequential rank-one update per target column, and it is skipped in
	/// favour of the generic path -- which partitions the columns and threads its products -- when
	/// the caller asks for threads and the update is large enough to pay for that path's
	/// temporaries. The two must compute the same map, at the sizes that take that branch and at the
	/// sizes that do not.
	fn check_f64(m: usize, k: usize) {
		// A unit-lower basis and its 1x1 compact-WY factor, as a QR panel leaves them.
		let mut a: Mat<f64> =
			Mat::from_fn(m, 1, |i, _| ((i % 7) as f64) * 0.25 - 0.75);
		let tau = {
			let mut col = a.as_mut().col_mut(0);
			let (mut head, tail) = col.rb_mut().split_at_row_mut(1);
			let tau = make_householder_in_place(&mut head[0], tail).tau;
			head[0] = 1.0;
			tau
		};
		let factor = Mat::<f64>::from_fn(1, 1, |_, _| tau);
		let target: Mat<f64> = Mat::from_fn(m, k, |i, j| {
			(((i * 5 + j * 11) % 9) as f64) * 0.125 - 0.5
		});
		let mut mem = MemBuffer::new(
			apply_block_householder_transpose_on_the_left_in_place_scratch::<f64>(
				m, 1, k,
			),
		);
		let mut sequential = target.clone();
		apply_block_householder_transpose_on_the_left_in_place_with_conj(
			a.as_ref(),
			factor.as_ref(),
			Conj::Yes,
			sequential.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
		);
		let mut threaded = target.clone();
		crate::team::with_team(4, |par| {
			apply_block_householder_transpose_on_the_left_in_place_with_conj(
				a.as_ref(),
				factor.as_ref(),
				Conj::Yes,
				threaded.as_mut(),
				par,
				MemStack::new(&mut mem),
			)
		});
		for i in 0..m {
			for j in 0..k {
				let d = (threaded[(i, j)] - sequential[(i, j)]).abs();
				assert!(d < 1e-12, "({i}, {j}): {d}");
			}
		}
	}

	/// The complex scalars take the same branch, through the conjugated kernel.
	fn check_c64(m: usize, k: usize) {
		use num_complex::Complex64 as C64;
		let mut a: Mat<C64> = Mat::from_fn(m, 1, |i, _| {
			C64::new(((i % 7) as f64) * 0.25 - 0.75, 0.125)
		});
		let tau = {
			let mut col = a.as_mut().col_mut(0);
			let (mut head, tail) = col.rb_mut().split_at_row_mut(1);
			let tau = make_householder_in_place(&mut head[0], tail).tau;
			head[0] = C64::new(1.0, 0.0);
			tau
		};
		let factor = Mat::<C64>::from_fn(1, 1, |_, _| C64::new(tau, 0.0));
		let target: Mat<C64> = Mat::from_fn(m, k, |i, j| {
			C64::new((((i * 5 + j * 11) % 9) as f64) * 0.125 - 0.5, 0.0)
		});
		let mut mem = MemBuffer::new(
			apply_block_householder_transpose_on_the_left_in_place_scratch::<C64>(
				m, 1, k,
			),
		);
		let mut sequential = target.clone();
		apply_block_householder_transpose_on_the_left_in_place_with_conj(
			a.as_ref(),
			factor.as_ref(),
			Conj::Yes,
			sequential.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
		);
		let mut threaded = target.clone();
		crate::team::with_team(4, |par| {
			apply_block_householder_transpose_on_the_left_in_place_with_conj(
				a.as_ref(),
				factor.as_ref(),
				Conj::Yes,
				threaded.as_mut(),
				par,
				MemStack::new(&mut mem),
			)
		});
		for i in 0..m {
			for j in 0..k {
				let d = (threaded[(i, j)] - sequential[(i, j)]).abs();
				assert!(d < 1e-12, "({i}, {j}): {d}");
			}
		}
	}

	/// The same for a panel of reflectors: `b > 1` splits the reduction at the unit-triangular head
	/// and gives the products both kinds of basis -- the
	/// unit-triangular top and the rectangular bottom -- and is the shape a trailing update takes.
	fn check_panel(m: usize, b: usize, k: usize) {
		check_panel_with(m, b, k, 4);
	}

	fn check_panel_with(m: usize, b: usize, k: usize, threads: usize) {
		let mut a: Mat<f64> = Mat::from_fn(m, b, |i, j| {
			if i == j {
				4.0 + i as f64
			} else {
				((i * 3 + j * 7) % 5) as f64 * 0.25 - 0.5
			}
		});
		let mut tile = Mat::<f64>::zeros(b, b);
		{
			let mut qr = a.as_mut();
			for j in 0..b {
				let mut col = qr.rb_mut().col_mut(j).subrows_mut(j, m - j);
				let (mut head, tail) = col.rb_mut().split_at_row_mut(1);
				let info = make_householder_in_place(&mut head[0], tail);
				tile[(j, j)] = info.tau;
				head[0] = 1.0;
			}
		}
		let mut factor = tile.clone();
		upgrade_householder_factor(factor.as_mut(), a.as_ref(), b, 1, Par::Seq);
		let target: Mat<f64> = Mat::from_fn(m, k, |i, j| {
			(((i * 5 + j * 11) % 9) as f64) * 0.125 - 0.5
		});
		let mut mem = MemBuffer::new(
			apply_block_householder_transpose_on_the_left_in_place_scratch::<f64>(
				m, b, k,
			),
		);
		let mut sequential = target.clone();
		apply_block_householder_transpose_on_the_left_in_place_with_conj(
			a.as_ref(),
			factor.as_ref(),
			Conj::Yes,
			sequential.as_mut(),
			Par::Seq,
			MemStack::new(&mut mem),
		);
		let mut threaded = target.clone();
		crate::team::with_team(threads, |par| {
			apply_block_householder_transpose_on_the_left_in_place_with_conj(
				a.as_ref(),
				factor.as_ref(),
				Conj::Yes,
				threaded.as_mut(),
				par,
				MemStack::new(&mut mem),
			)
		});
		for i in 0..m {
			for j in 0..k {
				let d = (threaded[(i, j)] - sequential[(i, j)]).abs();
				assert!(d < 1e-10, "({i}, {j}): {d}");
			}
		}
	}

	/// The flat branch of `upgrade_householder_factor` builds `T = diag(tau) + strict_upper(V^H V)`,
	/// and its deep half runs on one thread per task unless the reduction's rows are split across
	/// the caller's threads. Both must produce the same `T`, diagonal `tau`s included.
	fn check_upgrade(m: usize, n: usize) {
		let basis: Mat<f64> = Mat::from_fn(m, n, |i, j| {
			((i * 3 + j * 7) % 11) as f64 * 0.25 - 1.0
		});
		let taus = |tile: &mut Mat<f64>| {
			for j in 0..n {
				tile[(j, j)] = 1.5 + j as f64;
			}
		};
		let mut sequential = Mat::<f64>::zeros(n, n);
		taus(&mut sequential);
		upgrade_householder_factor(
			sequential.as_mut(),
			basis.as_ref(),
			n,
			1,
			Par::Seq,
		);
		let mut threaded = Mat::<f64>::zeros(n, n);
		taus(&mut threaded);
		crate::team::with_team(4, |par| {
			upgrade_householder_factor(
				threaded.as_mut(),
				basis.as_ref(),
				n,
				1,
				par,
			)
		});
		for col in 0..n {
			for row in 0..n {
				let d = (threaded[(row, col)] - sequential[(row, col)]).abs();
				assert!(d < 1e-12, "({row}, {col}): {d}");
			}
		}
	}

	#[test]
	fn threaded_upgrade_matches_the_sequential_one() {
		check_upgrade(4096, 16);
		check_upgrade(2048, 8);
		check_upgrade(4096, 1);
		// Below the split's floors: the products must still be right.
		check_upgrade(64, 8);
	}

	#[test]
	fn threaded_panel_matches_the_sequential_one() {
		check_panel(2048, 4, 32);
		check_panel(4096, 16, 240);
		// Short: below the split's floors, the sequential products must still be right.
		check_panel(128, 8, 16);
		// Short and wide, so the column split takes the whole eight-thread budget
		// (`n_tasks == 8`), which is the shape a blocked QR's trailing update takes.
		check_panel_with(256, 32, 224, 8);
		check_panel_with(512, 48, 464, 8);
	}

	#[test]
	fn threaded_rank_one_matches_the_sequential_one() {
		check_f64(2048, 8);
		check_f64(16384, 1);
		// Small enough to stay on the sequential kernel, which is the same map.
		check_f64(64, 8);
		check_c64(2048, 8);
		check_c64(64, 8);
	}

	/// On both paths the reflector maps its own vector to its negative -- `v^H v = 2 tau` is what
	/// makes `H v = -v` -- which is the one exact property the kernel's convention fixes.
	#[test]
	fn rank_one_negates_its_own_reflector_column() {
		let m = 2048usize;
		let mut a: Mat<f64> =
			Mat::from_fn(m, 1, |i, _| if i % 13 == 0 { 3.0 } else { 0.25 });
		let tau = {
			let mut col = a.as_mut().col_mut(0);
			let (mut head, tail) = col.rb_mut().split_at_row_mut(1);
			let tau = make_householder_in_place(&mut head[0], tail).tau;
			head[0] = 1.0;
			tau
		};
		let factor = Mat::<f64>::from_fn(1, 1, |_, _| tau);
		let mut mem = MemBuffer::new(
			apply_block_householder_transpose_on_the_left_in_place_scratch::<f64>(
				m, 1, 1,
			),
		);
		let mut run = |par: Par<'_>| {
			let mut out = a.clone();
			apply_block_householder_transpose_on_the_left_in_place_with_conj(
				a.as_ref(),
				factor.as_ref(),
				Conj::Yes,
				out.as_mut(),
				par,
				MemStack::new(&mut mem),
			);
			let err = (0..m)
				.map(|i| (out[(i, 0)] + a[(i, 0)]).abs())
				.fold(0.0, f64::max);
			assert!(err < 1e-12, "{err}");
		};
		run(Par::Seq);
		crate::team::with_team(4, run);
	}
}
#[cfg(test)]
mod gate_tests {
	//! The parallel routes behind the cost gates (`utils::cost`) agree with the serial ones, at
	//! sizes where the derived floors of a team token (`crate::team::with_team(4, ..)`, 0.7 us of
	//! dispatch per section on the Zen 5 row, so 2 us of serial work per section) are exceeded, and
	//! the decision itself is what `utils::cost` tests.
	use super::*;
	use crate::c64;
	use crate::linalg::matmul::triangular::{
		BlockStructure, matmul as tmatmul,
	};

	fn fill<T: ComplexField<Real = f64>>(
		m: usize,
		n: usize,
		seed: usize,
	) -> Mat<T> {
		Mat::from_fn(m, n, |i, j| {
			let h = (i * 2654435761usize)
				.wrapping_add(j * 40503)
				.wrapping_add(seed * 977)
				% 1000;
			from_f64::<T>(h as f64 / 500.0 - 1.0)
		})
	}
	fn close<T: ComplexField<Real = f64>>(a: MatRef<'_, T>, b: MatRef<'_, T>) {
		let mut err = 0.0f64;
		let mut scale = 1.0f64;
		for j in 0..a.ncols() {
			for i in 0..a.nrows() {
				let diff = (a[(i, j)].clone() - b[(i, j)].clone()).abs();
				core::assert!(
					diff.is_finite(),
					"non-finite difference at ({i}, {j}): {diff}"
				);
				err = err.max(diff);
				scale = scale.max(a[(i, j)].abs());
			}
		}
		core::assert!(err <= 1e-9 * scale, "error {err}, scale {scale}");
	}

	#[test]
	#[should_panic(expected = "non-finite difference")]
	fn close_rejects_nan() {
		let expected = Mat::<f64>::zeros(1, 1);
		let actual = Mat::from_fn(1, 1, |_, _| f64::NAN);
		close(expected.as_ref(), actual.as_ref());
	}

	#[test]
	#[should_panic(expected = "non-finite difference")]
	fn close_rejects_partial_nan_c64() {
		let expected = Mat::from_fn(2, 1, |i, _| {
			if i == 0 {
				c64::new(1.0, -0.5)
			} else {
				c64::new(0.0, 0.0)
			}
		});
		let actual = Mat::from_fn(2, 1, |i, _| {
			if i == 0 {
				c64::new(1.0, -0.5)
			} else {
				c64::new(0.0, f64::NAN)
			}
		});
		close(expected.as_ref(), actual.as_ref());
	}

	fn apply<T: ComplexField<Real = f64>>(
		m: usize,
		n: usize,
		k: usize,
		par: Par,
	) -> Mat<T> {
		let basis = fill::<T>(m, n, 1);
		let mut factor = fill::<T>(n, n, 2);
		for i in 0..n {
			factor[(i, i)] = from_f64::<T>(2.0 + i as f64 * 0.01);
		}
		let mut target = fill::<T>(m, k, 3);
		let mut mem = dyn_stack::MemBuffer::new(
			apply_block_householder_on_the_left_in_place_scratch::<T>(m, n, k),
		);
		apply_block_householder_on_the_left_in_place_with_conj(
			basis.as_ref(),
			factor.as_ref(),
			Conj::No,
			target.as_mut(),
			par,
			MemStack::new(&mut mem),
		);
		target
	}

	fn check_apply<T: ComplexField<Real = f64>>(mut par: Par<'_>) {
		// rank one: `N == 1`, 0.5 million target elements
		// column split: tall target and wide target
		for (m, n, k) in [
			(2048, 16, 96),
			(2048, 1, 256),
			(512, 16, 1024),
			(4096, 32, 64),
		] {
			let seq = apply::<T>(m, n, k, Par::Seq);
			let par = apply::<T>(m, n, k, par.reborrow());
			close(seq.as_ref(), par.as_ref());
		}
	}

	/// The row split (tensor4all/colmat-rs#40) computes the serial map: both directions, both
	/// conjugations, column- and row-major operands, the row-major temporary, and extents that do
	/// not divide evenly among the tasks. `ROW_SPLITS` shows that the route was taken.
	#[cfg(all(feature = "rayon", feature = "std"))]
	fn check_row_split_shape<T: ComplexField<Real = f64>>(
		m: usize,
		n: usize,
		k: usize,
		mut par: Par<'_>,
		mixed: impl Fn(f64) -> T,
	) {
		type Apply<T> = fn(
			MatRef<'_, T>,
			MatRef<'_, T>,
			Conj,
			MatMut<'_, T>,
			Par,
			&mut MemStack,
		);
		let applies: [Apply<T>; 3] = [
			apply_block_householder_on_the_left_in_place_with_conj::<T>,
			apply_block_householder_transpose_on_the_left_in_place_with_conj::<T>,
			apply_block_householder_transpose_on_the_left_in_place_with_conj_row_major_tmp::<T>,
		];
		let fill = |m: usize, n: usize, seed: usize| {
			Mat::<T>::from_fn(m, n, |i, j| {
				let h = (i * 7919 + j * 104729 + seed * 977) % 1000;
				mixed(h as f64 / 500.0 - 1.0)
			})
		};
		let basis = fill(m, n, 1);
		let mut factor = fill(n, n, 2);
		for i in 0..n {
			// a dominant diagonal keeps the random triangle's solve well conditioned
			factor[(i, i)] = from_f64::<T>(100.0);
		}
		let target = fill(m, k, 3);
		let basis_t = basis.transpose().to_owned();
		let target_t = target.transpose().to_owned();
		let mut mem = dyn_stack::MemBuffer::new(
			temp_mat_scratch::<T>(n, k).or(temp_mat_scratch::<T>(k, n)),
		);
		for (which, apply) in applies.iter().enumerate() {
			for conj in [Conj::No, Conj::Yes] {
				for row_major in [false, true] {
					let v = if row_major {
						basis_t.as_ref().transpose()
					} else {
						basis.as_ref()
					};
					let mut run = |par: Par| {
						let mut out = if row_major {
							target_t.clone()
						} else {
							target.clone()
						};
						let view = if row_major {
							out.as_mut().transpose_mut()
						} else {
							out.as_mut()
						};
						apply(
							v,
							factor.as_ref(),
							conj,
							view,
							par,
							MemStack::new(&mut mem),
						);
						if row_major {
							out.transpose().to_owned()
						} else {
							out
						}
					};
					let seq = run(Par::Seq);
					let before = ROW_SPLITS.with(|count| count.get());
					let split = run(par.reborrow());
					core::assert!(
						ROW_SPLITS.with(|count| count.get()) == before + 1,
						"no row split for ({m}, {n}, {k}): entry {which}, row major {row_major}"
					);
					close(seq.as_ref(), split.as_ref());
				}
			}
		}
	}

	#[test]
	#[cfg(all(feature = "rayon", feature = "std"))]
	fn block_apply_row_split_agrees_with_serial() {
		crate::team::with_team(4, |mut par| {
			check_row_split_shape::<f64>(8195, 33, 67, par.reborrow(), |x| x);
			check_row_split_shape::<c64>(8195, 33, 67, par, |x| {
				c64::new(x, 0.5 - x * x)
			});
		});
	}

	/// When `M / n_tasks < N`, row tasks slice the unit-triangular `essentials_top` block
	/// (tasks strictly inside `0..N`, strictly interior `0 < lo < hi < N`, straddling `N`, and
	/// `M == N` with empty `essentials_bot`) instead of falling back to the column split
	/// (tensor4all/colmat-rs#40).
	#[test]
	#[cfg(all(feature = "rayon", feature = "std"))]
	fn block_apply_row_split_splits_top_triangle_agrees_with_serial() {
		crate::team::with_team(4, |mut par| {
			for (m, n, k) in [(771, 257, 67), (515, 389, 67), (512, 512, 64)] {
				core::assert!(m / 4 < n);
				check_row_split_shape::<f64>(m, n, k, par.reborrow(), |x| x);
				check_row_split_shape::<c64>(m, n, k, par.reborrow(), |x| {
					c64::new(x, 0.5 - x * x)
				});
			}
		});
	}

	/// Issue #40's 32T/64T grid shapes (`M / n_tasks < N`) pass `should_split_rows`, and
	/// `apply_row_split` agrees with `Par::Seq` when run with 32 or 64 row tasks on a 4-thread
	/// CI team.
	#[test]
	#[cfg(all(feature = "rayon", feature = "std"))]
	fn block_apply_row_split_high_task_count_grid() {
		fn check_direct<T: ComplexField<Real = f64>>(
			m: usize,
			n: usize,
			k: usize,
			n_tasks: usize,
			mut par: Par<'_>,
			mixed: impl Fn(f64) -> T,
		) {
			let fill = |rows: usize, cols: usize, seed: usize| {
				Mat::<T>::from_fn(rows, cols, |i, j| {
					let h = (i * 7919 + j * 104729 + seed * 977) % 1000;
					mixed(h as f64 / 500.0 - 1.0)
				})
			};
			let basis = fill(m, n, 1);
			let mut factor = fill(n, n, 2);
			for i in 0..n {
				factor[(i, i)] = from_f64::<T>(100.0);
			}
			let target = fill(m, k, 3);
			let basis_t = basis.transpose().to_owned();
			let target_t = target.transpose().to_owned();
			let mut seq_mem = dyn_stack::MemBuffer::new(
				temp_mat_scratch::<T>(n, k).or(temp_mat_scratch::<T>(k, n)),
			);
			let mut tmp_buf = dyn_stack::MemBuffer::new(
				temp_mat_scratch::<T>(n, k).or(temp_mat_scratch::<T>(k, n)),
			);
			for (forward, row_major_tmp) in
				[(false, false), (true, false), (true, true)]
			{
				for row_major in [false, true] {
					let v = if row_major {
						basis_t.as_ref().transpose()
					} else {
						basis.as_ref()
					};
					let mut seq_out = if row_major {
						target_t.clone()
					} else {
						target.clone()
					};
					{
						let view = if row_major {
							seq_out.as_mut().transpose_mut()
						} else {
							seq_out.as_mut()
						};
						if !forward {
							apply_block_householder_on_the_left_in_place_with_conj(
								v,
								factor.as_ref(),
								Conj::No,
								view,
								Par::Seq,
								MemStack::new(&mut seq_mem),
							);
						} else if !row_major_tmp {
							apply_block_householder_transpose_on_the_left_in_place_with_conj(
								v,
								factor.as_ref(),
								Conj::No,
								view,
								Par::Seq,
								MemStack::new(&mut seq_mem),
							);
						} else {
							apply_block_householder_transpose_on_the_left_in_place_with_conj_row_major_tmp(
								v,
								factor.as_ref(),
								Conj::No,
								view,
								Par::Seq,
								MemStack::new(&mut seq_mem),
							);
						}
					}
					let seq = if row_major {
						seq_out.transpose().to_owned()
					} else {
						seq_out
					};

					let mut par_out = if row_major {
						target_t.clone()
					} else {
						target.clone()
					};
					{
						let view = if row_major {
							par_out.as_mut().transpose_mut()
						} else {
							par_out.as_mut()
						};
						let (v_top, v_bot) = v.split_at_row(n);
						let (tr, tc) =
							if row_major_tmp { (k, n) } else { (n, k) };
						let (mut tmp, _) = unsafe {
							temp_mat_uninit::<T, _, _>(
								tr,
								tc,
								MemStack::new(&mut tmp_buf),
							)
						};
						let tmp = tmp.as_mat_mut();
						let tmp = if row_major_tmp {
							tmp.transpose_mut()
						} else {
							tmp
						};
						let conj_lhs =
							if forward { Conj::Yes } else { Conj::No };
						apply_row_split(
							v_top,
							v_bot,
							factor.as_ref(),
							conj_lhs,
							forward,
							row_major_tmp,
							tmp,
							view,
							n_tasks,
							par.degree(),
							par.reborrow(),
						);
					}
					let got = if row_major {
						par_out.transpose().to_owned()
					} else {
						par_out
					};
					close(seq.as_ref(), got.as_ref());
				}
			}
		}

		crate::team::with_team(4, |mut par| {
			for (m, n, k, n_tasks) in [
				(4096, 256, 256, 32),
				(4096, 256, 256, 64),
				(4096, 96, 160, 64),
				(4032, 64, 192, 64),
			] {
				core::assert!(m / n_tasks < n);
				core::assert!(
					should_split_rows::<f64>(m, n, k, n_tasks, &par),
					"f64 should_split_rows false for ({m}, {n}, {k}) at {n_tasks} tasks"
				);
				core::assert!(
					should_split_rows::<c64>(m, n, k, n_tasks, &par),
					"c64 should_split_rows false for ({m}, {n}, {k}) at {n_tasks} tasks"
				);
			}
			check_direct::<f64>(515, 257, 67, 32, par.reborrow(), |x| x);
			check_direct::<c64>(515, 257, 67, 64, par.reborrow(), |x| {
				c64::new(x, 0.5 - x * x)
			});
			check_direct::<f64>(4032, 64, 192, 64, par.reborrow(), |x| x);
			check_direct::<c64>(4032, 64, 192, 64, par, |x| {
				c64::new(x, 0.5 - x * x)
			});
		});
	}

	/// The two-dimensional split's shape helper bounds the basis reads per call by the
	/// shape's column blocks, independent of the task count, and per-task basis reads do not
	/// grow with the task count (tensor4all/colmat-rs#40).
	#[test]
	#[cfg(feature = "std")]
	fn grid_split_bounds_basis_reads_by_shape() {
		// Deep targets keep the row split: one column block.
		assert_eq!(split_column_blocks(4096, 256), 1);
		assert_eq!(split_column_blocks(512, 64), 1);
		assert_eq!(grid_split_shape(4096, 256, 64), None);
		// A target twice as wide as it is deep needs two column blocks so each block
		// satisfies the row split's four-rows-per-column depth condition.
		assert_eq!(split_column_blocks(512, 256), 2);
		assert_eq!(split_column_blocks(1024, 1024), 4);
		// Rows that are not a multiple of four keep the width bound: with
		// `floor(515 / 4) = 128`, four blocks would leave `ceil(515 / 4) = 129`
		// columns, so five blocks are needed.
		assert_eq!(split_column_blocks(515, 515), 5);
		for (m, k) in [(6usize, 10usize), (515, 515), (511, 1023), (512, 256)] {
			let c = split_column_blocks(m, k);
			if m >= 4 * k || k <= 1 {
				assert_eq!(c, 1);
			} else {
				let max_block_cols = (m / 4).max(1);
				core::assert!(c >= 2 && c <= k);
				core::assert!(
					k.div_ceil(c) <= max_block_cols,
					"({m}, {k}): c {c} leaves {} columns > {max_block_cols}",
					k.div_ceil(c)
				);
				if c > 2 {
					core::assert!(
						k.div_ceil(c - 1) > max_block_cols,
						"({m}, {k}): c {c} is not minimal"
					);
				}
			}
		}
		assert_eq!(grid_split_shape(512, 256, 2), None);
		assert_eq!(grid_split_shape(512, 256, 4), Some((2, 2)));
		assert_eq!(grid_split_shape(512, 256, 8), Some((4, 2)));

		let v_bytes = 512usize * 256 * core::mem::size_of::<f64>();
		let reads = |tasks: usize| -> usize {
			match grid_split_shape(512, 256, tasks) {
				Some((_rows, cols)) => 2 * cols * v_bytes,
				None => 2 * tasks * v_bytes,
			}
		};
		let baseline = reads(2);
		assert_eq!(baseline, 4 * v_bytes);
		for tasks in [2usize, 3, 4, 8, 16, 32, 64] {
			assert_eq!(reads(tasks), baseline, "tasks {tasks}");
		}
		let per_task = |tasks: usize| -> usize {
			match grid_split_shape(512, 256, tasks) {
				Some((rows, _cols)) => 2 * v_bytes / rows,
				None => 2 * v_bytes,
			}
		};
		let mut previous = usize::MAX;
		for tasks in [2usize, 3, 4, 8, 16, 32, 64] {
			let current = per_task(tasks);
			core::assert!(
				current <= previous,
				"per-task V bytes grew at {tasks} tasks: {current} > {previous}"
			);
			previous = current;
		}
		// A wider target splits into more column blocks from its shape; the cap stays
		// independent of the task count.
		assert_eq!(split_column_blocks(512, 1024), 8);
		let wide = |tasks: usize| -> usize {
			match grid_split_shape(512, 1024, tasks) {
				Some((rows, cols)) => {
					assert_eq!(rows, tasks.div_ceil(cols));
					2 * cols * v_bytes
				},
				None => 2 * tasks * v_bytes,
			}
		};
		assert_eq!(wide(16), 2 * 8 * v_bytes);
		assert_eq!(wide(32), 2 * 8 * v_bytes);
		assert_eq!(wide(64), 2 * 8 * v_bytes);
	}

	/// The two-dimensional split agrees with `Par::Seq` in both directions, both
	/// conjugations, both operand layouts and the row-major temporary, and the route
	/// counter shows it was taken (tensor4all/colmat-rs#40).
	#[test]
	#[cfg(all(feature = "rayon", feature = "std"))]
	fn block_apply_grid_split_agrees_with_serial() {
		fn check<T: ComplexField<Real = f64>>(
			mut par: Par<'_>,
			mixed: impl Fn(f64) -> T,
		) {
			type Apply<T> = fn(
				MatRef<'_, T>,
				MatRef<'_, T>,
				Conj,
				MatMut<'_, T>,
				Par,
				&mut MemStack,
			);
			let applies: [Apply<T>; 3] = [
				apply_block_householder_on_the_left_in_place_with_conj::<T>,
				apply_block_householder_transpose_on_the_left_in_place_with_conj::<T>,
				apply_block_householder_transpose_on_the_left_in_place_with_conj_row_major_tmp::<T>,
			];
			let fill = |rows: usize, cols: usize, seed: usize| {
				Mat::<T>::from_fn(rows, cols, |i, j| {
					let h = (i * 7919 + j * 104729 + seed * 977) % 1000;
					mixed(h as f64 / 500.0 - 1.0)
				})
			};
			let (m, n, k) = (512usize, 256usize, 256usize);
			assert_eq!(super::grid_split_shape(m, k, 4), Some((2, 2)));
			let basis = fill(m, n, 1);
			let mut factor = fill(n, n, 2);
			for i in 0..n {
				factor[(i, i)] = from_f64::<T>(100.0);
			}
			let target = fill(m, k, 3);
			let basis_t = basis.transpose().to_owned();
			let target_t = target.transpose().to_owned();
			let mut mem = dyn_stack::MemBuffer::new(
				temp_mat_scratch::<T>(n, k).or(temp_mat_scratch::<T>(k, n)),
			);
			for (which, apply) in applies.iter().enumerate() {
				for conj in [Conj::No, Conj::Yes] {
					for row_major in [false, true] {
						let v = if row_major {
							basis_t.as_ref().transpose()
						} else {
							basis.as_ref()
						};
						let mut run = |par: Par| {
							let mut out = if row_major {
								target_t.clone()
							} else {
								target.clone()
							};
							let view = if row_major {
								out.as_mut().transpose_mut()
							} else {
								out.as_mut()
							};
							apply(
								v,
								factor.as_ref(),
								conj,
								view,
								par,
								MemStack::new(&mut mem),
							);
							if row_major {
								out.transpose().to_owned()
							} else {
								out
							}
						};
						let seq = run(Par::Seq);
						let before_grid =
							GRID_SPLITS.with(|count| count.get());
						let before_row =
							ROW_SPLITS.with(|count| count.get());
						let split = run(par.reborrow());
						assert_eq!(
							GRID_SPLITS.with(|count| count.get()),
							before_grid + 1,
							"no grid split for ({m}, {n}, {k}): entry {which}, conj {conj:?}, row major {row_major}"
						);
						assert_eq!(
							ROW_SPLITS.with(|count| count.get()),
							before_row,
							"row split used for ({m}, {n}, {k}): entry {which}, row major {row_major}"
						);
						close(seq.as_ref(), split.as_ref());
					}
				}
			}
		}
		crate::team::with_team(4, |mut par| {
			check::<f64>(par.reborrow(), |x| x);
			check::<c64>(par, |x| c64::new(x, 0.5 - x * x));
		});
	}

	/// The two-dimensional split's boundary branches: `split_block_of`'s remainder
	/// partition, trailing partial column padding, reduction tasks crossing column-block
	/// boundaries, `r * c > tasks`, interior and straddling top-triangle row blocks with
	/// `m % r != 0` and `m == n`, and the gates that keep the column split
	/// (tensor4all/colmat-rs#40).
	#[test]
	#[cfg(all(feature = "rayon", feature = "std"))]
	fn block_apply_grid_split_boundaries_agree_with_serial() {
		for (n, blocks) in [(10usize, 3usize), (67, 3), (260, 3), (515, 5), (8, 1)] {
			for idx in 0..n {
				let owner = super::split_block_of(n, blocks, idx);
				let (lo, len) =
					crate::utils::thread::par_split_indices(n, owner, blocks);
				core::assert!(
					idx >= lo && idx < lo + len,
					"n {n}, blocks {blocks}, idx {idx}: owner {owner} span {lo}..{}",
					lo + len
				);
			}
		}

		fn check_direct<T: ComplexField<Real = f64>>(
			m: usize,
			n: usize,
			k: usize,
			row_blocks: usize,
			col_blocks: usize,
			mut par: Par<'_>,
			mixed: impl Fn(f64) -> T,
		) {
			let fill = |rows: usize, cols: usize, seed: usize| {
				Mat::<T>::from_fn(rows, cols, |i, j| {
					let h = (i * 7919 + j * 104729 + seed * 977) % 1000;
					mixed(h as f64 / 500.0 - 1.0)
				})
			};
			let basis = fill(m, n, 1);
			let mut factor = fill(n, n, 2);
			for i in 0..n {
				factor[(i, i)] = from_f64::<T>(100.0);
			}
			let target = fill(m, k, 3);
			let basis_t = basis.transpose().to_owned();
			let target_t = target.transpose().to_owned();
			let mut seq_mem = dyn_stack::MemBuffer::new(
				temp_mat_scratch::<T>(n, k).or(temp_mat_scratch::<T>(k, n)),
			);
			let mut tmp_buf = dyn_stack::MemBuffer::new(
				temp_mat_scratch::<T>(n, k).or(temp_mat_scratch::<T>(k, n)),
			);
			for (forward, row_major_tmp) in
				[(false, false), (true, false), (true, true)]
			{
				for row_major in [false, true] {
					let v = if row_major {
						basis_t.as_ref().transpose()
					} else {
						basis.as_ref()
					};
					let mut seq_out = if row_major {
						target_t.clone()
					} else {
						target.clone()
					};
					{
						let view = if row_major {
							seq_out.as_mut().transpose_mut()
						} else {
							seq_out.as_mut()
						};
						if !forward {
							apply_block_householder_on_the_left_in_place_with_conj(
								v,
								factor.as_ref(),
								Conj::No,
								view,
								Par::Seq,
								MemStack::new(&mut seq_mem),
							);
						} else if !row_major_tmp {
							apply_block_householder_transpose_on_the_left_in_place_with_conj(
								v,
								factor.as_ref(),
								Conj::No,
								view,
								Par::Seq,
								MemStack::new(&mut seq_mem),
							);
						} else {
							apply_block_householder_transpose_on_the_left_in_place_with_conj_row_major_tmp(
								v,
								factor.as_ref(),
								Conj::No,
								view,
								Par::Seq,
								MemStack::new(&mut seq_mem),
							);
						}
					}
					let seq = if row_major {
						seq_out.transpose().to_owned()
					} else {
						seq_out
					};

					let mut par_out = if row_major {
						target_t.clone()
					} else {
						target.clone()
					};
					{
						let view = if row_major {
							par_out.as_mut().transpose_mut()
						} else {
							par_out.as_mut()
						};
						let (v_top, v_bot) = v.split_at_row(n);
						let (tr, tc) =
							if row_major_tmp { (k, n) } else { (n, k) };
						let (mut tmp, _) = unsafe {
							temp_mat_uninit::<T, _, _>(
								tr,
								tc,
								MemStack::new(&mut tmp_buf),
							)
						};
						let tmp = tmp.as_mat_mut();
						let tmp = if row_major_tmp {
							tmp.transpose_mut()
						} else {
							tmp
						};
						let conj_lhs =
							if forward { Conj::Yes } else { Conj::No };
						let before_grid =
							GRID_SPLITS.with(|count| count.get());
						let before_row =
							ROW_SPLITS.with(|count| count.get());
						apply_block_split(
							v_top,
							v_bot,
							factor.as_ref(),
							conj_lhs,
							forward,
							row_major_tmp,
							tmp,
							view,
							row_blocks,
							col_blocks,
							par.degree(),
							par.reborrow(),
						);
						assert_eq!(
							GRID_SPLITS.with(|count| count.get()),
							before_grid + 1,
							"no grid split for ({m}, {n}, {k}) with {row_blocks}x{col_blocks}"
						);
						assert_eq!(
							ROW_SPLITS.with(|count| count.get()),
							before_row,
							"row split used for ({m}, {n}, {k}) with {row_blocks}x{col_blocks}"
						);
					}
					let got = if row_major {
						par_out.transpose().to_owned()
					} else {
						par_out
					};
					close(seq.as_ref(), got.as_ref());
				}
			}
		}

		crate::team::with_team(4, |mut par| {
			// k = 260, c = 3, r = 2: reduction tasks cross the column-block boundaries
			// at 87 and 174, the last column block is padded from 86 to 87 columns, and
			// `r * c = 6 > 4` threads.
			check_direct::<f64>(512, 256, 260, 2, 3, par.reborrow(), |x| x);
			check_direct::<c64>(512, 256, 260, 2, 3, par.reborrow(), |x| {
				c64::new(x, 0.5 - x * x)
			});
			// Interior and straddling top-triangle row blocks, `m % r != 0`, and a
			// trailing partial column (`67 / 3` leaves a 22-column last block).
			check_direct::<f64>(515, 257, 67, 3, 3, par.reborrow(), |x| x);
			check_direct::<c64>(515, 257, 67, 3, 3, par.reborrow(), |x| {
				c64::new(x, 0.5 - x * x)
			});
			// `m == n`: every row block is inside the unit-triangular top triangle.
			check_direct::<f64>(259, 259, 67, 3, 3, par.reborrow(), |x| x);
			check_direct::<c64>(259, 259, 67, 3, 3, par, |x| {
				c64::new(x, 0.5 - x * x)
			});
		});

		// Gates that keep the column split: the grid route counter stays zero.
		crate::team::with_team(4, |mut par| {
			assert_eq!(super::split_column_blocks(512, 256), 2);
			core::assert!(
				super::should_split_grid::<f64>(512, 256, 256, 4, &par)
					.is_some()
			);
			core::assert!(
				super::should_split_grid::<f64>(512, 128, 256, 4, &par)
					.is_none()
			);
			core::assert!(
				super::should_split_grid::<f64>(512, 256, 256, 2, &par)
					.is_none()
			);
			let before_grid = GRID_SPLITS.with(|count| count.get());
			let before_row = ROW_SPLITS.with(|count| count.get());
			let basis = Mat::<f64>::from_fn(512, 128, |i, j| {
				((i * 7 + j * 13) % 17) as f64 * 0.1 - 0.8
			});
			let mut factor = Mat::<f64>::zeros(128, 128);
			for i in 0..128 {
				factor[(i, i)] = 100.0;
			}
			let mut target = Mat::<f64>::from_fn(512, 256, |i, j| {
				((i * 5 + j * 11) % 19) as f64 * 0.1 - 0.9
			});
			let mut mem = dyn_stack::MemBuffer::new(
				apply_block_householder_on_the_left_in_place_scratch::<f64>(
					512, 128, 256,
				),
			);
			apply_block_householder_on_the_left_in_place_with_conj(
				basis.as_ref(),
				factor.as_ref(),
				Conj::No,
				target.as_mut(),
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			assert_eq!(GRID_SPLITS.with(|count| count.get()), before_grid);
			assert_eq!(ROW_SPLITS.with(|count| count.get()), before_row);
		});
		crate::team::with_team(2, |mut par| {
			let before_grid = GRID_SPLITS.with(|count| count.get());
			let before_row = ROW_SPLITS.with(|count| count.get());
			let basis = Mat::<f64>::from_fn(512, 256, |i, j| {
				((i * 7 + j * 13) % 17) as f64 * 0.1 - 0.8
			});
			let mut factor = Mat::<f64>::zeros(256, 256);
			for i in 0..256 {
				factor[(i, i)] = 100.0;
			}
			let mut target = Mat::<f64>::from_fn(512, 256, |i, j| {
				((i * 5 + j * 11) % 19) as f64 * 0.1 - 0.9
			});
			let mut mem = dyn_stack::MemBuffer::new(
				apply_block_householder_on_the_left_in_place_scratch::<f64>(
					512, 256, 256,
				),
			);
			apply_block_householder_on_the_left_in_place_with_conj(
				basis.as_ref(),
				factor.as_ref(),
				Conj::No,
				target.as_mut(),
				par.reborrow(),
				MemStack::new(&mut mem),
			);
			assert_eq!(GRID_SPLITS.with(|count| count.get()), before_grid);
			assert_eq!(ROW_SPLITS.with(|count| count.get()), before_row);
		});
	}

	#[test]
	fn block_apply_gates_agree_with_serial() {
		crate::team::with_team(4, |mut par| {
			check_apply::<f64>(par.reborrow());
			check_apply::<c64>(par);
		});
	}

	fn upgrade<T: ComplexField<Real = f64>>(
		m: usize,
		n: usize,
		par: Par,
	) -> Mat<T> {
		let essentials = fill::<T>(m, n, 4);
		let mut factor = Mat::<T>::zeros(n, n);
		for i in 0..n {
			factor[(i, i)] = from_f64::<T>(1.5);
		}
		upgrade_householder_factor(
			factor.as_mut(),
			essentials.as_ref(),
			n,
			1,
			par,
		);
		factor
	}

	#[test]
	fn upgrade_factor_gate_agrees_with_serial() {
		crate::team::with_team(4, |mut par| {
			for (m, n) in [(4096, 8), (4096, 32), (1024, 64)] {
				close(
					upgrade::<f64>(m, n, Par::Seq).as_ref(),
					upgrade::<f64>(m, n, par.reborrow()).as_ref(),
				);
				close(
					upgrade::<c64>(m, n, Par::Seq).as_ref(),
					upgrade::<c64>(m, n, par.reborrow()).as_ref(),
				);
			}
		});
	}

	/// The deep branch of `upgrade_householder_factor` opens two team sections at the chosen
	/// width: one for the row-split `V_bot^H V_bot` partials and one for the parallel reduction
	/// over strict-upper columns (colmat-rs#43). With `m = 4096, n = 16, block_size = 16`,
	/// `basis_top` (`16 x 16`) stays sequential and `n > NARROW_BASIS`, so reverting only the
	/// reduction to serial drops `st.split[4]` from 2 to 1.
	#[cfg(feature = "threadteam")]
	#[test]
	fn upgrade_factor_deep_reduction_dispatches() {
		use crate::utils::team::stats;
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, Pool, WidthCosts};
		let _gate = crate::utils::team::team_turn();
		let (m, n, team_width) = (4096usize, 16usize, 4usize);
		let rows = m - n;
		let ns = crate::utils::cost::rate::gemm_mac().of::<f64>();
		let d = Duration::from_nanos(
			(((rows * n * n) as f64 * ns / 100.0) as u64).max(600),
		);
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(DispatchKind::Team, WidthCosts::new([d, d, d]));
		let team = Pool::builder()
			.threads(team_width)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(team_width)
			.expect("an idle pool");
		let mut exec = team.exec(team_width);
		let want = upgrade::<f64>(m, n, Par::Seq);
		let (got, st) = exec
			.team(|team| {
				stats::enable(true);
				let _ = stats::take();
				let got = upgrade::<f64>(m, n, Par::Team(team));
				stats::enable(false);
				(got, stats::take())
			})
			.expect("a team token");
		close(want.as_ref(), got.as_ref());
		assert_eq!(
			st.split[team_width], 2,
			"expected both row-split partials and parallel reduction at width {team_width}: {st:?}"
		);
		assert_eq!(st.split.iter().skip(2).sum::<usize>(), 2, "{st:?}");
		assert_eq!(st.run.iter().skip(2).sum::<usize>(), 0, "{st:?}");
	}

	/// Verifies that the balanced strict-upper entry partition in `upgrade_householder_factor`
	/// is bitwise repeatable at a pinned width for `f64` and `c64`, and that the binary-tree
	/// fallback (`reduce_strict_upper_tree`) agrees with sequential summation on odd and even
	/// chunk counts (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn upgrade_factor_deep_reduction_bitwise_repeatable_and_tree_matches_serial()
	{
		let _gate = crate::utils::team::team_turn();
		let (m, n) = (4096usize, 16usize);
		let want_f64 = upgrade::<f64>(m, n, Par::Seq);
		let want_c64 = upgrade::<c64>(m, n, Par::Seq);
		crate::team::with_team(8, |mut par| {
			let g1 = upgrade::<f64>(m, n, par.reborrow());
			let g2 = upgrade::<f64>(m, n, par.reborrow());
			let bits_f64 = |a: &Mat<f64>| {
				(0..a.ncols())
					.flat_map(|j| {
						(0..a.nrows()).map(move |i| a[(i, j)].to_bits())
					})
					.collect::<alloc::vec::Vec<_>>()
			};
			assert_eq!(
				bits_f64(&g1),
				bits_f64(&g2),
				"f64 upgrade not bitwise repeatable"
			);
			close(want_f64.as_ref(), g1.as_ref());

			let c1 = upgrade::<c64>(m, n, par.reborrow());
			let c2 = upgrade::<c64>(m, n, par.reborrow());
			let bits_c64 = |a: &Mat<c64>| {
				(0..a.ncols())
					.flat_map(|j| {
						(0..a.nrows()).map(move |i| {
							(a[(i, j)].re.to_bits(), a[(i, j)].im.to_bits())
						})
					})
					.collect::<alloc::vec::Vec<_>>()
			};
			assert_eq!(
				bits_c64(&c1),
				bits_c64(&c2),
				"c64 upgrade not bitwise repeatable"
			);
			close(want_c64.as_ref(), c1.as_ref());

			// Exercise `reduce_strict_upper_tree` directly on odd (7) and even (8) chunks.
			for n_chunks in [7usize, 8] {
				let k = 6usize;
				let mut partials =
					alloc::vec![0.0f64; n_chunks * k * k];
				for c in 0..n_chunks {
					for col in 0..k {
						for row in 0..k {
							partials[c * k * k + col * k + row] =
								((c * 13 + col * 5 + row * 3) % 19) as f64
									- 9.0;
						}
					}
				}
				let init = Mat::<f64>::from_fn(k, k, |i, j| {
					if i == j {
						2.0 + i as f64
					} else if i < j {
						(i + 2 * j) as f64 * 0.5
					} else {
						-99.0
					}
				});
				let mut want = init.clone();
				for c in 0..n_chunks {
					for col in 1..k {
						for row in 0..col {
							want[(row, col)] +=
								partials[c * k * k + col * k + row];
						}
					}
				}
				let mut got = init.clone();
				super::reduce_strict_upper_tree(
					got.as_mut(),
					&mut partials,
					k,
					n_chunks,
					par.reborrow(),
				);
				assert_eq!(got, want, "tree mismatch for n_chunks={n_chunks}");
			}
		});
	}

	/// The dispatch boundary of the deep reduction: `n = 9` has `upper_len = 36`, so a width of 36
	/// takes the strict-upper entry partition and a width of 37 the binary tree (37 partials, with
	/// odd steps). Each result is compared bit for bit with its own summation order (colmat-rs#43).
	#[cfg(feature = "threadteam")]
	#[test]
	fn upgrade_factor_deep_reduction_dispatch_boundary() {
		use crate::utils::team::stats;
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, Pool, WidthCosts};
		let _gate = crate::utils::team::team_turn();
		let (m, n) = (4096usize, 9usize);
		let rows = m - n;
		let essentials = fill::<f64>(m, n, 4);
		let (top, bot) = essentials.as_ref().split_at_row(n);

		let bits = |a: &Mat<f64>| {
			(0..n)
				.flat_map(|j| (0..n).map(move |i| a[(i, j)].to_bits()))
				.collect::<alloc::vec::Vec<_>>()
		};
		// the factor before the reduction of the partials, and one partial per row range
		let reference = |width: usize| {
			let mut factor = Mat::<f64>::zeros(n, n);
			for i in 0..n {
				factor[(i, i)] = 1.5;
			}
			tmatmul(
				factor.as_mut(),
				BlockStructure::UnitTriangularUpper,
				Accum::Replace,
				top.adjoint(),
				BlockStructure::UnitTriangularUpper,
				top,
				BlockStructure::UnitTriangularLower,
				1.0,
				Par::Seq,
			);
			let partials = (0..width)
				.map(|index| {
					let (lo, len) = crate::utils::thread::par_split_indices(
						rows, index, width,
					);
					let mut part = Mat::<f64>::zeros(n, n);
					crate::linalg::matmul::matmul_with_conj(
						part.as_mut(),
						Accum::Replace,
						bot.subrows(lo, len).transpose(),
						Conj::Yes,
						bot.subrows(lo, len),
						Conj::No,
						1.0,
						Par::Seq,
					);
					part
				})
				.collect::<alloc::vec::Vec<_>>();
			(factor, partials)
		};
		let in_order = |width: usize| {
			let (mut factor, partials) = reference(width);
			for part in &partials {
				for col in 1..n {
					for row in 0..col {
						factor[(row, col)] += part[(row, col)];
					}
				}
			}
			factor
		};
		let tree = |width: usize| {
			let (mut factor, mut partials) = reference(width);
			let mut active = width;
			while active > 1 {
				let half = active.div_ceil(2);
				for k in 0..active - half {
					for col in 1..n {
						for row in 0..col {
							let v = partials[k + half][(row, col)];
							partials[k][(row, col)] += v;
						}
					}
				}
				active = half;
			}
			for col in 1..n {
				for row in 0..col {
					factor[(row, col)] += partials[0][(row, col)];
				}
			}
			factor
		};
		// the two orders must be distinguishable on these inputs
		assert_ne!(bits(&in_order(37)), bits(&tree(37)));

		for width in [36usize, 37] {
			let d = Duration::from_nanos(1);
			let costs =
				DispatchCosts::for_class(threadteam::HostClass::Generic)
					.with(DispatchKind::Team, WidthCosts::new([d, d, d]));
			let team = Pool::builder()
				.threads(width)
				.acquire_timeout(std::time::Duration::from_secs(30))
				.dispatch_costs(costs)
				.build()
				.unwrap()
				.into_team(width)
				.expect("an idle pool");
			let mut exec = team.exec(width);
			let (got, again, st) = exec
				.team(|team| {
					let mut par = Par::Team(team);
					stats::enable(true);
					let _ = stats::take();
					let got = upgrade::<f64>(m, n, par.reborrow());
					stats::enable(false);
					let st = stats::take();
					(got, upgrade::<f64>(m, n, par), st)
				})
				.expect("a team token");
			assert_eq!(
				bits(&got),
				bits(&again),
				"width {width} not repeatable"
			);
			// the split counters collect every section of 16 parts or more in the last bin
			let sections = st.split.iter().skip(2).sum::<usize>();
			if width == 36 {
				assert_eq!(sections, 2, "partials + entry partition: {st:?}");
				assert_eq!(st.split[16], 2, "{st:?}");
				assert_eq!(bits(&got), bits(&in_order(width)), "width {width}");
			} else {
				core::assert!(sections > 2, "partials + tree rounds: {st:?}");
				assert_eq!(st.split[16], 2, "partials + first round: {st:?}");
				assert_eq!(bits(&got), bits(&tree(width)), "width {width}");
			}
		}
	}

	/// Issue #497: a team one wider than `max_region_width`, whose dispatch row is expensive
	/// (100 ms) below that width and cheap (1 us) at it. A finite `2^1023` input must stay finite
	/// through the row split instead of overflowing in a direct column route. The normal-scale
	/// control gives the exact product.
	#[cfg(all(feature = "rayon", feature = "std", feature = "threadteam"))]
	#[test]
	fn rank_one_capped_width_keeps_the_row_split_at_extreme_scale() {
		use crate::utils::cost;
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, Pool, WidthCosts};
		let _turn = crate::utils::team::team_turn();
		let width = cost::max_region_width(usize::MAX) + 1;
		core::assert_eq!(cost::max_region_width(width), width - 1);
		let (m, k) = (
			Ord::max(
				ROW_SPLIT_MIN_BASIS_BYTES / core::mem::size_of::<f64>(),
				ROW_SPLIT_MIN_DEPTH * width,
			),
			width,
		);
		let ms = Duration::from_millis;
		let us = Duration::from_micros;
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic).with(
			DispatchKind::Team,
			WidthCosts::from_anchors(&[
				(2, ms(100)),
				(width - 1, ms(100)),
				(width, us(1)),
			])
			.expect("a valid row"),
		);
		let team = Pool::builder()
			.threads(k)
			.acquire_timeout(Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(k)
			.expect("an idle pool");
		let mut exec = team.exec(k);
		// one reflector with seven unit tail entries and tau = 4; one of them is in the last
		// row task, so the first row partial cancels `-A + A` and the last contributes `A`
		let v = |i: usize| {
			if i == 0 || (1..=6).contains(&i) || i == m - 1 {
				1.0f64
			} else {
				0.0
			}
		};
		// the implicit unit head is not read
		let basis = Mat::from_fn(m, 1, |i, _| if i == 0 { 99.0 } else { v(i) });
		let factor = Mat::from_fn(1, 1, |_, _| 4.0f64);
		let a = 2.0f64.powi(1023);
		let mut mem = dyn_stack::MemBuffer::new(
			apply_block_householder_on_the_left_in_place_scratch::<f64>(m, 1, k),
		);
		let mut run = |par: Par, target: &Mat<f64>| {
			let mut out = target.clone();
			let before = ROW_SPLITS.with(|count| count.get());
			apply_block_householder_on_the_left_in_place_with_conj(
				basis.as_ref(),
				factor.as_ref(),
				Conj::No,
				out.as_mut(),
				par,
				MemStack::new(&mut mem),
			);
			(out, ROW_SPLITS.with(|count| count.get()) - before)
		};
		let check_exact = |target: &Mat<f64>, out: &Mat<f64>| {
			let dots: alloc::vec::Vec<f64> = (0..k)
				.map(|j| {
					(0..m)
						.map(|i| v(i) * target[(i, j)])
						.sum::<f64>()
				})
				.collect();
			for j in 0..k {
				for i in 0..m {
					let want = target[(i, j)] - v(i) * dots[j] * 0.25;
					core::assert_eq!(out[(i, j)], want, "{i}, {j}");
				}
			}
		};
		let pattern = |i: usize, j: usize| ((i * 5 + j * 11) % 9) as f64 - 4.0;
		let mut target = Mat::<f64>::from_fn(m, k, pattern);
		// `-A` at the head and `+A` at two tail entries of column 0, in the first and last
		// row task
		for i in 0..m {
			target[(i, 0)] = 0.0;
		}
		target[(0, 0)] = -a;
		target[(1, 0)] = a;
		target[(m - 1, 0)] = a;

		exec.team(|team| {
			let mut par = Par::Team(team);
			let (out, splits) = run(par.reborrow(), &target);
			core::assert!(
				out.as_ref()
					.col_iter()
					.all(|col| col.iter().all(|x| x.is_finite())),
				"non-finite result: head = {:?}",
				out[(0, 0)]
			);
			core::assert_eq!(out[(0, 0)], -1.25 * a);
			core::assert_eq!(out[(1, 0)], 0.75 * a);
			core::assert_eq!(out[(m - 1, 0)], 0.75 * a);
			core::assert!(splits >= 1, "{splits}");
			check_exact(&target, &out);

			for j in 0..k {
				for i in 0..m {
					target[(i, j)] = pattern(i, j);
				}
			}
			let (out_normal, splits) = run(par, &target);
			core::assert!(splits >= 1, "{splits}");
			check_exact(&target, &out_normal);
		})
		.expect("a team token");
	}

	fn matvec<T: ComplexField<Real = f64>>(
		n: usize,
		row_major: bool,
		par: Par,
	) -> Mat<T> {
		let a = fill::<T>(n, n, 5);
		let x = fill::<T>(n, 1, 6);
		let mut y = Mat::<T>::zeros(n, 1);
		let lhs = if row_major {
			a.as_ref().transpose()
		} else {
			a.as_ref()
		};
		crate::linalg::matmul::matmul(
			y.as_mut(),
			Accum::Replace,
			lhs,
			x.as_ref(),
			one::<T>(),
			par,
		);
		y
	}

	#[test]
	fn matvec_gate_agrees_with_serial() {
		crate::team::with_team(4, |mut par| {
			for n in [128, 512, 1024] {
				for row_major in [false, true] {
					close(
						matvec::<f64>(n, row_major, Par::Seq).as_ref(),
						matvec::<f64>(n, row_major, par.reborrow()).as_ref(),
					);
					close(
						matvec::<c64>(n, row_major, Par::Seq).as_ref(),
						matvec::<c64>(n, row_major, par.reborrow()).as_ref(),
					);
				}
			}
		});
	}

	fn tri_products(n: usize, mut par: Par) -> (Mat<f64>, Mat<f64>) {
		let lhs = fill::<f64>(n, n, 7);
		let rhs = fill::<f64>(n, n, 8);
		let mut a = Mat::<f64>::zeros(n, n);
		let mut b = Mat::<f64>::zeros(n, n);
		// product with a triangular right-hand side (`mat_x_lower`, `m n^2 / 2` multiply-adds)
		tmatmul(
			a.as_mut(),
			BlockStructure::Rectangular,
			Accum::Replace,
			lhs.as_ref(),
			BlockStructure::Rectangular,
			rhs.as_ref(),
			BlockStructure::TriangularLower,
			1.0,
			par.reborrow(),
		);
		// product into one triangle of the destination (`n^2 k / 2`)
		tmatmul(
			b.as_mut(),
			BlockStructure::TriangularLower,
			Accum::Replace,
			lhs.as_ref(),
			BlockStructure::Rectangular,
			rhs.as_ref(),
			BlockStructure::Rectangular,
			1.0,
			par,
		);
		(a, b)
	}

	#[test]
	fn triangular_gates_agree_with_serial() {
		let (a0, b0) = tri_products(384, Par::Seq);
		let (a, b) = crate::team::with_team(4, |par| tri_products(384, par));
		close(a0.as_ref(), a.as_ref());
		close(b0.as_ref(), b.as_ref());
	}

	#[test]
	fn triangular_solve_split_gate_agrees_with_serial() {
		crate::team::with_team(4, |mut team| {
			// short triangle, many right hand sides: the split of `triangular_solve.rs`
			for (n, k) in [(64, 4096), (128, 2048), (16, 200)] {
				let mut tri = fill::<f64>(n, n, 9);
				for i in 0..n {
					tri[(i, i)] = n as f64;
				}
				let rhs0 = fill::<f64>(n, k, 10);
				let mut seq = rhs0.clone();
				let mut par = rhs0.clone();
				crate::linalg::triangular_solve::solve_lower_triangular_in_place(
					tri.as_ref(),
					seq.as_mut(),
					Par::Seq,
				);
				crate::linalg::triangular_solve::solve_lower_triangular_in_place(
					tri.as_ref(),
					par.as_mut(),
					team.reborrow(),
				);
				close(seq.as_ref(), par.as_ref());
			}
		});
	}
}

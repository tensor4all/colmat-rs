//! One dispatch per short f64 panel. Keep the multipliers in at most
//! eight registers and find the next pivot in the first updated column.
use super::*;
use core::arch::x86_64::*;

type Panel<'a> = MatRef<'a, f64, usize, usize, ContiguousFwd>;

// Small leaves need a wider panel and a short tail to pay for
// dispatch and the range scan. Same-binary Xeon scan, change in ns
// (%): 23x8 +28, 23x16 +24, 17x16 -26, 25x16 -23, 33x8 -21,
// 50x8 -24. See the short LU worklog for the full comparison.
#[inline]
pub(super) fn eligible(rows: usize, cols: usize) -> bool {
	let tail = rows % 8;
	match rows {
		17..=32 => cols >= 16 && (1..=3).contains(&tail),
		33..=64 => cols >= 8 && tail != 0,
		_ => false,
	}
}

// None leaves the matrix and transpositions untouched for the generic leaf.
#[inline]
pub(super) fn try_factor<I: Index, T: ComplexField>(
	matrix: MatMut<'_, T>,
	start: usize,
	end: usize,
	trans: &mut [I],
) -> Option<usize> {
	if !eligible(matrix.nrows(), end - start)
		|| crate::hacks::nonstatic_typeid::<T>()
			!= core::any::TypeId::of::<f64>()
		|| !std::is_x86_feature_detected!("avx512f")
	{
		return None;
	}
	// SAFETY: T is f64 and the feature check covers the entire panel.
	unsafe { factor(crate::hacks::coerce(matrix), start, end, trans) }
}

#[target_feature(enable = "avx512f")]
fn factor<I: Index>(
	matrix: MatMut<'_, f64>,
	start: usize,
	end: usize,
	trans: &mut [I],
) -> Option<usize> {
	let panel = matrix.rb().get(.., start..end).try_as_col_major()?;
	if near_page_end(panel) || !in_range(panel) {
		return None;
	}
	Some(factor_panel(
		matrix,
		start,
		end,
		trans,
		|l, a, u, inv, search| step(l, a, u, inv, search),
	))
}

// Masked-off lanes can still be expensive when the 64-byte access
// extends into a nonresident page. At most seven lanes are inactive.
// The 4 KiB x86-64 base page is conservative on larger mappings.
// This is a performance hint only. No access relies on page residency.
#[inline]
fn near_page_end(panel: Panel<'_>) -> bool {
	const PAGE_BYTES: usize = 4096;
	const MAX_OVERHANG: usize = 7 * size_of::<f64>();
	let stride = panel.col_stride();
	let at_risk = |j| {
		let end = panel.col(j).as_slice().as_ptr_range().end.addr();
		end.wrapping_neg() % PAGE_BYTES < MAX_OVERHANG
	};
	if stride.unsigned_abs() > PAGE_BYTES / size_of::<f64>() {
		return (0..panel.ncols()).any(at_risk);
	}
	// With at most a page between columns, the range scan visits the
	// next page at interior splits. Only the highest end is exposed.
	let last = if stride < 0 { 0 } else { panel.ncols() - 1 };
	at_risk(last)
}

// Leave nonfinite data and possible overflow to the original leaf.
// Partial pivoting bounds |multiplier| by one in exact arithmetic.
// Each update can thus at most double the largest magnitude. Starting
// below 2^896, at most 64 steps give a bound below 2^960 in exact
// arithmetic, well below overflow even accounting for rounding.
#[target_feature(enable = "avx512f")]
fn in_range(panel: Panel<'_>) -> bool {
	let m = panel.nrows();
	if !(8..=64).contains(&m) {
		return false;
	}
	let sign = _mm512_set1_epi64(i64::MAX);
	let mut high = _mm512_setzero_si512();
	for j in 0..panel.ncols() {
		let col = panel.col(j).as_slice();
		let mut i = 0;
		loop {
			// SAFETY: i <= m - 8. The final vector may overlap its
			// predecessor, but never reads the next column or padding.
			let x = unsafe { _mm512_loadu_pd(col.as_ptr().add(i)) };
			let mag = _mm512_and_si512(sign, _mm512_castpd_si512(x));
			high = _mm512_max_epu64(high, mag);
			if i == m - 8 {
				break;
			}
			i = (i + 8).min(m - 8);
		}
	}
	// Unsigned magnitude bits include all NaNs above the cutoff.
	let limit = _mm512_set1_epi64((1023 + 896) << 52);
	_mm512_cmpge_epu64_mask(high, limit) == 0
}

#[target_feature(enable = "avx512f")]
fn step(
	lhs: ColMut<'_, f64, usize, ContiguousFwd>,
	rest: MatMut<'_, f64, usize, usize, ContiguousFwd>,
	urow: RowRef<'_, f64, usize>,
	inv: Option<f64>,
	search_lhs: bool,
) -> usize {
	let a = lhs.as_slice_mut();
	macro_rules! run {
		($v:literal) => {
			update::<$v>(a, rest, urow, inv, search_lhs)
		};
	}
	match a.len().div_ceil(8) {
		0 => 0,
		1 => run!(1),
		2 => run!(2),
		3 => run!(3),
		4 => run!(4),
		5 => run!(5),
		6 => run!(6),
		7 => run!(7),
		8 => run!(8),
		_ => unreachable!(),
	}
}

#[inline]
#[target_feature(enable = "avx512f")]
fn update<const V: usize>(
	a: &mut [f64],
	mut rest: MatMut<'_, f64, usize, usize, ContiguousFwd>,
	urow: RowRef<'_, f64, usize>,
	inv: Option<f64>,
	search_lhs: bool,
) -> usize {
	let m = a.len();
	core::assert_eq!(m.div_ceil(8), V);
	core::assert_eq!(rest.nrows(), m);
	core::assert_eq!(urow.ncols(), rest.ncols());
	let tail = ((1u16 << (1 + (m - 1) % 8)) - 1) as u8;
	let mask = |i| if i + 1 == V { tail } else { 0xFF };
	let mut l = [_mm512_setzero_pd(); V];
	// SAFETY: V = ceil(m / 8). Every base is inside the slice, and
	// the last mask selects exactly its remaining 1..=8 elements.
	unsafe {
		for (i, v) in l.iter_mut().enumerate() {
			*v = _mm512_maskz_loadu_pd(mask(i), a.as_ptr().add(8 * i));
		}
		if let Some(inv) = inv {
			let scale = _mm512_set1_pd(inv);
			for (i, v) in l.iter_mut().enumerate() {
				*v = _mm512_mul_pd(*v, scale);
				_mm512_mask_storeu_pd(a.as_mut_ptr().add(8 * i), mask(i), *v);
			}
		}
	}
	let mut next = l;
	if !search_lhs {
		if rest.ncols() == 0 {
			return 0;
		}
		for j in 0..rest.ncols() {
			let col = rest.rb_mut().col_mut(j).as_slice_mut();
			let coeff = _mm512_set1_pd(-urow[j]);
			for i in 0..V {
				// SAFETY: every contiguous destination has the same m
				// rows as a. Use its own base, including for negative
				// column strides, and the same tail mask as above.
				let y = unsafe {
					let dst = col.as_mut_ptr().add(8 * i);
					let x = _mm512_maskz_loadu_pd(mask(i), dst);
					let y = _mm512_mask3_fmadd_pd(l[i], coeff, x, mask(i));
					_mm512_mask_storeu_pd(dst, mask(i), y);
					y
				};
				if j == 0 {
					next[i] = y;
				}
			}
		}
	}
	let sign = _mm512_set1_epi64(i64::MAX);
	let mut max = _mm512_setzero_pd();
	for v in &mut next {
		*v = _mm512_castsi512_pd(_mm512_and_si512(
			sign,
			_mm512_castpd_si512(*v),
		));
		max = _mm512_max_pd(*v, max);
	}
	// Ties across registers must prefer the first row, regardless
	// of lane index. Masked lanes are zero. An all-zero column picks 0.
	let largest = _mm512_set1_pd(_mm512_reduce_max_pd(max));
	let mut found = 0u64;
	for (i, &v) in next.iter().enumerate() {
		let hits = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(v, largest) & mask(i);
		found |= (hits as u64) << (i * 8);
	}
	if found == 0 {
		0
	} else {
		found.trailing_zeros() as usize
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn short_f64_page_edges_in_both_column_orders() {
		#[repr(align(4096))]
		struct Pages([f64; 3 * 512]);
		let data = Pages([0.; 3 * 512]);
		// The first column ends 32 bytes before a boundary. A dense
		// second column touches the next page. A distant one skips it.
		for (stride, risk) in [(38, false), (512, true), (528, true)] {
			let a = MatRef::from_column_major_slice_with_stride(
				&data.0[512 - 4 - 38..],
				38,
				2,
				stride,
			)
			.try_as_col_major()
			.unwrap();
			core::assert_eq!(near_page_end(a), risk);
			core::assert_eq!(near_page_end(a.reverse_cols()), risk);
		}
	}
}

//! Reproduction for Codeberg faer #346: the sparse Cholesky pivot index in
//! `LltError::NonPositivePivot` / `LdltError::ZeroPivot` is one-based on the
//! simplicial path and zero-based on the supernodal path.
//!
//! A = [[1, 1, 0], [1, 1, 0], [0, 0, 1]] (upper triangle stored) is exactly
//! singular at the second pivot under the identity ordering, so both backends
//! must report the same index.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::ldlt::factor::{LdltError, LdltRegularization};
use colmat::linalg::cholesky::llt::factor::{LltError, LltRegularization};
use colmat::perm::PermRef;
use colmat::sparse::linalg::SupernodalThreshold;
use colmat::sparse::linalg::cholesky::{
	CholeskySymbolicParams, SymmetricOrdering, factorize_symbolic_cholesky,
	simplicial,
};
use colmat::sparse::utils::{
	permute_self_adjoint_scratch, permute_self_adjoint_to_unsorted,
};
use colmat::sparse::{SparseColMat, SymbolicSparseColMat, Triplet};
use colmat::traits::ComplexField;
use colmat::{Conj, Mat, Par, Side, c64};

#[test]
fn sparse_cholesky_pivot_index_has_one_base_on_both_backends() {
	let a = SparseColMat::<usize, f64>::try_new_from_triplets(
		3,
		3,
		&[
			Triplet::new(0, 0, 1.0),
			Triplet::new(0, 1, 1.0),
			Triplet::new(1, 1, 1.0),
			Triplet::new(2, 2, 1.0),
		],
	)
	.unwrap();

	let mut indices = Vec::new();
	for (path, threshold) in [
		("simplicial", SupernodalThreshold::FORCE_SIMPLICIAL),
		("supernodal", SupernodalThreshold::FORCE_SUPERNODAL),
	] {
		let symbolic = factorize_symbolic_cholesky(
			a.symbolic(),
			Side::Upper,
			SymmetricOrdering::Identity,
			CholeskySymbolicParams {
				supernodal_flop_ratio_threshold: threshold,
				..Default::default()
			},
		)
		.unwrap();

		let mut l_ldlt = vec![0.0; symbolic.len_val()];
		let mut mem =
			MemBuffer::new(symbolic.factorize_numeric_ldlt_scratch::<f64>(
				Par::Seq.shape(),
				Default::default(),
			));
		let ldlt = symbolic.factorize_numeric_ldlt(
			&mut l_ldlt,
			a.as_ref(),
			Side::Upper,
			Default::default(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		);

		let mut l_llt = vec![0.0; symbolic.len_val()];
		let mut mem =
			MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<f64>(
				Par::Seq.shape(),
				Default::default(),
			));
		let llt = symbolic.factorize_numeric_llt(
			&mut l_llt,
			a.as_ref(),
			Side::Upper,
			Default::default(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		);

		let ldlt_index = match ldlt {
			Err(
				colmat::linalg::cholesky::ldlt::factor::LdltError::ZeroPivot {
					index,
				},
			) => index,
			other => panic!("{path}: expected ZeroPivot, got {other:?}"),
		};
		let llt_index = match llt {
			Err(colmat::linalg::cholesky::llt::factor::LltError::NonPositivePivot { index }) => {
				index
			},
			other => panic!("{path}: expected NonPositivePivot, got {other:?}"),
		};
		println!("{path}: ldlt index {ldlt_index}, llt index {llt_index}");
		indices.push((path, ldlt_index, llt_index));
	}

	assert_eq!(
		(indices[0].1, indices[0].2),
		(indices[1].1, indices[1].2),
		"pivot index differs between backends: {indices:?}"
	);
	// Rust convention and the dense kernels: the singular pivot is step 1.
	assert_eq!(
		(indices[0].1, indices[0].2),
		(1, 1),
		"pivot index is not zero-based: {indices:?}"
	);
}

const PERM_FWD_5: [usize; 5] = [2, 4, 3, 0, 1];
const PERM_INV_5: [usize; 5] = [3, 4, 0, 2, 1];

fn build_5x5_real<T: Copy + ComplexField>(
	a00: T,
	side: Side,
	from_f64: fn(f64) -> T,
) -> SparseColMat<usize, T> {
	let upper = [
		(0, 0, a00),
		(1, 1, from_f64(3.0)),
		(2, 2, from_f64(4.0)),
		(3, 3, from_f64(6.0)),
		(4, 4, from_f64(5.0)),
		(0, 2, from_f64(4.0)),
		(0, 4, from_f64(2.0)),
		(1, 3, from_f64(1.0)),
		(2, 4, from_f64(2.0)),
		(3, 4, from_f64(2.0)),
	];
	let triplets: Vec<Triplet<usize, usize, T>> = upper
		.into_iter()
		.map(|(r, c, v)| match side {
			Side::Upper => Triplet::new(r, c, v),
			Side::Lower => Triplet::new(c, r, v),
		})
		.collect();
	SparseColMat::<usize, T>::try_new_from_triplets(5, 5, &triplets).unwrap()
}

fn build_5x5_c64(a00: f64, side: Side) -> SparseColMat<usize, c64> {
	let upper = [
		(0, 0, c64::new(a00, 0.0)),
		(1, 1, c64::new(3.0, 0.0)),
		(2, 2, c64::new(4.0, 0.0)),
		(3, 3, c64::new(6.0, 0.0)),
		(4, 4, c64::new(5.0, 0.0)),
		(0, 2, c64::new(4.0, 0.0)),
		(0, 4, c64::new(0.0, 2.0)),
		(1, 3, c64::new(1.0, 0.5)),
		(2, 4, c64::new(0.0, 2.0)),
		(3, 4, c64::new(2.0, 0.0)),
	];
	let triplets: Vec<Triplet<usize, usize, c64>> = upper
		.into_iter()
		.map(|(r, c, v)| match side {
			Side::Upper => Triplet::new(r, c, v),
			Side::Lower => {
				if r == c {
					Triplet::new(r, c, v)
				} else {
					Triplet::new(c, r, c64::new(v.re, -v.im))
				}
			},
		})
		.collect();
	SparseColMat::<usize, c64>::try_new_from_triplets(5, 5, &triplets).unwrap()
}

fn mul_sym_5x5_f64(a00: f64, x: &[f64; 5]) -> Mat<f64> {
	let upper = [
		(0, 0, a00),
		(1, 1, 3.0),
		(2, 2, 4.0),
		(3, 3, 6.0),
		(4, 4, 5.0),
		(0, 2, 4.0),
		(0, 4, 2.0),
		(1, 3, 1.0),
		(2, 4, 2.0),
		(3, 4, 2.0),
	];
	let mut b = Mat::<f64>::zeros(5, 1);
	for (r, c, v) in upper {
		b[(r, 0)] += v * x[c];
		if r != c {
			b[(c, 0)] += v * x[r];
		}
	}
	b
}

/// Under `PERM_FWD_5 = [2, 4, 3, 0, 1]`, the permuted matrix `P A P^T` has
/// exact pivots `[4, 4, 5, a00 - 4, 2.8]`:
/// - `a00 = 5.0` is strictly SPD and solves consistently on both backends.
/// - `a00 = 4.0` has an exact zero Schur complement at zero-based elimination
///   step `3` (original row/col `PERM_FWD_5[3] == 0`), and at step `2` under
///   the identity ordering.
/// - `a00 = 3.0` has a negative pivot `-1.0` at step `3`: LLT fails at `3`
///   while LDL^T succeeds.
#[test]
fn sparse_cholesky_permuted_5x5_pivot_index_is_zero_based() {
	let perm = PermRef::new_checked(&PERM_FWD_5, &PERM_INV_5, 5);
	let x_true = [1.0, -2.0, 0.5, 3.0, -1.5];

	for side in [Side::Upper, Side::Lower] {
		let a_spd = build_5x5_real(5.0f64, side, |v| v);
		let a_zero = build_5x5_real(4.0f64, side, |v| v);
		let a_neg = build_5x5_real(3.0f64, side, |v| v);
		let a_zero_f32 = build_5x5_real(4.0f32, side, |v| v as f32);
		let a_zero_c64 = build_5x5_c64(4.0, side);

		for threshold in [
			SupernodalThreshold::FORCE_SIMPLICIAL,
			SupernodalThreshold::FORCE_SUPERNODAL,
		] {
			let params = CholeskySymbolicParams {
				supernodal_flop_ratio_threshold: threshold,
				..Default::default()
			};

			// 1. SPD matrix with custom permutation: both LLT and LDLT succeed
			//    and reproduce the exact solution in the original ordering.
			let symbolic = factorize_symbolic_cholesky(
				a_spd.symbolic(),
				side,
				SymmetricOrdering::Custom(perm),
				params,
			)
			.unwrap();
			assert_eq!(symbolic.perm().unwrap().arrays().0, &PERM_FWD_5);

			let mut l_llt = vec![0.0; symbolic.len_val()];
			let mut mem = MemBuffer::new(
				symbolic
					.factorize_numeric_llt_scratch::<f64>(
						Par::Seq.shape(),
						Default::default(),
					)
					.or(symbolic
						.solve_in_place_scratch::<f64>(1, Par::Seq.shape())),
			);
			let llt = symbolic
				.factorize_numeric_llt(
					&mut l_llt,
					a_spd.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap();
			let mut rhs = mul_sym_5x5_f64(5.0, &x_true);
			llt.solve_in_place_with_conj(
				Conj::No,
				rhs.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
			);
			for (i, &expected) in x_true.iter().enumerate() {
				assert!((rhs[(i, 0)] - expected).abs() < 1e-12);
			}

			let mut l_ldlt = vec![0.0; symbolic.len_val()];
			let mut mem = MemBuffer::new(
				symbolic
					.factorize_numeric_ldlt_scratch::<f64>(
						Par::Seq.shape(),
						Default::default(),
					)
					.or(symbolic
						.solve_in_place_scratch::<f64>(1, Par::Seq.shape())),
			);
			let ldlt = symbolic
				.factorize_numeric_ldlt(
					&mut l_ldlt,
					a_spd.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap();
			let mut rhs = mul_sym_5x5_f64(5.0, &x_true);
			ldlt.solve_in_place_with_conj(
				Conj::No,
				rhs.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
			);
			for (i, &expected) in x_true.iter().enumerate() {
				assert!((rhs[(i, 0)] - expected).abs() < 1e-12);
			}

			// 2. Zero pivot at permuted step 3 (original index 0): f64, f32,
			//    and c64 all report index 3 on both backends.
			let mut l_llt = vec![0.0f64; symbolic.len_val()];
			let mut mem =
				MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<f64>(
					Par::Seq.shape(),
					Default::default(),
				));
			let llt_err = symbolic
				.factorize_numeric_llt(
					&mut l_llt,
					a_zero.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap_err();
			assert!(matches!(llt_err, LltError::NonPositivePivot { index: 3 }));
			let LltError::NonPositivePivot { index } = llt_err;
			assert_eq!(symbolic.perm().unwrap().arrays().0[index], 0);

			let mut l_ldlt = vec![0.0f64; symbolic.len_val()];
			let mut mem =
				MemBuffer::new(symbolic.factorize_numeric_ldlt_scratch::<f64>(
					Par::Seq.shape(),
					Default::default(),
				));
			let ldlt_err = symbolic
				.factorize_numeric_ldlt(
					&mut l_ldlt,
					a_zero.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap_err();
			assert!(matches!(ldlt_err, LdltError::ZeroPivot { index: 3 }));

			// f32
			let mut l_llt_f32 = vec![0.0f32; symbolic.len_val()];
			let mut mem =
				MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<f32>(
					Par::Seq.shape(),
					Default::default(),
				));
			let err_f32 = symbolic
				.factorize_numeric_llt(
					&mut l_llt_f32,
					a_zero_f32.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap_err();
			assert!(matches!(err_f32, LltError::NonPositivePivot { index: 3 }));

			let mut l_ldlt_f32 = vec![0.0f32; symbolic.len_val()];
			let mut mem =
				MemBuffer::new(symbolic.factorize_numeric_ldlt_scratch::<f32>(
					Par::Seq.shape(),
					Default::default(),
				));
			let err_f32 = symbolic
				.factorize_numeric_ldlt(
					&mut l_ldlt_f32,
					a_zero_f32.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap_err();
			assert!(matches!(err_f32, LdltError::ZeroPivot { index: 3 }));

			// c64 Hermitian
			let mut l_llt_c64 = vec![c64::new(0.0, 0.0); symbolic.len_val()];
			let mut mem =
				MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<c64>(
					Par::Seq.shape(),
					Default::default(),
				));
			let err_c64 = symbolic
				.factorize_numeric_llt(
					&mut l_llt_c64,
					a_zero_c64.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap_err();
			assert!(matches!(err_c64, LltError::NonPositivePivot { index: 3 }));

			let mut l_ldlt_c64 = vec![c64::new(0.0, 0.0); symbolic.len_val()];
			let mut mem =
				MemBuffer::new(symbolic.factorize_numeric_ldlt_scratch::<c64>(
					Par::Seq.shape(),
					Default::default(),
				));
			let err_c64 = symbolic
				.factorize_numeric_ldlt(
					&mut l_ldlt_c64,
					a_zero_c64.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap_err();
			assert!(matches!(err_c64, LdltError::ZeroPivot { index: 3 }));

			// 3. Same singular matrix under Identity ordering (upper triangle)
			//    fails at step 2 (original index 2 duplicates row/col 0).
			if side == Side::Upper {
				let sym_id = factorize_symbolic_cholesky(
					a_zero.symbolic(),
					side,
					SymmetricOrdering::Identity,
					params,
				)
				.unwrap();
				let mut l_llt = vec![0.0f64; sym_id.len_val()];
				let mut mem = MemBuffer::new(
					sym_id.factorize_numeric_llt_scratch::<f64>(
						Par::Seq.shape(),
						Default::default(),
					),
				);
				let err_id = sym_id
					.factorize_numeric_llt(
						&mut l_llt,
						a_zero.as_ref(),
						side,
						Default::default(),
						Par::Seq,
						MemStack::new(&mut mem),
						Default::default(),
					)
					.unwrap_err();
				assert!(matches!(
					err_id,
					LltError::NonPositivePivot { index: 2 }
				));

				let mut l_ldlt = vec![0.0f64; sym_id.len_val()];
				let mut mem = MemBuffer::new(
					sym_id.factorize_numeric_ldlt_scratch::<f64>(
						Par::Seq.shape(),
						Default::default(),
					),
				);
				let err_id = sym_id
					.factorize_numeric_ldlt(
						&mut l_ldlt,
						a_zero.as_ref(),
						side,
						Default::default(),
						Par::Seq,
						MemStack::new(&mut mem),
						Default::default(),
					)
					.unwrap_err();
				assert!(matches!(err_id, LdltError::ZeroPivot { index: 2 }));
			}

			// 4. Negative pivot (-1.0) at permuted step 3: LLT fails at index
			//    3, whereas LDLT succeeds and solves accurately.
			let mut l_llt = vec![0.0f64; symbolic.len_val()];
			let mut mem =
				MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<f64>(
					Par::Seq.shape(),
					Default::default(),
				));
			let err_neg = symbolic
				.factorize_numeric_llt(
					&mut l_llt,
					a_neg.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap_err();
			assert!(matches!(err_neg, LltError::NonPositivePivot { index: 3 }));

			let mut l_ldlt = vec![0.0f64; symbolic.len_val()];
			let mut mem = MemBuffer::new(
				symbolic
					.factorize_numeric_ldlt_scratch::<f64>(
						Par::Seq.shape(),
						Default::default(),
					)
					.or(symbolic
						.solve_in_place_scratch::<f64>(1, Par::Seq.shape())),
			);
			let ldlt_neg = symbolic
				.factorize_numeric_ldlt(
					&mut l_ldlt,
					a_neg.as_ref(),
					side,
					Default::default(),
					Par::Seq,
					MemStack::new(&mut mem),
					Default::default(),
				)
				.unwrap();
			let mut rhs = mul_sym_5x5_f64(3.0, &x_true);
			ldlt_neg.solve_in_place_with_conj(
				Conj::No,
				rhs.as_mut(),
				Par::Seq,
				MemStack::new(&mut mem),
			);
			for (i, &expected) in x_true.iter().enumerate() {
				assert!((rhs[(i, 0)] - expected).abs() < 1e-12);
			}
		}
	}
}

fn assert_low_level_simplicial_zero_pivot(
	a_upper: &SparseColMat<usize, f64>,
	expected_index: usize,
) {
	let n = a_upper.nrows();
	let nnz = a_upper.compute_nnz();

	let mut etree_buf = vec![0isize; n];
	let mut col_counts = vec![0usize; n];
	let mut pre_mem =
		MemBuffer::new(simplicial::prefactorize_symbolic_cholesky_scratch::<
			usize,
		>(n, nnz));
	let etree = simplicial::prefactorize_symbolic_cholesky(
		&mut etree_buf,
		&mut col_counts,
		a_upper.symbolic(),
		MemStack::new(&mut pre_mem),
	);

	let mut sym_mem = MemBuffer::new(
		simplicial::factorize_simplicial_symbolic_cholesky_scratch::<usize>(n),
	);
	let symbolic = simplicial::factorize_simplicial_symbolic_cholesky(
		a_upper.symbolic(),
		etree,
		&col_counts,
		MemStack::new(&mut sym_mem),
	)
	.unwrap();

	let mut l_col_ptr = vec![0usize; n + 1];
	for j in 0..n {
		l_col_ptr[j + 1] = l_col_ptr[j] + col_counts[j];
	}
	let l_nnz = l_col_ptr[n];
	assert_eq!(l_nnz, symbolic.len_val());

	let mut num_mem = MemBuffer::new(
		simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(n)
			.or(simplicial::factorize_simplicial_numeric_ldlt_scratch::<
				usize,
				f64,
			>(n)),
	);

	let mut l_val = vec![0.0f64; l_nnz];
	let llt = simplicial::factorize_simplicial_numeric_llt(
		&mut l_val,
		a_upper.as_ref(),
		LltRegularization::default(),
		&symbolic,
		MemStack::new(&mut num_mem),
	);
	assert!(matches!(
		llt,
		Err(LltError::NonPositivePivot { index }) if index == expected_index
	));

	let mut l_val = vec![0.0f64; l_nnz];
	let ldlt = simplicial::factorize_simplicial_numeric_ldlt(
		&mut l_val,
		a_upper.as_ref(),
		LdltRegularization::default(),
		&symbolic,
		MemStack::new(&mut num_mem),
	);
	assert!(matches!(
		ldlt,
		Err(LdltError::ZeroPivot { index }) if index == expected_index
	));

	let mut l_val = vec![0.0f64; l_nnz];
	let mut l_row_idx = vec![0usize; l_nnz];
	let llt_row = simplicial::factorize_simplicial_numeric_llt_with_row_idx(
		&mut l_val,
		&mut l_row_idx,
		&l_col_ptr,
		etree,
		a_upper.as_ref(),
		LltRegularization::default(),
		MemStack::new(&mut num_mem),
	);
	assert!(matches!(
		llt_row,
		Err(LltError::NonPositivePivot { index }) if index == expected_index
	));

	let mut l_val = vec![0.0f64; l_nnz];
	let mut l_row_idx = vec![0usize; l_nnz];
	let ldlt_row = simplicial::factorize_simplicial_numeric_ldlt_with_row_idx(
		&mut l_val,
		&mut l_row_idx,
		&l_col_ptr,
		etree,
		a_upper.as_ref(),
		LdltRegularization::default(),
		MemStack::new(&mut num_mem),
	);
	assert!(matches!(
		ldlt_row,
		Err(LdltError::ZeroPivot { index }) if index == expected_index
	));
}

/// Exercises all four public simplicial numeric entry points directly
/// (`factorize_simplicial_numeric_{llt,ldlt}` and their `_with_row_idx`
/// forms), covering both pivot index `0` and a non-trivial permuted pivot `3`.
#[test]
fn sparse_cholesky_low_level_simplicial_apis_report_zero_based_pivot() {
	// 4x4 matrix failing at the very first pivot (index 0, not 1).
	let a_pivot_zero = SparseColMat::<usize, f64>::try_new_from_triplets(
		4,
		4,
		&[
			Triplet::new(0, 0, 0.0),
			Triplet::new(0, 1, 1.0),
			Triplet::new(1, 1, 2.0),
			Triplet::new(2, 2, 3.0),
			Triplet::new(3, 3, 4.0),
		],
	)
	.unwrap();
	assert_low_level_simplicial_zero_pivot(&a_pivot_zero, 0);

	// Permuted 5x5 matrix `P A P^T` failing at zero-based pivot 3.
	let a_zero = build_5x5_real(4.0f64, Side::Upper, |v| v);
	let nnz = a_zero.compute_nnz();
	let perm = PermRef::new_checked(&PERM_FWD_5, &PERM_INV_5, 5);
	let mut col_ptr = vec![0usize; 6];
	let mut row_idx = vec![0usize; nnz];
	let mut val = vec![0.0f64; nnz];
	let mut perm_mem = MemBuffer::new(permute_self_adjoint_scratch::<usize>(5));
	permute_self_adjoint_to_unsorted(
		&mut val,
		&mut col_ptr,
		&mut row_idx,
		a_zero.as_ref(),
		perm,
		Side::Upper,
		Side::Upper,
		MemStack::new(&mut perm_mem),
	);
	let a_perm_upper = SparseColMat::<usize, f64>::new(
		SymbolicSparseColMat::new_unsorted_checked(
			5, 5, col_ptr, None, row_idx,
		),
		val,
	);
	assert_low_level_simplicial_zero_pivot(&a_perm_upper, 3);

	// Permuted 5x5 matrix with negative pivot (-1.0) at step 3: both LLT forms
	// fail with NonPositivePivot { index: 3 }, while both LDLT forms succeed.
	let a_neg = build_5x5_real(3.0f64, Side::Upper, |v| v);
	let mut col_ptr = vec![0usize; 6];
	let mut row_idx = vec![0usize; nnz];
	let mut val = vec![0.0f64; nnz];
	permute_self_adjoint_to_unsorted(
		&mut val,
		&mut col_ptr,
		&mut row_idx,
		a_neg.as_ref(),
		perm,
		Side::Upper,
		Side::Upper,
		MemStack::new(&mut perm_mem),
	);
	let a_perm_neg = SparseColMat::<usize, f64>::new(
		SymbolicSparseColMat::new_unsorted_checked(
			5, 5, col_ptr, None, row_idx,
		),
		val,
	);
	let mut etree_buf = vec![0isize; 5];
	let mut col_counts = vec![0usize; 5];
	let mut pre_mem =
		MemBuffer::new(simplicial::prefactorize_symbolic_cholesky_scratch::<
			usize,
		>(5, nnz));
	let etree = simplicial::prefactorize_symbolic_cholesky(
		&mut etree_buf,
		&mut col_counts,
		a_perm_neg.symbolic(),
		MemStack::new(&mut pre_mem),
	);
	let mut sym_mem = MemBuffer::new(
		simplicial::factorize_simplicial_symbolic_cholesky_scratch::<usize>(5),
	);
	let symbolic = simplicial::factorize_simplicial_symbolic_cholesky(
		a_perm_neg.symbolic(),
		etree,
		&col_counts,
		MemStack::new(&mut sym_mem),
	)
	.unwrap();
	let mut l_col_ptr = vec![0usize; 6];
	for j in 0..5 {
		l_col_ptr[j + 1] = l_col_ptr[j] + col_counts[j];
	}
	let l_nnz = l_col_ptr[5];
	let mut num_mem = MemBuffer::new(
		simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(5)
			.or(simplicial::factorize_simplicial_numeric_ldlt_scratch::<
				usize,
				f64,
			>(5)),
	);
	let mut l_val = vec![0.0f64; l_nnz];
	assert!(matches!(
		simplicial::factorize_simplicial_numeric_llt(
			&mut l_val,
			a_perm_neg.as_ref(),
			LltRegularization::default(),
			&symbolic,
			MemStack::new(&mut num_mem),
		),
		Err(LltError::NonPositivePivot { index: 3 })
	));
	assert!(
		simplicial::factorize_simplicial_numeric_ldlt(
			&mut l_val,
			a_perm_neg.as_ref(),
			LdltRegularization::default(),
			&symbolic,
			MemStack::new(&mut num_mem),
		)
		.is_ok()
	);
	let mut l_row_idx = vec![0usize; l_nnz];
	assert!(matches!(
		simplicial::factorize_simplicial_numeric_llt_with_row_idx(
			&mut l_val,
			&mut l_row_idx,
			&l_col_ptr,
			etree,
			a_perm_neg.as_ref(),
			LltRegularization::default(),
			MemStack::new(&mut num_mem),
		),
		Err(LltError::NonPositivePivot { index: 3 })
	));
	assert!(
		simplicial::factorize_simplicial_numeric_ldlt_with_row_idx(
			&mut l_val,
			&mut l_row_idx,
			&l_col_ptr,
			etree,
			a_perm_neg.as_ref(),
			LdltRegularization::default(),
			MemStack::new(&mut num_mem),
		)
		.is_ok()
	);
}

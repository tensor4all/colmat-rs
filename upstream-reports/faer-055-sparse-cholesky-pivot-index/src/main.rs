//! Sparse Cholesky reports the pivot index with a different base on its two
//! backends.
//!
//! In faer 0.24.4, `factorize_numeric_llt` and `factorize_numeric_ldlt` report
//! the pivot of `LltError::NonPositivePivot` / `LdltError::ZeroPivot` one-based
//! on the simplicial backend and zero-based on the supernodal backend. The
//! dense kernels report it zero-based.
//!
//! `A = [[1, 1, 0], [1, 1, 0], [0, 0, 1]]` (upper triangle stored) is exactly
//! singular at the second pivot under the identity ordering, so both backends
//! must report index 1.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::LdltError;
use faer::linalg::cholesky::llt::factor::LltError;
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::cholesky::{
	CholeskySymbolicParams, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Par, Side};

/// The zero-based index of the pivot that is exactly zero.
const EXPECTED: usize = 1;

fn main() {
	let entries = [
		Triplet::new(0, 0, 1.0f64),
		Triplet::new(0, 1, 1.0),
		Triplet::new(1, 1, 1.0),
		Triplet::new(2, 2, 1.0),
	];
	let a = SparseColMat::<usize, f64>::try_new_from_triplets(3, 3, &entries)
		.unwrap();

	let mut wrong = false;
	for (name, threshold) in [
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

		let mut l = vec![0.0; symbolic.len_val()];
		let mut mem =
			MemBuffer::new(symbolic.factorize_numeric_ldlt_scratch::<f64>(
				Par::Seq,
				Default::default(),
			));
		let ldlt = symbolic.factorize_numeric_ldlt(
			&mut l,
			a.as_ref(),
			Side::Upper,
			Default::default(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		);
		let ldlt_index = match ldlt {
			Err(LdltError::ZeroPivot { index }) => index,
			other => panic!("{name}: expected ZeroPivot, got {other:?}"),
		};

		let mut l = vec![0.0; symbolic.len_val()];
		let mut mem =
			MemBuffer::new(symbolic.factorize_numeric_llt_scratch::<f64>(
				Par::Seq,
				Default::default(),
			));
		let llt = symbolic.factorize_numeric_llt(
			&mut l,
			a.as_ref(),
			Side::Upper,
			Default::default(),
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		);
		let llt_index = match llt {
			Err(LltError::NonPositivePivot { index }) => index,
			other => panic!("{name}: expected NonPositivePivot, got {other:?}"),
		};

		println!("{name}");
		println!(
			"  expected: ZeroPivot index {EXPECTED}, NonPositivePivot index \
			 {EXPECTED}"
		);
		println!(
			"  actual:   ZeroPivot index {ldlt_index}, NonPositivePivot index \
			 {llt_index}"
		);
		if ldlt_index != EXPECTED || llt_index != EXPECTED {
			println!("  FAIL");
			wrong = true;
		}
	}

	if wrong {
		println!("\nWRONG: the base of the pivot index depends on the backend");
		std::process::exit(1);
	}
	println!("\nPASS: both backends report the zero-based pivot index");
}

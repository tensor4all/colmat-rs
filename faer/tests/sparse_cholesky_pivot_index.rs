//! Reproduction for Codeberg faer #346: the sparse Cholesky pivot index in
//! `LltError::NonPositivePivot` / `LdltError::ZeroPivot` is one-based on the
//! simplicial path and zero-based on the supernodal path.
//!
//! A = [[1, 1, 0], [1, 1, 0], [0, 0, 1]] (upper triangle stored) is exactly
//! singular at the second pivot under the identity ordering, so both backends
//! must report the same index.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::sparse::linalg::SupernodalThreshold;
use colmat::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymmetricOrdering, factorize_symbolic_cholesky,
};
use colmat::sparse::{SparseColMat, Triplet};
use colmat::{Par, Side};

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
        let mut mem = MemBuffer::new(
            symbolic.factorize_numeric_ldlt_scratch::<f64>(Par::Seq.shape(), Default::default()),
        );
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
        let mut mem = MemBuffer::new(
            symbolic.factorize_numeric_llt_scratch::<f64>(Par::Seq.shape(), Default::default()),
        );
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
            Err(colmat::linalg::cholesky::ldlt::factor::LdltError::ZeroPivot { index }) => index,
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

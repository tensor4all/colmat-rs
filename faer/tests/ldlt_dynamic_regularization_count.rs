//! Reproduction for upstream faer PR #344: LDLT dynamic regularization reports the
//! regularized pivots with the wrong-sign `sign == -1` path and the unconstrained path
//! without counting them, so `LdltInfo::dynamic_regularization_count` undercounts.
//!
//! A = diag(0.25, -0.25, 2.0), epsilon = delta = 1:
//!   j = 0: value 0.25 <= eps and sign 1  -> delta,               counted
//!   j = 1: value -0.25 >= -eps, sign -1  -> -delta,              must be counted
//!   j = 2: value 2.0 > eps               -> unchanged
//! Both with `signs = [1, -1, 1]` and without signs the correct count is 2.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::ldlt::factor::*;
use colmat::{Mat, Par};

#[test]
fn ldlt_regularization_count_includes_sign_corrections() {
	for signs in [Some(&[1i8, -1, 1][..]), None] {
		let mut a = Mat::<f64>::from_fn(3, 3, |i, j| {
			if i == j { [0.25, -0.25, 2.0][i] } else { 0.0 }
		});
		let regularization = LdltRegularization {
			dynamic_regularization_signs: signs,
			dynamic_regularization_delta: 1.0,
			dynamic_regularization_epsilon: 1.0,
		};
		let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
			3,
			Par::Seq.shape(),
			Default::default(),
		));
		let info = cholesky_in_place(
			a.as_mut(),
			regularization,
			Par::Seq,
			MemStack::new(&mut mem),
			Default::default(),
		)
		.unwrap();
		assert_eq!(a[(0, 0)], 1.0);
		assert_eq!(a[(1, 1)], -1.0);
		assert_eq!(a[(2, 2)], 2.0);
		assert_eq!(
			info.dynamic_regularization_count, 2,
			"signs = {signs:?}: the factor is right but the count is not"
		);
	}
}

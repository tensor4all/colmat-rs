//! tensor4all/colmat-rs#349: regular 6x6 complex pencil, `alpha = beta = 0` on AVX2/FMA.
use colmat::linalg::solvers::GeneralizedEigen;
use colmat::{Mat, Par, c64};
fn m(v: &[(u64, u64)]) -> Mat<c64> {
	Mat::from_fn(6, 6, |i, j| {
		let (a, b) = v[i + 6 * j];
		c64::new(f64::from_bits(a), f64::from_bits(b))
	})
}
/// tensor4all/colmat-rs#349: the unblocked complex QZ (`n < 15`) did not deflate the
/// last 2x2 block of this pencil, whose three eigenvalues are doubled, when FMA
/// rounding left its subdiagonal just above the global tolerance `ulp * norm_max`.
/// The iteration budget ran out silently and two pairs stayed `alpha = beta = 0`.
/// The pencil is regular (`B` is unitary to rounding), so no `beta` may be zero.
/// Runs on every target; the failure was seen on x86-64 with AVX2/FMA.
#[test]
fn regular_pencil_with_double_eigenvalues_has_no_zero_alpha_beta() {
	let a = m(&[
		(0xbfe65ca8d0bfad30, 0xbfb82aff5bfda7d6),
		(0xbfb520d8283cf28c, 0x3fc252ca2c1e7e3b),
		(0xbfb0adf36be3d67f, 0x3fc0c2b5a7c6197b),
		(0xbfb67f877381fe48, 0x3f7d753015c9c47c),
		(0xbfb3edd454fef089, 0xbf98ad5da28cbfed),
		(0xbfb2d6124fdb850c, 0xbfae4b6faf84f6ba),
		(0xbfb02f0b5407fb9b, 0x3fc22d52dabfb9a9),
		(0xbfe58bf217bbee9c, 0xbfcc3535391557d1),
		(0x3f9c0989d680e456, 0xbfa7f43b3c358829),
		(0xbfabf6fecad2ecc4, 0x3fc1c748f4e7d934),
		(0x3fc249351f87e6f6, 0x3fb0cc7f0130fbc2),
		(0xbf91b356d725ac24, 0xbfb03fab025eb30b),
		(0xbf9b0ec2d0a3db29, 0x3fc3c68414379839),
		(0xbf7c10a3a5b148e4, 0x3fa8c24385fd9540),
		(0xbfdae7caa7029c19, 0x3fdfbec69606931e),
		(0xbfbc6a7d3c39ad5a, 0xbfc10a14d2a586b7),
		(0x3fb96a5b471a7f14, 0xbfb6904b859a0def),
		(0x3fc6a0598031fde2, 0xbfd0cad94ab1a70c),
		(0x3fb7821cd3cb1ca6, 0xbf9788854e1f2b9d),
		(0xbfb1c5afddd64fb7, 0x3fbd3cfcc2b60257),
		(0xbfb2fb9409021384, 0xbfb828b302f8e76f),
		(0xbfda8ab578292a74, 0x3fdfb013bfd5a295),
		(0xbfc6fe6c90368a42, 0x3fd6d3b26aa93fe0),
		(0x3fbedbdcb6666217, 0xbfb24e2a6b3119ec),
		(0x3f8e27302385b1f4, 0xbf91fe8f563a0898),
		(0x3fc01597c9024e18, 0x3fb73d4ddae90ede),
		(0xbfc5e0fa063fb809, 0xbfc18cc120e59c37),
		(0xbfce1bc01c42ca4a, 0x3fd4dbfc5f30f9cc),
		(0xbfce45b32775a248, 0xbff60da60c151d9b),
		(0x3f9503ba6c42f622, 0xbf9a412bbc476229),
		(0xbfbaff60db95fcd1, 0xbfad33ded1d91597),
		(0x3fa636617333c44a, 0x3f91d9638d7c64f2),
		(0x3fc5f1629310aa07, 0xbfd0be7b0aef9be9),
		(0x3fa5ac93abaf944e, 0x3f93e01920c0a216),
		(0xbf751c5611c470a2, 0x3f9179c9e383fd7a),
		(0xbfce1b23255d94ea, 0xbff6e4d250757534),
	]);
	let b = m(&[
		(0x3fe92aafd6c88ed7, 0x3fd8744f0b0a045e),
		(0xbfaff7405758322f, 0x3fb4fb1c421481a0),
		(0x3f787e4c402e218c, 0x3fdb59dab928c7b7),
		(0xbfb74d6037c3b97d, 0x3f3fa62bf7d97f7d),
		(0x3fa1eed5b0c7148e, 0xbfaac1f1d78a6aae),
		(0xbf94f35c75201b35, 0xbfc5ff0d207ce4f0),
		(0xbf5d4d72c3b7f8bc, 0x3f9b05fdcee995f3),
		(0x3fe68915e564ff23, 0x3fdcefd9a4261e53),
		(0xbfc7e3cb1729cb4c, 0x3fa4ec0d891a93b1),
		(0x3f9f5dd4d5c1c352, 0x3fdb0d4053b8e509),
		(0x3fad7d07a447cc3f, 0x3fd1988c26c4066d),
		(0x3faf84b7babd4d6d, 0x3f86db287f24400c),
		(0x3fb61f929e3a061b, 0x3fdbd3c53ae61a58),
		(0x3fc857d798f880f0, 0x3f811cacce4dfb3b),
		(0x3fe6dc44e7bfbe4a, 0xbfdb749120ad284d),
		(0xbf99e71ddb961d6d, 0xbf9c615a4a4b190b),
		(0xbf9af7d50eb52f30, 0x3f98dabaafb5fbc2),
		(0x3fbad45089eff9f8, 0x3fcf23c53ce0f187),
		(0x3fb56328cdf425ab, 0xbf61e79078264e45),
		(0xbf7335ef288502df, 0x3fdaae4569f45aca),
		(0xbfb1fd78f08ebd2a, 0xbfaa069cc3826156),
		(0x3fe8679e8de5349e, 0xbfd5779d36cfb61d),
		(0xbfc202581b950167, 0xbfd1f027f2b1d02c),
		(0x3fbb5b924cc56946, 0x3fb68ca8b96ee94c),
		(0xbf8cc08ce6f2150a, 0xbfb272a9c8c5971d),
		(0xbfa530098de67e94, 0x3fd08a37f508f5fc),
		(0x3f9fa26b404baa31, 0xbfae28d9ece53f05),
		(0xbfbc27b7c693a9be, 0xbfd3670cd46bb7cc),
		(0x3fecee369e2fb77b, 0x3f6526a53dcbfb36),
		(0x3f9083b2b4ae5005, 0x3f7e22be8e5a5bf7),
		(0xbfa5d0bd8cdb03dc, 0xbfc3dbda21152ede),
		(0xbfb9f2f6c10f08c2, 0xbf8b589b7cd287a1),
		(0x3fc0f1b089e9cd55, 0x3fce8d4d9610900d),
		(0xbfaa2641fa768769, 0x3fb9891826f152e1),
		(0x3f7f673673e8fbbc, 0xbf81af93664ec9de),
		(0x3fedf508be26283c, 0x3f81ea325c57345c),
	]);
	let e =
		GeneralizedEigen::<f64>::new(a.as_ref(), b.as_ref(), Par::Seq).unwrap();
	let want = [
		c64::new(-0.550025012506253, -0.3),
		c64::new(-0.450025012506253, 0.7),
		c64::new(-0.250025012506253, -1.5),
	];
	let mut count = [0usize; 3];
	for (alpha, beta) in e
		.S_a()
		.column_vector()
		.iter()
		.zip(e.S_b().column_vector().iter())
	{
		// exactly: neither component of a pair of a regular pencil is zero
		assert!(*alpha != c64::new(0.0, 0.0), "alpha = 0");
		assert!(*beta != c64::new(0.0, 0.0), "beta = 0");
		assert!((beta - c64::new(1.0, 0.0)).norm() < 1e-12, "beta = {beta}");
		let lambda = alpha / beta;
		let k = want
			.iter()
			.position(|w| (lambda - w).norm() < 1e-9)
			.unwrap_or_else(|| panic!("unexpected eigenvalue {lambda}"));
		count[k] += 1;
	}
	assert_eq!(count, [2, 2, 2]);
}

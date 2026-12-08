// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Kernel unit tests of the Sylvester solvers (tensor4all/colmat-rs#325), red-test stage: every test
// that reaches a `todo!()` stub panics. The bodies are in `unit_cases.rs` (all four dtypes) and
// `unit_real.rs` (`f32` and `f64`: DLASY2, DLALN2, DLARMM and the real 2x2-block cases), and are
// instantiated per dtype by the macro below, as the LAPACK suites of `evd/tests/mod.rs` are.
//
// The residual ratio is the one of LAPACK 3.12.0 TESTING/EIG/dget35.f and dsyl01.f (OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80); see `lapack_sylvester_support.rs`.
use super::*;
use dyn_stack::MemBuffer;

macro_rules! real_cases {
	(real) => {
		include!("unit_real.rs");
	};
	(complex) => {};
}
macro_rules! unit_suite {
	($name:ident, $ty:ty, $real:ty, $make:expr, $call:path, $kind:ident) => {
		#[allow(dead_code, unused_imports)]
		mod $name {
			use super::*;
			type Scalar = $ty;
			type Real = $real;
			fn scalar(re: Real, im: Real) -> Scalar {
				($make)(re, im)
			}
			include!("../../tests/lapack_support.rs");
			include!("../tests/lapack_sylvester_support.rs");
			#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
			fn trsyl_kernel(
				op_a: SylvesterOp,
				op_b: SylvesterOp,
				sign: SylvesterSign,
				a: MatRef<'_, Scalar>,
				b: MatRef<'_, Scalar>,
				c: MatMut<'_, Scalar>,
				par: Par,
				stack: &mut MemStack,
				p: Spec<TrsylParams, Scalar>,
			) -> TrsylReport<Real> {
				$call(op_a, op_b, sign, a, b, c, par, stack, p)
			}
			include!("unit_cases.rs");
			real_cases!($kind);
		}
	};
}
unit_suite!(f64, f64, f64, |re, _im| re, sylvester_from_schur_real, real);
unit_suite!(f32, f32, f32, |re, _im| re, sylvester_from_schur_real, real);
unit_suite!(
	c64,
	crate::c64,
	f64,
	crate::c64::new,
	sylvester_from_schur_cplx,
	complex
);
unit_suite!(
	c32,
	crate::c32,
	f32,
	crate::c32::new,
	sylvester_from_schur_cplx,
	complex
);

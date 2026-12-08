// Private test adapters. Copyright (c) tensor4all contributors. SPDX-License-Identifier: MIT
fn schur_call(
	h: MatMut<'_, Scalar>,
	q: Option<MatMut<'_, Scalar>>,
	wr: ColMut<'_, Real>,
	wi: ColMut<'_, Real>,
	par: Par,
	stack: &mut MemStack,
	p: Spec<SchurParams, Scalar>,
) -> Result<(), EvdError> {
	hessenberg_schur_real(h, q, wr, wi, par, stack, p)
}
fn vectors_call(
	t: MatRef<'_, Scalar>,
	q: Option<MatRef<'_, Scalar>>,
	x: MatMut<'_, Scalar>,
	par: Par,
	stack: &mut MemStack,
	p: Spec<EvdFromSchurParams, Scalar>,
) -> Result<(), EvdError> {
	eigenvectors_from_schur_real(t, q, x, par, stack, p)
}
#[allow(clippy::too_many_arguments)] // faer kernel shape, kept flat to match upstream
fn evd_call(
	a: MatRef<'_, Scalar>,
	wr: ColMut<'_, Real>,
	wi: ColMut<'_, Real>,
	left: Option<MatMut<'_, Scalar>>,
	right: Option<MatMut<'_, Scalar>>,
	par: Par,
	stack: &mut MemStack,
	p: Spec<EvdParams, Scalar>,
) -> Result<(), EvdError> {
	evd_real(
		a,
		wr.as_diagonal_mut(),
		wi.as_diagonal_mut(),
		left,
		right,
		par,
		stack,
		p,
	)
}
fn reorder_call(
	t: MatMut<'_, Scalar>,
	q: Option<MatMut<'_, Scalar>>,
	from: usize,
	to: usize,
	par: Par,
	stack: &mut MemStack,
) -> Result<usize, SchurReorderError> {
	reorder_schur_real(t, q, from, to, par, stack)
}

fn adjacent_call(
	t: MatMut<'_, Scalar>,
	q: Option<MatMut<'_, Scalar>>,
	start: usize,
	n1: usize,
	n2: usize,
) -> isize {
	schur::real_schur::schur_swap_checked(t, q, start, n1, n2, true)
}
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
	sylvester_from_schur_real(op_a, op_b, sign, a, b, c, par, stack, p)
}
/// full DLASY2: `(scale, xnorm, perturbed)`
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
fn lasy2_adapter(
	ltranl: bool,
	ltranr: bool,
	sign: SylvesterSign,
	n1: usize,
	n2: usize,
	tl: MatRef<'_, Scalar>,
	tr: MatRef<'_, Scalar>,
	b: MatRef<'_, Scalar>,
	x: MatMut<'_, Scalar>,
) -> (Real, Real, bool) {
	let r = sylvester::lasy2::lasy2(ltranl, ltranr, sign, n1, n2, tl, tr, b, x);
	(r.scale, r.xnorm, r.perturbed)
}

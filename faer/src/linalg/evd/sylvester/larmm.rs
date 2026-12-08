// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (tensor4all/colmat-rs#325): Rust translation of LAPACK 3.12.0
// `SRC/dlarmm.f` (and `slarmm.f`), as shipped in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80 (`lapack-netlib/SRC`). The
// arithmetic is identical to Reference-LAPACK 3.12.1 `6ec7f2bc` (verified by
// diff). Reference: C. C. Kjelgaard Mikkelsen and L. Karlsson, "Blocked
// Algorithms for Robust Solution of Triangular Linear Systems", PPAM 2017.
// Material changes: none beyond the translation (`DLAMCH('Safe minimum')` and
// `DLAMCH('Precision')` are `min_positive` and `eps`). LAPACK's copyright
// notice and license terms are in `faer/COPYING.LAPACK.BSD`, which ships with
// the crate (see `NOTICE`).
//! DLARMM: a scale factor $s \le 1$ such that $s (C_\text{norm} + A_\text{norm}
//! B_\text{norm})$ cannot overflow.
use crate::internal_prelude::*;

/// DLARMM: `anorm`, `bnorm` and `cnorm` are infinity norms of the factors of
/// the update `C <- C - A * B`; the result is `1` when no overflow is possible.
pub(crate) fn larmm<T: RealField>(anorm: T, bnorm: T, cnorm: T) -> T {
	let smlnum = min_positive::<T>() / eps::<T>();
	let bignum = (one::<T>() / smlnum) / from_f64::<T>(4.0);
	let half = from_f64::<T>(0.5);
	if bnorm <= one::<T>() {
		if &anorm * &bnorm > &bignum - &cnorm {
			return half;
		}
	} else if anorm > (&bignum - &cnorm) / &bnorm {
		return half / bnorm;
	}
	one::<T>()
}

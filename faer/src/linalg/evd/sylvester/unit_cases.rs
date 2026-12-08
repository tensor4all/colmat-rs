// Kernel unit tests U1-U14 (tensor4all/colmat-rs#325), all four dtypes. Included by `tests.rs`, in the
// dtype module that defines `Scalar`, `Real`, `scalar`, `trsyl_kernel` and includes the shared support
// (`lapack_support.rs`, `lapack_sylvester_support.rs`).

/// the kernel configurations every test runs: LAPACK's `?TRSYL`, `?TRSYL3` with the `ILAENV` tile
/// size, `?TRSYL3` with the smallest tile size, and `Auto`
fn all_params() -> Vec<(&'static str, Spec<TrsylParams, Scalar>)> {
	vec![
		("unblocked", trsyl_params(TrsylMethod::Unblocked, 0)),
		("blocked", trsyl_params(TrsylMethod::Blocked, 0)),
		("blocked-nb8", trsyl_params(TrsylMethod::Blocked, 8)),
		("auto", trsyl_params(TrsylMethod::Auto, 0)),
	]
}
/// the two algorithms, the blocked one with tiles of 8
fn paths() -> Vec<(&'static str, Spec<TrsylParams, Scalar>)> {
	vec![
		("unblocked", trsyl_params(TrsylMethod::Unblocked, 0)),
		("blocked-nb8", trsyl_params(TrsylMethod::Blocked, 8)),
	]
}
fn offdiag(n: usize) -> Real {
	1.0 / (n as Real).sqrt()
}
/// the 2x2 block starts of the real fixtures of `n` rows (ignored for complex `Scalar`)
fn blocks_for(n: usize) -> Vec<usize> {
	[1, 5, 10, 17, 24, 31]
		.into_iter()
		.filter(|&r| r + 1 < n)
		.collect()
}
/// the operand `op(v)` of a scalar
fn op_scalar(op: SylvesterOp, v: Scalar) -> Scalar {
	match op {
		SylvesterOp::Identity => v,
		SylvesterOp::Adjoint => conj(&v),
	}
}
fn finite(x: MatRef<'_, Scalar>) -> bool {
	max_entry(x).is_finite()
}

#[test]
fn u1_empty_problems_return_unit_scale() {
	for (m, n) in [(0, 0), (0, 4), (3, 0)] {
		for (label, p) in all_params() {
			for op_a in OPS {
				for op_b in OPS {
					for sign in SIGNS {
						let a = Mat::<Scalar>::zeros(m, m);
						let b = Mat::<Scalar>::zeros(n, n);
						let mut c = Mat::<Scalar>::zeros(m, n);
						// a valid size, also for an empty problem
						let req = sylvester_from_schur_scratch::<Scalar>(
							m,
							n,
							ParShape::Seq,
							p,
						);
						let mut mem = MemBuffer::new(req);
						let report = trsyl_kernel(
							op_a,
							op_b,
							sign,
							a.as_ref(),
							b.as_ref(),
							c.as_mut(),
							Par::Seq,
							MemStack::new(&mut mem),
							p,
						);
						crate::assert!(
							report
								== TrsylReport {
									scale: 1.0,
									near_common: false
								},
							"{label} {m}x{n}: {report:?}"
						);
					}
				}
			}
		}
	}
}

#[test]
fn u2_one_by_one_is_exact() {
	let a = Mat::from_fn(1, 1, |_, _| scalar(3.0, 1.0));
	let b = Mat::from_fn(1, 1, |_, _| scalar(1.0, -1.0));
	for (label, p) in all_params() {
		for op_a in OPS {
			for op_b in OPS {
				for sign in SIGNS {
					let ea = op_scalar(op_a, a[(0, 0)]);
					let eb = op_scalar(op_b, b[(0, 0)]);
					let d = ea + z(sign_value(sign)) * eb;
					let want = z(2.0);
					let c = Mat::from_fn(1, 1, |_, _| d * want);
					let (x, r) = run_kernel(
						op_a,
						op_b,
						sign,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						Par::Seq,
						p,
					);
					crate::assert!(
						r == TrsylReport {
							scale: 1.0,
							near_common: false
						},
						"{label} {op_a:?} {op_b:?} {sign:?}: {r:?}"
					);
					if imag(&d) == 0.0 {
						// a real denominator: the division is exact for every algorithm
						assert_eq!(
							x[(0, 0)],
							want,
							"{label} {op_a:?} {op_b:?} {sign:?}"
						);
					} else {
						// Baudin-Smith division (`ladiv`) is not correctly rounded
						crate::assert!(
							magnitude(x[(0, 0)] - want)
								<= 4.0 * syl_eps() * 2.0,
							"{label} {op_a:?} {op_b:?} {sign:?}: {:?}",
							x[(0, 0)]
						);
					}
				}
			}
		}
	}
	if <Scalar as ComplexField>::IS_REAL {
		// the values of the issue: a = 3, b = 1, c = 8 gives x = 2 (Plus) and x = 4 (Minus)
		let a = Mat::from_fn(1, 1, |_, _| z(3.0));
		let b = Mat::from_fn(1, 1, |_, _| z(1.0));
		let c = Mat::from_fn(1, 1, |_, _| z(8.0));
		for (label, p) in all_params() {
			for (sign, want) in
				[(SylvesterSign::Plus, 2.0), (SylvesterSign::Minus, 4.0)]
			{
				let (x, r) = run_kernel(
					SylvesterOp::Identity,
					SylvesterOp::Identity,
					sign,
					a.as_ref(),
					b.as_ref(),
					c.as_ref(),
					Par::Seq,
					p,
				);
				assert_eq!(x[(0, 0)], z(want), "{label} {sign:?}");
				assert_eq!(r.scale, 1.0, "{label} {sign:?}");
			}
		}
	}
}

#[test]
fn u3_diagonal_problems_are_entrywise_divisions() {
	// one addition and one division per entry; the coupling sums are exactly zero. Complex
	// division is Baudin-Smith (`ladiv`), which is not correctly rounded: 8 eps, not 2 eps
	let factor = if <Scalar as ComplexField>::IS_REAL {
		2.0
	} else {
		8.0
	};
	for (m, n) in [(7, 5), (19, 13)] {
		for sign in SIGNS {
			let neg = sign == SylvesterSign::Minus;
			let da = |i: usize| {
				scalar(1.5 + 0.1 * i as Real, 0.2 - 0.05 * i as Real)
			};
			let db = |j: usize| {
				let v = scalar(1.5 + 0.13 * j as Real, -0.1 + 0.07 * j as Real);
				if neg { -v } else { v }
			};
			let a =
				Mat::from_fn(m, m, |i, j| if i == j { da(i) } else { z(0.0) });
			let b =
				Mat::from_fn(n, n, |i, j| if i == j { db(i) } else { z(0.0) });
			let c = rhs(m, n, 3);
			for (label, p) in paths() {
				for op_a in OPS {
					for op_b in OPS {
						let (x, r) = run_kernel(
							op_a,
							op_b,
							sign,
							a.as_ref(),
							b.as_ref(),
							c.as_ref(),
							Par::Seq,
							p,
						);
						assert_eq!(r.scale, 1.0, "{label}");
						for j in 0..n {
							for i in 0..m {
								let d = op_scalar(op_a, da(i))
									+ z(sign_value(sign))
										* op_scalar(op_b, db(j));
								let want = c[(i, j)] / d;
								crate::assert!(
									magnitude(x[(i, j)] - want)
										<= factor * syl_eps() * magnitude(want),
									"{label} {m}x{n} {op_a:?} {op_b:?} {sign:?} ({i},{j}): {:?} vs {:?}",
									x[(i, j)],
									want
								);
							}
						}
					}
				}
			}
		}
	}
}

#[test]
fn u4_op_and_sign_duality() {
	// op(A) X + s X op(B) = C  <=>  op(B)^H Y + s Y op(A)^H = s C^H with Y = X^H
	let (m, n) = (19, 13);
	for sign in SIGNS {
		let neg = sign == SylvesterSign::Minus;
		let a = quasi_tri(m, 11, &blocks_for(m), false, offdiag(m));
		let b = quasi_tri(n, 12, &blocks_for(n), neg, offdiag(n));
		let c = rhs(m, n, 13);
		let ch = adjoint(c.as_ref());
		// the right-hand side of the dual system is `s C^H`
		let ch = if neg {
			Mat::from_fn(n, m, |i, j| -ch[(i, j)])
		} else {
			ch
		};
		for (label, p) in paths() {
			for op_a in OPS {
				for op_b in OPS {
					let (x, rx) = run_kernel(
						op_a,
						op_b,
						sign,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						Par::Seq,
						p,
					);
					let (y, ry) = run_kernel(
						flip(op_b),
						flip(op_a),
						sign,
						b.as_ref(),
						a.as_ref(),
						ch.as_ref(),
						Par::Seq,
						p,
					);
					let x1 = unscaled(x.as_ref(), rx.scale);
					let y1 = adjoint(unscaled(y.as_ref(), ry.scale).as_ref());
					crate::assert!(
						close_to(x1.as_ref(), y1.as_ref()),
						"{label} {op_a:?} {op_b:?} {sign:?}"
					);
				}
			}
		}
	}
}

#[test]
fn u5_blocks_are_standardized_and_unread_entries_are_not_read() {
	let (m, n) = (9, 11);
	for sign in SIGNS {
		let neg = sign == SylvesterSign::Minus;
		// real: two standardized 2x2 blocks in A (rows 1-2, 5-6) and three in B
		let a = quasi_tri(m, 21, &[1, 5], false, offdiag(m));
		let b = quasi_tri(n, 22, &[0, 4, 9], neg, offdiag(n));
		let a_nan = poison_unread(a.as_ref());
		let b_nan = poison_unread(b.as_ref());
		let c = rhs(m, n, 23);
		for (label, p) in paths() {
			for op_a in OPS {
				for op_b in OPS {
					let (x, r) = run_kernel(
						op_a,
						op_b,
						sign,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						Par::Seq,
						p,
					);
					let rho = residual_ratio(
						op_a,
						op_b,
						sign,
						a.as_ref(),
						b.as_ref(),
						x.as_ref(),
						c.as_ref(),
						r.scale,
						syl_smlnum(),
					);
					crate::assert!(
						rho < SYL_THRESH,
						"{label} {op_a:?} {op_b:?} {sign:?}: rho = {rho}"
					);
					let (x2, r2) = run_kernel(
						op_a,
						op_b,
						sign,
						a_nan.as_ref(),
						b_nan.as_ref(),
						c.as_ref(),
						Par::Seq,
						p,
					);
					crate::assert!(
						same_bits(x.as_ref(), x2.as_ref()) && r == r2,
						"{label} {op_a:?} {op_b:?} {sign:?}: unread entries changed the result"
					);
				}
			}
		}
	}
}

#[test]
fn u6_near_common_eigenvalues_are_flagged() {
	for (label, p) in paths() {
		// A = [1], B = [-1]: a + b = 0
		let a = Mat::from_fn(1, 1, |_, _| z(1.0));
		let b = Mat::from_fn(1, 1, |_, _| z(-1.0));
		let c = Mat::from_fn(1, 1, |_, _| z(1.0));
		for op_a in OPS {
			for op_b in OPS {
				let (x, r) = run_kernel(
					op_a,
					op_b,
					SylvesterSign::Plus,
					a.as_ref(),
					b.as_ref(),
					c.as_ref(),
					Par::Seq,
					p,
				);
				crate::assert!(
					r.near_common && finite(x.as_ref()),
					"{label} 1x1 {op_a:?} {op_b:?}: {r:?} {:?}",
					x[(0, 0)]
				);
			}
		}
		// a pair with lambda_A = -lambda_B: a 2x2 real block, or a complex diagonal entry
		let (a, b) = if <Scalar as ComplexField>::IS_REAL {
			(
				Mat::from_fn(2, 2, |i, j| z([[0.5, 0.4], [-0.4, 0.5]][i][j])),
				Mat::from_fn(2, 2, |i, j| z([[-0.5, 0.4], [-0.4, -0.5]][i][j])),
			)
		} else {
			(
				Mat::from_fn(2, 2, |i, j| {
					if i == j { scalar(0.5, 0.3) } else { z(0.0) }
				}),
				Mat::from_fn(2, 2, |i, j| {
					if i == j { scalar(-0.5, -0.3) } else { z(0.0) }
				}),
			)
		};
		let c = rhs(2, 2, 31);
		for op in OPS {
			// complex: conj(lambda) + conj(-lambda) = 0 needs equal operators
			let (x, r) = run_kernel(
				op,
				op,
				SylvesterSign::Plus,
				a.as_ref(),
				b.as_ref(),
				c.as_ref(),
				Par::Seq,
				p,
			);
			crate::assert!(
				r.near_common && finite(x.as_ref()),
				"{label} 2x2 pair {op:?}: {r:?}"
			);
		}
	}
	// the singular pair inside one diagonal tile of the blocked algorithm (tiles of 8)
	let n = 17;
	let mut a = quasi_tri(n, 41, &[], false, offdiag(n));
	let mut b = quasi_tri(n, 42, &[], false, offdiag(n));
	a[(3, 3)] = z(1.0);
	b[(5, 5)] = z(-1.0);
	let c = rhs(n, n, 43);
	for op_a in OPS {
		for op_b in OPS {
			let flags: Vec<bool> = paths()
				.into_iter()
				.map(|(label, p)| {
					let (x, r) = run_kernel(
						op_a,
						op_b,
						SylvesterSign::Plus,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						Par::Seq,
						p,
					);
					crate::assert!(
						finite(x.as_ref()),
						"{label} {op_a:?} {op_b:?}: non-finite X"
					);
					r.near_common
				})
				.collect();
			assert_eq!(
				flags,
				[true, true],
				"{op_a:?} {op_b:?}: the unblocked and blocked paths must both flag the pair"
			);
		}
	}
}

#[test]
fn u7_overflow_guard_rescales() {
	// the `DA11 < 1, DB > 1, DB > BIGNUM * DA11` branch of dtrsyl.f / ztrsyl.f. BIGNUM depends on
	// the size: SMLNUM = sfmin * M * N / eps (dtrsyl.f:245-249), so k is computed per (m, n)
	let a_val = (2.0 as Real).powi(-7);
	for (m, n) in [(1, 1), (1, 3), (3, 2)] {
		let smlnum = Real::MIN_POSITIVE * (m * n) as Real / Real::EPSILON;
		let bignum = 1.0 / smlnum;
		let k = (bignum * a_val).log2().floor() as i32 + 1;
		let c_val = (2.0 as Real).powi(k);
		crate::assert!(
			c_val > bignum * a_val && c_val / a_val < Real::MAX / 4.0
		);
		let a =
			Mat::from_fn(m, m, |i, j| if i == j { z(a_val) } else { z(0.0) });
		let b = Mat::<Scalar>::zeros(n, n);
		let mut c = Mat::<Scalar>::zeros(m, n);
		c[(0, 0)] = z(c_val);
		for (label, p) in all_params() {
			for op_a in OPS {
				for op_b in OPS {
					for sign in SIGNS {
						let (x, r) = run_kernel(
							op_a,
							op_b,
							sign,
							a.as_ref(),
							b.as_ref(),
							c.as_ref(),
							Par::Seq,
							p,
						);
						let ctx = format!(
							"{label} {m}x{n} {op_a:?} {op_b:?} {sign:?}: {r:?}"
						);
						crate::assert!(r.scale < 1.0 && r.scale > 0.0, "{ctx}");
						let got = x[(0, 0)] / r.scale;
						let want = z(c_val / a_val);
						crate::assert!(
							magnitude(got - want)
								<= 4.0 * syl_eps() * magnitude(want),
							"{ctx}: {got:?} vs {want:?}"
						);
						let rho = residual_ratio(
							op_a,
							op_b,
							sign,
							a.as_ref(),
							b.as_ref(),
							x.as_ref(),
							c.as_ref(),
							r.scale,
							smlnum_of(m, n),
						);
						crate::assert!(rho < SYL_THRESH, "{ctx}: rho = {rho}");
					}
				}
			}
		}
	}
}
/// the `SMLNUM` of the kernel for an `m x n` problem
fn smlnum_of(m: usize, n: usize) -> Real {
	Real::MIN_POSITIVE * (m * n) as Real / Real::EPSILON
}

#[test]
fn u8_subnormal_coefficients_stay_finite() {
	let tiny = Real::MIN_POSITIVE * (2.0 as Real).powi(-10);
	crate::assert!(tiny > 0.0 && tiny < Real::MIN_POSITIVE);
	for (m, n) in [(3, 2), (11, 9)] {
		let a =
			Mat::from_fn(m, m, |i, j| if i == j { z(tiny) } else { z(0.0) });
		let b =
			Mat::from_fn(n, n, |i, j| if i == j { z(tiny) } else { z(0.0) });
		let c = rhs(m, n, 51);
		for (label, p) in all_params() {
			for op_a in OPS {
				for op_b in OPS {
					let (x, r) = run_kernel(
						op_a,
						op_b,
						SylvesterSign::Plus,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						Par::Seq,
						p,
					);
					let ctx =
						format!("{label} {m}x{n} {op_a:?} {op_b:?}: {r:?}");
					crate::assert!(
						finite(x.as_ref()) && r.scale.is_finite(),
						"{ctx}"
					);
					let rho = residual_ratio(
						op_a,
						op_b,
						SylvesterSign::Plus,
						a.as_ref(),
						b.as_ref(),
						x.as_ref(),
						c.as_ref(),
						r.scale,
						smlnum_of(m, n),
					);
					crate::assert!(rho < SYL_THRESH, "{ctx}: rho = {rho}");
				}
			}
		}
	}
}

#[test]
fn u9_strided_views_match_contiguous_storage() {
	let (m, n) = (11, 9);
	let a = quasi_tri(m, 61, &[2, 6], false, offdiag(m));
	let b = quasi_tri(n, 62, &[1, 5], false, offdiag(n));
	let c = rhs(m, n, 63);
	for (label, p) in paths() {
		for op_a in OPS {
			for op_b in OPS {
				let (want, rw) = run_kernel(
					op_a,
					op_b,
					SylvesterSign::Plus,
					a.as_ref(),
					b.as_ref(),
					c.as_ref(),
					Par::Seq,
					p,
				);
				let want = unscaled(want.as_ref(), rw.scale);
				// layouts: 0 column-major, 1 row-major, 2 and 3 reversed
				for lc in 0..4 {
					let (la, lb) = ((lc + 1) % 4, (lc + 2) % 4);
					let put = |m: &Mat<Scalar>, layout: usize| {
						let mut s = guarded(m.nrows(), m.ncols(), layout);
						interior_mut(s.as_mut(), layout).copy_from(m);
						s
					};
					let sa = put(&a, la);
					let sb = put(&b, lb);
					let mut sc = put(&c, lc);
					let mut mem =
						MemBuffer::new(sylvester_from_schur_scratch::<Scalar>(
							m,
							n,
							ParShape::Seq,
							p,
						));
					let r = trsyl_kernel(
						op_a,
						op_b,
						SylvesterSign::Plus,
						interior(sa.as_ref(), la),
						interior(sb.as_ref(), lb),
						interior_mut(sc.as_mut(), lc),
						Par::Seq,
						MemStack::new(&mut mem),
						p,
					);
					let got = unscaled(interior(sc.as_ref(), lc), r.scale);
					crate::assert!(
						close_to(got.as_ref(), want.as_ref()),
						"{label} {op_a:?} {op_b:?} layouts ({la}, {lb}, {lc})"
					);
					crate::assert!(
						guards_ok(sc.as_ref()),
						"{label} {op_a:?} {op_b:?} layouts ({la}, {lb}, {lc}): the guard band of C changed"
					);
				}
			}
		}
	}
}

#[test]
fn u10_unblocked_and_blocked_agree_around_the_tile_size() {
	// the default tile size is LAPACK's `ILAENV` formula, which depends on min(m, n) but is
	// constant on this grid; a forced `block_size` is checked as well
	for block_size in [0, 8] {
		let nb = tile_size(block_size, 1, 1);
		let sizes = [nb - 1, nb, nb + 1, 2 * nb + 1];
		for &m in &sizes {
			for &n in &sizes {
				crate::assert!(
					tile_size(block_size, m, n) == nb,
					"the tile size must be constant on the grid"
				);
				for sign in SIGNS {
					let neg = sign == SylvesterSign::Minus;
					let a = quasi_tri(m, 71, &blocks_for(m), false, offdiag(m));
					let b = quasi_tri(n, 72, &blocks_for(n), neg, offdiag(n));
					let c = rhs(m, n, 73);
					for op_a in OPS {
						for op_b in OPS {
							let (xu, ru) = run_kernel(
								op_a,
								op_b,
								sign,
								a.as_ref(),
								b.as_ref(),
								c.as_ref(),
								Par::Seq,
								trsyl_params(
									TrsylMethod::Unblocked,
									block_size,
								),
							);
							let (xb, rb) = run_kernel(
								op_a,
								op_b,
								sign,
								a.as_ref(),
								b.as_ref(),
								c.as_ref(),
								Par::Seq,
								trsyl_params(TrsylMethod::Blocked, block_size),
							);
							let ctx = format!(
								"block_size {block_size}: {m}x{n} {op_a:?} {op_b:?} {sign:?}"
							);
							crate::assert!(
								ru.near_common == rb.near_common,
								"{ctx}: {ru:?} vs {rb:?}"
							);
							crate::assert!(
								close_to(
									unscaled(xb.as_ref(), rb.scale).as_ref(),
									unscaled(xu.as_ref(), ru.scale).as_ref()
								),
								"{ctx}: {ru:?} vs {rb:?}"
							);
						}
					}
				}
			}
		}
	}
}

#[cfg(feature = "threadteam")]
#[test]
fn u12_team_matches_sequential_and_is_reproducible_per_width() {
	let n = 150;
	let a = quasi_tri(n, 81, &[10, 47, 95], false, offdiag(n));
	let b = quasi_tri(n, 82, &[20, 47, 100], false, offdiag(n));
	let c = rhs(n, n, 83);
	let p = trsyl_params(TrsylMethod::Blocked, 0);
	let go = |par: Par<'_>| {
		run_kernel(
			SylvesterOp::Identity,
			SylvesterOp::Adjoint,
			SylvesterSign::Plus,
			a.as_ref(),
			b.as_ref(),
			c.as_ref(),
			par,
			p,
		)
	};
	let (xs, rs) = go(Par::Seq);
	let (x2, r2) = crate::utils::team::with_team(2, go);
	let (x2b, r2b) = crate::utils::team::with_team(2, go);
	let (x4, r4) = crate::utils::team::with_team(4, go);
	for (label, x, r) in [("team 2", &x2, r2), ("team 4", &x4, r4)] {
		crate::assert!(
			r.near_common == rs.near_common
				&& close_to(
					unscaled(x.as_ref(), r.scale).as_ref(),
					unscaled(xs.as_ref(), rs.scale).as_ref()
				),
			"{label}: {r:?} vs {rs:?}"
		);
	}
	crate::assert!(
		same_bits(x2.as_ref(), x2b.as_ref()) && r2 == r2b,
		"two runs at width 2 differ"
	);
}

#[test]
fn u13_scratch_query_is_enough_for_every_method_and_shape() {
	for (m, n) in [(23, 14), (14, 23), (9, 1), (1, 9)] {
		let a = quasi_tri(m, 91, &blocks_for(m), false, offdiag(m));
		let b = quasi_tri(n, 92, &blocks_for(n), false, offdiag(n));
		let c = rhs(m, n, 93);
		for (label, p) in all_params() {
			// `run_kernel` hands the kernel a buffer of exactly the queried size: `dyn_stack`
			// panics on an overrun
			let (x, r) = run_kernel(
				SylvesterOp::Identity,
				SylvesterOp::Identity,
				SylvesterSign::Plus,
				a.as_ref(),
				b.as_ref(),
				c.as_ref(),
				Par::Seq,
				p,
			);
			crate::assert!(finite(x.as_ref()), "{label} {m}x{n}: {r:?}");
			#[cfg(feature = "threadteam")]
			{
				let (xt, rt) = crate::utils::team::with_team(2, |par| {
					run_kernel(
						SylvesterOp::Identity,
						SylvesterOp::Identity,
						SylvesterSign::Plus,
						a.as_ref(),
						b.as_ref(),
						c.as_ref(),
						par,
						p,
					)
				});
				crate::assert!(
					finite(xt.as_ref()),
					"{label} {m}x{n} team: {rt:?}"
				);
			}
		}
	}
}

#[test]
fn u14_non_finite_input_does_not_panic() {
	// the output is unspecified (documented); the contract is: no panic
	let (m, n) = (13, 11);
	let a = quasi_tri(m, 101, &blocks_for(m), false, offdiag(m));
	let b = quasi_tri(n, 102, &blocks_for(n), false, offdiag(n));
	let c = rhs(m, n, 103);
	let mut c_nan = c.clone();
	c_nan[(3, 4)] = scalar(Real::NAN, Real::NAN);
	let mut a_inf = a.clone();
	a_inf[(2, 7)] = scalar(Real::INFINITY, 0.0);
	let mut b_nan = b.clone();
	b_nan[(0, 0)] = scalar(Real::NAN, Real::NAN);
	for (_, p) in all_params() {
		for op_a in OPS {
			for sign in SIGNS {
				let _ = run_kernel(
					op_a,
					SylvesterOp::Identity,
					sign,
					a.as_ref(),
					b.as_ref(),
					c_nan.as_ref(),
					Par::Seq,
					p,
				);
				let _ = run_kernel(
					op_a,
					SylvesterOp::Adjoint,
					sign,
					a_inf.as_ref(),
					b.as_ref(),
					c.as_ref(),
					Par::Seq,
					p,
				);
				let _ = run_kernel(
					op_a,
					SylvesterOp::Identity,
					sign,
					a.as_ref(),
					b_nan.as_ref(),
					c.as_ref(),
					Par::Seq,
					p,
				);
			}
		}
	}
}

#[test]
fn u18_blocked_scratch_is_empty_exactly_when_lapack_falls_back() {
	// `?TRSYL3` hands a problem with one tile along either dimension (counted
	// before the 2x2 shift) to `?TRSYL` without touching its workspace
	// (`dtrsyl3.f:304-306`), so the query reserves nothing there (#327 review)
	for block_size in [0, 8] {
		let p = trsyl_params(TrsylMethod::Blocked, block_size);
		for (m, n) in [(1, 1), (5, 300), (300, 5), (8, 8)] {
			crate::assert!(Ord::min(m, n) <= tile_size(block_size, m, n));
			let req =
				sylvester_from_schur_scratch::<Scalar>(m, n, ParShape::Seq, p);
			crate::assert!(
				req == StackReq::EMPTY,
				"block_size {block_size}, {m}x{n}: {req:?}"
			);
		}
		let (m, n) = (200, 150);
		crate::assert!(Ord::min(m, n) > tile_size(block_size, m, n));
		let req =
			sylvester_from_schur_scratch::<Scalar>(m, n, ParShape::Seq, p);
		crate::assert!(
			req != StackReq::EMPTY,
			"block_size {block_size}, {m}x{n}"
		);
	}
	// the 2x2 shift itself can leave a single tile: a block at rows 7..9 moves
	// the boundary at 8 to 9 = m. That path runs the blocked loop, so it keeps
	// its reservation, and the exact query must still suffice (`run_kernel`
	// sizes the buffer from it; an overrun panics)
	let (m, n) = (9, 17);
	let p = trsyl_params(TrsylMethod::Blocked, 8);
	crate::assert!(
		sylvester_from_schur_scratch::<Scalar>(m, n, ParShape::Seq, p)
			!= StackReq::EMPTY
	);
	let a = quasi_tri(m, 181, &[7], false, offdiag(m));
	let b = quasi_tri(n, 182, &[3], false, offdiag(n));
	let c = rhs(m, n, 183);
	for op_a in OPS {
		for op_b in OPS {
			let (x, r) = run_kernel(
				op_a,
				op_b,
				SylvesterSign::Plus,
				a.as_ref(),
				b.as_ref(),
				c.as_ref(),
				Par::Seq,
				p,
			);
			let rho = residual_ratio(
				op_a,
				op_b,
				SylvesterSign::Plus,
				a.as_ref(),
				b.as_ref(),
				x.as_ref(),
				c.as_ref(),
				r.scale,
				syl_smlnum(),
			);
			crate::assert!(rho < SYL_THRESH, "{op_a:?} {op_b:?}: rho = {rho}");
		}
	}
}

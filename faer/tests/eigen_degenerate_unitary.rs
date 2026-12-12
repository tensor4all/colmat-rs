//! Regression tests for tensor4all/colmat-rs#402:
//! `Mat::eigen` and the complex Schur path on degenerate / nearly repeated
//! unitary matrices, Qiskit/qiskit#15610 inputs, and controlled-gate products.
//!
//! For every `Ok` decomposition, the relative eigenvector residual
//! `||A V - V diag(w)||_F / ||A||_F`, unit eigenvector-norm error, unit-circle
//! eigenvalue deviation (for unitary inputs), Schur reconstruction error
//! `||A - Q T Q^H||_F / ||A||_F`, and Schur-vector unitarity `||Q^H Q - I||_F`
//! are checked against the bound `16 * eps * n`.

mod common;

use colmat::diag::Diag;
use colmat::linalg::evd::{
	BalanceJob, ComputeEigenvectors, EvdError, EvdParams, SchurDecompParams,
	SchurParams, evd_cplx, evd_scratch, schur_cplx, schur_scratch,
};
use colmat::{Col, Mat, MatRef, Par, auto, c32, c64};
use common::*;
use dyn_stack::{MemBuffer, MemStack};
use num_complex::Complex;

/// Deterministic splitmix64 PRNG so tests do not depend on the optional `rand`
/// feature.
struct Rng64(u64);

impl Rng64 {
	fn new(seed: u64) -> Self {
		Self(seed)
	}

	fn next_u64(&mut self) -> u64 {
		self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
		z ^ (z >> 31)
	}

	/// Uniform in (0, 1).
	fn next_open01(&mut self) -> f64 {
		let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
		if u == 0.0 {
			0.5 / (1u64 << 53) as f64
		} else {
			u
		}
	}

	/// Standard normal via Box-Muller.
	fn next_normal(&mut self) -> f64 {
		let u1 = self.next_open01();
		let u2 = self.next_open01();
		(-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
	}
}

/// Haar-distributed unitary via Mezzadri's QR construction (phase-normalized R
/// diagonal).
fn haar_unitary_f64(n: usize, rng: &mut Rng64) -> Mat<c64> {
	let g = Mat::<c64>::from_fn(n, n, |_, _| {
		c64::new(rng.next_normal(), rng.next_normal())
	});
	let qr = g.qr(Par::Seq);
	let mut q = qr.compute_Q(Par::Seq);
	let r = qr.R();
	for j in 0..n {
		let d = r[(j, j)];
		let abs = d.re.hypot(d.im);
		let phase = if abs > 0.0 {
			c64::new(d.re / abs, d.im / abs)
		} else {
			c64::ONE
		};
		for i in 0..n {
			q[(i, j)] *= phase;
		}
	}
	q
}

fn c64_to_c32(a: MatRef<'_, c64>) -> Mat<c32> {
	Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
		c32::new(a[(i, j)].re as f32, a[(i, j)].im as f32)
	})
}

/// Conjugates a diagonal spectrum of unit phases by a Haar-random unitary: `Q *
/// diag(w) * Q^H`.
fn unitary_from_phases(phases: &[c64], seed: u64) -> Mat<c64> {
	let n = phases.len();
	let mut rng = Rng64::new(seed);
	let q = haar_unitary_f64(n, &mut rng);
	let mut qd = Mat::<c64>::zeros(n, n);
	for j in 0..n {
		for i in 0..n {
			qd[(i, j)] = q[(i, j)] * phases[j];
		}
	}
	&qd * q.adjoint()
}

fn exp_i(theta: f64) -> c64 {
	c64::new(theta.cos(), theta.sin())
}

/// The 16x16 permutation unitary from Qiskit/qiskit#15610
/// (and its regression test in Qiskit/qiskit#15635):
/// fixed points at {0, 3, 5, 6, 9, 10, 12, 15} and two 4-cycles
/// (1 -> 7 -> 4 -> 13 -> 1) and (2 -> 14 -> 8 -> 11 -> 2), giving
/// eigenvalues +1 (mult 10), -1 (mult 2), +i (mult 2), -i (mult 2).
fn qiskit_15610_base_mat() -> Mat<c64> {
	const PERM: [usize; 16] =
		[0, 7, 14, 3, 13, 5, 6, 4, 11, 9, 10, 2, 12, 1, 8, 15];
	let mut m = Mat::<c64>::zeros(16, 16);
	for (i, &j) in PERM.iter().enumerate() {
		m[(i, j)] = c64::ONE;
	}
	m
}

/// Block-diagonal controlled matrix `I_n ⊕ U` (control on MSB = 1) or `U ⊕ I_n`
/// (control = 0).
fn controlled_block(u: MatRef<'_, c64>, ctrl_on_lower_block: bool) -> Mat<c64> {
	let n = u.nrows();
	let mut c = Mat::<c64>::identity(2 * n, 2 * n);
	let off = if ctrl_on_lower_block { n } else { 0 };
	for j in 0..n {
		for i in 0..n {
			c[(off + i, off + j)] = u[(i, j)];
		}
	}
	c
}

/// Polar projection `U V^H` (closest unitary) from the SVD of `a`.
fn closest_unitary(a: MatRef<'_, c64>) -> Mat<c64> {
	let svd = a.svd(Par::Seq).unwrap();
	svd.U() * svd.V().adjoint()
}

/// Computes QSD-style demultiplex inputs `L0 * L1^H` and `R0 * R1^H` from a
/// `2m x 2m` unitary `u` (reproducing the degenerate unitaries fed to Schur
/// inside QSD demultiplexing, recursively down to size 4).
fn collect_qsd_demux_matrices(
	prefix: &str,
	u: MatRef<'_, c64>,
	out: &mut Vec<(String, Mat<c64>)>,
) {
	let n = u.nrows();
	if n < 8 {
		return;
	}
	let m = n / 2;
	let u00 = u.submatrix(0, 0, m, m);
	let u01 = u.submatrix(0, m, m, m);
	let u10 = u.submatrix(m, 0, m, m);
	let u11 = u.submatrix(m, m, m, m);

	let svd00 = u00.svd(Par::Seq).unwrap();
	let svd11 = u11.svd(Par::Seq).unwrap();
	let svd01 = u01.svd(Par::Seq).unwrap();
	let svd10 = u10.svd(Par::Seq).unwrap();

	let l0 = svd00.U().to_owned();
	let l1 = svd11.U().to_owned();
	let r0 = svd00.V().to_owned();
	let r1 = svd11.V().to_owned();
	let l0_alt = svd01.U().to_owned();
	let l1_alt = svd10.U().to_owned();

	let m_l = &l0 * l1.adjoint();
	let m_r = &r0 * r1.adjoint();
	let m_alt = &l0_alt * l1_alt.adjoint();

	// Also form the closest-unitary projected demultiplex product as in QSD
	let cu_l = closest_unitary(m_l.as_ref());
	out.push((format!("{prefix}_demux_L0L1H_n{m}"), m_l));
	out.push((format!("{prefix}_demux_R0R1H_n{m}"), m_r));
	out.push((format!("{prefix}_demux_alt_n{m}"), m_alt));
	out.push((format!("{prefix}_demux_closest_n{m}"), cu_l));

	// Recurse one level deeper using the unitary factor from Schur/EVD
	if m >= 8 {
		collect_qsd_demux_matrices(&format!("{prefix}_L0"), l0.as_ref(), out);
		collect_qsd_demux_matrices(&format!("{prefix}_L1"), l1.as_ref(), out);
	}
}

/// Cyclic shift (companion of `z^n - 1`): all zeros on diagonal, all ones on
/// subdiagonal.
fn cyclic_shift(n: usize) -> Mat<c64> {
	let mut m = Mat::<c64>::zeros(n, n);
	for j in 0..n {
		m[((j + 1) % n, j)] = c64::ONE;
	}
	m
}

/// Block-diagonal direct sum of `copies` identical `k x k` cyclic shifts.
fn repeated_cyclic_shift(k: usize, copies: usize) -> Mat<c64> {
	let n = k * copies;
	let mut m = Mat::<c64>::zeros(n, n);
	for b in 0..copies {
		let off = b * k;
		for j in 0..k {
			m[(off + (j + 1) % k, off + j)] = c64::ONE;
		}
	}
	m
}

/// Quantum Fourier Transform `F_n` (only 4 distinct eigenvalues `{1, -1, i,
/// -i}`).
fn qft_matrix(n: usize) -> Mat<c64> {
	let scale = 1.0 / (n as f64).sqrt();
	Mat::from_fn(n, n, |i, j| {
		let theta = core::f64::consts::TAU * ((i * j) as f64) / (n as f64);
		c64::new(theta.cos() * scale, theta.sin() * scale)
	})
}

/// Grover diffusion operator `2 |s><s| - I` (eigenvalues +1 mult 1, -1 mult
/// n-1).
fn grover_diffusion(n: usize) -> Mat<c64> {
	let two_over_n = 2.0 / (n as f64);
	Mat::from_fn(n, n, |i, j| {
		let re = if i == j { two_over_n - 1.0 } else { two_over_n };
		c64::new(re, 0.0)
	})
}

/// Applies a single-qubit `2x2` gate `g` on qubit `target` controlled on all
/// qubits in `ctrls` (being |1>) to an `n = 2^nq` matrix in place (`A <- G *
/// A`).
fn apply_controlled_1q(
	a: &mut Mat<c64>,
	nq: usize,
	ctrls: &[usize],
	target: usize,
	g: [[c64; 2]; 2],
) {
	let n = 1usize << nq;
	let tbit = 1usize << target;
	let ctrl_mask: usize = ctrls.iter().fold(0, |acc, &q| acc | (1usize << q));
	for basis in 0..n {
		if (basis & tbit) != 0 || (basis & ctrl_mask) != ctrl_mask {
			continue;
		}
		let i0 = basis;
		let i1 = basis | tbit;
		for col in 0..n {
			let v0 = a[(i0, col)];
			let v1 = a[(i1, col)];
			a[(i0, col)] = g[0][0] * v0 + g[0][1] * v1;
			a[(i1, col)] = g[1][0] * v0 + g[1][1] * v1;
		}
	}
}

fn ry_gate(theta: f64) -> [[c64; 2]; 2] {
	let c = c64::new((0.5 * theta).cos(), 0.0);
	let s = c64::new((0.5 * theta).sin(), 0.0);
	[[c, -s], [s, c]]
}

fn rz_gate(theta: f64) -> [[c64; 2]; 2] {
	[
		[exp_i(-0.5 * theta), c64::ZERO],
		[c64::ZERO, exp_i(0.5 * theta)],
	]
}

fn phase_gate(theta: f64) -> [[c64; 2]; 2] {
	[[c64::ONE, c64::ZERO], [c64::ZERO, exp_i(theta)]]
}

fn x_gate() -> [[c64; 2]; 2] {
	[[c64::ZERO, c64::ONE], [c64::ONE, c64::ZERO]]
}

fn z_gate() -> [[c64; 2]; 2] {
	[[c64::ONE, c64::ZERO], [c64::ZERO, -c64::ONE]]
}

fn h_gate() -> [[c64; 2]; 2] {
	let s = c64::new(core::f64::consts::FRAC_1_SQRT_2, 0.0);
	[[s, s], [s, -s]]
}

/// Builds all unitary test matrices required by issue #402.
fn build_all_cases() -> Vec<(String, Mat<c64>)> {
	let mut cases = Vec::new();

	// (a) Qiskit/qiskit#15610 inputs
	let base = qiskit_15610_base_mat();
	let cop_lo = controlled_block(base.as_ref(), true);
	let cop_hi = controlled_block(base.as_ref(), false);
	cases.push(("qiskit_15610_base_16".into(), base.clone()));
	cases.push(("qiskit_15610_ctrl_lo_32".into(), cop_lo.clone()));
	cases.push(("qiskit_15610_ctrl_hi_32".into(), cop_hi.clone()));

	// Haar-conjugated versions so balancing cannot isolate diagonal fixed
	// points
	let mut rng_q = Rng64::new(0x15610);
	let q16 = haar_unitary_f64(16, &mut rng_q);
	let base_conj = &q16 * &base * q16.adjoint();
	cases.push(("qiskit_15610_base_haar_conj_16".into(), base_conj));
	let q32 = haar_unitary_f64(32, &mut rng_q);
	let cop_conj = &q32 * &cop_lo * q32.adjoint();
	cases.push(("qiskit_15610_ctrl_haar_conj_32".into(), cop_conj));

	// QSD demultiplex intermediate unitaries from base_mat and cop_lo
	collect_qsd_demux_matrices("qiskit_15610_base", base.as_ref(), &mut cases);
	collect_qsd_demux_matrices(
		"qiskit_15610_ctrl",
		cop_lo.as_ref(),
		&mut cases,
	);

	// (b) Unitaries with exactly repeated and nearly repeated eigenvalues
	for &n in &[4usize, 8, 16, 32] {
		// Exact multiplicity cases
		// 1. All +1 conjugated by Haar unitary (I + O(eps) noise)
		cases.push((
			format!("exact_all_plus1_n{n}"),
			unitary_from_phases(&vec![c64::ONE; n], 100 + n as u64),
		));
		// 2. All -1 conjugated by Haar unitary
		cases.push((
			format!("exact_all_minus1_n{n}"),
			unitary_from_phases(&vec![-c64::ONE; n], 200 + n as u64),
		));
		// 3. Half +1, half -1
		let half_pm: Vec<c64> = (0..n)
			.map(|k| if k < n / 2 { c64::ONE } else { -c64::ONE })
			.collect();
		cases.push((
			format!("exact_half_pm1_n{n}"),
			unitary_from_phases(&half_pm, 300 + n as u64),
		));
		// 4. Fourth roots of unity {1, i, -1, -i} repeated n/4 times
		let roots4: Vec<c64> = (0..n)
			.map(|k| match k % 4 {
				0 => c64::ONE,
				1 => c64::new(0.0, 1.0),
				2 => -c64::ONE,
				_ => c64::new(0.0, -1.0),
			})
			.collect();
		cases.push((
			format!("exact_roots4_n{n}"),
			unitary_from_phases(&roots4, 400 + n as u64),
		));
		// 5. Arbitrary phase with multiplicity n/2 + another with n/2
		let arb_mult: Vec<c64> = (0..n)
			.map(|k| if k < n / 2 { exp_i(0.7) } else { exp_i(-2.1) })
			.collect();
		cases.push((
			format!("exact_arb_mult_n{n}"),
			unitary_from_phases(&arb_mult, 500 + n as u64),
		));

		// 6. Cyclic shift (already unreduced Hessenberg, zero diagonal ->
		//    forces exceptional shifts)
		cases.push((format!("cyclic_shift_n{n}"), cyclic_shift(n)));
		if n >= 8 {
			cases.push((
				format!("repeated_4cycle_n{n}"),
				repeated_cyclic_shift(4, n / 4),
			));
		}
		// 7. Structured degenerate unitaries: QFT and Grover diffusion
		cases.push((format!("qft_n{n}"), qft_matrix(n)));
		cases.push((format!("grover_diffusion_n{n}"), grover_diffusion(n)));

		// Nearly repeated clusters within 1e-12 .. 1e-8 (plus 1e-6 for c32
		// resolution)
		for &(label, delta) in &[
			("1e-12", 1e-12_f64),
			("1e-10", 1e-10_f64),
			("1e-8", 1e-8_f64),
			("1e-6", 1e-6_f64),
		] {
			// Cluster near +1
			let near_p1: Vec<c64> =
				(0..n).map(|k| exp_i(delta * (k as f64))).collect();
			cases.push((
				format!("cluster_plus1_{label}_n{n}"),
				unitary_from_phases(&near_p1, 1000 + n as u64),
			));
			// Cluster near -1
			let near_m1: Vec<c64> =
				(0..n).map(|k| -exp_i(delta * (k as f64))).collect();
			cases.push((
				format!("cluster_minus1_{label}_n{n}"),
				unitary_from_phases(&near_m1, 2000 + n as u64),
			));
			// Paired clusters near +1 and -1
			let near_pm1: Vec<c64> = (0..n)
				.map(|k| {
					if k < n / 2 {
						exp_i(delta * (k as f64))
					} else {
						-exp_i(delta * ((k - n / 2) as f64))
					}
				})
				.collect();
			cases.push((
				format!("cluster_pm1_{label}_n{n}"),
				unitary_from_phases(&near_pm1, 3000 + n as u64),
			));
			// Cluster near arbitrary phase e^{i * 1.234}
			let near_arb: Vec<c64> =
				(0..n).map(|k| exp_i(1.234 + delta * (k as f64))).collect();
			cases.push((
				format!("cluster_arb_{label}_n{n}"),
				unitary_from_phases(&near_arb, 4000 + n as u64),
			));
		}
	}

	// Larger size n = 80 (> default blocking_threshold = 75) to exercise
	// default multishift_qr + AED
	{
		let n = 80usize;
		let half_pm: Vec<c64> = (0..n)
			.map(|k| if k < n / 2 { c64::ONE } else { -c64::ONE })
			.collect();
		cases.push((
			"exact_half_pm1_n80".into(),
			unitary_from_phases(&half_pm, 8001),
		));
		let near_pm1: Vec<c64> = (0..n)
			.map(|k| {
				if k < n / 2 {
					exp_i(1e-10 * (k as f64))
				} else {
					-exp_i(1e-10 * ((k - n / 2) as f64))
				}
			})
			.collect();
		cases.push((
			"cluster_pm1_1e-10_n80".into(),
			unitary_from_phases(&near_pm1, 8002),
		));
		cases.push(("cyclic_shift_n80".into(), cyclic_shift(n)));
		cases.push((
			"repeated_4cycle_n80".into(),
			repeated_cyclic_shift(4, n / 4),
		));
		cases.push(("grover_diffusion_n80".into(), grover_diffusion(n)));
	}

	// (c) Products of controlled gates as in QSD, sizes 4, 8, 16 (2, 3, 4
	// qubits)
	for &(nq, n) in &[(2usize, 4usize), (3, 8), (4, 16)] {
		// 1. Single controlled-X (CNOT / Toffoli / C^3-X)
		let mut cx = Mat::<c64>::identity(n, n);
		let ctrls: Vec<usize> = (0..nq - 1).collect();
		apply_controlled_1q(&mut cx, nq, &ctrls, nq - 1, x_gate());
		cases.push((format!("ctrl_multi_x_n{n}"), cx));

		// 2. Single controlled-Z (CZ / CCZ / C^3-Z)
		let mut cz = Mat::<c64>::identity(n, n);
		apply_controlled_1q(&mut cz, nq, &ctrls, nq - 1, z_gate());
		cases.push((format!("ctrl_multi_z_n{n}"), cz));

		// 3. Controlled small-angle phase gate (near-degenerate near +1)
		let mut cphase = Mat::<c64>::identity(n, n);
		apply_controlled_1q(&mut cphase, nq, &ctrls, nq - 1, phase_gate(1e-10));
		cases.push((format!("ctrl_phase_1e-10_n{n}"), cphase));

		// 4. Product of controlled gates (QSD-like multiplexed layers: C-Ry,
		//    C-Rz, CNOT, H)
		let mut prod = Mat::<c64>::identity(n, n);
		for q in 0..nq - 1 {
			apply_controlled_1q(
				&mut prod,
				nq,
				&[q],
				q + 1,
				ry_gate(0.37 * (q + 1) as f64),
			);
			apply_controlled_1q(&mut prod, nq, &[q + 1], q, x_gate());
			apply_controlled_1q(
				&mut prod,
				nq,
				&[q],
				q + 1,
				rz_gate(1.13 * (q + 1) as f64),
			);
		}
		apply_controlled_1q(&mut prod, nq, &[], 0, h_gate());
		apply_controlled_1q(&mut prod, nq, &ctrls, nq - 1, z_gate());
		cases.push((format!("ctrl_gate_product_qsd_n{n}"), prod.clone()));

		// 5. Product of controlled gates with near-identity angles (clustered
		//    near +1)
		let mut prod_near = Mat::<c64>::identity(n, n);
		for q in 0..nq - 1 {
			apply_controlled_1q(
				&mut prod_near,
				nq,
				&[q],
				q + 1,
				ry_gate(1e-9 * (q + 1) as f64),
			);
			apply_controlled_1q(
				&mut prod_near,
				nq,
				&[q],
				q + 1,
				phase_gate(1e-11 * (q + 2) as f64),
			);
		}
		apply_controlled_1q(&mut prod_near, nq, &ctrls, nq - 1, rz_gate(1e-10));
		cases.push((format!("ctrl_gate_product_near_id_n{n}"), prod_near));

		// 6. Product of controlled gates conjugated by a Haar unitary (dense)
		let mut rng = Rng64::new(6000 + n as u64);
		let q = haar_unitary_f64(n, &mut rng);
		let prod_conj = &q * &prod * q.adjoint();
		cases.push((format!("ctrl_gate_product_qsd_conj_n{n}"), prod_conj));

		// 7. Demultiplex-like product U0 * U1^H of two controlled-gate products
		let mut u1 = Mat::<c64>::identity(n, n);
		for q in 0..nq - 1 {
			apply_controlled_1q(&mut u1, nq, &[q], q + 1, z_gate());
			apply_controlled_1q(
				&mut u1,
				nq,
				&[q + 1],
				q,
				ry_gate(0.5 + 1e-10 * q as f64),
			);
		}
		let demux = &prod * u1.adjoint();
		cases.push((format!("ctrl_gate_demux_prod_n{n}"), demux));
	}

	cases
}

/// Computes `||A V - V diag(w)||_F / ||A||_F` in f64 (widening `c32` inputs so
/// the residual itself does not lose precision).
fn eigen_residual_f64<T>(
	a: MatRef<'_, Complex<T>>,
	v: MatRef<'_, Complex<T>>,
	w: &[Complex<T>],
) -> f64
where
	T: RealField + Copy + Into<f64>,
{
	let n = a.nrows();
	let a64 = Mat::<c64>::from_fn(n, n, |i, j| {
		c64::new(a[(i, j)].re.into(), a[(i, j)].im.into())
	});
	let v64 = Mat::<c64>::from_fn(n, n, |i, j| {
		c64::new(v[(i, j)].re.into(), v[(i, j)].im.into())
	});
	let av = &a64 * &v64;
	let mut diff_sq = 0.0f64;
	let mut a_sq = 0.0f64;
	for j in 0..n {
		let wj = c64::new(w[j].re.into(), w[j].im.into());
		for i in 0..n {
			let d = av[(i, j)] - v64[(i, j)] * wj;
			diff_sq += d.re * d.re + d.im * d.im;
			let aij = a64[(i, j)];
			a_sq += aij.re * aij.re + aij.im * aij.im;
		}
	}
	diff_sq.sqrt() / a_sq.sqrt().max(f64::MIN_POSITIVE)
}

/// Residual bound stated in acceptance: `16 * eps * n`.
const RESIDUAL_FACTOR: f64 = 16.0;

fn check_eigen_c64(
	label: &str,
	a: MatRef<'_, c64>,
	par: Par<'_>,
	unitary_check: bool,
) {
	let n = a.nrows();
	let res = a.eigen(par);
	let evd = match res {
		Ok(e) => e,
		Err(EvdError::NoConvergence) => {
			panic!("{label} (c64): Mat::eigen returned NoConvergence");
		},
	};
	let u = evd.U();
	let s: Vec<c64> = evd.S().column_vector().iter().copied().collect();
	assert!(u.is_all_finite(), "{label} (c64): non-finite eigenvector");
	assert!(
		s.iter().all(|w| w.re.is_finite() && w.im.is_finite()),
		"{label} (c64): non-finite eigenvalue"
	);
	let bound = RESIDUAL_FACTOR * f64::EPSILON * (n as f64);
	let residual = eigen_residual_f64(a, u, &s);
	assert!(
		residual <= bound,
		"{label} (c64, n={n}): residual {residual:.3e} > bound {bound:.3e}"
	);
	for j in 0..n {
		let norm = u.col(j).norm_l2();
		assert!(
			(norm - 1.0).abs() <= bound,
			"{label} (c64, n={n}): col {j} norm {norm} deviates from 1 by \
			 more than {bound:.3e}"
		);
	}
	if unitary_check {
		for (j, w) in s.iter().enumerate() {
			let r = w.re.hypot(w.im);
			assert!(
				(r - 1.0).abs() <= bound,
				"{label} (c64, n={n}): |w[{j}]| = {r} deviates from 1 by more \
				 than {bound:.3e}"
			);
		}
	}
}

fn check_eigen_c32(
	label: &str,
	a: MatRef<'_, c32>,
	par: Par<'_>,
	unitary_check: bool,
) {
	let n = a.nrows();
	let res = a.eigen(par);
	let evd = match res {
		Ok(e) => e,
		Err(EvdError::NoConvergence) => {
			panic!("{label} (c32): Mat::eigen returned NoConvergence");
		},
	};
	let u = evd.U();
	let s: Vec<c32> = evd.S().column_vector().iter().copied().collect();
	assert!(u.is_all_finite(), "{label} (c32): non-finite eigenvector");
	assert!(
		s.iter().all(|w| w.re.is_finite() && w.im.is_finite()),
		"{label} (c32): non-finite eigenvalue"
	);
	let bound = RESIDUAL_FACTOR * (f32::EPSILON as f64) * (n as f64);
	let residual = eigen_residual_f64(a, u, &s);
	assert!(
		residual <= bound,
		"{label} (c32, n={n}): residual {residual:.3e} > bound {bound:.3e}"
	);
	for j in 0..n {
		let norm = u.col(j).norm_l2() as f64;
		assert!(
			(norm - 1.0).abs() <= bound,
			"{label} (c32, n={n}): col {j} norm {norm} deviates from 1 by \
			 more than {bound:.3e}"
		);
	}
	if unitary_check {
		for (j, w) in s.iter().enumerate() {
			let r = (w.re as f64).hypot(w.im as f64);
			assert!(
				(r - 1.0).abs() <= bound,
				"{label} (c32, n={n}): |w[{j}]| = {r} deviates from 1 by more \
				 than {bound:.3e}"
			);
		}
	}
}

fn check_schur_and_evd_paths<T>(
	label: &str,
	a: MatRef<'_, Complex<T>>,
	mut par: Par<'_>,
) where
	T: RealField + Copy + Into<f64>,
{
	let n = a.nrows();
	let eps_f64: f64 = eps::<T>().into();
	let bound = RESIDUAL_FACTOR * eps_f64 * (n as f64);

	// 1. Complex Schur path with both default blocking_threshold and forced
	//    multishift_qr (threshold=15)
	for &(mode, blocking_threshold) in
		&[("default", 75usize), ("multishift", 15usize)]
	{
		let mut schur_params: SchurParams = auto!(Complex<T>);
		schur_params.blocking_threshold = blocking_threshold;
		let params = colmat::Spec::new(SchurDecompParams {
			schur: schur_params,
			..auto!(Complex<T>)
		});

		let mut t = a.cloned();
		let mut q = Mat::<Complex<T>>::zeros(n, n);
		let mut w = Col::<Complex<T>>::zeros(n);
		let req = schur_scratch::<Complex<T>>(n, true, par.shape(), params);
		let mut mem = MemBuffer::new(req);
		schur_cplx(
			t.as_mut(),
			Some(q.as_mut()),
			w.as_mut(),
			par.reborrow(),
			MemStack::new(&mut mem),
			params,
		)
		.unwrap_or_else(|e| panic!("{label} schur_cplx ({mode}): {e:?}"));

		for j in 0..n {
			for i in j + 1..n {
				assert_eq!(
					t[(i, j)],
					Complex::new(zero::<T>(), zero::<T>()),
					"{label} schur_cplx ({mode}): nonzero below diagonal at \
					 ({i},{j})"
				);
			}
		}

		let a64 = Mat::<c64>::from_fn(n, n, |i, j| {
			c64::new(a[(i, j)].re.into(), a[(i, j)].im.into())
		});
		let q64 = Mat::<c64>::from_fn(n, n, |i, j| {
			c64::new(q[(i, j)].re.into(), q[(i, j)].im.into())
		});
		let t64 = Mat::<c64>::from_fn(n, n, |i, j| {
			c64::new(t[(i, j)].re.into(), t[(i, j)].im.into())
		});
		let recon = &q64 * &t64 * q64.adjoint();
		let recon_err =
			(&a64 - &recon).norm_l2() / a64.norm_l2().max(f64::MIN_POSITIVE);
		assert!(
			recon_err <= bound,
			"{label} schur_cplx ({mode}, n={n}): recon err {recon_err:.3e} > \
			 {bound:.3e}"
		);
		let q_orth =
			(q64.adjoint() * &q64 - Mat::<c64>::identity(n, n)).norm_l2();
		assert!(
			q_orth <= bound,
			"{label} schur_cplx ({mode}, n={n}): Q orthogonality err \
			 {q_orth:.3e} > {bound:.3e}"
		);
		for j in 0..n {
			let wj = c64::new(w[j].re.into(), w[j].im.into());
			let dw = (wj.re - t64[(j, j)].re).hypot(wj.im - t64[(j, j)].im);
			assert!(
				dw <= bound,
				"{label} schur_cplx ({mode}, n={n}): |w[{j}] - T[{j},{j}]| = \
				 {dw:.3e} > {bound:.3e}"
			);
		}
	}

	// 2. Direct `evd_cplx` (both left & right eigenvectors) with
	//    BalanceJob::None and forced multishift_qr
	for &(mode, balance, blocking_threshold) in &[
		("nobal_default", BalanceJob::None, 75usize),
		("both_multishift", BalanceJob::Both, 15usize),
		("nobal_multishift", BalanceJob::None, 15usize),
	] {
		let mut schur_params: SchurParams = auto!(Complex<T>);
		schur_params.blocking_threshold = blocking_threshold;
		let params = colmat::Spec::new(EvdParams {
			balance,
			schur: schur_params,
			..auto!(Complex<T>)
		});
		let mut s = Diag::<Complex<T>>::zeros(n);
		let mut ul = Mat::<Complex<T>>::zeros(n, n);
		let mut ur = Mat::<Complex<T>>::zeros(n, n);
		let req = evd_scratch::<Complex<T>>(
			n,
			ComputeEigenvectors::Yes,
			ComputeEigenvectors::Yes,
			par.shape(),
			params,
		);
		let mut mem = MemBuffer::new(req);
		evd_cplx(
			a,
			s.as_mut(),
			Some(ul.as_mut()),
			Some(ur.as_mut()),
			par.reborrow(),
			MemStack::new(&mut mem),
			params,
		)
		.unwrap_or_else(|e| panic!("{label} evd_cplx ({mode}): {e:?}"));
		let w: Vec<Complex<T>> = s.column_vector().iter().copied().collect();
		let residual_r = eigen_residual_f64(a, ur.as_ref(), &w);
		assert!(
			residual_r <= bound,
			"{label} evd_cplx right ({mode}, n={n}): residual \
			 {residual_r:.3e} > {bound:.3e}"
		);
		// Left eigenvector check: A^H U_L = U_L diag(conj(w))
		let a_adj = Mat::from_fn(n, n, |i, j| a[(j, i)].conj());
		let w_conj: Vec<Complex<T>> = w.iter().map(|z| z.conj()).collect();
		let residual_l =
			eigen_residual_f64(a_adj.as_ref(), ul.as_ref(), &w_conj);
		assert!(
			residual_l <= bound,
			"{label} evd_cplx left ({mode}, n={n}): residual {residual_l:.3e} \
			 > {bound:.3e}"
		);
		for j in 0..n {
			let norm_r: f64 = ur.col(j).norm_l2().into();
			assert!(
				(norm_r - 1.0).abs() <= bound,
				"{label} evd_cplx right ({mode}, n={n}): col {j} norm \
				 {norm_r} deviates from 1 by more than {bound:.3e}"
			);
			let norm_l: f64 = ul.col(j).norm_l2().into();
			assert!(
				(norm_l - 1.0).abs() <= bound,
				"{label} evd_cplx left ({mode}, n={n}): col {j} norm {norm_l} \
				 deviates from 1 by more than {bound:.3e}"
			);
		}
	}
}

#[test]
fn eigen_and_schur_degenerate_unitaries_seq() {
	let cases = build_all_cases();
	for (label, a64) in &cases {
		let n = a64.nrows();
		let u_err =
			(a64.adjoint() * a64 - Mat::<c64>::identity(n, n)).norm_l2();
		assert!(
			u_err < 1e-12,
			"test matrix {label} is not unitary: ||U^H U - I||_F = {u_err:.3e}"
		);

		check_eigen_c64(label, a64.as_ref(), Par::Seq, true);
		check_schur_and_evd_paths(label, a64.as_ref(), Par::Seq);

		let a32 = c64_to_c32(a64.as_ref());
		check_eigen_c32(label, a32.as_ref(), Par::Seq, true);
		check_schur_and_evd_paths(label, a32.as_ref(), Par::Seq);
	}
}

#[test]
fn qiskit_15610_real_orthogonal_eigen() {
	let base = qiskit_15610_base_mat();
	let cop = controlled_block(base.as_ref(), true);
	let mut rng = Rng64::new(0x1561_0F64);
	for (label, m64_c) in [
		("qiskit_base_real_16", &base),
		("qiskit_ctrl_real_32", &cop),
	] {
		let n = m64_c.nrows();
		let a_f64 = Mat::<f64>::from_fn(n, n, |i, j| m64_c[(i, j)].re);
		// Also conjugate by a real Haar-orthogonal matrix so balancing cannot
		// isolate fixed points
		let g = Mat::<f64>::from_fn(n, n, |_, _| rng.next_normal());
		let q = g.qr(Par::Seq).compute_Q(Par::Seq);
		let a_orth = &q * &a_f64 * q.transpose();

		for (tag, mat) in
			[(label, &a_f64), (&format!("{label}_orth_conj"), &a_orth)]
		{
			let evd64 = mat.eigen(Par::Seq).unwrap();
			let m_c64 =
				Mat::<c64>::from_fn(n, n, |i, j| c64::new(mat[(i, j)], 0.0));
			let w64: Vec<c64> =
				evd64.S().column_vector().iter().copied().collect();
			let res64 = eigen_residual_f64(m_c64.as_ref(), evd64.U(), &w64);
			let bound64 = RESIDUAL_FACTOR * f64::EPSILON * (n as f64);
			assert!(
				res64 <= bound64,
				"{tag} (f64, n={n}): residual {res64:.3e} > bound \
				 {bound64:.3e}"
			);

			let mat32 = Mat::<f32>::from_fn(n, n, |i, j| mat[(i, j)] as f32);
			let evd32 = mat32.eigen(Par::Seq).unwrap();
			let m_c32 =
				Mat::<c32>::from_fn(n, n, |i, j| c32::new(mat32[(i, j)], 0.0));
			let w32: Vec<c32> =
				evd32.S().column_vector().iter().copied().collect();
			let res32 = eigen_residual_f64(m_c32.as_ref(), evd32.U(), &w32);
			let bound32 = RESIDUAL_FACTOR * (f32::EPSILON as f64) * (n as f64);
			assert!(
				res32 <= bound32,
				"{tag} (f32, n={n}): residual {res32:.3e} > bound \
				 {bound32:.3e}"
			);
		}
	}
}

#[test]
fn eigen_views_and_near_unitary_perturbations() {
	let base = qiskit_15610_base_mat();
	let mut rng = Rng64::new(0x0BEE_F402);
	let q16 = haar_unitary_f64(16, &mut rng);
	let dense = &q16 * &base * q16.adjoint();

	// Transpose, conjugate, adjoint views on Mat::eigen
	for (label, a) in [("qiskit_base", &base), ("qiskit_dense", &dense)] {
		let evd_t = a.transpose().eigen(Par::Seq).unwrap();
		let at = Mat::from_fn(16, 16, |i, j| a[(j, i)]);
		let w: Vec<c64> = evd_t.S().column_vector().iter().copied().collect();
		let res = eigen_residual_f64(at.as_ref(), evd_t.U(), &w);
		assert!(
			res <= RESIDUAL_FACTOR * f64::EPSILON * 16.0,
			"{label}.transpose(): res={res:.3e}"
		);

		let evd_c = a.conjugate().eigen(Par::Seq).unwrap();
		let ac = Mat::from_fn(16, 16, |i, j| a[(i, j)].conj());
		let w: Vec<c64> = evd_c.S().column_vector().iter().copied().collect();
		let res = eigen_residual_f64(ac.as_ref(), evd_c.U(), &w);
		assert!(
			res <= RESIDUAL_FACTOR * f64::EPSILON * 16.0,
			"{label}.conjugate(): res={res:.3e}"
		);

		let evd_h = a.adjoint().eigen(Par::Seq).unwrap();
		let ah = Mat::from_fn(16, 16, |i, j| a[(j, i)].conj());
		let w: Vec<c64> = evd_h.S().column_vector().iter().copied().collect();
		let res = eigen_residual_f64(ah.as_ref(), evd_h.U(), &w);
		assert!(
			res <= RESIDUAL_FACTOR * f64::EPSILON * 16.0,
			"{label}.adjoint(): res={res:.3e}"
		);
	}

	// Slightly non-unitary perturbations U + delta * E (as in iterative QSD)
	for &delta in &[1e-12_f64, 1e-10, 1e-8] {
		let e = Mat::<c64>::from_fn(16, 16, |_, _| {
			c64::new(rng.next_normal() * delta, rng.next_normal() * delta)
		});
		let noisy = &dense + &e;
		check_eigen_c64(
			&format!("qiskit_noisy_{delta:.0e}"),
			noisy.as_ref(),
			Par::Seq,
			false,
		);
		let noisy32 = c64_to_c32(noisy.as_ref());
		check_eigen_c32(
			&format!("qiskit_noisy_{delta:.0e}"),
			noisy32.as_ref(),
			Par::Seq,
			false,
		);
	}
}

#[test]
fn eigen_degenerate_unitaries_multiseed_sweep() {
	let mut rng = Rng64::new(0x0402_5EED);

	for &n in &[4usize, 8, 16] {
		for trial in 0..25u64 {
			// Build a random degenerate/clustered spectrum with multiplicities
			// and near-clusters
			let mut phases = Vec::with_capacity(n);
			let mode = trial % 5;
			for k in 0..n {
				let phase = match mode {
					// Exact +1 / -1 random split
					0 => {
						if rng.next_u64() & 1 == 0 {
							c64::ONE
						} else {
							-c64::ONE
						}
					},
					// Cluster within 1e-12 around +1 and -1
					1 => {
						let sign = if k < n / 2 { 1.0 } else { -1.0 };
						let d = 1e-12 * rng.next_normal();
						c64::new(sign * d.cos(), sign * d.sin())
					},
					// Cluster within 1e-10 around +1
					2 => exp_i(1e-10 * rng.next_normal()),
					// Cluster within 1e-8 around -1
					3 => -exp_i(1e-8 * rng.next_normal()),
					// Mixed exact multiplicity + nearby cluster around
					// e^{i*theta}
					_ => {
						let base = if k < n / 2 {
							0.0
						} else {
							core::f64::consts::PI
						};
						let jitter =
							if k % 3 == 0 { 0.0 } else { 1e-11 * (k as f64) };
						exp_i(base + jitter)
					},
				};
				phases.push(phase);
			}
			let u64 =
				unitary_from_phases(&phases, 0xA000 + n as u64 * 100 + trial);
			let label = format!("sweep_n{n}_trial{trial}_mode{mode}");
			check_eigen_c64(&label, u64.as_ref(), Par::Seq, true);
			let u32 = c64_to_c32(u64.as_ref());
			check_eigen_c32(&label, u32.as_ref(), Par::Seq, true);
		}
	}
}

#[cfg(feature = "threadteam")]
#[test]
fn eigen_and_schur_degenerate_unitaries_team() {
	let cases = build_all_cases();
	for width in [2usize, 4] {
		colmat::team::with_team(width, |mut par| {
			for (label, a64) in &cases {
				check_eigen_c64(label, a64.as_ref(), par.reborrow(), true);
				check_schur_and_evd_paths(label, a64.as_ref(), par.reborrow());

				let a32 = c64_to_c32(a64.as_ref());
				check_eigen_c32(label, a32.as_ref(), par.reborrow(), true);
				check_schur_and_evd_paths(label, a32.as_ref(), par.reborrow());
			}
		});
	}
}

#[cfg(any(openblas, mkl, blis))]
mod lapack_crosscheck {
	use super::*;

	#[cfg(blis)]
	#[allow(unused_extern_crates)]
	extern crate blis_src;
	#[cfg(mkl)]
	#[allow(unused_extern_crates)]
	extern crate intel_mkl_src;
	#[cfg(blis)]
	#[allow(unused_extern_crates)]
	extern crate lapack_src;
	#[allow(unused_extern_crates)]
	extern crate lapack_sys;
	#[cfg(openblas)]
	#[allow(unused_extern_crates)]
	extern crate openblas_src;

	fn lapack_zgeev(a: MatRef<'_, c64>) -> (Vec<c64>, Mat<c64>) {
		let n = a.nrows();
		let n_i32 = n as i32;
		let mut a_col = vec![c64::ZERO; n * n];
		for j in 0..n {
			for i in 0..n {
				a_col[i + j * n] = a[(i, j)];
			}
		}
		let mut w = vec![c64::ZERO; n];
		let mut vl = vec![c64::ZERO; 1];
		let mut vr = vec![c64::ZERO; n * n];
		let mut rwork = vec![0.0f64; 2 * n];
		let mut work_query = [c64::ZERO; 1];
		let mut info: i32 = 0;
		let jobvl = b'N' as core::ffi::c_char;
		let jobvr = b'V' as core::ffi::c_char;
		let ldvl = 1i32;
		let lwork_query = -1i32;

		unsafe {
			lapack_sys::zgeev_(
				&jobvl,
				&jobvr,
				&n_i32,
				a_col.as_mut_ptr() as _,
				&n_i32,
				w.as_mut_ptr() as _,
				vl.as_mut_ptr() as _,
				&ldvl,
				vr.as_mut_ptr() as _,
				&n_i32,
				work_query.as_mut_ptr() as _,
				&lwork_query,
				rwork.as_mut_ptr(),
				&mut info,
			);
		}
		assert_eq!(info, 0, "zgeev workspace query failed: info={info}");
		let lwork = (work_query[0].re.ceil() as i32).max(1);
		let mut work = vec![c64::ZERO; lwork as usize];
		unsafe {
			lapack_sys::zgeev_(
				&jobvl,
				&jobvr,
				&n_i32,
				a_col.as_mut_ptr() as _,
				&n_i32,
				w.as_mut_ptr() as _,
				vl.as_mut_ptr() as _,
				&ldvl,
				vr.as_mut_ptr() as _,
				&n_i32,
				work.as_mut_ptr() as _,
				&lwork,
				rwork.as_mut_ptr(),
				&mut info,
			);
		}
		assert_eq!(info, 0, "zgeev failed: info={info}");
		let v = Mat::from_fn(n, n, |i, j| vr[i + j * n]);
		(w, v)
	}

	fn lapack_cgeev(a: MatRef<'_, c32>) -> (Vec<c32>, Mat<c32>) {
		let n = a.nrows();
		let n_i32 = n as i32;
		let mut a_col = vec![c32::ZERO; n * n];
		for j in 0..n {
			for i in 0..n {
				a_col[i + j * n] = a[(i, j)];
			}
		}
		let mut w = vec![c32::ZERO; n];
		let mut vl = vec![c32::ZERO; 1];
		let mut vr = vec![c32::ZERO; n * n];
		let mut rwork = vec![0.0f32; 2 * n];
		let mut work_query = [c32::ZERO; 1];
		let mut info: i32 = 0;
		let jobvl = b'N' as core::ffi::c_char;
		let jobvr = b'V' as core::ffi::c_char;
		let ldvl = 1i32;
		let lwork_query = -1i32;

		unsafe {
			lapack_sys::cgeev_(
				&jobvl,
				&jobvr,
				&n_i32,
				a_col.as_mut_ptr() as _,
				&n_i32,
				w.as_mut_ptr() as _,
				vl.as_mut_ptr() as _,
				&ldvl,
				vr.as_mut_ptr() as _,
				&n_i32,
				work_query.as_mut_ptr() as _,
				&lwork_query,
				rwork.as_mut_ptr(),
				&mut info,
			);
		}
		assert_eq!(info, 0, "cgeev workspace query failed: info={info}");
		let lwork = (work_query[0].re.ceil() as i32).max(1);
		let mut work = vec![c32::ZERO; lwork as usize];
		unsafe {
			lapack_sys::cgeev_(
				&jobvl,
				&jobvr,
				&n_i32,
				a_col.as_mut_ptr() as _,
				&n_i32,
				w.as_mut_ptr() as _,
				vl.as_mut_ptr() as _,
				&ldvl,
				vr.as_mut_ptr() as _,
				&n_i32,
				work.as_mut_ptr() as _,
				&lwork,
				rwork.as_mut_ptr(),
				&mut info,
			);
		}
		assert_eq!(info, 0, "cgeev failed: info={info}");
		let v = Mat::from_fn(n, n, |i, j| vr[i + j * n]);
		(w, v)
	}

	/// Greedy bipartite eigenvalue spectrum distance (exact enough for
	/// well-conditioned unitary spectra).
	fn spectrum_match_distance(a: &[c64], b: &[c64]) -> f64 {
		assert_eq!(a.len(), b.len());
		let mut used = vec![false; b.len()];
		let mut max_dist = 0.0f64;
		for &x in a {
			let mut best_idx = 0;
			let mut best_d = f64::INFINITY;
			for (j, &y) in b.iter().enumerate() {
				if used[j] {
					continue;
				}
				let d = (x.re - y.re).hypot(x.im - y.im);
				if d < best_d {
					best_d = d;
					best_idx = j;
				}
			}
			used[best_idx] = true;
			max_dist = max_dist.max(best_d);
		}
		max_dist
	}

	#[test]
	fn eigen_matches_lapack_zgeev_and_cgeev() {
		let cases = build_all_cases();
		for (label, a64) in &cases {
			let n = a64.nrows();
			let evd64 = a64.eigen(Par::Seq).unwrap();
			let w_colmat: Vec<c64> =
				evd64.S().column_vector().iter().copied().collect();
			let res_colmat =
				eigen_residual_f64(a64.as_ref(), evd64.U(), &w_colmat);

			let (w_la, v_la) = lapack_zgeev(a64.as_ref());
			let res_la = eigen_residual_f64(a64.as_ref(), v_la.as_ref(), &w_la);

			let bound64 = RESIDUAL_FACTOR * f64::EPSILON * (n as f64);
			assert!(
				res_colmat <= bound64 && res_la <= bound64,
				"{label} (zgeev, n={n}): colmat={res_colmat:.3e}, \
				 lapack={res_la:.3e}, bound={bound64:.3e}"
			);
			let spec_dist = spectrum_match_distance(&w_colmat, &w_la);
			assert!(
				spec_dist <= 4.0 * bound64,
				"{label} (zgeev, n={n}): spectrum distance {spec_dist:.3e} > \
				 {:.3e}",
				4.0 * bound64
			);

			// c32 vs cgeev
			let a32 = c64_to_c32(a64.as_ref());
			let evd32 = a32.eigen(Par::Seq).unwrap();
			let w32_colmat: Vec<c32> =
				evd32.S().column_vector().iter().copied().collect();
			let res32_colmat =
				eigen_residual_f64(a32.as_ref(), evd32.U(), &w32_colmat);
			let (w32_la, v32_la) = lapack_cgeev(a32.as_ref());
			let res32_la =
				eigen_residual_f64(a32.as_ref(), v32_la.as_ref(), &w32_la);

			let bound32 = RESIDUAL_FACTOR * (f32::EPSILON as f64) * (n as f64);
			assert!(
				res32_colmat <= bound32 && res32_la <= bound32,
				"{label} (cgeev, n={n}): colmat={res32_colmat:.3e}, \
				 lapack={res32_la:.3e}, bound={bound32:.3e}"
			);
			let w32_colmat_64: Vec<c64> = w32_colmat
				.iter()
				.map(|z| c64::new(z.re as f64, z.im as f64))
				.collect();
			let w32_la_64: Vec<c64> = w32_la
				.iter()
				.map(|z| c64::new(z.re as f64, z.im as f64))
				.collect();
			let spec_dist32 =
				spectrum_match_distance(&w32_colmat_64, &w32_la_64);
			assert!(
				spec_dist32 <= 4.0 * bound32,
				"{label} (cgeev, n={n}): spectrum distance {spec_dist32:.3e} \
				 > {:.3e}",
				4.0 * bound32
			);
		}
	}
}

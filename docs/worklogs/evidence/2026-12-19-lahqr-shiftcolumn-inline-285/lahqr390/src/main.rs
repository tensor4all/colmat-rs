//! tensor4all/colmat-rs#390 probe: the #285 setup (xorshift64 entries, Hessenberg first,
//! `Par::Seq`, one pinned core) timing `hessenberg_schur_real` with `Some(q)` and `None`
//! against OpenBLAS `dhseqr` (JOB='S', COMPZ='V' / 'N'), plus a bitwise dump mode.
//!
//! usage: lahqr390 time <reps> <n>...      median per-call µs, colmat and OpenBLAS
//!        lahqr390 dump                    one line per case: n, kind, profile, FNV hash of all outputs
//!        lahqr390 resid <n>...            ||H - Q T Q^T||_max and ||Q^T Q - I||_max
use colmat::linalg::evd::hessenberg::{hessenberg_in_place, hessenberg_in_place_scratch};
use colmat::linalg::evd::{hessenberg_schur_real, hessenberg_schur_scratch};

use colmat::{Col, Mat, Par};
use colmat::dyn_stack::{MemBuffer, MemStack};
use std::time::Instant;

#[link(name = "openblas")]
extern "C" {
	fn dhseqr_(
		job: *const u8,
		compz: *const u8,
		n: *const i32,
		ilo: *const i32,
		ihi: *const i32,
		h: *mut f64,
		ldh: *const i32,
		wr: *mut f64,
		wi: *mut f64,
		z: *mut f64,
		ldz: *const i32,
		work: *mut f64,
		lwork: *const i32,
		info: *mut i32,
		l1: usize,
		l2: usize,
	);
	fn openblas_set_num_threads(n: i32);
}

struct Xorshift(u64);
impl Xorshift {
	fn next(&mut self) -> f64 {
		let mut x = self.0;
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		self.0 = x;
		((x >> 11) as f64) * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0
	}
}

/// kind 0: plain xorshift; 1: graded by 2^(-8..8) diagonal similarity; 2: graded hard
/// (2^(-40..40)); 3: xorshift with every third subdiagonal scaled by 1e-9 (exercises the
/// istart2 probe hits and deflation).
fn hessenberg(n: usize, seed: u64, kind: u32) -> Mat<f64> {
	let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15 ^ (seed.wrapping_mul(0x1000_0000_01B3) + n as u64));
	let mut a = Mat::<f64>::from_fn(n, n, |_, _| rng.next());
	if kind == 1 || kind == 2 {
		let span = if kind == 1 { 8.0 } else { 40.0 };
		for j in 0..n {
			for i in 0..n {
				let e = |k: usize| -span + 2.0 * span * k as f64 / (n.max(2) - 1) as f64;
				a[(i, j)] *= (e(i) - e(j)).exp2();
			}
		}
	}
	let bs = 1;
	let mut hh = Mat::<f64>::zeros(bs, n.saturating_sub(1));
	hessenberg_in_place(
		a.as_mut(),
		hh.as_mut(),
		Par::Seq,
		MemStack::new(&mut MemBuffer::new(hessenberg_in_place_scratch::<f64>(
			n,
			bs,
			colmat::ParShape::Seq,
			Default::default(),
		))),
		Default::default(),
	);
	let mut h = Mat::<f64>::from_fn(n, n, |i, j| if i > j + 1 { 0.0 } else { a[(i, j)] });
	if kind == 3 {
		for i in (1..n).step_by(3) {
			h[(i, i - 1)] *= 1e-9;
		}
	}
	h
}

struct Colmat {
	t: Mat<f64>,
	q: Mat<f64>,
	wr: Col<f64>,
	wi: Col<f64>,
	mem: MemBuffer,
}
impl Colmat {
	fn new(n: usize) -> Self {
		Self {
			t: Mat::zeros(n, n),
			q: Mat::zeros(n, n),
			wr: Col::zeros(n),
			wi: Col::zeros(n),
			mem: MemBuffer::new(hessenberg_schur_scratch::<f64>(n, true, colmat::ParShape::Seq, Default::default())),
		}
	}
	fn run(&mut self, h: &Mat<f64>, want_q: bool) {
		let n = h.nrows();
		self.t.copy_from(h);
		let q = if want_q {
			self.q.fill(0.0);
			for k in 0..n {
				self.q[(k, k)] = 1.0;
			}
			Some(self.q.as_mut())
		} else {
			None
		};
		hessenberg_schur_real(
			self.t.as_mut(),
			q,
			self.wr.as_mut(),
			self.wi.as_mut(),
			Par::Seq,
			MemStack::new(&mut self.mem),
			Default::default(),
		)
		.unwrap();
	}
}

struct Lapack {
	t: Vec<f64>,
	z: Vec<f64>,
	wr: Vec<f64>,
	wi: Vec<f64>,
	work: Vec<f64>,
}
impl Lapack {
	fn new(n: usize) -> Self {
		let mut s = Self { t: vec![0.0; n * n], z: vec![0.0; n * n], wr: vec![0.0; n], wi: vec![0.0; n], work: vec![0.0; 1] };
		let ni = n as i32;
		let (one, m1) = (1i32, -1i32);
		let mut info = 0;
		let mut q = 0.0;
		unsafe {
			dhseqr_(
				b"S".as_ptr(), b"V".as_ptr(), &ni, &one, &ni, s.t.as_mut_ptr(), &ni, s.wr.as_mut_ptr(),
				s.wi.as_mut_ptr(), s.z.as_mut_ptr(), &ni, &mut q, &m1, &mut info, 1, 1,
			)
		};
		s.work = vec![0.0; (q as usize).max(n)];
		s
	}
	fn run(&mut self, h: &Mat<f64>, want_q: bool) {
		let n = h.nrows();
		for j in 0..n {
			for i in 0..n {
				self.t[i + j * n] = h[(i, j)];
			}
		}
		if want_q {
			self.z.fill(0.0);
			for k in 0..n {
				self.z[k + k * n] = 1.0;
			}
		}
		let ni = n as i32;
		let one = 1i32;
		let lw = self.work.len() as i32;
		let mut info = 0;
		let compz = if want_q { b"V" } else { b"N" };
		unsafe {
			dhseqr_(
				b"S".as_ptr(), compz.as_ptr(), &ni, &one, &ni, self.t.as_mut_ptr(), &ni, self.wr.as_mut_ptr(),
				self.wi.as_mut_ptr(), self.z.as_mut_ptr(), &ni, self.work.as_mut_ptr(), &lw, &mut info, 1, 1,
			)
		};
		assert_eq!(info, 0);
	}
}

fn median_us(mut f: impl FnMut(), reps: usize) -> f64 {
	// warm for 250 ms, then `reps` samples of a batch lasting >= ~2 ms each
	let t0 = Instant::now();
	let mut calls = 0usize;
	while t0.elapsed().as_secs_f64() < 0.25 {
		f();
		calls += 1;
	}
	let per = 0.25 / calls as f64;
	let batch = ((2e-3 / per).ceil() as usize).max(1);
	let mut s: Vec<f64> = (0..reps)
		.map(|_| {
			let t = Instant::now();
			for _ in 0..batch {
				f();
			}
			t.elapsed().as_secs_f64() * 1e6 / batch as f64
		})
		.collect();
	s.sort_by(f64::total_cmp);
	s[reps / 2]
}

fn fnv(h: &mut u64, x: f64) {
	for b in x.to_bits().to_le_bytes() {
		*h ^= b as u64;
		*h = h.wrapping_mul(0x100_0000_01b3);
	}
}

fn main() {
	let args: Vec<String> = std::env::args().collect();
	unsafe { openblas_set_num_threads(1) };
	match args[1].as_str() {
		"time" => {
			let reps: usize = args[2].parse().unwrap();
			for n in args[3..].iter().map(|s| s.parse::<usize>().unwrap()) {
				let h = hessenberg(n, 285, 0);
				let mut c = Colmat::new(n);
				let mut l = Lapack::new(n);
				for want_q in [true, false] {
					let tc = median_us(|| c.run(&h, want_q), reps);
					let tl = median_us(|| l.run(&h, want_q), reps);
					println!(
						"n={n} profile={} colmat_us={tc:.2} openblas_us={tl:.2} ratio={:.3}",
						if want_q { "Some(q)" } else { "None" },
						tc / tl
					);
				}
			}
		},
		"resid" => {
			for n in args[2..].iter().map(|s| s.parse::<usize>().unwrap()) {
				let h = hessenberg(n, 285, 0);
				let mut c = Colmat::new(n);
				c.run(&h, true);
				let r = &h - &c.q * &c.t * c.q.transpose();
				let o = c.q.transpose() * &c.q - Mat::<f64>::identity(n, n);
				let mx = |m: &Mat<f64>| {
					let mut x = 0.0f64;
					for j in 0..n {
						for i in 0..n {
							x = x.max(m[(i, j)].abs());
						}
					}
					x
				};
				println!("n={n} resid_max={:.3e} orth_max={:.3e} h_max={:.3e}", mx(&r), mx(&o), mx(&h));
			}
		},
		"dump" => {
			let mut sizes: Vec<usize> = (2..=80).collect();
			sizes.extend([96, 100, 128, 150, 200]);
			for &n in &sizes {
				for kind in 0..4 {
					for seed in 0..4u64 {
						let h = hessenberg(n, seed, kind);
						let mut c = Colmat::new(n);
						for want_q in [true, false] {
							c.run(&h, want_q);
							let mut hash = 0xcbf2_9ce4_8422_2325u64;
							for j in 0..n {
								for i in 0..n {
									fnv(&mut hash, c.t[(i, j)]);
									if want_q {
										fnv(&mut hash, c.q[(i, j)]);
									}
								}
								fnv(&mut hash, c.wr[j]);
								fnv(&mut hash, c.wi[j]);
							}
							println!("{n} {kind} {seed} {} {hash:016x}", want_q as u8);
						}
					}
				}
			}
		},
		_ => panic!("mode"),
	}
}

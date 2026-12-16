//! Same-host AVX2 against AVX-512 for the packed x86_64 f64 GEMM
//! (tensor4all/colmat-rs#253 E5, #208). Needs the `bench-internals` feature.
//!
//! ```sh
//! cargo build --release -p colmat --features bench-internals --example x86_gemm_isa_probe
//! taskset -c 0   target/release/examples/x86_gemm_isa_probe 1 [--reps 15] [--warmup 3]
//!     [--n 64,128,256,511,512,513,1023,1024,1025]
//! taskset -c 0-7 target/release/examples/x86_gemm_isa_probe 8
//! ```
//!
//! Two arms on the same binary, inputs and process: `detected` is `matmul` as
//! shipped (AVX-512 kernels where `avx512f` is detected), `avx2` forces the
//! AVX2 kernels and their blocking through `set_x86_gemm_force_avx2`. On an
//! AVX-512 host (Zen 5) the pair separates a weakness of the AVX2 kernel or its
//! blocking from the instruction set, which is what #208 asks of a Haswell box;
//! on an AVX2-only host the two arms are the same code (a null check).
//!
//! Every cell first asserts the arm's dispatch from the counters (`detected`
//! runs only AVX-512 products on an AVX-512 host, `avx2` only AVX2 products)
//! and that both arms give the classical product of the integer-valued inputs
//! exactly. Timed: `C = A B`, f64, column-major, NN, square `n` (the defaults
//! include the power-of-two leading dimensions 512 and 1024 and their
//! neighbours, E1's aliasing question), arms interleaved with rotating order
//! inside each repetition. Rows: median and interquartile range in ms, GFLOP/s
//! (`2 n^3`), and the median ratio `avx2 / detected`.

#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
mod imp {
	use colmat::bench_internals::{
		set_x86_gemm_force_avx2, x86_gemm_dispatch_counts,
	};
	use colmat::{Accum, Mat, Par};
	use std::time::Instant;

	fn quartiles(mut v: Vec<f64>) -> (f64, f64, f64) {
		v.sort_by(f64::total_cmp);
		let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
		(at(0.5), at(0.25), at(0.75))
	}

	fn gemm(c: &mut Mat<f64>, a: &Mat<f64>, b: &Mat<f64>, par: Par) -> f64 {
		let t = Instant::now();
		colmat::linalg::matmul::matmul(
			c.as_mut(),
			Accum::Replace,
			a.as_ref(),
			b.as_ref(),
			1.0,
			par,
		);
		t.elapsed().as_secs_f64() * 1e3
	}

	pub fn main() {
		let args: Vec<String> = std::env::args().collect();
		let threads: usize =
			args.get(1).map_or(1, |s| s.parse().expect("threads"));
		let (mut reps, mut warmup) = (15usize, 3usize);
		let mut sizes =
			vec![64usize, 128, 256, 511, 512, 513, 1023, 1024, 1025];
		let mut i = 2;
		while i + 1 < args.len() {
			let v = &args[i + 1];
			match args[i].as_str() {
				"--reps" => reps = v.parse().expect("reps"),
				"--warmup" => warmup = v.parse().expect("warmup"),
				"--n" => {
					sizes =
						v.split(',').map(|x| x.parse().expect("n")).collect()
				},
				other => panic!("unknown option {other}"),
			}
			i += 2;
		}
		let avx512 = is_x86_feature_detected!("avx512f");
		assert!(
			set_x86_gemm_force_avx2(true),
			"this CPU has no AVX2 + FMA kernels"
		);
		assert!(set_x86_gemm_force_avx2(false));
		println!("host avx512f={avx512} threads={threads}");
		let arms = [("detected", false), ("avx2", true)];
		colmat::team::with_team(threads, |mut par| {
			for &n in &sizes {
				// small integers: every product is exact, so both arms must match it bitwise
				let a = Mat::<f64>::from_fn(n, n, |i, j| {
					((i * 3 + j * 5) % 7) as f64 - 3.0
				});
				let b = Mat::<f64>::from_fn(n, n, |i, j| {
					((i * 11 + j) % 5) as f64 - 2.0
				});
				let mut c = Mat::<f64>::zeros(n, n);
				let mut first: Option<Mat<f64>> = None;
				for (name, force) in arms {
					assert!(set_x86_gemm_force_avx2(force));
					let (x0, y0) = x86_gemm_dispatch_counts();
					gemm(&mut c, &a, &b, par.reborrow());
					let (x1, y1) = x86_gemm_dispatch_counts();
					let (x, y) = (x1 - x0, y1 - y0);
					let ok = if force || !avx512 {
						x == 0 && y > 0
					} else {
						x > 0 && y == 0
					};
					assert!(
						ok,
						"arm {name} n={n}: avx512 {x}, avx2 {y} dispatches"
					);
					match &first {
						None => {
							// spot-check the classical product on a few columns
							for j in [0, n / 2, n - 1] {
								for i in 0..n {
									let e: f64 = (0..n)
										.map(|p| a[(i, p)] * b[(p, j)])
										.sum();
									assert!(
										c[(i, j)] == e,
										"arm {name} n={n} ({i}, {j})"
									);
								}
							}
							first = Some(c.clone());
						},
						Some(f) => assert!(&c == f, "arms differ at n={n}"),
					}
				}
				let mut t = vec![Vec::new(); arms.len()];
				for rep in 0..warmup + reps {
					for s in 0..arms.len() {
						let arm = (rep + s) % arms.len();
						assert!(set_x86_gemm_force_avx2(arms[arm].1));
						let ms = gemm(&mut c, &a, &b, par.reborrow());
						if rep >= warmup {
							t[arm].push(ms);
						}
					}
				}
				assert!(set_x86_gemm_force_avx2(false));
				let base = quartiles(t[0].clone()).0;
				for (arm, samples) in t.into_iter().enumerate() {
					let (med, q1, q3) = quartiles(samples);
					println!(
						"gemm threads={threads} n={n} arm={} median_ms={med:.4} iqr_ms=[{q1:.4},{q3:.4}] gflops={:.2} ratio_to_detected={:.4}",
						arms[arm].0,
						2.0 * (n as f64).powi(3) / med * 1e-6,
						med / base
					);
				}
			}
		});
	}
}

#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
fn main() {
	imp::main()
}

#[cfg(not(all(target_arch = "x86_64", feature = "bench-internals")))]
fn main() {
	eprintln!(
		"x86_gemm_isa_probe needs x86_64 and the `bench-internals` feature"
	);
}

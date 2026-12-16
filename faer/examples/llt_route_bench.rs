//! LLT trailing-update route and block-size probe (tensor4all/colmat-rs#281,
//! #257). Needs the `bench-internals` feature; without it (or off x86_64) the
//! binary only says so.
//!
//! ```sh
//! cargo build --release -p colmat --features bench-internals --example llt_route_bench
//! B=target/release/examples/llt_route_bench
//! taskset -c 0   $B check 1
//! taskset -c 0-3 $B check 4
//! taskset -c 0   $B route 1 [--reps 15] [--warmup 3] [--n 512,1024,2048] [--bs 32,64]
//! taskset -c 0-3 $B route 4
//! taskset -c 0   $B blocks 1 [--reps 11] [--warmup 2] [--n 512,1024] [--bs 16,32,64,128]
//! ```
//!
//! # `route`: packed SYRK against the generic product (#281)
//!
//! Three arms on the same revision and the same `f64` SPD input `M M^T / n + I`:
//!
//! - `generic`: the trailing update forced onto the generic triangular product
//!   (`LltUpdateRoute::Generic`), the control;
//! - `packed`: forced onto the packed 8x6 lower SYRK of `t4a-private-gemm-x86`
//!   (`LltUpdateRoute::Packed`) even where the kernel's CPU gate refuses the
//!   CPU, as it does on AMD Zen 5;
//! - `production`: the library as shipped (`LltUpdateRoute::Production`).
//!
//! Before any timing, every cell asserts its route from the update counters:
//! `generic` runs no packed block, `packed` runs exactly the planned number of
//! row blocks at 1 thread (one per trailing step with at least 128 rows) and at
//! least that many on a team, and `production` runs packed blocks exactly when
//! the gate admits this CPU. It also checks that `production` is bitwise the
//! arm it should equal (`packed` where admitted, `generic` elsewhere), that the
//! factors of `packed` and `generic` agree to `1e-12` relative, the residual
//! `|A - L L^T|_F / |A|_F` of each, and that the strict upper triangle (a NaN
//! sentinel) is untouched.
//!
//! Each cell times two kinds, the arms interleaved with a rotating order inside
//! every repetition: `update` is the sum over the outer steps of the right-looking
//! recursion of `A11 -= A10 A10^T` (`k = bs`, leading dimension `n`, on the true
//! factor's panels, packing included, the copy that resets `A11` outside the
//! timer); `factor` is the whole `cholesky_in_place` (reset copy outside the
//! timer). Rows give the median and the interquartile range in ms, GFLOP/s from
//! the exact count (`n^3 / 3` for `factor`, `sum n2 (n2 + 1) bs` for `update`),
//! and the median ratio of each arm to `generic`.
//!
//! # `blocks`: LLT block size per dtype (#257)
//!
//! `cholesky_in_place` on `f64`, `c64`, `f32` and `c32` for each `--bs` (the
//! recursion threshold is `min(32, bs)`) and for `auto` (the pair
//! `LltParams::auto` picks on this host, printed), production route, on the
//! diagonally dominant Hermitian input of #257. Median and interquartile range
//! in ms per cell, the variants interleaved inside every repetition.
//!
//! A team of `T > 1` is built by `colmat::team::with_team(T)`, which pins one
//! participant per CPU of the process mask on Linux; run it under a `taskset`
//! of exactly `T` CPUs of one L3 domain.

#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
mod imp {
	use colmat::bench_internals::{
		LltUpdateRoute, llt_packed_admitted_by_production, llt_trailing_update,
		llt_update_counts, set_llt_update_route,
	};
	use colmat::dyn_stack::{MemBuffer, MemStack};
	use colmat::linalg::cholesky::llt::factor::{
		LltParams, cholesky_in_place, cholesky_in_place_scratch,
	};
	use colmat::traits::ComplexField;
	use colmat::{Auto, Mat, MatMut, MatRef, Par, Spec, c32, c64};
	use std::time::Instant;

	const SENTINEL: u64 = 0x7FF8_DEAD_BEEF_0004;
	/// the packed route's row floor and depth limit (`packed_syrk::MIN_ROWS`,
	/// `MAX_DEPTH`)
	const MIN_ROWS: usize = 128;
	const MAX_DEPTH: usize = 192;

	struct Opts {
		threads: usize,
		reps: usize,
		warmup: usize,
		n: Vec<usize>,
		bs: Vec<usize>,
	}

	fn parse(args: &[String], route: bool) -> Opts {
		let list = |s: &str| -> Vec<usize> {
			s.split(',').map(|x| x.parse().expect("a number")).collect()
		};
		let mut o = Opts {
			threads: args.get(2).map_or(1, |s| s.parse().expect("threads")),
			reps: if route { 15 } else { 11 },
			warmup: if route { 3 } else { 2 },
			n: if route {
				vec![512, 1024, 2048]
			} else {
				vec![512, 1024]
			},
			bs: if route {
				vec![32, 64]
			} else {
				vec![16, 32, 64, 128]
			},
		};
		let mut i = 3;
		while i + 1 < args.len() {
			let v = &args[i + 1];
			match args[i].as_str() {
				"--reps" => o.reps = v.parse().expect("reps"),
				"--warmup" => o.warmup = v.parse().expect("warmup"),
				"--n" => o.n = list(v),
				"--bs" => o.bs = list(v),
				other => panic!("unknown option {other}"),
			}
			i += 2;
		}
		o
	}

	fn quartiles(mut v: Vec<f64>) -> (f64, f64, f64) {
		v.sort_by(f64::total_cmp);
		let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
		(at(0.5), at(0.25), at(0.75))
	}

	fn spd(n: usize) -> Mat<f64> {
		let m = Mat::<f64>::from_fn(n, n, |i, j| {
			(((i * 7919 + j * 104729) % 1009) as f64) / 1009.0 - 0.5
		});
		let a = &m * m.transpose();
		Mat::from_fn(n, n, |i, j| {
			if i < j {
				f64::from_bits(SENTINEL)
			} else {
				a[(i, j)] / n as f64 + if i == j { 1.0 } else { 0.0 }
			}
		})
	}

	fn params<T: ComplexField>(bs: usize) -> Spec<LltParams, T> {
		let mut p = Spec::<LltParams, T>::default();
		p.block_size = bs;
		p.recursion_threshold = bs.min(32);
		p
	}

	fn factor_into<T: ComplexField>(
		a: &Mat<T>,
		work: &mut Mat<T>,
		mem: &mut MemBuffer,
		par: Par,
		p: Spec<LltParams, T>,
	) -> f64 {
		work.copy_from(a);
		let t = Instant::now();
		cholesky_in_place(
			work.as_mut(),
			Default::default(),
			par,
			MemStack::new(mem),
			p,
		)
		.expect("SPD input");
		t.elapsed().as_secs_f64() * 1e3
	}

	fn route_name(r: LltUpdateRoute) -> &'static str {
		match r {
			LltUpdateRoute::Generic => "generic",
			LltUpdateRoute::Packed => "packed",
			LltUpdateRoute::Production => "production",
		}
	}

	const ARMS: [LltUpdateRoute; 3] = [
		LltUpdateRoute::Generic,
		LltUpdateRoute::Packed,
		LltUpdateRoute::Production,
	];

	/// The outer steps of the right-looking recursion at the top level:
	/// `(j, n2)` with the trailing block `n2 = n - j - bs` rows.
	fn steps(n: usize, bs: usize) -> Vec<(usize, usize)> {
		let bs = bs.min(n.next_power_of_two() / 2).max(1);
		(0..n)
			.step_by(bs)
			.map(|j| (j, n.saturating_sub(j + bs)))
			.filter(|&(_, n2)| n2 > 0)
			.collect()
	}

	/// All top-level trailing updates on the factor's panels; returns ms.
	fn update_set(
		l: &Mat<f64>,
		a: &Mat<f64>,
		work: &mut Mat<f64>,
		bs: usize,
		mut par: Par,
	) -> f64 {
		let n = a.nrows();
		let bs_eff = bs.min(n.next_power_of_two() / 2).max(1);
		work.copy_from(a);
		let mut ms = 0.0;
		for (j, n2) in steps(n, bs) {
			let panel: MatRef<'_, f64> =
				l.as_ref().submatrix(j + bs_eff, j, n2, bs_eff);
			let c: MatMut<'_, f64> =
				work.as_mut().submatrix_mut(j + bs_eff, j + bs_eff, n2, n2);
			let t = Instant::now();
			llt_trailing_update(panel, c, par.reborrow());
			ms += t.elapsed().as_secs_f64() * 1e3;
		}
		ms
	}

	fn residual(a: &Mat<f64>, l: &Mat<f64>) -> f64 {
		let n = a.nrows();
		let low =
			Mat::<f64>::from_fn(
				n,
				n,
				|i, j| if i >= j { l[(i, j)] } else { 0.0 },
			);
		let llt = &low * low.transpose();
		let (mut num, mut den) = (0.0f64, 0.0f64);
		for j in 0..n {
			for i in j..n {
				num += (a[(i, j)] - llt[(i, j)]).powi(2);
				den += a[(i, j)].powi(2);
			}
		}
		(num / den).sqrt()
	}

	fn same_bits(x: &Mat<f64>, y: &Mat<f64>) -> bool {
		let n = x.nrows();
		(0..n)
			.all(|j| (0..n).all(|i| x[(i, j)].to_bits() == y[(i, j)].to_bits()))
	}

	fn rel_diff(x: &Mat<f64>, y: &Mat<f64>) -> f64 {
		let n = x.nrows();
		let (mut d, mut m) = (0.0f64, 0.0f64);
		for j in 0..n {
			for i in j..n {
				d = d.max((x[(i, j)] - y[(i, j)]).abs());
				m = m.max(x[(i, j)].abs());
			}
		}
		d / m
	}

	/// Asserts the routes and the numerics of one `(n, bs)` cell; returns the
	/// production factor.
	fn check_cell(
		n: usize,
		bs: usize,
		mut par: Par,
		threads: usize,
	) -> Mat<f64> {
		let a = spd(n);
		let p = params::<f64>(bs);
		let mut mem =
			MemBuffer::new(cholesky_in_place_scratch::<f64>(n, par.shape(), p));
		let admitted = llt_packed_admitted_by_production();
		let planned = steps(n, bs)
			.iter()
			.filter(|&&(_, n2)| n2 >= MIN_ROWS && bs.min(n) <= MAX_DEPTH)
			.count();
		let mut factors = Vec::new();
		for route in ARMS {
			assert!(set_llt_update_route(route), "{route:?} cannot run here");
			let mut l = Mat::<f64>::zeros(n, n);
			let before = llt_update_counts();
			factor_into(&a, &mut l, &mut mem, par.reborrow(), p);
			let after = llt_update_counts();
			let packed = after.packed_blocks - before.packed_blocks;
			let ok = match route {
				LltUpdateRoute::Generic => packed == 0,
				LltUpdateRoute::Packed if threads == 1 => packed == planned,
				LltUpdateRoute::Packed => packed >= planned && planned > 0,
				LltUpdateRoute::Production => (packed > 0) == admitted,
			};
			assert!(
				ok,
				"route {route:?} n={n} bs={bs}: {packed} packed blocks, {planned} planned, admitted={admitted}"
			);
			// the update set as timed must take the same route
			let before = llt_update_counts();
			let mut work = Mat::<f64>::zeros(n, n);
			update_set(&l, &a, &mut work, bs, par.reborrow());
			let after = llt_update_counts();
			let packed_u = after.packed_blocks - before.packed_blocks;
			assert!(
				(route == LltUpdateRoute::Generic && packed_u == 0)
					|| (route == LltUpdateRoute::Packed && packed_u >= planned)
					|| (route == LltUpdateRoute::Production
						&& (packed_u > 0) == admitted),
				"update set route {route:?} n={n} bs={bs}: {packed_u}"
			);
			let upper =
				(0..n).all(|j| (0..j).all(|i| l[(i, j)].to_bits() == SENTINEL));
			assert!(upper, "strict upper written: {route:?} n={n} bs={bs}");
			let r = residual(&a, &l);
			assert!(r < 1e-14, "residual {r:e}: {route:?} n={n} bs={bs}");
			println!(
				"check n={n} bs={bs} threads={threads} arm={} packed_blocks={packed} planned={planned} residual={r:.2e}",
				route_name(route)
			);
			factors.push(l);
		}
		let (g, k, prod) = (&factors[0], &factors[1], &factors[2]);
		let d = rel_diff(k, g);
		assert!(d < 1e-12, "packed vs generic {d:e}: n={n} bs={bs}");
		assert!(
			same_bits(prod, if admitted { k } else { g }),
			"production is not bitwise its route: n={n} bs={bs}"
		);
		println!(
			"check n={n} bs={bs} threads={threads} max|L_packed - L_generic|/max|L|={d:.2e} production==({}) bitwise",
			if admitted { "packed" } else { "generic" }
		);
		assert!(set_llt_update_route(LltUpdateRoute::Production));
		factors.pop().unwrap()
	}

	fn host_line(threads: usize) {
		let cpu = std::fs::read_to_string("/proc/cpuinfo")
			.ok()
			.and_then(|s| {
				s.lines().find(|l| l.starts_with("model name")).map(|l| {
					l.split(':').nth(1).unwrap_or("").trim().to_string()
				})
			})
			.unwrap_or_default();
		println!(
			"host cpu=\"{cpu}\" threads={threads} avx512f={} packed_admitted_by_production={}",
			is_x86_feature_detected!("avx512f"),
			llt_packed_admitted_by_production()
		);
	}

	fn route_cmd(o: &Opts, check_only: bool) {
		host_line(o.threads);
		colmat::team::with_team(o.threads, |mut par| {
			for &n in &o.n {
				for &bs in &o.bs {
					let l = check_cell(n, bs, par.reborrow(), o.threads);
					if check_only {
						continue;
					}
					let a = spd(n);
					let p = params::<f64>(bs);
					let mut mem = MemBuffer::new(cholesky_in_place_scratch::<
						f64,
					>(n, par.shape(), p));
					let mut work = Mat::<f64>::zeros(n, n);
					let bs_eff = bs.min(n.next_power_of_two() / 2).max(1);
					let update_flops: f64 = steps(n, bs)
						.iter()
						.map(|&(_, n2)| (n2 * (n2 + 1) * bs_eff) as f64)
						.sum();
					let factor_flops = (n as f64).powi(3) / 3.0;
					for kind in ["update", "factor"] {
						let mut t = vec![Vec::new(); ARMS.len()];
						for rep in 0..o.warmup + o.reps {
							for s in 0..ARMS.len() {
								let arm = (rep + s) % ARMS.len();
								assert!(set_llt_update_route(ARMS[arm]));
								let ms = if kind == "update" {
									update_set(
										&l,
										&a,
										&mut work,
										bs,
										par.reborrow(),
									)
								} else {
									factor_into(
										&a,
										&mut work,
										&mut mem,
										par.reborrow(),
										p,
									)
								};
								if rep >= o.warmup {
									t[arm].push(ms);
								}
							}
						}
						assert!(set_llt_update_route(
							LltUpdateRoute::Production
						));
						let flops = if kind == "update" {
							update_flops
						} else {
							factor_flops
						};
						let base = quartiles(t[0].clone()).0;
						for (arm, samples) in t.into_iter().enumerate() {
							let (med, q1, q3) = quartiles(samples);
							println!(
								"route threads={} n={n} bs={bs} kind={kind} arm={} median_ms={med:.4} iqr_ms=[{q1:.4},{q3:.4}] gflops={:.2} ratio_to_generic={:.4}",
								o.threads,
								route_name(ARMS[arm]),
								flops / med * 1e-6,
								med / base
							);
						}
					}
				}
			}
		});
	}

	trait Scalar: ComplexField + Copy {
		const NAME: &'static str;
		fn mk(re: f64, im: f64) -> Self;
	}
	impl Scalar for f64 {
		const NAME: &'static str = "f64";

		fn mk(re: f64, _: f64) -> Self {
			re
		}
	}
	impl Scalar for f32 {
		const NAME: &'static str = "f32";

		fn mk(re: f64, _: f64) -> Self {
			re as f32
		}
	}
	impl Scalar for c64 {
		const NAME: &'static str = "c64";

		fn mk(re: f64, im: f64) -> Self {
			c64::new(re, im)
		}
	}
	impl Scalar for c32 {
		const NAME: &'static str = "c32";

		fn mk(re: f64, im: f64) -> Self {
			c32::new(re as f32, im as f32)
		}
	}

	fn blocks_for<T: Scalar>(o: &Opts, mut par: Par) {
		for &n in &o.n {
			// #257's input: n on the diagonal, a small integer pattern below it
			let a = Mat::<T>::from_fn(n, n, |i, j| {
				if i < j {
					T::mk(0.0, 0.0)
				} else if i == j {
					T::mk(n as f64, 0.0)
				} else {
					let v = ((i * 7 + j * 13) % 17) as f64 / 20.0;
					T::mk(v, v / 2.0)
				}
			});
			let auto = <LltParams as Auto<T>>::auto();
			let mut variants: Vec<(String, Spec<LltParams, T>)> =
				o.bs.iter()
					.map(|&bs| {
						(format!("bs={bs}/rt={}", bs.min(32)), params::<T>(bs))
					})
					.collect();
			variants.push((
				format!(
					"auto(bs={}/rt={})",
					auto.block_size, auto.recursion_threshold
				),
				Spec::<LltParams, T>::default(),
			));
			let mut mems: Vec<MemBuffer> = variants
				.iter()
				.map(|(_, p)| {
					MemBuffer::new(cholesky_in_place_scratch::<T>(
						n,
						par.shape(),
						*p,
					))
				})
				.collect();
			let mut work = Mat::<T>::zeros(n, n);
			let mut t = vec![Vec::new(); variants.len()];
			for rep in 0..o.warmup + o.reps {
				for s in 0..variants.len() {
					let v = (rep + s) % variants.len();
					let ms = factor_into(
						&a,
						&mut work,
						&mut mems[v],
						par.reborrow(),
						variants[v].1,
					);
					if rep >= o.warmup {
						t[v].push(ms);
					}
				}
			}
			for (v, samples) in t.into_iter().enumerate() {
				let (med, q1, q3) = quartiles(samples);
				println!(
					"blocks threads={} dtype={} n={n} {} median_ms={med:.4} iqr_ms=[{q1:.4},{q3:.4}]",
					o.threads,
					T::NAME,
					variants[v].0
				);
			}
		}
	}

	fn blocks_cmd(o: &Opts) {
		host_line(o.threads);
		assert!(set_llt_update_route(LltUpdateRoute::Production));
		colmat::team::with_team(o.threads, |mut par| {
			blocks_for::<f64>(o, par.reborrow());
			blocks_for::<c64>(o, par.reborrow());
			blocks_for::<f32>(o, par.reborrow());
			blocks_for::<c32>(o, par.reborrow());
		});
	}

	pub fn main() {
		let args: Vec<String> = std::env::args().collect();
		match args.get(1).map(String::as_str) {
			Some("check") => route_cmd(&parse(&args, true), true),
			Some("route") => route_cmd(&parse(&args, true), false),
			Some("blocks") => blocks_cmd(&parse(&args, false)),
			_ => {
				eprintln!(
					"usage: llt_route_bench (check|route|blocks) <threads> [options]"
				);
				std::process::exit(2);
			},
		}
	}
}

#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
fn main() {
	imp::main()
}

#[cfg(not(all(target_arch = "x86_64", feature = "bench-internals")))]
fn main() {
	eprintln!("llt_route_bench needs x86_64 and the `bench-internals` feature");
}

//! Pfaffian team-scaling and x86_64 AVX-512 dispatch validation probe
//! (tensor4all/colmat-rs#80).
//!
//! Measures `colmat::linalg::pfaffian::pfaffian` across `Par::Seq` and held
//! `Par::Team` widths (`1, 2, 4, 8, 16, 32`) on fixed deterministic seeded
//! skew-symmetric `f64` and `c64` matrices, recording CPU model, `nproc`
//! (`Cpus_allowed_list`), boost state, scaling governor, 1-minute load average,
//! and observed CPU frequency with every row. Rows measured on a host with
//! boost enabled, load above the quiet-host floor, or active contention are
//! labeled `contended` (and `oversubscribed` when `threads > nproc`).
//!
//! With `--features bench-internals` on `x86_64`, the `isa` mode also inspects
//! `x86_gemm_dispatch_counts()` and runs an interleaved same-process comparison
//! of the shipped `detected` route (`InstrSet::Avx512` on AVX-512 hosts)
//! against `set_x86_gemm_force_avx2(true)` (`InstrSet::Avx256`). Building the
//! same probe with and without `--features x86-v4` additionally separates
//! `pulp::Arch::new()` (`V3` vs `V4`) and `nano-gemm` (AVX2 vs AVX-512).
//!
//! ```sh
//! cargo run --release -p colmat --features bench-internals \
//!     --example pfaffian_scaling_probe -- --mode both
//! cargo run --release -p colmat --features bench-internals,x86-v4 \
//!     --example pfaffian_scaling_probe -- --mode both
//! ```

#[cfg(feature = "threadteam")]
mod imp {
	use colmat::dyn_stack::{MemBuffer, MemStack};
	use colmat::linalg::pfaffian::{pfaffian, pfaffian_scratch};
	use colmat::{Mat, Par, c64};
	use colmat_traits::ComplexField;
	use colmat_traits::ext::*;
	use colmat_traits::math_utils::{eps, from_f64, zero};
	use std::collections::BTreeSet;
	use std::fs;
	use std::hint::black_box;
	use std::time::{Duration, Instant};

	const QUIET_LOADAVG_MAX: f64 = 0.50;

	#[derive(Clone, Copy, PartialEq, Eq)]
	enum Mode {
		Scaling,
		Isa,
		Both,
	}

	struct Opts {
		mode: Mode,
		sizes: Vec<usize>,
		threads: Vec<usize>,
		reps: usize,
		warmup: usize,
		min_sample_ms: u64,
		force_contended: bool,
	}

	struct LaneInfo {
		name: &'static str,
		f64_lanes: usize,
		c64_lanes: usize,
	}

	struct LaneProbe;
	impl pulp::WithSimd for LaneProbe {
		type Output = LaneInfo;

		fn with_simd<S: pulp::Simd>(self, _: S) -> Self::Output {
			let f64_lanes =
				core::mem::size_of::<<f64 as ComplexField>::SimdVec<S>>() / 8;
			let c64_lanes = core::mem::size_of::<
				<colmat_traits::ComplexImpl<f64> as ComplexField>::SimdVec<S>,
			>() / 16;
			LaneInfo {
				name: core::any::type_name::<S>(),
				f64_lanes,
				c64_lanes,
			}
		}
	}

	struct HostInfo {
		cpu_model: String,
		allowed_cpus: Vec<usize>,
		allowed_spec: String,
		online_spec: String,
		nproc: usize,
	}

	struct RowEnv {
		governor: String,
		boost: String,
		loadavg_1m: Option<f64>,
		freq_mean_mhz: Option<f64>,
		freq_min_mhz: Option<f64>,
		freq_max_mhz: Option<f64>,
	}

	fn parse_cpu_list(spec: &str) -> Vec<usize> {
		let mut set = BTreeSet::new();
		for piece in spec.trim().split(',') {
			let piece = piece.trim();
			if piece.is_empty() {
				continue;
			}
			if let Some((lo, hi)) = piece.split_once('-') {
				if let (Ok(a), Ok(b)) =
					(lo.trim().parse::<usize>(), hi.trim().parse::<usize>())
				{
					for c in a..=b {
						set.insert(c);
					}
				}
			} else if let Ok(c) = piece.parse::<usize>() {
				set.insert(c);
			}
		}
		set.into_iter().collect()
	}

	fn read_host_info() -> HostInfo {
		let cpu_model = fs::read_to_string("/proc/cpuinfo")
			.ok()
			.and_then(|s| {
				s.lines().find_map(|line| {
					let (k, v) = line.split_once(':')?;
					(k.trim() == "model name").then(|| v.trim().to_string())
				})
			})
			.unwrap_or_else(|| "unknown".to_string());

		let allowed_spec = fs::read_to_string("/proc/self/status")
			.ok()
			.and_then(|s| {
				s.lines().find_map(|line| {
					let (k, v) = line.split_once(':')?;
					(k.trim() == "Cpus_allowed_list")
						.then(|| v.trim().to_string())
				})
			})
			.unwrap_or_else(|| "unknown".to_string());

		let allowed_cpus = parse_cpu_list(&allowed_spec);
		let nproc = if !allowed_cpus.is_empty() {
			allowed_cpus.len()
		} else {
			std::thread::available_parallelism()
				.map(usize::from)
				.unwrap_or(1)
		};

		let online_spec = fs::read_to_string("/sys/devices/system/cpu/online")
			.map(|s| s.trim().to_string())
			.unwrap_or_else(|_| "unknown".to_string());

		HostInfo {
			cpu_model,
			allowed_cpus,
			allowed_spec,
			online_spec,
			nproc,
		}
	}

	fn read_governor(cpus: &[usize]) -> String {
		let mut govs = BTreeSet::new();
		for &cpu in cpus {
			let path = format!(
				"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"
			);
			if let Ok(raw) = fs::read_to_string(path) {
				let g = raw.trim();
				if !g.is_empty() {
					govs.insert(g.to_string());
				}
			}
		}
		if govs.is_empty() {
			"unavailable".to_string()
		} else {
			govs.into_iter().collect::<Vec<_>>().join(",")
		}
	}

	fn read_boost() -> String {
		if let Ok(raw) =
			fs::read_to_string("/sys/devices/system/cpu/cpufreq/boost")
		{
			return raw.trim().to_string();
		}
		if let Ok(raw) =
			fs::read_to_string("/sys/devices/system/cpu/intel_pstate/no_turbo")
		{
			return format!("no_turbo:{}", raw.trim());
		}
		"unavailable".to_string()
	}

	fn read_loadavg_1m() -> Option<f64> {
		let raw = fs::read_to_string("/proc/loadavg").ok()?;
		raw.split_whitespace().next()?.parse::<f64>().ok()
	}

	fn sample_freqs_mhz(cpus: &[usize]) -> Vec<f64> {
		let mut out = Vec::with_capacity(cpus.len());
		for &cpu in cpus {
			let path = format!(
				"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
			);
			if let Ok(raw) = fs::read_to_string(path) {
				if let Ok(khz) = raw.trim().parse::<f64>() {
					out.push(khz / 1000.0);
				}
			}
		}
		out
	}

	fn summarize_env(cpus: &[usize], mut freq_samples: Vec<f64>) -> RowEnv {
		freq_samples.extend(sample_freqs_mhz(cpus));
		let (freq_mean_mhz, freq_min_mhz, freq_max_mhz) =
			if freq_samples.is_empty() {
				(None, None, None)
			} else {
				let min =
					freq_samples.iter().copied().fold(f64::INFINITY, f64::min);
				let max = freq_samples
					.iter()
					.copied()
					.fold(f64::NEG_INFINITY, f64::max);
				let mean = freq_samples.iter().sum::<f64>()
					/ freq_samples.len() as f64;
				(Some(mean), Some(min), Some(max))
			};
		RowEnv {
			governor: read_governor(cpus),
			boost: read_boost(),
			loadavg_1m: read_loadavg_1m(),
			freq_mean_mhz,
			freq_min_mhz,
			freq_max_mhz,
		}
	}

	fn status_label(
		env: &RowEnv,
		threads: usize,
		nproc: usize,
		force_contended: bool,
	) -> String {
		let boost_on = env.boost != "0" && env.boost != "no_turbo:1";
		let high_load = env.loadavg_1m.is_some_and(|l| l > QUIET_LOADAVG_MAX);
		let non_perf = env.governor != "performance";
		let oversub = threads > nproc;
		let mut tags = Vec::new();
		if force_contended || boost_on || high_load || non_perf || oversub {
			tags.push("contended");
		} else {
			tags.push("quiet");
		}
		if oversub {
			tags.push("oversubscribed");
		}
		tags.join("+")
	}

	fn format_freq(env: &RowEnv) -> String {
		match (env.freq_mean_mhz, env.freq_min_mhz, env.freq_max_mhz) {
			(Some(mean), Some(lo), Some(hi)) => {
				format!("max={hi:.0}MHz(mean={mean:.0},min={lo:.0})")
			},
			_ => "unavailable".to_string(),
		}
	}

	fn format_load(env: &RowEnv) -> String {
		match env.loadavg_1m {
			Some(l) => format!("{l:.2}"),
			None => "unavailable".to_string(),
		}
	}

	// Same deterministic splitmix64 generator as `scripts/pfaffian-acceptance/generate.py`
	// (seeds 171 / 242, scaled by 1/sqrt(n)).
	fn splitmix_sample(i: usize, j: usize, seed: u64) -> f64 {
		let mut x = (i as u64)
			.wrapping_mul(1_000_003)
			.wrapping_add(j as u64)
			.wrapping_add(seed.wrapping_mul(0x9E3779B97F4A7C15));
		x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
		x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
		x ^= x >> 31;
		((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 4.0
	}

	fn make_skew_f64(n: usize) -> Mat<f64> {
		let inv_sqrt = 1.0 / (n as f64).sqrt();
		Mat::from_fn(n, n, |i, j| {
			if i == j {
				return 0.0;
			}
			let (p, q) = (i.max(j), i.min(j));
			let sign = if i > j { 1.0 } else { -1.0 };
			sign * splitmix_sample(p, q, 171) * inv_sqrt
		})
	}

	fn make_skew_c64(n: usize) -> Mat<c64> {
		let inv_sqrt = 1.0 / (n as f64).sqrt();
		Mat::from_fn(n, n, |i, j| {
			if i == j {
				return zero();
			}
			let (p, q) = (i.max(j), i.min(j));
			let sign = if i > j { 1.0 } else { -1.0 };
			c64::new(
				sign * splitmix_sample(p, q, 171) * inv_sqrt,
				sign * splitmix_sample(p, q, 242) * inv_sqrt,
			)
		})
	}

	fn quartiles(mut v: Vec<f64>) -> (f64, f64, f64) {
		v.sort_by(f64::total_cmp);
		let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
		(at(0.5), at(0.25), at(0.75))
	}

	fn check_close<T: ComplexField>(got: T, want: T, n: usize, label: &str) {
		assert!(
			got.is_finite() && want.is_finite(),
			"{label}: nonfinite result"
		);
		let diff = (&got - &want).abs();
		let bound = eps::<T::Real>()
			* from_f64::<T::Real>(200.0 * n.max(1) as f64)
			* want.abs();
		assert!(
			diff <= bound,
			"{label}: got={got:?}, want={want:?}, diff={diff:?}, bound={bound:?}"
		);
	}

	fn time_one_sample<T: ComplexField>(
		a: &Mat<T>,
		mut par: Par<'_>,
		mem: &mut MemBuffer,
		min_dur: Duration,
	) -> (f64, T) {
		let start = Instant::now();
		let mut iters = 0u64;
		let last = loop {
			let value = pfaffian(
				black_box(a.as_ref()),
				par.reborrow(),
				MemStack::new(mem),
			)
			.expect("pfaffian succeeded");
			black_box(&value);
			iters += 1;
			if start.elapsed() >= min_dur {
				break value;
			}
		};
		let ms = start.elapsed().as_secs_f64() * 1e3 / iters as f64;
		(ms, last)
	}

	fn run_scaling_for_type<T: ComplexField>(
		dtype: &str,
		host: &HostInfo,
		opts: &Opts,
		build: fn(usize) -> Mat<T>,
	) {
		let min_dur = Duration::from_millis(opts.min_sample_ms);
		for &n in &opts.sizes {
			let a = build(n);
			let mut mem = MemBuffer::new(pfaffian_scratch::<T>(n));

			// Seq reference
			let freqs_before = sample_freqs_mhz(&host.allowed_cpus);
			for _ in 0..opts.warmup {
				let _ = pfaffian(
					black_box(a.as_ref()),
					Par::Seq,
					MemStack::new(&mut mem),
				)
				.expect("pfaffian seq warmup");
			}
			let mut seq_samples = Vec::with_capacity(opts.reps);
			let mut seq_val = zero::<T>();
			for _ in 0..opts.reps {
				let (ms, v) = time_one_sample(&a, Par::Seq, &mut mem, min_dur);
				seq_samples.push(ms);
				seq_val = v;
			}
			let seq_env = summarize_env(&host.allowed_cpus, freqs_before);
			let (seq_med, seq_q1, seq_q3) = quartiles(seq_samples);
			let seq_status =
				status_label(&seq_env, 1, host.nproc, opts.force_contended);
			println!(
				"scaling dtype={dtype} n={n} mode=seq threads=1 median_ms={seq_med:.4} iqr_ms=[{seq_q1:.4},{seq_q3:.4}] speedup_vs_seq=1.00x freq={} governor={} boost={} load1m={} nproc={} status={seq_status}",
				format_freq(&seq_env),
				seq_env.governor,
				seq_env.boost,
				format_load(&seq_env),
				host.nproc,
			);

			for &threads in &opts.threads {
				let mut samples = Vec::with_capacity(opts.reps);
				let mut team_val = zero::<T>();
				let freqs_before = sample_freqs_mhz(&host.allowed_cpus);
				colmat::team::with_team(threads, |mut par| {
					for _ in 0..opts.warmup {
						let _ = pfaffian(
							black_box(a.as_ref()),
							par.reborrow(),
							MemStack::new(&mut mem),
						)
						.expect("pfaffian team warmup");
					}
					for _ in 0..opts.reps {
						let (ms, v) = time_one_sample(
							&a,
							par.reborrow(),
							&mut mem,
							min_dur,
						);
						samples.push(ms);
						team_val = v;
					}
				});
				let env = summarize_env(&host.allowed_cpus, freqs_before);
				check_close(
					team_val,
					seq_val.clone(),
					n,
					&format!("{dtype} n={n} team={threads}"),
				);
				let (med, q1, q3) = quartiles(samples);
				let speedup = seq_med / med;
				let status = status_label(
					&env,
					threads,
					host.nproc,
					opts.force_contended,
				);
				println!(
					"scaling dtype={dtype} n={n} mode=team threads={threads} median_ms={med:.4} iqr_ms=[{q1:.4},{q3:.4}] speedup_vs_seq={speedup:.2}x freq={} governor={} boost={} load1m={} nproc={} status={status}",
					format_freq(&env),
					env.governor,
					env.boost,
					format_load(&env),
					host.nproc,
				);
			}
		}
	}

	#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
	fn run_isa_for_type<T: ComplexField>(
		dtype: &str,
		host: &HostInfo,
		opts: &Opts,
		build: fn(usize) -> Mat<T>,
	) {
		use colmat::bench_internals::{
			set_x86_gemm_force_avx2, x86_gemm_dispatch_counts,
		};

		if !(is_x86_feature_detected!("avx2")
			&& is_x86_feature_detected!("fma"))
		{
			println!(
				"isa dtype={dtype} skipped: requires x86_64 AVX2 and FMA support"
			);
			return;
		}
		let avx512 = is_x86_feature_detected!("avx512f");
		let min_dur = Duration::from_millis(opts.min_sample_ms);
		let arms = [("detected", false), ("forced_avx2", true)];

		for &n in &opts.sizes {
			let a = build(n);
			let mut mem = MemBuffer::new(pfaffian_scratch::<T>(n));

			// 1. Dispatch verification and numerical agreement across arms
			let mut first_val: Option<T> = None;
			let mut counts = [(0usize, 0usize); 2];
			for (idx, &(name, force)) in arms.iter().enumerate() {
				assert!(
					set_x86_gemm_force_avx2(force),
					"cannot set force_avx2={force}"
				);
				let (x0, y0) = x86_gemm_dispatch_counts();
				let val = pfaffian(
					black_box(a.as_ref()),
					Par::Seq,
					MemStack::new(&mut mem),
				)
				.expect("pfaffian isa check");
				let (x1, y1) = x86_gemm_dispatch_counts();
				let (c512, c256) = (x1 - x0, y1 - y0);
				counts[idx] = (c512, c256);
				if n >= 64 {
					let ok = if force || !avx512 {
						c512 == 0 && c256 > 0
					} else {
						c512 > 0 && c256 == 0
					};
					assert!(
						ok,
						"isa check failed for {dtype} n={n} arm={name}: avx512_dispatches={c512}, avx2_dispatches={c256}"
					);
				}
				match &first_val {
					None => first_val = Some(val),
					Some(want) => check_close(
						val,
						want.clone(),
						n,
						&format!("isa {dtype} n={n} {name}"),
					),
				}
			}

			// 2. Interleaved same-process timing to separate the two GEMM paths
			let freqs_before = sample_freqs_mhz(&host.allowed_cpus);
			let mut arm_samples =
				[Vec::with_capacity(opts.reps), Vec::with_capacity(opts.reps)];
			for rep in 0..opts.warmup + opts.reps {
				for s in 0..2 {
					let arm = (rep + s) % 2;
					assert!(set_x86_gemm_force_avx2(arms[arm].1));
					let (ms, _) =
						time_one_sample(&a, Par::Seq, &mut mem, min_dur);
					if rep >= opts.warmup {
						arm_samples[arm].push(ms);
					}
				}
			}
			assert!(set_x86_gemm_force_avx2(false));
			let env = summarize_env(&host.allowed_cpus, freqs_before);
			let status =
				status_label(&env, 1, host.nproc, opts.force_contended);

			let (det_med, det_q1, det_q3) = quartiles(arm_samples[0].clone());
			let (avx2_med, avx2_q1, avx2_q3) =
				quartiles(arm_samples[1].clone());
			let ratio = avx2_med / det_med;
			println!(
				"isa dtype={dtype} n={n} threads=1 detected_ms={det_med:.4} detected_iqr=[{det_q1:.4},{det_q3:.4}] detected_gemm_512={} detected_gemm_256={} forced_avx2_ms={avx2_med:.4} forced_avx2_iqr=[{avx2_q1:.4},{avx2_q3:.4}] forced_gemm_512={} forced_gemm_256={} avx2_over_detected={ratio:.4}x freq={} governor={} boost={} load1m={} nproc={} status={status}",
				counts[0].0,
				counts[0].1,
				counts[1].0,
				counts[1].1,
				format_freq(&env),
				env.governor,
				env.boost,
				format_load(&env),
				host.nproc,
			);
		}
	}

	fn parse_usize_list(s: &str) -> Vec<usize> {
		s.split(',')
			.map(|x| x.trim().parse::<usize>().expect("integer list"))
			.collect()
	}

	fn parse_args() -> Opts {
		let args: Vec<String> = std::env::args().collect();
		let mut opts = Opts {
			mode: Mode::Both,
			sizes: vec![64, 128, 256, 512, 1024],
			threads: vec![1, 2, 4, 8, 16, 32],
			reps: 9,
			warmup: 2,
			min_sample_ms: 40,
			force_contended: false,
		};
		let mut i = 1;
		while i < args.len() {
			match args[i].as_str() {
				"--mode" => {
					i += 1;
					opts.mode = match args[i].as_str() {
						"scaling" => Mode::Scaling,
						"isa" => Mode::Isa,
						"both" => Mode::Both,
						other => panic!("unknown --mode {other}"),
					};
				},
				"--n" => {
					i += 1;
					opts.sizes = parse_usize_list(&args[i]);
				},
				"--threads" => {
					i += 1;
					opts.threads = parse_usize_list(&args[i]);
				},
				"--reps" => {
					i += 1;
					opts.reps = args[i].parse().expect("--reps");
				},
				"--warmup" => {
					i += 1;
					opts.warmup = args[i].parse().expect("--warmup");
				},
				"--min-sample-ms" => {
					i += 1;
					opts.min_sample_ms =
						args[i].parse().expect("--min-sample-ms");
				},
				"--contended" => {
					opts.force_contended = true;
				},
				other => panic!("unknown option {other}"),
			}
			i += 1;
		}
		opts
	}

	pub fn main() {
		let opts = parse_args();
		let host = read_host_info();
		let lane = pulp::Arch::new().dispatch(LaneProbe);

		#[cfg(target_arch = "x86_64")]
		let (has_avx512f, has_avx2, has_fma) = (
			is_x86_feature_detected!("avx512f"),
			is_x86_feature_detected!("avx2"),
			is_x86_feature_detected!("fma"),
		);
		#[cfg(not(target_arch = "x86_64"))]
		let (has_avx512f, has_avx2, has_fma) = (false, false, false);

		println!(
			"host cpu_model=\"{}\" nproc={} cpus_allowed={} online_cpus={} governor={} boost={} load1m={}",
			host.cpu_model,
			host.nproc,
			host.allowed_spec,
			host.online_spec,
			read_governor(&host.allowed_cpus),
			read_boost(),
			read_loadavg_1m().map_or_else(
				|| "unavailable".to_string(),
				|l| format!("{l:.2}")
			),
		);
		println!(
			"dispatch feature_x86_v4={} avx512f={} avx2={} fma={} pulp_arch={} f64_lanes={} c64_lanes={} host_class={}",
			cfg!(feature = "x86-v4"),
			has_avx512f,
			has_avx2,
			has_fma,
			lane.name,
			lane.f64_lanes,
			lane.c64_lanes,
			colmat::utils::cost::HostClass::detect().name(),
		);

		if matches!(opts.mode, Mode::Isa | Mode::Both) {
			#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
			{
				if has_avx2 && has_fma {
					run_isa_for_type("f64", &host, &opts, make_skew_f64);
					run_isa_for_type("c64", &host, &opts, make_skew_c64);
				} else {
					println!(
						"isa skipped: requires x86_64 AVX2 and FMA support (avx2={has_avx2}, fma={has_fma})"
					);
				}
			}
			#[cfg(not(all(
				target_arch = "x86_64",
				feature = "bench-internals"
			)))]
			{
				println!(
					"isa skipped: requires x86_64 and --features bench-internals"
				);
			}
		}

		if matches!(opts.mode, Mode::Scaling | Mode::Both) {
			run_scaling_for_type("f64", &host, &opts, make_skew_f64);
			run_scaling_for_type("c64", &host, &opts, make_skew_c64);
		}
	}

	#[cfg(test)]
	mod tests {
		use super::*;

		#[test]
		fn parse_cpu_list_handles_ranges_and_singles() {
			assert_eq!(parse_cpu_list("4-11"), vec![4, 5, 6, 7, 8, 9, 10, 11]);
			assert_eq!(parse_cpu_list("0-2, 5, 7-8"), vec![0, 1, 2, 5, 7, 8]);
			assert!(parse_cpu_list("").is_empty());
		}

		#[test]
		fn status_label_marks_contended_and_oversubscribed() {
			let quiet_env = RowEnv {
				governor: "performance".to_string(),
				boost: "0".to_string(),
				loadavg_1m: Some(0.10),
				freq_mean_mhz: Some(2000.0),
				freq_min_mhz: Some(2000.0),
				freq_max_mhz: Some(2000.0),
			};
			assert_eq!(status_label(&quiet_env, 8, 8, false), "quiet");
			assert_eq!(status_label(&quiet_env, 8, 8, true), "contended");
			assert_eq!(
				status_label(&quiet_env, 16, 8, false),
				"contended+oversubscribed"
			);

			let boost_env = RowEnv {
				boost: "1".to_string(),
				..quiet_env
			};
			assert_eq!(status_label(&boost_env, 4, 8, false), "contended");
			assert_eq!(
				status_label(&boost_env, 32, 8, false),
				"contended+oversubscribed"
			);
		}

		#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
		#[test]
		fn pfaffian_dispatches_avx512_and_forced_avx2_with_matching_results() {
			use colmat::bench_internals::{
				set_x86_gemm_force_avx2, x86_gemm_dispatch_counts,
			};

			if !(is_x86_feature_detected!("avx2")
				&& is_x86_feature_detected!("fma"))
			{
				return;
			}
			let avx512 = is_x86_feature_detected!("avx512f");
			let a = make_skew_f64(64);
			let mut mem = MemBuffer::new(pfaffian_scratch::<f64>(64));

			assert!(set_x86_gemm_force_avx2(false));
			let (x0, y0) = x86_gemm_dispatch_counts();
			let pf_det =
				pfaffian(a.as_ref(), Par::Seq, MemStack::new(&mut mem))
					.unwrap();
			let (x1, y1) = x86_gemm_dispatch_counts();
			let (det_512, det_256) = (x1 - x0, y1 - y0);

			assert!(set_x86_gemm_force_avx2(true));
			let (x0, y0) = x86_gemm_dispatch_counts();
			let pf_avx2 =
				pfaffian(a.as_ref(), Par::Seq, MemStack::new(&mut mem))
					.unwrap();
			let (x1, y1) = x86_gemm_dispatch_counts();
			let (frc_512, frc_256) = (x1 - x0, y1 - y0);
			assert!(set_x86_gemm_force_avx2(false));

			if avx512 {
				assert!(
					det_512 > 0 && det_256 == 0,
					"expected AVX-512 dispatches: avx512={det_512}, avx2={det_256}"
				);
			}
			assert!(
				frc_512 == 0 && frc_256 > 0,
				"expected forced AVX2 dispatches: avx512={frc_512}, avx2={frc_256}"
			);
			check_close(pf_avx2, pf_det, 64, "f64 n=64 avx2 vs detected");
		}
	}
}

#[cfg(feature = "threadteam")]
fn main() {
	imp::main();
}

#[cfg(not(feature = "threadteam"))]
fn main() {
	eprintln!("pfaffian_scaling_probe requires the `threadteam` feature");
}

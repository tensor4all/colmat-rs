//! LLT trailing-update route and block-size probe (tensor4all/colmat-rs#281,
//! #257). Needs the `bench-internals` feature; without it (or off x86_64) the
//! binary only says so.
//!
//! ```sh
//! cargo build --release -p colmat --features bench-internals --example llt_route_bench
//! B=target/release/examples/llt_route_bench
//! $B --domain [--mask 4-11 | --measured 0-3 --observer 8-11]
//! taskset -c 0   $B check 1 [--domain] [--observer 8-11]
//! taskset -c 0-3 $B check 4 [--domain] [--observer 8-11]
//! taskset -c 0   $B route 1 [--reps 15] [--warmup 3] [--n 512,1024,2048] [--bs 32,64] [--domain] [--observer 8-11]
//! taskset -c 0-3 $B route 4 [--domain] [--observer 8-11]
//! taskset -c 0   $B blocks 1 [--reps 11] [--warmup 2] [--n 512,1024] [--bs 16,32,64,128]
//! ```
//!
//! # Host-state and L3-domain preflight
//!
//! Before `check` or `route` runs or prints any row, it reads the host state:
//!
//! - boost must be disabled (`/sys/devices/system/cpu/cpufreq/boost == 0`, or
//!   `/sys/devices/system/cpu/intel_pstate/no_turbo == 1`; fails closed when
//!   neither is present or readable);
//! - where available, every measured CPU's `cpufreq/scaling_governor` must be
//!   `performance`;
//! - where available, the 1-minute load average in `/proc/loadavg` must be at
//!   most `0.50`.
//!
//! `--domain` lists the host's L3 cache domains (from
//! `/sys/devices/system/cpu/cpu*/cache/index*` with `level == 3`) and refuses
//! any mask or `(measured, observer)` pair where measured and observer CPUs
//! fall in the same L3 domain, or where measured CPUs span multiple L3 domains.
//! It can be run standalone (`llt_route_bench --domain ...`), where `--mask`,
//! `--measured` and `--observer` may describe a hypothetical placement, or
//! passed as a flag to `check` / `route` / `blocks`. There the measured CPUs
//! are the process affinity: `--mask`, and a `--measured` that differs from the
//! affinity, are refused. The observer is `--observer` or the parent process's
//! `Cpus_allowed_list` from `/proc/<ppid>/status`; when the parent's cannot be
//! determined, `--observer` is required.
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

#[cfg(any(test, all(target_arch = "x86_64", feature = "bench-internals")))]
mod preflight {
	use std::collections::{BTreeMap, BTreeSet};
	use std::fmt::Write as _;
	use std::fs;
	use std::io::ErrorKind;
	use std::path::{Path, PathBuf};

	/// Quiet-host upper bound on the 1-minute load average from `/proc/loadavg`.
	pub const MAX_LOADAVG: f64 = 0.50;

	/// Injectable filesystem roots for Linux sysfs and procfs probes.
	#[derive(Clone, Debug, PartialEq, Eq)]
	pub struct SysPaths {
		pub cpu_sysfs: PathBuf,
		pub proc_dir: PathBuf,
	}

	impl SysPaths {
		pub fn live() -> Self {
			Self {
				cpu_sysfs: PathBuf::from("/sys/devices/system/cpu"),
				proc_dir: PathBuf::from("/proc"),
			}
		}

		#[cfg(test)]
		pub fn under(root: &Path) -> Self {
			Self {
				cpu_sysfs: root.join("sys/devices/system/cpu"),
				proc_dir: root.join("proc"),
			}
		}
	}

	#[derive(Clone, Debug, Default, PartialEq, Eq)]
	pub struct DomainOpts {
		pub mask: Option<String>,
		pub measured: Option<String>,
		pub observer: Option<String>,
		pub threads: Option<usize>,
	}

	impl DomainOpts {
		pub fn has_any_selector(&self) -> bool {
			self.mask.is_some()
				|| self.measured.is_some()
				|| self.observer.is_some()
		}
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub struct Opts {
		pub threads: usize,
		pub reps: usize,
		pub warmup: usize,
		pub n: Vec<usize>,
		pub bs: Vec<usize>,
		pub domain_preflight: bool,
		pub domain: DomainOpts,
	}

	impl Opts {
		pub fn wants_domain_check(&self) -> bool {
			self.domain_preflight || self.domain.has_any_selector()
		}
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub enum Command {
		Check(Opts),
		Route(Opts),
		Blocks(Opts),
		Domain(DomainOpts),
	}

	fn set_once(
		slot: &mut Option<String>,
		flag: &str,
		value: String,
	) -> Result<(), String> {
		if slot.is_some() {
			return Err(format!("{flag} given twice"));
		}
		*slot = Some(value);
		Ok(())
	}

	fn parse_usize_list(flag: &str, s: &str) -> Result<Vec<usize>, String> {
		if s.is_empty() {
			return Err(format!("{flag} requires a non-empty list"));
		}
		s.split(',')
			.map(|x| {
				x.parse::<usize>()
					.map_err(|_| format!("invalid number \"{x}\" for {flag}"))
			})
			.collect()
	}

	fn parse_positive_usize(flag: &str, s: &str) -> Result<usize, String> {
		let n = s
			.parse::<usize>()
			.map_err(|_| format!("invalid number \"{s}\" for {flag}"))?;
		if n == 0 {
			return Err(format!("{flag} must be at least 1"));
		}
		Ok(n)
	}

	fn parse_domain_args(args: &[String]) -> Result<DomainOpts, String> {
		let mut d = DomainOpts::default();
		let mut i = 0;
		while i < args.len() {
			match args[i].as_str() {
				"--mask" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --mask".to_string()
					})?;
					set_once(&mut d.mask, "--mask", v.clone())?;
					i += 2;
				},
				"--measured" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --measured".to_string()
					})?;
					set_once(&mut d.measured, "--measured", v.clone())?;
					i += 2;
				},
				"--observer" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --observer".to_string()
					})?;
					set_once(&mut d.observer, "--observer", v.clone())?;
					i += 2;
				},
				"--threads" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --threads".to_string()
					})?;
					if d.threads.is_some() {
						return Err("--threads given twice".into());
					}
					d.threads = Some(parse_positive_usize("--threads", v)?);
					i += 2;
				},
				other if !other.starts_with('-') => {
					set_once(&mut d.mask, "--mask", other.to_string())?;
					i += 1;
				},
				other => return Err(format!("unknown option {other}")),
			}
		}
		Ok(d)
	}

	fn parse_bench_args(args: &[String], route: bool) -> Result<Opts, String> {
		let (threads, mut i) = match args.get(2) {
			Some(s) if !s.starts_with('-') => {
				(parse_positive_usize("threads", s)?, 3)
			},
			_ => (1, 2),
		};
		let mut o = Opts {
			threads,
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
			domain_preflight: false,
			domain: DomainOpts {
				threads: Some(threads),
				..DomainOpts::default()
			},
		};
		while i < args.len() {
			match args[i].as_str() {
				"--domain" => {
					o.domain_preflight = true;
					i += 1;
				},
				"--reps" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --reps".to_string()
					})?;
					o.reps = parse_positive_usize("--reps", v)?;
					i += 2;
				},
				"--warmup" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --warmup".to_string()
					})?;
					o.warmup = v.parse::<usize>().map_err(|_| {
						format!("invalid number \"{v}\" for --warmup")
					})?;
					i += 2;
				},
				"--n" => {
					let v = args
						.get(i + 1)
						.ok_or_else(|| "missing value for --n".to_string())?;
					o.n = parse_usize_list("--n", v)?;
					i += 2;
				},
				"--bs" => {
					let v = args
						.get(i + 1)
						.ok_or_else(|| "missing value for --bs".to_string())?;
					o.bs = parse_usize_list("--bs", v)?;
					i += 2;
				},
				"--mask" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --mask".to_string()
					})?;
					set_once(&mut o.domain.mask, "--mask", v.clone())?;
					i += 2;
				},
				"--measured" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --measured".to_string()
					})?;
					set_once(&mut o.domain.measured, "--measured", v.clone())?;
					i += 2;
				},
				"--observer" => {
					let v = args.get(i + 1).ok_or_else(|| {
						"missing value for --observer".to_string()
					})?;
					set_once(&mut o.domain.observer, "--observer", v.clone())?;
					i += 2;
				},
				other => return Err(format!("unknown option {other}")),
			}
		}
		Ok(o)
	}

	pub fn parse_cli(args: &[String]) -> Result<Command, String> {
		match args.get(1).map(String::as_str) {
			Some("--domain") => {
				Ok(Command::Domain(parse_domain_args(&args[2..])?))
			},
			Some("check") => Ok(Command::Check(parse_bench_args(args, true)?)),
			Some("route") => Ok(Command::Route(parse_bench_args(args, true)?)),
			Some("blocks") => {
				Ok(Command::Blocks(parse_bench_args(args, false)?))
			},
			_ => Err(
				"usage: llt_route_bench (--domain [--mask LIST | --measured LIST --observer LIST] | (check|route|blocks) <threads> [options])"
					.into(),
			),
		}
	}

	/// Parses a Linux cpulist string (e.g. `"0-3"`, `"4-11"`, `"0-3,12-15"`)
	/// into a sorted, deduplicated list of CPU indices.
	pub fn parse_cpu_list(spec: &str) -> Result<Vec<usize>, String> {
		let trimmed = spec.trim();
		if trimmed.is_empty() {
			return Err("empty CPU list".into());
		}
		let mut set = BTreeSet::new();
		for piece in trimmed.split(',') {
			let piece = piece.trim();
			if piece.is_empty() {
				return Err(format!("invalid CPU list \"{spec}\""));
			}
			if let Some((lo_s, hi_s)) = piece.split_once('-') {
				let lo = lo_s
					.trim()
					.parse::<usize>()
					.map_err(|_| format!("invalid CPU list \"{spec}\""))?;
				let hi = hi_s
					.trim()
					.parse::<usize>()
					.map_err(|_| format!("invalid CPU list \"{spec}\""))?;
				if lo > hi {
					return Err(format!(
						"invalid CPU range \"{piece}\" in \"{spec}\""
					));
				}
				for c in lo..=hi {
					set.insert(c);
				}
			} else {
				let c = piece
					.parse::<usize>()
					.map_err(|_| format!("invalid CPU list \"{spec}\""))?;
				set.insert(c);
			}
		}
		Ok(set.into_iter().collect())
	}

	/// Formats a sorted slice of CPU indices in compact Linux cpulist notation.
	pub fn format_cpu_list(cpus: &[usize]) -> String {
		if cpus.is_empty() {
			return String::new();
		}
		let mut parts = Vec::new();
		let mut start = cpus[0];
		let mut end = cpus[0];
		for &c in &cpus[1..] {
			if c == end + 1 {
				end = c;
			} else if c != end {
				if start == end {
					parts.push(start.to_string());
				} else {
					parts.push(format!("{start}-{end}"));
				}
				start = c;
				end = c;
			}
		}
		if start == end {
			parts.push(start.to_string());
		} else {
			parts.push(format!("{start}-{end}"));
		}
		parts.join(",")
	}

	/// Parses Linux sysfs cache size strings like `"16384K"`, `"8192K"`,
	/// `"24M"`.
	pub fn parse_cache_size_bytes(raw: &str) -> Result<u64, String> {
		let s = raw.trim();
		if s.is_empty() {
			return Err("empty cache size".into());
		}
		let (num_s, scale) = match s.as_bytes().last() {
			Some(b'K' | b'k') => (&s[..s.len() - 1], 1024u64),
			Some(b'M' | b'm') => (&s[..s.len() - 1], 1024u64 * 1024),
			Some(b'G' | b'g') => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
			_ => (s, 1u64),
		};
		let n = num_s
			.parse::<u64>()
			.map_err(|_| format!("invalid cache size \"{raw}\""))?;
		n.checked_mul(scale)
			.ok_or_else(|| format!("cache size overflow \"{raw}\""))
	}

	pub fn format_cache_size(bytes: u64) -> String {
		const MIB: u64 = 1024 * 1024;
		const KIB: u64 = 1024;
		if bytes >= MIB && bytes.is_multiple_of(MIB) {
			format!("{} MiB", bytes / MIB)
		} else if bytes >= KIB && bytes.is_multiple_of(KIB) {
			format!("{} KiB", bytes / KIB)
		} else {
			format!("{bytes} B")
		}
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub enum BoostState {
		AmdBoostOff,
		IntelNoTurboOn,
		BothOff,
	}

	impl BoostState {
		fn as_host_field(&self) -> &'static str {
			match self {
				Self::AmdBoostOff => "0",
				Self::IntelNoTurboOn => "no_turbo:1",
				Self::BothOff => "0,no_turbo:1",
			}
		}
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub enum GovernorSummary {
		Performance,
		Unavailable,
	}

	impl GovernorSummary {
		fn as_host_field(&self) -> &'static str {
			match self {
				Self::Performance => "performance",
				Self::Unavailable => "unavailable",
			}
		}
	}

	#[derive(Clone, Debug, PartialEq)]
	pub struct HostState {
		pub boost: BoostState,
		pub governor: GovernorSummary,
		pub loadavg_1m: Option<f64>,
	}

	impl HostState {
		pub fn format_host_suffix(&self) -> String {
			let load = match self.loadavg_1m {
				Some(v) => format!("{v:.2}"),
				None => "unavailable".into(),
			};
			format!(
				" boost={} governor={} loadavg_1m={load}",
				self.boost.as_host_field(),
				self.governor.as_host_field()
			)
		}
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub struct ProcStatus {
		pub cpus_allowed: Option<Vec<usize>>,
		pub ppid: Option<u32>,
	}

	fn read_optional(path: &Path) -> Result<Option<String>, String> {
		match fs::read_to_string(path) {
			Ok(s) => Ok(Some(s)),
			Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
			Err(e) => Err(format!("cannot read {}: {e}", path.display())),
		}
	}

	pub fn read_proc_status(
		proc_dir: &Path,
		pid: &str,
	) -> Result<Option<ProcStatus>, String> {
		let path = proc_dir.join(pid).join("status");
		let Some(content) = read_optional(&path)? else {
			return Ok(None);
		};
		let mut cpus_allowed = None;
		let mut ppid = None;
		for line in content.lines() {
			let Some((key, val)) = line.split_once(':') else {
				continue;
			};
			match key.trim() {
				"Cpus_allowed_list" => {
					cpus_allowed = Some(parse_cpu_list(val).map_err(|e| {
						format!(
							"invalid Cpus_allowed_list in {}: {e}",
							path.display()
						)
					})?);
				},
				"PPid" => {
					let p = val.trim().parse::<u32>().map_err(|_| {
						format!(
							"invalid PPid \"{}\" in {}",
							val.trim(),
							path.display()
						)
					})?;
					ppid = Some(p);
				},
				_ => {},
			}
		}
		Ok(Some(ProcStatus { cpus_allowed, ppid }))
	}

	/// The parent process's `Cpus_allowed_list`, or `None` when `status` names
	/// no parent or the parent's status does not give one.
	fn parent_cpus_allowed_with<F>(
		proc_dir: &Path,
		status: Option<&ProcStatus>,
		read_status: &mut F,
	) -> Result<Option<Vec<usize>>, String>
	where
		F: FnMut(&Path, &str) -> Result<Option<ProcStatus>, String>,
	{
		match status.and_then(|s| s.ppid) {
			Some(p) if p > 0 => Ok(read_status(proc_dir, &p.to_string())?
				.and_then(|s| s.cpus_allowed)),
			_ => Ok(None),
		}
	}

	fn parent_cpus_allowed(
		proc_dir: &Path,
		status: Option<&ProcStatus>,
	) -> Result<Option<Vec<usize>>, String> {
		parent_cpus_allowed_with(proc_dir, status, &mut read_proc_status)
	}

	fn list_sysfs_cpus(cpu_sysfs: &Path) -> Result<Vec<usize>, String> {
		let entries = fs::read_dir(cpu_sysfs)
			.map_err(|e| format!("cannot read {}: {e}", cpu_sysfs.display()))?;
		let mut cpus = Vec::new();
		for entry in entries {
			let entry = entry.map_err(|e| {
				format!("error reading {}: {e}", cpu_sysfs.display())
			})?;
			let name = entry.file_name();
			let Some(s) = name.to_str() else {
				continue;
			};
			if let Some(rest) = s.strip_prefix("cpu") {
				if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
				{
					if let Ok(n) = rest.parse::<usize>() {
						cpus.push(n);
					}
				}
			}
		}
		cpus.sort_unstable();
		Ok(cpus)
	}

	/// Reads boost, scaling governor (where available) and 1-minute load
	/// average (where available), returning every violation that invalidates
	/// a benchmark row.
	///
	/// "Where available" applies to the governor and the load average only: a
	/// `scaling_governor` or `/proc/loadavg` file that does not exist is
	/// accepted. The load average is then reported as `unavailable`; the
	/// governor is reported as `unavailable` when no checked CPU has the file,
	/// and `performance` summarizes only the CPUs that have it. A file that
	/// exists but cannot be read, or an unparseable load average, is a
	/// violation. Boost state has no such allowance: at least one of its two
	/// files must exist.
	pub fn check_host_state(
		paths: &SysPaths,
		cpus_to_check: Option<&[usize]>,
		max_loadavg: f64,
	) -> Result<HostState, Vec<String>> {
		let mut violations = Vec::new();

		// 1. Boost / turbo (fail closed: must verify disabled)
		let boost_path = paths.cpu_sysfs.join("cpufreq/boost");
		let no_turbo_path = paths.cpu_sysfs.join("intel_pstate/no_turbo");
		let mut amd_off = false;
		let mut intel_off = false;
		let mut any_boost_file = false;

		match read_optional(&boost_path) {
			Ok(Some(raw)) => {
				any_boost_file = true;
				let val = raw.trim();
				match val {
					"0" => amd_off = true,
					"1" => violations.push(format!(
						"{} = 1 (CPU boost is enabled; must be 0)",
						boost_path.display()
					)),
					_ => violations.push(format!(
						"{} = \"{val}\" (expected 0)",
						boost_path.display()
					)),
				}
			},
			Ok(None) => {},
			Err(e) => {
				any_boost_file = true;
				violations.push(e);
			},
		}

		match read_optional(&no_turbo_path) {
			Ok(Some(raw)) => {
				any_boost_file = true;
				let val = raw.trim();
				match val {
					"1" => intel_off = true,
					"0" => violations.push(format!(
						"{} = 0 (Intel turbo is enabled; must be 1)",
						no_turbo_path.display()
					)),
					_ => violations.push(format!(
						"{} = \"{val}\" (expected 1)",
						no_turbo_path.display()
					)),
				}
			},
			Ok(None) => {},
			Err(e) => {
				any_boost_file = true;
				violations.push(e);
			},
		}

		if !any_boost_file {
			violations.push(format!(
				"cannot verify CPU boost state: neither {} nor {} exists",
				boost_path.display(),
				no_turbo_path.display()
			));
		}

		// 2. Scaling governor (where available, must be "performance")
		// A `cpu*` listing that cannot be read is a violation: the governors
		// were not checked, which is not the same as their being absent.
		let owned_cpus;
		let target_cpus: &[usize] = match cpus_to_check {
			Some(c) if !c.is_empty() => c,
			_ => {
				owned_cpus =
					list_sysfs_cpus(&paths.cpu_sysfs).unwrap_or_else(|e| {
						violations.push(e);
						Vec::new()
					});
				&owned_cpus
			},
		};
		let mut saw_governor = false;
		let mut bad_governors: Vec<(usize, String)> = Vec::new();
		for &cpu in target_cpus {
			let gov_path = paths
				.cpu_sysfs
				.join(format!("cpu{cpu}/cpufreq/scaling_governor"));
			match read_optional(&gov_path) {
				Ok(Some(raw)) => {
					saw_governor = true;
					let val = raw.trim();
					if val != "performance" {
						bad_governors.push((cpu, val.to_string()));
					}
				},
				Ok(None) => {},
				Err(e) => violations.push(e),
			}
		}
		if !bad_governors.is_empty() {
			let detail: Vec<String> = bad_governors
				.iter()
				.map(|(c, g)| format!("cpu{c}={g}"))
				.collect();
			violations.push(format!(
				"scaling_governor is not \"performance\" ({})",
				detail.join(", ")
			));
		}

		// 3. 1-minute load average (where available, must be <= max_loadavg)
		let loadavg_path = paths.proc_dir.join("loadavg");
		let mut loadavg_1m = None;
		match read_optional(&loadavg_path) {
			Ok(Some(raw)) => {
				let first = raw.split_whitespace().next().unwrap_or("");
				match first.parse::<f64>() {
					Ok(v) if v.is_finite() && v >= 0.0 => {
						loadavg_1m = Some(v);
						if v > max_loadavg {
							violations.push(format!(
								"1-minute loadavg = {v:.2} exceeds quiet-host limit {max_loadavg:.2} ({})",
								loadavg_path.display()
							));
						}
					},
					_ => violations.push(format!(
						"cannot parse 1-minute loadavg from \"{}\" ({})",
						raw.trim(),
						loadavg_path.display()
					)),
				}
			},
			Ok(None) => {},
			Err(e) => violations.push(e),
		}

		if !violations.is_empty() {
			return Err(violations);
		}

		let boost = match (amd_off, intel_off) {
			(true, true) => BoostState::BothOff,
			(true, false) => BoostState::AmdBoostOff,
			(false, true) => BoostState::IntelNoTurboOn,
			(false, false) => unreachable!("violations checked above"),
		};
		let governor = if saw_governor {
			GovernorSummary::Performance
		} else {
			GovernorSummary::Unavailable
		};
		Ok(HostState {
			boost,
			governor,
			loadavg_1m,
		})
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub struct L3Domain {
		pub id: usize,
		pub cpus: Vec<usize>,
		pub size_bytes: Option<u64>,
	}

	impl L3Domain {
		pub fn format_line(&self) -> String {
			let size = self
				.size_bytes
				.map_or_else(|| "unknown".into(), format_cache_size);
			format!(
				"l3_domain id={} cpus={} size={size}",
				self.id,
				format_cpu_list(&self.cpus)
			)
		}

		fn format_short(&self) -> String {
			let size = self
				.size_bytes
				.map_or_else(|| "unknown".into(), format_cache_size);
			format!(
				"domain {} (cpus={}, {size})",
				self.id,
				format_cpu_list(&self.cpus)
			)
		}
	}

	/// Discovers all L3 cache domains under `<cpu_sysfs>/cpu*/cache/index*`.
	pub fn discover_l3_domains(
		cpu_sysfs: &Path,
	) -> Result<Vec<L3Domain>, String> {
		let cpus = list_sysfs_cpus(cpu_sysfs)?;
		let mut by_cpus: BTreeMap<Vec<usize>, Option<u64>> = BTreeMap::new();

		for cpu in cpus {
			let cache_dir = cpu_sysfs.join(format!("cpu{cpu}/cache"));
			let Ok(entries) = fs::read_dir(&cache_dir) else {
				continue;
			};
			let mut index_dirs: Vec<PathBuf> = entries
				.filter_map(|e| e.ok().map(|e| e.path()))
				.filter(|p| {
					p.file_name()
						.and_then(|n| n.to_str())
						.is_some_and(|n| n.starts_with("index"))
				})
				.collect();
			index_dirs.sort();

			for idx in index_dirs {
				let Some(level) = read_optional(&idx.join("level"))? else {
					continue;
				};
				if level.trim() != "3" {
					continue;
				}
				if let Some(cache_type) = read_optional(&idx.join("type"))? {
					let t = cache_type.trim();
					if t == "Instruction" || t == "Data" {
						continue;
					}
				}
				let shared_path = idx.join("shared_cpu_list");
				let shared_raw =
					fs::read_to_string(&shared_path).map_err(|e| {
						format!("cannot read {}: {e}", shared_path.display())
					})?;
				let shared = parse_cpu_list(&shared_raw).map_err(|e| {
					format!("invalid {}: {e}", shared_path.display())
				})?;
				if !shared.contains(&cpu) {
					return Err(format!(
						"{} ({}) does not include cpu{cpu}",
						shared_path.display(),
						shared_raw.trim()
					));
				}
				let size_bytes = match read_optional(&idx.join("size"))? {
					Some(raw) => {
						Some(parse_cache_size_bytes(&raw).map_err(|e| {
							format!(
								"invalid {}: {e}",
								idx.join("size").display()
							)
						})?)
					},
					None => None,
				};
				if let Some(prev) = by_cpus.get(&shared) {
					if *prev != size_bytes
						&& prev.is_some() && size_bytes.is_some()
					{
						return Err(format!(
							"inconsistent L3 cache size for CPUs {}",
							format_cpu_list(&shared)
						));
					}
					if prev.is_none() && size_bytes.is_some() {
						by_cpus.insert(shared, size_bytes);
					}
				} else {
					by_cpus.insert(shared, size_bytes);
				}
			}
		}

		if by_cpus.is_empty() {
			return Err(format!(
				"no L3 cache domains found under {}",
				cpu_sysfs.display()
			));
		}

		let mut raw_domains: Vec<(Vec<usize>, Option<u64>)> =
			by_cpus.into_iter().collect();
		raw_domains.sort_by_key(|(cpus, _)| cpus[0]);

		// Reject partially overlapping L3 domains.
		let mut seen_cpu: BTreeMap<usize, usize> = BTreeMap::new();
		for (id, (cpus, _)) in raw_domains.iter().enumerate() {
			for &c in cpus {
				if let Some(prev_id) = seen_cpu.insert(c, id) {
					return Err(format!(
						"overlapping L3 domains: cpu{c} appears in both {} and {}",
						format_cpu_list(&raw_domains[prev_id].0),
						format_cpu_list(cpus)
					));
				}
			}
		}

		Ok(raw_domains
			.into_iter()
			.enumerate()
			.map(|(id, (cpus, size_bytes))| L3Domain {
				id,
				cpus,
				size_bytes,
			})
			.collect())
	}

	fn domain_of_cpu(domains: &[L3Domain], cpu: usize) -> Option<usize> {
		domains
			.iter()
			.find(|d| d.cpus.binary_search(&cpu).is_ok())
			.map(|d| d.id)
	}

	fn map_cpus_to_domains(
		domains: &[L3Domain],
		label: &str,
		cpus: &[usize],
	) -> Result<Vec<usize>, String> {
		if cpus.is_empty() {
			return Err(format!("{label} CPU set is empty"));
		}
		let mut ids = BTreeSet::new();
		for &c in cpus {
			match domain_of_cpu(domains, c) {
				Some(id) => {
					ids.insert(id);
				},
				None => {
					return Err(format!(
						"{label} CPU {c} does not belong to any discovered L3 domain"
					));
				},
			}
		}
		Ok(ids.into_iter().collect())
	}

	fn format_domain_list(domains: &[L3Domain], ids: &[usize]) -> String {
		ids.iter()
			.map(|&id| domains[id].format_short())
			.collect::<Vec<_>>()
			.join(", ")
	}

	/// Checks that `measured` stays in one L3 domain, has enough CPUs for
	/// `threads` (when specified), and shares no L3 domain with `observer`.
	pub fn check_domain_pair(
		domains: &[L3Domain],
		measured: &[usize],
		observer: &[usize],
		threads: Option<usize>,
	) -> Result<String, Vec<String>> {
		let mut violations = Vec::new();
		let m_ids = match map_cpus_to_domains(domains, "measured", measured) {
			Ok(v) => v,
			Err(e) => {
				violations.push(e);
				Vec::new()
			},
		};
		let o_ids = match map_cpus_to_domains(domains, "observer", observer) {
			Ok(v) => v,
			Err(e) => {
				violations.push(e);
				Vec::new()
			},
		};
		if let Some(t) = threads {
			if measured.len() < t {
				violations.push(format!(
					"measured CPUs {} provide {} CPU(s), fewer than requested threads={t}",
					format_cpu_list(measured),
					measured.len()
				));
			}
		}
		if m_ids.len() > 1 {
			violations.push(format!(
				"measured CPUs {} span multiple L3 domains ({}); pin measured CPUs to a single L3 domain",
				format_cpu_list(measured),
				format_domain_list(domains, &m_ids)
			));
		}
		let shared: Vec<usize> = m_ids
			.iter()
			.copied()
			.filter(|id| o_ids.contains(id))
			.collect();
		if !shared.is_empty() {
			violations.push(format!(
				"measured CPUs {} and observer CPUs {} share L3 {}",
				format_cpu_list(measured),
				format_cpu_list(observer),
				format_domain_list(domains, &shared)
			));
		}
		if !violations.is_empty() {
			return Err(violations);
		}
		let o_desc: Vec<String> =
			o_ids.iter().map(|id| id.to_string()).collect();
		Ok(format!(
			"domain_check measured={} measured_domain={} observer={} observer_domains={} status=ok",
			format_cpu_list(measured),
			m_ids[0],
			format_cpu_list(observer),
			o_desc.join(",")
		))
	}

	/// Checks whether a slot CPU `mask` can place measured CPUs and observer
	/// CPUs in distinct L3 domains.
	pub fn check_slot_mask(
		domains: &[L3Domain],
		mask: &[usize],
		measured_opt: Option<&[usize]>,
		observer_opt: Option<&[usize]>,
		threads: Option<usize>,
	) -> Result<String, Vec<String>> {
		let mut violations = Vec::new();
		let mask_ids = match map_cpus_to_domains(domains, "mask", mask) {
			Ok(v) => v,
			Err(e) => return Err(vec![e]),
		};

		if let Some(measured) = measured_opt {
			let outside: Vec<usize> = measured
				.iter()
				.copied()
				.filter(|c| !mask.contains(c))
				.collect();
			if !outside.is_empty() {
				violations.push(format!(
					"measured CPUs {} are outside mask {}",
					format_cpu_list(&outside),
					format_cpu_list(mask)
				));
			}
		}
		if let Some(observer) = observer_opt {
			let outside: Vec<usize> = observer
				.iter()
				.copied()
				.filter(|c| !mask.contains(c))
				.collect();
			if !outside.is_empty() {
				violations.push(format!(
					"observer CPUs {} are outside mask {}",
					format_cpu_list(&outside),
					format_cpu_list(mask)
				));
			}
		}

		match (measured_opt, observer_opt) {
			(Some(measured), Some(observer)) => {
				match check_domain_pair(domains, measured, observer, threads) {
					Ok(summary) if violations.is_empty() => return Ok(summary),
					Ok(_) => {},
					Err(mut e) => violations.append(&mut e),
				}
				return Err(violations);
			},
			(Some(measured), None) => {
				let m_ids =
					match map_cpus_to_domains(domains, "measured", measured) {
						Ok(v) => v,
						Err(e) => {
							violations.push(e);
							return Err(violations);
						},
					};
				if let Some(t) = threads {
					if measured.len() < t {
						violations.push(format!(
							"measured CPUs {} provide {} CPU(s), fewer than requested threads={t}",
							format_cpu_list(measured),
							measured.len()
						));
					}
				}
				if m_ids.len() > 1 {
					violations.push(format!(
						"measured CPUs {} span multiple L3 domains ({})",
						format_cpu_list(measured),
						format_domain_list(domains, &m_ids)
					));
				}
				let outside_obs: Vec<usize> = mask
					.iter()
					.copied()
					.filter(|&c| {
						domain_of_cpu(domains, c)
							.is_some_and(|id| !m_ids.contains(&id))
					})
					.collect();
				if outside_obs.is_empty() {
					violations.push(format!(
						"mask {} has no observer CPU outside measured L3 {} (measured={})",
						format_cpu_list(mask),
						format_domain_list(domains, &m_ids),
						format_cpu_list(measured)
					));
				}
				if !violations.is_empty() {
					return Err(violations);
				}
				return Ok(format!(
					"domain_check mask={} measured={} measured_domain={} observer_candidates={} status=ok",
					format_cpu_list(mask),
					format_cpu_list(measured),
					m_ids[0],
					format_cpu_list(&outside_obs)
				));
			},
			(None, Some(observer)) => {
				let o_ids =
					match map_cpus_to_domains(domains, "observer", observer) {
						Ok(v) => v,
						Err(e) => {
							violations.push(e);
							return Err(violations);
						},
					};
				let mut candidate_domains = Vec::new();
				for &id in &mask_ids {
					if o_ids.contains(&id) {
						continue;
					}
					let avail: Vec<usize> = mask
						.iter()
						.copied()
						.filter(|&c| domain_of_cpu(domains, c) == Some(id))
						.collect();
					if threads.is_none_or(|t| avail.len() >= t) {
						candidate_domains.push((id, avail));
					}
				}
				if candidate_domains.is_empty() {
					violations.push(format!(
						"mask {} has no L3 domain outside observer {} ({}) that satisfies the requested threads",
						format_cpu_list(mask),
						format_cpu_list(observer),
						format_domain_list(domains, &o_ids)
					));
				}
				if !violations.is_empty() {
					return Err(violations);
				}
				let cand_cpus: Vec<usize> = candidate_domains
					.into_iter()
					.flat_map(|(_, cpus)| cpus)
					.collect();
				return Ok(format!(
					"domain_check mask={} observer={} measured_candidates={} status=ok",
					format_cpu_list(mask),
					format_cpu_list(observer),
					format_cpu_list(&cand_cpus)
				));
			},
			(None, None) => {},
		}

		if mask_ids.len() < 2 {
			violations.push(format!(
				"mask {} lies within a single L3 {} — measured and observer CPUs cannot occupy distinct L3 domains",
				format_cpu_list(mask),
				format_domain_list(domains, &mask_ids)
			));
		} else if let Some(t) = threads {
			let has_fit = mask_ids.iter().any(|&id| {
				let count = mask
					.iter()
					.filter(|&&c| domain_of_cpu(domains, c) == Some(id))
					.count();
				count >= t
			});
			if !has_fit {
				violations.push(format!(
					"no single L3 domain in mask {} has at least {t} CPUs",
					format_cpu_list(mask)
				));
			}
		}

		if !violations.is_empty() {
			return Err(violations);
		}
		let id_strs: Vec<String> =
			mask_ids.iter().map(|id| id.to_string()).collect();
		Ok(format!(
			"domain_check mask={} domains={} status=ok",
			format_cpu_list(mask),
			id_strs.join(",")
		))
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub struct DomainPreflightReport {
		pub domains: Vec<L3Domain>,
		pub domain_lines: Vec<String>,
		pub outcome: Result<String, Vec<String>>,
	}

	impl DomainPreflightReport {
		/// The stdout lines (every domain, then the summary) of an accepted
		/// report. A refused report has none: its violations, followed by the
		/// discovered domains, are returned for stderr.
		pub fn into_lines(self) -> Result<Vec<String>, Vec<String>> {
			match self.outcome {
				Ok(summary) => {
					let mut lines = self.domain_lines;
					lines.push(summary);
					Ok(lines)
				},
				Err(mut violations) => {
					let listed = self
						.domains
						.iter()
						.map(L3Domain::format_short)
						.collect::<Vec<_>>()
						.join("; ");
					violations.push(format!("discovered L3 domains: {listed}"));
					Err(violations)
				},
			}
		}
	}

	/// Runs the `--domain` L3 preflight: discovers and formats all L3 domains,
	/// then checks measured/observer separation from the explicit flags or
	/// `/proc/self/status` and `/proc/<ppid>/status`.
	pub fn run_domain_preflight(
		paths: &SysPaths,
		opts: &DomainOpts,
	) -> Result<DomainPreflightReport, String> {
		let domains = discover_l3_domains(&paths.cpu_sysfs)?;
		let domain_lines: Vec<String> =
			domains.iter().map(L3Domain::format_line).collect();

		let mask_opt = opts.mask.as_deref().map(parse_cpu_list).transpose()?;
		let measured_opt =
			opts.measured.as_deref().map(parse_cpu_list).transpose()?;
		let observer_opt =
			opts.observer.as_deref().map(parse_cpu_list).transpose()?;

		let outcome = if let Some(mask) = mask_opt.as_deref() {
			check_slot_mask(
				&domains,
				mask,
				measured_opt.as_deref(),
				observer_opt.as_deref(),
				opts.threads,
			)
		} else {
			match (measured_opt.as_deref(), observer_opt.as_deref()) {
				(Some(measured), Some(observer)) => check_domain_pair(
					&domains,
					measured,
					observer,
					opts.threads,
				),
				(Some(measured), None) => {
					let self_status =
						read_proc_status(&paths.proc_dir, "self")?;
					let self_mask = self_status
						.as_ref()
						.and_then(|s| s.cpus_allowed.as_deref());
					let ppid_mask = parent_cpus_allowed(
						&paths.proc_dir,
						self_status.as_ref(),
					)?;
					if let Some(obs) = ppid_mask.as_deref() {
						check_domain_pair(&domains, measured, obs, opts.threads)
					} else if let Some(mask) = self_mask {
						check_slot_mask(
							&domains,
							mask,
							Some(measured),
							None,
							opts.threads,
						)
					} else {
						Err(vec![
							"cannot determine observer CPUs from /proc; pass --observer <cpulist> or --mask <cpulist>"
								.into(),
						])
					}
				},
				(None, Some(observer)) => {
					let self_mask = read_proc_status(&paths.proc_dir, "self")?
						.and_then(|s| s.cpus_allowed);
					match self_mask.as_deref() {
						Some(measured) => check_domain_pair(
							&domains,
							measured,
							observer,
							opts.threads,
						),
						None => Err(vec![
							"cannot read measured CPUs from /proc/self/status; pass --measured <cpulist>"
								.into(),
						]),
					}
				},
				(None, None) => {
					let self_status =
						read_proc_status(&paths.proc_dir, "self")?;
					let self_mask = self_status
						.as_ref()
						.and_then(|s| s.cpus_allowed.as_deref());
					let ppid_mask = parent_cpus_allowed(
						&paths.proc_dir,
						self_status.as_ref(),
					)?;
					match (self_mask, ppid_mask.as_deref()) {
						(Some(measured), Some(observer)) => {
							let res = check_domain_pair(
								&domains,
								measured,
								observer,
								opts.threads,
							);
							// If both sides share one mask inside a single L3
							// domain, also explain that the mask itself cannot
							// separate measured and observer.
							match res {
								Err(mut errs) if measured == observer => {
									if let Err(mask_errs) = check_slot_mask(
										&domains,
										measured,
										None,
										None,
										opts.threads,
									) {
										for e in mask_errs {
											if !errs.contains(&e) {
												errs.push(e);
											}
										}
									}
									Err(errs)
								},
								other => other,
							}
						},
						(Some(mask), None) => check_slot_mask(
							&domains,
							mask,
							None,
							None,
							opts.threads,
						),
						(None, _) => Err(vec![
							"cannot read process affinity from /proc/self/status; pass --mask <cpulist> or --measured/--observer"
								.into(),
						]),
					}
				},
			}
		};

		Ok(DomainPreflightReport {
			domains,
			domain_lines,
			outcome,
		})
	}

	/// The L3 preflight of a benchmark command (`check`, `route`, `blocks`).
	///
	/// Unlike [`run_domain_preflight`], which can judge a hypothetical
	/// placement, this validates the placement that runs: the measured CPUs are
	/// the process affinity (`with_team` places the team inside it), so
	/// `--mask`, and a `--measured` that differs from the affinity, are
	/// refused. The observer is `--observer` or the parent's affinity; when
	/// neither is known the command is refused. Both sides are resolved once
	/// and passed directly to [`check_domain_pair`], never falling back to
	/// standalone hypothetical placement.
	pub fn run_bench_domain_preflight(
		paths: &SysPaths,
		opts: &DomainOpts,
	) -> Result<DomainPreflightReport, String> {
		run_bench_domain_preflight_with(paths, opts, read_proc_status)
	}

	fn run_bench_domain_preflight_with<F>(
		paths: &SysPaths,
		opts: &DomainOpts,
		mut read_status: F,
	) -> Result<DomainPreflightReport, String>
	where
		F: FnMut(&Path, &str) -> Result<Option<ProcStatus>, String>,
	{
		let self_status = read_status(&paths.proc_dir, "self")?;
		let affinity =
			self_status.as_ref().and_then(|s| s.cpus_allowed.as_deref());
		let measured_opt =
			opts.measured.as_deref().map(parse_cpu_list).transpose()?;
		let observer_opt = match opts.observer.as_deref() {
			Some(spec) => Some(parse_cpu_list(spec)?),
			None => parent_cpus_allowed_with(
				&paths.proc_dir,
				self_status.as_ref(),
				&mut read_status,
			)?,
		};

		let mut violations = Vec::new();
		if opts.mask.is_some() {
			violations.push(
				"--mask describes a hypothetical placement; benchmark commands measure on the process affinity (use it with standalone --domain)"
					.into(),
			);
		}
		if affinity.is_none() {
			violations.push(
				"cannot read the measured CPUs (process affinity) from /proc/self/status"
					.into(),
			);
		}
		if let (Some(measured), Some(affinity)) =
			(measured_opt.as_deref(), affinity)
		{
			if measured != affinity {
				violations.push(format!(
					"--measured {} conflicts with the process affinity {}; benchmark commands measure on the process affinity",
					format_cpu_list(measured),
					format_cpu_list(affinity)
				));
			}
		}
		if observer_opt.is_none() {
			violations.push(
				"cannot determine observer CPUs from the parent process's affinity; pass --observer <cpulist>"
					.into(),
			);
		}

		let domains = discover_l3_domains(&paths.cpu_sysfs)?;
		let domain_lines = domains.iter().map(L3Domain::format_line).collect();

		let outcome = match (affinity, observer_opt.as_deref()) {
			(Some(measured), Some(observer)) => {
				match check_domain_pair(
					&domains,
					measured,
					observer,
					opts.threads,
				) {
					Ok(summary) if violations.is_empty() => Ok(summary),
					Ok(_) => Err(violations),
					Err(errs) => {
						violations.extend(errs);
						Err(violations)
					},
				}
			},
			_ => Err(violations),
		};

		Ok(DomainPreflightReport {
			domains,
			domain_lines,
			outcome,
		})
	}

	#[derive(Clone, Debug, PartialEq)]
	pub struct RoutePreflightReport {
		pub host: HostState,
		pub domain_lines: Vec<String>,
	}

	/// Formats a multi-line refusal message combining all preflight violations.
	pub fn format_refusal(header: &str, violations: &[String]) -> String {
		let mut out = format!("{header}:");
		for v in violations {
			let _ = write!(out, "\n  - {v}");
		}
		out
	}

	/// Runs the full preflight required before `check` or `route` emits rows:
	/// always validates host state (boost, governor, loadavg), and validates
	/// L3 domain isolation when `--domain` or any domain selector flag is set.
	pub fn run_route_preflight(
		paths: &SysPaths,
		opts: &Opts,
	) -> Result<RoutePreflightReport, String> {
		let mut violations = Vec::new();

		// The governors of the CPUs that run, whatever the selectors name.
		let measured_for_gov = match read_proc_status(&paths.proc_dir, "self") {
			Ok(Some(st)) => st.cpus_allowed,
			Ok(None) => None,
			Err(e) => {
				violations.push(e);
				None
			},
		};

		let host_res =
			check_host_state(paths, measured_for_gov.as_deref(), MAX_LOADAVG);
		let host = match host_res {
			Ok(h) => Some(h),
			Err(mut errs) => {
				violations.append(&mut errs);
				None
			},
		};

		let mut domain_lines = Vec::new();
		if opts.wants_domain_check() {
			match run_bench_domain_preflight(paths, &opts.domain) {
				Ok(rep) => match rep.into_lines() {
					Ok(lines) => domain_lines = lines,
					Err(mut errs) => violations.append(&mut errs),
				},
				Err(e) => violations.push(e),
			}
		}

		if !violations.is_empty() {
			return Err(format_refusal(
				"refusing to run: host state invalidates benchmark rows",
				&violations,
			));
		}

		Ok(RoutePreflightReport {
			host: host.expect("host checked above"),
			domain_lines,
		})
	}

	#[cfg(test)]
	mod tests {
		use super::*;
		use std::sync::atomic::{AtomicU64, Ordering};

		static NEXT_ID: AtomicU64 = AtomicU64::new(0);

		struct TempDir {
			path: PathBuf,
		}

		impl TempDir {
			fn new(tag: &str) -> Self {
				let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
				let path = std::env::temp_dir().join(format!(
					"colmat-llt-route-bench-{tag}-{}-{id}",
					std::process::id()
				));
				let _ = fs::remove_dir_all(&path);
				fs::create_dir_all(&path).expect("create temp dir");
				Self { path }
			}

			fn paths(&self) -> SysPaths {
				SysPaths::under(&self.path)
			}

			fn write(&self, rel: &str, content: &str) {
				let full = self.path.join(rel);
				if let Some(parent) = full.parent() {
					fs::create_dir_all(parent).expect("create parent dirs");
				}
				fs::write(full, content).expect("write fake file");
			}

			/// Populates a fake Ryzen AI 9 HX 470 topology:
			/// cpu0-3 -> 16 MiB (16384K), cpu4-11 -> 8 MiB (8192K).
			fn populate_ryzen_hx_470(&self) {
				for cpu in 0..=3 {
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/level"
						),
						"3\n",
					);
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/type"
						),
						"Unified\n",
					);
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/size"
						),
						"16384K\n",
					);
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
						),
						"0-3\n",
					);
					// Also include L1/L2 entries to ensure only level 3 is read.
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index0/level"
						),
						"1\n",
					);
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index2/level"
						),
						"2\n",
					);
				}
				for cpu in 4..=11 {
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/level"
						),
						"3\n",
					);
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/type"
						),
						"Unified\n",
					);
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/size"
						),
						"8192K\n",
					);
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
						),
						"4-11\n",
					);
				}
			}

			fn set_governors(&self, cpus: &[usize], gov: &str) {
				for &cpu in cpus {
					self.write(
						&format!(
							"sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"
						),
						&format!("{gov}\n"),
					);
				}
			}

			fn set_proc_status(
				&self,
				pid: &str,
				ppid: u32,
				cpus_allowed: &str,
			) {
				self.write(
					&format!("proc/{pid}/status"),
					&format!(
						"Name:\tllt_route_bench\nPPid:\t{ppid}\nCpus_allowed_list:\t{cpus_allowed}\n"
					),
				);
			}
		}

		impl Drop for TempDir {
			fn drop(&mut self) {
				let _ = fs::remove_dir_all(&self.path);
			}
		}

		fn args(s: &str) -> Vec<String> {
			let mut v = vec!["llt_route_bench".to_string()];
			v.extend(s.split_whitespace().map(String::from));
			v
		}

		#[test]
		fn live_paths_point_to_linux_sysfs_and_proc() {
			let live = SysPaths::live();
			assert_eq!(
				live.cpu_sysfs,
				PathBuf::from("/sys/devices/system/cpu")
			);
			assert_eq!(live.proc_dir, PathBuf::from("/proc"));
		}

		#[test]
		fn parse_and_format_cpu_lists() {
			assert_eq!(parse_cpu_list("0").unwrap(), vec![0]);
			assert_eq!(parse_cpu_list("0-3").unwrap(), vec![0, 1, 2, 3]);
			assert_eq!(
				parse_cpu_list("4-11").unwrap(),
				vec![4, 5, 6, 7, 8, 9, 10, 11]
			);
			assert_eq!(
				parse_cpu_list("0-3,12-15").unwrap(),
				vec![0, 1, 2, 3, 12, 13, 14, 15]
			);
			assert_eq!(parse_cpu_list(" 4, 2-3, 4 ").unwrap(), vec![2, 3, 4]);
			assert_eq!(format_cpu_list(&[0]), "0");
			assert_eq!(format_cpu_list(&[0, 1, 2, 3]), "0-3");
			assert_eq!(
				format_cpu_list(&[0, 1, 2, 3, 12, 13, 14, 15]),
				"0-3,12-15"
			);
			assert_eq!(format_cpu_list(&[0, 2, 3, 4, 7]), "0,2-4,7");
			assert_eq!(format_cpu_list(&[]), "");

			for bad in ["", "   ", "5-3", "0,", ",1", "a-b", "1-2-3", "-1"] {
				assert!(
					parse_cpu_list(bad).is_err(),
					"expected error for \"{bad}\""
				);
			}
		}

		#[test]
		fn parse_and_format_cache_sizes() {
			assert_eq!(
				parse_cache_size_bytes("16384K").unwrap(),
				16 * 1024 * 1024
			);
			assert_eq!(
				format_cache_size(parse_cache_size_bytes("16384K").unwrap()),
				"16 MiB"
			);
			assert_eq!(
				format_cache_size(parse_cache_size_bytes("8192K").unwrap()),
				"8 MiB"
			);
			assert_eq!(
				format_cache_size(parse_cache_size_bytes("512K").unwrap()),
				"512 KiB"
			);
			assert_eq!(
				format_cache_size(parse_cache_size_bytes("24M").unwrap()),
				"24 MiB"
			);
			assert_eq!(
				format_cache_size(parse_cache_size_bytes("1G").unwrap()),
				"1024 MiB"
			);
			assert_eq!(format_cache_size(777), "777 B");
			assert!(parse_cache_size_bytes("").is_err());
			assert!(parse_cache_size_bytes("abcK").is_err());
		}

		#[test]
		fn host_state_accepts_quiet_amd_and_intel_hosts() {
			let d = TempDir::new("quiet-amd");
			d.write("sys/devices/system/cpu/cpufreq/boost", "0\n");
			d.set_governors(&[0, 1, 2, 3], "performance");
			d.write("proc/loadavg", "0.12 0.08 0.05 1/412 12345\n");

			let st =
				check_host_state(&d.paths(), Some(&[0, 1, 2, 3]), MAX_LOADAVG)
					.unwrap();
			assert_eq!(
				st,
				HostState {
					boost: BoostState::AmdBoostOff,
					governor: GovernorSummary::Performance,
					loadavg_1m: Some(0.12),
				}
			);
			assert_eq!(
				st.format_host_suffix(),
				" boost=0 governor=performance loadavg_1m=0.12"
			);

			let intel = TempDir::new("quiet-intel");
			intel.write("sys/devices/system/cpu/intel_pstate/no_turbo", "1\n");
			intel.set_governors(&[0, 1], "performance");
			intel.write("proc/loadavg", "0.50 0.40 0.30 1/200 99\n");
			let st2 =
				check_host_state(&intel.paths(), Some(&[0, 1]), MAX_LOADAVG)
					.unwrap();
			assert_eq!(st2.boost, BoostState::IntelNoTurboOn);
			assert_eq!(st2.governor, GovernorSummary::Performance);
			assert_eq!(st2.loadavg_1m, Some(0.50));
			assert_eq!(
				st2.format_host_suffix(),
				" boost=no_turbo:1 governor=performance loadavg_1m=0.50"
			);

			let both = TempDir::new("quiet-both");
			both.write("sys/devices/system/cpu/cpufreq/boost", "0\n");
			both.write("sys/devices/system/cpu/intel_pstate/no_turbo", "1\n");
			let st3 = check_host_state(&both.paths(), Some(&[0]), MAX_LOADAVG)
				.unwrap();
			assert_eq!(st3.boost, BoostState::BothOff);
			assert_eq!(st3.governor, GovernorSummary::Unavailable);
			assert_eq!(st3.loadavg_1m, None);
			assert_eq!(
				st3.format_host_suffix(),
				" boost=0,no_turbo:1 governor=unavailable loadavg_1m=unavailable"
			);
		}

		#[test]
		fn host_state_refuses_boost_enabled_or_missing_or_garbage() {
			// AMD cpufreq/boost = 1 (the exact evo failure)
			let d = TempDir::new("amd-boost-1");
			d.write("sys/devices/system/cpu/cpufreq/boost", "1\n");
			d.set_governors(&[0], "performance");
			d.write("proc/loadavg", "0.05 0.05 0.05 1/100 1\n");
			let errs = check_host_state(&d.paths(), Some(&[0]), MAX_LOADAVG)
				.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(errs[0].contains("cpufreq/boost = 1"), "{}", errs[0]);

			// Intel intel_pstate/no_turbo = 0
			let intel = TempDir::new("intel-turbo-0");
			intel.write("sys/devices/system/cpu/intel_pstate/no_turbo", "0\n");
			let errs =
				check_host_state(&intel.paths(), Some(&[0]), MAX_LOADAVG)
					.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(
				errs[0].contains("intel_pstate/no_turbo = 0"),
				"{}",
				errs[0]
			);

			// Unexpected boost string fails closed
			let bad = TempDir::new("boost-garbage");
			bad.write("sys/devices/system/cpu/cpufreq/boost", "auto\n");
			let errs = check_host_state(&bad.paths(), Some(&[0]), MAX_LOADAVG)
				.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(errs[0].contains("\"auto\""), "{}", errs[0]);

			// Neither boost file exists -> fail closed
			let missing = TempDir::new("boost-missing");
			fs::create_dir_all(missing.path.join("sys/devices/system/cpu"))
				.unwrap();
			let errs =
				check_host_state(&missing.paths(), Some(&[0]), MAX_LOADAVG)
					.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(
				errs[0].contains("cannot verify CPU boost state"),
				"{}",
				errs[0]
			);
		}

		#[test]
		fn host_state_refuses_bad_governor_and_high_loadavg_together() {
			let d = TempDir::new("all-bad");
			d.write("sys/devices/system/cpu/cpufreq/boost", "1\n");
			d.set_governors(&[4], "performance");
			d.set_governors(&[5], "powersave");
			d.set_governors(&[6], "schedutil");
			d.write("proc/loadavg", "1.02 1.15 1.10 2/380 9999\n");

			let errs =
				check_host_state(&d.paths(), Some(&[4, 5, 6]), MAX_LOADAVG)
					.unwrap_err();
			assert_eq!(errs.len(), 3, "{errs:?}");
			assert!(errs[0].contains("cpufreq/boost = 1"), "{}", errs[0]);
			assert!(
				errs[1].contains("cpu5=powersave")
					&& errs[1].contains("cpu6=schedutil")
					&& !errs[1].contains("cpu4"),
				"{}",
				errs[1]
			);
			assert!(errs[2].contains("1-minute loadavg = 1.02"), "{}", errs[2]);

			// Just above boundary (0.51 > 0.50) is rejected; unparseable too.
			let edge = TempDir::new("load-edge");
			edge.write("sys/devices/system/cpu/cpufreq/boost", "0\n");
			edge.write("proc/loadavg", "0.51 0.10 0.05 1/100 1\n");
			let errs = check_host_state(&edge.paths(), Some(&[0]), MAX_LOADAVG)
				.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(errs[0].contains("0.51"), "{}", errs[0]);

			edge.write("proc/loadavg", "NaN 0.0 0.0 1/1 1\n");
			let errs = check_host_state(&edge.paths(), Some(&[0]), MAX_LOADAVG)
				.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(
				errs[0].contains("cannot parse 1-minute loadavg"),
				"{}",
				errs[0]
			);
		}

		#[test]
		fn ryzen_hx_470_l3_domains_and_mask_4_11_preflight() {
			let d = TempDir::new("ryzen-hx470");
			d.populate_ryzen_hx_470();
			let paths = d.paths();

			let domains = discover_l3_domains(&paths.cpu_sysfs).unwrap();
			assert_eq!(
				domains,
				vec![
					L3Domain {
						id: 0,
						cpus: vec![0, 1, 2, 3],
						size_bytes: Some(16 * 1024 * 1024),
					},
					L3Domain {
						id: 1,
						cpus: vec![4, 5, 6, 7, 8, 9, 10, 11],
						size_bytes: Some(8 * 1024 * 1024),
					},
				]
			);
			assert_eq!(
				domains[0].format_line(),
				"l3_domain id=0 cpus=0-3 size=16 MiB"
			);
			assert_eq!(
				domains[1].format_line(),
				"l3_domain id=1 cpus=4-11 size=8 MiB"
			);

			// Mask 4-11 lies inside one L3 domain -> observer outside impossible.
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					mask: Some("4-11".into()),
					..DomainOpts::default()
				},
			)
			.unwrap();
			assert_eq!(
				rep.domain_lines,
				vec![
					"l3_domain id=0 cpus=0-3 size=16 MiB",
					"l3_domain id=1 cpus=4-11 size=8 MiB",
				]
			);
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(
				errs[0].contains("mask 4-11 lies within a single L3 domain 1"),
				"{}",
				errs[0]
			);

			// Measured 4-7 with observer 8-11 share domain 1 -> error.
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					measured: Some("4-7".into()),
					observer: Some("8-11".into()),
					threads: Some(4),
					..DomainOpts::default()
				},
			)
			.unwrap();
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(
				errs[0].contains("measured CPUs 4-7 and observer CPUs 8-11 share L3 domain 1 (cpus=4-11, 8 MiB)"),
				"{}",
				errs[0]
			);

			// Conforming setup: measured 0-3 (domain 0, 16 MiB), observer 8-11 (domain 1, 8 MiB).
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					measured: Some("0-3".into()),
					observer: Some("8-11".into()),
					threads: Some(4),
					..DomainOpts::default()
				},
			)
			.unwrap();
			assert_eq!(
				rep.outcome.unwrap(),
				"domain_check measured=0-3 measured_domain=0 observer=8-11 observer_domains=1 status=ok"
			);

			// Observer 0-11 overlaps measured domain 0 -> error.
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					measured: Some("0-3".into()),
					observer: Some("0-11".into()),
					..DomainOpts::default()
				},
			)
			.unwrap();
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(errs[0].contains("share L3 domain 0"), "{}", errs[0]);

			// Measured 2-5 spans both domains and overlaps observer 8-11 -> both errors reported.
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					measured: Some("2-5".into()),
					observer: Some("8-11".into()),
					..DomainOpts::default()
				},
			)
			.unwrap();
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 2, "{errs:?}");
			assert!(
				errs[0].contains("span multiple L3 domains"),
				"{}",
				errs[0]
			);
			assert!(errs[1].contains("share L3 domain 1"), "{}", errs[1]);

			// Full host mask 0-11 spans 2 domains -> valid slot mask.
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					mask: Some("0-11".into()),
					threads: Some(4),
					..DomainOpts::default()
				},
			)
			.unwrap();
			assert_eq!(
				rep.outcome.unwrap(),
				"domain_check mask=0-11 domains=0,1 status=ok"
			);

			// Mask 0-11 with measured 0-3 leaves observer candidates 4-11.
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					mask: Some("0-11".into()),
					measured: Some("0-3".into()),
					threads: Some(4),
					..DomainOpts::default()
				},
			)
			.unwrap();
			assert_eq!(
				rep.outcome.unwrap(),
				"domain_check mask=0-11 measured=0-3 measured_domain=0 observer_candidates=4-11 status=ok"
			);

			// Mask 4-11 with measured 4-7 leaves no observer outside domain 1.
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					mask: Some("4-11".into()),
					measured: Some("4-7".into()),
					..DomainOpts::default()
				},
			)
			.unwrap();
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 1);
			assert!(
				errs[0].contains("has no observer CPU outside measured L3"),
				"{}",
				errs[0]
			);
		}

		#[test]
		fn domain_preflight_reads_self_and_parent_affinity_from_proc() {
			let d = TempDir::new("proc-affinity");
			d.populate_ryzen_hx_470();
			let paths = d.paths();

			// Worker slot pinned to 4-11 (both process and parent on 4-11).
			d.set_proc_status("self", 42, "4-11");
			d.set_proc_status("42", 1, "4-11");
			let rep =
				run_domain_preflight(&paths, &DomainOpts::default()).unwrap();
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 2, "{errs:?}");
			assert!(errs[0].contains("share L3 domain 1"), "{}", errs[0]);
			assert!(
				errs[1].contains("mask 4-11 lies within a single L3 domain 1"),
				"{}",
				errs[1]
			);

			// Conforming invocation: `taskset -c 0-3` from observer shell on 8-11.
			d.set_proc_status("self", 42, "0-3");
			d.set_proc_status("42", 1, "8-11");
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					threads: Some(4),
					..DomainOpts::default()
				},
			)
			.unwrap();
			assert_eq!(
				rep.outcome.unwrap(),
				"domain_check measured=0-3 measured_domain=0 observer=8-11 observer_domains=1 status=ok"
			);

			// Explicit --observer overrides parent mask.
			d.set_proc_status("42", 1, "0-11");
			let rep = run_domain_preflight(
				&paths,
				&DomainOpts {
					observer: Some("8-11".into()),
					threads: Some(4),
					..DomainOpts::default()
				},
			)
			.unwrap();
			assert_eq!(
				rep.outcome.unwrap(),
				"domain_check measured=0-3 measured_domain=0 observer=8-11 observer_domains=1 status=ok"
			);
		}

		#[test]
		fn smt_noncontiguous_single_domain_and_corrupt_sysfs() {
			// Non-contiguous SMT siblings: 0-3,12-15 (16 MiB) and 4-11,16-23 (8 MiB).
			let smt = TempDir::new("smt");
			for cpu in [0, 1, 2, 3, 12, 13, 14, 15] {
				smt.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/level"
					),
					"3\n",
				);
				smt.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/size"
					),
					"16384K\n",
				);
				smt.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
					),
					"0-3,12-15\n",
				);
			}
			for cpu in
				[4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23]
			{
				smt.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/level"
					),
					"3\n",
				);
				smt.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/size"
					),
					"8192K\n",
				);
				smt.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
					),
					"4-11,16-23\n",
				);
			}
			let domains = discover_l3_domains(&smt.paths().cpu_sysfs).unwrap();
			assert_eq!(domains.len(), 2);
			// Observer on SMT sibling 12 shares domain 0 with measured 0-3.
			assert!(
				check_domain_pair(&domains, &[0, 1, 2, 3], &[12], Some(4))
					.is_err()
			);
			// Observer on 16-23 sits in domain 1 -> ok.
			assert!(
				check_domain_pair(
					&domains,
					&[0, 1, 2, 3],
					&[16, 17, 18, 19, 20, 21, 22, 23],
					Some(4)
				)
				.is_ok()
			);

			// Single-domain host (0-7): no valid observer outside L3 exists.
			let single = TempDir::new("single-l3");
			for cpu in 0..=7 {
				single.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/level"
					),
					"3\n",
				);
				single.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/size"
					),
					"16384K\n",
				);
				single.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
					),
					"0-7\n",
				);
			}
			let domains =
				discover_l3_domains(&single.paths().cpu_sysfs).unwrap();
			assert_eq!(domains.len(), 1);
			assert!(
				check_slot_mask(
					&domains,
					&[0, 1, 2, 3, 4, 5, 6, 7],
					None,
					None,
					None
				)
				.is_err()
			);

			// Overlapping L3 topology is rejected.
			let bad = TempDir::new("overlap");
			for (cpu, list) in [(0, "0-3"), (2, "2-5")] {
				bad.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/level"
					),
					"3\n",
				);
				bad.write(
					&format!(
						"sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
					),
					list,
				);
			}
			let err = discover_l3_domains(&bad.paths().cpu_sysfs).unwrap_err();
			assert!(err.contains("overlapping L3 domains"), "{err}");
		}

		#[test]
		fn route_preflight_end_to_end_refuses_dirty_and_accepts_clean() {
			let d = TempDir::new("route-e2e");
			d.populate_ryzen_hx_470();
			let paths = d.paths();

			// Dirty evo state: boost=1, loadavg=1.02, measured=4-7, observer=4-11.
			d.write("sys/devices/system/cpu/cpufreq/boost", "1\n");
			d.set_governors(&[4, 5, 6, 7], "performance");
			d.write("proc/loadavg", "1.02 1.15 1.10 2/380 9999\n");
			d.set_proc_status("self", 99, "4-7");
			d.set_proc_status("99", 1, "4-11");

			let Command::Route(opts) =
				parse_cli(&args("route 4 --domain")).unwrap()
			else {
				panic!("expected Route");
			};
			let err = run_route_preflight(&paths, &opts).unwrap_err();
			assert!(err.contains("cpufreq/boost = 1"), "{err}");
			assert!(err.contains("1-minute loadavg = 1.02"), "{err}");
			assert!(err.contains("share L3 domain 1"), "{err}");
			assert!(
				err.contains("discovered L3 domains: domain 0 (cpus=0-3, 16 MiB); domain 1 (cpus=4-11, 8 MiB)"),
				"{err}"
			);

			// Clean conforming state: boost=0, governor=performance, loadavg=0.08,
			// measured=0-3 (domain 0), observer=8-11 (domain 1).
			d.write("sys/devices/system/cpu/cpufreq/boost", "0\n");
			d.set_governors(&[0, 1, 2, 3], "performance");
			d.write("proc/loadavg", "0.08 0.06 0.04 1/300 500\n");
			d.set_proc_status("self", 99, "0-3");
			d.set_proc_status("99", 1, "8-11");

			let rep = run_route_preflight(&paths, &opts).unwrap();
			assert_eq!(rep.host.boost, BoostState::AmdBoostOff);
			assert_eq!(rep.host.governor, GovernorSummary::Performance);
			assert_eq!(rep.host.loadavg_1m, Some(0.08));
			assert_eq!(
				rep.domain_lines,
				vec![
					"l3_domain id=0 cpus=0-3 size=16 MiB",
					"l3_domain id=1 cpus=4-11 size=8 MiB",
					"domain_check measured=0-3 measured_domain=0 observer=8-11 observer_domains=1 status=ok",
				]
			);

			// Too few measured CPUs for requested threads=4 -> error.
			d.set_proc_status("self", 99, "0-1");
			let err = run_route_preflight(&paths, &opts).unwrap_err();
			assert!(
				err.contains(
					"provide 2 CPU(s), fewer than requested threads=4"
				),
				"{err}"
			);
		}

		#[test]
		fn bench_preflight_validates_the_cpus_that_run() {
			let d = TempDir::new("bench-affinity");
			d.populate_ryzen_hx_470();
			d.write("sys/devices/system/cpu/cpufreq/boost", "0\n");
			d.set_governors(&[0, 1, 2, 3], "performance");
			d.set_governors(&[4, 5, 6, 7], "powersave");
			d.set_proc_status("self", 99, "4-7");
			d.set_proc_status("99", 1, "8-11");
			let run = |cmd: &str| {
				let Command::Route(opts) = parse_cli(&args(cmd)).unwrap()
				else {
					panic!("expected Route");
				};
				run_route_preflight(&d.paths(), &opts)
			};

			// `taskset -c 4-7` with `--measured 0-3`: the selector must not
			// move the governor or L3 checks off the CPUs that run.
			let err = run("route 4 --domain --measured 0-3 --observer 8-11")
				.unwrap_err();
			assert!(
				err.contains(
					"--measured 0-3 conflicts with the process affinity 4-7"
				),
				"{err}"
			);
			assert!(err.contains("cpu4=powersave"), "{err}");
			assert!(
				err.contains("measured CPUs 4-7 and observer CPUs 8-11 share"),
				"{err}"
			);

			// A broad `--mask` must not stand in for the actual placement.
			let err = run("route 4 --domain --mask 0-11").unwrap_err();
			assert!(err.contains("--mask describes a hypothetical"), "{err}");
			assert!(
				err.contains("measured CPUs 4-7 and observer CPUs 8-11 share"),
				"{err}"
			);

			// A `--measured` equal to the affinity does not conflict.
			d.set_governors(&[0, 1, 2, 3], "performance");
			d.set_proc_status("self", 99, "0-3");
			run("route 4 --measured 0-3 --observer 8-11").unwrap();
		}

		#[test]
		fn bench_preflight_requires_observer_without_parent_affinity() {
			let d = TempDir::new("bench-no-parent");
			d.populate_ryzen_hx_470();
			// The mask spans both L3 domains and `proc/99/status` is missing.
			d.set_proc_status("self", 99, "2-5");
			let opts = DomainOpts {
				threads: Some(2),
				..DomainOpts::default()
			};
			let rep = run_bench_domain_preflight(&d.paths(), &opts).unwrap();
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 1, "{errs:?}");
			assert!(errs[0].contains("pass --observer"), "{}", errs[0]);

			// An explicit observer gives the pair check both sides.
			let opts = DomainOpts {
				observer: Some("8-11".into()),
				..opts
			};
			let rep = run_bench_domain_preflight(&d.paths(), &opts).unwrap();
			let errs = rep.outcome.unwrap_err();
			assert!(errs[0].contains("span multiple L3"), "{}", errs[0]);

			d.set_proc_status("self", 99, "0-3");
			let rep = run_bench_domain_preflight(&d.paths(), &opts).unwrap();
			assert!(rep.outcome.is_ok(), "{:?}", rep.outcome);
		}

		#[test]
		fn bench_preflight_retains_observer_when_parent_disappears_after_read()
		{
			let d = TempDir::new("bench-parent-disappears");
			d.populate_ryzen_hx_470();
			let paths = d.paths();

			// Cross-domain self affinity `2-5` with 2 threads: if the parent
			// exits right after the first read, benchmark preflight must still
			// validate the retained pair via `check_domain_pair` and never
			// fall back to standalone `check_slot_mask` (which would accept
			// `2-5` for 2 threads).
			d.set_proc_status("self", 99, "2-5");
			d.set_proc_status("99", 1, "8-11");
			let opts = DomainOpts {
				threads: Some(2),
				..DomainOpts::default()
			};
			let mut parent_reads = 0usize;
			let rep = run_bench_domain_preflight_with(
				&paths,
				&opts,
				|proc_dir, pid| {
					let res = read_proc_status(proc_dir, pid);
					if pid == "99" {
						parent_reads += 1;
						let _ =
							fs::remove_file(proc_dir.join(pid).join("status"));
					}
					res
				},
			)
			.unwrap();
			assert_eq!(parent_reads, 1, "parent status must be read once");
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 2, "{errs:?}");
			assert!(
				errs[0].contains("span multiple L3 domains"),
				"{}",
				errs[0]
			);
			assert!(errs[1].contains("share L3 domain 1"), "{}", errs[1]);

			// Conforming pair (`0-3` vs `8-11`) also succeeds without a second
			// read when the parent exits right after the first read.
			d.set_proc_status("self", 99, "0-3");
			d.set_proc_status("99", 1, "8-11");
			let opts4 = DomainOpts {
				threads: Some(4),
				..DomainOpts::default()
			};
			let mut parent_reads = 0usize;
			let rep = run_bench_domain_preflight_with(
				&paths,
				&opts4,
				|proc_dir, pid| {
					let res = read_proc_status(proc_dir, pid);
					if pid == "99" {
						parent_reads += 1;
						let _ =
							fs::remove_file(proc_dir.join(pid).join("status"));
					}
					res
				},
			)
			.unwrap();
			assert_eq!(parent_reads, 1, "parent status must be read once");
			assert_eq!(
				rep.outcome.unwrap(),
				"domain_check measured=0-3 measured_domain=0 observer=8-11 observer_domains=1 status=ok"
			);

			// Once the parent is already gone, `2-5` with 2 threads is still
			// refused (never accepted by hypothetical slot fallback).
			d.set_proc_status("self", 99, "2-5");
			let rep = run_bench_domain_preflight(&paths, &opts).unwrap();
			let errs = rep.outcome.unwrap_err();
			assert_eq!(errs.len(), 1, "{errs:?}");
			assert!(errs[0].contains("pass --observer"), "{}", errs[0]);
		}

		#[test]
		fn host_state_fails_closed_on_unreadable_files() {
			// A regular file where the cpu directory belongs: the `cpu*` listing
			// fails, and must not pass as "no governor files".
			let d = TempDir::new("unlistable-cpus");
			d.write("sys/devices/system/cpu", "not a directory\n");
			let paths = d.paths();
			let errs = check_host_state(&paths, None, MAX_LOADAVG).unwrap_err();
			let listing =
				format!("cannot read {}: ", paths.cpu_sysfs.display());
			assert!(errs.iter().any(|e| e.starts_with(&listing)), "{errs:?}");

			// Directories where the governor and loadavg files belong exist but
			// cannot be read as files.
			let d = TempDir::new("unreadable-files");
			d.write("sys/devices/system/cpu/cpufreq/boost", "0\n");
			d.write(
				"sys/devices/system/cpu/cpu0/cpufreq/scaling_governor/x",
				"",
			);
			d.write("proc/loadavg/x", "");
			let errs = check_host_state(&d.paths(), Some(&[0]), MAX_LOADAVG)
				.unwrap_err();
			assert_eq!(errs.len(), 2, "{errs:?}");
			assert!(errs[0].contains("scaling_governor"), "{}", errs[0]);
			assert!(errs[1].contains("loadavg"), "{}", errs[1]);
		}

		#[test]
		fn domain_report_has_stdout_lines_only_when_accepted() {
			let d = TempDir::new("report-lines");
			d.populate_ryzen_hx_470();
			let report = |mask: &str| {
				let opts = DomainOpts {
					mask: Some(mask.into()),
					..DomainOpts::default()
				};
				run_domain_preflight(&d.paths(), &opts).unwrap()
			};

			let lines = report("0-11").into_lines().unwrap();
			assert_eq!(lines.len(), 3, "{lines:?}");
			assert!(lines[2].ends_with("status=ok"), "{}", lines[2]);

			let errs = report("4-11").into_lines().unwrap_err();
			assert!(errs[0].contains("within a single L3"), "{}", errs[0]);
			assert!(
				errs.last().unwrap().starts_with("discovered L3 domains: "),
				"{errs:?}"
			);
		}

		#[test]
		fn cli_parsing_handles_all_subcommands_and_errors() {
			assert_eq!(
				parse_cli(&args("--domain")).unwrap(),
				Command::Domain(DomainOpts::default())
			);
			assert_eq!(
				parse_cli(&args("--domain 4-11")).unwrap(),
				Command::Domain(DomainOpts {
					mask: Some("4-11".into()),
					..DomainOpts::default()
				})
			);
			assert_eq!(
				parse_cli(&args(
					"--domain --measured 0-3 --observer 8-11 --threads 4"
				))
				.unwrap(),
				Command::Domain(DomainOpts {
					mask: None,
					measured: Some("0-3".into()),
					observer: Some("8-11".into()),
					threads: Some(4),
				})
			);

			let Command::Route(o) = parse_cli(&args(
				"route 4 --reps 5 --warmup 1 --n 512,1024 --bs 32,64 --domain --observer 8-11",
			))
			.unwrap() else {
				panic!("expected Route");
			};
			assert_eq!(o.threads, 4);
			assert_eq!(o.reps, 5);
			assert_eq!(o.warmup, 1);
			assert_eq!(o.n, vec![512, 1024]);
			assert_eq!(o.bs, vec![32, 64]);
			assert!(o.domain_preflight);
			assert!(o.wants_domain_check());
			assert_eq!(o.domain.observer.as_deref(), Some("8-11"));

			let Command::Check(c) =
				parse_cli(&args("check 1 --observer 8-11")).unwrap()
			else {
				panic!("expected Check");
			};
			assert_eq!(c.threads, 1);
			assert!(!c.domain_preflight);
			assert!(c.wants_domain_check());

			let Command::Blocks(b) = parse_cli(&args("blocks 2")).unwrap()
			else {
				panic!("expected Blocks");
			};
			assert_eq!(b.threads, 2);
			assert_eq!(b.reps, 11);
			assert!(!b.wants_domain_check());

			for bad in [
				"",
				"unknown 1",
				"route 0",
				"route 4 --reps",
				"route 4 --bogus 1",
				"--domain --mask 0-3 --mask 4-11",
				"--domain --observer",
			] {
				assert!(
					parse_cli(&args(bad)).is_err(),
					"expected CLI parse error for \"{bad}\""
				);
			}
		}

		#[test]
		#[ignore = "reads live Linux sysfs/procfs host state"]
		fn live_host_preflight_smoke() {
			let paths = SysPaths::live();
			let domains = discover_l3_domains(&paths.cpu_sysfs)
				.expect("discover live L3 domains");
			assert!(!domains.is_empty());
			let _ = check_host_state(&paths, None, MAX_LOADAVG);
		}
	}
}

#[cfg(all(target_arch = "x86_64", feature = "bench-internals"))]
mod imp {
	use crate::preflight::{
		self, Command, DomainOpts, HostState, Opts, SysPaths,
	};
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

	fn host_line(threads: usize, state: Option<&HostState>) {
		let cpu = std::fs::read_to_string("/proc/cpuinfo")
			.ok()
			.and_then(|s| {
				s.lines().find(|l| l.starts_with("model name")).map(|l| {
					l.split(':').nth(1).unwrap_or("").trim().to_string()
				})
			})
			.unwrap_or_default();
		let suffix =
			state.map(HostState::format_host_suffix).unwrap_or_default();
		println!(
			"host cpu=\"{cpu}\" threads={threads} avx512f={} packed_admitted_by_production={}{suffix}",
			is_x86_feature_detected!("avx512f"),
			llt_packed_admitted_by_production()
		);
	}

	fn domain_cmd(d: &DomainOpts) {
		emit_domain_report(preflight::run_domain_preflight(
			&SysPaths::live(),
			d,
		));
	}

	/// Prints an accepted report; exits `3` on a refusal or an error.
	fn emit_domain_report(
		report: Result<preflight::DomainPreflightReport, String>,
	) {
		match report {
			Ok(rep) => match rep.into_lines() {
				Ok(lines) => {
					for line in lines {
						println!("{line}");
					}
				},
				Err(violations) => {
					eprintln!(
						"llt_route_bench: {}",
						preflight::format_refusal(
							"L3 domain preflight failed",
							&violations
						)
					);
					std::process::exit(3);
				},
			},
			Err(e) => {
				eprintln!("llt_route_bench: {e}");
				std::process::exit(3);
			},
		}
	}

	fn route_cmd(o: &Opts, check_only: bool) {
		let state = match preflight::run_route_preflight(&SysPaths::live(), o) {
			Ok(s) => s,
			Err(e) => {
				eprintln!("llt_route_bench: {e}");
				std::process::exit(3);
			},
		};
		for line in &state.domain_lines {
			println!("{line}");
		}
		host_line(o.threads, Some(&state.host));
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
		if o.wants_domain_check() {
			emit_domain_report(preflight::run_bench_domain_preflight(
				&SysPaths::live(),
				&o.domain,
			));
		}
		host_line(o.threads, None);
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
		match preflight::parse_cli(&args) {
			Ok(Command::Domain(d)) => domain_cmd(&d),
			Ok(Command::Check(o)) => route_cmd(&o, true),
			Ok(Command::Route(o)) => route_cmd(&o, false),
			Ok(Command::Blocks(o)) => blocks_cmd(&o),
			Err(e) => {
				eprintln!("llt_route_bench: {e}");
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

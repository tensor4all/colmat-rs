//! Diagnostic probe for the per-process serial mode (`tensor4all/colmat-rs#50`): time
//! `qr_in_place` on a held `threadteam` team in one process, and record each member's threadteam
//! trace (publish-to-share latency, park/unpark events, busy time) and per-thread Linux `/proc`
//! placement and context switches (`Cpus_allowed_list`, last CPU, CPU ticks, voluntary and
//! involuntary switches, distinct CPUs).
//!
//! # Provenance
//!
//! Ported from `tensor4all/t4a-faer` (archived), branch `fix/team-serial-mode`, commit `df7e803`,
//! file `faer/examples/team_mode_probe.rs`
//! (<https://github.com/tensor4all/t4a-faer/blob/df7e803/faer/examples/team_mode_probe.rs>).
//!
//! Material changes from `df7e803`:
//! - Adapted crate imports from `faer::` to `colmat::`.
//! - Added runtime placement arm selection (`--placement pack|unpinned` or `PROBE_PLACEMENT`),
//!   mapped to `threadteam` 0.7's `.places(&[Places::Threads]).proc_bind(&[ProcBind::Close])`
//!   (equivalent to removed 0.6 `PinStrategy::Pack`) and `.proc_bind(&[ProcBind::Unpinned])`.
//! - Gated `threadteam::trace` behind the `team-trace` Cargo feature (enables `threadteam/trace`)
//!   so default `--examples` and workspace clippy builds succeed without trace instrumentation.
//! - Gated Linux `/proc` reading on `target_os = "linux"` and added unit tests for argument,
//!   CPU-list, `/proc` parsing, and pool placement configuration.
//!
//! # Build & Run
//!
//! Build with `threadteam` event tracing enabled:
//! ```sh
//! cargo build --release -p colmat --example team_mode_probe --features team-trace
//! ```
//!
//! Run the two arms on Linux (example for 16 threads, 512x512, 20 repetitions):
//! ```sh
//! # With explicit placement (threadteam 0.7 equivalent of PinStrategy::Pack):
//! taskset -c <cpus> target/release/examples/team_mode_probe --placement pack 16 512 20
//!
//! # Without explicit placement (unpinned):
//! taskset -c <cpus> target/release/examples/team_mode_probe --placement unpinned 16 512 20
//! ```
//!
//! # Options
//!
//! * `--placement <pack|unpinned>` (or `--placement=<pack|unpinned>`, or env
//!   `PROBE_PLACEMENT=pack|unpinned`; CLI takes precedence, default `unpinned`):
//!   - `pack`: configures `Pool::builder().places(&[Places::Threads]).proc_bind(&[ProcBind::Close])`
//!     (the `threadteam 0.7` equivalent of `PinStrategy::Pack`).
//!   - `unpinned`: configures `Pool::builder().proc_bind(&[ProcBind::Unpinned])` so participants
//!     keep their inherited CPU affinity mask.
//! * Positional arguments: `[width [n [reps]]]` (defaults: `4 512 20`).
//! * `PROBE_PIN=48-63` (or `48,49,..`): legacy manual override (valid only with `unpinned`) that
//!   pins team participant `i` (leader is 0) to CPU `list[i % len]` via `taskset -pc` from a
//!   section on each participant's own thread.
//! * `PROBE_SAMPLE=<cpu>`: spawns a sampler thread pinned to `<cpu>` (outside the measured set)
//!   that reads every thread's state and CPU from `/proc` during each repetition and reports how
//!   often two runnable (`R`) team threads sat on the same CPU. The sampler hands over its counts
//!   at the end of each repetition, before the next one starts, and its own thread is left out of
//!   the per-thread list and of the busy-thread, distinct-CPU and context-switch totals.

#[cfg(any(test, all(target_os = "linux", feature = "threadteam")))]
mod probe {
	use std::fmt;

	#[derive(Clone, Copy, Debug, PartialEq, Eq)]
	pub enum Placement {
		/// `threadteam 0.7` equivalent of `PinStrategy::Pack`:
		/// `.places(&[Places::Threads]).proc_bind(&[ProcBind::Close])`.
		Pack,
		/// No explicit threadteam placement: `.proc_bind(&[ProcBind::Unpinned])`.
		Unpinned,
	}

	impl Placement {
		pub fn parse(s: &str) -> Result<Self, String> {
			match s.to_ascii_lowercase().as_str() {
				"pack" => Ok(Self::Pack),
				"unpinned" | "none" | "no-pack" => Ok(Self::Unpinned),
				other => Err(format!(
					"invalid placement {other:?}: expected 'pack' or 'unpinned'"
				)),
			}
		}

		pub fn as_str(self) -> &'static str {
			match self {
				Self::Pack => "pack",
				Self::Unpinned => "unpinned",
			}
		}

		#[cfg(feature = "threadteam")]
		pub fn apply(
			self,
			builder: threadteam::PoolBuilder,
		) -> threadteam::PoolBuilder {
			match self {
				Self::Pack => builder
					.places(&[threadteam::Places::Threads])
					.proc_bind(&[threadteam::ProcBind::Close]),
				Self::Unpinned => {
					builder.proc_bind(&[threadteam::ProcBind::Unpinned])
				},
			}
		}
	}

	impl fmt::Display for Placement {
		fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
			f.write_str(self.as_str())
		}
	}

	#[derive(Clone, Debug, PartialEq, Eq)]
	pub struct Config {
		pub width: usize,
		pub n: usize,
		pub reps: usize,
		pub placement: Placement,
	}

	pub fn usage() -> &'static str {
		"usage: team_mode_probe [--placement <pack|unpinned>] [width [n [reps]]]\n\
		 env: PROBE_PLACEMENT=<pack|unpinned> PROBE_PIN=<cpu-list> PROBE_SAMPLE=<cpu>"
	}

	pub fn parse_args<I, S>(
		args: I,
		env_placement: Option<&str>,
	) -> Result<Config, String>
	where
		I: IntoIterator<Item = S>,
		S: AsRef<str>,
	{
		let mut placement = match env_placement {
			Some(v) if !v.trim().is_empty() => {
				Some(Placement::parse(v.trim())?)
			},
			_ => None,
		};
		let mut positional = Vec::new();
		let mut iter = args.into_iter();
		while let Some(raw) = iter.next() {
			let arg = raw.as_ref();
			if arg == "--help" || arg == "-h" {
				return Err(usage().to_owned());
			} else if arg == "--placement" {
				let val = iter.next().ok_or_else(|| {
					"missing value after --placement".to_owned()
				})?;
				placement = Some(Placement::parse(val.as_ref())?);
			} else if let Some(val) = arg.strip_prefix("--placement=") {
				placement = Some(Placement::parse(val)?);
			} else if arg.starts_with('-') {
				return Err(format!("unknown option {arg:?}\n{}", usage()));
			} else {
				positional.push(arg.to_owned());
			}
		}

		if positional.len() > 3 {
			return Err(format!(
				"too many positional arguments (expected at most 3: width n reps)\n{}",
				usage()
			));
		}

		let parse_pos =
			|idx: usize, name: &str, default: usize| -> Result<usize, String> {
				let val = match positional.get(idx) {
					Some(s) => s
						.parse::<usize>()
						.map_err(|e| format!("invalid {name} {s:?}: {e}"))?,
					None => default,
				};
				if val == 0 {
					return Err(format!("{name} must be >= 1"));
				}
				Ok(val)
			};

		let width = parse_pos(0, "width", 4)?;
		let n = parse_pos(1, "n", 512)?;
		let reps = parse_pos(2, "reps", 20)?;

		Ok(Config {
			width,
			n,
			reps,
			placement: placement.unwrap_or(Placement::Unpinned),
		})
	}

	pub fn parse_cpu_list(spec: &str) -> Result<Vec<usize>, String> {
		let mut v = Vec::new();
		for part in spec.split(',') {
			let part = part.trim();
			if part.is_empty() {
				return Err(format!("empty CPU range in {spec:?}"));
			}
			if let Some((a, b)) = part.split_once('-') {
				let start: usize = a
					.trim()
					.parse()
					.map_err(|e| format!("invalid CPU id {a:?}: {e}"))?;
				let end: usize = b
					.trim()
					.parse()
					.map_err(|e| format!("invalid CPU id {b:?}: {e}"))?;
				if start > end {
					return Err(format!("descending CPU range {part:?}"));
				}
				v.extend(start..=end);
			} else {
				let cpu: usize = part
					.parse()
					.map_err(|e| format!("invalid CPU id {part:?}: {e}"))?;
				v.push(cpu);
			}
		}
		if v.is_empty() {
			return Err(format!("empty CPU list {spec:?}"));
		}
		Ok(v)
	}

	/// Parsed Linux `/proc/self/task/<tid>/stat` fields: `(state, utime + stime ticks, last_cpu)`.
	pub fn parse_proc_stat(stat: &str) -> Option<(char, u64, i32)> {
		let rparen = stat.rfind(')')?;
		let rest = stat.get(rparen + 2..)?;
		let f: Vec<&str> = rest.split_whitespace().collect();
		// Fields after ")": idx 0 = state (field 3); utime = field 14 -> idx 11;
		// stime = field 15 -> idx 12; processor = field 39 -> idx 36.
		if f.len() <= 36 {
			return None;
		}
		let state = f[0].chars().next()?;
		let ticks = f[11].parse::<u64>().ok()? + f[12].parse::<u64>().ok()?;
		let cpu = f[36].parse::<i32>().ok()?;
		Some((state, ticks, cpu))
	}

	pub fn parse_status_u64(status: &str, key: &str) -> u64 {
		status
			.lines()
			.find(|l| l.starts_with(key))
			.and_then(|l| l.split_whitespace().nth(1))
			.and_then(|v| v.parse().ok())
			.unwrap_or(0)
	}

	pub fn parse_cpus_allowed_list(status: &str) -> Option<String> {
		status
			.lines()
			.find(|l| l.starts_with("Cpus_allowed_list:"))
			.map(str::to_owned)
	}
}

#[cfg(all(target_os = "linux", feature = "threadteam"))]
mod linux_run {
	use super::probe::{
		Placement, parse_args, parse_cpu_list, parse_cpus_allowed_list,
		parse_proc_stat, parse_status_u64,
	};
	use colmat::dyn_stack::{MemBuffer, MemStack};
	use colmat::linalg::qr::no_pivoting::factor as qrf;
	use colmat::utils::team::stats;
	use colmat::{Mat, Par};
	use std::collections::BTreeMap;
	use std::sync::Arc;
	use std::sync::atomic::{AtomicBool, Ordering as O};
	use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
	use std::thread::JoinHandle;

	/// Every thread of this process except `skip` (the sampler, which is not a team thread):
	/// tid -> (utime+stime ticks, last cpu, voluntary, involuntary ctx switches).
	pub fn tasks(skip: Option<u32>) -> BTreeMap<u32, (u64, i32, u64, u64)> {
		let mut m = BTreeMap::new();
		for e in std::fs::read_dir("/proc/self/task").unwrap() {
			let p = e.unwrap().path();
			let tid: u32 =
				p.file_name().unwrap().to_str().unwrap().parse().unwrap();
			if Some(tid) == skip {
				continue;
			}
			let Ok(stat) = std::fs::read_to_string(p.join("stat")) else {
				continue;
			};
			let Some((_, ticks, cpu)) = parse_proc_stat(&stat) else {
				continue;
			};
			let st =
				std::fs::read_to_string(p.join("status")).unwrap_or_default();
			let vol = parse_status_u64(&st, "voluntary_ctxt_switches:");
			let invol = parse_status_u64(&st, "nonvoluntary_ctxt_switches:");
			m.insert(tid, (ticks, cpu, vol, invol));
		}
		m
	}

	pub fn my_tid() -> u32 {
		let l = std::fs::read_link("/proc/thread-self").unwrap();
		l.file_name().unwrap().to_str().unwrap().parse().unwrap()
	}

	fn pin_tid(tid: u32, cpu: usize) {
		let ok = std::process::Command::new("taskset")
			.args(["-pc", &cpu.to_string(), &tid.to_string()])
			.stdout(std::process::Stdio::null())
			.status()
			.map(|s| s.success())
			.unwrap_or(false);
		assert!(ok, "taskset -pc {cpu} {tid} failed");
	}

	/// `(tid, state, cpu)` of every thread of this process except `skip`.
	fn states(skip: u32) -> Vec<(u32, char, i32)> {
		let mut v = Vec::new();
		let Ok(rd) = std::fs::read_dir("/proc/self/task") else {
			return v;
		};
		for e in rd {
			let p = e.unwrap().path();
			let tid: u32 =
				p.file_name().unwrap().to_str().unwrap().parse().unwrap();
			if tid == skip {
				continue;
			}
			let Ok(stat) = std::fs::read_to_string(p.join("stat")) else {
				continue;
			};
			if let Some((state, _, cpu)) = parse_proc_stat(&stat) {
				v.push((tid, state, cpu));
			}
		}
		v
	}

	/// Sampler counts of one repetition.
	#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
	pub struct Counts {
		pub samples: u64,
		/// Samples with two or more runnable threads on one CPU.
		pub stacked: u64,
		pub max_runnable: u64,
	}

	/// Thread that samples only between [`Sampler::begin`] and [`Sampler::end`].
	///
	/// The counts of a repetition are local to the sampler thread and are sent once its last scan
	/// has finished. `end` waits for that message, so no scan is in flight when it returns.
	pub struct Sampler {
		pub tid: u32,
		active: Arc<AtomicBool>,
		begin: Sender<()>,
		done: Receiver<Counts>,
		handle: JoinHandle<()>,
	}

	impl Sampler {
		/// Runs `setup` on the new thread and returns once it has finished. `sample` gets the
		/// index of the scan in its repetition and returns `(stacked, runnable)`.
		pub fn spawn(
			setup: impl FnOnce() + Send + 'static,
			mut sample: impl FnMut(u64) -> (bool, u64) + Send + 'static,
		) -> Self {
			let active = Arc::new(AtomicBool::new(false));
			let (begin, begin_rx) = channel::<()>();
			let (done_tx, done) = channel();
			let (ready_tx, ready) = channel();
			let flag = active.clone();
			let handle = std::thread::spawn(move || {
				setup();
				ready_tx.send(my_tid()).unwrap();
				while begin_rx.recv().is_ok() {
					let mut c = Counts::default();
					while flag.load(O::Acquire) {
						let (stacked, runnable) = sample(c.samples);
						c.samples += 1;
						c.stacked += u64::from(stacked);
						c.max_runnable = c.max_runnable.max(runnable);
					}
					if done_tx.send(c).is_err() {
						break;
					}
				}
			});
			let tid = ready.recv().expect("sampler thread failed to start");
			Self {
				tid,
				active,
				begin,
				done,
				handle,
			}
		}

		pub fn begin(&self) {
			self.active.store(true, O::Release);
			self.begin.send(()).expect("sampler thread died");
		}

		/// Ends the repetition and waits for the sampler's counts. A scan that began before the
		/// end is finished and counted in this repetition.
		///
		/// Spins rather than blocks: the caller is the team leader, and a blocking wait would add
		/// to the voluntary context switches the probe reports.
		pub fn end(&self) -> Counts {
			self.active.store(false, O::Release);
			loop {
				match self.done.try_recv() {
					Ok(c) => return c,
					Err(TryRecvError::Empty) => std::hint::spin_loop(),
					Err(TryRecvError::Disconnected) => {
						panic!("sampler thread died")
					},
				}
			}
		}

		pub fn stop(self) {
			drop(self.begin);
			self.handle.join().unwrap();
		}
	}

	pub fn run() {
		let env_placement = std::env::var("PROBE_PLACEMENT").ok();
		let cfg = match parse_args(
			std::env::args().skip(1),
			env_placement.as_deref(),
		) {
			Ok(c) => c,
			Err(msg) => {
				eprintln!("{msg}");
				std::process::exit(2);
			},
		};

		let pin = match std::env::var("PROBE_PIN") {
			Ok(s) if !s.trim().is_empty() => match parse_cpu_list(&s) {
				Ok(list) => Some(list),
				Err(msg) => {
					eprintln!("invalid PROBE_PIN: {msg}");
					std::process::exit(2);
				},
			},
			_ => None,
		};
		if pin.is_some() && cfg.placement == Placement::Pack {
			eprintln!(
				"PROBE_PIN cannot be combined with --placement pack; use --placement unpinned with PROBE_PIN"
			);
			std::process::exit(2);
		}

		let w = cfg.width;
		let n = cfg.n;
		let reps = cfg.reps;

		let a0 = Mat::<f64>::from_fn(n, n, |i, j| {
			((i * 7 + j * 13) % 101) as f64 / 101.0
				+ if i == j { 3.0 } else { 0.0 }
		});
		let bs = qrf::recommended_block_size::<f64>(n, n);
		let status = std::fs::read_to_string("/proc/self/status").unwrap();
		let allowed = parse_cpus_allowed_list(&status)
			.unwrap_or_else(|| "Cpus_allowed_list:\t<unknown>".to_owned());

		let builder = cfg.placement.apply(
			threadteam::Pool::builder()
				.threads(w)
				.acquire_timeout(std::time::Duration::from_secs(30)),
		);

		// Optional sampler thread, pinned and idle before the team starts.
		let sampler = std::env::var("PROBE_SAMPLE").ok().map(|c| {
			let cpu: usize = c.parse().expect("invalid PROBE_SAMPLE CPU id");
			Sampler::spawn(
				move || pin_tid(my_tid(), cpu),
				|index| {
					let st = states(my_tid());
					let mut per_cpu = BTreeMap::new();
					let mut running = 0u64;
					for &(_, state, cpu) in &st {
						if state == 'R' {
							running += 1;
							*per_cpu.entry(cpu).or_insert(0u32) += 1;
						}
					}
					if index == 5 && std::env::var("PROBE_DEBUG").is_ok() {
						eprintln!("sample: {st:?}");
					}
					(per_cpu.values().any(|&c| c >= 2), running)
				},
			)
		});
		let sampler_tid = sampler.as_ref().map(|s| s.tid);

		let pool = builder.build().unwrap();
		let team = pool.into_team(w).unwrap();
		let pool_ref = team.pool();
		let mut exec = team.exec(w);

		exec.team(|mut t| {
			if let Some(cpus) = pin.clone() {
				t.reborrow()
					.run(|i, _| pin_tid(my_tid(), cpus[i % cpus.len()]));
				println!(
					"pinned: participant i on cpu list[i % len] of {cpus:?}"
				);
			}
			let mut par = Par::Team(t);
			let req = qrf::qr_in_place_scratch::<f64>(
				n,
				n,
				bs,
				par.shape(),
				Default::default(),
			);
			let mut mem = MemBuffer::new(req);
			let mut q = Mat::<f64>::zeros(bs, n);
			let mut times = Vec::with_capacity(reps);
			let before = tasks(sampler_tid);
			stats::enable(true);
			let _ = stats::take();
			#[cfg(feature = "team-trace")]
			threadteam::trace::clear(pool_ref);
			#[cfg(feature = "team-trace")]
			let mut per_rep = Vec::with_capacity(reps);
			let mut stacked = Vec::new();
			for _ in 0..reps {
				let mut m = a0.clone();
				#[cfg(feature = "team-trace")]
				let t0 = threadteam::trace::now_ns(pool_ref);
				if let Some(s) = &sampler {
					s.begin();
				}
				let t = std::time::Instant::now();
				qrf::qr_in_place(
					m.as_mut(),
					q.as_mut(),
					par.reborrow(),
					MemStack::new(&mut mem),
					Default::default(),
				);
				times.push(t.elapsed().as_secs_f64() * 1e3);
				#[cfg(feature = "team-trace")]
				per_rep.push((t0, threadteam::trace::now_ns(pool_ref)));
				if let Some(s) = &sampler {
					stacked.push(s.end());
				}
			}

			#[cfg(feature = "team-trace")]
			{
				let ev = threadteam::trace::events(pool_ref);
				for (r, &(a, b)) in per_rep.iter().enumerate() {
					use threadteam::trace::Kind;
					let inr: Vec<_> =
						ev.iter().filter(|e| e.ns >= a && e.ns < b).collect();
					let cnt = |k: Kind| {
						inr.iter().filter(|e| e.kind == k).count()
					};
					// per member: share time and latency from the leader's last publish to SectionBegin
					let mut pubs: Vec<u64> = inr
						.iter()
						.filter(|e| e.kind == Kind::Publish)
						.map(|e| e.ns)
						.collect();
					pubs.sort();
					let mut lat = 0u64;
					let mut nlat = 0u64;
					let mut maxlat = 0u64;
					let mut busy = 0u64;
					let mut open = std::collections::HashMap::new();
					let mut members = std::collections::BTreeSet::new();
					for e in &inr {
						match e.kind {
							Kind::SectionBegin => {
								members.insert(e.member);
								open.insert(e.member, e.ns);
								if let Some(p) =
									pubs.iter().rev().find(|&&p| p <= e.ns)
								{
									let l = e.ns - p;
									lat += l;
									nlat += 1;
									maxlat = maxlat.max(l);
								}
							},
							Kind::SectionEnd => {
								if let Some(s) = open.remove(&e.member) {
									busy += e.ns - s;
								}
							},
							_ => {},
						}
					}
					println!(
						"  rep {r}: {:.3} ms publish {} shares {} members {} park {} unpark {} mean_lat {:.1} us max_lat {:.1} us member_busy {:.3} ms",
						times[r],
						cnt(Kind::Publish),
						cnt(Kind::SectionBegin),
						members.len(),
						cnt(Kind::ParkEnter),
						cnt(Kind::ParkExit),
						if nlat > 0 {
							lat as f64 / nlat as f64 / 1e3
						} else {
							0.0
						},
						maxlat as f64 / 1e3,
						busy as f64 / 1e6,
					);
					if let Some(c) = stacked.get(r) {
						println!(
							"    sampler: {} samples, {} with two runnable threads on one cpu ({:.1} %), at most {} runnable",
							c.samples,
							c.stacked,
							100.0 * c.stacked as f64 / c.samples.max(1) as f64,
							c.max_runnable,
						);
					}
				}
			}
			#[cfg(not(feature = "team-trace"))]
			{
				println!(
					"  note: threadteam trace disabled (rebuild with --features team-trace for publish/share/park trace)"
				);
				for (r, &ms) in times.iter().enumerate() {
					println!("  rep {r}: {ms:.3} ms");
					if let Some(c) = stacked.get(r) {
						println!(
							"    sampler: {} samples, {} with two runnable threads on one cpu ({:.1} %), at most {} runnable",
							c.samples,
							c.stacked,
							100.0 * c.stacked as f64 / c.samples.max(1) as f64,
							c.max_runnable,
						);
					}
				}
			}

			stats::enable(false);
			let s = stats::take();
			let after = tasks(sampler_tid);
			let mut sorted = times.clone();
			sorted.sort_by(f64::total_cmp);
			println!(
				"pid {} {allowed} placement={} places={:?} proc_bind={:?} pin_skips={} w={w} n={n} reps={reps} median {:.3} ms min {:.3} max {:.3}",
				std::process::id(),
				cfg.placement,
				pool_ref.places(),
				pool_ref.proc_bind(),
				pool_ref.pin_skips(),
				sorted[reps / 2],
				sorted[0],
				sorted[reps - 1],
			);
			println!(
				"  run {:?} split {:?} tiled {} kernel {} below_floor {}",
				s.run, s.split, s.gemm_tiled, s.gemm_team_kernel, s.gemm_below_floor,
			);
			let mut cpus = BTreeMap::new();
			let mut total_vol = 0u64;
			let mut total_invol = 0u64;
			for (tid, (t1, cpu, v1, i1)) in &after {
				let (t0, _, v0, i0) =
					before.get(tid).copied().unwrap_or((0, -1, 0, 0));
				let dt = t1.saturating_sub(t0);
				if dt > 0 {
					let dv = v1.saturating_sub(v0);
					let di = i1.saturating_sub(i0);
					total_vol += dv;
					total_invol += di;
					println!(
						"  tid {tid} cpu {cpu} ticks {dt} vol {dv} invol {di}"
					);
					*cpus.entry(*cpu).or_insert(0) += 1;
				}
			}
			println!(
				"  busy threads {} on {} distinct cpus (vol {} invol {})",
				cpus.values().sum::<i32>(),
				cpus.len(),
				total_vol,
				total_invol,
			);
		})
		.unwrap();

		if let Some(s) = sampler {
			s.stop();
		}
	}
}

#[cfg(all(target_os = "linux", feature = "threadteam"))]
fn main() {
	linux_run::run();
}

#[cfg(not(all(target_os = "linux", feature = "threadteam")))]
fn main() {
	eprintln!(
		"team_mode_probe requires Linux (/proc) and the `threadteam` feature"
	);
	std::process::exit(1);
}

#[cfg(test)]
mod tests {
	use super::probe::{
		Config, Placement, parse_args, parse_cpu_list, parse_cpus_allowed_list,
		parse_proc_stat, parse_status_u64,
	};

	#[test]
	fn parse_args_defaults_and_placement_modes() {
		assert_eq!(
			parse_args::<[&str; 0], _>([], None).unwrap(),
			Config {
				width: 4,
				n: 512,
				reps: 20,
				placement: Placement::Unpinned,
			}
		);
		assert_eq!(
			parse_args(["--placement", "pack", "16", "512", "20"], None)
				.unwrap(),
			Config {
				width: 16,
				n: 512,
				reps: 20,
				placement: Placement::Pack,
			}
		);
		assert_eq!(
			parse_args(
				["16", "512", "20", "--placement=unpinned"],
				Some("pack")
			)
			.unwrap(),
			Config {
				width: 16,
				n: 512,
				reps: 20,
				placement: Placement::Unpinned,
			}
		);
		assert_eq!(
			parse_args(["8", "256", "5"], Some("pack")).unwrap(),
			Config {
				width: 8,
				n: 256,
				reps: 5,
				placement: Placement::Pack,
			}
		);
	}

	#[test]
	fn parse_args_rejects_invalid_inputs() {
		assert!(parse_args(["--placement", "bogus"], None).is_err());
		assert!(parse_args(["--placement"], None).is_err());
		assert!(parse_args(["0", "512", "20"], None).is_err());
		assert!(parse_args(["4", "0", "20"], None).is_err());
		assert!(parse_args(["4", "512", "0"], None).is_err());
		assert!(parse_args(["4", "512", "20", "99"], None).is_err());
		assert!(parse_args(["--unknown"], None).is_err());
	}

	#[test]
	fn parse_cpu_list_handles_ranges_and_errors() {
		assert_eq!(parse_cpu_list("48-51").unwrap(), vec![48, 49, 50, 51]);
		assert_eq!(parse_cpu_list("0,2-4,7").unwrap(), vec![0, 2, 3, 4, 7]);
		assert!(parse_cpu_list("").is_err());
		assert!(parse_cpu_list("5-3").is_err());
		assert!(parse_cpu_list("abc").is_err());
	}

	#[test]
	fn parse_proc_stat_and_status_fields() {
		// Synthetic `/proc/<pid>/task/<tid>/stat` with a space and ')' inside comm.
		// Fields 3..39 (37 tokens after ") "):
		// idx 0 = 'R', idx 11 = utime (120), idx 12 = stime (30), idx 36 = processor (11).
		let mut after = vec!["0"; 37];
		after[0] = "R";
		after[11] = "120";
		after[12] = "30";
		after[36] = "11";
		let stat = format!("4242 (team (w) 0) {}", after.join(" "));
		assert_eq!(parse_proc_stat(&stat), Some(('R', 150, 11)));
		assert_eq!(parse_proc_stat("4242 (short) R 1 2"), None);

		let status = "\
Name:\tteam_mode_probe
Cpus_allowed_list:\t0-15
voluntary_ctxt_switches:\t17
nonvoluntary_ctxt_switches:\t42
";
		assert_eq!(
			parse_cpus_allowed_list(status).as_deref(),
			Some("Cpus_allowed_list:\t0-15")
		);
		assert_eq!(parse_status_u64(status, "voluntary_ctxt_switches:"), 17);
		assert_eq!(parse_status_u64(status, "nonvoluntary_ctxt_switches:"), 42);
		assert_eq!(parse_status_u64(status, "missing:"), 0);
	}

	#[cfg(feature = "threadteam")]
	#[test]
	fn placement_configures_pool_places_and_proc_bind() {
		let pack = Placement::Pack
			.apply(threadteam::Pool::builder().threads(1))
			.build()
			.unwrap();
		assert_eq!(pack.places(), &[threadteam::Places::Threads]);
		assert_eq!(pack.proc_bind(), &[threadteam::ProcBind::Close]);

		let unpinned = Placement::Unpinned
			.apply(threadteam::Pool::builder().threads(1))
			.build()
			.unwrap();
		assert_eq!(unpinned.proc_bind(), &[threadteam::ProcBind::Unpinned]);
	}

	#[cfg(all(target_os = "linux", feature = "threadteam"))]
	#[test]
	fn sampler_end_waits_for_the_scan_in_flight() {
		use super::linux_run::Sampler;
		use std::sync::Arc;
		use std::sync::atomic::{AtomicU64, Ordering as O};
		use std::time::Duration;

		let started = Arc::new(AtomicU64::new(0));
		let finished = Arc::new(AtomicU64::new(0));
		let (s, f) = (started.clone(), finished.clone());
		let sampler = Sampler::spawn(
			|| {},
			move |_| {
				s.fetch_add(1, O::SeqCst);
				// Slow scan, so that `end` is called while it is in flight.
				std::thread::sleep(Duration::from_millis(5));
				f.fetch_add(1, O::SeqCst);
				(true, 1)
			},
		);
		let mut reported = 0;
		for _ in 0..10 {
			sampler.begin();
			while started.load(O::SeqCst) == reported {
				std::hint::spin_loop();
			}
			let c = sampler.end();
			reported += c.samples;
			assert_eq!(c.stacked, c.samples);
			// Every scan so far has finished and is counted in its own repetition.
			assert_eq!(finished.load(O::SeqCst), reported);
			assert_eq!(started.load(O::SeqCst), reported);
		}
		sampler.stop();
	}

	#[cfg(all(target_os = "linux", feature = "threadteam"))]
	#[test]
	fn tasks_leaves_out_the_sampler_thread() {
		use super::linux_run::{Sampler, my_tid, tasks};

		let sampler = Sampler::spawn(|| {}, |_| (false, 0));
		assert_ne!(sampler.tid, my_tid());
		assert!(tasks(None).contains_key(&sampler.tid));
		let team = tasks(Some(sampler.tid));
		assert!(!team.contains_key(&sampler.tid));
		assert!(team.contains_key(&my_tid()));
		sampler.stop();
	}
}

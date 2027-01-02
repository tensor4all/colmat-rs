//! Cost of short team sections (tensor4all/threadteam-rs#159). Measurement only, not for merge.
//!
//! The same text is on two bisect branches that differ only in the pinned threadteam revision:
//! v0.7.3 as released (two-level sections from 12 participants on the `x86_64-avx512` row) and
//! v0.7.3 with every section flat. The header prints the revision the binary was locked to.
//!
//! ```sh
//! cargo build --release --locked -p colmat --example sections_probe
//! target/release/examples/sections_probe [--threads 12,16] [--rounds 40] [--launches 500]
//!     [--gap-us 0] [--lib-n 512]
//! ```
//!
//! The team is `colmat::team::with_team(T)`. Every launch is timed on its own, from the leader's
//! call to the return of its join. The kinds are interleaved: each round runs `--launches` of every
//! kind, after an untimed warm-up of the same kind.
//!
//! - `empty`: one section of `T` participants that do nothing;
//! - `dot1024`: one section; the 1024-element `f64` dot is cut into `T` ranges and the leader adds
//!   the partial sums;
//! - `trsm32`: one section; `L X = B` with `L` 32x32 and 48 right hand sides, each participant
//!   solves its own `48 / T` columns with colmat's sequential solve (copying them in first);
//! - `lib_trsm`: colmat's own `solve_lower_triangular_in_place` on the team, `--lib-n` square with
//!   64 right hand sides, a tenth of the launches. Colmat picks the sections and their widths; the
//!   `routes` line prints them as `width:count`. On the `x86_64-avx512` row the default size opens
//!   15 sections, one of them full width at 12 and at 16 threads and the others 10 wide or less
//!   (flat in both builds). `--lib-n 256` opens none of 12 or more: a control on which the two
//!   builds should agree.
//!
//! The dot and the 32x32 solve force their section: colmat runs both sequentially at these sizes,
//! so through the library they would time no section at all.
//!
//! `--gap-us N` keeps the leader busy for `N` us before each launch, outside the timer. 0 is the hot
//! case: sections back to back, members still spinning.

use colmat::linalg::triangular_solve::solve_lower_triangular_in_place;
use colmat::team::stats;
use colmat::{Mat, MatMut, MatRef, Par};
use std::hint::{black_box, spin_loop};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};
use threadteam::TeamExec;

const DOT: usize = 1024;
const TRI: usize = 32;
const RHS: usize = 48;
const LIB_K: usize = 64;
const KINDS: [&str; 4] = ["empty", "dot1024", "trsm32", "lib_trsm"];

/// One participant's result, on lines of its own.
#[repr(align(128))]
struct Slot(AtomicU64);

/// A destination whose columns the participants of one section write disjointly.
struct Columns {
	ptr: *mut f64,
	stride: isize,
}
// SAFETY: every participant touches only its own column range.
unsafe impl Sync for Columns {}

struct Data {
	x: Vec<f64>,
	y: Vec<f64>,
	dot: f64,
	partial: Vec<Slot>,
	l: Mat<f64>,
	b: Mat<f64>,
	w: Mat<f64>,
	lib_l: Mat<f64>,
	lib_b: Mat<f64>,
	lib_w: Mat<f64>,
}

fn lower(n: usize) -> Mat<f64> {
	Mat::from_fn(n, n, |i, j| {
		if i == j {
			2.0
		} else if i > j {
			((i * 7 + j * 13) % 17) as f64 / (20 * n) as f64
		} else {
			0.0
		}
	})
}

fn rhs(n: usize, k: usize) -> Mat<f64> {
	Mat::from_fn(n, k, |i, j| 1.0 + ((i * 5 + j * 3) % 11) as f64 / 11.0)
}

impl Data {
	fn new(threads: usize, lib_n: usize) -> Self {
		let x: Vec<f64> = (0..DOT).map(|i| (i % 7) as f64 + 1.0).collect();
		let y: Vec<f64> = (0..DOT).map(|i| (i % 5) as f64 - 1.0).collect();
		Self {
			// small integers: the sum is exact in every order
			dot: x.iter().zip(&y).map(|(x, y)| x * y).sum(),
			x,
			y,
			partial: (0..threads).map(|_| Slot(AtomicU64::new(0))).collect(),
			l: lower(TRI),
			b: rhs(TRI, RHS),
			w: Mat::zeros(TRI, RHS),
			lib_l: lower(lib_n),
			lib_b: rhs(lib_n, LIB_K),
			lib_w: Mat::zeros(lib_n, LIB_K),
		}
	}
}

fn range(len: usize, i: usize, parts: usize) -> (usize, usize) {
	(len * i / parts, len * (i + 1) / parts)
}

#[inline(never)]
fn dot(x: &[f64], y: &[f64]) -> f64 {
	let mut acc = [0.0f64; 8];
	let (xc, yc) = (x.chunks_exact(8), y.chunks_exact(8));
	let tail: f64 = xc
		.remainder()
		.iter()
		.zip(yc.remainder())
		.map(|(x, y)| x * y)
		.sum();
	for (x, y) in xc.zip(yc) {
		for ((a, x), y) in acc.iter_mut().zip(x).zip(y) {
			*a += x * y;
		}
	}
	acc.iter().sum::<f64>() + tail
}

fn team(par: Par<'_>) -> TeamExec<'_> {
	match par {
		Par::Team(t) => t,
		_ => panic!("the probe needs a team"),
	}
}

/// Launches `kind` once; returns the nanoseconds from the call to the join.
fn launch(kind: usize, d: &mut Data, par: Par<'_>) -> f64 {
	match kind {
		0 => {
			let t = team(par);
			let start = Instant::now();
			t.run(|i, _| {
				black_box(i);
			});
			start.elapsed().as_nanos() as f64
		},
		1 => {
			let t = team(par);
			let (x, y, partial) = (&d.x, &d.y, &d.partial);
			let start = Instant::now();
			t.run(|i, parts| {
				let (lo, hi) = range(DOT, i, parts);
				partial[i]
					.0
					.store(dot(&x[lo..hi], &y[lo..hi]).to_bits(), Relaxed);
			});
			let sum: f64 = partial
				.iter()
				.map(|s| f64::from_bits(s.0.load(Relaxed)))
				.sum();
			let ns = start.elapsed().as_nanos() as f64;
			assert_eq!(sum, d.dot);
			ns
		},
		2 => {
			let t = team(par);
			let (l, b) = (d.l.as_ref(), d.b.as_ref());
			let w = Columns {
				stride: d.w.col_stride(),
				ptr: d.w.as_ptr_mut(),
			};
			let w = &w;
			let start = Instant::now();
			t.run(|i, parts| {
				let (lo, hi) = range(RHS, i, parts);
				// SAFETY: columns `lo..hi` of a `TRI x RHS` matrix, disjoint between participants,
				// and the section ends before `d.w` is used again.
				let mut w = unsafe {
					MatMut::from_raw_parts_mut(
						w.ptr.offset(lo as isize * w.stride),
						TRI,
						hi - lo,
						1,
						w.stride,
					)
				};
				w.copy_from(b.subcols(lo, hi - lo));
				solve_lower_triangular_in_place(l, w, Par::Seq);
			});
			start.elapsed().as_nanos() as f64
		},
		_ => {
			d.lib_w.copy_from(&d.lib_b);
			let start = Instant::now();
			solve_lower_triangular_in_place(
				d.lib_l.as_ref(),
				d.lib_w.as_mut(),
				par,
			);
			start.elapsed().as_nanos() as f64
		},
	}
}

fn residual(l: MatRef<'_, f64>, x: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
	let mut worst = 0.0f64;
	for j in 0..x.ncols() {
		for i in 0..x.nrows() {
			let s: f64 = (0..=i).map(|k| l[(i, k)] * x[(k, j)]).sum();
			worst = worst.max((s - b[(i, j)]).abs());
		}
	}
	worst
}

/// `width:count` of the non-empty bins of a dispatch histogram.
fn bins(h: &[usize]) -> String {
	let v: Vec<String> = h
		.iter()
		.enumerate()
		.filter(|&(_, &c)| c > 0)
		.map(|(w, c)| format!("{w}:{c}"))
		.collect();
	if v.is_empty() {
		"-".into()
	} else {
		v.join(",")
	}
}

/// The CPU each participant of a full-width section runs on.
fn cpus(par: Par<'_>, threads: usize) -> String {
	let at: Vec<AtomicUsize> =
		(0..threads).map(|_| AtomicUsize::new(0)).collect();
	let size = AtomicUsize::new(0);
	team(par).run(|i, parts| {
		#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
		// SAFETY: no arguments, no memory.
		at[i].store(unsafe { libc::sched_getcpu() } as usize, Relaxed);
		#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
		at[i].store(i, Relaxed);
		if i == 0 {
			size.store(parts, Relaxed);
		}
	});
	assert_eq!(size.into_inner(), threads, "the section is not full width");
	let v: Vec<String> =
		at.iter().map(|c| c.load(Relaxed).to_string()).collect();
	v.join(",")
}

fn busy(gap: Duration) {
	if !gap.is_zero() {
		let start = Instant::now();
		while start.elapsed() < gap {
			spin_loop();
		}
	}
}

fn measure(
	threads: usize,
	rounds: usize,
	launches: usize,
	gap_us: u64,
	lib_n: usize,
) {
	let gap = Duration::from_micros(gap_us);
	colmat::team::with_team(threads, |mut par| {
		println!("cpus threads={threads} {}", cpus(par.reborrow(), threads));
		let mut d = Data::new(threads, lib_n);

		// untimed: the results are right, and what the library solve dispatches
		for kind in 0..KINDS.len() {
			launch(kind, &mut d, par.reborrow());
		}
		let r = residual(d.l.as_ref(), d.w.as_ref(), d.b.as_ref());
		assert!(r < 1e-12, "trsm32 residual {r:e}");
		let r = residual(d.lib_l.as_ref(), d.lib_w.as_ref(), d.lib_b.as_ref());
		assert!(r < 1e-11, "lib_trsm residual {r:e}");
		stats::take();
		stats::enable(true);
		launch(KINDS.len() - 1, &mut d, par.reborrow());
		stats::enable(false);
		let s = stats::take();
		println!(
			"routes threads={threads} kind=lib_trsm n={lib_n} run={} split={} width={}",
			bins(&s.run),
			bins(&s.split),
			bins(&s.width)
		);

		let mut t: Vec<Vec<f64>> = KINDS
			.iter()
			.map(|_| Vec::with_capacity(rounds * launches))
			.collect();
		for round in 0..rounds {
			for k in 0..KINDS.len() {
				let kind = (round + k) % KINDS.len();
				// the library solve is some hundred times longer than one section
				let launches = if kind == KINDS.len() - 1 {
					launches.div_ceil(10)
				} else {
					launches
				};
				for _ in 0..launches / 10 + 1 {
					busy(gap);
					launch(kind, &mut d, par.reborrow());
				}
				for _ in 0..launches {
					busy(gap);
					t[kind].push(launch(kind, &mut d, par.reborrow()));
				}
			}
		}
		for (kind, mut v) in KINDS.iter().zip(t) {
			v.sort_by(f64::total_cmp);
			let at =
				|q: f64| v[((v.len() - 1) as f64 * q).round() as usize] / 1e3;
			println!(
				"sections kind={kind} threads={threads} gap_us={gap_us} median_us={:.3} p10_us={:.3} p90_us={:.3} min_us={:.3} launches={}",
				at(0.5),
				at(0.1),
				at(0.9),
				at(0.0),
				v.len()
			);
		}
	});
}

/// The `source` line of threadteam in the lock file this binary was built with.
fn threadteam_source() -> &'static str {
	include_str!("../../Cargo.lock")
		.split("[[package]]")
		.find(|p| p.contains("name = \"threadteam\"\n"))
		.and_then(|p| p.lines().find(|l| l.starts_with("source")))
		.and_then(|l| l.split('"').nth(1))
		.unwrap_or("unknown")
}

fn main() {
	let args: Vec<String> = std::env::args().skip(1).collect();
	let mut threads = vec![12usize, 16];
	let (mut rounds, mut launches, mut gap_us) = (40usize, 500usize, 0u64);
	let mut lib_n = 512usize;
	for pair in args.chunks(2) {
		let [key, v] = pair else {
			panic!("option {} needs a value", pair[0]);
		};
		match key.as_str() {
			"--threads" => {
				threads =
					v.split(',').map(|x| x.parse().expect("threads")).collect()
			},
			"--rounds" => rounds = v.parse().expect("rounds"),
			"--launches" => launches = v.parse().expect("launches"),
			"--gap-us" => gap_us = v.parse().expect("gap-us"),
			"--lib-n" => lib_n = v.parse().expect("lib-n"),
			other => panic!("unknown option {other}"),
		}
	}
	assert!(
		rounds > 0 && launches > 0 && threads.iter().all(|&t| t >= 2),
		"rounds and launches must be positive, threads at least 2"
	);
	println!("threadteam {}", threadteam_source());
	for t in threads {
		measure(t, rounds, launches, gap_us, lib_n);
	}
}

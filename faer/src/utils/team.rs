//! The route of the parallel regions onto a threadteam team (feature `threadteam`).
//!
//! A `Par::Team(TeamExec)` is the exclusive authority over the reserved members of a team. The
//! functions here consume that authority (or lend it for the call), so the type system, not a
//! thread local, decides who may dispatch to the members:
//!
//! * flat sections ([`run`]): every participant runs a closure at once; the team is consumed;
//! * splits and forks ([`fork`], [`for_each_child`]): each child is a `TeamExec` of its own,
//!   handed to the callback that runs on its leader, concurrently with its siblings;
//! * a team of one runs everything inline on the caller.
//!
//! Nothing here starts a Rayon job: the team members are threadteam members that spin while the
//! reservation is held, and the section dispatch is a write to their slots.

use core::cell::UnsafeCell;
use rayon::iter::plumbing::{Producer, ProducerCallback};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator};
use threadteam::TeamExec;

/// Runs `f` with the exclusive authority over a team of `width` participants.
///
/// This is how a caller owns the parallelism: the team is created for the duration of the closure,
/// `Par::Team` carries the authority to the calls inside it, and the members are returned when the
/// closure ends. A caller with a thread budget wraps its work once, rather than handing a number to
/// every call:
///
/// ```
/// use colmat::{Accum, Mat};
/// let a = Mat::<f64>::from_fn(8, 8, |i, j| (i + j) as f64);
/// let mut dst = Mat::<f64>::zeros(8, 8);
/// colmat::team::with_team(2, |par| {
///     // every faer call in here runs its regions on 2 participants: the calling thread and
///     // 1 reserved worker
///     colmat::linalg::matmul::matmul(dst.as_mut(), Accum::Replace, a.as_ref(), a.as_ref(), 1.0, par);
/// });
/// ```
///
/// `width` is clamped to at least one; a width of one is [`crate::Par::Seq`] and reserves nothing.
/// The team has `width` participants: the calling thread and `width - 1` reserved workers. The pool
/// is the host's own ([`threadteam::Pool::builder`], `width` threads), so `with_team` may use one
/// spare worker beyond the requested width; this is intended behavior (see
/// [tensor4all/threadteam-rs#12](https://github.com/tensor4all/threadteam-rs/issues/12)). A caller
/// that already owns a pool or a team should borrow from it directly instead, because two pools do
/// not share their members.
///
/// `with_team` is for a one-off call: every call builds a new pool and acquires its members again.
/// The threads themselves are not new: a pool with threadteam's default thread settings returns
/// its threads to a process-wide cache when it is dropped, and the next pool of the same width
/// takes them (threadteam 0.2), so repeated calls at one width reuse running threads instead of
/// spawning and joining them. A caller that runs parallel work repeatedly should still own the
/// [`threadteam::Pool`] and [`threadteam::Team`] itself, build them once, and lend a `Par` from
/// the team to each call:
///
/// ```
/// use colmat::{Accum, Mat, Par};
/// let a = Mat::<f64>::from_fn(8, 8, |i, j| (i + j) as f64);
/// let mut dst = Mat::<f64>::zeros(8, 8);
///
/// // once: 4 participants, the calling thread and 3 reserved workers. `into_team`
/// // fails when a member is not idle yet, which happens while a doctest elsewhere in this
/// // crate holds a team, so a pool built here waits for its own members.
/// let pool = threadteam::Pool::builder()
///     .threads(4)
///     .acquire_timeout(std::time::Duration::from_secs(30))
///     .build()
///     .unwrap();
/// let team = pool.into_team(4).ok().expect("an idle pool");
///
/// // per call: lend the team to faer for the duration of the closure
/// for _ in 0..3 {
///     let mut exec = team.exec(4);
///     exec.team(|t| {
///         colmat::linalg::matmul::matmul(
///             dst.as_mut(),
///             Accum::Replace,
///             a.as_ref(),
///             a.as_ref(),
///             1.0,
///             Par::Team(t),
///         );
///     })
///     .ok()
///     .expect("a team token for an idle team");
/// }
/// ```
///
/// While the team lives, the calling thread is placed: `into_team` pins it to the one CPU no member
/// takes, for the whole scope (`threadteam` 0.5), wherever threadteam could place the team (pinning
/// on, Linux, a mask at least as wide as the team, a team wider than one); elsewhere nothing is
/// pinned. The mask comes back when the `Team` is dropped, or turned back into its pool on that same
/// thread. A vendor BLAS/LAPACK or OpenMP call made directly by a placed leader therefore builds a
/// one-thread team; `threadteam::TeamExec::external(|| vendor_call())` widens the mask to the whole
/// set for that call, at two affinity syscalls per call, so wrap the vendor region rather than each
/// vendor call. faer itself calls no vendor library.
///
/// Panics if the team cannot be built or acquired: the closure's members wake asynchronously, so
/// the acquisition waits as long as the team tests do (30 s) instead of threadteam's 2 ms default,
/// which a loaded machine can miss.
pub fn with_team<R>(width: usize, f: impl FnOnce(crate::Par<'_>) -> R) -> R {
	// the dispatch counters are process wide: in tests, one team at a time keeps a test that reads
	// them from seeing another test's regions
	#[cfg(test)]
	let _gate = team_turn();
	let width = width.max(1);
	if width == 1 {
		return f(crate::Par::Seq);
	}
	let pool = threadteam::Pool::builder()
		.threads(width)
		.acquire_timeout(core::time::Duration::from_secs(30))
		.build()
		.expect("a thread pool for the team");
	let team = pool
		.into_team(width)
		.expect("an idle pool: it was just created");
	let mut exec = team.exec(width);
	exec.team(|team| f(crate::Par::Team(team)))
		.expect("a team token for an idle team")
}

/// Serializes the tests that hold a team (`utils::team::with_team` and the tests below), so the
/// process-wide dispatch counters belong to one test at a time.
///
/// Reentrant on one thread: the outer acquisition takes the mutex, an inner one (a `with_team`
/// inside a `with_team`, or a test that takes the gate itself) only counts its depth, so a nested
/// scope cannot deadlock on a non-reentrant lock.
#[cfg(test)]
pub(crate) static TEAM_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The gate's guard: holds the mutex only at depth one on this thread.
#[cfg(test)]
pub(crate) struct TeamTurn(Option<std::sync::MutexGuard<'static, ()>>);
#[cfg(test)]
thread_local! {
	static TEAM_DEPTH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}
#[cfg(test)]
impl Drop for TeamTurn {
	fn drop(&mut self) {
		TEAM_DEPTH.with(|d| d.set(d.get() - 1));
		drop(self.0.take());
	}
}
/// Takes the team turn for the current scope.
#[cfg(test)]
pub(crate) fn team_turn() -> TeamTurn {
	let nested = TEAM_DEPTH.with(|d| {
		d.set(d.get() + 1);
		d.get() > 1
	});
	if nested {
		TeamTurn(None)
	} else {
		TeamTurn(Some(TEAM_GATE.lock().unwrap_or_else(|e| e.into_inner())))
	}
}

/// Optional counters of how the team regions were dispatched, for probes that ask "did the
/// parallel path engage at this size". Off by default (one relaxed load per region).
///
/// The counters are process wide, so a test that reads them must be the only one dispatching a
/// team while they are on: `TEAM_GATE` is what serializes that (see `with_team`).
pub mod stats {
	use alloc::vec::Vec;
	use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
	pub(super) static ON: AtomicBool = AtomicBool::new(false);
	const W: usize = 17;
	#[allow(clippy::declare_interior_mutable_const)]
	const Z: AtomicUsize = AtomicUsize::new(0);
	/// flat sections by participant count (index 1 = ran inline on the caller)
	pub(super) static RUN: [AtomicUsize; W] = [Z; W];
	/// splits and forks by number of parts (index 1 = ran inline on the caller)
	pub(super) static SPLIT: [AtomicUsize; W] = [Z; W];
	/// bins of [`WIDTH`]: one per width up to 256 (the last bin collects anything wider)
	const WW: usize = 257;
	/// regions narrowed to a sub-team, by width (`thread::with_width` and the x86 kernel's fork)
	pub(super) static WIDTH: [AtomicUsize; WW] = [Z; WW];
	pub(super) static GEMM_BELOW_FLOOR: AtomicUsize = AtomicUsize::new(0);
	pub(super) static GEMM_ONE_TILE: AtomicUsize = AtomicUsize::new(0);
	pub(super) static GEMM_TILED: AtomicUsize = AtomicUsize::new(0);
	pub(super) static GEMM_TEAM_KERNEL: AtomicUsize = AtomicUsize::new(0);
	pub(crate) static GEMM_LOWER_BY_AREA: AtomicUsize = AtomicUsize::new(0);
	pub(super) fn hist<const N: usize>(h: &[AtomicUsize; N], n: usize) {
		if ON.load(Relaxed) {
			h[n.min(N - 1)].fetch_add(1, Relaxed);
		}
	}
	pub(crate) fn bump(c: &AtomicUsize) {
		if ON.load(Relaxed) {
			c.fetch_add(1, Relaxed);
		}
	}
	/// Counters since the last `take`.
	#[derive(Debug, Clone, Default)]
	pub struct Stats {
		/// `run` sections, index = participants
		pub run: Vec<usize>,
		/// splits and forks, index = parts
		pub split: Vec<usize>,
		/// regions narrowed to a sub-team, index = its width (up to 256)
		pub width: Vec<usize>,
		/// GEMM calls run as one sequential call because no width pays: the tile floor (small
		/// products of `gemm_tiled`) or the kernel-grid floor (`kernel_width`). A product the
		/// kernel grid takes, or the tile split cuts, is never counted here; a product the split
		/// declines and the grid then runs counts in `gemm_team_kernel` only (plus
		/// `gemm_one_tile` when the grid had a single tile), and one both decline counts once.
		pub gemm_below_floor: usize,
		/// GEMM calls whose tile grid had a single tile
		pub gemm_one_tile: usize,
		/// GEMM calls cut into tiles and run on the team
		pub gemm_tiled: usize,
		/// products (plain, triangular or indexed) run by the x86 kernel on the team's own
		/// members (`gemm_with` on a [`Fork`](private_gemm_x86::Fork) of the team)
		pub gemm_team_kernel: usize,
		/// products into a lower triangle cut into equal-area column ranges, one sequential
		/// trapezoid (or diagonal triangle plus strict-lower rectangle on non-x86 targets/dtypes)
		/// per participant
		pub gemm_lower_by_area: usize,
	}
	/// Enables or disables counting.
	pub fn enable(on: bool) {
		ON.store(on, Relaxed);
	}
	/// Returns and resets the counters.
	pub fn take() -> Stats {
		fn t<const N: usize>(h: &[AtomicUsize; N]) -> Vec<usize> {
			h.iter().map(|c| c.swap(0, Relaxed)).collect()
		}
		Stats {
			run: t(&RUN),
			split: t(&SPLIT),
			width: t(&WIDTH),
			gemm_below_floor: GEMM_BELOW_FLOOR.swap(0, Relaxed),
			gemm_one_tile: GEMM_ONE_TILE.swap(0, Relaxed),
			gemm_tiled: GEMM_TILED.swap(0, Relaxed),
			gemm_team_kernel: GEMM_TEAM_KERNEL.swap(0, Relaxed),
			gemm_lower_by_area: GEMM_LOWER_BY_AREA.swap(0, Relaxed),
		}
	}
}

/// Records a region narrowed to a sub-team of `width` (probes only).
pub(crate) fn note_width(width: usize) {
	stats::hist(&stats::WIDTH, width);
}

/// Records a split of the team into `parts` concurrent children (probes only).
pub(crate) fn note_split(parts: usize) {
	stats::hist(&stats::SPLIT, parts);
}

/// Runs `f(i, m)` on `m = min(n, team size)` participants at once; inline `f(0, 1)` when
/// `m == 1`. The team is consumed; members the section does not use stay parked.
pub(crate) fn run(
	team: TeamExec<'_>,
	n: usize,
	f: &(dyn Fn(usize, usize) + Sync),
) {
	let size = team.size().get();
	let m = n.min(size);
	if m <= 1 {
		stats::hist(&stats::RUN, 1);
		return f(0, 1);
	}
	stats::hist(&stats::RUN, m);
	// each participant leaves its share with the upper vector state cleared: a share can end in
	// a kernel call (the triangle split of the triangular product), and a member goes back to the
	// wait loop from here (#238)
	let f = |i: usize, parts: usize| {
		f(i, parts);
		end_of_job();
	};
	if m == size {
		team.run(f);
	} else {
		let _ = team.split(&[m], |_c, child| {
			child.run(f);
		});
	}
}

/// Runs `f` on every participant at once and hands it the section's
/// [`threadteam::Participant`], which can wait for all participants at a barrier inside the same
/// section. One dispatch instead of one per phase.
pub(crate) fn run_with_barrier(
	team: TeamExec<'_>,
	f: &(dyn Fn(usize, usize, &threadteam::Participant<'_>) + Sync),
) {
	let size = team.size().get();
	stats::hist(&stats::RUN, size);
	team.run_with(|p| {
		f(p.index(), p.size(), p);
		end_of_job();
	});
}

/// Called by every participant at the end of its job in a team region (#238): clears the upper
/// halves of the vector registers ([`clear_upper_vector_state`](crate::utils::simd)). The
/// `t4a-private-gemm-x86` kernels are assembly that return without `vzeroupper`; a member that
/// ends a job dirty goes back to `threadteam`'s wait loop, which has no AVX code to clear it, and
/// runs its next job with every legacy-SSE scalar instruction carrying a false dependency on its
/// destination's upper bits. One instruction per participant and region, nothing on a
/// sequential call.
#[inline]
pub(crate) fn end_of_job() {
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	crate::utils::simd::clear_upper_vector_state();
}

/// A flat item loop on the team: the items of `iter` are dealt out in contiguous static blocks
/// over `min(n_jobs, items, team size)` parts, each part processed by the leader of a sub-team.
pub(crate) fn for_each<T: Send, I>(
	team: TeamExec<'_>,
	n_jobs: usize,
	iter: I,
	f: impl Sync + Fn(T),
) where
	I: IntoParallelIterator<Item = T>,
	I::Iter: IndexedParallelIterator,
{
	for_each_child(team, n_jobs, iter, |item, _child| f(item))
}

/// [`for_each`] whose closure also receives the sub-team of its block, lent for the call.
///
/// The items are not collected: the producer of `iter` is split on the leader into the blocks
/// (`split_at`), and each block is iterated by the leader of its part, so the dispatch allocates
/// nothing whatever the team's width (#111). An iterator adapter can still allocate in its own
/// `split_at` (rayon's `map_with` clones its state).
pub(crate) fn for_each_child<T: Send, I>(
	team: TeamExec<'_>,
	n_jobs: usize,
	iter: I,
	f: impl Sync + for<'c> Fn(T, TeamExec<'c>),
) where
	I: IntoParallelIterator<Item = T>,
	I::Iter: IndexedParallelIterator,
{
	let iter = iter.into_par_iter();
	let len = iter.len();
	if len == 0 {
		return;
	}
	let jobs = n_jobs.max(1).min(len).min(team.size().get());
	stats::hist(&stats::SPLIT, jobs);
	struct Deal<'t, 'f, F> {
		team: TeamExec<'t>,
		len: usize,
		jobs: usize,
		f: &'f F,
	}
	impl<T, F: Sync + for<'c> Fn(T, TeamExec<'c>)> ProducerCallback<T>
		for Deal<'_, '_, F>
	{
		type Output = ();
		fn callback<P: Producer<Item = T>>(self, producer: P) {
			// the producer may borrow from this callback's frame: every block is run and joined
			// before it returns
			deal(self.team, producer, self.len, self.jobs, self.f)
		}
	}
	iter.with_producer(Deal {
		team,
		len,
		jobs,
		f: &f,
	});
}

/// Blocks a single fork deals out of an inline array: up to this many, and only while the array
/// stays small (`FLAT_BYTES` per slot, 16 KiB in all), since a producer can carry state of any
/// size. Wider or heavier splits halve recursively instead, which costs a section per level
/// and allocates nothing either.
const FLAT_JOBS: usize = 64;
const FLAT_BYTES: usize = 256;

/// One producer piece, taken by one participant.
struct Piece<P>(UnsafeCell<Option<P>>);
// SAFETY: each piece is taken by exactly one participant (the one-taker invariant below).
unsafe impl<P: Send> Sync for Piece<P> {}
impl<P> Piece<P> {
	/// # Safety
	/// Called once per piece, by the participant that owns it.
	unsafe fn take(&self) -> P {
		unsafe { (*self.0.get()).take() }.expect("each piece is taken once")
	}
}

/// Runs the `len` items of `producer` as `jobs` contiguous blocks (the boundaries of
/// `par_split_indices`), block `c` on the leader of the `c`-th part of `team`.
fn deal<T, P: Producer<Item = T>, F: Sync + for<'c> Fn(T, TeamExec<'c>)>(
	mut team: TeamExec<'_>,
	producer: P,
	len: usize,
	jobs: usize,
	f: &F,
) {
	if jobs <= 1 {
		for item in producer.into_iter() {
			f(item, team.reborrow());
		}
		return;
	}
	if jobs <= FLAT_JOBS && core::mem::size_of::<Option<P>>() <= FLAT_BYTES {
		let mut pieces: [Piece<P>; FLAT_JOBS] =
			core::array::from_fn(|_| Piece(UnsafeCell::new(None)));
		let mut rest = producer;
		for (c, piece) in pieces.iter_mut().enumerate().take(jobs - 1) {
			// split relative to what is left: the earlier blocks are already taken off
			let (_, n) = super::thread::par_split_indices(len, c, jobs);
			let (head, tail) = rest.split_at(n);
			*piece.0.get_mut() = Some(head);
			rest = tail;
		}
		*pieces[jobs - 1].0.get_mut() = Some(rest);
		team.fork(jobs, |c, mut child| {
			// SAFETY: the fork hands index `c` to one child only
			let piece = unsafe { pieces[c].take() };
			for item in piece.into_iter() {
				f(item, child.reborrow());
			}
			end_of_job();
		});
		return;
	}
	// two halves, each with the participants of its blocks
	let left = jobs / 2;
	let (left_len, _) = super::thread::par_split_indices(len, left, jobs);
	let size = team.size().get();
	let (left_size, _) = super::thread::par_split_indices(size, left, jobs);
	let (a, b) = producer.split_at(left_len);
	let halves = [
		Piece(UnsafeCell::new(Some(a))),
		Piece(UnsafeCell::new(Some(b))),
	];
	note_split(2);
	team.split(&[left_size, size - left_size], |c, child| {
		// SAFETY: the split hands index `c` to one child only, and `c < 2`
		let half = unsafe { halves[c].take() };
		if c == 0 {
			deal(child, half, left_len, left, f)
		} else {
			deal(child, half, len - left_len, jobs - left, f)
		}
		end_of_job();
	})
	.expect("two non-empty parts within the team");
}

struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> Clone for SendPtr<T> {
	fn clone(&self) -> Self {
		*self
	}
}
impl<T> Copy for SendPtr<T> {}
impl<T> SendPtr<T> {
	fn get(self) -> *mut T {
		self.0
	}
}

/// Granularity of tile edges: a multiple of the register tile of the `gemm` micro kernels
/// (f64 on aarch64: 8 rows, 4 columns), so a tile does not end in a partial micro panel unless
/// the matrix does.
const ROW_GRAIN: usize = 8;
const COL_GRAIN: usize = 4;

/// The grid `(pm, pn)` with `pm * pn <= nt` that minimises the packed volume
/// `k * (m / pm + n / pn)` per member, among grids that use as many members as the shape
/// allows (every tile at least one grain wide).
pub(crate) fn tile_grid(m: usize, n: usize, nt: usize) -> (usize, usize) {
	let max_pm = (m / ROW_GRAIN).max(1);
	let max_pn = (n / COL_GRAIN).max(1);
	let mut best = (1, 1);
	let mut best_used = 1;
	let mut best_cost = f64::INFINITY;
	for pm in 1..=nt.min(max_pm) {
		for pn in 1..=(nt / pm).min(max_pn) {
			let used = pm * pn;
			let cost = m as f64 / pm as f64 + n as f64 / pn as f64;
			// more members first, then the smaller packed volume
			if used > best_used || (used == best_used && cost < best_cost) {
				best = (pm, pn);
				best_used = used;
				best_cost = cost;
			}
		}
	}
	best
}

/// `[start, end)` of part `idx` of `0..len` cut into `parts` blocks whose edges are multiples
/// of `grain` (the last block takes the remainder).
fn grain_range(
	len: usize,
	parts: usize,
	idx: usize,
	grain: usize,
) -> (usize, usize) {
	let units = len.div_ceil(grain);
	let edge = |i: usize| -> usize {
		let base = units / parts;
		let rem = units % parts;
		let u = if i < rem {
			i * (base + 1)
		} else {
			rem + i * base
		};
		(u * grain).min(len)
	};
	(edge(idx), edge(idx + 1))
}

/// The instruction set and dtype of the `private_gemm_x86` kernel for `E`, if it has one here.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn x86_kernel<E: 'static>()
-> Option<(private_gemm_x86::InstrSet, private_gemm_x86::DType)> {
	use core::any::TypeId;
	use private_gemm_x86::*;
	let id = TypeId::of::<E>();
	let dtype = if id == TypeId::of::<f64>() {
		DType::F64
	} else if id == TypeId::of::<f32>() {
		DType::F32
	} else if id == TypeId::of::<num_complex::Complex<f64>>() {
		DType::C64
	} else if id == TypeId::of::<num_complex::Complex<f32>>() {
		DType::C32
	} else {
		return None;
	};
	let instr: InstrSet = crate::utils::x86_gemm_instr()?;
	Some((instr, dtype))
}

/// The `private_gemm_x86` kernel on a team: the kernel's parallel stages (shared packing of the
/// right-hand side, then the dynamic job queue) run on the team's own members, through the
/// kernel's `Fork` executor. Nothing starts a thread outside the team, and the triangular and
/// indexed destinations of `spicy_matmul` and the triangular product need no tiling outside.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
pub(crate) mod kernel {
	use super::{stats, x86_kernel};
	use core::cell::{RefCell, UnsafeCell};
	use core::time::Duration;
	use private_gemm_x86::Fork;
	use threadteam::TeamExec;

	/// Adapter of a team token (all of it, or a sub-team of the gate's width) to the kernel's
	/// executor: `run(f)` is one team section, `f(j)` on member `j`, the calling thread being
	/// member 0. The token is exclusive authority, so the adapter holds it behind a `RefCell`
	/// and is not `Sync`, which `Fork` does not ask for.
	struct TeamFork<'t> {
		team: RefCell<TeamExec<'t>>,
		width: usize,
	}

	impl Fork for TeamFork<'_> {
		fn width(&self) -> usize {
			self.width
		}

		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			stats::hist(&stats::RUN, self.width);
			// the kernel never re-enters `run`, so the borrow is never contended. Each member
			// leaves the kernel's stage with its upper vector state cleared: it returns to the
			// team's wait loop, where nothing else would clear it (#238)
			self.team.borrow_mut().reborrow().run(|j, _| {
				f(j);
				super::end_of_job();
			});
		}
	}

	/// The depth block of the x86 kernel: `t4a-private-gemm-x86`'s `DEPTH_BLOCK` (`512`).
	const DEPTH_BLOCK: usize = 512;

	/// The fork sections of the kernel's job grid (`gemm_with`) for an `m x n` destination of
	/// strides `rs`, `cs`, depth `k` and scalar `E`: per depth block one for the job queue, and
	/// one more for packing the right-hand side only when the kernel's `tall` predicate holds for
	/// that block's depth. The kernel's spatial leaf blocks at very large shapes are not counted.
	pub(crate) fn grid_sections<E>(
		m: usize,
		n: usize,
		k: usize,
		rs: isize,
		cs: isize,
	) -> u32 {
		// the kernel transposes the product so that the destination's rows are the closer ones
		let (m, n) = if rs.unsigned_abs() > cs.unsigned_abs() {
			(n, m)
		} else {
			(m, n)
		};
		sections_for(m, n, k, core::mem::size_of::<E>(), l3_bytes())
	}

	/// [`grid_sections`] of a column-oriented destination on a host with `l3` bytes of L3.
	pub(super) fn sections_for(
		m: usize,
		n: usize,
		k: usize,
		sizeof: usize,
		l3: usize,
	) -> u32 {
		// the kernel's own `tall`, recomputed per depth block `kc`: the condition under which it
		// packs the rhs on the fork
		let per_block = |kc: usize| -> u32 {
			let f = kc.div_ceil(64);
			let tall =
				m >= n.saturating_mul(3) / 2 && m >= l3 / sizeof / 64 / f;
			if tall { 2 } else { 1 }
		};
		let full = u32::try_from(k / DEPTH_BLOCK).unwrap_or(u32::MAX);
		let mut sections = full.saturating_mul(per_block(DEPTH_BLOCK));
		let tail = k % DEPTH_BLOCK;
		if tail > 0 {
			sections = sections.saturating_add(per_block(tail));
		}
		sections
	}

	/// The L3 size the kernel blocks with, from the kernel's own cache query. `gemm-common`
	/// detects its sizes differently (on Linux the kernel scales one core's share of an L3
	/// domain by the physical cores, so several domains add up), and a gate that asks it can
	/// disagree with the kernel about `tall` (colmat-rs#44).
	pub(super) fn l3_bytes() -> usize {
		private_gemm_x86::bench_internals::cache_elems()
			.2
			.saturating_mul(core::mem::size_of::<f64>())
	}

	/// The width at which `team` runs a product of serial time `estimate` through a kernel
	/// route that opens `sections` team sections, or `None` (run sequentially on the caller)
	/// when no width pays: the paying width with the lowest predicted parallel cost.
	pub(crate) fn kernel_width(
		team: &TeamExec<'_>,
		estimate: Duration,
		sections: u32,
	) -> Option<usize> {
		if sections == 0 {
			stats::bump(&stats::GEMM_BELOW_FLOOR);
			return None;
		}
		// the paying width with the lowest predicted parallel cost (`cost::par_width_team`)
		match crate::utils::cost::par_width_team(
			team,
			estimate,
			sections,
			usize::MAX,
		) {
			1 => {
				stats::bump(&stats::GEMM_BELOW_FLOOR);
				None
			},
			width => Some(width),
		}
	}

	/// Calls `f` with an executor of `width` participants of `team` (a sub-team when `width` is
	/// narrower than the team; the members it leaves out stay parked). The team is consumed.
	pub(crate) fn with_fork<R>(
		team: TeamExec<'_>,
		width: usize,
		f: impl FnOnce(&dyn Fork) -> R,
	) -> R {
		stats::bump(&stats::GEMM_TEAM_KERNEL);
		let size = team.size().get();
		let width = width.clamp(1, size);
		if width < size {
			super::note_width(width);
		}
		if width == size {
			return f(&TeamFork {
				team: RefCell::new(team),
				width,
			});
		}
		struct Slot<F, R>(UnsafeCell<(Option<F>, Option<R>)>);
		// SAFETY: a split into the single child `[width]` runs the callback once, on the
		// calling thread (child 0 is led by the caller), so the slot is never shared.
		unsafe impl<F, R> Sync for Slot<F, R> {}
		impl<F, R> Slot<F, R> {
			fn get(&self) -> *mut (Option<F>, Option<R>) {
				self.0.get()
			}
		}
		let slot = Slot(UnsafeCell::new((Some(f), None)));
		team.split(&[width], |_, child| {
			// SAFETY: see `Slot`.
			let (f, out) = unsafe { &mut *slot.get() };
			let f = f.take().expect("one child");
			*out = Some(f(&TeamFork {
				team: RefCell::new(child),
				width,
			}));
		})
		.expect("1 <= width <= size is a valid split");
		slot.0.into_inner().1.expect("the child ran")
	}

	/// The kernel route of [`gemm_team`](super::gemm_team): `None` when `E` has no kernel here.
	pub(crate) fn available<E: 'static>()
	-> Option<(private_gemm_x86::InstrSet, private_gemm_x86::DType)> {
		x86_kernel::<E>()
	}
}

/// The x86 kernel's job tables, per calling thread: grown on demand to
/// [`MilliScratch::required`](private_gemm_x86::MilliScratch::required) and reused by every
/// product the thread runs, so a warm product allocates nothing (faer#223). Only the bytes
/// survive the call: nothing is stored in the team, and the borrow ends with `f`.
///
/// `None` when the tables are already lent out, which is what a product nested on this thread
/// sees; the kernel then allocates its own tables for that call.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn job_tables<R>(
	m: usize,
	n: usize,
	f: impl FnOnce(Option<private_gemm_x86::MilliScratch<'_>>) -> R,
) -> R {
	use private_gemm_x86::MilliScratch;
	thread_local! {
		static TABLES: core::cell::RefCell<Vec<u8>> = const { core::cell::RefCell::new(Vec::new()) };
	}
	TABLES.with(|cell| match cell.try_borrow_mut() {
		Ok(mut tables) => {
			let need = MilliScratch::required(m, n);
			if tables.len() < need {
				tables.resize(need, 0);
			}
			f(Some(MilliScratch::new(&mut tables[..])))
		},
		Err(_) => f(None),
	})
}

/// A plain product on a team token (`dst := alpha * dst + beta * lhs * rhs`, the contract of
/// `gemm::gemm` as [`gemm_tiled`]): on x86_64 with AVX2 the `private_gemm_x86` kernel on the
/// team's members. A product of at most [`TILED_CEILING`](crate::utils::cost::TILED_CEILING)
/// serial work, or one whose destination is short (at most
/// [`SHORT_DESTINATION_MAX_ROWS`](crate::utils::cost::SHORT_DESTINATION_MAX_ROWS) rows), is cut
/// into one tile per member, each a sequential kernel call ([`tile_split`], [`run_tiles`], one
/// section); a longer one with a taller destination is handed to the kernel whole, which packs
/// the shared panels once per depth block and runs its own job queue ([`kernel::with_fork`],
/// width from the gate [`kernel::kernel_width`], sections from [`kernel::grid_sections`]). The route
/// decision lives in
/// [`gemm_tile_route`](crate::utils::cost::gemm_tile_route). Below both gates the same kernel
/// runs on the calling thread. Other targets and dtypes take [`gemm_tiled`].
///
/// A product the kernel runs whole takes its parallel job tables from [`job_tables`], the calling
/// thread's reusable workspace, so a warm product allocates nothing (faer#223); a product that
/// finds that workspace lent out (a nested one) has the kernel allocate the tables instead. The
/// tile route needs no tables.
///
/// # Safety
///
/// As `gemm::gemm`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_team<E: 'static + Copy + Send + Sync>(
	team: TeamExec<'_>,
	m: usize,
	n: usize,
	k: usize,
	ns_per_mac: f64,
	dst: *mut E,
	dst_cs: isize,
	dst_rs: isize,
	read_dst: bool,
	lhs: *const E,
	lhs_cs: isize,
	lhs_rs: isize,
	rhs: *const E,
	rhs_cs: isize,
	rhs_rs: isize,
	alpha: E,
	beta: E,
	conj_lhs: bool,
	conj_rhs: bool,
) {
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	if let Some((feat, dtype)) = kernel::available::<E>() {
		use private_gemm_x86::*;
		// `gemm::gemm` is `dst := alpha * dst + beta * lhs * rhs`, the kernel's
		// `dst := (beta == Add ? dst : 0) + alpha * lhs * rhs`: `alpha` of the call is the
		// identity whenever `read_dst` holds (the plain entry only passes 0 or 1)
		macro_rules! go {
			($call:path, $dst:expr, $lhs:expr, $rhs:expr, $m:expr, $n:expr, $($tail:expr),* $(,)?) => {
				$call(
					dtype,
					IType::U64,
					feat,
					$m,
					$n,
					k,
					$dst as *mut (),
					dst_rs,
					dst_cs,
					core::ptr::null(),
					core::ptr::null(),
					DstKind::Full,
					if read_dst { Accum::Add } else { Accum::Replace },
					$lhs as *const (),
					lhs_rs,
					lhs_cs,
					conj_lhs,
					core::ptr::null(),
					0,
					$rhs as *const (),
					rhs_rs,
					rhs_cs,
					conj_rhs,
					&raw const beta as *const (),
					$($tail),*
				)
			};
		}
		let call = |fork: Option<&dyn Fork>| unsafe {
			match fork {
				Some(fork) => job_tables(m, n, |tables| match tables {
					Some(tables) => {
						go!(gemm_with_scratch, dst, lhs, rhs, m, n, fork, tables)
					},
					None => go!(gemm_with, dst, lhs, rhs, m, n, fork),
				}),
				None => go!(gemm, dst, lhs, rhs, m, n, 1),
			}
		};
		// One sequential kernel call on a tile of the output. The operands travel as macro
		// arguments: a `macro_rules!` body resolves a local name at its definition site, so
		// shadowing them here would not reach it. Only scalars are captured, so this is
		// `Sync` and can be called from a team member (the raw pointers travel as arguments,
		// wrapped in [`SendPtr`] by the caller).
		//
		// # Safety
		//
		// The tile's destination and operands are the caller's, at the strides given to
		// [`gemm_team`].
		let seq = |d: *mut E, l: *const E, r: *const E, m: usize, n: usize| {
			unsafe { go!(gemm, d, l, r, m, n, 1) }
		};
		let estimate = crate::utils::cost::serial_time(
			m.saturating_mul(n).saturating_mul(k),
			ns_per_mac,
		);
		// The kernel's own grid of jobs is `ceil(m / (mf * mr)) * ceil(n / (nf * nr))` with
		// `mf >= 2` and `nf * nr = 32`, which does not follow the team's width: at 64^3 it
		// makes two jobs for eight members, and a short destination leaves the grid without
		// enough row bands. The cost model's route decision (`gemm_tile_route`) instead gives
		// every member a tile of [`tile_grid`], each a sequential kernel call, which balances
		// both dimensions and opens one section instead of two.
		if crate::utils::cost::gemm_tile_route(m, estimate) {
			if let Some(grid) = tile_split(&team, m, n, estimate) {
				// SAFETY: `m`, `n` and the strides are the ones of this call.
				unsafe {
					run_tiles(
						team, m, n, grid, dst, dst_cs, dst_rs, lhs, lhs_rs, rhs,
						rhs_cs, &seq,
					)
				};
				return;
			}
		}
		let sections = kernel::grid_sections::<E>(m, n, k, dst_rs, dst_cs);
		match kernel::kernel_width(&team, estimate, sections) {
			Some(width) => {
				kernel::with_fork(team, width, |fork| call(Some(fork)))
			},
			None => call(None),
		}
		return;
	}
	gemm_tiled::<E>(
		team, m, n, k, ns_per_mac, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs,
		lhs_rs, rhs, rhs_cs, rhs_rs, alpha, beta, conj_lhs, conj_rhs,
	)
}

/// `dst := alpha * dst + beta * lhs * rhs` (the contract of `gemm::gemm`) with the output cut
/// into the tile grid [`tile_split`] picks, one sequential GEMM per member ([`run_tiles`]):
/// the route of targets and dtypes without the x86 kernel, and of the small products the x86
/// route splits. The depth `k` is never split across members, so no cross-member reduction is
/// needed. Each member's call delegates cache blocking to `gemm`; complex products on NEON
/// without FCMA additionally use bounded real output tiles for the four real products.
///
/// Below the floor, or on a single participant, the whole product is one sequential call.
///
/// # Safety
///
/// As `gemm::gemm`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_tiled<E: 'static + Copy + Send + Sync>(
	team: TeamExec<'_>,
	m: usize,
	n: usize,
	k: usize,
	ns_per_mac: f64,
	dst: *mut E,
	dst_cs: isize,
	dst_rs: isize,
	read_dst: bool,
	lhs: *const E,
	lhs_cs: isize,
	lhs_rs: isize,
	rhs: *const E,
	rhs_cs: isize,
	rhs_rs: isize,
	alpha: E,
	beta: E,
	conj_lhs: bool,
	conj_rhs: bool,
) {
	// The generic route: one sequential GEMM per member (four real products for
	// complex types on NEON without FCMA). On x86_64 with
	// AVX2 the team runs the `private_gemm_x86` kernel itself instead ([`gemm_team`]); this is the
	// route of every other target.
	let seq = |dst: *mut E,
	           lhs: *const E,
	           rhs: *const E,
	           m: usize,
	           n: usize| unsafe {
		crate::linalg::matmul::split_complex::gemm(
			m,
			n,
			k,
			dst,
			dst_cs,
			dst_rs,
			read_dst,
			lhs,
			lhs_cs,
			lhs_rs,
			rhs,
			rhs_cs,
			rhs_rs,
			alpha,
			beta,
			conj_lhs,
			conj_rhs,
		)
	};
	let estimate = crate::utils::cost::serial_time(
		m.saturating_mul(n).saturating_mul(k),
		ns_per_mac,
	);
	match tile_split(&team, m, n, estimate) {
		// SAFETY: `m`, `n` and the strides are the ones of this call.
		Some(grid) => unsafe {
			run_tiles(
				team, m, n, grid, dst, dst_cs, dst_rs, lhs, lhs_rs, rhs, rhs_cs,
				&seq,
			)
		},
		None => {
			stats::bump(&stats::GEMM_BELOW_FLOOR);
			seq(dst, lhs, rhs, m, n)
		},
	}
}

/// A mixed real product with an `f64` destination, partitioned into the same disjoint output tiles
/// as [`gemm_tiled`]. Every participant calls `gemm_mixed` sequentially on its own tile; `K` is
/// never split and no partial result is allocated.
///
/// # Safety
///
/// As `gemm::gemm_mixed`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mixed_gemm_tiled<
	Lhs: 'static + Copy + Send + Sync,
	Rhs: 'static + Copy + Send + Sync,
>(
	team: TeamExec<'_>,
	m: usize,
	n: usize,
	k: usize,
	ns_per_mac: f64,
	dst: *mut f64,
	dst_cs: isize,
	dst_rs: isize,
	read_dst: bool,
	lhs: *const Lhs,
	lhs_cs: isize,
	lhs_rs: isize,
	rhs: *const Rhs,
	rhs_cs: isize,
	rhs_rs: isize,
	alpha: f64,
) where
	(Lhs, Rhs): gemm::MixedRealGemmToF64,
{
	let seq = |dst: *mut f64,
	           lhs: *const Lhs,
	           rhs: *const Rhs,
	           m: usize,
	           n: usize| unsafe {
		gemm::gemm_mixed(
			m,
			n,
			k,
			dst,
			dst_cs,
			dst_rs,
			read_dst,
			lhs,
			lhs_cs,
			lhs_rs,
			rhs,
			rhs_cs,
			rhs_rs,
			if read_dst { 1.0 } else { 0.0 },
			alpha,
			gemm::Parallelism::None,
		)
	};
	let estimate = crate::utils::cost::serial_time(
		m.saturating_mul(n).saturating_mul(k),
		ns_per_mac,
	);
	match tile_split(&team, m, n, estimate) {
		// SAFETY: `m`, `n` and the strides are the ones of this call.
		Some(grid) => unsafe {
			run_tiles(
				team, m, n, grid, dst, dst_cs, dst_rs, lhs, lhs_rs, rhs,
				rhs_cs, &seq,
			)
		},
		None => {
			stats::bump(&stats::GEMM_BELOW_FLOOR);
			seq(dst, lhs, rhs, m, n)
		},
	}
}

/// A mixed `c64 × f64 → c64` product partitioned into the same disjoint output tiles as
/// [`gemm_tiled`]. Every participant calls [`crate::linalg::matmul::mixed_c64_product`]
/// sequentially on its own tile; `K` is never split and no partial result is allocated.
///
/// # Safety
///
/// As [`crate::linalg::matmul::mixed_c64_product`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mixed_c64_gemm_tiled(
	team: TeamExec<'_>,
	m: usize,
	n: usize,
	k: usize,
	ns_per_mac: f64,
	dst: *mut crate::c64,
	dst_cs: isize,
	dst_rs: isize,
	read_dst: bool,
	lhs: *const crate::c64,
	lhs_cs: isize,
	lhs_rs: isize,
	rhs: *const f64,
	rhs_cs: isize,
	rhs_rs: isize,
	alpha: crate::c64,
	conj_lhs: bool,
) {
	let seq = |dst: *mut crate::c64,
	           lhs: *const crate::c64,
	           rhs: *const f64,
	           m: usize,
	           n: usize| unsafe {
		crate::linalg::matmul::mixed_c64_product(
			m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, rhs,
			rhs_cs, rhs_rs, alpha, conj_lhs,
		)
	};
	let estimate = crate::utils::cost::serial_time(
		m.saturating_mul(n).saturating_mul(k),
		ns_per_mac,
	);
	match tile_split(&team, m, n, estimate) {
		// SAFETY: `m`, `n` and the strides are the ones of this call.
		Some(grid) => unsafe {
			run_tiles(
				team, m, n, grid, dst, dst_cs, dst_rs, lhs, lhs_rs, rhs,
				rhs_cs, &seq,
			)
		},
		None => {
			stats::bump(&stats::GEMM_BELOW_FLOOR);
			seq(dst, lhs, rhs, m, n)
		},
	}
}

/// The grid `(pm, pn)` in which a product of serial time `estimate` is cut into one tile per
/// member of `team`, or `None` when no grid pays and the caller should run one call instead.
/// [`tile_grid`](self::tile_grid) picks the grid; a grid that cannot use every member of the
/// width must still pay for the participants it does use, because `PAYS` need not be monotone in
/// the width.
///
/// The floor is time, not a count: the serial time of the product (its MACs at the dtype's rate)
/// against `PAYS` times the cost of one section, picking the paying width with the lowest
/// predicted parallel cost. A complex MAC is 4.5 real ones, so the floor of a complex product is
/// that much lower in MACs.
///
/// A decline records [`stats::GEMM_ONE_TILE`] only: the caller decides what a product that no
/// grid splits is, because [`gemm_team`] can still hand it to the kernel's own grid.
fn tile_split(
	team: &TeamExec<'_>,
	m: usize,
	n: usize,
	estimate: core::time::Duration,
) -> Option<(usize, usize)> {
	// one section: the members pack nothing before their own call
	let nt = crate::utils::cost::par_width_team(team, estimate, 1, usize::MAX);
	if nt <= 1 {
		return None;
	}
	let (pm, pn) = tile_grid(m, n, nt);
	if pm * pn <= 1 {
		stats::bump(&stats::GEMM_ONE_TILE);
		return None;
	}
	if pm * pn < nt
		&& !crate::utils::cost::pays_at(
			estimate,
			1,
			team.dispatch_cost(core::num::NonZeroUsize::new(pm * pn).unwrap()),
		)
	{
		return None;
	}
	if pm * pn < team.size().get() {
		note_width(pm * pn);
	}
	Some((pm, pn))
}

/// Runs the grid [`tile_split`] chose: one section ([`run`]) on `pm * pn` members, each running
/// `seq` on the tiles it is dealt, so a member narrower than the grid runs several tiles in a row.
///
/// # Safety
///
/// `dst`, `lhs` and `rhs` address `m x n`, `m x k` and `k x n` matrices at the given strides,
/// `seq` implements `dst := alpha * dst + beta * lhs * rhs` on a sub-rectangle, and the tiles are
/// disjoint parts of the destination that no other thread touches.
#[allow(clippy::too_many_arguments)]
unsafe fn run_tiles<
	E: Copy + Send + Sync,
	Lhs: Copy + Send + Sync,
	Rhs: Copy + Send + Sync,
>(
	team: TeamExec<'_>,
	m: usize,
	n: usize,
	(pm, pn): (usize, usize),
	dst: *mut E,
	dst_cs: isize,
	dst_rs: isize,
	lhs: *const Lhs,
	lhs_rs: isize,
	rhs: *const Rhs,
	rhs_cs: isize,
	seq: &(dyn Fn(*mut E, *const Lhs, *const Rhs, usize, usize) + Sync),
) {
	stats::bump(&stats::GEMM_TILED);
	let (dst, lhs, rhs) = (
		SendPtr(dst),
		SendPtr(lhs as *mut Lhs),
		SendPtr(rhs as *mut Rhs),
	);
	run(team, pm * pn, &|i, parts| {
		// `parts == pm * pn` for every grid `tile_split` returns, since `nt` is clamped to the
		// team's size; round robin keeps a narrower section correct rather than skipping tiles
		let mut t = i;
		while t < pm * pn {
			let (ti, tj) = (t % pm, t / pm);
			let (i0, i1) = grain_range(m, pm, ti, ROW_GRAIN);
			let (j0, j1) = grain_range(n, pn, tj, COL_GRAIN);
			if i1 > i0 && j1 > j0 {
				let d = dst
					.get()
					.wrapping_offset(i0 as isize * dst_rs + j0 as isize * dst_cs);
				let l =
					lhs.get().wrapping_offset(i0 as isize * lhs_rs) as *const Lhs;
				let r =
					rhs.get().wrapping_offset(j0 as isize * rhs_cs) as *const Rhs;
				seq(d, l, r, i1 - i0, j1 - j0);
			}
			t += parts;
		}
	});
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::linalg::matmul::matmul;
	use crate::{Accum, Mat, MatRef, Par, c64};
	use core::sync::atomic::{AtomicUsize, Ordering};
	use core::time::Duration as StdDuration;
	use threadteam::Pool;

	fn team_of(width: usize) -> threadteam::Team {
		Pool::builder()
			.threads(width)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.build()
			.unwrap()
			.into_team(width)
			.expect("an idle pool")
	}

	/// Team tests take turns: one pool at a time, and the dispatch counters are not shared.
	use super::team_turn;

	/// Runs `f` with the authority over a team of `width` participants.
	fn with_par<R>(width: usize, f: impl FnOnce(Par<'_>) -> R) -> R {
		let _turn = team_turn();
		let team = team_of(width);
		let mut exec = team.exec(width);
		exec.team(|team| f(Par::Team(team))).expect("a team token")
	}

	/// `with_team(width)` hands out `width` participants: the calling thread and `width - 1`
	/// reserved workers. `into_team` clamps the width to the pool's, so a pool of `width - 1`
	/// threads would give one participant fewer.
	#[test]
	fn with_team_has_width_participants() {
		for width in [2usize, 3, 4] {
			let size = with_team(width, |par| match par {
				Par::Team(t) => t.size().get(),
				_ => 1,
			});
			assert!(size == width);
		}
		let pool = Pool::builder()
			.threads(3)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.build()
			.unwrap();
		let team = pool.into_team(4).expect("an idle pool");
		assert!(team.size().get() == 3);
	}

	/// `with_team` clamps its width to at least one, and a width of one is `Par::Seq`: the one-off
	/// helper reserves nothing and runs the closure on the calling thread.
	#[test]
	fn with_team_below_two_is_seq() {
		let me = std::thread::current().id();
		for width in [0usize, 1] {
			let (seq, on_caller) = with_team(width, |par| {
				(matches!(par, Par::Seq), std::thread::current().id() == me)
			});
			assert!(seq, "width {width} is not Par::Seq");
			assert!(on_caller, "width {width} left the calling thread");
		}
	}

	fn rand_mat(m: usize, n: usize, seed: u64) -> Mat<f64> {
		let mut x = seed
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		Mat::from_fn(m, n, |_, _| {
			x = x
				.wrapping_mul(6364136223846793005)
				.wrapping_add(1442695040888963407);
			((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
		})
	}

	/// Folds one difference into the running maximum, refusing a non-finite one: `f64::max`
	/// returns its other operand when one side is NaN, so an all-NaN output would satisfy any
	/// tolerance.
	fn max_finite(d: f64, x: f64) -> f64 {
		assert!(x.is_finite(), "non-finite difference {x}");
		d.max(x)
	}

	fn max_diff(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
		let mut d: f64 = 0.0;
		for j in 0..a.ncols() {
			for i in 0..a.nrows() {
				let (av, bv) = (a[(i, j)], b[(i, j)]);
				let x = (av - bv).abs();
				// A non-finite difference is accepted only between two equal infinities: `q`
				// below holds `+inf` at (3, 31) on both routes. A NaN never passes, not even
				// two NaNs of the same bits, whose difference is itself NaN.
				assert!(
					x.is_finite() || (av == bv && av.is_infinite()),
					"{i},{j}: {av} and {bv} differ by {x}"
				);
				// `x` is finite here, or both entries are the same infinity and `x` is NaN,
				// which `f64::max` drops.
				d = d.max(x);
			}
		}
		d
	}

	/// The exception in `max_diff` is for the `+inf` of the 32x32 QR fixture, not for NaNs: two
	/// NaNs of the same bits have a NaN difference, which `f64::max` would drop.
	#[test]
	#[should_panic(expected = "differ by NaN")]
	fn max_diff_rejects_a_nan_on_both_sides() {
		let nan = Mat::<f64>::full(1, 1, f64::NAN);
		max_diff(nan.as_ref(), nan.as_ref());
	}

	#[test]
	fn max_diff_accepts_two_equal_infinities() {
		let inf = Mat::<f64>::full(1, 1, f64::INFINITY);
		assert_eq!(max_diff(inf.as_ref(), inf.as_ref()), 0.0);
	}

	/// Relative comparison for the families below: `max_diff(a, b)` within `1e-10` of the largest
	/// finite magnitude of the reference `a` (at least 1). Non-finite entries stay out of the
	/// scale: the `+inf` of the 32x32 QR fixture would make the bound infinite and let any finite
	/// error through. `max_diff` still requires such entries to be the same infinity on both sides.
	fn assert_within_tolerance(
		a: MatRef<'_, f64>,
		b: MatRef<'_, f64>,
		what: &str,
	) {
		let scale = (0..a.ncols())
			.flat_map(|j| (0..a.nrows()).map(move |i| (i, j)))
			.fold(1.0f64, |m, (i, j)| {
				let v = a[(i, j)].abs();
				if v.is_finite() { m.max(v) } else { m }
			});
		let d = max_diff(a, b);
		assert!(d <= 1e-10 * scale, "{what}: {d} against {scale}");
	}

	/// The 32x32 no-pivoting QR used by `small_qr_on_a_team_is_the_sequential_one`; its `q` holds
	/// `+inf` at (3, 31).
	fn small_qr(mut par: Par<'_>) -> (Mat<f64>, Mat<f64>) {
		use crate::dyn_stack::{MemBuffer, MemStack};
		use crate::linalg::qr::no_pivoting::factor as qrf;
		let n = 32;
		let bs = qrf::recommended_block_size::<f64>(n, n);
		let mut a = rand_mat(n, n, 11);
		let mut q = Mat::<f64>::zeros(bs, n);
		let mut mem = MemBuffer::new(qrf::qr_in_place_scratch::<f64>(
			n,
			n,
			bs,
			par.shape(),
			Default::default(),
		));
		qrf::qr_in_place(
			a.as_mut(),
			q.as_mut(),
			par.reborrow(),
			MemStack::new(&mut mem),
			Default::default(),
		);
		(a, q)
	}

	/// The 200x200 column pivoting QR of the families test: the factor `a` and the Householder
	/// coefficients `h`, which hold an infinity sentinel.
	fn col_piv_qr(par: Par<'_>) -> Vec<Mat<f64>> {
		use crate::dyn_stack::{MemBuffer, MemStack};
		use crate::linalg;
		let n = 200;
		let mut a = rand_mat(n, n, 13);
		let bs = linalg::qr::no_pivoting::factor::recommended_block_size::<f64>(
			n, n,
		);
		let mut h = Mat::<f64>::zeros(bs, n);
		let (mut q, mut qi) = (vec![0usize; n], vec![0usize; n]);
		let req = linalg::qr::col_pivoting::factor::qr_in_place_scratch::<
			usize,
			f64,
		>(n, n, bs, par.shape(), Default::default());
		linalg::qr::col_pivoting::factor::qr_in_place(
			a.as_mut(),
			h.as_mut(),
			&mut q,
			&mut qi,
			par,
			MemStack::new(&mut MemBuffer::new(req)),
			Default::default(),
		);
		vec![a, h]
	}

	/// The comparison the families test applies, on its own column pivoting QR: `h` holds an
	/// infinity, and a copy whose (0, 0) is off by `1e6` must still be rejected.
	#[test]
	#[should_panic(expected = "against")]
	fn tolerance_rejects_a_corrupted_col_pivoting_factor() {
		let h = col_piv_qr(Par::Seq).pop().unwrap();
		let infinite = (0..h.ncols())
			.flat_map(|j| (0..h.nrows()).map(move |i| (i, j)))
			.any(|(i, j)| h[(i, j)].is_infinite());
		assert!(infinite, "the fixture lost its sentinel");
		assert!(h[(0, 0)].is_finite());
		let mut off = h.clone();
		off[(0, 0)] += 1e6;
		assert_within_tolerance(
			h.as_ref(),
			off.as_ref(),
			"column pivoting h with (0, 0) off by 1e6",
		);
	}

	/// An infinity in the reference must not widen the tolerance: the QR fixture's `q` against a
	/// copy whose (0, 0) is off by `1e6` is rejected although (3, 31) is `+inf` on both sides.
	#[test]
	#[should_panic(expected = "against")]
	fn tolerance_ignores_an_infinite_reference_entry() {
		let (_, q) = small_qr(Par::Seq);
		assert_eq!(q[(3, 31)], f64::INFINITY, "the fixture lost its sentinel");
		let mut off = q.clone();
		off[(0, 0)] += 1e6;
		assert_within_tolerance(
			q.as_ref(),
			off.as_ref(),
			"q with (0, 0) off by 1e6",
		);
	}

	/// The guard the manual comparisons rely on, which no `max_diff` test reaches: a NaN must not
	/// fold into the running maximum.
	#[test]
	#[should_panic(expected = "non-finite difference")]
	fn max_finite_rejects_a_nan() {
		max_finite(0.0, f64::NAN);
	}

	/// A factorization too small to pay for a section asks the gates of a team token as the
	/// sequential path does: the same factors to the last bit, and no section opened. The block
	/// apply decides once at its top (`householder.rs`, the floor of the whole apply) and runs its
	/// products sequentially, instead of asking each product and each triangular step.
	#[test]
	fn small_qr_on_a_team_is_the_sequential_one() {
		let n = 32;
		let run = small_qr;
		let (a_seq, q_seq) = run(Par::Seq);
		let (a_team, q_team) = with_par(4, |par| {
			stats::take();
			stats::enable(true);
			let r = run(par);
			stats::enable(false);
			let s = stats::take();
			let sections: usize = s.run.iter().skip(2).sum::<usize>()
				+ s.split.iter().skip(2).sum::<usize>();
			assert_eq!(sections, 0, "a QR {n} opened a section: {s:?}");
			assert_eq!(s.gemm_tiled + s.gemm_team_kernel, 0, "{s:?}");
			r
		});
		// An exactly-zero difference is legitimate here because the team opened no section
		// (`sections` and the GEMM counters above are zero), so both sides run the same
		// one-participant partition. The `max_diff` form does not distinguish `+0.0` from
		// `-0.0`; across thread counts only a tolerance is promised
		// (`docs/reproducibility.md`).
		assert_eq!(max_diff(a_seq.as_ref(), a_team.as_ref()), 0.0);
		assert_eq!(max_diff(q_seq.as_ref(), q_team.as_ref()), 0.0);
	}

	/// The rejection before the width search is against the cheapest width of the table, so it is right
	/// for a table whose cost rises with the width: here 2 us at width 2 and 12 us at width 6, a
	/// 13 us product (two sections) pays at width 2 only, and a 11 us one nowhere.
	#[test]
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	fn kernel_width_rejects_at_the_cheapest_width() {
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, WidthCosts};
		let _turn = team_turn();
		let us = Duration::from_micros;
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(DispatchKind::Team, WidthCosts::new([us(2), us(7), us(12)]));
		let team = Pool::builder()
			.threads(6)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(6)
			.expect("an idle pool");
		let mut exec = team.exec(6);
		exec.team(|team| {
			assert_eq!(kernel::kernel_width(&team, us(13), 2), Some(2));
			assert_eq!(kernel::kernel_width(&team, us(11), 2), None);
			// Four sections: the same 13 us no longer pays at
			// width 2 (3 * 4 * 2 us = 24 us), while 30 us does.
			assert_eq!(kernel::kernel_width(&team, us(13), 4), None);
			assert_eq!(kernel::kernel_width(&team, us(30), 4), Some(2));
			let par = Par::Team(team);
			assert!(crate::utils::cost::par_can_pay_time(&par, us(6), 1));
			assert!(!crate::utils::cost::par_can_pay_time(&par, us(5), 1));
		})
		.expect("a team token");
	}

	/// A measured row can fall with the width (aarch64-apple's team row does): a 7 us product
	/// (two sections) pays at width 6 (1 us) but not at width 2 (3 us), so the search must not stop
	/// at the first width that does not pay.
	#[test]
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	fn kernel_width_finds_the_widest_paying_width_on_a_falling_row() {
		use core::time::Duration;
		use threadteam::{DispatchCosts, DispatchKind, WidthCosts};
		let _turn = team_turn();
		let us = Duration::from_micros;
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(DispatchKind::Team, WidthCosts::new([us(3), us(2), us(1)]));
		let team = Pool::builder()
			.threads(6)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(6)
			.expect("an idle pool");
		let mut exec = team.exec(6);
		exec.team(|team| {
			assert_eq!(kernel::kernel_width(&team, us(7), 2), Some(6));
			assert_eq!(kernel::kernel_width(&team, us(5), 2), None);
		})
		.expect("a team token");
	}

	/// A team of `width` whose dispatch cost row is `anchors` (widths in increasing order).
	fn with_row<R>(
		width: usize,
		anchors: &[(usize, StdDuration)],
		f: impl FnOnce(Par<'_>) -> R,
	) -> R {
		use threadteam::{DispatchCosts, DispatchKind, WidthCosts};
		let _turn = team_turn();
		let costs = DispatchCosts::for_class(threadteam::HostClass::Generic)
			.with(
				DispatchKind::Team,
				WidthCosts::from_anchors(anchors).expect("a valid row"),
			);
		let team = Pool::builder()
			.threads(width)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.dispatch_costs(costs)
			.build()
			.unwrap()
			.into_team(width)
			.expect("an idle pool");
		let mut exec = team.exec(width);
		exec.team(|team| f(Par::Team(team))).expect("a team token")
	}

	/// The width of a region minimises the predicted parallel cost over the widths that pay, every
	/// width considered: on a row that rises past 4 a region that only pays up to 4 stays within
	/// `2..=4` and prefers a narrower width when predicted cost is lower; on a row that falls it
	/// still finds a paying width past one that does not pay; and a cap below the degree searches
	/// inside the cap.
	#[test]
	fn par_width_minimises_predicted_cost_over_paying_widths() {
		use crate::utils::cost::par_width_time_upto;
		let us = StdDuration::from_micros;
		// 1 us at 2, 2 us at 4, 100 us at 8: 6 us of work pays at 2..=4 (not 5..=8), and width 2
		// beats widths 3 and 4 on predicted cost (D(w) + 6/w + (w - 1) * per_task).
		with_row(8, &[(2, us(1)), (4, us(2)), (8, us(100))], |par| {
			assert_eq!(par_width_time_upto(&par, us(6), 1, usize::MAX), 2);
			assert_eq!(par_width_time_upto(&par, us(5), 1, usize::MAX), 2);
			assert_eq!(par_width_time_upto(&par, us(2), 1, usize::MAX), 1);
			// 350 us pays at 8 (3 * 100 <= 350), yet 4 is much faster than 8:
			// at 4: 2 + 87.5 + 3 * per_task (~94 us) vs at 8: 100 + 43.75 + 7 * per_task (~154 us).
			assert_eq!(par_width_time_upto(&par, us(350), 1, usize::MAX), 4);
			// 2000 us: at 8 (100 + 250 + ~10.5 = ~360 us) beats 4 (2 + 500 + ~4.5 = ~506 us).
			assert_eq!(par_width_time_upto(&par, us(2000), 1, usize::MAX), 8);
		});
		// a falling row: 9 us at 4, 1 us at 6 and 8; 3 us pays at 6..=8 (best at 6 with per-task
		// cost), 3 us inside a cap of 5 pays nowhere, and 9 us inside a cap of 5 pays at 2 only
		with_row(
			8,
			&[(2, us(3)), (4, us(9)), (6, us(1)), (8, us(1))],
			|par| {
				assert_eq!(par_width_time_upto(&par, us(3), 1, usize::MAX), 6);
				assert_eq!(par_width_time_upto(&par, us(3), 1, 5), 1);
				assert_eq!(par_width_time_upto(&par, us(9), 1, 5), 2);
			},
		);
		assert_eq!(par_width_time_upto(&Par::Seq, us(1_000_000), 1, usize::MAX), 1);
	}

	/// `with_width` hands the region a sub-team of exactly that width, the whole token at its
	/// degree or more, and `Seq` below two, and the parent keeps its width afterwards.
	#[test]
	fn with_width_runs_on_a_sub_team_of_that_width() {
		use crate::utils::thread::with_width;
		with_par(8, |mut par| {
			stats::enable(true);
			let _ = stats::take();
			for (w, want) in [(3, 3), (8, 8), (9, 8), (1, 1), (0, 1)] {
				let seen = AtomicUsize::new(0);
				let degree = with_width(par.reborrow(), w, |par| {
					let degree = par.degree();
					if let Par::Team(team) = par {
						team.run(|_, _| {
							seen.fetch_add(1, Ordering::Relaxed);
						});
					}
					degree
				});
				assert_eq!(degree, want, "width {w}");
				if want > 1 {
					assert_eq!(seen.load(Ordering::Relaxed), want, "width {w}");
				}
			}
			assert_eq!(par.degree(), 8);
			stats::enable(false);
			let s = stats::take();
			// only the narrowing to 3 is a sub-team; 8 and 9 are the token itself
			assert_eq!(s.width[3], 1, "{s:?}");
			assert_eq!(s.width.iter().sum::<usize>(), 1, "{s:?}");
		});
	}

	/// Every converted family on a team of 8 whose row makes widths `2..=4` the only paying ones:
	/// the regions narrow into `2..=4` (counted, never wider than 4) and the results equal the
	/// sequential ones.
	#[test]
	fn the_families_narrow_their_regions_and_match_sequential() {
		use crate::dyn_stack::{MemBuffer, MemStack};
		use crate::linalg;
		let ns = StdDuration::from_nanos;
		// cheap up to 4, prohibitive from 5 on
		let row = [(2, ns(10)), (4, ns(10)), (5, StdDuration::from_secs(1))];
		type Run = fn(Par<'_>) -> Vec<Mat<f64>>;
		let families: [(&str, Run); 14] = [
			("full pivoting lu", |par| {
				let n = 200;
				let mut a = rand_mat(n, n, 11);
				let (mut p, mut pi, mut q, mut qi) = (
					vec![0usize; n],
					vec![0usize; n],
					vec![0usize; n],
					vec![0usize; n],
				);
				let req =
					linalg::lu::full_pivoting::factor::lu_in_place_scratch::<
						usize,
						f64,
					>(n, n, par.shape(), Default::default());
				linalg::lu::full_pivoting::factor::lu_in_place(
					a.as_mut(),
					&mut p,
					&mut pi,
					&mut q,
					&mut qi,
					par,
					MemStack::new(&mut MemBuffer::new(req)),
					Default::default(),
				);
				vec![a]
			}),
			("partial pivoting lu", |par| {
				let n = 400;
				let mut a = rand_mat(n, n, 12);
				let (mut p, mut pi) = (vec![0usize; n], vec![0usize; n]);
				let req =
					linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<
						usize,
						f64,
					>(n, n, par.shape(), Default::default());
				linalg::lu::partial_pivoting::factor::lu_in_place(
					a.as_mut(),
					&mut p,
					&mut pi,
					par,
					MemStack::new(&mut MemBuffer::new(req)),
					Default::default(),
				);
				vec![a]
			}),
			("column pivoting qr", col_piv_qr),
			("hessenberg", |par| {
				let n = 160;
				let mut a = rand_mat(n, n, 14);
				let bs = 8;
				let mut h = Mat::<f64>::zeros(bs, n - 1);
				let req = linalg::evd::hessenberg::hessenberg_in_place_scratch::<
					f64,
				>(n, bs, par.shape(), Default::default());
				linalg::evd::hessenberg::hessenberg_in_place(
					a.as_mut(),
					h.as_mut(),
					par,
					MemStack::new(&mut MemBuffer::new(req)),
					Default::default(),
				);
				vec![a, h]
			}),
			("tridiagonalization", |par| {
				let n = 200;
				let x = rand_mat(n, n, 15);
				let mut a = &x + x.transpose();
				let bs = 8;
				let mut h = Mat::<f64>::zeros(bs, n - 1);
				let req = linalg::evd::tridiag::tridiag_in_place_scratch::<f64>(
					n,
					par.shape(),
					Default::default(),
				);
				linalg::evd::tridiag::tridiag_in_place(
					a.as_mut(),
					h.as_mut(),
					par,
					MemStack::new(&mut MemBuffer::new(req)),
					Default::default(),
				);
				vec![a, h]
			}),
			("bidiagonalization", |par| {
				let (m, n) = (300, 200);
				let mut a = rand_mat(m, n, 16);
				let bs = 8;
				let mut hl = Mat::<f64>::zeros(bs, n);
				let mut hr = Mat::<f64>::zeros(bs, n - 1);
				let req = linalg::svd::bidiag::bidiag_in_place_scratch::<f64>(
					m,
					n,
					par.shape(),
					Default::default(),
				);
				linalg::svd::bidiag::bidiag_in_place(
					a.as_mut(),
					hl.as_mut(),
					hr.as_mut(),
					par,
					MemStack::new(&mut MemBuffer::new(req)),
					Default::default(),
				);
				vec![a, hl, hr]
			}),
			("bunch kaufman, full pivoting", |par| {
				use linalg::cholesky::lblt::factor::{
					LbltParams, PivotingStrategy,
				};
				let n = 200;
				let x = rand_mat(n, n, 17);
				let mut a = &x + x.transpose();
				let mut sub = crate::diag::Diag::<f64>::zeros(n);
				let (mut p, mut pi) = (vec![0usize; n], vec![0usize; n]);
				let params = LbltParams {
					pivoting: PivotingStrategy::Full,
					..<LbltParams as crate::Auto<f64>>::auto()
				};
				let req =
					linalg::cholesky::lblt::factor::cholesky_in_place_scratch::<
						usize,
						f64,
					>(n, par.shape(), params.into());
				linalg::cholesky::lblt::factor::cholesky_in_place(
					a.as_mut(),
					sub.as_mut(),
					&mut p,
					&mut pi,
					par,
					MemStack::new(&mut MemBuffer::new(req)),
					params.into(),
				);
				vec![a, sub.column_vector().as_mat().to_owned()]
			}),
			("triangular solve", |par| {
				let (n, k) = (100, 512);
				let l = rand_mat(n, n, 18)
					+ Mat::<f64>::identity(n, n) * (n as f64);
				let mut x = rand_mat(n, k, 19);
				linalg::triangular_solve::solve_lower_triangular_in_place(
					l.as_ref(),
					x.as_mut(),
					par,
				);
				vec![x]
			}),
			("matvec, row split", |par| {
				let a = rand_mat(1000, 1000, 20);
				let v = rand_mat(1000, 1, 21);
				let mut y = Mat::<f64>::zeros(1000, 1);
				matmul(
					y.as_mut(),
					Accum::Replace,
					a.as_ref(),
					v.as_ref(),
					1.0,
					par,
				);
				vec![y]
			}),
			("matvec, column split", |par| {
				let a = rand_mat(1000, 1000, 22);
				let v = rand_mat(1000, 1, 23);
				let mut y = Mat::<f64>::zeros(1, 1000);
				matmul(
					y.as_mut(),
					Accum::Replace,
					v.transpose(),
					a.as_ref(),
					1.0,
					par,
				);
				vec![y]
			}),
			("block householder apply", |par| {
				let (m, b, k) = (2000, 8, 256);
				let basis = rand_mat(m, b, 24);
				let factor = Mat::<f64>::from_fn(b, b, |i, j| {
					if i == j {
						1.5
					} else if i < j {
						0.1
					} else {
						0.0
					}
				});
				let mut target = rand_mat(m, k, 25);
				let req = linalg::householder::apply_block_householder_on_the_left_in_place_scratch::<f64>(m, b, k);
				linalg::householder::apply_block_householder_on_the_left_in_place_with_conj(
					basis.as_ref(), factor.as_ref(), crate::Conj::No, target.as_mut(), par, MemStack::new(&mut MemBuffer::new(req)),
				);
				vec![target]
			}),
			("householder factor upgrade", |par| {
				let (rows, b) = (4000, 16);
				let essentials = rand_mat(rows, b, 26);
				let mut factor =
					Mat::<f64>::from_fn(
						b,
						b,
						|i, j| if i == j { 1.25 } else { 0.0 },
					);
				linalg::householder::upgrade_householder_factor(
					factor.as_mut(),
					essentials.as_ref(),
					b,
					1,
					par,
				);
				vec![factor]
			}),
			("sparse product", |par| {
				use crate::sparse::{SparseColMat, Triplet};
				let n = 3000;
				let triplets: Vec<_> = (0..n)
					.flat_map(|j| {
						(0..4).map(move |t| {
							Triplet::new(
								(j * 7 + t * 131) % n,
								j,
								((j + t) as f64).sin(),
							)
						})
					})
					.collect();
				let a = SparseColMat::<usize, f64>::try_new_from_triplets(
					n, n, &triplets,
				)
				.unwrap();
				let c = crate::sparse::linalg::matmul::sparse_sparse_matmul(
					a.as_ref(),
					a.as_ref(),
					1.0,
					par,
				)
				.unwrap();
				vec![c.to_dense()]
			}),
			("tiled product (the non-x86 route)", |par| {
				let (m, n, k) = (301, 263, 190);
				let a = rand_mat(m, k, 27);
				let b = rand_mat(k, n, 28);
				let mut c = Mat::<f64>::zeros(m, n);
				match par {
					Par::Team(team) => unsafe {
						gemm_tiled::<f64>(
							team,
							m,
							n,
							k,
							1.0,
							c.as_ptr_mut(),
							c.col_stride(),
							c.row_stride(),
							false,
							a.as_ptr(),
							a.col_stride(),
							a.row_stride(),
							b.as_ptr(),
							b.col_stride(),
							b.row_stride(),
							0.0,
							1.0,
							false,
							false,
						)
					},
					Par::Seq => matmul(
						c.as_mut(),
						Accum::Replace,
						a.as_ref(),
						b.as_ref(),
						1.0,
						Par::Seq,
					),
				}
				vec![c]
			}),
		];
		for (name, run) in families {
			let want = run(Par::Seq);
			let (got, s) = with_row(8, &row, |par| {
				stats::enable(true);
				let _ = stats::take();
				let got = run(par);
				stats::enable(false);
				(got, stats::take())
			});
			// narrowed into `2..=4` somewhere, and never wider than 4 in a split
			assert!(
				s.width[2..=4].iter().sum::<usize>() > 0,
				"{name}: no region narrowed into 2..=4 ({s:?})"
			);
			// and the family's own region (a split or a flat section, not only the GEMM kernel's
			// fork) ran on a narrowed width in `2..=4`
			assert!(
				s.split[2..=4].iter().sum::<usize>()
					+ s.run[2..=4].iter().sum::<usize>()
					> 0,
				"{name}: no split or section in 2..=4 ({s:?})"
			);
			assert!(
				s.split.iter().skip(5).all(|&c| c == 0),
				"{name}: a split wider than 4 ({s:?})"
			);
			for (k, (a, b)) in want.iter().zip(got.iter()).enumerate() {
				assert_within_tolerance(
					a.as_ref(),
					b.as_ref(),
					&alloc::format!("{name} output {k}"),
				);
			}
		}
	}

	/// `Never` keeps the whole call sequential, the compact-factor upgrade after the steps included,
	/// even where the upgrade's own gate would pay (a 33 x 9 column pivoting QR at block 9 and a
	/// bidiagonalization, on a row that makes every width up to 4 cheap).
	#[test]
	fn never_reaches_the_compact_factor_upgrades() {
		use crate::dyn_stack::{MemBuffer, MemStack};
		use crate::linalg;
		use crate::utils::cost::ParThreshold;
		let ns = StdDuration::from_nanos;
		let row = [(2, ns(10)), (4, ns(10)), (5, StdDuration::from_secs(1))];
		let s = with_row(8, &row, |mut par| {
			stats::enable(true);
			let _ = stats::take();
			{
				use linalg::qr::col_pivoting::factor::*;
				let (m, n) = (33, 9);
				let mut a = rand_mat(m, n, 31);
				let mut h = Mat::<f64>::zeros(n, n);
				let (mut q, mut qi) = (vec![0usize; n], vec![0usize; n]);
				let params = ColPivQrParams {
					par_threshold: ParThreshold::Never,
					..<ColPivQrParams as crate::Auto<f64>>::auto()
				};
				let req = qr_in_place_scratch::<usize, f64>(
					m,
					n,
					n,
					par.shape(),
					params.into(),
				);
				qr_in_place(
					a.as_mut(),
					h.as_mut(),
					&mut q,
					&mut qi,
					par.reborrow(),
					MemStack::new(&mut MemBuffer::new(req)),
					params.into(),
				);
			}
			{
				use linalg::svd::bidiag::*;
				let (m, n) = (300, 200);
				let mut a = rand_mat(m, n, 32);
				let mut hl = Mat::<f64>::zeros(8, n);
				let mut hr = Mat::<f64>::zeros(8, n - 1);
				let params = BidiagParams {
					par_threshold: ParThreshold::Never,
					..<BidiagParams as crate::Auto<f64>>::auto()
				};
				let req = bidiag_in_place_scratch::<f64>(
					m,
					n,
					par.shape(),
					params.into(),
				);
				bidiag_in_place(
					a.as_mut(),
					hl.as_mut(),
					hr.as_mut(),
					par,
					MemStack::new(&mut MemBuffer::new(req)),
					params.into(),
				);
			}
			stats::enable(false);
			stats::take()
		});
		let parallel = s.run.iter().skip(2).sum::<usize>()
			+ s.split.iter().skip(2).sum::<usize>()
			+ s.gemm_tiled
			+ s.gemm_team_kernel;
		assert_eq!(parallel, 0, "{s:?}");
	}

	/// The producer dealing of `for_each_child` (#111): every item exactly once, each on a child
	/// of an even share of the team, on the flat path, on the recursive one (more blocks than
	/// `FLAT_JOBS`, or a producer over `FLAT_BYTES`: `map_with` keeps its 512-byte state inline),
	/// with item, block and team counts that do not divide each other.
	#[test]
	fn for_each_child_deals_every_item_once() {
		use rayon::prelude::*;
		for (width, len, n_jobs, big) in [
			(8usize, 1000usize, 7usize, false),
			(8, 1000, 7, true),
			(70, 1000, 70, false),
			(70, 333, 69, true),
			(5, 3, 5, false),
		] {
			with_par(width, |par| {
				let Par::Team(team) = par else { unreachable!() };
				let seen: Vec<AtomicUsize> =
					(0..len).map(|_| AtomicUsize::new(0)).collect();
				let widths: Vec<AtomicUsize> =
					(0..len).map(|_| AtomicUsize::new(0)).collect();
				let f = |i: usize, child: TeamExec<'_>| {
					seen[i].fetch_add(1, Ordering::Relaxed);
					widths[i].store(child.size().get(), Ordering::Relaxed);
				};
				if big {
					core::assert!(
						core::mem::size_of::<[u8; 512]>() > FLAT_BYTES
					);
					for_each_child(
						team,
						n_jobs,
						(0..len).into_par_iter().map_with([0u8; 512], |_, i| i),
						f,
					);
				} else {
					for_each_child(team, n_jobs, (0..len).into_par_iter(), f);
				}
				let jobs = n_jobs.min(len).min(width);
				let (lo, hi) = (width / jobs, width.div_ceil(jobs));
				for i in 0..len {
					core::assert_eq!(
						seen[i].load(Ordering::Relaxed),
						1,
						"{width} {len} {n_jobs} {big}: item {i}"
					);
					let w = widths[i].load(Ordering::Relaxed);
					core::assert!(
						lo <= w && w <= hi,
						"{width} {len} {n_jobs} {big}: item {i} on a child of {w}"
					);
				}
			});
		}
	}

	/// A panic in one block reaches the caller after every block has finished, the items are
	/// dropped once each, and the team stays usable.
	#[test]
	fn for_each_child_unwinds_and_keeps_the_team() {
		use rayon::prelude::*;
		use std::panic::{AssertUnwindSafe, catch_unwind};
		struct Counted<'a>(&'a AtomicUsize);
		impl Drop for Counted<'_> {
			fn drop(&mut self) {
				self.0.fetch_add(1, Ordering::Relaxed);
			}
		}
		for width in [8usize, 70] {
			with_par(width, |mut par| {
				let dropped = AtomicUsize::new(0);
				let made = AtomicUsize::new(0);
				let r = catch_unwind(AssertUnwindSafe(|| {
					let Par::Team(team) = par.reborrow() else {
						unreachable!()
					};
					for_each_child(
						team,
						width,
						(0..1000usize).into_par_iter().map(|i| {
							made.fetch_add(1, Ordering::Relaxed);
							(i, Counted(&dropped))
						}),
						|(i, _c), _| {
							if i == 500 {
								panic!("block failure");
							}
						},
					);
				}));
				core::assert!(r.is_err());
				core::assert_eq!(
					dropped.load(Ordering::Relaxed),
					made.load(Ordering::Relaxed)
				);
				// the team still works
				let Par::Team(team) = par.reborrow() else {
					unreachable!()
				};
				let hits = AtomicUsize::new(0);
				for_each_child(
					team,
					width,
					(0..100usize).into_par_iter(),
					|_, _| {
						hits.fetch_add(1, Ordering::Relaxed);
					},
				);
				core::assert_eq!(hits.load(Ordering::Relaxed), 100);
			});
		}
	}

	/// `par_pays_time` is `ParShape::pays` without the shape.
	#[test]
	fn par_pays_time_is_the_shape_gate() {
		use crate::utils::cost::par_pays_time;
		use core::time::Duration;
		with_par(6, |par| {
			let shape = par.shape();
			for &us in &[0u64, 1, 3, 5, 8, 12, 30, 1000] {
				for sections in 1..=3 {
					for width in 1..=8usize {
						let est = Duration::from_micros(us);
						let w =
							core::num::NonZeroUsize::new(width.min(6)).unwrap();
						let want = width >= 2 && shape.pays(est, sections, w);
						assert_eq!(
							par_pays_time(&par, est, sections, width),
							want,
							"{us} us, {sections}, {width}"
						);
					}
				}
			}
		});
		assert!(!par_pays_time(&Par::Seq, Duration::from_secs(1), 1, 4));
	}

	#[test]
	fn grid_uses_the_team_and_stays_in_bounds() {
		for nt in 1..=12 {
			for &(m, n) in &[
				(2048, 2048),
				(4096, 64),
				(64, 4096),
				(100, 7),
				(8, 4),
				(1, 1000),
			] {
				let (pm, pn) = tile_grid(m, n, nt);
				assert!(pm * pn <= nt && pm >= 1 && pn >= 1, "{m}x{n} nt={nt}");
				// the tiles partition the output
				let mut rows = 0;
				for i in 0..pm {
					let (a, b) = grain_range(m, pm, i, ROW_GRAIN);
					assert_eq!(a, rows);
					rows = b;
				}
				assert_eq!(rows, m);
				let mut cols = 0;
				for j in 0..pn {
					let (a, b) = grain_range(n, pn, j, COL_GRAIN);
					assert_eq!(a, cols);
					cols = b;
				}
				assert_eq!(cols, n);
			}
		}
		assert_eq!(tile_grid(2048, 2048, 6).0 * tile_grid(2048, 2048, 6).1, 6);
	}

	#[test]
	fn gemm_on_the_team_matches_sequential() {
		with_par(6, |mut par| {
			for &(m, n, k) in &[
				(512, 512, 512),
				(257, 301, 129),
				(4096, 64, 64),
				(64, 4096, 64),
				(1000, 33, 500),
			] {
				let a = rand_mat(m, k, 1);
				let b = rand_mat(k, n, 2);
				for beta in [Accum::Replace, Accum::Add] {
					let mut want = rand_mat(m, n, 3);
					let mut got = want.clone();
					matmul(
						want.as_mut(),
						beta,
						a.as_ref(),
						b.as_ref(),
						1.5,
						Par::Seq,
					);
					matmul(
						got.as_mut(),
						beta,
						a.as_ref(),
						b.as_ref(),
						1.5,
						par.reborrow(),
					);
					assert!(
						max_diff(want.as_ref(), got.as_ref()) < 1e-10,
						"{m}x{n}x{k}"
					);
				}
				// transposed and strided operands
				let mut want = Mat::<f64>::zeros(m, n);
				let mut got = Mat::<f64>::zeros(m, n);
				let at = a.transpose().to_owned();
				matmul(
					want.as_mut(),
					Accum::Replace,
					at.transpose(),
					b.as_ref(),
					1.0,
					Par::Seq,
				);
				matmul(
					got.as_mut(),
					Accum::Replace,
					at.transpose(),
					b.as_ref(),
					1.0,
					par.reborrow(),
				);
				assert!(max_diff(want.as_ref(), got.as_ref()) < 1e-10);
			}
			// complex
			let (m, n, k) = (300, 280, 200);
			let a = Mat::<c64>::from_fn(m, k, |i, j| {
				c64::new(
					i as f64 * 0.01 - j as f64 * 0.003,
					(i + j) as f64 * 0.002,
				)
			});
			let b = Mat::<c64>::from_fn(k, n, |i, j| {
				c64::new(
					(i * j % 7) as f64 * 0.1,
					i as f64 * 0.01 - j as f64 * 0.01,
				)
			});
			let mut want = Mat::<c64>::zeros(m, n);
			let mut got = Mat::<c64>::zeros(m, n);
			matmul(
				want.as_mut(),
				Accum::Replace,
				a.as_ref(),
				b.as_ref(),
				c64::new(1.0, 0.0),
				Par::Seq,
			);
			matmul(
				got.as_mut(),
				Accum::Replace,
				a.as_ref(),
				b.as_ref(),
				c64::new(1.0, 0.0),
				par.reborrow(),
			);
			let mut d: f64 = 0.0;
			for j in 0..n {
				for i in 0..m {
					d = max_finite(
						d,
						(want[(i, j)] - got[(i, j)]).norm_sqr().sqrt(),
					);
				}
			}
			assert!(d < 1e-9);
		});
	}

	/// faer#223: the kernel's parallel job tables come from the calling thread's workspace, which
	/// grows with the product and is reused afterwards. A grow -> shrink sequence on one thread
	/// still matches the sequential route, and the workspace only moves where the tables live, so
	/// each dtype keeps the precision its own route has.
	#[test]
	fn gemm_team_reuses_its_workspace_across_shapes() {
		// grow, then shrink below the first product, on the thread that holds the team
		let shapes =
			[(96usize, 128usize, 64usize), (384, 320, 256), (48, 32, 16)];

		/// The largest entry-wise difference, refusing a non-finite one: `max` would drop a NaN
		/// and let it pass.
		fn spread(diffs: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
			let mut d: f64 = 0.0;
			let mut scale: f64 = 0.0;
			for (diff, want) in diffs {
				assert!(diff.is_finite(), "non-finite difference");
				d = d.max(diff);
				scale = scale.max(want);
			}
			(d, scale)
		}

		with_par(4, |mut par| {
			for &(m, n, k) in &shapes {
				let a = rand_mat(m, k, 1);
				let b = rand_mat(k, n, 2);
				let mut want = rand_mat(m, n, 3);
				let mut got = want.clone();
				matmul(
					want.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					Par::Seq,
				);
				matmul(
					got.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					par.reborrow(),
				);
				let (d, scale) = spread(
					(0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(
						|(i, j)| {
							(
								(want[(i, j)] - got[(i, j)]).abs(),
								want[(i, j)].abs(),
							)
						},
					),
				);
				assert!(
					d <= 1e-13 * (1.0 + scale) * (k as f64).sqrt().max(1.0),
					"f64 {m}x{n}x{k}: {d}"
				);
			}

			// complex, the same bound on the magnitude of the difference
			for &(m, n, k) in &shapes {
				let a = Mat::<c64>::from_fn(m, k, |i, j| {
					c64::new(
						i as f64 * 0.01 - j as f64 * 0.003,
						(i + j) as f64 * 0.002,
					)
				});
				let b = Mat::<c64>::from_fn(k, n, |i, j| {
					c64::new(
						(i * j % 7) as f64 * 0.1,
						i as f64 * 0.01 - j as f64 * 0.01,
					)
				});
				let mut want = Mat::<c64>::zeros(m, n);
				let mut got = Mat::<c64>::zeros(m, n);
				matmul(
					want.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					c64::new(1.0, 0.0),
					Par::Seq,
				);
				matmul(
					got.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					c64::new(1.0, 0.0),
					par.reborrow(),
				);
				let (d, scale) = spread(
					(0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(
						|(i, j)| {
							(
								(want[(i, j)] - got[(i, j)]).norm_sqr().sqrt(),
								want[(i, j)].norm_sqr().sqrt(),
							)
						},
					),
				);
				assert!(
					d <= 1e-13 * (1.0 + scale) * (k as f64).sqrt().max(1.0),
					"c64 {m}x{n}x{k}: {d}"
				);
			}

			// single precision: its own epsilon, not the double one
			for &(m, n, k) in &shapes {
				let a = Mat::<f32>::from_fn(m, k, |i, j| {
					(i as f32 * 0.01 - j as f32 * 0.003).sin()
				});
				let b = Mat::<f32>::from_fn(k, n, |i, j| {
					((i * j % 7) as f32 * 0.1).cos()
				});
				let mut want = Mat::<f32>::zeros(m, n);
				let mut got = Mat::<f32>::zeros(m, n);
				matmul(
					want.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					Par::Seq,
				);
				matmul(
					got.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					par.reborrow(),
				);
				let (d, scale) = spread(
					(0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(
						|(i, j)| {
							(
								(want[(i, j)] - got[(i, j)]).abs() as f64,
								want[(i, j)].abs() as f64,
							)
						},
					),
				);
				assert!(
					d <= 2e-5 * (1.0 + scale) * (k as f64).sqrt().max(1.0),
					"f32 {m}x{n}x{k}: {d}"
				);
			}

			// complex single precision, at the same epsilon
			for &(m, n, k) in &shapes {
				let a = Mat::<crate::c32>::from_fn(m, k, |i, j| {
					crate::c32::new(i as f32 * 0.01, (i + j) as f32 * 0.002)
				});
				let b = Mat::<crate::c32>::from_fn(k, n, |i, j| {
					crate::c32::new(
						(i * j % 7) as f32 * 0.1,
						i as f32 * 0.01 - j as f32 * 0.01,
					)
				});
				let mut want = Mat::<crate::c32>::zeros(m, n);
				let mut got = Mat::<crate::c32>::zeros(m, n);
				matmul(
					want.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					crate::c32::new(1.0, 0.0),
					Par::Seq,
				);
				matmul(
					got.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					crate::c32::new(1.0, 0.0),
					par.reborrow(),
				);
				let (d, scale) = spread(
					(0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(
						|(i, j)| {
							(
								(want[(i, j)] - got[(i, j)]).norm_sqr().sqrt()
									as f64,
								want[(i, j)].norm_sqr().sqrt() as f64,
							)
						},
					),
				);
				assert!(
					d <= 2e-5 * (1.0 + scale) * (k as f64).sqrt().max(1.0),
					"c32 {m}x{n}x{k}: {d}"
				);
			}
		});
	}

	/// faer#223: a product nested on the thread that already holds the workspace gets no tables
	/// from it (the kernel allocates its own for that call) instead of panicking on the borrow.
	#[test]
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	fn job_tables_are_not_lent_twice() {
		super::job_tables(8, 8, |outer| {
			assert!(outer.is_some(), "the first product gets the workspace");
			super::job_tables(8, 8, |inner| {
				assert!(inner.is_none(), "a nested product must fall back")
			});
		});
	}

	/// The floor is the serial time against the cost of a section, per dtype: a complex product
	/// reaches it at a quarter (4.5 times fewer MACs) of the real one. The old team floor counted
	/// MACs of every dtype against the real one and kept `c64` `64^3` (43 us serial) sequential.
	#[test]
	fn the_team_floor_is_per_dtype() {
		// the grid of `gemm_tiled` (no x86 kernel) or the kernel on the team's members
		let engaged = |st: &stats::Stats| st.gemm_tiled + st.gemm_team_kernel;
		let before =
			|m: usize, n: usize, k: usize, par: &mut Par<'_>, cplx: bool| {
				stats::enable(true);
				let _ = stats::take();
				if cplx {
					let a = Mat::<c64>::from_fn(m, k, |i, j| {
						c64::new((i + j) as f64, 1.0)
					});
					let b = Mat::<c64>::from_fn(k, n, |i, j| {
						c64::new(i as f64, j as f64)
					});
					let mut d = Mat::<c64>::zeros(m, n);
					matmul(
						d.as_mut(),
						Accum::Replace,
						a.as_ref(),
						b.as_ref(),
						c64::new(1.0, 0.0),
						par.reborrow(),
					);
				} else {
					let a = rand_mat(m, k, 1);
					let b = rand_mat(k, n, 2);
					let mut d = Mat::<f64>::zeros(m, n);
					matmul(
						d.as_mut(),
						Accum::Replace,
						a.as_ref(),
						b.as_ref(),
						1.0,
						par.reborrow(),
					);
				}
				let st = stats::take();
				stats::enable(false);
				st
			};
		with_par(6, |mut par| {
			// c64 64^3: 43 us serial, far above 3 sections' worth on every host table
			let st = before(64, 64, 64, &mut par, true);
			assert_eq!(st.gemm_below_floor, 0, "{st:?}");
			assert_eq!(engaged(&st), 1, "{st:?}");
			// f64 20^3 (8 ki MACs, 0.3 us) is below any floor
			let st = before(20, 20, 20, &mut par, false);
			assert_eq!(engaged(&st), 0, "{st:?}");
			// f64 192^3 (7 M MACs, 262 us) is above every floor
			let st = before(192, 192, 192, &mut par, false);
			assert_eq!(engaged(&st), 1, "{st:?}");
		});
	}

	#[test]
	fn teams_of_odd_and_unit_width_match_sequential() {
		let (m, n, k) = (300, 200, 250);
		let a = rand_mat(m, k, 1);
		let b = rand_mat(k, n, 2);
		let mut want = Mat::<f64>::zeros(m, n);
		matmul(
			want.as_mut(),
			Accum::Replace,
			a.as_ref(),
			b.as_ref(),
			1.0,
			Par::Seq,
		);
		for width in [1usize, 3, 5] {
			let mut got = Mat::<f64>::zeros(m, n);
			with_par(width, |par| {
				matmul(
					got.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					par,
				)
			});
			assert!(
				max_diff(want.as_ref(), got.as_ref()) < 1e-12,
				"width = {width}"
			);
		}
	}

	#[test]
	fn for_each_deals_every_item_once_and_nests() {
		with_par(6, |mut par| {
			for jobs in [1usize, 2, 3, 6, 9] {
				let hits: Vec<AtomicUsize> =
					(0..13).map(|_| AtomicUsize::new(0)).collect();
				crate::utils::thread::for_each_with_par(
					par.reborrow(),
					jobs,
					rayon::iter::IntoParallelIterator::into_par_iter(
						0..13usize,
					),
					|i, child| {
						hits[i].fetch_add(1, Ordering::Relaxed);
						// a job receives a share of the team no wider than the team
						assert!(child.degree() <= 6);
					},
				);
				assert!(
					hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
					"jobs = {jobs}"
				);
			}
		});
	}

	#[test]
	fn join_raw_leaves_match_the_width() {
		for n in [2usize, 3, 5, 6] {
			let widths = std::sync::Mutex::new(Vec::new());
			with_par(n, |par| {
				crate::utils::thread::join_raw(
					|p| widths.lock().unwrap().push(p.degree()),
					|p| widths.lock().unwrap().push(p.degree()),
					par,
				)
			});
			let mut w = widths.into_inner().unwrap();
			w.sort_unstable();
			let half = n / 2;
			assert_eq!(w, vec![half, n - half], "n = {n}");
		}
	}

	#[test]
	fn lu_qr_cholesky_on_the_team_match_sequential() {
		use crate::Side;
		use crate::linalg::solvers::{Llt, Qr};
		with_par(6, |mut par| {
			for n in [200usize, 513] {
				let a = rand_mat(n, n, 7);
				let b = rand_mat(n, 5, 8);
				// LU (partial pivoting) through the solver entry points with an explicit Par
				let lu = |par: Par| {
					let mut f = a.clone();
					let mut perm = vec![0usize; n];
					let mut perm_inv = vec![0usize; n];
					let mut mem = dyn_stack::MemBuffer::new(
						crate::linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<usize, f64>(n, n, par.shape(), Default::default()),
					);
					crate::linalg::lu::partial_pivoting::factor::lu_in_place(
						f.as_mut(),
						&mut perm,
						&mut perm_inv,
						par,
						dyn_stack::MemStack::new(&mut mem),
						Default::default(),
					);
					f
				};
				let want = lu(Par::Seq);
				let got = lu(par.reborrow());
				assert!(
					max_diff(want.as_ref(), got.as_ref()) < 1e-8,
					"lu n = {n}"
				);
				// QR
				let mut r_want = a.clone();
				let mut r_got = a.clone();
				let qr = |m: &mut Mat<f64>, par: Par| {
					let bs = crate::linalg::qr::no_pivoting::factor::recommended_block_size::<f64>(n, n);
					let mut h = Mat::<f64>::zeros(bs, n);
					let mut mem = dyn_stack::MemBuffer::new(
						crate::linalg::qr::no_pivoting::factor::qr_in_place_scratch::<f64>(n, n, bs, par.shape(), Default::default()),
					);
					crate::linalg::qr::no_pivoting::factor::qr_in_place(
						m.as_mut(),
						h.as_mut(),
						par,
						dyn_stack::MemStack::new(&mut mem),
						Default::default(),
					);
				};
				qr(&mut r_want, Par::Seq);
				qr(&mut r_got, par.reborrow());
				assert!(
					max_diff(r_want.as_ref(), r_got.as_ref()) < 1e-8,
					"qr n = {n}"
				);
				let _ = (&b, Side::Lower);
				let _: Option<(Llt<f64>, Qr<f64>)> = None;
				// Cholesky of a well conditioned SPD matrix
				let spd = {
					let mut s = Mat::<f64>::zeros(n, n);
					matmul(
						s.as_mut(),
						Accum::Replace,
						a.transpose(),
						a.as_ref(),
						1.0,
						Par::Seq,
					);
					for i in 0..n {
						s[(i, i)] += n as f64;
					}
					s
				};
				let ch = |par: Par| {
					let mut f = spd.clone();
					let mut mem = dyn_stack::MemBuffer::new(
						crate::linalg::cholesky::llt::factor::cholesky_in_place_scratch::<f64>(n, par.shape(), Default::default()),
					);
					crate::linalg::cholesky::llt::factor::cholesky_in_place(
						f.as_mut(),
						Default::default(),
						par,
						dyn_stack::MemStack::new(&mut mem),
						Default::default(),
					)
					.unwrap();
					f
				};
				let want = ch(Par::Seq);
				let got = ch(par.reborrow());
				// compare the lower triangles
				let mut d: f64 = 0.0;
				for j in 0..n {
					for i in j..n {
						d = max_finite(d, (want[(i, j)] - got[(i, j)]).abs());
					}
				}
				assert!(d < 1e-8, "cholesky n = {n}: {d}");
			}
		});
	}

	/// Dispatch counters of `f`, which runs on a team of `width`.
	fn counted<R>(
		width: usize,
		f: impl FnOnce(Par<'_>) -> R,
	) -> (R, stats::Stats) {
		with_par(width, |par| {
			stats::enable(true);
			let _ = stats::take();
			let r = f(par);
			let st = stats::take();
			stats::enable(false);
			(r, st)
		})
	}

	#[test]
	fn sparse_matmul_on_a_team_runs_on_the_team() {
		use crate::sparse::{SparseColMat, Triplet};
		let n = 3000;
		let triplets: Vec<_> = (0..n)
			.flat_map(|j| {
				(0..4).map(move |t| {
					let i = (j * 7 + t * 131) % n;
					Triplet::new(i, j, ((i + 2 * j) as f64).sin())
				})
			})
			.collect();
		let a =
			SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &triplets)
				.unwrap();
		let want = crate::sparse::linalg::matmul::sparse_sparse_matmul(
			a.as_ref(),
			a.as_ref(),
			1.0,
			Par::Seq,
		)
		.unwrap();
		let (got, st) = counted(4, |par| {
			crate::sparse::linalg::matmul::sparse_sparse_matmul(
				a.as_ref(),
				a.as_ref(),
				1.0,
				par,
			)
			.unwrap()
		});
		// the numeric phase forked the team into its four jobs; raw Rayon would record nothing
		assert!(st.split.get(4).copied().unwrap_or(0) >= 1, "{:?}", st.split);
		assert!(
			max_diff(want.to_dense().as_ref(), got.to_dense().as_ref()) < 1e-12
		);
	}

	#[test]
	fn lu_swap_stage_forks_the_team_it_is_handed() {
		// The recursion on a wide panel: every trailing update is a few hundred MACs and stays
		// sequential, while the top-level swap stage applies 32 swaps to the 8160 columns right
		// of the panel, so a split recorded here is the swap stage's (`lu_in_place` would add
		// the solve of those columns). Since #276 a swap stage has columns on one side only, and
		// that side takes the whole team (#296).
		let (m, n) = (32, 8192);
		let a = rand_mat(m, n, 11);
		let lu =
			|par: Par| {
				let mut f = a.clone();
				let mut trans = vec![0usize; m];
				crate::linalg::lu::partial_pivoting::factor::lu_in_place_recursion(
				f.as_mut(), 0, m, &mut trans, par, Default::default(),
			);
				(f, trans)
			};
		let want = lu(Par::Seq);
		let (got, st) = counted(6, lu);
		assert!(st.split.iter().skip(2).any(|&c| c > 0), "{:?}", st.split);
		assert_eq!(want.1, got.1);
		assert!(max_diff(want.0.as_ref(), got.0.as_ref()) < 1e-8);
	}

	#[test]
	fn lu_swap_stage_forks_a_square_matrix_too() {
		// The shape people actually call. On a square matrix every recursion level narrows the
		// matrix to the panel's own columns, so the swap stage has columns on one side only and
		// that side takes the whole team -- the two-sided form the old test asserted is not
		// reached here (that is #296). It must still fork.
		//
		// `ParThreshold::Fixed(0)` is deliberate: the derived floor comes from measured dispatch
		// rates and therefore decides differently on different hosts, and this assertion is about
		// the split the stage makes, not about the gate. Without it the test is a statement about
		// the machine that ran it.
		let n = 513;
		let a = rand_mat(n, n, 11);
		let mut params: crate::Spec<
			crate::linalg::lu::partial_pivoting::factor::PartialPivLuParams,
			f64,
		> = Default::default();
		params.config.par_threshold =
			crate::utils::cost::ParThreshold::Fixed(0);
		let lu = |par: Par| {
			let mut f = a.clone();
			let mut perm = vec![0usize; n];
			let mut perm_inv = vec![0usize; n];
			let mut mem = dyn_stack::MemBuffer::new(
				crate::linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<usize, f64>(
					n,
					n,
					par.shape(),
					params,
				),
			);
			crate::linalg::lu::partial_pivoting::factor::lu_in_place(
				f.as_mut(),
				&mut perm,
				&mut perm_inv,
				par,
				dyn_stack::MemStack::new(&mut mem),
				params,
			);
			f
		};
		let want = lu(Par::Seq);
		let (got, st) = counted(6, lu);
		assert!(st.split.iter().skip(2).any(|&w| w > 0), "{:?}", st.split);
		assert!(max_diff(want.as_ref(), got.as_ref()) < 1e-8);
	}

	#[test]
	fn join_sized_on_a_team_hands_out_exactly_the_team() {
		use rayon::iter::IntoParallelIterator;
		for left in 0..=7usize {
			let active = AtomicUsize::new(0);
			let peak = AtomicUsize::new(0);
			let widths = [AtomicUsize::new(0), AtomicUsize::new(0)];
			with_par(6, |par| {
				let side = |which: usize, par: Par<'_>| {
					let jobs = par.degree();
					widths[which].store(jobs, Ordering::Relaxed);
					crate::utils::thread::for_each_with_par(
						par,
						jobs,
						(0..jobs).into_par_iter(),
						|_, _| {
							let now = active.fetch_add(1, Ordering::AcqRel) + 1;
							peak.fetch_max(now, Ordering::AcqRel);
							std::thread::sleep(
								std::time::Duration::from_millis(3),
							);
							active.fetch_sub(1, Ordering::AcqRel);
						},
					);
				};
				crate::utils::thread::join_sized(
					par,
					left,
					|p| side(0, p),
					|p| side(1, p),
				);
			});
			assert_eq!(
				widths[0].load(Ordering::Relaxed)
					+ widths[1].load(Ordering::Relaxed),
				6,
				"left = {left}"
			);
			assert!(peak.load(Ordering::Relaxed) <= 6, "left = {left}");
		}
	}
	#[test]
	fn a_team_of_one_behaves_exactly_like_seq() {
		use crate::utils::cost::{ParThreshold, par_width, rate};
		// it reads the process-wide counters
		let _turn = team_turn();
		threadteam::Exec::serial()
			.team(|team| {
				let par = Par::Team(team);
				assert_eq!(par.degree(), 1);
				// no gate pays on a single participant, however large the work
				assert_eq!(
					par_width::<f64>(&par, 1 << 40, rate::gemm_mac(), 1),
					1
				);
				assert!(!crate::utils::cost::join_pays::<f64>(
					&par,
					1 << 40,
					rate::gemm_mac(),
					1
				));
				assert_eq!(
					ParThreshold::Derived.region_width::<f64>(
						&par,
						1 << 40,
						rate::gemm_mac(),
						1
					),
					1
				);
				// and the product equals the sequential one, with no team section at all
				let a = rand_mat(200, 150, 1);
				let b = rand_mat(150, 180, 2);
				let mut want = Mat::<f64>::zeros(200, 180);
				let mut got = Mat::<f64>::zeros(200, 180);
				matmul(
					want.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					Par::Seq,
				);
				stats::enable(true);
				let _ = stats::take();
				matmul(
					got.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					par,
				);
				let st = stats::take();
				stats::enable(false);
				// A team of one participant is the sequential partition, so an exactly-zero
				// difference here is not a cross-thread-count claim (`docs/reproducibility.md`).
				assert_eq!(max_diff(want.as_ref(), got.as_ref()), 0.0);
				assert_eq!(st.gemm_team_kernel + st.gemm_tiled, 0, "{st:?}");
			})
			.unwrap();
	}

	/// The triangular products (the Cholesky trailing update) used to pass the team size to the
	/// `private_gemm_x86` kernel, outside the team. A team that pays now recurses on the team,
	/// its rectangular blocks reaching `gemm_tiled`.
	#[test]
	fn triangular_products_on_the_team_match_sequential_and_stay_on_it() {
		use crate::linalg::matmul::triangular::{
			BlockStructure, matmul as tri_matmul,
		};
		let (n, k) = (768, 768);
		let a = rand_mat(n, k, 5);
		let b = rand_mat(k, n, 6);
		let lower = |par: Par| {
			let mut c = rand_mat(n, n, 7);
			tri_matmul(
				c.as_mut(),
				BlockStructure::TriangularLower,
				Accum::Add,
				a.as_ref(),
				BlockStructure::Rectangular,
				b.as_ref(),
				BlockStructure::Rectangular,
				0.5,
				par,
			);
			c
		};
		let upper = |par: Par| {
			let mut c = rand_mat(n, n, 8);
			tri_matmul(
				c.as_mut(),
				BlockStructure::TriangularUpper,
				Accum::Replace,
				a.as_ref(),
				BlockStructure::Rectangular,
				b.as_ref(),
				BlockStructure::Rectangular,
				1.0,
				par,
			);
			c
		};
		let (want_l, want_u) = (lower(Par::Seq), upper(Par::Seq));
		let ((got_l, got_u), st) = counted(6, |mut par| {
			(lower(par.reborrow()), upper(par.reborrow()))
		});
		let tri = |m: &Mat<f64>, w: &Mat<f64>, lo: bool| {
			let mut d: f64 = 0.0;
			for j in 0..n {
				for i in 0..n {
					if (lo && i >= j) || (!lo && i <= j) {
						d = max_finite(d, (m[(i, j)] - w[(i, j)]).abs());
					}
				}
			}
			d
		};
		assert!(tri(&got_l, &want_l, true) < 1e-9);
		assert!(tri(&got_u, &want_u, false) < 1e-9);
		// the work ran as team sections, not as an outside job
		assert!(
			st.gemm_tiled > 0
				|| st.gemm_team_kernel > 0
				|| st.gemm_lower_by_area > 0
				|| st.split.iter().skip(2).any(|&c| c > 0),
			"{st:?}"
		);
	}

	/// The product into a lower (or transposed upper) triangle cut into equal-area column ranges
	/// (faer#160): every entry equals the sequential product, the untouched triangle (and diagonal
	/// for strict blocks) is left alone, across both accumulation modes, row-major destinations,
	/// non-aligned sizes, all four native dtypes (`f32`/`f64`/`c32`/`c64`), non-native `fx128`
	/// (which exercises the generic non-x86-kernel path on every architecture), non-power-of-two
	/// team widths, and fixed-thread-count bitwise repeatability.
	#[cfg(feature = "std")]
	#[test]
	fn lower_product_by_area_matches_sequential() {
		use crate::fx128;
		use crate::linalg::matmul::triangular::{
			BlockStructure, matmul as tri_matmul,
		};
		use num_complex::Complex;
		for &(n, k) in &[(301usize, 128usize), (700, 128), (517, 61)] {
			let a = rand_mat(n, k, 40);
			let b = rand_mat(k, n, 41);
			for block in [
				BlockStructure::TriangularLower,
				BlockStructure::StrictTriangularLower,
				BlockStructure::TriangularUpper,
				BlockStructure::StrictTriangularUpper,
			] {
				for (beta, row_major) in [
					(Accum::Add, false),
					(Accum::Replace, false),
					(Accum::Add, true),
				] {
					let run = |par: Par| {
						let mut c = rand_mat(n, n, 42);
						let mut ct = c.transpose().to_owned();
						if row_major {
							tri_matmul(
								ct.as_mut().transpose_mut(),
								block,
								beta,
								a.as_ref(),
								BlockStructure::Rectangular,
								b.as_ref(),
								BlockStructure::Rectangular,
								-1.0,
								par,
							);
							c = ct.transpose().to_owned();
						} else {
							tri_matmul(
								c.as_mut(),
								block,
								beta,
								a.as_ref(),
								BlockStructure::Rectangular,
								b.as_ref(),
								BlockStructure::Rectangular,
								-1.0,
								par,
							);
						}
						c
					};
					let want = run(Par::Seq);
					let (got, st) = counted(6, run);
					assert!(
						max_diff(want.as_ref(), got.as_ref()) < 1e-9,
						"n={n} k={k} {block:?} {beta:?} row_major={row_major}"
					);
					assert!(st.gemm_lower_by_area >= 1, "n={n} k={k}: {st:?}");
				}
			}
		}
		// Boundary sizes below or near the alignment cap: exact match without panicking.
		for &(n, k) in &[(1usize, 4usize), (17, 32), (33, 64)] {
			let a = rand_mat(n, k, 43);
			let b = rand_mat(k, n, 44);
			for block in [
				BlockStructure::TriangularLower,
				BlockStructure::StrictTriangularLower,
			] {
				let run = |par: Par| {
					let mut c = rand_mat(n, n, 45);
					tri_matmul(
						c.as_mut(),
						block,
						Accum::Add,
						a.as_ref(),
						BlockStructure::Rectangular,
						b.as_ref(),
						BlockStructure::Rectangular,
						-1.0,
						par,
					);
					c
				};
				let want = run(Par::Seq);
				let (got, _) = counted(3, run);
				assert!(
					max_diff(want.as_ref(), got.as_ref()) < 1e-9,
					"small n={n} k={k} {block:?}"
				);
			}
		}
		// Non-power-of-two width (3) and fixed-thread-count bitwise repeatability.
		{
			let (n, k) = (313usize, 128usize);
			let a = rand_mat(n, k, 46);
			let b = rand_mat(k, n, 47);
			let run = |par: Par| {
				let mut c = rand_mat(n, n, 48);
				tri_matmul(
					c.as_mut(),
					BlockStructure::TriangularLower,
					Accum::Add,
					a.as_ref(),
					BlockStructure::Rectangular,
					b.as_ref(),
					BlockStructure::Rectangular,
					-1.0,
					par,
				);
				c
			};
			let want = run(Par::Seq);
			let (g1, st1) = counted(3, run);
			let (g2, st2) = counted(3, run);
			assert!(max_diff(want.as_ref(), g1.as_ref()) < 1e-9);
			assert!(st1.gemm_lower_by_area >= 1 && st2.gemm_lower_by_area >= 1);
			for j in 0..n {
				for i in 0..n {
					assert_eq!(
						g1[(i, j)].to_bits(),
						g2[(i, j)].to_bits(),
						"repeatability mismatch at ({i}, {j})"
					);
				}
			}
		}
		// f32 and c32 coverage (uses single-precision cost rate `gemm_single`).
		{
			let (n, k) = (384usize, 128usize);
			let a32 = Mat::<f32>::from_fn(n, k, |i, j| {
				((i.wrapping_mul(31) ^ j.wrapping_mul(17)) % 97) as f32 / 97.0
					- 0.5
			});
			let b32 = Mat::<f32>::from_fn(k, n, |i, j| {
				((i.wrapping_mul(13) ^ j.wrapping_mul(29)) % 89) as f32 / 89.0
					- 0.5
			});
			let run = |par: Par| {
				let mut c = Mat::<f32>::from_fn(n, n, |i, j| {
					((i + 3 * j) % 53) as f32 / 53.0 - 0.5
				});
				tri_matmul(
					c.as_mut(),
					BlockStructure::TriangularLower,
					Accum::Add,
					a32.as_ref(),
					BlockStructure::Rectangular,
					b32.as_ref(),
					BlockStructure::Rectangular,
					-1.0f32,
					par,
				);
				c
			};
			let want = run(Par::Seq);
			let (got, st) = counted(4, run);
			let mut d = 0.0f64;
			for j in 0..n {
				for i in 0..n {
					d = max_finite(
						d,
						(want[(i, j)] - got[(i, j)]).abs() as f64,
					);
				}
			}
			assert!(d < 1e-4, "f32 diff {d}");
			assert!(st.gemm_lower_by_area >= 1, "f32: {st:?}");
		}
		{
			let (n, k) = (300usize, 128usize);
			let cplx32 = |s: u64, m: usize, c: usize| {
				let (re, im) = (rand_mat(m, c, s), rand_mat(m, c, s + 100));
				Mat::<Complex<f32>>::from_fn(m, c, |i, j| {
					Complex::new(re[(i, j)] as f32, im[(i, j)] as f32)
				})
			};
			let (a, b) = (cplx32(60, n, k), cplx32(61, n, k));
			let run = |par: Par| {
				let mut c = cplx32(62, n, n);
				tri_matmul(
					c.as_mut(),
					BlockStructure::StrictTriangularLower,
					Accum::Add,
					a.as_ref(),
					BlockStructure::Rectangular,
					b.adjoint(),
					BlockStructure::Rectangular,
					Complex::new(-1.0f32, 0.5f32),
					par,
				);
				c
			};
			let want = run(Par::Seq);
			let (got, st) = counted(3, run);
			let mut d = 0.0f64;
			for j in 0..n {
				for i in 0..n {
					d = max_finite(
						d,
						(want[(i, j)] - got[(i, j)]).norm() as f64,
					);
				}
			}
			assert!(d < 1e-4, "c32 diff {d}");
			assert!(st.gemm_lower_by_area >= 1, "c32: {st:?}");
		}
		// c64 coverage.
		let (n, k) = (300usize, 96usize);
		let cplx = |s: u64, m: usize, c: usize| {
			let (re, im) = (rand_mat(m, c, s), rand_mat(m, c, s + 100));
			Mat::<Complex<f64>>::from_fn(m, c, |i, j| {
				Complex::new(re[(i, j)], im[(i, j)])
			})
		};
		let (a, b) = (cplx(50, n, k), cplx(51, n, k));
		let run = |par: Par| {
			let mut c = cplx(52, n, n);
			tri_matmul(
				c.as_mut(),
				BlockStructure::TriangularLower,
				Accum::Add,
				a.as_ref(),
				BlockStructure::Rectangular,
				b.adjoint(),
				BlockStructure::Rectangular,
				Complex::new(-1.0, 0.5),
				par,
			);
			c
		};
		let want = run(Par::Seq);
		let (got, st) = counted(6, run);
		let mut d: f64 = 0.0;
		for j in 0..n {
			for i in 0..n {
				d = max_finite(d, (want[(i, j)] - got[(i, j)]).norm());
			}
		}
		assert!(d < 1e-9, "{d}");
		assert!(st.gemm_lower_by_area >= 1, "{st:?}");
		// Non-native `fx128`: skips the x86 kernel on every host, so this exercises the generic
		// flat equal-area split (including `StrictTriangularLower` and `TriangularUpper`) on CI.
		{
			let (n, k) = (193usize, 64usize);
			let a_f64 = rand_mat(n, k, 70);
			let b_f64 = rand_mat(k, n, 71);
			let c_f64 = rand_mat(n, n, 72);
			let a = Mat::<fx128>::from_fn(n, k, |i, j| {
				fx128::from_f64(a_f64[(i, j)])
					+ fx128::from_f64((i + j) as f64)
						/ fx128::from_f64(1e12 + (i * 7 + j) as f64)
			});
			let b = Mat::<fx128>::from_fn(k, n, |i, j| {
				fx128::from_f64(b_f64[(i, j)])
					+ fx128::from_f64((i * 3 + j) as f64)
						/ fx128::from_f64(1e12 + (i + j * 5) as f64)
			});
			let c0 = Mat::<fx128>::from_fn(n, n, |i, j| {
				fx128::from_f64(c_f64[(i, j)])
			});
			for block in [
				BlockStructure::TriangularLower,
				BlockStructure::StrictTriangularLower,
				BlockStructure::TriangularUpper,
			] {
				let run = |par: Par| {
					let mut c = c0.clone();
					tri_matmul(
						c.as_mut(),
						block,
						Accum::Add,
						a.as_ref(),
						BlockStructure::Rectangular,
						b.as_ref(),
						BlockStructure::Rectangular,
						fx128::from_f64(-1.0),
						par,
					);
					c
				};
				let want = run(Par::Seq);
				let (got, st) = counted(3, run);
				let mut d = 0.0f64;
				for j in 0..n {
					for i in 0..n {
						let diff = got[(i, j)] - want[(i, j)];
						d = max_finite(d, diff.0.abs() + diff.1.abs());
					}
				}
				assert!(d < 1e-26, "fx128 {block:?} diff {d}");
				assert!(st.gemm_lower_by_area >= 1, "fx128 {block:?}: {st:?}");
				assert_eq!(
					st.split.iter().skip(2).sum::<usize>(),
					0,
					"fx128 {block:?} used nested splits: {st:?}"
				);
			}
			// Negative strides (`cs == -1` and `rs == -1`) on `fx128` exercise both the
			// `stack_mat_16x16!` layout fix and signed-stride pointer arithmetic in
			// `mat_x_mat_into_lower_by_area` on every host.
			for &size in &[13usize, 193usize] {
				let a_s = a.submatrix(0, 0, size, k);
				let b_s = b.submatrix(0, 0, k, size);
				let c_s = c0.submatrix(0, 0, size, size);
				for row_major_rev in [false, true] {
					let run = |par: Par| {
						let mut c = if row_major_rev {
							c_s.transpose().to_owned()
						} else {
							c_s.to_owned()
						};
						if row_major_rev {
							// `cs == -1`, `rs == size`
							tri_matmul(
								c.as_mut().transpose_mut().reverse_cols_mut(),
								BlockStructure::TriangularLower,
								Accum::Add,
								a_s,
								BlockStructure::Rectangular,
								b_s.reverse_cols(),
								BlockStructure::Rectangular,
								fx128::from_f64(-1.0),
								par,
							);
							c.transpose().reverse_cols().to_owned()
						} else {
							// `rs == -1`, `cs == size`
							tri_matmul(
								c.as_mut().reverse_rows_mut(),
								BlockStructure::StrictTriangularLower,
								Accum::Add,
								a_s.reverse_rows(),
								BlockStructure::Rectangular,
								b_s,
								BlockStructure::Rectangular,
								fx128::from_f64(-1.0),
								par,
							);
							c.reverse_rows().to_owned()
						}
					};
					let want = run(Par::Seq);
					let (got, st) = counted(3, run);
					let mut d = 0.0f64;
					for j in 0..size {
						for i in 0..size {
							let diff = got[(i, j)] - want[(i, j)];
							d = max_finite(d, diff.0.abs() + diff.1.abs());
						}
					}
					assert!(
						d < 1e-26,
						"fx128 rev size={size} row_major_rev={row_major_rev} diff {d}"
					);
					if size > 16 {
						assert!(
							st.gemm_lower_by_area >= 1,
							"fx128 rev size={size}: {st:?}"
						);
					}
				}
			}
		}
		// `k == 0` under both accumulation modes, and a `lower_area_parts`-clamped width
		// (`lower_area_parts(40, 40, 8) = 2 < 6`).
		{
			let n = 40usize;
			let a0 = Mat::<f64>::zeros(n, 0);
			let b0 = Mat::<f64>::zeros(0, n);
			for beta in [Accum::Add, Accum::Replace] {
				let run = |par: Par| {
					let mut c = rand_mat(n, n, 73);
					tri_matmul(
						c.as_mut(),
						BlockStructure::TriangularLower,
						beta,
						a0.as_ref(),
						BlockStructure::Rectangular,
						b0.as_ref(),
						BlockStructure::Rectangular,
						-1.0,
						par,
					);
					c
				};
				let want = run(Par::Seq);
				let (got, _) = counted(4, run);
				assert!(
					max_diff(want.as_ref(), got.as_ref()) == 0.0,
					"k=0 {beta:?}"
				);
			}
			let k = 1024usize;
			let a = rand_mat(n, k, 74);
			let b = rand_mat(k, n, 75);
			let run = |par: Par| {
				let mut c = rand_mat(n, n, 76);
				tri_matmul(
					c.as_mut(),
					BlockStructure::TriangularLower,
					Accum::Add,
					a.as_ref(),
					BlockStructure::Rectangular,
					b.as_ref(),
					BlockStructure::Rectangular,
					-1.0,
					par,
				);
				c
			};
			let want = run(Par::Seq);
			let (got, st) = counted(6, run);
			assert!(
				max_diff(want.as_ref(), got.as_ref()) < 1e-9,
				"clamped width n={n} k={k}"
			);
			assert!(st.gemm_lower_by_area >= 1, "clamped width: {st:?}");
		}
	}

	/// `spicy_matmul` (LDLT, supernodal Cholesky) on a team token: one thread per participant
	/// through the x86 kernel, the same result as sequential.
	#[test]
	fn spicy_matmul_on_a_team_matches_sequential() {
		use crate::linalg::matmul::internal::spicy_matmul;
		use crate::linalg::matmul::triangular::BlockStructure;
		if !crate::linalg::matmul::internal::has_spicy_matmul::<f64>() {
			return;
		}
		let (n, k) = (768, 512);
		let a = rand_mat(n, k, 9);
		let b = rand_mat(k, n, 10);
		let run = |par: Par| {
			let mut c = rand_mat(n, n, 11);
			spicy_matmul::<usize, f64>(
				c.as_mut(),
				BlockStructure::TriangularLower,
				None,
				None,
				Accum::Add,
				a.as_ref(),
				crate::Conj::No,
				b.as_ref(),
				crate::Conj::No,
				None,
				0.5,
				par,
				dyn_stack::MemStack::new(&mut []),
			);
			c
		};
		let want = run(Par::Seq);
		let got = with_par(6, run);
		let mut d: f64 = 0.0;
		for j in 0..n {
			for i in j..n {
				d = max_finite(d, (want[(i, j)] - got[(i, j)]).abs());
			}
		}
		assert!(d < 1e-9, "{d}");
	}

	/// `gemm_tiled` (cut into tiles, through the x86 kernel where there is one) against the `gemm` crate, for the four dtypes and
	/// both accumulation modes.
	#[test]
	fn gemm_tiled_matches_the_gemm_crate_for_every_dtype() {
		use num_complex::Complex;
		#[cfg(all(target_arch = "x86_64", feature = "std"))]
		assert_eq!(
			x86_kernel::<f64>().is_some(),
			std::arch::is_x86_feature_detected!("avx2")
				&& std::arch::is_x86_feature_detected!("fma")
		);
		fn check<E: 'static + Copy + Send + Sync + core::fmt::Debug>(
			par: &mut Par<'_>,
			one: E,
			from: impl Fn(f64) -> E,
			err: impl Fn(E, E) -> f64,
			cplx: bool,
		) {
			let (m, n, k) = (301, 263, 190);
			let gen = |len: usize, seed: u64| -> Vec<E> {
				let mut x = seed
					.wrapping_mul(6364136223846793005)
					.wrapping_add(1442695040888963407);
				(0..len)
					.map(|_| {
						x = x
							.wrapping_mul(6364136223846793005)
							.wrapping_add(1442695040888963407);
						from(((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5)
					})
					.collect()
			};
			let (a, b) = (gen(m * k, 1), gen(k * n, 2));
			let zero = from(0.0);
			let alpha = from(1.25);
			for read_dst in [false, true] {
				for conj in [false, true] {
					if conj && !cplx {
						continue;
					}
					let base = gen(m * n, 3);
					let (mut want, mut got) = (base.clone(), base);
					let acc = if read_dst { one } else { zero };
					unsafe {
						gemm::gemm(
							m,
							n,
							k,
							want.as_mut_ptr(),
							m as isize,
							1,
							read_dst,
							a.as_ptr(),
							m as isize,
							1,
							b.as_ptr(),
							k as isize,
							1,
							acc,
							alpha,
							false,
							conj,
							conj,
							gemm::Parallelism::None,
						);
						let Par::Team(team) = par.reborrow() else {
							unreachable!()
						};
						gemm_tiled::<E>(
							team,
							m,
							n,
							k,
							1e3,
							got.as_mut_ptr(),
							m as isize,
							1,
							read_dst,
							a.as_ptr(),
							m as isize,
							1,
							b.as_ptr(),
							k as isize,
							1,
							acc,
							alpha,
							conj,
							conj,
						);
					}
					let d = want
						.iter()
						.zip(&got)
						.map(|(&w, &g)| err(w, g))
						.fold(0.0, max_finite);
					assert!(d < 1e-3, "read_dst {read_dst} conj {conj}: {d}");
				}
			}
		}
		with_par(5, |mut par| {
			check::<f64>(&mut par, 1.0, |x| x, |w, g| (w - g).abs(), false);
			check::<f32>(
				&mut par,
				1.0,
				|x| x as f32,
				|w, g| (w - g).abs() as f64,
				false,
			);
			check::<Complex<f64>>(
				&mut par,
				Complex::new(1.0, 0.0),
				|x| Complex::new(x, 0.5 - x),
				|w, g| (w - g).norm(),
				true,
			);
			check::<Complex<f32>>(
				&mut par,
				Complex::new(1.0, 0.0),
				|x| Complex::new(x as f32, 0.5 - x as f32),
				|w, g| (w - g).norm() as f64,
				true,
			);
		});
		let (_, st) = counted(5, |mut par| {
			check::<f64>(&mut par, 1.0, |x| x, |w, g| (w - g).abs(), false)
		});
		assert!(st.gemm_tiled >= 2 && st.gemm_below_floor == 0, "{st:?}");
	}

	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn kernel_sections_count_the_rhs_packing_only_when_tall() {
		let l3 = 32 << 20;
		// 2048 deep: four depth blocks; 8192 rows of f64 fill the full-block tall threshold,
		// 65536 rows fill the 1-deep tail threshold (`f = 1`)
		assert_eq!(kernel::sections_for(64, 64, 2048, 8, l3), 4);
		assert_eq!(kernel::sections_for(8192, 64, 2048, 8, l3), 8);
		assert_eq!(kernel::sections_for(8191, 64, 2048, 8, l3), 4);
		// A non-tall single block opens one section (no floor at two).
		assert_eq!(kernel::sections_for(64, 64, 64, 8, l3), 1);
		assert_eq!(kernel::sections_for(64, 64, 0, 8, l3), 0);

		// Boundary depths 511, 512, 513 across both orientations of the `tall` predicate:
		// non-tall (by row count or by aspect), tall only on full blocks (recomputed to non-tall
		// on the 1-deep tail at 513), and tall on both full and tail blocks.
		for (k, non_tall, tall_full_only, tall_both) in
			[(511usize, 1u32, 2u32, 2u32), (512, 1, 2, 2), (513, 2, 3, 4)]
		{
			assert_eq!(
				kernel::sections_for(8191, 64, k, 8, l3),
				non_tall,
				"non-tall by rows at k={k}"
			);
			assert_eq!(
				kernel::sections_for(8192, 8192, k, 8, l3),
				non_tall,
				"non-tall by aspect at k={k}"
			);
			assert_eq!(
				kernel::sections_for(8192, 64, k, 8, l3),
				tall_full_only,
				"tall full block, non-tall tail at k={k}"
			);
			assert_eq!(
				kernel::sections_for(65536, 64, k, 8, l3),
				tall_both,
				"tall full and tail blocks at k={k}"
			);
		}
	}

	/// [`kernel::grid_sections`] against the forks the kernel itself makes, on both sides of
	/// its `tall` threshold on this host and in both destination orientations. The expectation
	/// is the running kernel's own count, so a gate that reads another cache size than the
	/// kernel does fails here.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn kernel_sections_match_the_forks_the_kernel_makes() {
		use private_gemm_x86::{
			Accum as KAccum, DType, DstKind, IType, bench_internals, gemm_with,
		};
		let Some((feat, _)) = super::kernel::available::<f64>() else {
			return;
		};
		// the rows that make a 512-deep f64 block tall (`l3 / 64 / 8`, l3 in elements)
		let tall_rows = bench_internals::cache_elems().2 / 64 / 8;
		let n = 4usize;
		let _turn = team_turn();
		let team = team_of(2);
		let mut exec = team.exec(2);
		exec.team(|mut token| {
			for k in [511usize, 512, 513] {
				for m in [tall_rows - 1, tall_rows] {
					for row_major in [false, true] {
						// the kernel's `(m, n)` is `(m, n)` either way: a row-major
						// destination is the transposed product
						let (rows, cols) =
							if row_major { (n, m) } else { (m, n) };
						let (dst_rs, dst_cs) = if row_major {
							(m as isize, 1isize)
						} else {
							(1isize, m as isize)
						};
						// every row of depth aliases one vector (stride 0), so the tall
						// operand costs `m` elements and not `m * k`
						let long = vec![1.0f64; m];
						let short = vec![1.0f64; k * n];
						let (lhs, lhs_rs, lhs_cs) = if row_major {
							(short.as_ptr(), k as isize, 1isize)
						} else {
							(long.as_ptr(), 1isize, 0isize)
						};
						let (rhs, rhs_rs, rhs_cs) = if row_major {
							(long.as_ptr(), 0isize, 1isize)
						} else {
							(short.as_ptr(), 1isize, k as isize)
						};
						let mut dst = vec![0.0f64; m * n];
						let alpha = 1.0f64;
						let forks = AtomicUsize::new(0);
						super::kernel::with_fork(token.reborrow(), 2, |fork| {
							let recording = Recording {
								inner: fork,
								seen: Default::default(),
								runs: AtomicUsize::new(0),
							};
							unsafe {
								gemm_with(
									DType::F64,
									IType::U64,
									feat,
									rows,
									cols,
									k,
									dst.as_mut_ptr() as *mut (),
									dst_rs,
									dst_cs,
									core::ptr::null(),
									core::ptr::null(),
									DstKind::Full,
									KAccum::Replace,
									lhs as *const (),
									lhs_rs,
									lhs_cs,
									false,
									core::ptr::null(),
									0,
									rhs as *const (),
									rhs_rs,
									rhs_cs,
									false,
									&raw const alpha as *const (),
									&recording,
								);
							}
							forks.store(
								recording.runs.into_inner(),
								Ordering::Relaxed,
							);
						});
						assert!(dst.iter().all(|&x| x == k as f64));
						assert_eq!(
							kernel::grid_sections::<f64>(
								rows, cols, k, dst_rs, dst_cs
							) as usize,
							forks.into_inner(),
							"m={m} k={k} row_major={row_major}"
						);
					}
				}
			}
		})
		.expect("a team token");
	}

	/// Records the thread of every participant of the fork it wraps.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	struct Recording<'a> {
		inner: &'a dyn private_gemm_x86::Fork,
		seen: std::sync::Mutex<Vec<std::thread::ThreadId>>,
		runs: AtomicUsize,
	}

	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	impl private_gemm_x86::Fork for Recording<'_> {
		fn width(&self) -> usize {
			self.inner.width()
		}
		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			self.runs.fetch_add(1, Ordering::Relaxed);
			let seen = &self.seen;
			self.inner.run(&|j| {
				seen.lock().unwrap().push(std::thread::current().id());
				f(j)
			});
		}
	}

	/// The team route starts no thread outside the team: every participant the kernel forks on
	/// is the caller or a member of the team token (whole team and a narrower sub-team), the
	/// kernel forks twice for a product that packs (once for one that does not), and the result
	/// is the sequential one.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn the_kernel_forks_only_on_members_of_the_team() {
		use private_gemm_x86::{
			Accum as KAccum, DType, DstKind, IType, InstrSet, gemm_with,
		};
		let Some((feat, _)) = super::kernel::available::<f64>() else {
			return;
		};
		let _ = InstrSet::Avx256;
		let (m, n, k) = (400usize, 360usize, 300usize);
		let a = rand_mat(m, k, 1);
		let b = rand_mat(k, n, 2);
		let mut want = Mat::<f64>::zeros(m, n);
		matmul(
			want.as_mut(),
			Accum::Replace,
			a.as_ref(),
			b.as_ref(),
			1.0,
			Par::Seq,
		);
		let _turn = team_turn();
		let team = team_of(6);
		let mut exec = team.exec(6);
		exec.team(|mut token| {
			// the threads of the members
			let members = std::sync::Mutex::new(Vec::new());
			token.reborrow().run(|_, _| {
				members.lock().unwrap().push(std::thread::current().id())
			});
			let members = members.into_inner().unwrap();
			assert_eq!(members.len(), 6);
			for width in [6usize, 3, 2] {
				let mut got = Mat::<f64>::zeros(m, n);
				let alpha = 1.0f64;
				let rec = std::cell::RefCell::new(None);
				super::kernel::with_fork(token.reborrow(), width, |fork| {
					assert_eq!(fork.width(), width);
					let recording = Recording {
						inner: fork,
						seen: Default::default(),
						runs: AtomicUsize::new(0),
					};
					unsafe {
						gemm_with(
							DType::F64,
							IType::U64,
							feat,
							m,
							n,
							k,
							got.as_mut().as_ptr_mut() as *mut (),
							1,
							got.col_stride(),
							core::ptr::null(),
							core::ptr::null(),
							DstKind::Full,
							KAccum::Replace,
							a.as_ref().as_ptr() as *const (),
							1,
							a.col_stride(),
							false,
							core::ptr::null(),
							0,
							b.as_ref().as_ptr() as *const (),
							1,
							b.col_stride(),
							false,
							&raw const alpha as *const (),
							&recording,
						);
					}
					*rec.borrow_mut() = Some((
						recording.seen.into_inner().unwrap(),
						recording.runs.into_inner(),
					));
				});
				let (seen, runs) = rec.into_inner().unwrap();
				assert!(runs >= 1, "width {width}: the kernel never forked");
				assert_eq!(seen.len(), runs * width, "width {width}");
				assert!(
					seen.iter().all(|t| members.contains(t)),
					"width {width}: a participant outside the team"
				);
				let distinct: std::collections::HashSet<_> =
					seen.iter().collect();
				assert_eq!(
					distinct.len(),
					width,
					"width {width}: seen {} entries over {runs} runs",
					seen.len()
				);
				assert!(
					max_diff(want.as_ref(), got.as_ref()) < 1e-10,
					"width {width}"
				);
			}
		})
		.expect("a team token");
	}

	/// A short destination (`m <= SHORT_DESTINATION_MAX_ROWS`) takes the tile route even when
	/// its serial estimate is above `cost::TILED_CEILING`; one row taller takes the kernel grid.
	/// The synthetic rate makes the estimate exceed the ceiling with tiny operands.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn short_destination_above_the_ceiling_takes_the_tile_route() {
		if super::kernel::available::<f64>().is_none() {
			return;
		}
		for (m, tiled) in [(128usize, true), (129usize, false)] {
			let (n, k) = (8usize, 4usize);
			let lhs = Mat::<f64>::from_fn(m, k, |i, j| (i + j) as f64 * 0.01);
			let rhs = Mat::<f64>::from_fn(k, n, |i, j| (i + 2 * j) as f64 * 0.1);
			let mut dst = Mat::<f64>::zeros(m, n);
			let ns_per_mac = 1.0e9;
			assert!(
				crate::utils::cost::serial_time(
					m * n * k,
					ns_per_mac,
				) > crate::utils::cost::TILED_CEILING
			);
			let ((), st) = counted(2, |par| {
				let Par::Team(team) = par else {
					unreachable!()
				};
				// SAFETY: the pointers and strides describe the live `dst`, `lhs` and `rhs`
				// matrices of this call.
				unsafe {
					gemm_team::<f64>(
						team, m, n, k, ns_per_mac,
						dst.as_ptr_mut(), dst.col_stride(), dst.row_stride(), false,
						lhs.as_ptr(), lhs.col_stride(), lhs.row_stride(),
						rhs.as_ptr(), rhs.col_stride(), rhs.row_stride(),
						1.0, 0.0, false, false,
					)
				};
			});
			if tiled {
				assert_eq!(st.gemm_tiled, 1, "m={m}: {st:?}");
				assert_eq!(st.gemm_team_kernel, 0, "m={m}: {st:?}");
			} else {
				assert_eq!(st.gemm_team_kernel, 1, "m={m}: {st:?}");
				assert_eq!(st.gemm_tiled, 0, "m={m}: {st:?}");
			}
		}
	}

	/// Every route that reaches the kernel on a team agrees with sequential: below
	/// [`cost::TILED_CEILING`](crate::utils::cost::TILED_CEILING) the team cuts the product
	/// into tiles and above it the kernel runs its own job grid (not an outside runtime, not a
	/// silent sequential call).
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn team_kernel_products_match_sequential_for_every_dtype() {
		use num_complex::Complex;
		if super::kernel::available::<f64>().is_none() {
			return;
		}
		fn check<T: crate::ComplexField + Copy>(
			from: impl Fn(f64, f64) -> T,
			err: impl Fn(T, T) -> f64,
		) {
			// the long shape is 1.5 times the ceiling of this dtype's own rate, so the
			// kernel's grid is covered for the cheap (f32) and the expensive (c64) MAC too
			let rate = crate::utils::cost::gemm_ns_per_mac::<T>();
			let side = (1.5e9 * crate::utils::cost::TILED_CEILING.as_secs_f64() / rate).cbrt()
				as usize
				+ 8;
			// `333 x 287 x 211` must stay below the ceiling for every dtype, or the
			// tile route this case asserts is not the one that runs
			assert!(
				crate::utils::cost::serial_time(333 * 287 * 211, rate)
					<= crate::utils::cost::TILED_CEILING
			);
			for (m, n, k, kernel_grid) in [
				(333usize, 287usize, 211usize, false),
				(side, side, side, true),
			] {
				let gen = |r: usize, c: usize, seed: u64| {
					let mut x = seed
						.wrapping_mul(6364136223846793005)
						.wrapping_add(1442695040888963407);
					Mat::<T>::from_fn(r, c, |_, _| {
						x = x
							.wrapping_mul(6364136223846793005)
							.wrapping_add(1442695040888963407);
						let u =
							(x >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
						from(u, 0.25 - u)
					})
				};
				let (a, b) = (gen(m, k, 1), gen(k, n, 2));
				let alpha = from(0.75, -0.25);
				for beta in [Accum::Replace, Accum::Add] {
					let base = gen(m, n, 3);
					let (mut want, mut got) = (base.clone(), base);
					matmul(
						want.as_mut(),
						beta,
						a.as_ref(),
						b.as_ref(),
						alpha,
						Par::Seq,
					);
					let ((), st) = counted(6, |par| {
						matmul(
							got.as_mut(),
							beta,
							a.as_ref(),
							b.as_ref(),
							alpha,
							par,
						)
					});
					let mut d = 0.0f64;
					for j in 0..n {
						for i in 0..m {
							d = max_finite(
								d,
								err(want[(i, j)], got[(i, j)]),
							);
						}
					}
					assert!(d < 1e-3, "{beta:?} {m}x{k}x{n}: {d}");
					if kernel_grid {
						assert_eq!(st.gemm_team_kernel, 1, "{st:?}");
						assert_eq!(st.gemm_tiled, 0, "{st:?}");
					} else {
						assert_eq!(
							st.gemm_tiled, 1,
							"{m}x{k}x{n}: {st:?}"
						);
						assert_eq!(st.gemm_team_kernel, 0, "{st:?}");
					}
				}
			}
		}
		check::<f64>(|x, _| x, |w, g| (w - g).abs());
		check::<f32>(|x, _| x as f32, |w, g| (w - g).abs() as f64);
		check::<Complex<f64>>(Complex::new, |w, g| (w - g).norm());
		check::<Complex<f32>>(
			|x, y| Complex::new(x as f32, y as f32),
			|w, g| (w - g).norm() as f64,
		);
	}

	/// `spicy_matmul` and the triangular product on a team (kernel, lower and upper, indexed
	/// destination) and the factorizations built on them: Cholesky (both), LDLT, QR and LU on a
	/// team equal their sequential results, and their products ran on the team (the tile split
	/// for the blocked trailing updates, the kernel's own grid where a product is long enough).
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn team_kernel_triangular_indexed_and_factorizations_match_sequential() {
		use crate::linalg::matmul::internal::spicy_matmul;
		use crate::linalg::matmul::triangular::{
			BlockStructure, matmul as tri_matmul,
		};
		if !crate::linalg::matmul::internal::has_spicy_matmul::<f64>() {
			return;
		}
		let (n, k) = (700usize, 500usize);
		let a = rand_mat(n, k, 21);
		let b = rand_mat(k, n, 22);
		let tri_diff = |x: &Mat<f64>, y: &Mat<f64>, lower: bool| {
			let mut d: f64 = 0.0;
			for j in 0..n {
				for i in 0..n {
					if (lower && i >= j) || (!lower && i <= j) {
						d = max_finite(d, (x[(i, j)] - y[(i, j)]).abs());
					}
				}
			}
			d
		};
		// spicy_matmul: both triangles, plain
		for (block, lower) in [
			(BlockStructure::TriangularLower, true),
			(BlockStructure::TriangularUpper, false),
		] {
			let run = |par: Par| {
				let mut c = rand_mat(n, n, 23);
				spicy_matmul::<usize, f64>(
					c.as_mut(),
					block,
					None,
					None,
					Accum::Add,
					a.as_ref(),
					crate::Conj::No,
					b.as_ref(),
					crate::Conj::No,
					None,
					0.5,
					par,
					dyn_stack::MemStack::new(&mut []),
				);
				c
			};
			let want = run(Par::Seq);
			let (got, st) = counted(6, run);
			assert!(tri_diff(&want, &got, lower) < 1e-9);
			assert_eq!(st.gemm_team_kernel, 1, "{st:?}");
		}
		// spicy_matmul: gathered rows and columns into a larger destination (a scatter)
		{
			let rows: Vec<usize> = (0..n)
				.map(|i| (i * 3) % (3 * n - 1) + (i % 2))
				.collect::<std::collections::BTreeSet<_>>()
				.into_iter()
				.take(n)
				.collect();
			let cols: Vec<usize> = (0..n).map(|j| 2 * j).collect();
			let (nr, nc) = (rows.iter().max().unwrap() + 1, 2 * n);
			let m_rows = rows.len();
			let a2 = rand_mat(m_rows, k, 24);
			let run = |par: Par| {
				let mut c = rand_mat(nr, nc, 25);
				spicy_matmul::<usize, f64>(
					c.as_mut(),
					BlockStructure::Rectangular,
					Some(&rows),
					Some(&cols),
					Accum::Add,
					a2.as_ref(),
					crate::Conj::No,
					b.as_ref(),
					crate::Conj::No,
					None,
					0.5,
					par,
					dyn_stack::MemStack::new(&mut []),
				);
				c
			};
			let want = run(Par::Seq);
			let (got, st) = counted(6, run);
			assert!(max_diff(want.as_ref(), got.as_ref()) < 1e-9);
			assert_eq!(st.gemm_team_kernel, 1, "{st:?}");
		}
		// the triangular product into a triangle: equal-area column ranges, one kernel call each
		{
			let run = |par: Par| {
				let mut c = rand_mat(n, n, 26);
				tri_matmul(
					c.as_mut(),
					BlockStructure::TriangularLower,
					Accum::Add,
					a.as_ref(),
					BlockStructure::Rectangular,
					b.as_ref(),
					BlockStructure::Rectangular,
					0.5,
					par,
				);
				c
			};
			let want = run(Par::Seq);
			let (got, st) = counted(6, run);
			assert!(tri_diff(&want, &got, true) < 1e-9);
			assert!(st.gemm_lower_by_area >= 1, "{st:?}");
		}
		// factorizations
		let n = 640usize;
		let g = rand_mat(n, n, 30);
		let spd = {
			let mut s = Mat::<f64>::zeros(n, n);
			matmul(
				s.as_mut(),
				Accum::Replace,
				g.transpose(),
				g.as_ref(),
				1.0,
				Par::Seq,
			);
			for i in 0..n {
				s[(i, i)] += n as f64;
			}
			s
		};
		let lower_diff = |x: &Mat<f64>, y: &Mat<f64>| {
			let mut d: f64 = 0.0;
			for j in 0..n {
				for i in j..n {
					d = max_finite(d, (x[(i, j)] - y[(i, j)]).abs());
				}
			}
			d
		};
		let llt_with = |par: Par, block: Option<(usize, usize)>| {
			use crate::linalg::cholesky::llt::factor::{
				LltParams, cholesky_in_place, cholesky_in_place_scratch,
			};
			let mut params = <LltParams as crate::Auto<f64>>::auto();
			if let Some((block_size, recursion_threshold)) = block {
				params.block_size = block_size;
				params.recursion_threshold = recursion_threshold;
			}
			let mut f = spd.clone();
			let mut mem = dyn_stack::MemBuffer::new(
				cholesky_in_place_scratch::<f64>(n, par.shape(), params.into()),
			);
			cholesky_in_place(
				f.as_mut(),
				Default::default(),
				par,
				dyn_stack::MemStack::new(&mut mem),
				params.into(),
			)
			.unwrap();
			f
		};
		// the default f64 LLT blocking (64/32, #192) on a team: the sequential factor
		let (got, _) = counted(6, |par| llt_with(par, None));
		assert!(lower_diff(&llt_with(Par::Seq, None), &got) < 1e-8, "llt");
		// the team kernel at a 128-wide blocking (the LDLT default this check was written for):
		// whether the 64-wide default's trailing products clear the kernel's cost floor depends on
		// the host's measured rates (an instrumented CI runner declines all of them), so the
		// kernel engagement is checked where the products are large enough everywhere
		let wide = Some((128, 64));
		let (got, st) = counted(6, |par| llt_with(par, wide));
		assert!(
			lower_diff(&llt_with(Par::Seq, wide), &got) < 1e-8,
			"llt 128"
		);
		// the 128-wide trailing products are below `cost::TILED_CEILING`: the split route carries them
		assert!(st.gemm_team_kernel + st.gemm_tiled > 0, "llt 128: {st:?}");
		let ldlt = |par: Par| {
			let mut f = spd.clone();
			let mut mem = dyn_stack::MemBuffer::new(crate::linalg::cholesky::ldlt::factor::cholesky_in_place_scratch::<f64>(n, par.shape(), Default::default()));
			crate::linalg::cholesky::ldlt::factor::cholesky_in_place(
				f.as_mut(),
				crate::linalg::cholesky::ldlt::factor::LdltRegularization {
					dynamic_regularization_signs: None,
					dynamic_regularization_delta: 0.0,
					dynamic_regularization_epsilon: 0.0,
				},
				par,
				dyn_stack::MemStack::new(&mut mem),
				Default::default(),
			)
			.unwrap();
			f
		};
		let (got, st) = counted(6, ldlt);
		assert!(lower_diff(&ldlt(Par::Seq), &got) < 1e-8, "ldlt");
		assert!(st.gemm_team_kernel + st.gemm_tiled > 0, "ldlt: {st:?}");
		let qr = |par: Par| {
			let mut f = g.clone();
			let bs =
				crate::linalg::qr::no_pivoting::factor::recommended_block_size::<
					f64,
				>(n, n);
			let mut h = Mat::<f64>::zeros(bs, n);
			let mut mem = dyn_stack::MemBuffer::new(
				crate::linalg::qr::no_pivoting::factor::qr_in_place_scratch::<
					f64,
				>(n, n, bs, par.shape(), Default::default()),
			);
			crate::linalg::qr::no_pivoting::factor::qr_in_place(
				f.as_mut(),
				h.as_mut(),
				par,
				dyn_stack::MemStack::new(&mut mem),
				Default::default(),
			);
			f
		};
		// the panel products of a 640 QR are below the floor, so no counter claim here: the
		// kernel's own coverage is the plain, triangular, indexed, Cholesky, LDLT and LU rows
		let got = with_par(6, qr);
		assert!(max_diff(qr(Par::Seq).as_ref(), got.as_ref()) < 1e-8, "qr");
		let lu = |par: Par| {
			let mut f = g.clone();
			let (mut perm, mut perm_inv) = (vec![0usize; n], vec![0usize; n]);
			let mut mem = dyn_stack::MemBuffer::new(crate::linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<usize, f64>(n, n, par.shape(), Default::default()));
			crate::linalg::lu::partial_pivoting::factor::lu_in_place(
				f.as_mut(),
				&mut perm,
				&mut perm_inv,
				par,
				dyn_stack::MemStack::new(&mut mem),
				Default::default(),
			);
			f
		};
		let (got, st) = counted(6, lu);
		assert!(max_diff(lu(Par::Seq).as_ref(), got.as_ref()) < 1e-8, "lu");
		assert!(st.gemm_team_kernel + st.gemm_tiled > 0, "lu: {st:?}");
	}

	/// QR at a size whose block-reflector products are above the floor: they run on the team.
	#[cfg(all(target_arch = "x86_64", feature = "std"))]
	#[test]
	fn team_kernel_qr_matches_sequential() {
		if super::kernel::available::<f64>().is_none() {
			return;
		}
		let n = 1400usize;
		let g = rand_mat(n, n, 31);
		let qr = |par: Par| {
			let mut f = g.clone();
			let bs =
				crate::linalg::qr::no_pivoting::factor::recommended_block_size::<
					f64,
				>(n, n);
			let mut h = Mat::<f64>::zeros(bs, n);
			let mut mem = dyn_stack::MemBuffer::new(
				crate::linalg::qr::no_pivoting::factor::qr_in_place_scratch::<
					f64,
				>(n, n, bs, par.shape(), Default::default()),
			);
			crate::linalg::qr::no_pivoting::factor::qr_in_place(
				f.as_mut(),
				h.as_mut(),
				par,
				dyn_stack::MemStack::new(&mut mem),
				Default::default(),
			);
			f
		};
		let (got, st) = counted(6, qr);
		assert!(max_diff(qr(Par::Seq).as_ref(), got.as_ref()) < 1e-7, "qr");
		assert!(st.gemm_team_kernel + st.gemm_tiled > 0, "qr: {st:?}");
	}

	/// The high level methods take the parallelism as an argument (there is no process wide
	/// setting): `singular_values(Par::Team(..))` runs on the team and matches the sequential one.
	#[test]
	fn high_level_singular_values_run_on_the_team() {
		let n = 384;
		let a = rand_mat(n, n, 21);
		let want = a.as_ref().singular_values(Par::Seq).unwrap();
		let (got, st) =
			counted(4, |par| a.as_ref().singular_values(par).unwrap());
		assert_eq!(want.len(), got.len());
		for (w, g) in want.iter().zip(&got) {
			assert!((w - g).abs() < 1e-9 * want[0], "{w} {g}");
		}
		let opened = st.run.iter().skip(2).sum::<usize>()
			+ st.split.iter().skip(2).sum::<usize>();
		assert!(
			opened > 0 || st.gemm_tiled > 0 || st.gemm_team_kernel > 0,
			"no team section: {st:?}"
		);
	}

	/// A solver struct built with a team and used with a team: the work happens where `par` is given.
	#[test]
	fn high_level_qr_and_lu_solve_on_the_team() {
		use crate::linalg::solvers::Solve;
		let n = 320;
		let a = rand_mat(n, n, 22);
		let b = rand_mat(n, 8, 23);
		let want = a
			.as_ref()
			.partial_piv_lu(Par::Seq)
			.solve(b.as_ref(), Par::Seq);
		let (got, st) = counted(4, |mut par| {
			let lu = a.as_ref().partial_piv_lu(par.reborrow());
			lu.solve(b.as_ref(), par)
		});
		assert!(max_diff(want.as_ref(), got.as_ref()) < 1e-8);
		let opened = st.run.iter().skip(2).sum::<usize>()
			+ st.split.iter().skip(2).sum::<usize>();
		assert!(
			opened > 0 || st.gemm_tiled > 0 || st.gemm_team_kernel > 0,
			"no team section: {st:?}"
		);
		let want = a.as_ref().qr(Par::Seq).solve(b.as_ref(), Par::Seq);
		let got = with_par(4, |mut par| {
			let qr = a.as_ref().qr(par.reborrow());
			qr.solve(b.as_ref(), par)
		});
		assert!(max_diff(want.as_ref(), got.as_ref()) < 1e-8);
	}

	/// Two `with_team` calls of one width run on the threads of one pool: the second pool takes the
	/// first one's threads from threadteam's cache instead of spawning new ones (tensor4all/faer#107).
	/// A pool of 5 threads reserves 4 members, which need not be the same 4 each time.
	#[test]
	fn with_team_calls_of_one_width_reuse_the_threads() {
		use std::collections::HashSet;
		use std::sync::Mutex;
		let _turn = team_turn();
		let me = std::thread::current().id();
		// the threads of the members, without the calling thread
		let workers = || {
			with_team(5, |par| {
				let Par::Team(mut team) = par else {
					panic!("a width of 5 is a team")
				};
				let ids = Mutex::new(HashSet::new());
				team.reborrow().run(|_, _| {
					ids.lock().unwrap().insert(std::thread::current().id());
				});
				let mut ids = ids.into_inner().unwrap();
				ids.remove(&me);
				ids
			})
		};
		let first = workers();
		let second = workers();
		assert_eq!((first.len(), second.len()), (4, 4));
		let all = first.union(&second).count();
		assert!(
			all <= 5,
			"two calls ran on {all} threads: the second pool spawned new ones"
		);
	}

	/// A team's members start every job with the upper halves of their vector registers in their
	/// initial state (#238): after a team product on the x86 kernel, and after a job that ended in a
	/// sequential one. The kernel is hand-written assembly that returns without `vzeroupper`; a
	/// member that went back to the wait loop dirty would run its next job with legacy-SSE scalar
	/// code carrying a false dependency per instruction. `XGETBV(1)` reads which
	/// state components are in use: bit 2 (`YMM_Hi128`) and bit 6 (`ZMM_Hi256`) are the two
	/// `vzeroupper` returns to their initial state.
	#[cfg(target_arch = "x86_64")]
	#[test]
	fn members_start_jobs_with_clean_upper_vector_state() {
		use core::arch::x86_64::{__cpuid_count, _xgetbv};
		// XGETBV with ECX = 1 needs CPUID.(EAX = 0DH, ECX = 1):EAX[2]
		let xgetbv1 = (__cpuid_count(0xd, 1).eax & (1 << 2)) != 0;
		if kernel::available::<f64>().is_none() || !xgetbv1 {
			return;
		}
		#[target_feature(enable = "xsave")]
		unsafe fn in_use() -> u64 {
			// SAFETY: the caller checked `XGETBV(1)`
			unsafe { _xgetbv(1) }
		}
		const UPPER: u64 = (1 << 2) | (1 << 6);
		let dirty_members = |par: Par<'_>| {
			let Par::Team(mut team) = par else {
				unreachable!("a width of 4 is a team")
			};
			let dirty = AtomicUsize::new(0);
			team.reborrow().run(|_, _| {
				// SAFETY: `XGETBV(1)` was checked above, and it implies XSAVE
				if unsafe { in_use() } & UPPER != 0 {
					dirty.fetch_add(1, Ordering::Relaxed);
				}
			});
			dirty.into_inner()
		};
		let n = 384;
		let a = Mat::<f64>::from_fn(n, n, |i, j| ((i + 2 * j) % 7) as f64);
		let b = a.transpose().to_owned();
		let mut c = Mat::<f64>::zeros(n, n);
		let (_, st) = counted(4, |mut par| {
			for _ in 0..3 {
				matmul(
					c.as_mut(),
					Accum::Replace,
					a.as_ref(),
					b.as_ref(),
					1.0,
					par.reborrow(),
				);
				assert_eq!(dirty_members(par.reborrow()), 0);
			}
			// a job of the library's own dispatch that ends in a sequential product
			let m = 96;
			let Par::Team(team) = par.reborrow() else {
				unreachable!("a width of 4 is a team")
			};
			run(team, 4, &|_, _| {
				let mut c = Mat::<f64>::zeros(m, m);
				matmul(
					c.as_mut(),
					Accum::Replace,
					a.as_ref().submatrix(0, 0, m, m),
					b.as_ref().submatrix(0, 0, m, m),
					1.0,
					Par::Seq,
				);
				core::hint::black_box(&c);
			});
			assert_eq!(dirty_members(par.reborrow()), 0);
		});
		assert!(st.gemm_team_kernel + st.gemm_tiled >= 1, "{st:?}");
	}
}

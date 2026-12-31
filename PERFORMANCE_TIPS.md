# Performance tips for this fork

Read this before writing or reviewing performance-sensitive code here (R-performance-51). Each entry
is a lesson that cost a measurement to learn; the worklog it cites has the numbers and the host.
`docs/worklogs/` holds the history of each change, `PATCHSET.md` what the fork carries today; this
file holds what carries over to the next change.

## Check the full span of a masked vector at the end of a page

A disabled lane can still matter for timing. On a Xeon w9-3595X a
38 by 8 LU panel with 32 bytes to spare before a 4 KiB boundary took
1486 ns when the next page was nonresident and 731 ns when resident.
The active lanes and matrix address were identical. Sweep the distance
from the column end to a page boundary, check residency outside the
timer and compare both states at the same address. A different driver
can hide the effect just by moving the allocation. See the
[short LU experiment](docs/worklogs/2026-12-29-short-f64-lu.md#masked-tails-at-a-page-boundary).

## A row split fragments a column-major matvec's columns

A column-major matvec that splits rows gives each participant `m / width` rows of every column:
a short chunk separated by the leading dimension, repeated `k` times. For a large square block
this loses to splitting columns, where each participant streams whole contiguous columns and the
reduction is only `m * width` elements. Measured on the `f64` column-major triangular solve at
`k = 1` (Zen 5, Ryzen AI 9 HX 470): the 512-row top product of `n = 1024` moved the 4T solve from
71.3 to 59.7 us, and the 768/384 products of `n = 1536` from 274.7 to 200.8 us (4T) and 219.5 to
124.2 us (8T) when the large square blocks switched to the column split. Small squares (`n = 512`,
256-row products) and `n = 768`'s 384-row block with `ld = 768` still preferred the row split, so
the gate is a size and column-span threshold, not every square; tall and wide (`m != k`) products
keep the row split (`docs/worklogs/2026-12-29-triangular-solve-f-order-column-split-512.md`).

## Measure the breakdown before designing

Two design reviews of the blocked bidiagonalisation did not predict either of the two effects that
decided it (strided rows, worker wake-ups). One per-stage timing pass did
(`docs/worklogs/2026-10-23-blocked-bidiag.md`). Put temporary timers around the stages of the loop
you are changing, at 1T and 8T, before choosing where to work; remove them before committing.

## Rows of a column-major matrix are strided operands

A row of `A` has stride `m`. `matmul` reaches a `matvec` kernel only for a one-column or one-row
destination (`faer/src/linalg/matmul/mod.rs:1236`), and the two kernels accept different layouts:
`matvec_colmajor` takes a contiguous destination (`ColMut<'_, T, Dim<'M>, ContiguousFwd>`, `:891-899`)
and a `rhs` of any stride, while `matvec_rowmajor` takes a contiguous `rhs` and accepts a strided
destination (`:762-770`). Which one a call reaches depends on the leading transposition in
`matmul_imp` (`:1226-1310`), so the layout that costs a gather is the *rhs* in one kernel and the
*destination* in the other; nothing here says a strided operand alone reaches the general kernel.
The matrix has its own requirement: the column-major kernel needs a column-major `lhs`
(`:1238-1239`) and the row-major one a row-major `lhs` (`:1253-1254`), so an `lhs` strided in both
directions runs neither, and gathering a vector does not change that. A reflector's norm becomes a
strided reduction in any case. Gather the row into a contiguous buffer
once, update it, reflect it and use it as the products' vector there, scatter once
(`bidiag_blocked_panel`'s `w`). The row-side steps of the panel went from 15 ms to 6 ms at n = 512.

## A leading dimension that is a multiple of 1 KiB aliases L1 sets

The L1 here is 48 KiB, 12-way, 64 sets: addresses 4 KiB apart share a set, and a 512-row `f64`
copy has exactly that column stride, so every entry of a row lands in one set and twelve of them fit.
The bidiagonalisation touches a row per step and ran a fifth slower at 512 than at 500 or 520. The
SVD driver pads its work copy by 64 bytes per column when the stride would be a multiple of 1 KiB
(`svd/mod.rs` `work_rows`): 18.6 -> 15.3 ms at eight threads. Benchmark shapes are powers of two,
so this is where it shows; a vendor's `?gebrd` at 512 matches our 500.

## Move a strided pass into the sweep that already streams the data

A pass over one row of a column-major matrix costs a line per column, and at a 4 KiB leading
dimension those lines share a set; done every step it can be a third of the call (full-pivot LU,
the pivot row swap at f64 512). The columns that a later step reads are being streamed anyway by
the step's own update, so their entries can be swapped there; the columns no later step reads can
wait for one column-wise pass at the end. Two details decide whether it pays: make the scalar
store one column ahead of the vector loads that read the same column (otherwise the loads wait on
it: f64 n = 32 went 10.7 -> 17.1 us before the lag, 11.9 after), and keep every per-element
operation as it was, so the result keeps its bits (`docs/worklogs/2026-11-19-lu-eigh-fullpiv-shapes.md`).

The same reordering applies to a sequence of rotations: apply a chunk of them to a strip of rows
held in registers instead of one rotation to two whole columns. Bound the chunk: a strip that walks
every column of a block inside a 512-row matrix walks columns 4 KiB apart (8 rotations per chunk;
the whole sweep at once was 16 % slower at n = 512).

## The team is the caller's, and it is held across the work

`Par::Team` is the exclusive authority over the reserved members of a `threadteam` team. A reserved
member spins for a bounded budget of polls and then parks. The budget is the pool's, not faer's
(threadteam 0.5.1 as locked in `Cargo.lock`; `faer/Cargo.toml` requires `^0.5.1`):

* by default 300,000 polls on x86-64 (about 3-7 ms depending on the core's `PAUSE`) and 2^21 on
  aarch64 (`SPIN_POLLS_DEFAULT`, threadteam `src/pool.rs`), unless the caller sets
  `PoolBuilder::spin_polls`;
* at most 100 polls when the scope is oversubscribed, that is when it has more participants than
  CPUs in the caller's set (`THROTTLED_POLLS`, threadteam `src/park.rs`), whatever the pool's setting.

With the default budget on a scope that is not oversubscribed, a sequence of regions closer together
than the budget pays no wake and a longer gap parks the members once. On an oversubscribed scope the
window is 100 polls, so only regions issued almost back to back avoid a wake. Each member keeps the
range it had in the previous region, so a core's L2 keeps its slice of the trailing block across
them: the blocked bidiagonalisation's two products per step went 10.3 and 10.6 ms to 2.7 and 3.7 ms
at 512, 8T, with nothing but the reservation (`docs/worklogs/2026-10-23-blocked-bidiag.md`; the
reservation was a spindle group there, the mechanism threadteam kept when it replaced it).

The library never builds a team; the width, the lifetime and the thread count are the caller's
(`colmat::team` is the route, not the policy). A caller that runs parallel work repeatedly owns the
`threadteam::Pool` and `Team` once and lends a `Par` from the team to each call:

```rust
// once: 8 participants, the calling thread and 7 reserved workers
let pool = threadteam::Pool::builder().threads(8).build()?;
let team = pool.into_team(8).ok().expect("an idle pool");
// per call: the reservation is already held, the call gets the authority
for (a, h) in work {
    let mut exec = team.exec(8);
    exec.team(|t| qr_in_place(a.as_mut(), h.as_mut(), Par::Team(t), stack, params))
        .ok().expect("a team token for an idle team");
}
```

`colmat::team::with_team(width, ..)` is the one-off form: it builds a pool and acquires its members
inside the closure, measured at 50 us to 5 ms per call on the M5 depending on whether the threads
came back from threadteam's cache of idle pools, against 0.6-1 us for a token taken from a team the
caller already owns. On a call of tens of milliseconds that is lost in the work; in a loop of short
calls it is the difference, and no measurement here shows `with_team` buying anything back.

Corollary: a region runs on the members of the token it was handed, never on a runtime outside it.
The entry points of `utils::thread` (`for_each`, `for_each_with_par`, `join_raw`, `join_sized`,
`split`, `with_width`) divide the token and deal the work to its members. A rayon iterator
(`par_chunks_mut`, `par_iter`) is only a splitter there: `for_each` consumes its producer and deals
the blocks to the team, so no rayon job is started and the machine does not run more threads than the
caller granted. Rayon itself is a private pool in this fork (`threadteam` builds its own
`rayon::ThreadPool` and never starts the process-global one), so driving the iterator with rayon
(`.for_each`, `rayon::join`) instead of handing it to `utils::thread` is what leaves the token's
members for the calling thread's registry.

## A small values-only SVD does not pay for a team

The width has a lower end too, and it can sit higher than a shape-only threshold assumes. An explicitly
requested `Par::Team` can be **slower** than `Par::Seq` for a small values-only SVD, because the call
pays its dispatch and there is little work to pay it back with. Colmat.jl's reproducer in
[tensor4all/colmat-rs#364](https://github.com/tensor4all/colmat-rs/issues/364), run on a shared Zen 5
workstation with team creation outside the timer, reports medians of 25 warmed
`Mat::singular_values` calls: f64 n = 96 0.213 ms (`Seq`) / 0.231 (`Team(4)`) / 0.239 (`Team(8)`);
c64 n = 64 0.130 / 0.138 / 0.141 ms. A second, independently built crate reproduced the direction.
Treat that as a data point, not a guarantee: the host was shared, the magnitudes move with the build
and the run, and no width is promised here. Size the width from your own measurement of your own
input; the general team-width policy is
[tensor4all/colmat-rs#280](https://github.com/tensor4all/colmat-rs/issues/280), and the larger f64
sizes are covered by [tensor4all/colmat-rs#259](https://github.com/tensor4all/colmat-rs/issues/259)
and [tensor4all/colmat-rs#83](https://github.com/tensor4all/colmat-rs/issues/83). The same note is in
the rustdoc of `Mat::singular_values`; no dispatch, threshold or kernel changed for it.

## A small product does not pay for a team

The same lower end applies to a single product. `Par::Team` is an explicit request and colmat does not
turn it into `Par::Seq`: the cost model chooses the width inside the team section, and when no width
pays it runs the sequential kernel on the caller. By then the section has been entered and its
dispatch paid, so for a small product a caller-side `Par::Seq` is strictly cheaper.
[tensor4all/colmat-rs#324](https://github.com/tensor4all/colmat-rs/issues/324) measured it directly:
f64, square column-major `matmul_with_conj_uninit`, 8 participants with `pin_participants(false)`, the
team kept for the whole run with one `exec(8)` and one section per call, colmat 0.34.0 and threadteam
0.6.0. Each cell is the median of five alternations, each one the median of 41 timed batches, and the
range over three processes:

| n | 2mnk | Zen 4 8945HS | Zen 5 9955HX | Coffee Lake i9-9900K |
|---:|---:|---:|---:|---:|
| 32 | 6.6e4 | 1.38-1.41 | 1.20-1.22 | 1.08-1.12 |
| 48 | 2.2e5 | 0.99-1.04 | 1.24-1.47 | 0.98-1.04 |
| 64 | 5.2e5 | 0.69-0.70 | 0.75-0.79 | 0.83-0.84 |
| 96 | 1.8e6 | 0.40 | 0.46-0.48 | 0.25-0.31 |

(`team/seq` time; below 1 the team wins.) An empty section cost 0.2-0.7 us unpinned. Pinning the
participants raised it to 3.4-9.2 us and moved the crossover to about `1e6`-`1.4e6` flops.

The decision recorded in that issue: no host-class table and no automatic downgrade inside colmat,
because the parallel choice would then depend on a host class the caller cannot see. Consumers choose
`Par::Seq` below `2e5` flops (`2mnk`) with unpinned participants and below `1e6` flops with pinned ones;
above `5e5` the team won on all three hosts. The hosts were shared workstations (load about 1-4, no
CPU set on two of them), so treat the floor as conservative guidance and measure your own shape where
it matters. The same note is in the rustdoc of `matmul` and `matmul_with_conj`; no dispatch,
threshold or kernel changed for it.

## A team member must start its job with a clean upper vector state

The `t4a-private-gemm-x86` kernels are assembly that return without `vzeroupper`. Compiled code
clears the state whenever it leaves an AVX function, so the leader is cleaned as a side effect; a
member goes back to `threadteam`'s wait loop, which has no AVX code, and starts its next job dirty.
In that state every legacy-SSE scalar instruction carries a false dependency on its destination's
upper bits: independent scalar work (the D&C's secular roots, divisions over the poles) ran 3.7
times slower on a member, while a dependent chain was unaffected, so a region that scales badly
only in its scalar part can be this rather than load imbalance. `team::end_of_job` clears it on
every participant (`docs/worklogs/2026-11-19-eigh-dirty-upper-state.md`: `eigh` 4T n = 512
23.8 -> 15.1 ms). `XGETBV(1)` bits 2 and 6 show the state, and a test reads them; any new path that
hands work to a member outside `utils::team` needs the same clear. Clearing on sequential calls
buys nothing, and a 5-7 % shift on a sequential cell after such a change is worth rebuilding with
`-C llvm-args=-align-loops=64` before believing it: loop placement moved the c64 bidiagonalisation
by that much with no changed code on its path.

## A region costs about 1.5 us on a team, and a threaded gemv of 512 is 6 us

Measured with `probes/gemv-threads` (faer-benchmark, diagnostic): one 8-job region on a held team
costs 1.75 us, and `threadteam`'s `aarch64-apple` row puts a section at 1.4 us at width 6 and 3.0 us
at width 2. The matvec path is taken only for a one-row or one-column destination (`m == 1` or
`n == 1`; the one-column case is direct, the one-row case transposes), and its width is
`cost::par_width` over the left operand's element count — `lhs.nrows() * lhs.ncols()`, so `m*k`, or
`n*k` after the one-row transpose (`faer/src/linalg/matmul/mod.rs:775`, `:904`) — at `rate::matvec`
with one section, not a fixed element count: below the width that pays it runs sequentially. A step
that issues two regions pays about 3-4 us of synchronisation; 384 steps are 1.5 ms. Design the loop
so that the regions are the big products, not the short ones.

## Short products are bandwidth-bound in L2, not call-bound

A 512x16 vector product costs 1.2 us at 50 GB/s with `Par::Seq`. Fusing eight of them per step buys
little; halving the panel width halves them (8-16 flat, 32 slower).

## dqds: the sweep is latency-bound, so only the sweep count matters

One division sits on the dependency chain per entry (`delta -> ahat -> a / ahat -> delta`), about
10 ns at this clock, the same for everyone. Speed comes from fewer sweeps: a shift that is rarely
rejected (the trailing 2x2's eigenvalue backed off by twice its eigenvector-weighted second-order
coupling), a release test in the eigenvalue's units (`(100 eps)^2 (sigma + a)`, not the shifted
factors, which go to zero as the shift converges), ping-pong buffers so a rejection costs no copy
(`docs/worklogs/2026-10-23-dqds-shift.md`: 13 accepted and 9 rejected sweeps per value at 64 became
3.7 and 0.3). Count sweeps before touching the shift.

## Thresholds are measured, with the table beside the constant

Block width and floor (`bidiag.rs`), the dqds back-off factor, the padding threshold: each has its
scan in the worklog and a one-line summary next to the constant. A threshold without its table is a
guess.

## A panel made of short regions is hidden, not split further

The blocked QR's panel at 4096 is 121 ms at 16T and barely shrinks with the thread count or the block
width (block 128 → 32 cuts its arithmetic 4x and its time 104 → 86 ms). It is a fixed cost per
recursion node, at serial `dgeqr2`'s speed. Splitting its applies by rows or packing their basis
changed it by 1 ms; overlapping it with the previous block's trailing apply on a split team
(look-ahead) is the lever (`docs/worklogs/2026-10-30-qr-lookahead.md`, faer#160). Before threading a
stage further, time it at block widths that differ by 4x: if it does not follow the arithmetic, hide it.

## An overwrite-only entry does not keep the replace entry's dispatch for free

`matmul_with_conj_uninit` writes a fresh destination, and the routes it takes are not the replace
entry's: it fills and returns for an empty `k` (`:1675-1679`), fills and re-enters for a one-row
product (`:1680-1691`), takes `t4a-private-gemm-x86` with `Accum::Replace` for a native scalar above
one row when AVX-512F, or AVX2 plus FMA, is detected (`:1692-1709`); a native scalar without that
kernel — another target, a missing instruction set, or `std` off — fills and re-enters
(`:1786-1793`); and other scalars compute each element in place (`:1795-1810`). The original claim — that the replace entry's dispatch is kept — was wrong in both
directions, so an overwrite-only entry has to restore the dispatch by hand, and only where the fill
it was avoiding is smaller than the kernel it lands on (tensor4all/faer#200). That last condition is
guidance, not a rule the dispatch applies: the worklog measured it for `m = 1` on a few shapes and
found `m = 2/8/16` unchanged (`docs/worklogs/2026-11-03-matmul-uninit-thin.md`), so measure before
relying on it elsewhere.

## Profile the repair after parallel secular roots

Parallel root finding does not parallelize a divide-and-conquer EVD merge's
weight repair or eigenvector construction. In a local f64 512/8T reference
scan, their top-level loops still took about 19% of whole-call time. Independent
weights and complete columns can be split without changing each item's scalar
arithmetic or introducing partial matrices. Count the actual non-deflated
poles, not the original dimension, when estimating their work. The experimental
repair-only whole-call ratio was 0.7502; portability and 64-core acceptance are
still unverified (`docs/worklogs/2026-11-14-eigh-parallel-repair.md`).

## A merge loop's width follows its non-deflated poles, not the matrix size

The divide-and-conquer SVD merge has three loops whose items are independent: the
secular-equation roots, the weight repair and the singular-vector columns. Their work is
`m^2`, `m^2` and `m (n + m)` in the `m` nonzero entries of `col0`, not `n^2`: a heavily
deflated merge has few expensive items even at a large `n`, and splitting by `n` alone
dispatches work no thread can use. The width gate is capped by `m` and uses the same
cost-model rule as the EVD's secular roots; each loop opens one section over contiguous
items, and the result stays bitwise equal for every width because no arithmetic is shared
between items (`docs/worklogs/2026-12-30-svd-dc-merge-parallel-508.md`).

## Match the harness's leading dimension before reading a boundary cell

`Mat` pads its column stride to a multiple of 8 elements, so a probe built on `Mat::from_fn`
measures n = 511 at ld 512 and n = 513 at ld 520, while the campaign factors a dense ld = n buffer.
At 2^k +- 1 that swaps which side aliases: the probe had 8T LU 513 5 % faster than 511, the record
the reverse. Build boundary probes on a dense slice (`from_column_major_slice_with_stride_mut`)
and scan the padding separately (`docs/worklogs/2026-11-19-lu-lookahead-panel.md`).

## Look ahead only where the panel outlasts the leader's share

Overlapping a sequential panel with the rest of a team product saves `F/p + P - max(P, F/(p-1))`,
which is positive only when `P > F / (p (p - 1))`. An always-on 64-column look-ahead won 0-3.7 %
at LU 256-1024 in the panel scan (4T 257 3.7 %, 8T 1024 0 %) and lost 5.7 % at 4T 1024 and 3 % at
8T 1536, where the far product dwarfs the panel; the gate
kept the wins and made the large cells level. Use it for a panel that gains nothing from the
team (64 columns in the LU), not for one that does (`docs/worklogs/2026-11-19-lu-lookahead-panel.md`).
The panel width, the minimum team and the panel-to-product cost ratio are constants measured for
`f64` on one host; they are applied unmeasured to the other dtypes.

## Below the blocking sizes, the block apply's calls are the cost

A blocked factorization at `n = 32` (block width 4) is dozens of products of a few hundred
multiply-adds; `nano_gemm` runs them at 6-8 GMAC/s on Zen 5 (AVX2) and the colmat wrapper adds
little, so neither the team grid nor the wrapper is the lever. A level-2 sweep with one SIMD
dispatch per reflector, several target columns per step so their reductions overlap, and two
reflectors per sweep cut `qr_factor` by 41-55% at 32-96 (`docs/worklogs/2026-11-22-small-qr-level2.md`). Check
whether one thread is as slow as eight before blaming the split: there it was 16.7 against 17.4 us.
Gate such a path by work on a team (a complex multiply-add is about four real ones), and keep a
consumer that is one wide product (a single wide block) on the team route.

## A reflector of two or three entries is one dispatch too many, and bitwise it need not be

`lahqr` builds a 3-entry reflector per bulge step and per `istart2` probe; going through the generic
`make_householder_in_place` (a SIMD dispatch, the three-accumulator `norm_l2`, two `zip!` passes) was
11-22% of the whole Schur call at n = 16..64. Doing the same arithmetic in registers is bit-identical:
for a tail of at most two entries each square sits alone in its SIMD lane, so `norm_l2`'s unscaled
sum is `x0^2 + x1^2` on every ISA, and the rest of the generator is scalar already. Before assuming a
specialised kernel "changes rounding", check whether the reduction it replaces has more than one
term per lane at that size (`docs/worklogs/2026-12-10-lahqr-small-reflectors-390.md`).

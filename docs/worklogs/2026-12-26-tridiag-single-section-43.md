# One-section tridiagonal step with an in-section partial reduction (`#43`)

## Decisions

- **Why the reduction still had a tail.** After #455 the tridiagonal partial reduction was
  parallel over row slices, but `tridiag_in_place` opened a second team section for it after the
  fused column-block update. Every parallel step therefore paid two section dispatches. On an
  `evo` worker (8-CPU slot, AMD Ryzen AI 9 HX 470) the reduction's local share of `f64 n = 1024`
  rose from about 2.2% at 2T to 4.9% at 4T and 9.6% at 8T because the second dispatch cost grew
  while the fused work per thread shrank.
- **Chosen approach: one section with a barrier.** The fused column-block update and the
  row-slice reduction now run in one `TeamExec::run_with` section. Every participant computes its
  column block, waits at the participant barrier, then the participants below `min(nthreads, n2)`
  reduce their row slices in the same section (`utils::team::run_with_barrier` and
  `utils::thread::run_with_barrier`). The column partition, row-slice partition, zero skipping,
  SIMD batching and `0..nthreads` summation order are unchanged, so results stay bitwise
  repeatable at a pinned width. No public API or scratch query changes.
- **The gate still charges two dispatch costs.** The step opens one section and synchronizes once
  at the barrier; keeping the two-cost charge leaves the threshold and the set of parallel steps
  unchanged. Lowering it to one would dispatch more small trailing steps, which was not measured
  as a win.
- **Rejected:** capping the tridiagonal width at `c * sqrt(rem)` (the issue's earlier
  serial-reduction suggestion). With the reduction already parallel, the cap only affects late
  small-`rem` steps and trades fused parallelism for a small reduction saving. Rejected: changing
  the summation order to a tree, which keeps the total partial-buffer work and changes rounding.

## Verification conclusions and constraints

- Focused tests updated for the combined section: `tridiag_parallel_reduction_matches_sequential`
  checks one run section per parallel step; `tridiag_parallel_reduction_itself_dispatches` pins
  `run[4] == 13` and zero splits for the fixed-width boundary; the `f64`/`c64` repeatability and
  `n2 < nthreads` coverage is unchanged.
- Local paired release scan (`main` `8b04bff6` before vs this branch, `evo-w8`, AMD Ryzen AI 9 HX
  470, slot CPUs 4-11, `nproc` 8, `performance` governor, boost enabled, observed CPU frequency
  1.92-3.30 GHz of a 5.30 GHz maximum, host load average ~2.5-3.0 shared with other worker slots,
  best of 21 for `n <= 512` and best of 3-11 for larger sizes, `f64` and `c64`, `tridiag_in_place`
  in ms):

  | case | before ms | after ms | speedup |
  | --- | ---: | ---: | ---: |
  | f64 n=256 4T | 0.821 | 0.750 | 1.09x |
  | f64 n=256 8T | 0.824 | 0.745 | 1.11x |
  | f64 n=384 4T | 1.812 | 1.680 | 1.08x |
  | f64 n=384 8T | 1.670 | 1.496 | 1.12x |
  | f64 n=512 4T | 3.276 | 3.070 | 1.07x |
  | f64 n=512 8T | 2.814 | 2.579 | 1.09x |
  | f64 n=1024 4T | 17.65 | 17.41 | 1.01x |
  | f64 n=1024 8T | 16.61 | 15.06 | 1.10x |
  | c64 n=256 4T | 1.440 | 1.339 | 1.08x |
  | c64 n=256 8T | 1.288 | 1.168 | 1.10x |
  | c64 n=512 4T | 7.444 | 7.255 | 1.03x |
  | c64 n=1024 4T | 56.19 | 54.97 | 1.02x |

  The 1T rows were unchanged (f64 n=512 7.15 -> 7.22 ms, n=1024 54.1 -> 54.2 ms; c64 n=512
  21.9 -> 22.0 ms, n=1024 0.204 -> 0.199 s). Larger sizes and c64 8T had run-to-run spread from
  the shared host; the table keeps the stable paired cells. The host is a shared worker slot, not
  a quiet campaign host; the `64T` quiet-host acceptance measurement for `#43` remains unverified,
  and upstream `faer` was not measured.

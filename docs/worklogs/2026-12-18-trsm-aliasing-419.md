# Leading-dimension aliasing in the non-unit and small-panel triangular solves (#419)

No upstream revision was measured. Host: evo, AMD Ryzen AI 9 HX 470 (Zen 5, 48 KiB 12-way L1D),
a development worker with the performance governor and boost on, shared with other jobs (load
average about 3). One thread pinned to one core, or a 4-member team on four cores. These are paired
A/B runs of two binaries on that host, not a campaign. Baseline: `main` at `bfbb293c`.

## Decisions

- **Cause, the same as #235's.** The probe's `trsm` is `solve_lower_triangular_in_place`, the
  non-unit lower solve. It had no staging at all, so the `n <= 128`, `k <= 64` nodes of a 512- or
  1024-row matrix walked rows of a 4 KiB-stride right hand side. The unit solve's staging from the
  2026-11-05 record was missing there. The probe's `U` panel (`b = 16`, 16x16) is the unit solve,
  but its 16 columns put 16 lines into one set, under that record's 24-line floor. So the issue's
  suspicion holds for both kernels: aliasing at the caller's stride, on the paths that read the
  right hand side in place.
- **Measured, staged against in place** (`ratio` = in place / staged, 1T, f64; the full grid is in
  the doc comment of `stage::conflicts`). Non-unit, 4 KiB and 8 KiB strides: 1.2-3.3x for every
  `k >= 16` at `b = 16..128`. Unit, 4 KiB, `k = 16`: 1.23-1.61. The same 16 lines per set at a
  1 KiB stride (`k = 64`) lose 0.74-0.93, and at 2 KiB (`k = 32`) they are level (0.92-1.02). Lines
  per set alone does not separate a win from a loss. Whether the stride is a multiple of the 4 KiB
  set period does: there a strip of rows across the `k` columns is `k` lines of one set.
- **Chosen rule.** Stage at 24 lines or more as before, or at a 4 KiB multiple once the lines
  exceed the 12 ways. A finer scan at 4 KiB put the turn between `k = 12` and `k = 13` for
  `b <= 64`; at `b = 128` it is level until 14 and wins from 16. The staging itself is unchanged:
  the same buffer, copy and recursion. The non-unit lower solve now runs the same block as the unit
  one. The row-stride test accepts -1, so the upper solves (reversed rows) stage too: upper `trsm`
  at 512 was 1.42x off its padded stride before.
- **Fixed in passing: a re-entrant fallback.** When this thread's buffer is already borrowed, the
  node no longer calls itself again. Before, the repeated call would take the same branch every
  time. Now the node falls through to the in-place recursion.
- **Rejected: a cheaper copy.** Copying a 16x16 block in and back costs 110-120 ns at every stride,
  through `copy_from` or a plain per-column slice copy (100-111 ns). The staged `U` panel, 431 ns
  against 310 ns padded, is the padded solve plus that copy: the solve on the staged buffer alone is
  281 ns, so 431 ns belongs to the staged path, not to an in-place solve. The rest of the gap is copy
  time, not aliasing.

## Verification conclusions and constraints

- Paired, base against candidate, two interleaved repeats each (ratio = power-of-two ld / padded
  ld, same binary):

  | kernel | base 512/520 | cand 512/520 | base 1024/1032 | cand 1024/1032 |
  |---|---|---|---|---|
  | `trsm` (non-unit lower, n = k) | 4.14/2.81 ms (1.47x) | 2.90/2.82 (1.03x) | 27.5/22.1 (1.24x) | 22.9/22.2 (1.03x) |
  | upper `trsm` | 4.03/2.85 (1.42x) | 3.06/2.83 (1.08x) | 27.9/22.9 (1.22x) | 23.8/22.5 (1.06x) |
  | `U` panel unit lower 16x16, staged / in place padded | 812/311 ns (2.6x) | 431/310 (1.39x) | 812/321 (2.5x) | 441/331 (1.33x) |

- Guards: LU and Cholesky in place at n = 255/256/257/512/1024 (dense, ld = n), 1T and a team of
  4, base against candidate: every pair within the repeat spread. The largest move is 4T LU 512,
  881 -> 857-863 us, a win. `trsm` at n = 128/255/257/511/513 is level; at n = 256 (2 KiB, 64 columns
  = 32 lines) it went 423 -> 396 us.
- Test `aliased_rhs::staged_solve_is_bitwise_the_in_place_one` now runs all four solves and the
  16x16 shape: bitwise equality against the padded stride and proof that the path ran. On `main` it
  fails at `UnitLower n=16 k=16`. `aliased_rhs::conflicting_strides` pins the rule: 4 KiB at 12/13
  columns, 8 KiB, 2 KiB at 47/48, 1 KiB, and c64.
- **`syrk` not reproduced.** On this host `triangular::matmul` with `rhs = A^T` at 512/520 and
  1024/1032 is flat (2.82/2.81 ms, 22.7/22.5 ms), on `main` and on 0.35.0 (`7b9ad9af`, the revision
  the issue measured). On x86_64 that call goes straight to `t4a-private-gemm-x86` (`DstKind::Lower`),
  which does not pack the right hand side of a square product (`pack_rhs = tall`). So the
  microkernel reads `A^T`'s rows at the caller's stride. That is a plausible mechanism for the 1.47x
  on evo2 (Ryzen AI MAX+ 395, boost off, 3 GHz), where the product runs about 1.7x faster per call
  than here. It is a hypothesis, not a measurement. It is left to evo2 and to the packing knobs of
  t4a-private-gemm-x86#41 (probe B1); this change does not touch it.
- **Unverified.** Only evo (Zen 5). evo2, the issue's acceptance host, and the probe B2 re-run are
  not done. f32/c32/c64 timings were not run (the rule is in bytes, so a c64 256-row matrix is a
  4 KiB stride). Thread counts above 4 were not run.

## Follow-up on `main` `091d12d9` (evo, same host class, 1T `taskset -c 8`)

What stays open after the change above was re-checked; no code change came out of it.

- **The symptom, reproduced.** `bfbb293c` (before the change): `U` panel 16x16 ld 512/520
  712/311 ns (2.29x), 1024/1032 721/321 ns. `trsm` 512/520 4.145/2.815 ms (1.47x), 1024/1032
  27.55/22.20 ms (1.24x). At `091d12d9`: `U` panel staged path 431 ns against 321 ns in place
  padded (1.34x), of which the solve on the staged buffer alone is 281 ns; `trsm` 2.922/2.830 ms
  (1.03x) and 23.06/22.34 ms (1.03x). The probe-B2 way of restoring only the active 16x16 block
  (data hot) gives the same picture: 712-761/301-310 ns before, 431-451/311-321 ns now.
- **The `U` panel's remaining gap is the copy, and it does not shrink.** With hot data and the
  timer's 30 ns subtracted: copy in 40 ns, copy out 50 ns, the solve on the staged buffer 281 ns,
  the padded in-place solve 281 ns. Rejected:
  - Splitting the 16 columns into chunks of 8 (8 lines per set, under the 12 ways), no copy:
    571 ns at ld 512 and 441 ns at ld 520 against 431/321 unsplit. Each solve call carries
    about 60 ns of fixed cost (recursion and product dispatch), more than the copy.
  - A per-column `copy_nonoverlapping` instead of `copy_from` in `stage::with_staged`. It wins in
    a hot loop of copies alone (122 -> 100 ns at ld 512, 106 -> 71 ns at ld 520), but end to end
    the `U` panel was 431-441 ns at ld 512 for both, interleaved twice. Not carried.
  In a 512 LU the 32 `b = 16` panels cost about 3.5 us of this gap: not worth a new kernel.
- **`syrk` is still flat here, whichever operand is padded.** `tri_matmul` lower, `A * A^T`, 1T:
  n = 512, ld of the lhs and dst / ld of the `A^T` storage 512/512 2.889 ms, 520/520 2.863,
  512/520 2.869, 520/512 2.874. It was flat before the change too (above); at `091d12d9` the plain
  ld 512 / 520 pair is 2.862 / 2.829 ms (the `syrk` row of the PR's before/after table), inside
  that sweep's spread. n = 1024: 23.21, 22.87, 22.93, 23.09 ms. `gemmt` 2.853/2.846 ms
  and 22.70/22.58 ms. The same `syrk` takes 2.86 ms here against 1.65 ms padded on evo2 at
  3 GHz. This mobile Zen 5 most likely runs AVX-512 on 256-bit datapaths, so the kernel is
  compute-bound and hides the L1 misses. `perf_event_paranoid = 4` on this host, so the misses
  cannot be counted either. A `syrk` change cannot be chosen by measurement on evo; it needs evo2.
- Commands: the reproduction crate of PR #433 plus the modes `uhot` (active-block restore),
  `parts`, `split`, `copyvar`, `syrkmix`; one binary against `bfbb293c` and one against
  `091d12d9`, run alternately with `taskset -c 8`.

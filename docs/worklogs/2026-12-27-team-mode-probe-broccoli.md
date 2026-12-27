# Team mode probe on broccoli (#50)

## Decisions

- `#50` closes as fixed by explicit placement: on broccoli, the host of the original report, 0 of 20
  processes are slow with `Places::Threads` + `ProcBind::Close`, against 5 of 20 unpinned. The
  falsified branch (slow processes persist with explicit placement, move to threadteam-rs) does not
  apply.
- No production code change. `colmat`'s team route already uses threadteam's default placement, as
  recorded in the [minisforum record](2026-12-26-team-mode-probe-minisforum.md). This run measured
  the explicit `Close` arm, not the default separately.

## Verification conclusions and constraints

- Conditions are in [host.txt](evidence/2026-12-27-team-mode-probe-broccoli/host.txt), per-process
  results in [summary.tsv](evidence/2026-12-27-team-mode-probe-broccoli/summary.tsv), and the complete
  stdout of every process is next to them. "Slow" is a median of at least 0.7 times the one-thread
  median (5.954 ms), a threshold chosen for this record.
- Unpinned: 5/20 slow (medians 8.49-17.57 ms), the rest 2.18-2.59 ms. Pack: 0/20 slow, medians
  2.28-2.60 ms. By repetition, 119/400 unpinned are slow (up to 63.1 ms); the 10/400 slow pack
  repetitions are all the first of their process (up to 5.08 ms).
- Stacking is the likely cause, on indirect evidence. In all 14 unpinned processes with three or more
  slow repetitions, 2-4 threads have at most 0.75 of the largest CPU time and take 31-74% of the
  involuntary switches
  ([thread-ticks.tsv](evidence/2026-12-27-team-mode-probe-broccoli/thread-ticks.tsv)). The distinct
  CPU count is 16 in every process, but it is read at the end, after the slow phase; the probe's
  sampler was not used, so stacking was not observed directly.
- Parking is not the main cause: 74 of the 119 slow repetitions have no park event, and slow process 5
  has none at all. The pack arm has none either.
- Publish-to-share latency, median over unpinned repetitions: mean 156.8 us and maximum 2917 us in slow
  ones, 6.2 us and 121 us in fast ones. Publishes, shares and members are the same in every process.
- Difference from the original report: no process was slow on all 20 repetitions. Each unpinned process
  recovered to 2.2-2.3 ms, after at most 17 slow repetitions.
- Limits: one run on a shared host with the governor on `schedutil` and boost on; upstream was not
  measured.

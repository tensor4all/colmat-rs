# Team mode probe on minisforum-w5 (#50)

## Decisions

- The per-process slow mode is the unpinned placement arm: with `threadteam` 0.7
  `ProcBind::Unpinned`, the scheduler stacks spinning participants on one CPU,
  and every repetition waits on the stacked member. `colmat`'s team route
  (`team::with_team` and caller-owned pools) uses threadteam's default placement
  (`Places::Threads` with `ProcBind::Auto`), which resolves to `Close` on this
  single-NUMA host and pins one participant per CPU. No production code change
  is needed.
- The probe (`faer/examples/team_mode_probe.rs`, landed by #474) is the guard;
  this record carries the minisforum-w5 evidence because the broccoli window in
  the issue comments could not be reached from this slot. No upstream revision
  was measured; the probe ran on fork `main`
  `8b04bff659eb62fd895f97126b6db6ca30f26ef3`.

## Verification conclusions and constraints

- Host: minisforum-w5, i9-13900HX, `nproc` 24 (one NUMA node, one L3 domain),
  800-2200 MHz (`powersave` governor), Linux 7.0.0-44-generic, rustc 1.96.0.
  The host was shared with an unrelated CPU-bound process on one CPU; the
  measured set was `taskset -c 0-15`. Complete per-process stdout and the
  summary table are in
  [evidence](evidence/2026-12-26-team-mode-probe-minisforum/summary.tsv) and
  [host.txt](evidence/2026-12-26-team-mode-probe-minisforum/host.txt).
- Unpinned arm, 20 processes of `team_mode_probe --placement unpinned 16 512 20`:
  20/20 were slow on every repetition (median 17.8-35.8 ms; per-process minimum
  17.4-30.6 ms, maximum 29.6-83.1 ms), with 14-15 distinct CPUs for 16 threads,
  171-759 involuntary switches, and the same static 51 publishes / 186 shares /
  15 members in every process. The 1-thread reference on the same set is
  8.07 ms, so this is a 2.2-4.4x slowdown, not the exact 1-thread plateau of the
  broccoli report: a stacked spinning member stalls each join on scheduler
  slices.
- Pack arm, 20 processes with `.places(&[Places::Threads])` and
  `.proc_bind(&[ProcBind::Close])`: 16/16 distinct CPUs and 0/20 slow at the
  1-thread time. 10/20 ran at 2.931-2.954 ms (processes 2, 3, 5, 7, 8, 9, 14,
  15, 19, 20); 10/20 ran at 5.757-5.920 ms (processes 1, 4, 6, 10, 11, 12, 13,
  16, 17, 18) from the external host process sharing one pinned CPU
  (involuntary switches 1-37, zero park events in every process).
- Diagnosis: not work stealing or a per-process thread-count decision (the same
  static 51 publishes / 186 shares / 15 members and full-width splits appear in
  every fast and slow process; no fallback to `Par::Seq`), and not parking (the
  pack arm has 0 park events; 69/400 unpinned repetitions across 18/20 processes
  have 1-8 parks, while 331/400 slow unpinned repetitions and processes 13 and
  19 have 0 parks). It is CPU placement: unpinned spinning members stack,
  and explicit one-CPU-per-participant placement removes the stack. The
  remaining 5.77 ms pack processes are external host contention on one pinned
  CPU, which the library cannot fix safely.
- Not verified: the broccoli 16T window required by the issue comments (no
  access or keys from this slot), a quiet host without the external CPU-bound
  process, and the exact 1-thread plateau.

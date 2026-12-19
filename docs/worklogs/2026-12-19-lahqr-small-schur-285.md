# lahqr small-n real Schur gap after #395/#426 (#285)

## Decisions
- Inline `lahqr_shiftcolumn` into `lahqr` with `#[inline(always)]`. The helper is called
  from the backward `istart2` probe once per candidate subdiagonal (`3813` calls at n = 64 on
  the #285 matrix) and once per bulge sweep. Out of line, each call carried the `MatRef`/`ColMut`
  view construction, bounds checks and function call overhead; the generic inner arithmetic
  is only a handful of operations. Inlining changes no arithmetic or branch, so the output is
  bit-identical.
- Why this is the remaining cost after #395/#426: an instrumented build of main (`d2e21438`)
  on the #285 matrix at n = 64 (`None`, `Par::Seq`) put about 29% of `lahqr` time in the
  `istart2` probe loop, about 39% in the strided row update, about 20% in the column update
  and about 12% in reflector generation. The probe loop runs `lahqr_shiftcolumn` +
  `make_householder_small` per candidate; `make_householder_small` was already inlined, while
  `lahqr_shiftcolumn` was an out-of-line call. Inlining it removed roughly a fifth of the
  whole `lahqr` time on x86 without touching the deflation criterion (unlike #390's optional
  scalar LAPACK test, which #395 deliberately did not adopt because it changes the selected
  window).
- Not changed: the multishift threshold, the reflector-based `istart2` criterion, the strided
  row update (its three entries per column are contiguous, but a whole column is strided;
  it is not the dominant cost after this change) and the AED `true ||` constant.

## Verification conclusions and constraints
- Bitwise: `lahqr390 dump` (FNV hash of `T`, `Q`, `wr`, `wi` over n = 2..80, 96, 100, 128,
  150, 200; four matrix kinds; four seeds; `Some(q)` and `None`; 2688 lines) is identical
  before (`d2e21438`) and after (`69e541a2`) this change. Archived as `dump.before.txt` and
  `dump.after.txt` beside this record; both are 2688 lines, `cmp` exits 0, and both have
  SHA-256 `74e457dde38a622974f33cde82e5d578d7727b4f7333f6170c4e37b24089e963` (see
  `dump-check.txt`). The after dump also matches `dump.main` in the #390 evidence archive.
- Reproduce the dumps: the probe source is
  `evidence/2026-12-19-lahqr-shiftcolumn-inline-285/lahqr390/` (its `colmat` path dependency
  is `../../../../../faer`, so it builds against whichever checkout contains that directory).
  In a checkout of `d2e21438` containing that probe directory:
  `cargo run --release --manifest-path docs/worklogs/evidence/2026-12-19-lahqr-shiftcolumn-inline-285/lahqr390/Cargo.toml -- dump > dump.before.txt`.
  Repeat in the checkout at `69e541a2`, writing `dump.after.txt`. The archived `resid.*.txt`
  files come from the same probe with `-- resid 16 32 64 128`; archive `dump-check.txt`
  records the `sha256sum dump.before.txt dump.after.txt` output and `cmp dump.before.txt
  dump.after.txt` result.
- Schur residual on the #285 probe (`lahqr390 resid 16 32 64 128`), before and after, both
  `||H - Q T Q^T||_max` = 7.550e-15 / 8.993e-15 / 2.132e-14 / 4.352e-14 at
  n = 16 / 32 / 64 / 128 (`resid.before.txt` and `resid.after.txt` are identical).
- Host: minisforum i9-13900HX, one pinned P-core (`taskset -c 0`), `powersave`, `no_turbo=1`,
  `OMP_NUM_THREADS=1`, system OpenBLAS 0.3.26 (Haswell, one thread), rustc/cargo 1.96.0,
  release build. Matrix is the exact xorshift64 seed from #285; `colmat` is
  `hessenberg_schur_real` after colmat's own Hessenberg reduction; `Some(q)` is compared with
  `dhseqr(S,V)` and `None` with `dhseqr(S,N)`; the extra `None_vs_E` row is against
  `dhseqr(E,N)`, which does not form `T`.
- Measured medians of 3 interleaved rounds, 31 batch samples of >= 2 ms each (aggregated
  summary outputs beside this record; individual batch samples are not kept):
  - `None` vs `dhseqr(S,N)`: n = 16 / 32 / 64 / 96 / 128: 1.18 -> 0.93, 1.16 -> 0.92,
    1.10 -> 0.92, 0.92 -> 0.90, 0.69 -> 0.68. Colmat now beats OpenBLAS `JOB='S'` in both
    profiles at n = 16..64.
  - `Some(q)` vs `dhseqr(S,V)`: n = 16 / 32 / 64: 1.03 -> 0.82, 1.01 -> 0.82, 0.86 -> 0.74.
  - `None` vs `dhseqr(E,N)`: n = 16 / 32 / 64: 1.27 -> 1.00, 1.25 -> 1.00, 1.22 -> 1.01.
  - n = 96 / 128 changes stay within run noise (ratios 0.81 -> 0.80 / 0.92 -> 0.90 and
  0.63 -> 0.63 / 0.69 -> 0.68). That path is not untouched: `lahqr_shiftcolumn` also serves
  `move_bulge` / `introduce_bulges` in `multishift_qr_sweep` and the AED `lahqr` call, so the
  inlined helper reaches them too; no regression was observed.
- Limits: one shared host, not a quiet-host certification or acceptance-grid campaign; 1T
  only; the 4T/8T blast-radius acceptance grid is left to the bench lead per this job's brief;
  no upstream faer revision was measured. Evidence:
  `evidence/2026-12-19-lahqr-shiftcolumn-inline-285/` (probe sources, aggregated before/after
  summaries, and the before/after bitwise dumps with their SHA-256 and `cmp` check).

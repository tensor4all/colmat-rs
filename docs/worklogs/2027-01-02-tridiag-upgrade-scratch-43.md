# Tridiagonal upgrade scratch reuse, capped partials, padded stride (`#43` P1)

## Decisions

- **Scope and source.** P1 of colmat-rs#43, from the quiet-host `keyaki` analysis in the
  issue (2027-01-02): `tridiag_in_place`'s final compact-factor upgrade allocated a fresh
  `n_chunks * n * n` partial buffer per block through `upgrade_householder_factor`
  (`stack: None`), and the deep branch's reduction walked those partials at an exact
  power-of-two byte stride. P2 (the cost-weighted triangle split) is a separate change and
  is not in this record.
- **Reuse the caller's scratch.** `tridiag_in_place` scopes `y`, `w` and `z` to the
  tridiagonal loop block and then calls `upgrade_householder_factor_with_scratch` with the
  same `stack`, so the upgrade allocates nothing per block. `tridiag_in_place_scratch` now
  returns `any_of(tail, upgrade)` where `upgrade` is sized for
  `recommended_block_size::<T>(dim, dim)` (what the dense callers give `householder`); a
  caller with a taller `householder` block falls back to the allocating upgrade path rather
  than overrunning the stack. `upgrade_householder_factor_scratch` is the same helper the
  bidiagonal SVD uses, so its size follows the padded stride below.
- **Cap the partial count.** In `upgrade_impl`'s deep branch the number of partials is
  `n_chunks = min(threads, max(ceil(rows / (2 * n)), 2))` for blocks of at least 64 columns,
  and `n_chunks = threads` below 64 columns; the section runs at that width. Each partial is
  `n * n` elements against a `rows * n` input panel, so the cap keeps the partial volume to
  about half the panel (at most the panel when the floor of two applies at `rows >= 2 * n`)
  instead of letting `p` partials swamp it. The floor of two preserves the width the gate's
  `threads > 1` decision already paid for; the parallelism gate is unchanged. The row
  partition and the `0..n_chunks` summation order are still fixed by the chosen width, so
  results remain bitwise repeatable at a fixed team width. The 64-column floor is
  size-dependent: block widths `n <= 48` (tridiag `dim = 129..1024` at default params, i.e.
  the deep cells `n = 256, 512, 1024`, and any QR/Hessenberg/bidiagonal-SVD upgrade call
  whose block is at most 48) keep the pre-cap width again, while `n = 64, 128, 256` (tridiag
  `dim >= 1025` and `c64 n = 4096` at block 128) are unchanged from `b9e01e0d`. Below 64
  columns each partial is at most 36 KiB (`c64 n = 48`), so the cap buys little there; at
  `f64 n = 1024` (block 48, 8T) it had cut the deep width on 12 of 19 blocks on the evo2
  table and cost 0.9 % locally at the final head (11.781 -> 11.671 ms). The cap's cost is
  gone and more cap tuning at `n = 1024` has almost nothing left to recover.
- **Pad the partial stride.** `upgrade_partial_stride::<T>(n)` rounds `n * n` elements up to
  an odd number of 64-byte cache lines (or the scalar alignment if larger), preserving
  alignment. For `n = 128`, f64 goes from 128 KiB to 128 KiB + 64 B and c64 from 256 KiB to
  256 KiB + 64 B. The odd line count keeps the chunks spread over L1/L2 sets instead of
  aliasing one set at the old power-of-two stride. A fixed one-line-plus-rounding pad was
  chosen over a single odd element (which misaligns the partial starts) and over a
  conditional pad only for power-of-two blocks (a uniform rule is simpler and harmless on
  the others). `upgrade_householder_factor_scratch` reserves the padded stride per thread,
  and `reduce_strict_upper_tree` takes the stride as an argument so its in-place rounds
  skip the padding.
- **Rejected:** keeping `n_chunks = threads` and reducing the partials in waves to keep the
  old row partition bit for bit. It would preserve pre-change rounding exactly, but adds
  `ceil(threads / cap)` serialized section pairs and still leaves the row split at width
  `cap`; the approved P1 is the direct cap, and the eigenvalue results stay algebraically
  the same (see below).

## Verification conclusions and constraints

- Final-head checks on `evo-w8` (12-core shared slot, `rustc 1.96.0`, `OMP_NUM_THREADS=4`,
  `CARGO_BUILD_JOBS=4`, default test profile):
  - `cargo test -p colmat --lib 'householder::gate_tests'`: 16 passed, 0 failed.
  - `cargo test -p colmat --lib 'linalg::evd'`: 235 passed, 0 failed, 64 ignored.
  - `cargo test -p colmat --lib 'linalg::svd'`: 207 passed, 0 failed, 33 ignored.
  - `cargo test -p colmat --lib 'linalg::qr'`: 66 passed, 0 failed, 8 ignored.
  - `cargo test -p colmat --test no_step_alloc`: 1 passed, 0 failed, including the new
    `tridiag_in_place` zero-allocation check (fails on `main` where the upgrade allocates).
  - `cargo test -p colmat --test public_householder_upgrade`: 7 passed, 0 failed.
  - `cargo test -p colmat --doc`: 129 passed, 0 failed.
  - `cargo clippy -p colmat --all-targets -- -D warnings`: clean.
  - `cargo fmt --check` reports pre-existing workspace differences on `main` (stable rustfmt
    ignores the repository's unstable `rustfmt.toml` options); no formatting change is
    included here.
- Earlier head (before the storage rewrite) also ran release `linalg::evd` (235 passed,
  64 ignored) and `lapack_self_adjoint_evd_parallel -- --ignored` (4 dtypes, CHKST residual
  bound 60); those were not rerun after the storage-only change.
- The upgrade is algebraically the same, but the cap changes the row partition when it binds
  (for example `c64 n = 4096`: the scratch reserves 60 partials at 60T but the call uses at
  most 16, the first block taking 16), so the last bits of the factor can differ from
  pre-change `main`; the residuals and the pinned-width bitwise repeatability tests pass.
  The change also reaches the other `upgrade_householder_factor` callers (QR, Hessenberg,
  bidiagonal SVD) through the shared deep branch and scratch query.
- Review round: the deep branch's partials now live in `MaybeUninit<T>` storage. Each
  chunk's `n * n` prefix is initialized with `T::zero()` and is the only region ever exposed
  as a typed slice (the matmul destination, the reduction sources and the tree reduction);
  the stride padding stays `MaybeUninit` and is never referenced as `T`. The owner (`heap` or
  the stack buffer) is borrowed by `InitializedPartials` for the whole use, so the borrow
  checker keeps it alive across the parallel sections, and its `Drop` drops the initialized
  elements for scalars with drop glue. The `no_step_alloc` tridiag check uses `c64` at
  `n = 256` so it reaches the deep branch on AVX2 hosts too; the cap comment and the stride
  rustdoc were corrected. The "Count before you time" table was checked by replaying the
  tridiag block loop's two-stage width gate (`par_width_upto_region` including the sub-team
  retry and region width cap, with the host's `gemm_mac` rate and threadteam dispatch row)
  on `evo-w7` for both host classes (`x86_64-avx512` at 4/8/16T and `x86_64-avx2` at
  8/32/60T); the counts match the table in the PR body.
- **Cap size threshold and the evo2 `f64 n = 1024 8T` cell.** Local paired release probe
  on `evo` (`shinaoka-EVO-X1Pro`, AMD Ryzen AI 9 HX 470, `nproc` 8, CPUs 4-11, `performance`
  governor, boost enabled, default features; `tridiag_in_place` with
  `recommended_block_size`, warmup 2 and 9 launches per process, median of the per-process
  medians, quiet window load average ~6.5):

  | cell (8T unless noted) | main ms | b9e01e0d ms | head (cap >= 64) ms |
  | --- | ---: | ---: | ---: |
  | f64 n=1024 | 11.335 | 11.781 | 11.671 |
  | f64 n=1024 1T | 53.295 | 53.100 | 52.699 |
  | f64 n=512 | 2.651 | 2.609 | 2.622 |
  | f64 n=256 | 0.795 | 0.788 | 0.784 |
  | c64 n=1024 | 28.313 | 28.347 | 28.330 |
  | c64 n=512 | 4.915 | 4.981 | 4.959 |
  | c64 n=256 | 1.183 | 1.209 | 1.193 |

  The regression reproduces locally (`b9e01e0d` +3.9 % on `f64 n = 1024 8T`), and the final
  head recovers 0.9 % (11.781 -> 11.671 ms), so the cap's cost is gone and more cap tuning at
  `n = 1024` has almost nothing left to recover. The reviewer's upgrade-only timing (final
  upgrade alone, f64 n=1024, 8T, public heap path) is 0.368 ms main, 0.392 ms at b9e01e0d
  and 0.371 ms at 61ccf026; that path already includes the padded stride and zero-fill and
  matches main. Stack reuse inside `tridiag_in_place` was not timed separately. The remaining
  +3 % vs main at f64 n=1024 8T on evo: cause not yet isolated; evo2 rows at the final head
  pending; suggested arm: main with scratch buffer enlarged from 81,920 to >= 147,968 bytes.
  The other affected cells (`f64`/`c64` `n = 256, 512`, `c64 n = 1024`) are within noise of
  `main`/`b9e01e0d`. The `keyaki c64 n = 4096 60T` path uses block `n = 128`, whose cap and
  padded stride are unchanged, so its `-13 %` result is unaffected by the size threshold.
- **b9e01e0d acceptance rows (owner's 2027-01-02 16:15 JST message, raw rows).** At
  `b9e01e0d`, `keyaki c64 n = 4096` at 60T went from 1778 to 1542 ms (-13 %), and no cell
  of the 126 is more than 3 % slower. The `evo2` repeat at `b9e01e0d` found three of the
  four doubtful cells fine; `f64 n = 1024` at 8T went from 12.44 to 12.96 ms (+4.2 %, all
  7 launches).
- **Pending at the final head:** only the before/after `keyaki` (8/32/60T) and `evo2`
  (1/4/8/16T) rows over `n = 64..4096` f64/c64 at `d948f383` (code identical to
  `61ccf026`) remain pending from the bench lead and the primerose worker. Upstream `faer`
  is not measured. The local probe was run in a shared slot with intermittent other-worker
  load; later windows were too noisy to resolve a 3 % delta, so the table is the quiet
  window above and indicative only.

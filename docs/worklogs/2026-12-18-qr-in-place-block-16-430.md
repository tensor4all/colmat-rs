# Tall `qr_in_place` default block width 16 (colmat-rs#430)

## Decisions

- Stage 1 on evo compared tlinalg's `compact_factor` with colmat `qr_in_place` on the 36-cell
  grid and found that of the three probes only a fixed block width of 16 narrowed the gap
  broadly. `recursion_leaf_size = block_size` won the worst cell but regressed other shapes and
  disabled the lookahead; disabling the lookahead alone changed nothing. This change carries only
  the width.
- The caller owns the width of `H`, so `qr_in_place` cannot choose a default internally. The
  change is in `recommended_block_size_with_degree`, the participant-aware helper the diagnostic
  harness uses to size that block, and it applies to tall matrices of at most 256 columns with
  aspect at least two (the grid and `Qr::new`'s small-tall envelope). The shape-alone
  `recommended_block_size` is unchanged, so the LQ, SVD, polar and other kernels that borrow it
  keep their previous width; the square 129..640 participant rule also stays.
- The caller still supplies `H`; no internal re-width and no public signature change.

## Verification conclusions and constraints

- The 36-cell grid was re-run on the minisforum worker (i9-13900HX, 1T CPU 4 / 8T CPUs 4-11,
  observer on CPUs 0-3) with the stage-1 harness (`diag/qr146`, `2fdfe71`), one warm-up and nine
  samples per arm. The table is in the PR body; it is non-certified and the host's boost state is
  recorded there.
- The gap is not closed on this host: `compact_factor` is faster in 25 of 36 cells and 19 cells
  are below the issue's 0.952 ratio, with the minimum 0.635 (`c64`, 8T, n = 64, m/n = 2).
  Against `main`, block 16 helps most 8T cells at n >= 128 (0.75-0.95 of the previous
  `qr_in_place` time) but regresses `c64` 8T n = 64, m/n = 2 and the 1T f64 n = 256 cells.
- Not measured: upstream faer (Codeberg), any other host, the certified acceptance campaign, or
  the large-shape and square shapes whose width this change leaves alone.
- Gate: the focused test `qr_in_place_tall_default_is_16_up_to_256_columns`, `cargo test
  --profile ci -p colmat --lib` (1142 passed, 207 ignored), `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo doc --workspace --no-deps` (four pre-existing unresolved
  intra-doc links). `cargo fmt --all -- --check` still reports the pre-existing formatting diffs
  outside the touched file; the touched file is `rustfmt --check` clean.

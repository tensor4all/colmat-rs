# Tall `qr_in_place` default block width 16 (colmat-rs#430)

## Decisions

- Stage 1 on evo compared tlinalg's `compact_factor` with colmat `qr_in_place` on the 36-cell
  grid and found that of the three probes only a fixed block width of 16 narrowed the gap
  broadly. `recursion_leaf_size = block_size` won the worst cell but regressed other shapes and
  disabled the lookahead; disabling the lookahead alone changed nothing. This change carries only
  the width.
- The caller owns the width of `H`, so `qr_in_place` does not choose it internally. The change is
  in `recommended_block_size`, the shape rule a `qr_in_place` caller uses for that block: a tall
  matrix of 64..=256 columns with aspect at least two gets 16 columns. This is the shape-alone
  rule, so the LQ, SVD, polar and other kernels that borrow it for tall shapes in this envelope
  also move to 16; their timings were not measured. Outside the gate the shape-alone rule and
  every other kernel are unchanged, and the square 129..640 participant rule stays.
- The gate reaches the new width only from 64 columns because that is the measured grid: below
  it, 16 would widen shapes (for example 64x16 from 4) that the issue did not measure.
- The caller still supplies `H`; no internal re-width and no public signature change.

## Verification conclusions and constraints

- 記録済み・未再測: the 36-cell grid was recorded on the minisforum worker (i9-13900HX,
  1T CPU 4 / 8T CPUs 4-11, observer on CPUs 0-3) with the stage-1 harness (`diag/qr146`,
  `2fdfe71`), one warm-up and nine samples per arm, median of three process runs. It was not
  run as a Slurm job (no job id or log path), and the numbers were not re-measured at the
  current head; the table is in the PR body, is non-certified, and the host's boost state is
  recorded there.
- The gap is not closed on this host: `compact_factor` is faster in 25 of 36 cells and 19 cells
  are below the issue's 0.952 ratio, with the minimum 0.635 (`c64`, 8T, n = 64, m/n = 2).
  Against `main`, block 16 helps most 8T cells at n >= 128 (0.77-0.95 of the previous
  `qr_in_place` time) but regresses the small 8T cells (`c64` n = 64, m/n = 2 at 1.156 and
  `f64` n = 64, m/n = 4 at 1.137) and the 1T f64 n = 256 column (1.061-1.081).
- Not measured: upstream faer (Codeberg), any other host, the certified acceptance campaign, the
  large and square shapes outside the gate, and the LQ/SVD/polar/other tall-shape callers that
  share the shape rule.
- Gate: at `17641b96` (the last source change; later commits only extend `#[cfg(test)]` tests)
  `cargo test --profile ci -p colmat --lib` (1142 passed, 207 ignored), `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo doc --workspace --no-deps` (four pre-existing unresolved
  intra-doc links). The focused `cargo test --profile ci -p colmat --lib qr_in_place_tall`
  (two tests, including the phase-normalized old-width comparison and the `f64` case) is
  re-run at the branch head. `cargo fmt --all -- --check` still reports the
  pre-existing formatting diffs outside the touched file; the touched file is `rustfmt --check`
  clean.

# Small-n triangular solve and full-pivot LU, the fused SVD product's recompute (#315, #316, #259, #239)

## Decisions

- **Triangular solve (#315): a lean sequential recursion, not a cheaper subnormal scan.**
  The issue's re-measurement named the per-leaf subnormal-pivot scan in the 4x4 base case. With
  the scan removed the 1T `k = 1` times did not move (`n = 32..256`, both orders), so it stays.
  A profile at `n = 64`, C order, against upstream `faer 0.24.4` showed the same matvec kernel
  (the `dot` module is byte-identical) and a heavier recursion frame: the parallel column split
  and its closures sit in every node's frame although a sequential node with at most 64 right
  hand sides can never take them. Such a node now recurses through `*_seq`, upstream's shape with
  the same split points, base case and product order (bitwise the same result). The unit-lower
  twin is entered only when no descendant would be staged (the staging test depends on the column
  stride and count, which children keep, and on the rows, which shrink). A first version that
  entered it below the staging check of the node itself broke
  `staged_solve_is_bitwise_the_in_place_one` at `n = 200`, whose 100-row children are staged.
  The matvecs no longer read the rate table on one thread. Multi-threaded small calls reach the
  same path through `narrow_par`, which already downgrades them to `Par::Seq`.
- **Full-pivot LU (#316): one tie-break per step.** The fork's fix for tied pivots (#342) merges
  the three interleaved accumulators of the column kernel with an index comparison, twice per
  column. Reverting that merge alone (as a probe, not kept) took `f32` F `n = 32` from 1.31x
  upstream's time to 1.06x, so on short columns it was most of the gap. A single accumulator per
  column removes the merge too, but its compare-select chain made `f64` `n = 96..128` 1.2-1.5x
  slower (dropped). Kept: each accumulator holds a running best across the columns with a strict
  comparison, so within a lane it keeps the smallest (column, row) of equal scores, and one
  reduction per step picks the smallest over all lanes. Same pivots as the scalar search; the
  full-pivot golden digests recorded on `1d36fbb` still match.
- **Full-pivot LU: eager row swaps up to 64, the dual at 128.** #234's deferred swap costs a fixed
  1.05-1.16x at `n = 32` and 1.04x at 64 on Zen 5 by its own record. On this host eager and
  deferred were within noise, so eager swaps are limited to the sizes #234 measured. A square
  row-major `128 x 128` went through the column-major copy (1.11-1.19x upstream here, 1.32x for
  `f32` on the Zen 5 page). Through the transpose dual it was 0.92-0.97x, so the square exclusion
  now includes 128.
- **SVD values only (#259): recompute the fused product only near underflow.** The review fix of
  the fused panel pass recomputed the trailing matvec whenever the reflector's scale amplified.
  That is any reflected row of norm below one: counted at 90% of the steps of the issue's
  `n = 1024` reproducer, so the fused pass ran its second pass after all (the fix itself was not
  timed). An underflowed term carries at most `min_positive * eps` absolute error. After the
  amplification by `|s|`, the error stays below `eps * max|x|` unless
  `max|x| < |s| * ncols * min_positive` (taken with headroom 4). Only then, or on a non-finite
  entry, is the product recomputed. The extreme-scale regressions of that review still take the
  recompute and still pass.
- **#239 (partial-pivot LU 8T boundaries): no targeted change.** The only change that reaches it is
  the triangular solve's lean recursion, through the `U` block solves and the narrow panels. On
  this host 1T `n = 256` moved 233 -> 229 us. The 8T cells moved within the ±10% noise of a
  shared host, which is no evidence either way. The leads in
  `2026-11-19-lu-lookahead-panel.md` (the sequential panel, the leader idling at the root) were
  not tried.

## Verification conclusions and constraints

- Correctness: the triangular solves are bitwise unchanged by construction. A new test,
  `sequential_recursion_solves_integer_systems_exactly`, solves integer systems exactly
  (`n` up to 200, `k` in 1, 2, 64, 65, all four triangles). The full-pivot pivots are
  unchanged: the golden digests match and the tie tests pass.
  `fused_product_recomputes_only_near_underflow` pins the recompute decision on both sides.
- `lu_rank_truncation::no_option_is_the_previous_factorization` fails on this host on `main`
  too, at its partial-pivoting digest. The digests are the same with and without this change;
  the golden was recorded on NEON, and this host's kernels differ.
- Measurements are local diagnostics on a loaded Apple M-series host (aarch64, NEON). They are
  1T unless stated, compare against upstream `faer 0.24.4` in the same process, and take the min
  of 15 batches. They show the direction only. The issues' cells are x86 (Zen 5 `evo2-zen5-16c`,
  Raptor Lake, and Skylake for #259); none was measured here, and #239's MKL cells were not
  measured at all.

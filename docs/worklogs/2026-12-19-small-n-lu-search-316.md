# Small-n full-pivot LU search, and re-checks of the small triangular solve and LU boundary cells (#316, #315, #239)

- Date: 2026-12-19
- Issues: `tensor4all/colmat-rs#316`, `#315`, `#239`
- Files: `faer/src/linalg/lu/full_pivoting/factor.rs`, `faer/src/utils/cost.rs`
- Host for every number below: `evo-w5`, AMD Ryzen AI 9 HX 470 (12 CPUs, 2 L3 domains), Ubuntu 24.04, `performance` governor with boost enabled (not writable here), shared host, `rustc 1.96.0`, release probe with 15 interleaved rounds and medians. 1T pinned to CPU 0, 4T to CPUs 0-3, 8T to CPUs 4-11. Baseline arm: local tag `faer-v0.24.4` (`0539947f`); before arm: `origin/main` `0e353db8`; after arm: this change. Inputs: the same column-major dense matrix in every arm, copy inside the timed loop for both arms.

## #316 full-pivot LU for square n <= 96

The fork's fused update + pivot search kept three column-kernel accumulators and returned all three
per column, maintaining three running `(column, row)` bests and reducing them once per step. The
tie break was exact, but the three states and the extra reduction cost more than the strict
two-accumulator merge. For the small square path (`m == n <= 96`) the fused kernel now uses two
accumulators merged with the existing tie-aware `best_score` once per column, and a small-path
`reduce_2d_small` scans lanes without `Option`, still choosing the smallest `(column, row)` on a
tie. The original three-accumulator kernel and `reduce_2d`/`reduce_2d_acc` remain for every other
shape and are also forced for square n <= 96 by the existing `bench-internals` feature for A/B
measurement. `EAGER_SWAP_MAX` moves from 64 to 96 for square matrices only (non-square keeps 64; the
deferred scheme's per-column prologue had left n = 96 ~8 % behind upstream at 1T). The full-pivot
step caches the token's derived floor once per call (`cost::derived_floor_units`) instead of asking
for its dispatch table by value on every step; the floor has 1 ns headroom and is a subset of the old
decision (`derived_floor_units_is_below_every_paying_region`). The small-path no-swap/no-scale fused
loop is separate from the deferred-swap loop so the eager path does not evaluate the per-column
swap/scale branches. Pivots, factors and the transposition count are unchanged; the tie and
golden-digest tests pass.

Paired 1T, `lu_in_place` f64 column-major, `us` per call (colmat / faer 0.24.4). `main` and the
final branch were separate runs; the `bench-internals` old-kernel column is the same branch with
the original kernel forced, for the direct A/B ratio:

| n | main | old kernel (`bench-internals`) | this change | main / faer | old / faer | this / faer | old / this |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4.5785 | 4.5265 | 4.0534 | 1.251 | 1.229 | 1.101 | 1.117 |
| 64 | 19.9265 | 19.9183 | 18.4098 | 1.171 | 1.161 | 1.070 | 1.082 |
| 96 | 53.9601 | 53.7984 | 51.2965 | 1.091 | 1.091 | 1.040 | 1.049 |
| 128 | 107.9625 | 108.4767 | 109.6900 | 1.005 | 1.005 | 1.021 | 0.989 |
| 256 | 602.5641 | 602.9092 | 609.7259 | 0.788 | 0.786 | 0.805 | 0.989 |

n = 128 and 256 take the unchanged old path, so their difference is run noise. 4T (CPUs 0-3) main
-> this change: n = 32 4.70 -> 3.84, 64 20.22 -> 18.37, 96 61.28 -> 60.15, 128 105.93 -> 104.32,
256 281.32 -> 280.12 us. 8T (CPUs 4-11, lower-clock domain): n = 32 7.32 -> 6.15, 64 30.88 ->
28.55, 96 93.68 -> 93.61, 128 161.30 -> 164.56, 256 430.94 -> 429.81 us (n = 128/256 unchanged
old path). No change outside square n <= 96 apart from the cached floor, whose decision is the old
one.

Rejected: a branch in `best_score` that checks for equal lanes with `first_true_mask` before the
index tie comparison was slower (n = 32 4.47 us, n = 64 19.81 us) because `first_true_mask` is a
scalar lane scan on this vector width. A three-accumulator arrays variant with a scalar final merge
was also slower than the two-accumulator merge.

## #315 small-n triangular solve

Re-checked on this host against `faer-v0.24.4`: 1T `solve_upper_triangular_in_place`, k = 1, f64,
colmat/faer before and after (no source change here) is 1.071 / 1.053 / 1.014 / 1.045 at n = 32 / 64 /
96 / 128; 4T main -> branch n = 32 0.2923 -> 0.3016 us, 8T 0.4663 -> 0.4551 us (noise; both arms
run the same narrowed sequential recursion introduced on main by #367/#404/#059d7fa9/#423). The
multi-threaded per-call constant the issue reported is not present on this head.

A probe that replaced the four-pivot subnormal leaf scan with a bit-level native scalar check was
reverted: it measured 0.2911 us at n = 32 (1T) against 0.2817 us on main, a 2-4 % regression over
n = 32..128, while removing the scan entirely only reached 0.2748 us and would lose the subnormal
pivot contract. No triangular-solve source change is kept.

## #239 partial-pivot LU boundary cells

No code change: the issue's cells are already covered by the look-ahead panel on this head.
The measurements below compare against OpenBLAS 0.3.x only. #239 remains open because the
reported MKL gap was not remeasured; MKL is not installed on this host.
4T (CPUs 0-3), main -> branch: n = 256 119.88 -> 119.01, 257 118.13 -> 117.58, 511 579.02 -> 580.25,
513 570.17 -> 570.20, 1024 3434.31 -> 3424.10 us; OpenBLAS at the same cells: 205.53, 206.82,
1040.81, 1042.14, 5417.02 us. 8T (CPUs 4-11), main -> branch: n = 256 166.98 -> 166.15, 257
165.29 -> 164.42, 511 657.46 -> 662.50, 513 638.66 -> 640.80, 1024 3570.69 -> 3559.14 us; OpenBLAS:
280.50, 277.28, 1011.14, 987.86, 4556.71 us. `TRAILING_UPDATE_SECTIONS = 1` was tried as a cost
constant and moved the boundary cells by 0-1.5 % in both directions (inside noise), so the constant
is left at 2.

## Verification and limits

- `cargo test --profile ci -p colmat --lib linalg::lu::full_pivoting::` and the new unit tests pass;
  `full_piv_lu_row_major_no_copy` passes.
- The measurements are local diagnostics on one shared host with boost on; they are not a campaign
  acceptance run. MKL was unavailable, so #239's exact vendor arm was not measured here.

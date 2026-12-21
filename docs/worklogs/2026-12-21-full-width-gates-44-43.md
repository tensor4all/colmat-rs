# Full-width cost gates and parallel partial reductions (`#44`, `#43`)

## Decisions

- **GEMM kernel sections follow the depth blocks.** `utils::team::kernel::kernel_width` takes the
  product depth and charges `2 * ceil(depth / 512)` sections, the two fork sections (packing and job
  queue) of each `DEPTH_BLOCK` of `t4a-private-gemm-x86`, instead of a flat two. The x86 triangular
  product's non-team route now asks the same two-section gate as `matmul_imp`; its `Par::Team`
  route already used `kernel_width`. The `K == 1` rank update was already on `cost::par_width` on
  main (`#417`).
- **`matvec_colmajor` splits rows when the destination can fill the width.** Each participant owns
  its output rows and walks the `K` columns in order, with no partial buffer and no reduction. The
  column split remains only when `rows < width`, capped at `min(width, K)` so `K == 1` never
  selects it, and its `width * rows` reduction is charged to the width estimate.
- **Tridiagonal reduction and the compact-WY upgrade reduce in parallel.** Tridiagonalization
  reduces the per-column `z` partials over row slices; the compact-WY deep branch reduces its
  `n x n` per-chunk partials over strict-upper columns. Each entry adds the partials in the same
  order as the sequential loop, so the result is bitwise the same at a fixed width. Both gates now
  count two sections (the split product and its reduction).
- **Sparse-sparse product workspace** was already sized to the dispatched width with per-worker
  zeroing on main (`#367`); this change keeps it and relies on its existing focused test.

## Verification conclusions and constraints

- Focused tests cover: a small lower-triangular product on a team opening no section; a large
  `K == 1` column-major matvec matching `Par::Seq` and allocating nothing on a fresh thread;
  the parallel tridiagonal reduction matching `Par::Seq`; the `kernel_width` section count for a
  depth crossing one 512 block; the compact-WY upgrade and the sparse workspace tests.
- `cargo test -p colmat --lib` for the touched modules (`utils::team::tests`, `linalg::matmul`,
  `linalg::evd::tridiag`, `linalg::householder`) and the `team_of_one` integration test pass
  locally; `--no-default-features` compiles.
- The section bound follows the depth blocks of the locked x86 kernel (`2 * ceil(k / 512)`).
  Its spatial leaf blocks at very large shapes (beyond the per-depth-block L3 chunk) can open
  additional fork sections; that residual is not counted here and does not change the paying
  decision for those shapes, whose serial work is far above the gate floor.
- No timing measurement was taken here: the quiet-host acceptance cells (`#44`: `llt`/`ldlt`
  f64/c64 n = 128/256/512 and triangular product n = k = 64/128 at 1/8/16/32/64T; `#43`: `eigh` /
  `tridiag_in_place` n = 512..4096 and `matvec_colmajor` n x n / 100000 x 256 at 1/8/16/32/64T,
  sparse times sparse n = 1e4/1e5/1e6) remain for the bench lead. Upstream `faer` was not measured.

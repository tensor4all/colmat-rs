# Full-width cost gates and parallel partial reductions (`#44`, `#43`)

## Decisions

- **GEMM kernel sections follow the route.** `kernel_width` takes the section count. The kernel's
  job grid (`grid_sections`) forks once per `DEPTH_BLOCK` for the job queue, and once more to pack
  the right-hand side only when the kernel's `tall` predicate (`m >= 3n/2` and `m` at least the L3
  row block for that block's depth) holds. The equal-area lower-triangular route opens one flat
  section at any depth. The x86 triangular product's non-team route asks a two-section gate. The `K == 1`
  rank update was already on `cost::par_width` on main (`#417`). The counts come from reading
  `t4a-private-gemm-x86` 0.1.33; on x86_64 a test counts the running kernel's forks on both sides
  of the threshold and compares (the fork counts are checked, no timing).
- **`matvec_colmajor` splits rows when the destination can fill the width.** Each participant owns
  its output rows and walks the `K` columns in order, with no partial buffer and no reduction. The
  column split remains only when `rows < width`, capped at `min(width, K)` so `K == 1` never
  selects it, and its `width * rows` reduction is subtracted from the work
  the gate sees. When the column split does not pay, a row split capped at `rows` is asked for
  the whole `rows * K` work before the product stays on the caller.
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
  the parallel tridiagonal reduction matching `Par::Seq`; the section count with and without rhs
  packing and a deep, small lower-triangular product dispatching (x86_64); the compact-WY upgrade and the sparse workspace tests.
- `cargo test -p colmat --lib` for the touched modules (`utils::team::tests`, `linalg::matmul`,
  `linalg::evd::tridiag`, `linalg::householder`) and the `team_of_one` integration test pass
  locally; `--no-default-features` compiles.
- The section count does not include the extra forks of the kernel's spatial leaf blocks at very
  large shapes. L3 is read from the kernel's own `bench_internals::cache_elems` (feature
  `bench-internals` of the kernel crate). `gemm-common` was tried first and detects another size on
  multi-domain hosts, where the gate and the kernel then disagreed about `tall`.
- No timing measurement was taken here: the quiet-host acceptance cells (`#44`: `llt`/`ldlt`
  f64/c64 n = 128/256/512 and triangular product n = k = 64/128 at 1/8/16/32/64T; `#43`: `eigh` /
  `tridiag_in_place` n = 512..4096 and `matvec_colmajor` n x n / 100000 x 256 at 1/8/16/32/64T,
  sparse times sparse n = 1e4/1e5/1e6) remain for the bench lead. Upstream `faer` was not measured.

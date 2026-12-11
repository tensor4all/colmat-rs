# colmat-rs evidence: one-column `matmul_uninit_imp` and the upper vector state (tensor4all/tenferro-rs#3042)

Host: AMD Ryzen AI 9 HX 470 (Zen 5, 12 threads, AVX-512), `shinaoka-EVO-X1Pro`, Ubuntu 24.04,
kernel 7.0.0-44. Governor `performance`, driver `amd-pstate-epp`, hardware limits 622 MHz-3.35 GHz.
Boost (`/sys/devices/system/cpu/cpufreq/boost`) is **1 and not writable by uid 1000** (no sudo), so
the runs below are with boost active; this is a spot check on the worker's own host, not a quiet
measurement host. `taskset -c 4` (1T), `-c 0-3` (4T), `-c 0-7` (8T). Load average 2.7-3.5 before
the runs.

Before: detached worktree at `origin/main` (`5434ef1e`), `t4a-private-gemm-x86 0.1.30`, old routing
(column-major `n == 1` on the packed product). After: this branch, `0.1.31`, `m == 1 || n == 1` on
the matvec path. Same `colmat` source otherwise. Driver: `driver.rs` in this directory, one binary
per side, `--release`, 21 timed calls after one warm-up, team entered once outside the timed region.

Shape `[47, 8] x [8, 1]`, `f64`, `alpha = 1`, `Conj::No`, `Accum::Replace` semantics through
`matmul_with_conj_uninit`. `SSE loop after op` is a 10 000-element SSE2 loop run immediately after
the product, inside the same team scope; `XSTATE_BV upper` is CPUID leaf 1 `XGETBV(1)` masked to
`YMM_HI128 | ZMM_HI256`.

| threads | `O y` before: XSTATE upper | before: SSE loop, ms | after: XSTATE upper | after: SSE loop, ms | after + `vzeroupper`: ms |
|---:|---:|---:|---:|---:|---:|
| 1 | `0x44` | 5.51 | `0x00` | 1.81 | 1.81 |
| 4 | `0x44` | 6.50 | `0x00` | 1.15 | 1.15 |
| 8 | `0x44` | 6.49 | `0x00` | 1.15 | 1.15 |

`O^T x` (row-major lhs) and `x^T O` (`m == 1`) were `0x00` and at the clean-loop time on both sides,
so the dirty state came only from column-major `O y`; the 0.1.31 pin and the routing change together
remove it. The product itself is 0.10-0.20 us at this shape on both sides.

## Raw output

Before (`0.1.30`, old routing):

```
width 1 avx512f true | host
O y  (column-major n==1)       product     0.20 us | XSTATE_BV upper 0x44 | SSE loop after op   5.51 ms | after op + vzeroupper   1.81 ms
O^T x (row-major-lhs n==1)     product     0.13 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
x^T O (m==1)                   product     0.15 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
width 4 avx512f true | host
O y  (column-major n==1)       product     0.17 us | XSTATE_BV upper 0x44 | SSE loop after op   6.50 ms | after op + vzeroupper   1.15 ms
O^T x (row-major-lhs n==1)     product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
x^T O (m==1)                   product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
width 8 avx512f true | host
O y  (column-major n==1)       product     0.17 us | XSTATE_BV upper 0x44 | SSE loop after op   6.49 ms | after op + vzeroupper   1.16 ms
O^T x (row-major-lhs n==1)     product     0.10 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
x^T O (m==1)                   product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.16 ms
```

After (this branch):

```
width 1 avx512f true | host
O y  (column-major n==1)       product     0.17 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
O^T x (row-major-lhs n==1)     product     0.13 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
x^T O (m==1)                   product     0.15 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
width 4 avx512f true | host
O y  (column-major n==1)       product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
O^T x (row-major-lhs n==1)     product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
x^T O (m==1)                   product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
width 8 avx512f true | host
O y  (column-major n==1)       product     0.13 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
O^T x (row-major-lhs n==1)     product     0.10 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
x^T O (m==1)                   product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
```

## Limits

- This is a spot check on one shared Zen 5 host, with boost active and not controllable; the absolute
  loop times are not portable. Two earlier runs of the same probe with the team entered per call (so
  the team spun down between cases) read 3.58-3.68 ms for the dirty `O y` and 1.15 ms clean at 4T/8T;
  the table above keeps the team up, which is the tenferro `dot_general` situation, and is the number
  to use.
- The product cost of the routing change was not the subject of this spot check. A separate
  1T/4T scan at `(388, 300)`, `(1000, 2000)`, `(3000, 300)`, `(3000, 6000)` found `O y` within
  run-to-run noise at 4T and 0-13 % slower at 1T on the smaller shapes, while the 1T 3000x6000 cell
  was dominated by memory traffic and run-to-run spread. The case for the routing change is the
  clean state at the Rust/assembly boundary and bit-identity with `x^T O`; the 0.1.31 pin is what
  clears the state for the shapes that still take the packed product.
- tenferro-rs, its pin, and arm64 were not touched or measured.

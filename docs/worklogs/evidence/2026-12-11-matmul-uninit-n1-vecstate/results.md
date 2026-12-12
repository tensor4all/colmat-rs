# colmat-rs evidence: `t4a-private-gemm-x86 0.1.31` and the upper vector state (tensor4all/tenferro-rs#3042)

Host: AMD Ryzen AI 9 HX 470 (Zen 5, 12 threads, AVX-512), `shinaoka-EVO-X1Pro`, Ubuntu 24.04,
kernel `7.0.0-44-generic`. Governor `performance`, driver `amd-pstate-epp`, hardware limits
622 MHz–5.30 GHz on `cpu0–3` (Zen 5) and 622 MHz–3.35 GHz on `cpu4–11` (Zen 5c). Boost
(`/sys/devices/system/cpu/cpufreq/boost`) is **1 and not writable by uid 1000** (no sudo), so the
runs below are with boost active; this is a spot check on the worker's own host, not a quiet
measurement host. `taskset -c 4` (1T), `-c 0-3` (4T), `-c 0-7` (8T). Load average 1.47 before the
runs.

Before: detached worktree at `origin/main` (`5434ef1e`), `t4a-private-gemm-x86 0.1.30` (from
`Cargo.lock`). After: this branch, `t4a-private-gemm-x86 0.1.31` (caret `"0.1.31"` in
`faer/Cargo.toml`, locked to `0.1.31` in `Cargo.lock`). Routing in `matmul_uninit_imp` is
**identical on both sides** (`m == 1 || rowmajor_matvec`; column-major `n == 1` stays on
`t4a-private-gemm-x86` per `tensor4all/faer#200`), isolating the `0.1.31` bump. Driver: `driver.rs`
in this directory, one binary per side, `--release`, 21 timed calls after one warm-up, pre-allocated
output buffers, team entered once outside the timed region.

Shapes (`f64`, `alpha = 1`, `Conj::No`, overwrite-only through `matmul_with_conj_uninit`):
- `O y` (`[47, 8] x [8, 1]`, column-major `n == 1`, whose transpose is `y^T O^T`; takes
  `t4a-private-gemm-x86`, below `gemm_team`'s parallel floor on 4T/8T).
- `O^T x` (`[8, 47] x [47, 1]`, row-major-lhs `n == 1`; takes `matvec_rowmajor`, already clean and
  bit-identical to `x^T O` since `colmat-rs#388`).
- `x^T O` (`[1, 47] x [47, 8]`, `m == 1`; takes `matvec_rowmajor`).
- `A B` (`[64, 64] x [64, 64]`, packed 2D `n >= 2`; takes `t4a-private-gemm-x86` sequentially at 1T
  and via `gemm_team` at 4T/8T).

`SSE loop after op` is a 10 000-element SSE2 loop run immediately after the product, inside the same
team scope; `XSTATE_BV upper` is `XGETBV(1)` masked to `YMM_HI128 | ZMM_HI256` (`0x44`).

| threads | shape | before: XSTATE upper | before: SSE loop, ms | after: XSTATE upper | after: SSE loop, ms | after + `vzeroupper`: ms |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `O y` (`47x8x1`, packed `n==1`) | `0x44` | 10.78 | `0x00` | 1.81 | 1.81 |
| 1 | `A B` (`64x64x64`, packed `n>=2`) | `0x44` | 5.51 | `0x00` | 1.81 | 1.81 |
| 4 | `O y` (`47x8x1`, packed `n==1`) | `0x44` | 6.57 | `0x00` | 1.26 | 1.22 |
| 4 | `A B` (`64x64x64`, packed `n>=2`) | `0x00` | 1.15 | `0x00` | 1.19 | 1.20 |
| 8 | `O y` (`47x8x1`, packed `n==1`) | `0x44` | 3.51 | `0x00` | 1.17 | 1.17 |
| 8 | `A B` (`64x64x64`, packed `n>=2`) | `0x00` | 1.16 | `0x00` | 1.19 | 1.20 |

At 1T (`Par::Seq`), both packed shapes (`O y` and `A B`) left `XSTATE_BV upper 0x44` on `0.1.30` and
slowed the following SSE2 loop (`10.78 ms` and `5.51 ms` vs `1.81 ms` clean); on `0.1.31` alone both
return `0x00` and `1.81 ms`. At 4T/8T, `A B` splits across the team (where `team::end_of_job()`
already cleared upper state), whereas `O y` runs below `gemm_team`'s parallel floor on the leader
without `team::end_of_job()`, leaving `0x44` on `0.1.30` and `0x00` on `0.1.31`. `O^T x` and `x^T O`
were `0x00` and at the clean-loop time on both sides.

## Raw output

Before (`origin/main` `5434ef1e`, `t4a-private-gemm-x86 0.1.30`, routing unchanged):

```
width 1 avx512f true | host
O y  (column-major n==1)       product     0.35 us | XSTATE_BV upper 0x44 | SSE loop after op  10.78 ms | after op + vzeroupper   1.81 ms
O^T x (row-major-lhs n==1)     product     0.12 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
x^T O (m==1)                   product     0.14 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
A B  (packed 2D 64x64x64)      product    10.32 us | XSTATE_BV upper 0x44 | SSE loop after op   5.51 ms | after op + vzeroupper   1.81 ms
width 4 avx512f true | host
O y  (column-major n==1)       product     0.40 us | XSTATE_BV upper 0x44 | SSE loop after op   6.57 ms | after op + vzeroupper   1.18 ms
O^T x (row-major-lhs n==1)     product     0.22 us | XSTATE_BV upper 0x00 | SSE loop after op   1.18 ms | after op + vzeroupper   1.19 ms
x^T O (m==1)                   product     0.21 us | XSTATE_BV upper 0x00 | SSE loop after op   1.17 ms | after op + vzeroupper   1.17 ms
A B  (packed 2D 64x64x64)      product  4853.27 us | XSTATE_BV upper 0x00 | SSE loop after op   1.15 ms | after op + vzeroupper   1.15 ms
width 8 avx512f true | host
O y  (column-major n==1)       product     0.16 us | XSTATE_BV upper 0x44 | SSE loop after op   3.51 ms | after op + vzeroupper   1.15 ms
O^T x (row-major-lhs n==1)     product     0.10 us | XSTATE_BV upper 0x00 | SSE loop after op   1.18 ms | after op + vzeroupper   1.18 ms
x^T O (m==1)                   product     0.10 us | XSTATE_BV upper 0x00 | SSE loop after op   1.18 ms | after op + vzeroupper   1.18 ms
A B  (packed 2D 64x64x64)      product     2.98 us | XSTATE_BV upper 0x00 | SSE loop after op   1.16 ms | after op + vzeroupper   1.16 ms
```

After (this branch, `t4a-private-gemm-x86 0.1.31`, same routing):

```
width 1 avx512f true | host
O y  (column-major n==1)       product     0.22 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
O^T x (row-major-lhs n==1)     product     0.18 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
x^T O (m==1)                   product     0.14 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
A B  (packed 2D 64x64x64)      product    10.22 us | XSTATE_BV upper 0x00 | SSE loop after op   1.81 ms | after op + vzeroupper   1.81 ms
width 4 avx512f true | host
O y  (column-major n==1)       product     0.32 us | XSTATE_BV upper 0x00 | SSE loop after op   1.26 ms | after op + vzeroupper   1.22 ms
O^T x (row-major-lhs n==1)     product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.21 ms | after op + vzeroupper   1.21 ms
x^T O (m==1)                   product     0.12 us | XSTATE_BV upper 0x00 | SSE loop after op   1.21 ms | after op + vzeroupper   1.21 ms
A B  (packed 2D 64x64x64)      product     2.28 us | XSTATE_BV upper 0x00 | SSE loop after op   1.19 ms | after op + vzeroupper   1.20 ms
width 8 avx512f true | host
O y  (column-major n==1)       product     0.16 us | XSTATE_BV upper 0x00 | SSE loop after op   1.17 ms | after op + vzeroupper   1.17 ms
O^T x (row-major-lhs n==1)     product     0.10 us | XSTATE_BV upper 0x00 | SSE loop after op   1.18 ms | after op + vzeroupper   1.18 ms
x^T O (m==1)                   product     0.11 us | XSTATE_BV upper 0x00 | SSE loop after op   1.20 ms | after op + vzeroupper   1.20 ms
A B  (packed 2D 64x64x64)      product  2220.73 us | XSTATE_BV upper 0x00 | SSE loop after op   1.19 ms | after op + vzeroupper   1.20 ms
```

## Limits

- This is a spot check on one shared Zen 5 host, with boost active and not controllable; the absolute
  loop and product times are not portable. `1T` runs on `cpu4` (Zen 5c, 3.35 GHz max: 1.81 ms clean
  SSE loop) while `4T`/`8T` include `cpu0–3` (Zen 5, 5.30 GHz max: 1.15–1.22 ms clean SSE loop). The
  occasional multi-millisecond `A B` product medians at 4T (before) and 8T (after) reflect shared-host
  team wake jitter after the ~1.2 ms SSE loop between calls, not kernel time.
- No routing or threshold changes were made; column-major `n == 1` (`O y`) remains on
  `t4a-private-gemm-x86` per `tensor4all/faer#200`.
- `tenferro-rs`, its pin, `12T`, AVX2-only hosts, and `arm64` were not touched or measured.

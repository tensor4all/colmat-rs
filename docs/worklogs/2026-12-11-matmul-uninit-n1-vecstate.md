# `t4a-private-gemm-x86` 0.1.31: clear the upper vector state at the assembly boundary (tensor4all/tenferro-rs#3042)

## Decisions
- Bump `t4a-private-gemm-x86` from `"0.1.30"` to `"0.1.31"` (caret requirement per `faer/Cargo.toml`
  convention) and lock `0.1.31` in `Cargo.lock`. `0.1.31` clears the upper vector state
  (`vzeroupper`) at every Rust-to-assembly call boundary (`t4a-private-gemm-x86#32`), so packed
  products—both column-major `n == 1` (`O y`) and two-dimensional `n >= 2`—no longer leave
  `XSTATE_BV` dirty for following SSE2 code.
- **Rejected: routing column-major `n == 1` (`O y`) to `matvec_colmajor` in `matmul_uninit_imp`.**
  `0.1.31` alone fixes `tensor4all/tenferro-rs#3042` for every packed shape (`n == 1` and `n >= 2`).
  Reversing the `tensor4all/faer#200` column-major `n == 1` exception is unnecessary for clean
  vector state and was not justified as part of this bugfix; `matmul_uninit_imp` keeps
  `m == 1 || rowmajor_matvec` unchanged (`O^T x` `[8, 1]` was already clean and bit-identical to
  `x^T O` `[1, 8]` since `colmat-rs#388`, while column-major `O y` `[47, 1]`—whose transpose is
  `y^T O^T`—stays on `t4a-private-gemm-x86`).
- Add a zero-asm, zero-runtime-cost `XGETBV(1)` regression test
  `matmul_with_conj_uninit_leaves_clean_upper_vector_state` (`#[cfg(all(target_arch = "x86_64", feature = "std"))]`),
  asserting `XSTATE_BV` bits 2 and 6 (`YMM_Hi128 | ZMM_Hi256`) are `0x00` before and after
  `matmul_with_conj_uninit(..., Par::Seq)` on both column-major `n == 1` (`O y`, `[47, 8] x [8, 1]`)
  and packed 2D `n >= 2` (`A B`, `[64, 64] x [64, 64]`).
- Keep `rowmajor_matvec_uninit_leaves_the_packed_gemm_kernel_alone` (`(2048, 512)` from
  `colmat-rs#399`) intact and add the missing `feature = "threadteam"` gate to its `#[cfg(...)]`.

## Verification conclusions and constraints
- Host is a shared Zen 5 Ryzen AI 9 HX 470 (`shinaoka-EVO-X1Pro`), `performance` governor,
  `amd-pstate-epp`, boost **active and not writable by uid 1000** (no sudo); the run is a spot
  check, not a quiet measurement host. `taskset`, 1T/4T/8T, team entered once outside the timed
  region, routing identical on both sides (`0.1.30` vs `0.1.31` isolated):
  - `O y` (`[47, 8] x [8, 1]`, packed `n == 1`): `XSTATE_BV upper 0x44` -> `0x00` at 1T/4T/8T;
    following SSE2 loop `10.78 / 6.57 / 3.51 ms` -> `1.81 / 1.26 / 1.17 ms` (matching explicit
    `vzeroupper`: `1.81 / 1.22 / 1.17 ms`).
  - `A B` (`[64, 64] x [64, 64]`, packed `n >= 2`): at 1T `0x44` (`5.51 ms`) -> `0x00` (`1.81 ms`);
    at 4T/8T `A B` splits across the team where `team::end_of_job()` already cleared upper state
    (`0x00` on both sides).
  - `O^T x` and `x^T O` were `0x00` and clean on both sides.
- Not measured: `arm64`, AVX2-only hosts, `12T`, `tenferro-rs` itself, and its pin. Raw numbers and
  driver: `evidence/2026-12-11-matmul-uninit-n1-vecstate/`.

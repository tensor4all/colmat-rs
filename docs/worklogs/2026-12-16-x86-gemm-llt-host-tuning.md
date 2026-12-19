# x86 GEMM probes, Zen 5 packed SYRK route and per-host LLT blocking (#253, #208, #281, #257)

Upstream `faer` was not measured for any of this: every change is in code the
fork added (the LLT defaults of #192/#199, the packed SYRK route of #257, the
`t4a-private-gemm-x86` dispatch).

## Decisions

- **#257, LLT block size.** `LltParams::auto` is now a table,
  `llt_blocking(host class, dtype, packed SYRK admitted, small L2)`, tested
  for every host class. 32/32 for all four native types goes only to AVX2-only
  `x86_64` hosts with a per-core L2 of at most 512 KiB. Two reasons for the
  narrow rule:
  - The maintainer's decision in the issue was "32 on AVX2-only x86". A short
    local scan on the AVX2 i9-13900HX P-core (2 MiB L2; 1 thread, pinned, 7
    reps, not a quiet host) showed 32 as the slowest of 32/64/128 for `f64`,
    `c64`, `f32` and `c32` at n = 512 and 1024 (for example `f64` n = 1024:
    15.28 / 14.72 / 14.48 ms). So "AVX2" was not the property that predicted
    the i9-9900K result. Its 256 KiB L2 is the candidate. The 512 KiB cut
    separates the Haswell–Coffee Lake client cores (256 KiB) from Raptor Lake
    (2 MiB P, 4 MiB per E-module) and Zen (1 MiB, AVX-512 anyway).
  - `f64` on the CPUs the packed SYRK admits stays 32/64. With the packed
    update, the i9-9900K measured 64 fastest, so the 32-wide win came from the
    generic update.
  - The L2 size is read once from CPUID: Intel leaf 4, or AMD `0x8000_0006`.
    This gives the size per cache instance, so SMT does not halve it (the
    `t4a-gemm-common` pitfall of #208). A CPU that does not report its L2
    keeps the defaults.
- **#281, Zen 5 packed SYRK.** The issue asks for a benchmark-only path, with
  production dispatch left unchanged. The CPU gate lives in the kernel crate,
  and the earlier harness compiled `packed_avx2.rs` into its own binary with
  `#[path]`. Instead, the feature `bench-internals` forces the route inside
  colmat:
  - On a refused CPU, the packed arm runs the kernel driver's own loop over
    the kernel's ungated `bench_internals` wrappers (pack, pack-transposed,
    8x6 tile, edge buffer). A unit test checks it against the gated entry
    bitwise wherever the gate admits.
  - The full factorization is colmat's own recursion, so no harness replica
    is needed.
  - Counters let the harness assert the route before timing.
- **#253 / #208, GEMM.** E1–E4 (always pack B, raise or lower `kc`, C and A
  prefetch) and any `kc <= L1 / (mr * 8)` cap are a few lines each in
  `t4a-private-gemm-x86`, which is a separate repository. They cannot land
  from colmat-rs.
  - What colmat-rs can carry is E5: all five `private_gemm_x86` call sites now
    take their `InstrSet` from one function. With `bench-internals`, that
    function can be forced to AVX2 on an AVX-512 host and counts which ISA ran.
  - E5 answers #208's "kernel weakness or ISA" question on a Zen 5, without
    a Haswell box.
  - The E0 microkernel harness (#278) already has the `--kc` sweep that #208's
    first open point asks for.

## LLT defaults and the Skylake measurement

[`LltParams::auto` and `llt_blocking`](../../faer/src/linalg/cholesky/llt/factor.rs)
select the defaults below. The baseline for `f64`/`c64` is tuned for Zen 5
(#192/#199): `LLT_BLOCK_SIZE = 64` and `LLT_RECURSION_THRESHOLD = 32`.
The other baseline comes from
[`LdltParams::auto`](../../faer/src/linalg/cholesky/ldlt/factor.rs).

| Host or update path | Scalar types | Block size | Recursion threshold |
|---|---|---:|---:|
| AVX2 + FMA, no AVX-512, `x86_64`, per-core L2 ≤ 512 KiB, generic update | `f64`, `c64`, `f32`, `c32` | 32 | 32 |
| AVX2 + FMA, no AVX-512, `x86_64`, packed SYRK admitted (any L2 size) | `f64` | 64 | 32 |
| All remaining cases | `f64`, `c64` | 64 | 32 |
| All remaining cases | `f32`, `c32`, other scalars | 128 | 64 |

The original [#257 report](https://github.com/tensor4all/colmat-rs/issues/257),
posted 2026-11-21 UTC, recorded **11.02 ms at block size 32 versus 13.69 ms
at 64** for `f64`, `n = 1024` (about 19% less time). At `n = 512` it
recorded **1.30 ms versus 1.42 ms**, respectively. Conditions: 2019 Intel iMac,
Core i9-9900K (Coffee Lake, Skylake-family cores, AVX2, 256 KiB per-core L2),
macOS x86_64, one thread (`Par::Seq`), release build with rustc/cargo 1.99.1,
commit `cdfa54f797dc8669e6107a810d7d855ee0334257`. The report used native
`cholesky_in_place` on column-major SPD matrices, recursion threshold 32,
and the minimum of 5–20 repetitions after warmup. These are the reporter's
unpinned timings for the generic trailing update, not a controlled campaign
cell or a measurement of the packed route. To override the block size for one
factorization, set `block_size` in `Spec<LltParams, T>::config` and pass the
spec to `cholesky_in_place`.

## Verification conclusions and constraints

- Tests (all fixed inputs, exact or bounded assertions):
  - `llt_default_blocking`: every table row, and `auto` equals the row of
    this process.
  - `llt_l2_probe`: CPUID agrees with sysfs.
  - `ungated_packed_syrk_matches_reference`: scalar reference, untouched
    upper triangle, partial tiles, refusals, bitwise against the gated entry
    where admitted.
  - `tests/llt_update_route.rs`: forced routes on whole factorizations.
  - `tests/x86_gemm_isa.rs`: dispatch counts and exact products.
- On the local Raptor Lake host, which the kernel gate refuses:
  - The forced packed LLT update ran the planned number of blocks.
  - Its factor was bitwise equal to the generic one at n = 512/1000/1001,
    bs = 32/64, 1 and 4 threads.
- E0 `--kc` scan of the AVX2 12x4 kernel on the same P-core (48 KiB L1;
  wall clock times an add-chain clock, because perf counters are not
  permitted):
  - With A from L2, it ran at 94–97% of the 16 FLOP/cycle FMA peak at kc =
    128/256/512.
  - With C streamed, kc = 512 fell to 89.7%, against 93.8–95.9% at
    128/256.
  - This is not the Haswell (32 KiB L1) cell of #208, and it says nothing
    about that cell.
- Unverified, and handed to the quiet-host stage:
  - Every timing claim here: the Zen 5 packed vs generic cells of #281, the
    small-L2 AVX2 block-size cells of #257, and the E5 pair of #253.
  - The 512 KiB cut is an inference from two hosts, not a measured boundary.
  - Haswell (`f32`/`c64`/`c32` at 32) was never measured; it inherits the
    Coffee Lake result.

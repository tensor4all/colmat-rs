# LLT trailing update on the packed lower syrk (#257)

Follow-up to [#257](https://github.com/tensor4all/colmat-rs/issues/257) after
tensor4all/t4a-private-gemm-x86#19 (released in 0.1.30, pinned by #296). The `f64` LLT spends
nearly all of its time in the trailing update `C -= L L^H`, which on an AVX2 Intel part ran
2.0-2.5x behind OpenBLAS `dsyrk`. The kernel crate now has a lower-triangular rank-`k` update on
its packed 8x6 tile (`syrk_lower_block`); this change routes the LLT trailing update to it.

## Decisions

- **Route the trailing update only.** `llt_trailing_update` calls `syrk_lower_block` for native
  `f64` when the kernel admits the CPU (its own gate: Intel Haswell and Skylake/Coffee Lake client
  cores with AVX2 + FMA) and the shape fits (row stride 1 on both operands, depth at most 192,
  at least 128 rows). Everything else, including every AMD and AVX-512 host, keeps the generic
  triangular product unchanged.
- **The route does not depend on `par`.** A sequential call is one kernel call over all rows; a
  team call cuts the triangle's rows into equal-area blocks on the 8-row tile and gives one block
  to each participant. The kernel computes every entry's depth sum the same way whatever the
  block, so the update itself does not depend on the team width. This is a property of the
  update only: the [2026-11-23 comments on #257](https://github.com/tensor4all/colmat-rs/issues/257) saw a whole team factor differ in bits from the sequential one at
  `n >= 512` with this route on and off alike, which is in the generic parts of the recursion.
  The width is capped at `lower_area_parts(n, n, 8)` so no rounded cut leaves a participant
  empty. Each block packs the right-hand panel up to its own last row, so a team packs
  `O(p n k)`; sharing one packed panel needs a kernel entry point 0.1.30 does not have.
- **All or nothing.** Admission is a property of the process; it is probed once on a private 1x1
  buffer (the kernel returns `false` before touching anything when the CPU is not admitted). Every
  other refusal condition of the kernel is checked before the first block, so no block can be
  refused after another has written; a refusal there is an assertion, not a silent half update.
- **128-row floor.** Without a floor the route was 4-10 % slower than the generic product at
  `n <= 192` on `1T` (the generic path keeps its small-matrix kernels there). Floors of 64, 96,
  128 and 192 were scanned: 96-192 remove the small-size loss and keep the large-size gain; 128
  was taken.
- **Dropped from the 2026-11-23 prototype on #257: the staged panel solve.** The prototype also staged
  the diagonal block of the panel solve into a per-thread buffer. That path has no CPU gate (it
  would change every `f64` `std` host) and it was measured only on the i9-9900K, so it is left for
  a separate change with its own guard cells.
- **No cargo feature.** 0.1.30 is already a `std` dependency and the kernel gates at run time.

## Verification conclusions and constraints

- i9-9900K (Coffee Lake, AVX2, macOS), `f64` `cholesky_in_place` with the default `LltParams`,
  base = main `3d826ff4` against this change as committed (`cab19e45`), three interleaved processes
  per cell ([evidence](evidence/2026-12-04-llt-packed-syrk-257/i9-9900K-base-vs-branch.tsv)):
  `1T` 0.74x of base at `n = 512`, 0.56x at 1024, 0.49x at 2048; `4T` 0.85x, 0.58x, 0.48x; `8T`
  0.91x, 0.62x, 0.49x. `n <= 128` is 1.00-1.01x (never routed). The residual
  `max |A - L L^T|` is the same as base to the printed digits. The 1024 `1T` cell is 15.4 -> 8.6
  ms, against the 6.5-6.6 ms the 2026-11-23 comments on #257 measured for OpenBLAS `dpotrf_` on
  this host (not re-measured here). The crate's `--lib` suite (969 tests) and `no_step_alloc`
  pass on this host, where the route is taken.
- The floor scan is in [evidence](evidence/2026-12-04-llt-packed-syrk-257/i9-9900K-row-floor.tsv).
  Below the floor the code is the base code, so the cells at `n <= 128` show the host's noise:
  about +-5 % at `1T` and +-9 % at `4T` (macOS, no CPU-set control, background load 4-8).
- A host the kernel does not admit (Ryzen 9 9955HX, Zen 5) is unchanged: 0.98-1.03x of base at
  `n = 64..2048`, `1T` and `4T`
  ([evidence](evidence/2026-12-04-llt-packed-syrk-257/ryzen9-9955hx-base-vs-branch.tsv)).
- `llt_trailing_update_matches_generic` checks the update against the generic product (1e-13
  relative) on `Par::Seq` and teams of 2/3/8, the strict upper triangle untouched after every call,
  repeat bits at a fixed width, and the dispatch boundaries (128 rows and depth 192 take the
  route, 127 rows or depth 193 do not, a 517-row team update is cut into several blocks). On a host the
  kernel does not admit (CI) it only exercises the fallback; it was run on the i9-9900K, where the
  route is taken.
- The acceptance campaign (`fbench verify`, `candidate_compare.py`) was not run: the probes above
  are paired same-host measurements on a loaded desktop, and the campaign has no host the kernel
  admits. Whether an Intel AVX2 campaign cell is required before merge is the maintainer's call.
- Upstream faer was not measured. Not measured: Haswell server parts (admitted by the gate),
  and a vCPU-controlled campaign cell. `c64`, `f32` and `c32` are unchanged (the packed kernel
  is `f64` only).
- The block-size question of #257: with the routed update, the 2026-11-23 comments on #257 found 64 beats 32 for
  `f64` on this part, so the "32 on AVX2" default from the 2026-11-22 ruling should be re-checked
  for `f64` before the per-ISA dispatch lands.

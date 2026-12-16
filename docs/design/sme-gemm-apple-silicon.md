# SME GEMM on Apple Silicon under threadteam budgets

Status: design note for [colmat-rs#180](https://github.com/tensor4all/colmat-rs/issues/180).
No code path, cost rate, or hardware measurement is changed by this note.

## Goal and non-goals

- Make colmat the only CPU linear-algebra backend tenferro supports, so tenferro can drop the
  BLAS/LAPACK provider features (`src-openblas`, `src-accelerate`, `src-netlib`, the MKL variants,
  `provider-inject`), and close the Apple Silicon GEMM gap inside colmat with an SME path that fits
  the `threadteam` budget model.
- `threadteam` and colmat follow a caller-owned budget: a kernel receives an `Exec` with up to `k`
  slots and dispatches on at most that many (it may use fewer when a narrower width pays). A vendor
  BLAS manages its own threads instead (process-wide
  `VECLIB_MAXIMUM_THREADS`; Accelerate `BLASSetThreading` is single/multi only on macOS 15+; #87
  observed Accelerate single-threaded on M5 Max with `VECLIB_MAXIMUM_THREADS` having no effect).
  Every provider feature also multiplies the test matrix and thread-count semantics.
- Lead only this note; each item of the proposal below needs its own scoped PR and a paired
  measurement. Do not schedule work from this note alone.

Non-goals:

- The GPU or the Neural Engine. Accelerate BLAS does not use them either; that would be a Metal
  path.
- Keeping vendor BLAS as a supported, tested configuration in tenferro. An unsupported escape
  hatch through `Exec::external` may stay, but that decision belongs to tenferro.
- A Mac measurement in this step. The hardware facts marked unverified below remain unverified
  until measured on the M5 Max (or a later Apple Silicon host with SME).

## Hardware and budget facts

Some of these points are not verified on M5 Max and are marked as such.

1. **One matrix unit per CPU cluster, not per core.** AMX on M1 to M3, SME/SME2 on M4 and later
   (`FEAT_SME`, `FEAT_SME2` are reported on M5 Max in #87). SME throughput scales with the number
   of clusters, not the number of cores. A single thread can nearly saturate its cluster's unit;
   more threads in the same cluster contend for that unit.
2. **Threads and SME units are different resources.** `threads` is the logical worker-pool width
   (including SMT threads where a host has them); `sme_units` is the number of matrix units
   (one per cluster, not one per worker thread). Two threads sharing one ideal SME unit do not
   double its throughput, and SMT siblings must never be added to the `sme_units` count. Both
   counts are recorded separately in every measurement; scaling in one must not be reported as
   scaling in the other.
3. **The issuing thread occupies its core.** The issuing thread streams SME instructions to the
   unit and stalls when the queue is full. In streaming mode (`smstart` .. `smstop`), most
   Advanced SIMD (NEON) instructions are illegal, and streaming SVE vector ops run on the SME
   unit, slowly. Apple cores have no SMT. So an SME issuer is one fully busy worker slot that
   cannot overlap NEON work. Other cores in the same cluster stay free for NEON, but share L2
   bandwidth and power with the unit. Reported for M4 (e.g. the "Hello SME!" microbenchmark
   paper, 2024); M5 is unverified.
4. **Precision.** FP64 outer products need `FEAT_SME_F64F64` (present since M4). FP64 throughput is
   roughly 1/4 of FP32.
5. **No complex outer-product instruction** in SME, SME2 or AMX. c64 GEMM has to be decomposed
   into real `FMOPA`s (4 real products, or 3 with the 3M method), with real/imaginary split during
   packing. Counted as 8mnk flops, c64 should reach close to the f64 rate, minus packing and sign
   overhead.
6. **M5 Max topology (unverified).** Apple's naming is 6 "super" cores plus 12 "performance" cores,
   with no efficiency cores. Reports mention 8 MiB L2 per performance-core cluster, so the layout is
   likely 1 super cluster plus 2 performance clusters, i.e. up to 3 matrix units of possibly
   different strength. Per-cluster SME throughput has not been measured.
7. **No thread affinity on macOS for Apple Silicon.** `threadteam` pinning is Linux only. On macOS,
   QoS can bias threads toward faster cores, but nothing guarantees that SME issuers land on
   distinct clusters.

## Proposed budget model and execution plan

### 1. Separate `threads` and `sme_units`

Give `CPUEngine` / `Exec` a budget that carries `threads` and, separately, `sme_units` (plus the
selected tile shape and streaming mode). `threads` is the worker-pool / logical parallelism;
`sme_units` is the number of SME matrix units available. Do not derive `sme_units` from SMT or
from `threads` by adding siblings. A plan fixes at most one SME worker per unit; the remaining
workers are assigned non-SME (NEON or other) work. Affinity and the unit-to-worker mapping are
explicit in the plan, even where macOS can only request QoS rather than pin. Measurements log both
`threads` and `sme_units`.

### 2. SME kernel integration (existing `t4a-gemm` path)

The SME microkernels already live in `t4a-gemm` and are reached through colmat's `gemm`
dependency when `std` enables `gemm/apple-sme` (#274 verified reachability for f32, f64, c32 and
c64). Do not add a second SME microkernel implementation in colmat. Kernel improvements stay in
`t4a-gemm` with the existing NEON fallback and the small-size NEON/SME crossover decided by
measurement; Rust has no streaming-SVE ABI, so any streaming-mode entry/exit lives in the kernel
implementation there.

### 3. Split the budget inside GEMM: SME issuers plus NEON workers

A GEMM given budget `(k, u)` where `k` is `threads` and `u` is `sme_units`:

- uses `s = min(k, u)` slots as SME issuers, each issuer counted as one ordinary worker slot (the
  matrix unit itself is not a worker slot);
- gives the other `k - s` slots to NEON workers;
- splits the M or N blocks statically in proportion to measured per-kind throughput
  (`Exec::fork_sized` fits this shape);
- picks `s`, `k - s` and the ratio from a cost model in the same spirit as `width_for`. For f32
  the unit dominates and NEON may add only a small fraction; for f64 and c64 the NEON share is
  larger.

This keeps the `threadteam` caller-owned budget (at most `k` worker slots used, commonly fewer when
a narrower width pays) and adds `u` as a separate capacity resource, so callers need not know about
SME.

### 4. Tolerate the missing affinity

Because of fact 7, two SME issuers may land on one cluster:

- cap SME issuers at `sme_units`;
- make the split fine-grained enough that work can be stolen or rebalanced when two issuers
  collide, instead of relying on a static per-issuer partition;
- measure how often and how much collision costs.

### 5. Concurrency above GEMM stays in the caller

Tensor-network workloads often have independent contractions (quantum-number blocks, batched
pieces). The caller keeps using `fork` / `fork_sized` to run them side by side. This is orthogonal
to the GEMM internal split above.

## Caveat: idle cores are not always waste

For large GEMM, L2 bandwidth, power or thermals may be the limit. Running NEON on the remaining
cores may then only lower the matrix unit's clock, especially on laptops. The cost model has to be
fitted to measurements, not to peak arithmetic.

## Existing evidence and open measurements

- #87 shows f64 may be competitive without SME: at n=1024 colmat at w=14 reached 542.9 GF/s,
  against 439.5 GF/s for Accelerate at 1T (n=2048). Measure the same size and thread count side by
  side before deciding priorities.
- Unit 1 (#274, worklog `docs/worklogs/2026-11-22-sme-route-180.md`): colmat's `matmul` reaches the
  `t4a-gemm` SME kernel wherever the `sme_thresholds` gate allows it for f32, f64, c32 and c64; at
  6T, products that the gate would send to SME as one call fall back to NEON because the team
  split creates smaller tile calls. `Rates::AARCH64_APPLE.gemm_mac` still prices the NEON rate and
  overestimates SME-routed products several-fold.
- Needed on M5 Max (pinned conditions per the benchmark rules, no other load), recording
  `threads` and `sme_units` separately:
  - per-cluster SME throughput for f32, f64 and c64, super cluster vs performance clusters;
  - one SME issuer vs two issuers in the same cluster (contention);
  - SME issuer plus NEON workers in the same cluster (L2 contention, clock effects);
  - placement scatter without affinity across repeated runs;
  - the small-size crossover between NEON and SME;
  - whether Accelerate's `zgemm` reaches the `dgemm` rate (reference for the c64 decomposition);
  - route counts and widths at the factorization trailing-update shapes.

## Work units

Each unit is one PR with the measurement that decides it; all M5 Max measurements report median
[Q1, Q3] and record `threads` and `sme_units` separately.

| # | unit | repo / PR boundary | deciding measurement |
|---|---|---|---|
| 1 | Reachability: does `matmul` reach the t4a-gemm SME kernel (`perf-gemm-001`)? | colmat: probe/worklog (done in #274) | SME/NEON hit counts per dtype/shape/threads against `sme_thresholds`; GF/s at 2048^3 for 1T and 6T |
| 2 | Unit throughput and contention | colmat: probe and worklog, no library change | f32/f64/c64 GF/s per issuer count (1..6, 6..18), repeated runs for scatter |
| 3 | Cost rates for SME-routed products | colmat `utils/cost.rs` and `utils/team.rs` | A/B on 64..256 shapes and #87's 1024/2048 at 1/6/12/18T; route counts from unit 1 |
| 4 | c64 SME kernel | t4a-gemm, then colmat lock bump | c64/f64 GF/s ratio at 512..2048, 1T; tolerance/bitwise check against NEON |
| 5 | `sme_units` budget | threadteam API, then colmat GEMM split | f32/f64/c64 at 1024/2048, budget k = 6/12/18 against SME-only and NEON-only; collision rate |
| 6 | Factorization trailing updates | colmat | #87's lu/cholesky/qr n=2048 at 1/6T, plus route counts on their update shapes |
| 7 | Drop vendor BLAS/LAPACK providers downstream | tenferro | tenferro benches against Accelerate on #87 families after 3 to 5 |

## Provenance

Condensed from the #180 issue text and maintainer comment of 2026-11-17 (which added the separate
`threads` / `sme_units` requirement). Hardware statements marked unverified are not measured on
M5 Max in this step; review before relying on them.

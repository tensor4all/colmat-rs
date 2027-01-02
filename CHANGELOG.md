# Unreleased

Numbers are tensor4all/colmat-rs issues or PRs.

## Fixed

- `generalized_eigen` on complex pencils could return `NoConvergence` for regular
  pencils with a repeated eigenvalue: the complex QZ Wilkinson shift now forms
  `g2 = abi12*ad21` and the root from the diagonal difference instead of
  `t1^2 + ad12*ad21 - ad11*ad22`, avoiding the cancellation that amplified rounding
  error through the square root (#520).
- The blocked complex QZ aggressive-early-deflation step ignored the convergence
  flag of its inner QZ, so a non-converged deflation window was treated as
  converged and could be returned as `Ok` with wrong values. It now propagates the
  failure and `generalized_eigen` returns `NoConvergence` (#522).

## Performance

- The sequential rank-one kernel behind a one-column block Householder apply updates a complex target
  four vectors per iteration instead of one (#526). The one-vector loop was 40 bytes of code on AVX2,
  so its speed depended on where the linker placed it: on a Ryzen AI 9 HX 470, `tlinalg`'s one-lane
  `compact_factor` of a `c64` 512x64 matrix varied by 3 % between links of the same objects. Results
  are unchanged bit for bit, and real types keep their loop. No API change.
- `self_adjoint_generalized_eigen` and `self_adjoint_generalized_eigenvalues` now use the
  in-place reduction at or above a size threshold that depends on the thread count: one thread
  from n = 384, two to four threads from n = 512, and more than four threads from n = 1024,
  keeping the previous two-solve reduction below it (#464). No API change; at or above the
  threshold results differ from the previous release by rounding. The thresholds come from the
  EVO-X2 rows in tensor4all/colmat-benchmark#396/#400/#410.
- Reverted #496, the direct column-split route and width cap for a single Householder reflector;
  closes #497, whose overflow edge case is guarded again by the row-split check that #496 had
  bypassed. Measured against its parent on evo2 (4096x256, two runs per cell), no guard got faster,
  while c64 `svd_values`/`svd_thin` were 1.03-1.04x slower at 4T/8T and `qr_factor` f64 was 1.02x
  slower.
- Native `matmul` now routes tall products with tiny `k, n` (`k, n` in `2..=4` and
  `m * size_of::<T>() >= 256` bytes — i.e. `m >= 64` for `f32`, `m >= 32` for `f64`/`c32`,
  `m >= 16` for `c64` — on contiguous column-major `dst`/`lhs` when running sequentially) to
  contiguous-column SIMD small-kernels instead of using the volume-only `m * n * k <= 16^3`
  `nano_gemm` gate (#438): single-pass fused multi-column SIMD when the working set
  `m * (k + n) * size_of::<T>() <= 64 KiB`, and L1-tiled single-destination-column 4-way
  pipelined SIMD above `64 KiB` so large-`m` products avoid multi-stream write-allocate stalls.
  `NANO_GEMM_THRESHOLD` (`16^3`) is unchanged; near-cubic, small-QR, wide, deep, non-contiguous,
  `allow_nano = false`, parallel team, and split-complex calls keep their existing `nano_gemm` /
  general GEMM routes. Where the kernel changes, floating-point results can differ in the last
  bits. No API change. Local non-campaign probes on x86_64 (`i9-13900HX` AVX2+FMA and `Ryzen AI
  9 HX 470` AVX-512) and aarch64 (Apple M5 Max) improve the measured tall-tiny cells across
  `f64`/`f32`/`c64`/`c32` against both `nano_gemm` (`m * n * k <= 16^3`) and the general GEMM
  (`m * n * k > 16^3`).
  Where the general GEMM runs AVX-512, the tall-tiny route is adjusted, because the tiled kernel
  and the complex small-kernels were slower there than the general GEMM: `f64`/`f32` always take
  the fused kernel, and `c64`/`c32` beyond `m * n * k = 16^3` go back to the general GEMM except
  for `k = n = 2`. AVX2-only and aarch64 hosts keep the routes above.
  Certified `evo2` x86-64 separate-kernel timings (`colmat-benchmark` `data/probes/p281.2-colmat438/`, 1T, `f64`/`c64`, `k, n` in `2..=4`, `m = 64..4096`) confirm `nano_gemm::planless` is 1.26–2.11x (`f64`, `m >= 256`) and 1.36–3.42x (`c64`, `m >= 64`) slower than `private_gemm_x86::gemm`; certified AArch64 timings and full-suite 3% acceptance remain pending (#438).
- The parallel block Householder apply can now split the target's rows, not its columns (#40, #454).
  For an `M x N` basis (unit-triangular top `N` rows) and an `M x K` target, it needs multiple tasks
  (`n_tasks > 1`), a basis of at least 1 MiB, a deep target (`M >= 4K`), enough rows per row task
  (`max(256, K)` rows per task: a conservative 256-row heuristic floor and the exact partial-volume
  bound `row_tasks * N * K <= M * N`), and a cost comparison showing the three-section row split
  (including per-task basis slice and partial-reduction streaming) beats the one-section column
  split; otherwise the column split is used. Row tasks intersecting the basis' unit-triangular top
  `N` rows slice that block into its lower rectangular and diagonal unit-triangular parts. Partials
  use `temp_mat_uninit` (still full-buffer initialized for types that need drop): `lo >= N`
  native-scalar tasks write via `matmul_with_conj_uninit` (skipping zeroing on the x86_64
  AVX2/AVX-512 packed GEMM route, while still raw-zero-filling per task for zero depth, one-row
  outputs, qualifying row-major one-column outputs, and other targets), and `lo < N` tasks and
  non-native scalars zero-initialize only their own partial in parallel instead of serially zeroing
  the entire partials buffer on the calling thread. On the row split
  each task reads only its own rows of `V`, so `V` traffic does not grow with the task count, and
  results differ from the column split by rounding (partial sums across row tasks).
- The column-pivoted QR updates four columns of the trailing block per pass instead of one (#469).
  On one AVX2 development host, `c64` 1656x772 takes 190 ms instead of 310 ms on one thread and 70 ms
  instead of 94 ms on eight; certified acceptance is pending. Results differ from the previous release
  by rounding.

## Added

- `linalg::lu::partial_pivoting::solve::solve_into` permutes an immutable RHS directly into a
  separate output and shares the triangular solves, so the caller needs no RHS-sized permutation
  scratch (#509).
- `linalg::gevd::self_adjoint_to_standard_in_place` (with
  `self_adjoint_to_standard_in_place_scratch`) overwrites the lower triangle of a self-adjoint `A`
  with that of `L^-1 A L^-H` without allocating (LAPACK `?sygst` / `?hegst`, `itype = 1`) (#462).
  The generalized self-adjoint solvers use it at or above the thresholds in #464.
- `faer/examples/llt_route_bench.rs`: `route` and `check` now verify host state before running or
  emitting rows — refusing enabled CPU boost (`cpufreq/boost = 1` or `intel_pstate/no_turbo = 0`,
  failing closed when boost state is unreadable), non-`performance` scaling governors where
  available, and 1-minute `/proc/loadavg` above `0.50` — and append the observed host state to the
  `host` header line without changing existing table columns. A `--domain` preflight lists the
  host's L3 cache domains and refuses masks or `(measured, observer)` CPU sets where measured and
  observer CPUs share an L3 domain. These guard the timings that the packed-SYRK decision needs
  (#281; context `tensor4all/t4a-private-gemm-x86#60`). No library behaviour change.

## Documentation

- The README has a parallelism section again: a team of N participants is the calling thread and
  N-1 reserved workers, `team::with_team` is for a one-off call, and repeated work should own a
  `threadteam::Pool` and `Team`, with an example (#73). No behaviour change.

# colmat 0.37.1

Released 2026-12-26 (Asia/Tokyo). Changes since `colmat` 0.37.0 (tag `v0.37.0`). Numbers are
tensor4all/colmat-rs issues or PRs; each change has its row in `PATCHSET.md`.

## Fixed

- `gevd_real` and the real QZ iteration could return `Ok` with wrong eigenvalues and a wrong
  generalized Schur form on the blocked path (`n >= 75` by default): the bulge chase computed one
  rotation from a wrong entry and then set the resulting nonzero entry of `B` to zero (#482).
- `copy_l` and `copy_r` in the positive gauge could leave a tiny imaginary residue on a subnormal
  diagonal of `lq`/`qr` with no pivoting; the diagonal is now written as the real nonnegative
  magnitude (#483).

# colmat 0.37.0 — threadteam 0.7 release chain

- Breaking: Colmat's public API now exposes `threadteam` 0.7 types instead of 0.6 types.

## Build

- `threadteam` 0.6.1 -> 0.7.3 (`faer`, `faer-ffi`, `Cargo.lock`). 0.7.0 removes `PinStrategy` and
  `pin_*` (unused here), adds workspace/placement APIs and changes wait throttling under
  oversubscription (0.7.1); no colmat signature changes. `Par::Team` still carries
  `threadteam::TeamExec` and `ParShape::Team` `threadteam::DispatchCosts`, so downstream crates
  naming those types must resolve threadteam 0.7 alongside colmat. Numbers taken on 0.6.1 are not
  those of 0.7.3.
- `t4a-gemm` / `t4a-gemm-common` Git revision `bbba8c43` -> published crates.io `0.21`
  (`faer`, `Cargo.lock`). Required so `colmat` can be published to crates.io.

# colmat 0.36.0 (tensor4all fork; with colmat-traits 0.26.0)

Released 2026-12-11 (Asia/Tokyo). Changes since `colmat` 0.35.0 (tag `v0.35.0`). Numbers are
tensor4all/colmat-rs issues or PRs; each change has its row in `PATCHSET.md`.

## Breaking

- `linalg::pfaffian::PfaffianError::NonFiniteInverse` is a new variant, added by the shared
  skew-symmetric inverse (`pfaffian_inverse`, `pfaffian_inverse_scratch`, #389, merged as #396).
  A downstream `match` on `PfaffianError` that listed 0.35.0's four variants no longer compiles.
- `linalg::pfaffian::PfaffianError` is `#[non_exhaustive]` from this release. A downstream `match`
  must therefore end in a wildcard arm (which also covers the variant above), and later variants
  can be added in a minor release. No behaviour change: the variants, their payloads, `Display`
  and `core::error::Error` are as they were, and the crate's own matches stay exhaustive.

## Added

- Skew-symmetric inverse sharing the Parlett-Reid factors, `linalg::pfaffian::pfaffian_inverse`
  and `pfaffian_inverse_scratch` (#389, #396), for f32, f64, c32 and c64 with `Par` and an exact
  scratch query; `a` is not modified. The inverse's unrepresentable cases report
  `PfaffianError::NonFiniteInverse`.
  [Decisions and verification](docs/worklogs/2026-12-11-pfaffian-inverse-389.md).
- A `?GEES`-shaped Schur driver, `linalg::evd::{schur_scratch, schur_real, schur_cplx,
  SchurDecompParams}` (#345, #393), and `EvdParams::balance` / `SchurDecompParams::balance`
  (#345, #394), which run the Hessenberg reduction, reflector accumulation and QR iteration on
  the `?GEBAL` active range and map the vectors back. Defaults are `None` (and auto `None`), so no
  existing result moves; the Schur drivers accept `None` / `Permute`.
  [Decisions and limits](docs/worklogs/2026-12-11-evd-balance-active-range-345.md).
- Run-time `Option<usize>` overrides for the Schur and QZ iteration on
  `linalg::evd::SchurParams` (`shift_count`, `deflation_window`) and
  `linalg::gevd::GeneralizedSchurParams` (`shift_count`, `deflation_window`,
  `shift_chase_cost`): `Some(v)` uses `v`, `None` keeps the existing `extern "C"` callback.
  `default_recommended_shift_count`, `default_recommended_deflation_window` and
  `default_relative_cost_estimate_of_shift_chase_to_matmul` are public, so a caller can delegate.
  No existing field is removed or renamed, and the FFI layout is unchanged (#134, #383).

## Performance

- The recommended QR block width is capped at 16 when `64 <= n <= 256` and `m >= 2n` (#430);
  widths already below 16 are kept. Tall-shape LQ, SVD, and polar callers that use
  `recommended_block_size` also adopt this cap.
- LAHQR builds its 2- and 3-entry reflectors (the backward `istart2` probe and the bulge step) in
  registers instead of through the generic `make_householder_in_place` dispatch (#390, #395).
  Results are bit-identical, selection and Schur form included; timing on one pinned core, branch
  against main: -11 to -22 % at n = 16/32/64, within noise at n = 96/128 (multishift path).
  [Isolation and limits](docs/worklogs/2026-12-10-lahqr-small-reflectors-390.md).

## CI

- `llt_trailing_update_matches_generic` joins the `heavy-lu` nextest group (#397), so it no longer
  runs beside `llt_team_matches_sequential_bits`; the two together drove an AWS us-east-1 runner to
  ~1.10 GB RSS per cached worker thread and the job was killed.

# colmat 0.35.0 (tensor4all fork; with colmat-traits 0.26.0)

Numbers are tensor4all/colmat-rs issues or PRs.
`colmat-traits` 0.26.0: `RealField::mul_add_impl` (#198) plus complex mask wrapping-address (#250) and complex `sqrt`/`recip` range-limit (#252) fixes.

## Build

- `threadteam` 0.6.0 -> 0.6.1 (`faer`, `faer-ffi`, `Cargo.lock`). A patch release, API compatible. It
  changes the resident-transfer row of `TransferRate::for_class` from 41 to 43 ns/KiB (the width
  chosen can change on host classes other than `aarch64-apple`), holds the leader's pin for the life
  of the team token, and no longer writes a reserved member's spin budget on a mint where the value
  did not change. Numbers taken on 0.6.0 are not those of 0.6.1 (tensor4all/colmat-benchmark#143).

- Without `std`, an `x86_64` build with `avx2`, `fma` or `avx512f` enabled at compile time is
  refused (`compile_error!`) unless the feature `assume-target-is-the-build-host` is on: the
  host class is the build's target features there, so such a binary is only valid on the machine
  that built it (#320). CI gains `nostd-isa-refusal` and `isa-gate` (no AVX-512 instruction in
  the AVX2-tier kernels at the baseline target). No change to any kernel.

## Performance

- The `f64` LLT (`cholesky_in_place`) trailing update runs on `t4a-private-gemm-x86`'s packed lower
  syrk (`syrk_lower_block`) on the Intel cores that crate admits (Haswell, Skylake/Coffee Lake client),
  for blocks of at least 128 rows, on `Par::Seq` and on a team (#257). i9-9900K: 1T n = 1024 from
  15.4 to 8.6 ms, n = 2048 from 140 to 69 ms. Other hosts and types are unchanged. On an admitted
  CPU the factor's last bits change against 0.34; the update itself gives the same bits on every team
  width (the kernel's row blocks keep each entry's depth sum).
  [Decisions and limits](docs/worklogs/2026-12-04-llt-packed-syrk-257.md).

- Small QR factorizations take a level-2 path: below `128 x 128` elements (a quarter of that for a
  complex type on a team; at most 32 columns per row) a column-major `qr_in_place` applies one
  reflector at a time, two per sweep, with a SIMD kernel over four target columns, and forms the
  block factors of `H` afterwards (#269). `compute_thin_Q` up to `96 x 96` and
  `apply_block_householder_sequence_on_the_left_in_place_with_conj` on targets up to `32 x 32`
  use the matching sweep. f64 on evo against AOCL 6.0.0: `qr_factor` 32 from 16.7 us to 8.2
  (AOCL 7.5), 64 from 67.9 to 30.2 (40.7); `qr` (factor + thin Q) 32 from 28.2 to 16.3 (15.9).
  Below those sizes the results are no longer bitwise identical to 0.34.0 (they remain
  deterministic at a fixed thread count). No API change, no allocation.
  [Isolation and limits](docs/worklogs/2026-11-22-small-qr-level2.md).

## Correctness

- `qr` and QDWH polar on finite input near the largest finite value (#265, #266). `qr` returned a
  `Q` with `Q R != A` (or non-finite entries) when a column had `|a_00| + ||a_:0|| > MAX`: the
  reflector's `head + sign * norm` and the trailing update's `v^H a` overflowed while the column
  norm was finite. The reflector is now formed on a power-of-two rescaling, and the unpivoted
  factorization rescales the matrix by `2^-p` and scales `R` back (power-of-two shifts, so exact except for entries that underflow in the
  scaled copy; no new workspace). QDWH
  forms `P = W^H A` at a scaled range, so `diag(MAX, MAX/2)` and a `sigma_max > MAX` input with a
  representable `P` return `Ok` (best effort when `P` is within `4 n eps` of `MAX`: `W` is
  accepted at a looser stopping rule than that); a component that overflows by no more than the rounding error of
  `P` (`4 n eps`) is rounded to `MAX`. `PolarMethod::Svd` for `sigma_max > MAX` is unchanged (#233).
- `zip!` triangular iteration on wide and tall views (#255). `for_each_triangular_upper_with_index`
  on a transposed view with reversed columns (the report's `4 x 2` view of a `2 x 4` operand)
  subtracted past zero (`m - j - strict`), and the lower-`None` and upper-`Transpose` arms passed `get_slice_unchecked` a
  start beyond the end; the upper arm for a row-reversed view stopped at column `min(m, n)`, so a wide
  `2 x 3` view visited 3 of its 5 upper elements. Each now visits exactly its triangle, once.
  **Behavior change:** `ZipEq::new_unchecked` is a safe function whose shape check was a
  `debug_assert!`; it is now an `assert!`. A caller that released with mismatched shapes used to read
  out of bounds (undefined behavior); it now panics at construction. The signature is unchanged.
- Index soundness (#256). `PermRef::new_checked`, `PermRef::as_shape` and `Perm::into_shape` with
  the shape `One` read past a zero-sized slice, leaked, or freed a dangling `Box`, because the index
  of `One` is the zero-sized `Zero` and was reinterpreted as `I`; they now handle `One` without the
  cast, and `Shape::cast_idx_slice` returns zeros for it (panicking beyond one entry). `Array`'s
  range indexing asserts `start <= end` in every profile; a release build reached `get_unchecked` with
  an inverted range.
  **Signature change:** `Array::as_mut<'a>(&mut self) -> &'a mut [T]` is now
  `Array::as_mut(&mut self) -> &mut [T]`; the old lifetime let safe code hold two `&mut` to the same
  slice, and only code that did so stops compiling.
- `norm_l2` no longer returns infinity or zero for representable norms at the
  ends of the floating-point range (#229). The SIMD path widens its scaling
  factors, and strided views scale entries before summing squares.
- The positive-diagonal gauge of QR and LQ (`positive_phase`) returned `inf` or a wrong phase for a
  diagonal entry near underflow, because `1 / |d|` overflows there. Since #228 keeps tiny
  reflectors, a rank-deficient `f32`/`c32` LQ (and QR) with the positive gauge produced a
  non-finite `Q` row; the nightly LAPACK `lq` family failed on its `kind=4` case (#246). The phase
  is now formed after an exact power-of-two lift, so it is scale-free.
- `scripts/summarize-lapack-failures.py` wrote one `family: test` line per failure to
  `$GITHUB_OUTPUT`, which GitHub rejects past the first line, so the summary of a night with
  several unexpected failures was lost. It now writes the multiline `name<<DELIMITER` form (#246).
- A `Par::Team` holding a team of one participant took the kernels' parallel branches with one
  thread instead of running sequentially: `utils::thread::with_width` returned it unchanged
  before checking for a width below two. An `n x 1` product then kept an `n`-element partial
  buffer per thread and added it back (#168). `with_width` now maps a width or a degree below two to
  `Par::Seq` first. Covered by `team_of_one`.
- QR now forms tiny Householder reflectors at a safe scale instead of dropping
  subnormal heads or tails. It restores the original scale in the diagonal and
  retains the reflector and tau (#228).
- A dense product of `fx128` or `cx128` matrices panicked in every build except the crate's own unit
  tests. The SIMD micro-kernels that `matmul` routes non-native scalars to refused them unless
  `cfg!(test)` was set, so the in-crate tests took a path no user build takes (#174). The kernels now
  accept any SIMD-capable scalar, and `matmul` routes only those to them. The `fx128` SIMD hooks
  they read through were checked at the same time: `simd_load`/`simd_mask_load` deinterleave
  `[hi, lo]` memory into high-part and low-part registers and the stores reinterleave, so lanes do
  not mix elements (#173 called the `_raw` hooks, which move memory unconverted by contract). Both
  are now covered by integration tests with nonzero low parts (`fx128_matmul`, `fx128_simd_hooks`).
- Real and complex QZ (`gevd::qz_real`, `gevd::qz_cplx`) lost Q/Z orthogonality and coupled
  reconstruction accuracy when the active block became narrower than `nmin`. In that case the
  driver hands AED the whole block, but it still capped that window at `(n - 3) / 3`. The capped
  window kept a spike, nothing deflated, and AED reran without a sweep until `maxit`, with each
  rerun adding rounding to (S, T, Q, Z). As in LAPACK `dlaqz0`, only the recommended window is now
  capped (#117). DGET54 ratios move from 178.6 to 0.87 (n = 78, maximum window), 232.9 to 0.96
  (n = 100) and 81.0 to 0.84 (n = 18, `blocking_threshold = 15`); LAPACK gives 0.77 on the n = 78
  pencil. The workspace query reserves an AED window of up to `nmin - 1` (n = 78 default: 33280 to
  144640 bytes).
- The multishift sweep of both QZ variants reserved `n x 2 nsr` for temporaries of up to
  `n x nblock`, and `nblock` exceeds `2 nsr` for small shift counts. With the exact queried
  workspace, complex QZ panicked at n = 15..20 with two shifts. The sweep now reserves `n x
  max(2 nsr, nblock)`.
- Dense SVD now scales inputs near the floating-point range limits before QR
  or bidiagonalization, restoring the original scale in the returned singular
  values (#227).

## Dependencies

- `t4a-private-gemm-x86` 0.1.28 -> 0.1.30 (#294). No colmat code change and no change in results:
  the new single-thread packed AVX2 driver (Haswell and Skylake-client Intel only) is bit-identical
  to the classical kernel, and `gemm_with_stack` / `syrk_lower_block` are not called yet (#281).

## Added

- Truncated-SVD minimum-norm least squares, `linalg::svd::svd_lstsq` and `lstsq_from_svd` (#347),
  the LAPACK `?gelss` analogue, for f32, f64, c32 and c64, with `Par` and scratch queries (exact for
  `lstsq_from_svd`; sufficient for `svd_lstsq`, which includes `svd`'s own query). `A` may be tall,
  square or wide, and `x` is only written. `SvdLstsqParams { abs_tol, rel_tol }` sets the cut-off
  `max(abs_tol, rel_tol * sigma_max)`: the default is `rel_tol = max(m, n) * eps`, and a value equal
  to the threshold is dropped. `SvdLstsqInfo::rank` returns the number kept; rank 0 writes `X = 0`.
  The comparison is made in the scalar's real type: `rel_tol`'s mantissa is rounded to that type
  first, multiplied by `sigma_max`'s mantissa and rounded, and both exponents are applied afterwards
  (so the exponent range is kept, but the threshold is not the correctly rounded product).
  - Non-finite values: a negative or NaN `abs_tol` counts as 0. The relative term is 0 when
    `sigma_max` is not finite. A NaN singular value is kept, and a zero one is never inverted.
  - Allocation: the call makes no allocation of its own. Where `matmul` falls back to the `gemm`
    crate it may allocate (#56).
  - Range: every right-hand side is solved with the plain arithmetic first. A column whose solution
    came out non-finite from a finite `B`, or whose largest entry is below `sfmin/eps`, is solved
    again on its own with power-of-two shifts (its `B` column into `?gelss`'s range, its quotients
    down if they would overflow), undone on that column of `X`. So an intermediate overflow or
    underflow no longer loses a representable solution; accuracy is normwise per column. Every call
    makes one pass over `B` and one over `X` (cost not measured).
  - `Svd::solve_lstsq` is unchanged. No performance claim.
- In-place self-adjoint EVD, `self_adjoint_evd_in_place` and
  `self_adjoint_evd_in_place_scratch` (#344). The new entry point reads only the
  requested `Side`, writes the full eigenvector matrix back into `a`, and leaves
  `a` unchanged on `EvdError::NoConvergence` (including non-finite input).
  Tests cover f64 and c64, both sides, and the failure path.

- Polar decomposition, `linalg::polar` (#60): `left_polar` (`A = W P`, `m >= n`) and
  `right_polar` (`A = P W^H`, `m <= n`) with the conventions of MatrixAlgebraKit.jl, exact
  scratch queries and `Par`, for f32, f64, c32 and c64. `PolarParams::method` selects the thin
  SVD (the default) or QDWH, which uses only column-pivoted QR, Cholesky and matrix products.
- QL and RQ factorizations, `linalg::ql::no_pivoting` and `linalg::rq::no_pivoting` (#60): the
  packed `ql_in_place` / `rq_in_place` kernels with the QR/LQ scratch query for the same shape, thin and full `Q`, the
  compact and full triangular factor with an optional positive diagonal gauge, and `reconstruct`,
  for f32, f64, c32 and c64. They are the QR and LQ kernels run on the view with reversed rows and
  columns. `L` and `R` sit where LAPACK's `?geqlf` and `?gerqf` put them; `Q` is kept in faer's
  block-reflector form, not LAPACK's `tau`, so the packed output is not an input for `?ormql`/`?unmrq`.

- `Display` and `core::error::Error` for the public error types that lacked them (#348): `SvdError`,
  `EvdError`, `SelfAdjointGevdError`, `GevdError`, `PolarError`, `SylvesterError`, `BalanceError`,
  both `SchurReorderError`s (evd and gevd), `SchurEigenvalueError`, `TryReserveError`, `CgError`,
  `BicgError`, `LsmrError` and the comparison errors of `utils::approx`. The impls are
  unconditional (also under `no_std`), so these errors can sit in a `source()` chain,
  `Box<dyn Error>` or `anyhow`. The doc of `EvdError::NoConvergence` now also names the
  nonfinite input and result it was already returned for; the doc of
  `SelfAdjointGevdError::NoConvergence` now says it reports a failure of the reduced
  eigendecomposition. `linalg::lu::partial_pivoting::factor::LdltError` is left out.

- Error-type follow-ups to #348. `conjugate_gradient` reports a failed preconditioner check as
  `CgError::NonPositiveDefinitePreconditioner`; the operator check still reports
  `NonPositiveDefiniteOperator` (#373). The six error types that already had `Display` and
  `core::error::Error` now print the failure instead of their `Debug` output
  (`linalg::cholesky::{llt, ldlt}::factor::{LltError, LdltError}`, sparse `FaerError`,
  `CreationError`, and sparse `linalg::{LltError, LuError}`), and the wrapping variants forward
  the inner error from `source()` (#374). The BiCGSTAB docs no longer say a caller can restart
  from `out`.

# colmat 0.34.0 (tensor4all fork; with colmat-traits 0.25.0)

Changes since `t4a-faer` 0.33.0 (tag `faer-v0.33.0`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`.

## Breaking: the crate is renamed to `colmat`

The package `t4a-faer` is `colmat` from this release, and `t4a-faer-traits` is
`colmat-traits`. The library target moves with the package: `[lib] name = "faer"` is
`"colmat"`, and `"faer_traits"` is `"colmat_traits"`, so callers write
`use colmat::...`.

```toml
# before
faer = { package = "t4a-faer", version = "0.33" }
# after
colmat = "0.34"
```

- `t4a-faer` 0.33.0 stays published and is not yanked, so a crate that pins it keeps
  resolving. Nothing is published under the old name that re-exports `colmat`: this is a
  rename, not a compatibility layer.
- The API, the numerics and the caller-owned `threadteam` team contract are unchanged.
  Every other entry in this release was already pending before the rename and is listed
  below.
- Development moves to a new repository, `tensor4all/colmat-rs`, seeded from
  `tensor4all/faer` with its history and tags. The old repository is archived as
  `tensor4all/t4a-faer`; its issues and PRs stay there, and references of the form
  `tensor4all/faer#NNN` point to it (GitHub redirects the old name). Each old issue has a
  copy in `tensor4all/colmat-rs` that links back to it. The released tags up to
  `faer-v0.33.0` keep their names.

## Performance

- A small product on a `Par::Team` is cut into balanced tiles of the output, one sequential kernel
  call per member, instead of being handed to the kernel's own job grid, which gives eight members
  two jobs at `64^3` and eight ragged ones at `128^3` (#262). The split is used for at most 8 ms of
  estimated serial work per product; above that the kernel grid wins, because the whole-product
  route packs the shared panels once. f64 at 8 participants, `c` order, per call in us (before to
  after, with AOCL's time in brackets; the ratio is this fork over AOCL): `64^3` 9.54 to 3.43
  [4.51] (2.12 to 0.76), `96^3` 20.06 to 8.60 [9.61] (2.09 to 0.89), `128^3` 32.34 to 18.38
  [21.20] (1.53 to 0.87), `192^3` 85.62 to 58.05 [58.92] (1.45 to 0.99); c64 `64^3` 26.7 to 10.0.
  Factorizations share the route: LU at `256^3` goes from 326 us to 284 us, while Cholesky,
  QR, eigh and SVD are unchanged or up to 5% faster. The split reaches up to the 8 ms ceiling, so
  `256^3` (165.0 to 135.4 us, 0.94 of AOCL) and `480^3` (968.4 to 883.4 us) are split too; from
  `512^3` (8.6 ms) up the kernel route is unchanged within measurement error. Callers see no API
  change and no allocation on either route.
  [Isolation and limits](docs/worklogs/2026-11-21-gemm-team-tile-split.md).
- `factorize_symbolic_lu_with_column_ordering` and `factorize_symbolic_qr_with_column_ordering` no longer request the COLAMD
  workspace when the caller supplies the column ordering. COLAMD only runs in the `None` branch, but the `MemBuffer` was sized with
  `StackReq::or(colamd::order_scratch(..), ..)` either way, so the ordering was paid for twice. On the issue's reproducer (n = 2000,
  nnz = 7990, identity ordering, `--release`) the largest single allocation of a simplicial analysis drops from 332712 B, which was
  exactly the `colamd::order_scratch` request, to 239928 B, which is the analysis workspace (92784 B less); the supernodal arm still
  allocates 468080 B, which did not change. That figure was attributed afterwards (measured at `e756f13` and at `b989876`, two runs
  each): it is not a four-array request but one `Vec<usize>` of 58510 elements, allocated three times per symbolic analysis inside
  `cholesky::supernodal::ghost_factorize_supernodal_symbolic`; the 64000 B helper only sizes a `MemBuffer` and never appears as its own
  allocation. See tensor4all/faer#340. The `None` path requests what it
  requested before, and no caller `MemStack` variant is added: that is an API decision, not part of this fix (#322).

## Correctness

- `gevd_cplx` returned wrong left eigenvectors for some pencils with an infinite eigenvalue (a zero on the diagonal of `B` during the QZ
  iteration's unblocked path, which the default parameters run for `n < max(15, blocking_threshold)`, i.e. `n < 75`, and which the blocked path
  also ends in), while the eigenvalues and the right eigenvectors were right. The rotations that chase that zero to the bottom were
  applied to the rows of `Q` instead of its columns. Whether a pencil reaches that branch depends on rounding, so the same input could fail on
  x86-64 with AVX2 and pass on aarch64 (#324).

# t4a-faer 0.33.0 (tensor4all fork; with t4a-faer-traits 0.24.3)

Published 2026-11-08 from tag `faer-v0.33.0`; recorded here after the fact, because
that release commit moved only the version in `faer/Cargo.toml` and `Cargo.lock`
and left these entries under an "Unreleased" heading. It shipped:

## Behaviour change: `norm_max` propagates NaN

- `norm_max` (`MatRef`/`ColRef`/`RowRef::norm_max`, `linalg::reductions::norm_max`) now returns NaN when any entry is NaN, and for a
  complex entry when either its real or its imaginary part is NaN. It used to skip NaN entries: it returned the largest finite magnitude, and 0
  for an all-NaN input. `norm_l1` and `norm_l2` already returned NaN, and LAPACK's `xLANGE('M')` and Julia's `norm(x, Inf)` behave the same way.
  An empty matrix still returns 0. Code that relied on NaN being skipped, for example `norm_max() < tol` as a test that holds for a matrix with
  NaN entries, now sees NaN, and every comparison with NaN is false (#316).

## Correctness

- `stats::col_mean` and `stats::col_varm` wrote their results in reverse order when the input had a negative row stride (for example
  `mat.reverse_rows()`), and `row_mean`/`row_varm` did the same for a negative column stride (`mat.reverse_cols()`). Both `NanHandling` modes
  were affected, and `varm` also subtracted the mean of the mirrored row. The input rows were reversed to get a positive stride, but `out` and the
  `col_mean` argument were not. They are now reversed together with the input (#317).

- The complex `simd_abs_max` keeps a NaN in either part (#320). The unordered `re > im` select
  returned the finite imaginary magnitude when the real part was NaN, while a NaN imaginary part did
  return NaN. The generic `Complex<T>` SIMD path now also masks the real side, and the
  `ComplexImpl<f32>` / `ComplexImpl<f64>` scalar fallbacks test both parts before the comparison. No
  in-tree type reaches either path (native `c32` / `c64` go through the real coercion in `norm_max`),
  so no existing result changes. No performance claim: two mask ops per SIMD chunk on a path nothing
  in the tree reaches.

# t4a-faer 0.32.0 (tensor4all fork; with t4a-faer-traits 0.24.3)

Changes since `t4a-faer` 0.31.0 (tag `faer-v0.31.0`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`.

## Breaking: the `threadteam` pin moves to 0.5

This release requires `threadteam` 0.5 (0.5.1 or newer), not 0.4. `Par::Team` carries a `threadteam::TeamExec`, and two `threadteam` minors are two
distinct types, so a dependency tree that holds both 0.4 and 0.5 will not compile. If you name the pool or team types yourself, add `threadteam` at
the version this crate resolves rather than pinning it separately. Nothing else in the public API changed, and code that only calls `par()` or
passes a team it already obtained needs no edit. This is why the version is 0.32.0 and not a patch: `cargo` cannot see the break in a 0.x minor, so
this paragraph is the only place it is announced (#287).

## Correctness

- The owned dense storage no longer divides by zero for a zero-sized element type. `RawMatUnit::try_with_capacity` padded the row capacity to
  a multiple of `align / size`, which is a division by `size_of::<T>()` and a panic for `T` with no size: `Mat::<()>::with_capacity(1, 1)` panicked.
  A zero-sized element has a byte stride of 0 for every capacity, so the padding is skipped in that case (#286, #288).
- Fixing that made reachable a second, older defect on the same invariant: `DropMat` advances its column pointer in **bytes**, but the unwind
  guard in `init_with` and the column branch of `truncate` passed it an **element** count (`faer/src/mat/matown.rs:359`, `:545`), so an element
  whose alignment exceeds its size was dropped at a misaligned address. That one is undefined behaviour on 0.31.0 independently of zero-sized
  elements -- `#[repr(align(8))] struct S(u32)` reached it through `Mat::<S>::truncate` -- and both sites now pass
  `row_capacity * size_of::<T>()`, as the other two `DropMat` sites already did. Upstream `faer` carries both defects as well (#288).

No performance claim: one branch outside any inner loop and one multiply on the cleanup path. `cargo +nightly miri test -p t4a-faer --test
owned_capacity` is clean, and the two new tests in `faer/tests/owned_capacity.rs` fail before the change and pass after it.

# t4a-faer 0.31.0 (tensor4all fork; with t4a-faer-traits 0.24.3)

Changes since `t4a-faer` 0.30.0 (tag `faer-v0.30.0`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`. No public API change.

## Performance

- The partial-pivoting LU's leaf takes 8 columns for f64 (#276). At 1024 with 8 threads LU goes from 4.56 ms to
  3.37 ms against 3.40 ms for MKL, so the ratio moves from 1.34 to 0.99; at 4096 it is 0.55 to 0.66. At 512 the ratio
  is still 1.28: that cell is bound by the leaf's serial section, not by the trailing update, and this change does not
  move it.
- The same leaf is vectorised: scaling, the update and the next pivot search share one pass per column, and the row
  swaps are applied inside the trailing update per column chunk instead of as a separate pass (#276). The SIMD leaf
  produces the same pivots and the same factor entries as the scalar leaf, bit for bit, on random real matrices; that
  test is what makes the second implementation acceptable. **No performance figure is claimed for this part**: it
  landed after the run that produced the numbers above.
- The unit-lower triangular solve stages an aliased right-hand side, and stages only when a set receives 24 lines
  (#276). **This entry claims no figure.** Earlier versions of it quoted a Cholesky ratio of 0.60 against MKL at
  1024 with 8 threads, which cannot be attributed to this change: `Llt` solves its diagonal blocks through the
  non-unit lower solve (`faer/src/linalg/cholesky/ldlt/factor.rs:421`), while the staging is applied only inside
  `solve_unit_lower_triangular_in_place_imp` (`faer/src/linalg/triangular_solve.rs:673`). A column-major Cholesky
  ratio of about 0.58 against MKL is reproducible without the staging, so the improvement seen there has another
  cause or is a property of the baseline; the measurement that would settle it is tracked in #279.

## Correctness

- `faer_traits::math_utils::abs` returns the right modulus at both ends of the range (#274, #275). A nonzero subnormal
  `c32` or `c64` used to come back as 0 because the component squares underflowed, and a component at `f32::MAX`
  overflowed to `inf`; the two outer ranges are now scaled and the inner range is bit-unchanged, so ordinary inputs take
  the same arithmetic as before.
- Still open next to it, recorded in #275 and not fixed here: complex `sqrt` overflows where `re + |z|` is near the
  maximum, and `recip` returns 0 where `|z|^2` overflows.

# t4a-faer 0.30.0 (tensor4all fork; with t4a-faer-traits 0.24.2)

Changes since `t4a-faer` 0.29.0 (tag `faer-v0.29.0`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`. No public API change.

- `threadteam` 0.4.0: participants are placed by default, and the leader is placed before every section.

# t4a-faer 0.28.2 (tensor4all fork; with t4a-faer-traits 0.24.2)

Changes since `t4a-faer` 0.28.1 (tag `faer-v0.28.1`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`. No public API change.

## Performance and correctness

- `matmul_with_conj_uninit` now sends a one-row destination through the same `matvec` route as
  `matmul(Accum::Replace)` instead of the x86 AVX2 full GEMM kernel. The fresh path was 2.2x slower
  for `m = 1` and produced different last bits from the replace path; it is now at or above the
  replace path's speed and bitwise equal. The O(n) destination initialization is the only added
  work, and the destination's prior contents are still never read (#200, #201).

## Upstream

Codeberg `sarah-quinones/faer` `main` at `0ecd846d` does not contain `matmul_with_conj_uninit`, so
this defect cannot occur upstream and there is nothing to feed back. `n = 1` still takes the GEMM
path in this fork and is recorded in #200 as a separate decision.

# t4a-faer 0.27.1 (tensor4all fork; with t4a-faer-traits 0.24.2)

Changes since `t4a-faer` 0.27.0 (tag `faer-v0.27.0`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`. No public API change.

## Performance

- The blocked QR factors the next panel while the current block's trailing update runs, on a split
  team, when the per-step cost model says the overlap pays (#160, #165). Results match the
  sequential factorization (R, rank, Householder factors, Q R = A); scratch does not grow.

## Correctness

- Real Schur reordering: a swap the kernel rejects now leaves T and Q unchanged, and the 2x2
  standardization handles dlanv2's B = 0 case, which fixes a wrong eigenvector of the real EVD for a
  lower triangular 2x2 block such as [[2, 1], [-1, 0]] (#167).

# t4a-faer 0.27.0 (tensor4all fork; with t4a-faer-traits 0.24.2)

Changes since `t4a-faer` 0.26.0 (tag `faer-v0.26.0`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`.

## Breaking: threadteam 0.2 (#158)

The public API carries threadteam's types (`Par::Team(threadteam::TeamExec)`,
`ParShape::Team(_, threadteam::DispatchCosts)`), and the requirement is now `threadteam` 0.2. A crate
that builds its `Pool`/`Team` with threadteam 0.1 and lends it to faer must move to threadteam 0.2
together with this release; no faer signature changes otherwise. With threadteam 0.2, `with_team`
called repeatedly at one width reuses the threads of a cached pool instead of spawning and joining a
fresh set (#107).

## Correctness

- The values-only SVD no longer allocates on the heap: dqds takes its work arrays from the caller's
  `MemStack` (included in `svd_scratch`) and sorts without a heap buffer (#156, #157).

# t4a-faer 0.26.0 (tensor4all fork; with t4a-faer-traits 0.24.2)

Changes since `t4a-faer` 0.25.2 (tag `faer-v0.25.2`). Numbers are tensor4all/faer issues or PRs; each change has its row in `PATCHSET.md`.

## Breaking: threadteam is the only parallel route (#97)

`Par::Rayon(NonZeroUsize)`, `Par::rayon(nthreads)`, `ParShape::Rayon(NonZeroUsize)` and
`ParShape::rayon(nthreads)` are removed, together with the spindle path and the Rayon cost model.
`Par::Seq` and `Par::Team` remain. To migrate:

- a one-off parallel call: `faer::team::with_team(n, |par| { /* faer calls with par */ })` replaces
  `Par::rayon(n)`;
- repeated parallel work: build a `threadteam::Pool` and `Team` once and lend `Par::Team(..)` to each
  call, `par.reborrow()` for successive calls (see "parallelism" in `README.md`);
- a workspace query: pass `par.shape()` (or `ParShape::Seq`) where `ParShape::rayon(n)` was used.

A build without the `threadteam` feature has `Par::Seq` only.

## New

- `faer::linalg::matmul::matmul_with_conj_uninit` and `MatUninitMut`: a matrix product into
  `MaybeUninit<T>` storage, returned as an initialized `MatMut`; prior contents are never read
  (#136, requested upstream as sarah-quinones/faer-rs#269).

## Correctness

- Nonsymmetric EVD: the input is scaled into range as `?GEEV` does (#112); the eigenvector back
  substitution clamps relative to the eigenvalue, so residuals no longer grow with n (#112); the real
  Schur deflation-window sort always ends (#144); the 2 x 2 block solves of the real back
  substitution follow `?LALN2` (#145).
- SVD: the rotation path finishes when dqds does not converge (#110); a retained Ritz pair of the
  partial SVD carries its residual estimate through the restart (#108).
- LU: the full-pivoting search breaks ties by column then row, independent of the SIMD width (#105, #106).
- Products with a diagonal read the depth in either direction (#113).
- Sparse LU reports an exact zero pivot as `LuError::NumericSingular` in both backends (#132).
- Krylov solvers: the final residual is reported on `NoConvergence`, and BiCGSTAB stops at the last
  finite iterate after a breakdown (#133, #134).

## Parallelism and performance

- Every region runs at the widest width that pays, on a sub-team of that width (#91); the team
  dispatch cost is read from threadteam (#104).
- No heap allocation inside a parallel region (#111).
- Layout copies split along the destination's major dimension, first touch in parallel (#99).
- SVD: blocked bidiagonalization, dqds shift and a padded work copy (#52).

## Dependencies and toolchain

- `threadteam` 0.1.3 (#107 wait fix) and `t4a-private-gemm-x86` 0.1.27 (#113).
- MSRV is Rust 1.89 (`rust-version = "1.89.0"` in both crates).
- AVX-512 (`x86-v4`) no longer needs the nightly compiler but stays opt-in: enable the `x86-v4`
  feature (`nightly` is kept as its old name).
- `t4a-faer-traits` 0.24.2 only adds `rust-version`.

# 0.24
- add missing scratch space functions for matrix-free eigen/svd solvers
- allow sparse-dense/dense-sparse matmuls to accept both CSC and CSR matrices
- add for-each and triangular solve helpers
- fix uninit read in AMD ordering
- remove serde support
- fix wrong strides in MatMut::from_row_major_slice_with_stride_mut

# 0.23
- generalized eigendecomposition
- self adjoint matrix-free eigensolver
- matrix-free svd solver
- better multithreaded perf

# 0.22
- accelerated matrix multiply backend on `x86_64` targets.
- accelerated column pivoted qr factorization
- accelerated matrix multiply for non primitive (and `Complex<Primitive>`) types.
- implemented an extended precision simd floating point type (exported as `fx128`, complex number as `cxf128`).
- make dense unpivoted qr rank revealing
- removed lblt regularization
- implemented `FromIterator` for `Col` and `Row`.
- stabilized matrix-free solvers.
- implemented matrix-free krylov-schur eigensolver.
- renamed bunch-kaufman to lblt.
- implemented pivoting strategies for the LBLT factorization
- implemented pivoted LLT/LDLT

# 0.20 - 0.21
- Project refactor

# 0.19
- Support matrix-scalar multiplication/division without the `Scale` wrapper for `f32`/`f64`.
- Implemented conjugate gradient, BiCGSTAB, and LSMR iterative solvers (currently gated by the `unstable` feature).
- Implemented Hermitian matrix pseudoinverse implementation. Thanks @lishen_ for the contribution.
- Implemented column and row mean and variance in `faer::stats`.
- Added more iterator and parallel iterator functions (`MatRef::[col|row]_partition`, `MatRef::par_[col|row]_partition`, etc.).
- Added `full` and `zeros` constructors to owned Col, Row, and Matrix ([issue-125](https://github.com/sarah-ek/faer-rs/issues/125)).
- Added `shape` function to return both the row and the column count of a matrix.
- Added several missing associated functions from the mut and owning variants of matrices.
- Implemented `core::iter::{Sum, Product}` for `c32` and `c64`.
- Sparse Cholesky can now be used with user-provided permutations.
- Simplified matrix constructors, adding a variant with a `_generic` prefix for the old behavior.
- LDLT and Bunch-Kaufman decompositions now stores the diagonal blocks instead of their inverses. This helps avoid infinities and NaNs when dealing with singular matrices.
- Integrated `nano-gemm` as a backend for small matrix multiplication.
- Significant performance improvements for small LLT and LDLT decompositions.

# 0.18
- Refactored the project so that `faer` contains all the core and decomposition implementations. `faer-{core,cholesky,lu,qr,svd,evd,sparse}` are now deprecated and will no longer be updated.
- Improved the multithreaded performance of the Eigenvalue decomposition for large matrices.
- Decomposition solve functions now accept column vectors as well as matrices.
- Implemented the L1 norm, and the squared L2 norm.
- Implemented conversions from sparse to dense matrices, by calling `mat.to_dense()`.
- Sparse matrices now support duplicated entries. Note that `faer` will not add duplicated entries to a matrix unless the opposite is explicitly mentioned in the function documentation. `faer` also will deduplicate entries when created with `Sparse{Col,Row}Mat::try_new_from_indices` and other similar functions.
- Implemented conversions from unsorted to sorted sparse matrices by calling `mat.to_sorted()` (or `mat.sort_indices()` for owned matrices).
- Implemented `{Col,Row}::try_as_slice[_mut]` functions that return data as a slice if it is contiguous.
- Implemented `.for_each_with_index` and `.map_with_index` for the matrix zipping API, which passes the matrix row and column indices as well as the values.
- Added `rand` support for randomly generating matrices in the `faer::stats` module, as well as for `faer::complex_native::{c32,c64}`.
- Implemented a pseudoinverse helper for the high level SVD and thin SVD decompositions.

# 0.17
- Implemented sparse matrix arithmetic operators (other than sparse-sparse matrix multiplication), and added mutable sparse views as well as owning sparse matrix containers.
- Implemented `try_from_triplets` for sparse matrices.
- Re-exported subcrates in `faer::modules`.
- Improved performance of the SVD decomposition for small matrices.
- Implemented `col!`, `row!` and `concat!` macros. Thanks @DeliciousHair for the contribution.
- Implemented more `c32/c64` operations. Thanks @edyounis for the contribution.
- Implemented the Kronecker product in `faer_core`. Thanks @edyounis for the contribution.
- Implemented (de)serialization of `Mat`. Thanks @cramt for the contribution.

# 0.16
- Implemented the index operator for row and column structures. Thanks @DeliciousHair for the contribution.
- Exposed a few sparse matrix operations in the high level API.
- Implemented sparse LU and QR, and exposed sparse decompositions in the high level API.
- Better assertion error messages in no_std mode.

# 0.15
- Implemented initial API of `Row`/`RowRef`/`RowMut` and `Col`/`ColRef`/`ColMut` structs for handling matrices with a single row or column.
- Implemented `[Mat|Col|Row]::norm_l2` and `[Mat|Col|Row]::norm_max` for computing the L2 norm of a matrix or its maximum absolute value.
- Fixed several bugs in the eigenvalue decompositions. Special thanks to @AlexMath for tracking down the errors.
- Updated `zipped!` macro API, which now requires a matching `unzipped!` for matching the closure arguments.
- Removed the limitation on the number of matrices that can be passed to `zipped!`.
- Added a `zipped!(...).map(|unzipped!(...)| { ... })` API to allow mapping a zipped pack of matrices and returns the result as a matrix.
- Updated `polars` dependency to 0.34.
- Speed improvements for complex matrix multiplication on AMD cpus.
- New SIMD functions in the Entity trait for aligned loads and stores.
- Renamed multiple methods such as `MatMut::transpose` to `MatMut::transpose_mut`.

# 0.14
- Implemented sparse data structures in `faer_core::sparse`.
- Implemented sparse Cholesky decompositions, simplicial and supernodal. Only the low level API is currently exposed in `faer-sparse`.
- Implemented dynamic regularization for the Bunch-Kaufman Cholesky decomposition.
- Implemented diagonal wrappers that can be used to interpret a matrix as a diagonal matrix, using `{MatRef,MatMut}::diagonal` and `{MatRef,MatMut}::column_vector_as_diagonal`.
- Implemented matrix multiplication syntax sugar for diagonal wrappers, and permutation matrices.
- Implemented `compute_thin_r` and `compute_thin_q` in `faer::solvers::{Qr,ColPivQr}`.
- Implemented initial SIMD support for aarch64.

# 0.13
- Implemented the Bunch-Kaufman Cholesky decomposition for hermitian indefinite matrices.
- Implemented dynamic regularization for the diagonal LDLT.
- Support conversions involving complex values using `IntoFaerComplex`, `IntoNalgebraComplex` and `IntoNdarrayComplex`.
- Refactored the Entity trait for better ergonomics.
- `faer` scalar traits are now prefixed with `faer_` to avoid conflicts with standard library and popular library traits.
- `no_std` and `no_rayon` are now supported, with the optional features `std` and `rayon` (enabled by default).
- Performance improvements in the eigenvalue decomposition and thin matrix multiplication.

# 0.12
- Implemented matrix chunked iterators and parallel chunked iterators.
- Renamed `{Mat,MatMut}::fill_with_zero` to `fill_zeros`
- Renamed `{Mat,MatMut}::fill_with_constant` to `fill`
- More ergonomic `polars` api.
- Refactored Entity and ComplexField SIMD api.
- Switched from DynStack/GlobalMemBuffer to PodStack/GlobalPodBuffer.
- Fixed usize overflow bug in eigenvalue decomposition.

# 0.11
- High level api implemented in `faer`.
- Renamed `Mat::with_dims` to `Mat::from_fn`.
- Renamed `{Mat,MatMut}::set_zeros` to `fill_with_zero`.
- Renamed `{Mat,MatMut}::set_constant` to `fill_with_constant`.

# 0.10
- Performance improvements for small matrices.
- Simpler SVD/EVD API for fixed precision floating point types.
- Simpler math operators (+, -, *). Thanks @geo-ant and @DJDuque.
- More robust pivoted decompositions for rank deficient matrices.
- Better overflow/underflow handling in matrix decompositions, as well as non finite inputs.
- Provide control over global parallelism settings in `faer-core`.
- Various bug fixes for complex number handling.

# 0.9
- Implement the non Hermitian eigenvalue decomposition.
- Improve performance of matrix multiplication.
- Improve performance of LU decomposition with partial pivoting.

# 0.8
- Refactor the core traits for better SIMD support for non native types, using a structure-of-arrays layout.
- Implement the Hermitian eigenvalue decomposition.

# 0.7
- Add `to_owned` function for converting a `MatRef/MatMut` to a `Mat`. Thanks @Tastaturtaste
- Allow comparison of conjugated matrices
- Performance improvements for `f32`, `c32`, and `c64`
- Performance improvements for small/medium matrix decompositions
- Refactor the `ComplexField` trait to allow for non `Copy` types. Note that types other than `f32`, `f64`, `c32`, `c64` are not yet supported.

# 0.6
- Start keeping track of changes.
- Complex SVD support.
- Improve performance for thin SVD.
- Fixed an edge case in complex Householder computation where the input vector is all zeros.


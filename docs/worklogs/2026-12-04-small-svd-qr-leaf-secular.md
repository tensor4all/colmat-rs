# Small-n thin SVD: the QR leaf's rotations and the merge's secular sums (colmat-rs#271)

Issue: [tensor4all/colmat-rs#271](https://github.com/tensor4all/colmat-rs/issues/271), which absorbs
#276. It covers f64 thin `svd(A)` at n = 32/64 behind OpenBLAS and at n = 96/128 behind PureBLAS, on
Zen 4/Zen 5.

## Where the time is

A per-stage pass over `svd_imp` and the bidiagonal SVD used temporary timers, removed before the
change. Thin U and V, f64, one thread, on the development host (Apple M1, shared, not pinned), us:

| n | call | bidiag | bidiagonal SVD | of which QR leaf | merge roots | vectors | merge products | apply U+V |
|---|---|---|---|---|---|---|---|---|
| 32 | 86 | 19 | 72 | 72 | - | - | - | 9 |
| 64 | 356 | 67 | 230 | 123 | 63 | 14 | 19 | 60 |
| 96 | 843 | 180 | 496 | 138 | 207 | 46 | 73 | 163 |
| 128 | 1630 | 390 | 888 | 250 | 356 | 78 | 157 | 346 |

The bidiagonal SVD is most of the call at every size. Below `recursion_threshold` (40), n = 32 runs
one implicit QR (`bidiag_svd::qr_algorithm`) over the whole bidiagonal. That is 60 sweeps of about 20
rotations each, about two sweeps per singular value, so the sweep count is ordinary. Turning the U/V
rotation updates off removed 23 of the leaf's 72 us. The rest, about 40 ns per chase step, is the
scalar chase. Each step makes two rotations, each computed from the one before, so the step's latency
is the cost. Above the threshold, the merge's secular-equation root finder evaluates the equation over
every pole about 18 times per root (about 1150 pole terms per root at n = 64). That costs about 0.85 ns
per term, the throughput of its two divisions.

## Decisions

- **The chase builds its rotations without scaling inside a safe range** (`sweep_givens`, the
  unscaled-range idea of LAPACK `dlartg`; no LAPACK code is ported). It forms
  `r = sqrt(p^2 + q^2)`, `c = p / r`, `s = -q / r` when both arguments lie in
  `(sqrt(min_positive), sqrt(max_positive / 2))` for native f32/f64, and uses `make_givens` for any
  other input. The rotation and sign convention are `make_givens`'s (`r > 0`), not `dlartg`'s. `make_givens` is a quotient, `sqrt(1 + t^2)` and a reciprocal in a row, behind a
  `|p| > |q|` branch the chase cannot predict. Only the two rotations of the shifted sweep change. The
  2x2 block, the zero-diagonal chase and the rest of the crate keep `make_givens`. The QR leaf went
  from 72 to 49 us at n = 32 with the same 60 sweeps. That is more than the shorter chain alone
  explains, so the removed branch was probably mispredicting. Singular values and vectors of
  sizes that reach the QR leaf change in the last bits.
- **The secular sums run in SIMD lanes for native f32/f64** (`secular_sum_native`, called by
  `secular_eq` and `batch_secular_eq`). Each term is formed exactly as in the scalar loops. Only the
  order of the additions changes: one partial sum per lane, two vectors per step, then the lanes, then
  the tail, and the leading `1` is added last. Root finding at n = 64/96/128 went from 62/207/356 us
  to 41/130/205 us. The root finder itself is unchanged. Other `RealField` types keep the scalar loops.
- **Rejected: holding each sweep's U/V rotations and applying them with the tridiagonal EVD's strip
  kernel** (`apply_rotation_sequence`, bit-identical, #234). The QR leaf at n = 32 went from 72 to
  84 us with chunks of 8 rotations, and to 87 us with the whole sweep applied after the chase. The
  probable cause: applying a rotation as soon as it is made puts its vector work in the idle
  issue slots of the latency-bound chase, and the chunked form takes it out of them. Not kept.
- **Not changed: `recursion_threshold` (40).** On this host, with both changes, a leaf of 16-32 is
  faster than 40: n = 32 85 -> 76 us, n = 64 340 -> 313 us, n = 96 flat. On `main` the same scan
  already gave n = 64 363 -> 342 us. The default was chosen on Zen 5 (`2026-11-12-svd-dc-threshold.md`:
  n = 32 is 11% slower on the recursion there), and the issue's triage declines a retune from one host.
  The scan is a lead for the Zen measurement, not a result.

## Verification conclusions and constraints

- Paired with `origin/main` `dcd94124` on the development host. The upstream revision was not
  measured. Thin `svd` with U and V, `Par::Seq`, dense column-major input, 5 interleaved rounds
  per binary, ratio of the minima (the medians agree within 0.01; between rounds the per-cell medians
  moved by less than 1.5% outside one disturbed round at f64 n = 32):

  | n | f64 | f32 | c64 | c32 |
  |---|---|---|---|---|
  | 32 | 0.875 | 0.841 | 0.928 | 0.914 |
  | 64 | 0.879 | 0.849 | 0.929 | 0.911 |
  | 96 | 0.870 | 0.853 | 0.932 | 0.921 |
  | 128 | 0.881 | 0.844 | 0.949 | 0.942 |
  | 256 | 0.918 | 0.876 | 0.968 | 0.950 |

  f64 thin SVD at n = 32/64/96/128 is 74.0/317.0/730.1/1434.0 us against 84.5/360.6/839.6/1627.0.
  The complex types gain less because their bidiagonalisation and Householder applies are a larger
  share of the call, and neither change touches those stages.
- Not measured: Zen 4/Zen 5, OpenBLAS or PureBLAS (the issue's acceptance yardsticks), the campaign
  acceptance arm, and team widths above one. Neither change adds a parallel region or touches
  the D&C's team split. The SIMD width there is AVX2's four f64 lanes against NEON's two, so the
  secular gain on x86 is expected to be larger, but that is not measured. The acceptance criteria of
  #271 (at or below OpenBLAS at 1/4/8T, at or below PureBLAS at 1T for n = 96/128) remain open until
  the campaign runs.
- Tests: `bidiag_svd::tests::secular_sum_simd` (SIMD vs scalar sums for f32/f64, lengths 0..=37,
  both term forms, near a pole and away from it, an infinite term at a pole, `None` for `fx128`),
  `sweep_givens_rotation` (agrees with `make_givens` to 4 eps for arguments of 1e-6 to 1e6 in
  magnitude, stays finite just inside both ends of the direct range, and is `make_givens` bit for
  bit at zero, infinite, below-range and above-range arguments, NaN propagating), and `qr_leaf_small` (the
  n = 32 QR leaf on a graded and a random bidiagonal: reconstruction, orthogonality, order, f32/f64).
  The SVD unit suite and the ignored LAPACK SVD validation families pass.
- Remaining leads, not measured: the singular-vector construction of the merge (`compute_singular_vectors`,
  46 us at n = 96, four divisions per entry) and `perturb_col0` are also division-bound. The merge's
  products multiply the dense blocks without using the deflation structure.

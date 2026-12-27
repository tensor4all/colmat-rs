# Direct column split for a one-reflector Householder apply

## Decisions

- A caller that factors its panel one reflector at a time (tlinalg's compact QR,
  tensor4all/tlinalg-rs#143: 256 updates of at most `4096 x 15` per `4096 x 256` matrix) reached the
  block apply with `N == 1`. On one thread it took the SIMD rank-one kernel; on a team, once the
  update paid for a section, it took the compact-WY path: a `1 x K` temporary, two products and a
  `1 x 1` triangular solve in every column task. Each column task now runs the sequential kernel on
  its own columns: `y = c^T conj(v)`, `c -= v y / tau`. For one reflector the triangular solve is
  the division by `tau`, so nothing else is left of the WY form.
- The width comes from the measured rank-one rate over the `K` columns, without the per-task term
  of `par_width`: that term prices the task setup this route no longer has. It minimises dispatch
  cost plus the *largest* share, `ceil(K / w)` columns, so 15 columns take 8 tasks, not 9 to 14.
  Whether a width pays (`PAYS`) is unchanged, and `max_region_width` bounds it because a panel opens
  a section per reflector. From the cost tables, `4096 x 15` f64 on eight participants gets 8
  tasks on both x86-64 rows.
- Unchanged: `N > 1`; operands without contiguous columns; and a basis of at least 1 MiB that
  qualifies for the row split (tensor4all/colmat-rs#40), where column tasks would each read all of `v`.
- The row-split check runs before the capped column width and against the task count the generic
  path derives for one section: a team whose cheap width lies above `max_region_width` still
  row-splits, so a finite `2^1023` input stays finite instead of overflowing in the direct kernel
  (tensor4all/colmat-rs#497).
- The kernel is still one column at a time, so sequential results keep their bits. A four-column
  kernel (`apply_reflector_small`) exists, has no conjugated form and would change them; it is a
  separate experiment.
- colmat's own recursive QR rarely has a one-reflector block to apply (its leaf is the unblocked
  two-column panel), so this is not expected to move `qr_in_place`.

## Verification conclusions and constraints

- On a team the `N == 1` result now has the bits of the sequential kernel at every width. The bits
  differ from the previous team result, by rounding.
- Exact-arithmetic tests cover f32, f64, c32 and c64, both conjugations and both entry points.
  Level-2 panels on a team of eight, 1024 and 4096 by 256 in f64 and c64, give residuals up to
  1.0e-15 and orthogonality up to 1.5e-14 (2-norms).
- **No timing is claimed.** Open: panel and whole call of tensor4all/tlinalg-rs#143 against
  the parent revision, on a quiet host. Upstream was not measured.
- The rank-one kernel returns early when the target has no rows below the head, so a `1 x 1`
  reflector with a finite `tau` is not applied sequentially, while the generic path applies it. The
  QR codes never form one (`tau` is infinite for an empty tail). Same gate as before for `m < 2`: a
  team takes the generic path only where `par_width` pays for the update at the rank-one rate.
- The direct kernel still sums the tail before folding in the head, so a finite extreme-scale input
  on a basis that does not qualify for the row split (under 1 MiB, or `m < 4K`) can still overflow
  to `-inf`; the generic route has the same ordering. Folding the head into the accumulator first
  would change sequential bits and is left as a separate change.

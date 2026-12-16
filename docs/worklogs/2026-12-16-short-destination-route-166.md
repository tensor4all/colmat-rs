# Short-destination tile route in the cost model (#166)

## Decisions

- Move the team GEMM route decision to `utils/cost.rs`: `gemm_tile_route(m, estimate)` takes the
  balanced tile route for products within `TILED_CEILING` and also for destinations at most
  `SHORT_DESTINATION_MAX_ROWS = 128` rows tall, even when their depth puts the serial estimate
  above the ceiling. `utils/team.rs` calls that one rule; it no longer owns the ceiling constant.
- The 128-row cap is the measured boundary of the tall-skinny work
  (`docs/worklogs/2026-11-11-faer-71-tall-skinny-reslab.md`): at eight threads `M x 240 x 4096`
  won through `M = 128`, `256^3` gained at most 1.18x, and `512^3` / `4096x64x64` lost. A short
  destination cannot give the whole-product kernel's job grid enough row bands, so it must stay
  on the tile route (one sequential kernel call per tile) rather than the blocked whole-product
  route.
- The ceiling stays exactly 8 ms of serial time (the measured cache-aliasing window of
  `docs/worklogs/2026-11-21-gemm-team-tile-split.md`); the new predicate only overrides it for
  short destinations. No new rate constant or unmeasured claim is introduced.

## Verification conclusions and constraints

- Exact unit test `utils::cost::tests::gemm_tile_route_boundaries` pins the ceiling (`<=` at
  8 ms, one nanosecond above falls to the tall-destination rule), the row boundary (128 rows is
  short, 129 is not), and both constants.
- This step changes no cost rate and makes no new timing measurement. Acceptance on the
  reproduction cell (fbench `gemm` f64/c64 `16x240x4096`, C/F, 1/4/8T, evo, boost off, against
  OpenBLAS) remains for the bench lead; quiet-host timing and multi-CCD validation are unverified.

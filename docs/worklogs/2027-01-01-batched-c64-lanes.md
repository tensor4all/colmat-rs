# A batch of c64 64^3 products that loses scaling at 8 threads

The row: `gemm_batched_n64_b16`, c64, overwrite, 8 threads, 1.13-1.16 slower after
tensor4all/tcontract-rs#305 moved it from tcontract's packed driver to colmat.

## Decisions

- No change in colmat or `t4a-private-gemm-x86`. The two sides of the row use different schedules, and the
  schedule is chosen in tcontract. The packed driver puts items on lanes (`packed_auto`,
  `tcontract-exec/src/batch.rs:667`). For colmat, `faer_auto` (same file, `:604`, returning at `:619`) takes one
  item at a time on the whole team whenever one item alone can use a team, so `strategy/faer.rs:436` opens 16
  team sections per call. Several lanes never work on different items there.
- Rejected, shared packing memory: a tile is a sequential kernel call (`utils/team.rs:842`) whose pack memory is
  thread-local (`t4a-private-gemm-x86` 0.1.34, `lib.rs:3488`); the tile route does not use the job tables.
- Rejected, cache or memory bandwidth as a limit of n = 64: eight one-thread processes run as fast as one.
- Rejected, another tile grid: 1x8, 2x4, 4x2 and 8x1 are within about 2% of each other (medians, one
  disturbed 8x1 chunk excepted), and the tiles of a grid run on one thread cost at most about 2% more than the whole product.

## Verification conclusions and constraints

Medians in ns per item on a Ryzen AI 9 HX 470 (eight equal cores on one L3), with colmat 0.37.1, kernel 0.1.34,
threadteam 0.7.4 and tcontract-rs c1128cbe, the same plan and team, and only the batch strategy forced:

| threads | items on lanes | one item on the team (`Auto`) | packed driver |
| ---: | ---: | ---: | ---: |
| 1 | 43413 | 43307 | 57979 |
| 4 | 10513 | 11309 | 12106 |
| 8 | 5335-5351 | 6494-6538 | 6143-6165 |

- On lanes colmat scales to 8 threads without a measurable loss. An empty team section costs about 960 ns at
  8 threads, which is most of the 1160 ns per item that the other schedule loses.
- At 8 threads lanes also win for 16 items of n = 32 (880 against 2304) and n = 128 (43378 against 53732) and
  for 64 items of n = 64 (5636 against 8374). The team wins when the items do not fill the lanes: 12 items
  (6500 against 7109), 9 and 4. A rule has to compare `ceil(items / lanes)` item times plus one dispatch
  with `items` team products plus one dispatch each.
- The excess at 64 items is larger than the dispatch cost. Operands moving between the cores' caches would
  explain it; that is a hypothesis, not measured.
- Limits: boost was on and other jobs shared the host. The 8-thread runs started on idle cores, but the check
  after the run found other load in all four chunks; they agree within about 1%. Only overwrite with plain
  operands was run. The separate processes and the lane schedule have not been run on the host of the
  original row. No upstream revision was measured.

Evidence: [probe and raw output](evidence/2027-01-01-batched-c64-lanes/). The probe's path dependencies expect
a tcontract-rs checkout at c1128cbe.

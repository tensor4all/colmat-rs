# faer-086: full pivoting LU keeps the larger row when equal entries fall into different accumulators

**What happens:** of two equal largest entries in a column, `full_piv_lu` takes the lower one, not the first one that faer's own scalar search takes.
**Which input:** a zero 64 x 64 `f64` matrix with two equal entries in column 0, for example in rows 8 and 16.
**Which version:** `faer` 0.24.4, the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
cargo run --locked
```

The program prints the expected and the actual value, and exits with status 1 when the defect shows. Output with `faer` 0.24.4:

```text
224 zero 64 x 64 matrices with two equal entries in column 0
pivot is not the smaller row: expected 0  actual 48
first case: rows 8 and 16, expected pivot row 8  actual 16

WRONG
```

The factorization is still valid; only the promised order of ties is broken. Which pairs fail depends on the lane count. The run was on AVX2 (4 lanes).

## Cause

Line numbers are those of 0.24.4.

- The SIMD search of a column runs four accumulators, three in the variant that also updates the column. At the end they are merged by `best_score` with a strict `>` (`src/linalg/lu/full_pivoting/factor.rs:31`, called at `:104-107` and `:143-145`). On a tie the accumulator merged first wins, even when it holds the larger row.

## How the fork fixed it

`best_score` also takes the other accumulator when the scores are equal and its row is smaller (`faer/tests/full_piv_lu_row_major_no_copy.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux: `faer` 0.24.4 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/faer#342 (`828fd9e4`).
* Fork issue: tensor4all/faer#314. faer-001 is the tie between lanes in `reduce_2d`. The rows here differ by a multiple of 8 and share a lane for up to 8 lanes, so the fix of faer-001 does not cover them.

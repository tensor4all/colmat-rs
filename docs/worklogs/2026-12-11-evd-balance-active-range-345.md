# EVD balancing and the active range (colmat-rs#345, PR 2)

## Decisions
- `EvdParams::balance` and `SchurDecompParams::balance` (default and auto value
  `BalanceJob::None`, so no existing result moves). The drivers balance after the
  `geev_scaling` range scaling, as `?GEEV`/`?GEES` call `?GEBAL` after `?LASCL`.
- The Hessenberg reduction, the reflector accumulation and the QR iteration run on
  the submatrix view `lo..hi` of the balanced matrix (a private `active_block_schur`
  helper); `hessenberg_in_place` and `hessenberg_schur_*` keep their signatures. The
  Schur vectors are the identity outside the block; the rows and columns outside it
  get `?HSEQR`'s `wantt` update (`H[..lo, lo..hi] Q`, `Qᴴ H[lo..hi, hi..]`), only
  when `Z` or the eigenvectors need the whole Schur form.
- Eigenvectors: `U = Z X` is formed blockwise (rows outside the block are those of
  `X`), then `?GEBAK`'s back-transform (`P D x` right, `P D⁻¹ y` left), then the
  existing unit-2-norm normalization. With `None` the code path is the old single
  product over the whole matrix.
- The Schur drivers accept `None` and `Permute` and **panic** on `Scale`/`Both`
  (a diagonal scaling is not a unitary similarity, so `Z` would not be unitary). A
  panic rather than an error because the job is a static parameter choice, like a
  dimension mismatch, and `EvdError` has no variant for it; no error variant added.
- The permutation search of the public `balance_in_place_with` rescans the active
  rows and columns after each isolation, which is O(n³) on some triangular inputs
  (a lower bidiagonal matrix: 32.5 n² entry reads at n = 256, growing linearly in
  n). The drivers use a private `balance_counted` instead: off-diagonal nonzero
  counts per row and column, decremented as indices leave the range, so the search
  is O(n²) worst case. It produces the same matrix, permutation, scaling and range
  bit for bit (unit test against the scan on random sparse, permuted triangular and
  bidiagonal inputs, all four jobs). The public function is left as it was.

## Verification conclusions and constraints
- O(n²) is shown by counts, not time: a test-only per-thread counter records the
  elementary steps of the permutation search and the cells handed to the dense
  kernels. With `Permute` on a permuted dense upper triangular or a lower bidiagonal
  input, n = 32..256: ≤ 9 n² search steps (6.50 n² measured), 0 dense-kernel
  cells (with `None`: n² cells handed to the n³ kernels).
- With eigenvectors requested, the back substitution on a dense triangular Schur form
  stays O(n³) (as `?TREVC`); the O(n²) statement is for eigenvalues, and for the
  Schur form with or without `Z`.
- Not timed; the authoritative measurement is the `eig-structured` regime
  (colmat-benchmark #219).

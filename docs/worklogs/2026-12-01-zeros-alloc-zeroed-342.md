# `Mat::zeros` from `alloc_zeroed` (colmat-rs#342)

## Decisions

- `Mat::zeros` for the native scalars (the `IS_NATIVE_*` branch of #307)
  allocates with `alloc::alloc::alloc_zeroed` instead of `alloc` followed by
  `write_bytes`. Every element is still `+0.0`, row padding included. The point
  is residency, not speed: a large zero buffer comes from fresh pages (glibc
  serves requests above its mmap threshold, at most 32 MiB, with `mmap`, and
  `calloc` skips the clear for them), so pages nobody writes never become
  resident. The motivating downstream case keeps a dense `m x m` Schur
  complement from `Mat::zeros` and writes, factors and solves only its lower
  triangle; at `m = 10121` the whole 819 MB became resident, half of it zeros
  that were never read.
- std's `System::alloc_zeroed` calls `calloc` only when the alignment is at most
  `MIN_ALIGN` (16 on x86_64 and aarch64). Above that it allocates aligned memory
  and writes the zeros itself, and the native scalars' buffers are 64-byte
  aligned (`align_for`). So the zeroed path asks for `size + align - A` bytes at
  `A = align_of::<usize>()` (at most `MIN_ALIGN` on every target), aligns the
  pointer up inside that allocation, and stores the offset to the allocation's
  start next to its layout (`alloc_offset` in `RawMatUnit` / `RawMat`). `Drop`
  frees `ptr - alloc_offset` with the stored layout. Every other allocation
  keeps `alloc` at the full alignment and an offset of 0, so the cost for them
  is one `usize` per matrix and a subtraction of zero in `Drop`.
- The over-allocation is taken only for buffers of at least 128 KiB
  (`ZEROED_OVERALLOC_MIN_BYTES`, glibc's default mmap threshold). A smaller
  buffer comes from the allocator's heap, where `calloc` writes the zeros anyway,
  so the extra bytes would buy nothing (a 1 x 1 `f64` zero matrix would take 120
  bytes instead of 64); it uses `alloc_zeroed` at the full alignment, which on
  the default allocator is the allocation plus zero fill main already did. The
  cost above the threshold is at most 56 bytes in 128 KiB. glibc raises its mmap
  threshold up to 32 MiB after freeing mmapped chunks, so buffers between
  128 KiB and that may still come from the heap; they keep the over-allocation,
  which is harmless there.
- Rejected: plain `alloc_zeroed` at the 64-byte alignment. It is lazy under
  mimalloc or jemalloc as the global allocator, but with the default allocator
  it writes every byte, which is what #307 already did.
- Rejected: lowering the alignment of zeroed matrices to 16. Kernels and the
  row padding assume the alignment `align_for` gives.
- Under mimalloc or jemalloc, whose aligned `alloc_zeroed` is already lazy, the
  over-allocation above the threshold buys nothing either; it is kept because
  the crate cannot tell which global allocator is linked.
- Behaviour change: the page faults that `Mat::zeros` used to take up front,
  on the calling thread, now happen at the first write to each page. For a
  matrix filled by a parallel kernel (a product into `zeros`, a factorization on
  a team) the faults happen inside the threaded region, and first-touch NUMA
  placement follows the writing threads instead of the caller.

## Verification conclusions and constraints

- `faer/tests/zeros_dealloc_layout.rs` (every target, its own process): a
  global allocator wrapping `System` records every allocation of 16 KiB or more
  and checks that each is freed with exactly the pointer and layout it was
  allocated with; a mismatched free is counted and leaked instead of passed on.
  For f32/f64/c32/c64 at shapes on both sides of the 128 KiB threshold it checks
  the path taken (small alignment with the pointer aligned up, or a plain
  allocation at 64), then drop, `into_shape`, `truncate`/regrow and `reserve`.
  On glibc the 4096 x 4096 matrices sit 48 bytes into their allocation, so the
  frees go through a realigned pointer. With the `alloc_offset` subtraction
  removed from `Drop`, the test fails.
- `faer/tests/zeros_lazy_pages.rs` (Linux only, its own process): on this
  branch `Mat::<f64>::zeros(4096, 4096)` raises `VmRSS` by under 4 MiB before
  any write (the issue's observable). Then a 128 MiB `Mat::<f64>::zeros`
  writing a lower-trapezoidal half (column `j`, rows `j * m / n..m`) makes
  resident exactly the pages that hold it (within 4 MiB), and writing the rest
  makes the whole 128 MiB resident. The columns span 16 base pages (8192 x 2048
  with 4 KiB pages, 131072 x 128 with 64 KiB pages), so the page rounding at the
  ends of each column's written part stays near the same fraction (0.59 of the
  buffer) for any page size. On `main` (f79457c5) the first assertion fails
  with 131080 KiB.
- The test returns early, with a message, when `MALLOC_PERTURB_` is set (glibc's
  `calloc` then writes every page) or `prctl(PR_SET_THP_DISABLE)` fails (e.g.
  in a seccomp or gVisor sandbox). It still assumes an allocator that serves a
  128 MiB `calloc` from fresh pages: glibc does (musl was not checked); ASan,
  Valgrind or a preloaded junk-filling allocator do not.
- The test disables transparent huge pages for its process
  (`prctl(PR_SET_THP_DISABLE)`). With THP set to `always` (x86_64 laptop,
  kernel 7.3), writing only the lower triangle made the whole matrix resident
  again (131532 KiB of 131072), because every 2 MiB of a column-major matrix
  holds part of that triangle. A triangle-only caller sees the saving only with
  THP off for its process or `madvise(MADV_NOHUGEPAGE)` on the buffer. The
  write-free part (a zero matrix that is not touched) holds with THP on as well.
- At page granularity the lower triangle of a 4096 x 4096 `f64` matrix is 0.67
  of the buffer, not 0.5: a column is 32 KiB (8 pages) and the triangle starts
  partway into each column's pages, so only a third stays off RSS. The fraction
  tends to one half as columns get longer (about 0.55 at `m = 10121` with 4 KiB
  pages), and with 64 KiB pages a 4096-row `f64` column fits in one page, so a
  triangle-only writer saves nothing there.
- `test_zeros_storage` (f32/f64/c32/c64, shapes with zero, one and padded
  dimensions) checks the alignment, the zero padding, and every path that frees
  or moves the buffer: drop, `into_shape`, `truncate` then regrowth inside the
  capacity, and `reserve` into a plain allocation. It includes a buffer just
  below and just above the 128 KiB threshold and asserts which path each took
  (the stored layout's alignment and size); those two read only sampled
  entries, since an element-by-element pass over 128 KiB took more than 17 CPU
  minutes under Miri. It passed under Miri on an
  x86_64 host; it is not added to `scripts/miri-colmat-tests.txt`, whose entries
  must have passed on aarch64.
- Not verified: other global allocators, non-glibc targets, and Windows, where
  `alloc_zeroed` at a small alignment is `HeapAlloc` with `HEAP_ZERO_MEMORY`.
  The values are correct on any allocator; only the residency claim is
  glibc-specific. No benchmark-campaign measurement: the change targets peak
  memory, not time.

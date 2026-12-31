# Placement-sensitive complex rank-one update (tlinalg-rs#173)

## Decisions

- The evo2 release check of tlinalg-rs#173 against tlinalg 0.17.1 (separate binaries) reported one-lane
  `compact_factor` 4.6 % slower for `c64` 512x64 and 2.5 % for 4096x256, with `f64` unchanged. One lane
  runs the same tlinalg panel code in both versions, and both link this kernel with the same machine code.
- The kernel is about 27 % of the `c64` 512x64 call (sampled); the AVX-512 `gemm` kernels of the trailing
  update are about 60 %. Its update loop was one vector per iteration, 40 bytes on AVX2. When the kernel
  starts at 48 modulo 64 the loop crosses a 64-byte line.
- Four vectors per iteration for complex types. The update is elementwise, so the bits stay the same.
- The first version also unrolled the real loop. `f64` 512x64 was then about 1 % slower in two of three
  links, and the real loop had shown no placement effect, so real types keep it.
- Rejected as causes: the colmat 0.37.0 to 0.37.1 bump (no change on this path) and the workspace address
  (same page offset in both binaries; a sweep over a page moved `c64` 512x64 by less than 0.1 %).

## Verification conclusions and constraints

- Development evidence only, x86_64 Linux (evo, Ryzen AI 9 HX 470), shared and loaded, boost on, one pinned
  core, 0.37.1 sources. Seven links per tlinalg version with shuffled function order: the two in which the
  running copy of the kernel started at 48 modulo 64, one of 0.17.1 and one of #173, took 3 % longer than
  the other twelve on both cores used. In them the kernel took about 11 % more time relative to `gemm`,
  whose own placement is the same in every link; that is the whole difference.
- With the change, `c64` 512x64 no longer separates by link, and it is about 2 % faster than the good links
  of the old kernel. `f64` 512x64 does not change.
- Not established: that the evo2 binaries had this placement (the kernel's offset in them was not read), the
  4096x256 cell (too noisy on this host), other instruction sets, and threaded runs. Upstream was not
  measured.

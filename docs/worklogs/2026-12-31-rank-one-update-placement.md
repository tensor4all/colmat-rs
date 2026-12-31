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
- `c64` 512x64, seven links with the change against seven of #173 without it, alternated: the mean over links
  is 1.9 % lower, and the range over links falls from 5.1 % to 0.8 %. `f64` 512x64 does not change.
- `c64` 4096x256 is not repaired by this change: the kernel is about 8 % of that call. The mean over links
  moves by -0.1 % on one core and +0.8 % on another, inside the range over links (3 to 7 %). Without the
  change, seven links of #173 and seven of 0.17.1 differ by 0.2 % in the mean while links of one version
  range over 4 to 5 %, so no slower code was found there; what makes those links differ is not identified.
- Output bits of `compact_factor` are equal with and without the change, serial in four scalar types and on
  a team of four in `c64`.
- Not established: that the evo2 binaries had this placement (the kernel's offset in them was not read),
  other instruction sets, and the time of threaded runs. Upstream was not measured.

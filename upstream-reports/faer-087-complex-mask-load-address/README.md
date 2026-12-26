# faer-087: the complex SIMD load forms an address outside the allocation for a short tail

**What happens:** a masked load of a complex vector computes the address of the imaginary half with in-bounds pointer arithmetic, even when that half lies past the end of the data. This is undefined behaviour. The value is still right in a normal build, and only Miri shows the defect.
**Which input:** one `Complex<f32>` loaded through `ComplexField::simd_mask_load` with a 256-bit vector, with a mask that enables only that element. A `Complex<f64>` tail goes through the same code.
**Which version:** `faer-traits` 0.24.0 (used by `faer` 0.24.4), the latest release on crates.io, and upstream `main` at `0ecd846` (2026-10-22).
**Added to this list:** 2026-12-26.

## Reproduce

```sh
rustup toolchain install nightly --component miri
cargo run --locked
```

The program runs itself under Miri with the nightly toolchain, and exits with status 1 when Miri reports undefined behaviour. It exits with status 2 when Miri could not run. Output with `faer-traits` 0.24.0 (the allocation number can differ):

```text
masked load of 1 complex element in a 256-bit vector, under Miri
expected: no undefined behaviour
actual:   error: Undefined Behavior: in-bounds pointer arithmetic failed: attempting to offset pointer by 32 bytes, but got alloc324 which is only 8 bytes from the end of the allocation

WRONG
```

The program uses `pulp`'s portable `Scalar256b` vector. Miri cannot run the AVX2 version, because `pulp` uses inline assembly there.

## Cause

Line numbers are those of `faer-traits` 0.24.0.

- The load projects the second half with `addr_of!((*ptr).im)` (`src/lib.rs:3139`). A field projection must stay inside the allocation, even if the address is never read. The data here is 8 bytes long and the offset is 32.
- The store does the same (`:3160`; read, not run).

## How the fork fixed it

Both addresses are formed with `wrapping_offset`, which has no such requirement. Only enabled lanes are accessed (test `mask_load_store_one_element_tail` in `faer-traits/src/lib.rs`).

## Affected versions

Confirmed by running this program on 2026-12-26 on x86_64 Linux with Miri from nightly 2026-12-25: `faer-traits` 0.24.0 from crates.io exits 1. The same program with a path dependency on upstream `main` at `0ecd846` exits 1 with the same output, so it is not fixed there. With the fork's `colmat-traits` it exits 0.
Older releases and other platforms were not run.

## References

* Fix: tensor4all/colmat-rs#250 (`3b52f381`).
* Fork issue: tensor4all/colmat-rs#249.

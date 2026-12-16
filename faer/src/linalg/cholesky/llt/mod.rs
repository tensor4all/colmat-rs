//! the $L L^\top$ decomposition of a self-adjoint positive definite matrix $A$
//! is such that: $$A = L L^H$$
//! where $L$ is a lower triangular matrix
//!
//! # Blocking and host tuning
//!
//! The default block size and recursion threshold depend on the host
//! (`LltParams::auto`, [#257]). On AVX2-only `x86_64` (AVX2 and FMA, no
//! AVX-512) with a per-core L2 of at most 512 KiB (Haswell to Coffee Lake),
//! every scalar type gets 32/32: on an i9-9900K (256 KiB L2) a 32-wide block
//! reduced time by about 19% at 1 thread, n = 1024, `f64` column-major against
//! the 64-wide one, and by 20-27% for `c64` (n = 512), `f32` (n = 1024) and
//! `c32` (n = 512, 1024) against their defaults. The exception there is `f64`
//! on the CPUs whose trailing update takes the packed 8x6 kernel (the same
//! Haswell to Coffee Lake cores), where 64 measured fastest. Every other host,
//! an AVX2 core with a large L2 included (on an i9-13900HX P-core, 2 MiB L2,
//! 32 was the slowest), keeps the Zen 5 tuned `f64`/`c64` values, block size 64
//! and recursion threshold 32 ([#192] and [#199]), and the LDLT defaults for
//! `f32`/`c32`. A different blocking only changes rounding.
//!
//! To choose another pair, override both fields through [`crate::Spec`] and
//! pass the parameters to the low-level factorization and scratch-size routines:
//!
//! ```no_run
//! use colmat::{Spec, linalg::cholesky::llt::factor::LltParams};
//!
//! let mut params = Spec::<LltParams, f64>::default();
//! params.block_size = 32;
//! params.recursion_threshold = 32;
//! ```
//!
//! [#192]: https://github.com/tensor4all/colmat-rs/issues/192
//! [#199]: https://github.com/tensor4all/colmat-rs/pull/199
//! [#257]: https://github.com/tensor4all/colmat-rs/issues/257
#![allow(missing_docs)]
pub mod factor;
pub mod inverse;
pub mod reconstruct;
pub mod solve;
pub mod update;

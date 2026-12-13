//! the $L L^\top$ decomposition of a self-adjoint positive definite matrix $A$
//! is such that: $$A = L L^H$$
//! where $L$ is a lower triangular matrix
//!
//! # Blocking and host tuning
//!
//! The `f64`/`c64` defaults, block size 64 and recursion threshold 32, are
//! Zen 5 tuned values (evo2; [#192] and [#199]), not universal host optima.
//! [#257] reports that on AVX2 Skylake with a small per-core L2, a 32-wide
//! block reduces time by about 19% at 1 thread, n = 1024, `f64` column-major:
//! 11.02 ms (bs = 32) versus 13.69 ms (bs = 64). At n = 512, the reported
//! times are 1.30 versus 1.42 ms, respectively.
//!
//! For such hosts, override both fields through [`crate::Spec`] and pass the
//! parameters to the low-level factorization and scratch-size routines:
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

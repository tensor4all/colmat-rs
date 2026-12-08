# From Fortran LAPACK and BLAS to colmat

The Rust package is `colmat`, imported as `faer`. These are mathematical mappings, not LAPACK ABI replacements.

| LAPACK or BLAS construct | colmat equivalent |
| --- | --- |
| `DGETRF(M, N, A, LDA, IPIV, INFO)` | `a.partial_piv_lu(par)`, or `linalg::lu::partial_pivoting::factor::lu_in_place` for packed factors and caller scratch |
| `DGETRS('N', N, NRHS, A, LDA, IPIV, B, LDB, INFO)` | Import `linalg::solvers::Solve`; use `lu.solve(&b, par)` or the low level `solve::solve_in_place` with factors and a `PermRef` |
| `DGETRS('T', ...)` | `lu.solve_transpose(&b, par)`; the low level module also provides `solve_transpose_in_place` |
| `DGBTRF(N, N, KL, KU, AB, LDAB, IPIV, INFO)`, `DGBTRS('N', ...)` | `linalg::lu::banded::lu_in_place`, then `BandedLuRef::solve_in_place` for one or more RHS blocks. Preserve the `KL` fill rows in `AB`. The pivot buffer holds zero-based row swaps. |
| `DGTSV(N, NRHS, DL, D, DU, B, LDB, INFO)` | `linalg::lu::tridiagonal::solve_in_place` takes the three diagonals, mutable RHS and caller scratch. It overwrites the diagonals and returns a zero-based singular pivot, leaving the RHS unchanged on that error. |
| `DPBTRF('L', N, KD, AB, LDAB, INFO)`, `DPBTRS('L', ...)` | `linalg::cholesky::banded::cholesky_in_place` takes the lower band with the diagonal in row zero. Use `BandedLltRef::solve_in_place` for repeated RHS blocks. |
| `DSYEVD('V', 'L', ...)` | `a.self_adjoint_eigen(Side::Lower, par)?`; `U()` holds eigenvectors and `S().column_vector()` holds ascending eigenvalues |
| `DSYEVD('N', 'U', ...)` | `a.self_adjoint_eigenvalues(Side::Upper, par)?` |
| `DSYGV(1, 'V', 'L', N, A, LDA, B, LDB, W, WORK, LWORK, INFO)` | `a.self_adjoint_generalized_eigen(&b, par)?` for self-adjoint `a` and positive definite self-adjoint `b`; `U()` holds the $B$-orthonormal eigenvectors and `values()` the ascending eigenvalues |
| `DSYGV(1, 'N', 'L', ...)` | `a.self_adjoint_generalized_eigenvalues(&b, par)?`; `ZHEGV` maps to the same two calls for `c64`. Both entry points read the lower triangles only, so an `UPLO = 'U'` call has to be transposed first |
| `DGEMM('N', 'N', ..., ALPHA, A, ..., B, ..., BETA, C, ...)` | `linalg::matmul::matmul(&mut c, Accum::Replace, &a, &b, alpha, par)` for `beta = 0`; `Accum::Add` for `beta = 1` |
| `DGEMM` transpose flags | Pass `a.transpose()` or `b.transpose()`; for complex conjugate transpose use `adjoint()` |
| `A(LDA, N)` with padding between columns | `MatRef::from_column_major_slice_with_stride(&data, m, n, lda)`; use the matching `MatMut` constructor to write |
| `WORK`, `LWORK`, and a workspace query with `LWORK = -1` | Call the matching `*_scratch` function, allocate `dyn_stack::MemBuffer`, and lend it through `MemStack` |
| `IPIV` with indices starting at one | A faer permutation and inverse with indices starting at zero, not LAPACK's pivot swap history |

## Parallel regions belong to the caller

A BLAS thread count setting does not select faer's execution resources.
Owning the team is the primary route: build a `threadteam::Pool` once, reserve it with
`pool.into_team(width)`, and take an execution token for each call with `team.exec(width)`
inside `Exec::team(|token| ...)`. Wrap that token as `Par::Team(token)` and lend it with
`par.reborrow()` to the factorization, solve, and product calls of the scope; the team comes
back when that `exec` is dropped. The width includes the calling thread, and dropping the team returns
its reservation. A program with a sequence of calls holds the pool and the team outside the
loop, so the members are reserved once.

`colmat::team::with_team(width, |mut par| ...)` is the one-off route: it acquires a team and
releases it after the closure returns. Use it for one call, or for a script that runs a single
operation. The [Rust guide](../migration-guide.md#explicit-parallelism) gives the cost of
each route per call.

`Par::Team` is exclusive authority over that reservation, not an integer thread count.
It cannot be copied or cloned. Concurrent nested work must split the reservation and use the
child token it receives. It must not capture and reuse the parent token.
The [parallel regions guide](README.md#parallel-regions) has a working split and a type checked
example of the forbidden parent reuse. A second `with_team` call, or a second pool, would acquire
independent members rather than borrowing the budget already held. Nesting does not add a
team: a call made from inside an operation that holds one gets the token passed down to it, and a
token that carries no members, or a team narrowed to one participant, is a serial token that runs
inline on the calling thread. Do not acquire the same team recursively:
`threadteam::Team::exec` panics on a thread that already holds a token of that team, and a token
lives until its `Exec` is dropped.

Use `Par::Seq` when the call must stay on the calling thread. It bypasses team acquisition
and worker dispatch; it does not enter a global pool at width one.
Upstream faer exposed global parallelism settings and `Par::Rayon`; this fork removes them
and requires trailing `Par` arguments on factorization and solver methods.
Use this fork's [API reference](https://docs.rs/colmat), not upstream signatures, and the
[API migration history](../par-team-migration.md).
Published timing results and conditions live on the [benchmark site](https://tensor4all.org/colmat-benchmark/).

## Storage, scratch, and error conventions

Fortran arrays use indices starting at one; faer uses indices starting at zero.
The element at Fortran `A(i,j)` has Rust offset `(i - 1) + (j - 1) * lda` in a column storage buffer.
The leading dimension is measured in elements, not bytes. A padded slice constructor borrows that
storage without repacking it. For nonempty LAPACK style matrices, use `lda >= m` and provide
storage through the last logical entry; mutable columns must not overlap.
A `Mat` owns its storage and may have padding too; query its
`col_stride()` rather than assuming it equals `nrows()`.

The owning factorization methods allocate their factors and working memory.
The low level routines below accept `MatMut` and scratch explicitly and overwrite the factors or right hand side.
Scratch queries return a `StackReq` describing size and alignment, not an array of `f64` values or an `lwork` integer.
Use the same dimensions, scalar type, parameters, and parallel shape for the query and call.
Sequential phases can share one buffer sized with `factor_req.or(solve_req)`; concurrent children need separate scratch.
Workspace queries take `par.shape()`, which describes resources but does not grant execution authority.

There is no universal `INFO` output. Eigenvalue computation returns a `Result` that must be handled.
The low level LU routine returns factorization information and a permutation, not a LAPACK singular pivot status.
Dimension checks can panic, and an LU solve requires a nonsingular factorization.
Do not treat successful LU factor construction as a singularity test, or reinterpret `IPIV` as a `PermRef`.

## Complete example: padded input, LU scratch, a product, and eigenvectors

The source is [`faer/examples/migration_fortran.rs`](../../faer/examples/migration_fortran.rs).
Run it with `cargo run -p colmat --example migration_fortran -j8`.
It factors a matrix that requires a row interchange, solves a known system, and checks `A * x = b`.
The last calculation checks the eigenvalue equations for a symmetric matrix.

```rust
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::EvdError;
use colmat::linalg::lu::partial_pivoting::{factor, solve};
use colmat::linalg::matmul::matmul;
use colmat::{Accum, Mat, MatRef, Par, Side, mat};

fn main() -> Result<(), EvdError> {
	// Two logical rows, two columns, lda = 3. Padding is not matrix data.
	let data = [0.0_f64, 3.0, -999.0, 2.0, 4.0, -999.0];
	let a = MatRef::from_column_major_slice_with_stride(&data, 2, 2, 3);
	let b = mat![[4.0], [11.0]];

	// The pool and the team are built once; each operation lends the team and returns it.
	let pool = threadteam::Pool::builder()
		.threads(2)
		.acquire_timeout(std::time::Duration::from_secs(30))
		.build()
		.expect("a thread pool for the team");
	let team = pool.into_team(2).expect("a newly built pool is idle");
	let mut exec = team.exec(2);
	exec.team(|token| {
		let mut par = Par::Team(token);
		let mut lu = a.to_owned();
		let mut x = b.clone();
		let mut perm = [0_usize; 2];
		let mut perm_inv = [0_usize; 2];
		let factor_req = factor::lu_in_place_scratch::<usize, f64>(
			2,
			2,
			par.shape(),
			Default::default(),
		);
		let solve_req =
			solve::solve_in_place_scratch::<usize, f64>(2, 1, par.shape());
		let mut scratch = MemBuffer::new(factor_req.or(solve_req));
		let (_, row_perm) = factor::lu_in_place(
			lu.as_mut(),
			&mut perm,
			&mut perm_inv,
			par.reborrow(),
			MemStack::new(&mut scratch),
			Default::default(),
		);
		// L and U share packed storage; the routine selects the two triangles.
		solve::solve_in_place(
			lu.as_ref(),
			lu.as_ref(),
			row_perm,
			x.as_mut(),
			par.reborrow(),
			MemStack::new(&mut scratch),
		);
		assert!((x[(0, 0)] - 1.0).abs() < 1e-12);
		assert!((x[(1, 0)] - 2.0).abs() < 1e-12);
		let mut ax = Mat::<f64>::zeros(2, 1);
		matmul(&mut ax, Accum::Replace, a, &x, 1.0, par.reborrow());
		assert!((ax[(0, 0)] - b[(0, 0)]).abs() < 1e-12);
		assert!((ax[(1, 0)] - b[(1, 0)]).abs() < 1e-12);
		assert_eq!(data[2], -999.0);
		assert_eq!(data[5], -999.0);

		let symmetric = mat![[2.0_f64, 1.0], [1.0, 2.0]];
		let eigen = symmetric.self_adjoint_eigen(Side::Lower, par)?;
		let values = eigen.S().column_vector();
		assert!((values[0] - 1.0).abs() < 1e-12);
		assert!((values[1] - 3.0).abs() < 1e-12);
		for j in 0..2 {
			for i in 0..2 {
				let av: f64 =
					(0..2).map(|k| symmetric[(i, k)] * eigen.U()[(k, j)]).sum();
				assert!((av - values[j] * eigen.U()[(i, j)]).abs() < 1e-12);
			}
		}
		Ok(())
	})
	.expect("the team is idle between calls")
}
```

## Open gaps

- `colmat` does not export the LAPACK or BLAS Fortran ABI. Translate calls and data ownership in Rust.
- There is no `LWORK = -1` protocol or shared `INFO` convention. Use scratch requests and each routine's return type.
- There is no direct `IPIV` interchange API in the factorization calls above. Retain faer's permutation pair when using its low level factor and solve routines.
- `Accum` accepts replace or add, not an arbitrary BLAS `beta`. For other values, scale `c` explicitly before adding the product.
- `self_adjoint_eigen` computes the mathematical result of the mapped `DSYEVD` call, not a promise to use LAPACK's driver or workspace layout.
- Only `itype = 1` (`A x = lambda B x`) is provided. The `itype = 2` and `itype = 3` forms (`A B x = lambda x` and `B A x = lambda x`) have no equivalent yet; with `B = L L^H` they reduce to `L^H A L`, a congruence of `A` by `L^H` instead of `L^-1`.

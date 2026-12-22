//! Every public error type implements `Display` and `core::error::Error`
//! (tensor4all/colmat-rs#348): each variant prints a non-empty message, and a
//! wrapping variant forwards its inner error from `source()`; the others
//! return `None` (tensor4all/colmat-rs#374). An error converts into `Box<dyn
//! Error + Send + Sync>`.
//!
//! A new public error type must be added to this file, with one `check` per
//! variant. The list was last cross-checked with `grep -rnE "pub
//! (enum|struct) \w*Error" faer/src`.
//!
//! `linalg::lu::partial_pivoting::factor::LdltError` is excluded on purpose, on
//! the maintainer's request:
//! https://github.com/tensor4all/colmat-rs/issues/348#issuecomment-7351852280

use core::error::Error;

use colmat::TryReserveError;
use colmat::linalg::cholesky::ldlt::factor::LdltError;
use colmat::linalg::cholesky::llt::factor::LltError;
use colmat::linalg::evd::{
	BalanceError, EvdError, SchurReorderError as EvdSchurReorderError,
	SylvesterError,
};
use colmat::linalg::gevd::{
	GevdError, SchurEigenvalueError,
	SchurReorderError as GevdSchurReorderError, SelfAdjointGevdError,
};
use colmat::linalg::lu::banded::BandedLuError;
use colmat::linalg::qr::banded::BandedQrError;
use colmat::linalg::lu::tridiagonal::TridiagonalError;
use colmat::linalg::pfaffian::PfaffianError;
use colmat::linalg::polar::PolarError;
use colmat::linalg::svd::SvdError;
use colmat::matrix_free::bicgstab::BicgError;
use colmat::matrix_free::conjugate_gradient::CgError;
use colmat::matrix_free::lsmr::LsmrError;
use colmat::sparse::linalg::{LltError as SparseLltError, LuError};
use colmat::sparse::{CreationError, FaerError};
use colmat::utils::approx::{
	ApproxEqError, CwiseColError, CwiseMatError, CwiseRowError,
};

fn check(e: &dyn core::error::Error) {
	assert!(!e.to_string().is_empty(), "empty Display for {e:?}");
	assert!(e.source().is_none(), "unexpected source for {e:?}");
}

fn check_with_source(e: &dyn core::error::Error) {
	assert!(!e.to_string().is_empty(), "empty Display for {e:?}");
	assert!(e.source().is_some(), "missing source for {e:?}");
}

#[test]
fn dense_errors() {
	check(&LltError::NonPositivePivot { index: 3 });
	check(&LdltError::ZeroPivot { index: 3 });
	check(&PfaffianError::NonSquare);
	check(&PfaffianError::OddDimension);
	check(&PfaffianError::ZeroPivot { index: 1 });
	check(&PfaffianError::NumericalFailure);
	check(&PfaffianError::NonFiniteInverse);
	check(&SvdError::NoConvergence);
	check(&EvdError::NoConvergence);
	check(&EvdSchurReorderError { position: 2 });
	check(&BalanceError::NonFiniteInput);
	check(&SylvesterError::NearCommonEigenvalues);
	check(&SylvesterError::NoConvergence);
	check(&GevdError::NoConvergence);
	check(&SelfAdjointGevdError::NoConvergence);
	check(&SelfAdjointGevdError::NonPositiveDefinite);
	check(&GevdSchurReorderError { position: 2 });
	check(&SchurEigenvalueError { position: 2 });
	check(&PolarError::NoConvergence);
	check(&BandedLuError::SingularPivot { index: 0 });
	check(&BandedQrError::ZeroDiagonal { index: 0 });
	check(&TridiagonalError::SingularPivot { index: 0 });
}

#[test]
fn position_is_printed() {
	assert!(
		EvdSchurReorderError { position: 7 }
			.to_string()
			.contains('7')
	);
	assert!(
		GevdSchurReorderError { position: 7 }
			.to_string()
			.contains('7')
	);
	assert!(
		SchurEigenvalueError { position: 7 }
			.to_string()
			.contains('7')
	);
}

#[test]
fn allocation_and_sparse_errors() {
	check(&TryReserveError::CapacityOverflow);
	check(&TryReserveError::AllocError {
		layout: core::alloc::Layout::new::<u64>(),
	});
	let text = TryReserveError::AllocError {
		layout: core::alloc::Layout::from_size_align(24, 8).unwrap(),
	}
	.to_string();
	assert!(text.contains("24") && text.contains('8'), "{text}");
	check(&FaerError::IndexOverflow);
	check(&FaerError::OutOfMemory);
	check_with_source(&CreationError::Generic(FaerError::OutOfMemory));
	check(&CreationError::OutOfBounds { row: 1, col: 2 });
	check_with_source(&SparseLltError::Numeric(LltError::NonPositivePivot {
		index: 0,
	}));
	check_with_source(&SparseLltError::Generic(FaerError::IndexOverflow));
	check(&LuError::SymbolicSingular { index: 0 });
	check(&LuError::NumericSingular { index: 0 });
	check_with_source(&LuError::Generic(FaerError::OutOfMemory));
}

#[test]
fn display_names_the_failure() {
	let text = LltError::NonPositivePivot { index: 3 }.to_string();
	assert!(text.contains("pivot") && text.contains('3'), "{text}");
	assert!(!text.contains("NonPositivePivot"), "{text}");

	let text = LdltError::ZeroPivot { index: 3 }.to_string();
	assert!(text.contains("pivot") && text.contains('3'), "{text}");
	assert!(!text.contains("ZeroPivot"), "{text}");

	let text = FaerError::IndexOverflow.to_string();
	assert!(text.contains("index") && text.contains("maximum"), "{text}");
	let text = FaerError::OutOfMemory.to_string();
	assert!(text.contains("allocation"), "{text}");

	let text = CreationError::OutOfBounds { row: 4, col: 5 }.to_string();
	assert!(
		text.contains("out of bounds")
			&& text.contains('4')
			&& text.contains('5'),
		"{text}"
	);
	let text = CreationError::Generic(FaerError::OutOfMemory).to_string();
	assert!(
		text.contains("create") && text.contains("allocation"),
		"{text}"
	);

	let text = SparseLltError::Numeric(LltError::NonPositivePivot { index: 3 })
		.to_string();
	assert!(text.contains("LLT") && text.contains('3'), "{text}");
	let text = SparseLltError::Generic(FaerError::IndexOverflow).to_string();
	assert!(text.contains("LLT") && text.contains("index"), "{text}");

	let text = LuError::SymbolicSingular { index: 4 }.to_string();
	assert!(text.contains("symbolic") && text.contains('4'), "{text}");
	let text = LuError::NumericSingular { index: 4 }.to_string();
	assert!(text.contains("numeric") && text.contains('4'), "{text}");
	let text = LuError::Generic(FaerError::OutOfMemory).to_string();
	assert!(text.contains("LU") && text.contains("allocation"), "{text}");
}

#[test]
fn wrapping_errors_forward_source() {
	let e = CreationError::Generic(FaerError::IndexOverflow);
	let source = e.source().expect("CreationError::Generic source");
	assert_eq!(source.to_string(), FaerError::IndexOverflow.to_string());

	let e = SparseLltError::Numeric(LltError::NonPositivePivot { index: 1 });
	let source = e.source().expect("sparse LltError::Numeric source");
	assert_eq!(
		source.to_string(),
		LltError::NonPositivePivot { index: 1 }.to_string()
	);

	let e = SparseLltError::Generic(FaerError::OutOfMemory);
	let source = e.source().expect("sparse LltError::Generic source");
	assert_eq!(source.to_string(), FaerError::OutOfMemory.to_string());

	let e = LuError::Generic(FaerError::OutOfMemory);
	let source = e.source().expect("LuError::Generic source");
	assert_eq!(source.to_string(), FaerError::OutOfMemory.to_string());

	assert!(LuError::SymbolicSingular { index: 0 }.source().is_none());
	assert!(LuError::NumericSingular { index: 0 }.source().is_none());
	assert!(
		CreationError::OutOfBounds { row: 0, col: 0 }
			.source()
			.is_none()
	);
}

#[test]
fn solver_errors() {
	check(&CgError::<f64>::NonPositiveDefiniteOperator);
	check(&CgError::<f64>::NonPositiveDefinitePreconditioner);
	check(&CgError::<f64>::NoConvergence {
		abs_residual: 1.0,
		rel_residual: 1.0,
	});
	check(&BicgError::<f64>::NoConvergence {
		abs_residual: 1.0,
		rel_residual: 1.0,
	});
	check(&BicgError::<f64>::Breakdown {
		abs_residual: 1.0,
		rel_residual: 1.0,
		iter_count: 4,
	});
	let text = BicgError::<f64>::Breakdown {
		abs_residual: 1.0,
		rel_residual: 1.0,
		iter_count: 1,
	}
	.to_string();
	assert!(text.contains("1 iteration"), "{text}");
	assert!(!text.contains("iterations"), "{text}");
	check(&LsmrError::<f64>::NoConvergence {
		abs_residual: 1.0,
		rel_residual: 1.0,
	});
}

#[test]
fn comparison_errors() {
	check(&ApproxEqError);
	check(&CwiseMatError::<usize, usize, ApproxEqError>::DimMismatch);
	let e = CwiseMatError::<usize, usize, ApproxEqError>::Elements(vec![
		(0, 1, ApproxEqError),
		(2, 3, ApproxEqError),
	]);
	check(&e);
	assert!(e.to_string().contains('2'));
	check(&CwiseColError::<usize, ApproxEqError>::DimMismatch);
	check(&CwiseColError::<usize, ApproxEqError>::Elements(vec![(
		0,
		ApproxEqError,
	)]));
	check(&CwiseRowError::<usize, ApproxEqError>::DimMismatch);
	let e = CwiseRowError::<usize, ApproxEqError>::Elements(vec![
		(0, ApproxEqError),
		(1, ApproxEqError),
	]);
	check(&e);
	assert!(e.to_string().contains('2'));
	let e = CwiseColError::<usize, ApproxEqError>::Elements(vec![
		(0, ApproxEqError),
		(1, ApproxEqError),
	]);
	assert!(e.to_string().contains('2'));
	let e = CwiseRowError::<usize, ApproxEqError>::Elements(vec![(
		0,
		ApproxEqError,
	)]);
	assert!(e.to_string().contains("1 element differs"), "{e}");
	let e = CwiseColError::<usize, ApproxEqError>::Elements(vec![(
		0,
		ApproxEqError,
	)]);
	assert!(e.to_string().contains("1 element differs"), "{e}");
	let e = CwiseMatError::<usize, usize, ApproxEqError>::Elements(vec![(
		0,
		1,
		ApproxEqError,
	)]);
	assert!(e.to_string().contains("1 element differs"), "{e}");
}

fn fails() -> Result<(), Box<dyn core::error::Error + Send + Sync + 'static>> {
	Err(SvdError::NoConvergence)?;
	Ok(())
}

#[test]
fn converts_into_boxed_error() {
	let e = fails().unwrap_err();
	assert_eq!(e.to_string(), SvdError::NoConvergence.to_string());
	assert!(!e.to_string().is_empty());
}

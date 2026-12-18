use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::sparse::SparseColMat;
use colmat::sparse::linalg::{SupernodalThreshold, lu::*};
use colmat::sparse::Triplet;
use colmat::traits::{ComplexField, math_utils::from_f64};
use colmat::{Par, ParShape};

fn rank_one<T: ComplexField>(n: usize, t: fn(f64) -> T) -> SparseColMat<usize, T> {
	let trips: Vec<_> = (0..n)
		.flat_map(|j| {
			(0..n).map(move |i| Triplet {
				row: i,
				col: j,
				val: t(((i + 1) * (j + 1)) as f64),
			})
		})
		.collect();
	SparseColMat::<usize, T>::try_new_from_triplets(n, n, &trips).unwrap()
}

fn factor<T: ComplexField>(
	a: &SparseColMat<usize, T>,
	threshold: SupernodalThreshold,
) -> Result<(), colmat::sparse::linalg::LuError> {
	let sym = factorize_symbolic_lu(
		a.symbolic(),
		LuSymbolicParams {
			supernodal_flop_ratio_threshold: threshold,
			..Default::default()
		},
	)
	.unwrap();
	let mut num = NumericLu::new();
	let mut mem = MemBuffer::new(
		sym.factorize_numeric_lu_scratch::<T>(ParShape::Seq, Default::default()),
	);
	sym.factorize_numeric_lu(
		&mut num,
		a.as_ref(),
		Par::Seq,
		MemStack::new(&mut mem),
		Default::default(),
	)
	.map(|_| ())
}

fn from_rows<T: ComplexField>(rows: &[&[f64]]) -> SparseColMat<usize, T> {
	let n = rows.len();
	let trips: Vec<_> = (0..n)
		.flat_map(|j| (0..n).map(move |i| Triplet {
			row: i,
			col: j,
			val: from_f64::<T>(rows[i][j]),
		}))
		.collect();
	SparseColMat::<usize, T>::try_new_from_triplets(n, n, &trips).unwrap()
}

#[test]
fn probe_exact_singular() {
	let cases: [&[&[f64]]; 4] = [
		&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 9.0]],
		&[&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0], &[2.0, 3.0, 4.0]],
		&[&[1.0, 1.0], &[3.0, 3.0]],
		&[&[1.0, 2.0, 3.0, 4.0], &[2.0, 4.0, 6.0, 8.0], &[3.0, 6.0, 9.0, 12.0], &[4.0, 8.0, 12.0, 16.0]],
	];
	for (k, rows) in cases.iter().enumerate() {
		let a = from_rows::<f64>(rows);
		for t in [
			SupernodalThreshold::FORCE_SIMPLICIAL,
			SupernodalThreshold::FORCE_SUPERNODAL,
		] {
			println!("case {k} {t:?} -> {:?}", factor(&a, t));
		}
	}
}

#[test]
fn probe_rank_one_family() {
	for n in [2usize, 3, 4, 8, 16, 64] {
		let a = rank_one::<f64>(n, |v| v);
		for t in [
			SupernodalThreshold::FORCE_SIMPLICIAL,
			SupernodalThreshold::FORCE_SUPERNODAL,
		] {
			println!("n={n} {t:?} -> {:?}", factor(&a, t).err());
		}
	}
}

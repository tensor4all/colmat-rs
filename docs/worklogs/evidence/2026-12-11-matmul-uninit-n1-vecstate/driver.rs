//! Which `matmul_with_conj_uninit` shapes leave XSTATE_BV's upper bits dirty,
//! and what does the next SSE2 loop cost? A CPUID/XGETBV version of tenferro-rs#3042,
//! isolating the `t4a-private-gemm-x86` 0.1.30 -> 0.1.31 bump (with routing unchanged).
//!
//! Argument 1 is the team width (1 -> `Par::Seq`); the team is entered once, outside the
//! timed region, so the `product` column is the product and not the team setup.
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::time::Instant;

use colmat::linalg::matmul::matmul_with_conj_uninit;
use colmat::{Conj, Mat, MatRef, MatUninitMut, Par};

const YMM_HI128: u64 = 1 << 2;
const ZMM_HI256: u64 = 1 << 6;
const UPPER: u64 = YMM_HI128 | ZMM_HI256;

fn xinuse() -> u64 {
    let (lo, hi): (u32, u32);
    unsafe {
        std::arch::asm!(
            "xgetbv",
            in("ecx") 1u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags)
        )
    };
    (hi as u64) << 32 | lo as u64
}

fn vzeroupper() {
    unsafe { std::arch::asm!("vzeroupper", options(nomem, nostack, preserves_flags)) };
}

#[inline(never)]
fn sse_work(x: &[f64]) -> f64 {
    let mut total = 0.0;
    for r in 0..200 {
        let s = 1.0 + r as f64 * 1e-6;
        let mut acc = [0.0f64; 4];
        for c in x.chunks_exact(4) {
            acc[0] += black_box(c[0]) * s;
            acc[1] += black_box(c[1]) / s;
            acc[2] += black_box(c[2]).sqrt();
            acc[3] += black_box(c[3]) as i64 as f64;
        }
        total += acc.iter().sum::<f64>();
    }
    total
}

fn time_sse(x: &[f64]) -> f64 {
    let t = Instant::now();
    black_box(sse_work(black_box(x)));
    t.elapsed().as_secs_f64() * 1e3
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[10]
}

fn run_all(mut par: Par<'_>, width: usize) {
    let (c, s) = (47usize, 8usize);
    let o = Mat::<f64>::from_fn(c, s, |i, j| ((i * 3 + j) % 7) as f64 * 0.1);
    let x = Mat::<f64>::from_fn(c, 1, |i, _| (i % 13) as f64 * 0.1);
    let y = Mat::<f64>::from_fn(s, 1, |j, _| (j % 11) as f64 * 0.1);
    let a = Mat::<f64>::from_fn(64, 64, |i, j| ((i + 3 * j) % 13) as f64 * 0.01);
    let b = Mat::<f64>::from_fn(64, 64, |i, j| ((2 * i + j) % 11) as f64 * 0.01);
    let xs: Vec<f64> = (0..10_000).map(|k| (k % 7) as f64).collect();

    let cases: [(&str, MatRef<'_, f64>, MatRef<'_, f64>, usize, usize); 4] = [
        ("O y  (column-major n==1)", o.as_ref(), y.as_ref(), c, 1),
        (
            "O^T x (row-major-lhs n==1)",
            o.as_ref().transpose(),
            x.as_ref(),
            s,
            1,
        ),
        ("x^T O (m==1)", x.as_ref().transpose(), o.as_ref(), 1, s),
        ("A B  (packed 2D 64x64x64)", a.as_ref(), b.as_ref(), 64, 64),
    ];
    let run = |buf: &mut [MaybeUninit<f64>],
               par: Par<'_>,
               lhs: MatRef<'_, f64>,
               rhs: MatRef<'_, f64>,
               rows: usize,
               cols: usize| {
        let dst = matmul_with_conj_uninit(
            MatUninitMut::from_column_major_slice_mut(buf, rows, cols),
            lhs,
            Conj::No,
            rhs,
            Conj::No,
            1.0,
            par,
        );
        black_box(dst[(0, 0)]);
    };
    println!(
        "width {width} avx512f {} | host {}",
        std::arch::is_x86_feature_detected!("avx512f"),
        std::env::var("HOSTNAME").unwrap_or_default()
    );
    for &(name, lhs, rhs, rows, cols) in &cases {
        let mut buf = vec![MaybeUninit::<f64>::uninit(); rows * cols];
        run(&mut buf, par.reborrow(), lhs, rhs, rows, cols); // warm
        let mut product = Vec::new();
        let mut plain = Vec::new();
        let mut cleared = Vec::new();
        for _ in 0..21 {
            vzeroupper();
            let t = Instant::now();
            run(&mut buf, par.reborrow(), lhs, rhs, rows, cols);
            product.push(t.elapsed().as_secs_f64() * 1e3);
            plain.push(time_sse(&xs));
            vzeroupper();
            run(&mut buf, par.reborrow(), lhs, rhs, rows, cols);
            vzeroupper();
            cleared.push(time_sse(&xs));
        }
        vzeroupper();
        run(&mut buf, par.reborrow(), lhs, rhs, rows, cols);
        let dirty = xinuse() & UPPER;
        println!(
            "{name:30} product {:8.2} us | XSTATE_BV upper {dirty:#04x} | SSE loop after op {:6.2} ms | after op + vzeroupper {:6.2} ms",
            median(&mut product) * 1e3,
            median(&mut plain),
            median(&mut cleared)
        );
    }
}

fn main() {
    let width: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().unwrap())
        .unwrap_or(1);
    if width == 1 {
        run_all(Par::Seq, 1);
    } else {
        colmat::team::with_team(width, |par| run_all(par, width));
    }
}

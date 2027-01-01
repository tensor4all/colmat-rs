//! Schedules of 16 c64 64^3 products: who owns a lane, an item or a tile of one?
use colmat::linalg::matmul::{matmul_with_conj, matmul_with_conj_uninit};
use colmat::{Accum, Conj, MatMut, MatRef, MatUninitMut, Par};
use num_complex::Complex64 as C64;
use std::num::NonZeroUsize;
use std::time::Instant;
use strided_view::{StridedView, StridedViewMut};
use tcontract::api::*;
use tcontract::{FaerLimit, Plan, PlanConfig};
use tcontract_exec::batch::{BatchPolicy, BatchStrategy};
use tcontract_exec::Exec;

#[derive(Clone, Copy)]
struct P(*mut C64);
unsafe impl Send for P {}
unsafe impl Sync for P {}
impl P { fn at(self, o: usize) -> *mut C64 { unsafe { self.0.add(o) } } }

/// One serial colmat product on the tile rows i0..i1, cols j0..j1 of an n^3 item.
unsafe fn tile(n: usize, a: *const C64, b: *const C64, d: *mut C64, r: (usize, usize), c: (usize, usize)) {
    let s = n as isize;
    let am = MatRef::from_raw_parts(a.add(r.0), r.1 - r.0, n, 1, s);
    let bm = MatRef::from_raw_parts(b.add(c.0 * n), n, c.1 - c.0, 1, s);
    let dm = MatUninitMut::from_raw_parts_mut(d.add(r.0 + c.0 * n) as *mut _, r.1 - r.0, c.1 - c.0, 1, s);
    matmul_with_conj_uninit(dm, am, Conj::No, bm, Conj::No, C64::new(1.0, 0.0), Par::Seq);
}
fn cut(len: usize, parts: usize, i: usize) -> (usize, usize) { (len * i / parts, len * (i + 1) / parts) }

fn med(v: &mut Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[0])
}
fn fill(len: usize, s: u64) -> Vec<C64> {
    let mut x = s;
    let mut f = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 40) as f64 / 1.7e7 - 0.5 };
    (0..len).map(|_| C64::new(f(), f())).collect()
}

fn main() {
    let arg = |k: &str, d: usize| std::env::args().skip_while(|a| a != k).nth(1).map_or(d, |v| v.parse().unwrap());
    let (n, batch, w, rounds) = (arg("-n", 64), arg("-b", 16), arg("-w", 1), arg("-r", 300));
    let solo_ms = arg("-solo-ms", 0);
    let sz = n * n;
    let (a, b) = (fill(sz * batch, 1), fill(sz * batch, 2));
    let mut d = vec![C64::new(0.0, 0.0); sz * batch];

    if solo_ms > 0 {
        // one process, one thread, its own items; starts on a shared wall-clock second
        let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
        let start = arg("-start-ms", 0) as u128;
        let run = |d: &mut Vec<C64>| for i in 0..batch { unsafe { tile(n, a[i * sz..].as_ptr(), b[i * sz..].as_ptr(), d[i * sz..].as_mut_ptr(), (0, n), (0, n)) } };
        for _ in 0..50 { run(&mut d) }
        while now() < start { std::hint::spin_loop() }
        let t = Instant::now();
        let mut v = vec![];
        while t.elapsed().as_millis() < solo_ms as u128 {
            let t = Instant::now();
            run(&mut d);
            v.push(t.elapsed().as_nanos() as f64 / batch as f64);
        }
        let (m, lo) = med(&mut v);
        println!("solo n={n} items={batch} ns/item median {m:.0} min {lo:.0}");
        return;
    }

    let st = [1isize, n as isize, sz as isize];
    let ext = [n, n, batch];
    let l = || OperandSpec::new(LayoutSpec::new(&ext, &st, 0).unwrap());
    let problem = Problem::from_labels(DType::C64, l(), l(), CSpec::Absent, l(),
        &Labels::new(&[0, 1, 3], &[1, 2, 3], &[0, 2, 3])).unwrap();
    let faer = Plan::<C64>::new(&problem, &PlanConfig { faer_limit: FaerLimit::NONE, ..PlanConfig::default() }).unwrap();
    let packed = Plan::<C64>::new(&problem, &PlanConfig::packed()).unwrap();
    let av = StridedView::new(&a, &ext, &st, 0).unwrap();
    let bv = StridedView::new(&b, &ext, &st, 0).unwrap();

    let mut team = threadteam::Pool::builder().threads(w).build().unwrap().into_team(w).unwrap();
    let grids: Vec<(usize, usize)> = (1..=w).filter(|p| w % p == 0).map(|p| (p, w / p)).collect();
    let mut names: Vec<String> = ["tc_auto", "tc_inner", "tc_outer", "tc_packed", "colmat_team", "empty16"].map(String::from).to_vec();
    names.extend(grids.iter().map(|g| format!("grid{}x{}", g.0, g.1)));
    names.extend(grids.iter().map(|g| format!("grid{}x{}_on1", g.0, g.1)));
    let mut t = vec![Vec::with_capacity(rounds); names.len()];

    let one = C64::new(1.0, 0.0);
    let mut want = vec![C64::new(0.0, 0.0); sz * batch];
    for h in 0..batch { for j in 0..n { for k in 0..n { let y = b[h * sz + j * n + k]; for i in 0..n { want[h * sz + j * n + i] += a[h * sz + k * n + i] * y } } } }

    for r in 0..rounds + 1 {
        for s in 0..names.len() {
            let arm = if r % 2 == 0 { s } else { names.len() - 1 - s };
            let reps = if r == 0 { 20 } else { 3 }; // warm this arm's caches and the team first
            let mut ns = 0.0;
            for _ in 0..reps {
                let clock = Instant::now();
                match arm {
                    0..=3 => {
                        let strat = [BatchStrategy::Auto, BatchStrategy::Inner, BatchStrategy::Outer, BatchStrategy::Auto][arm];
                        let mut ex = Exec::from_token(team.exec(w), None, BatchPolicy::new(strat));
                        let mut dv = StridedViewMut::new(&mut d, &ext, &st, 0).unwrap();
                        let plan = if arm == 3 { &packed } else { &faer };
                        plan.execute_into(&mut ex, one, &av, &bv, &mut dv).unwrap();
                    }
                    _ => {
                        let (pa, pb, pd) = (a.as_ptr() as usize, b.as_ptr() as usize, P(d.as_mut_ptr()));
                        let item = |h: usize, g: (usize, usize), q: usize| unsafe {
                            tile(n, (pa as *const C64).add(h * sz), (pb as *const C64).add(h * sz), pd.at(h * sz), cut(n, g.0, q % g.0), cut(n, g.1, q / g.0))
                        };
                        if arm >= 6 + grids.len() {
                            let g = grids[arm - 6 - grids.len()];
                            for h in 0..batch { for q in 0..w { item(h, g, q) } }
                        } else if w == 1 {
                            if arm != 5 { for h in 0..batch { item(h, (1, 1), 0) } }
                        } else {
                            team.exec(w).team(|mut tm| for h in 0..batch {
                                if arm == 4 {
                                    unsafe {
                                        let s = n as isize;
                                        let am = MatRef::from_raw_parts((pa as *const C64).add(h * sz), n, n, 1, s);
                                        let bm = MatRef::from_raw_parts((pb as *const C64).add(h * sz), n, n, 1, s);
                                        let dm = MatMut::from_raw_parts_mut(pd.at(h * sz), n, n, 1, s);
                                        matmul_with_conj(dm, Accum::Replace, am, Conj::No, bm, Conj::No, one, Par::Team(tm.reborrow()));
                                    }
                                } else {
                                    tm.reborrow().run(|q, _| if arm != 5 { item(h, grids[arm - 6], q) });
                                }
                            }).unwrap();
                        }
                    }
                }
                ns = clock.elapsed().as_nanos() as f64;
            }
            if r == 0 {
                if arm != 5 {
                    let e = d.iter().zip(&want).map(|(x, y)| (x - y).norm()).fold(0.0, f64::max);
                    assert!(e < 1e-10, "{} wrong by {e}", names[arm]);
                }
                d.fill(C64::new(f64::NAN, 0.0));
            } else { t[arm].push(ns / batch as f64) }
        }
    }
    let ex = Exec::from_token(team.exec(w), None, BatchPolicy::default());
    println!("w={w} n={n} batch={batch} auto route: faer {:?} | packed {:?}", faer.execution_route(&ex, one, tcontract::OutputContract::Fresh), packed.execution_route(&ex, one, tcontract::OutputContract::Fresh));
    drop(ex);
    let _ = NonZeroUsize::MIN;
    for (k, v) in names.iter().zip(&mut t) { let (m, lo) = med(v); println!("  {k:<14} ns/item median {m:>7.0} min {lo:>7.0}"); }
}

//! Exact #285 probe matrix (xorshift64 seed from the issue), colmat hessenberg_schur_real
//! (Some(q) = want Z, None = values only but still forms T as the public wrapper does)
//! against system OpenBLAS dhseqr JOB='S' COMPZ='V'/'N' and JOB='E' COMPZ='N'.
use colmat::dyn_stack::{MemBuffer, MemStack, StackReq};
use colmat::linalg::evd::*;
use colmat::linalg::householder::*;
use colmat::linalg::qr::no_pivoting::factor::recommended_block_size;
use colmat::{Col, Mat, Par};
use std::time::Instant;

#[link(name = "openblas")]
extern "C" {
    fn dhseqr_(job: *const u8, compz: *const u8, n: *const i32, ilo: *const i32, ihi: *const i32,
        h: *mut f64, ldh: *const i32, wr: *mut f64, wi: *mut f64, z: *mut f64, ldz: *const i32,
        work: *mut f64, lwork: *const i32, info: *mut i32, l1: usize, l2: usize);
    fn openblas_set_num_threads(n: i32);
    fn openblas_get_config() -> *const i8;
}

fn issue_matrix(n: usize) -> Mat<f64> {
    let mut state = 0x2545F4914F6CDD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut a = Mat::<f64>::from_fn(n, n, |_, _| next());
    let bs = recommended_block_size::<f64>(n - 1, n - 1);
    let mut coeff = Mat::<f64>::zeros(bs, n - 1);
    let mut mem = MemBuffer::new(StackReq::any_of(&[
        hessenberg::hessenberg_in_place_scratch::<f64>(n, bs, Par::Seq.shape(), Default::default()),
        hessenberg_schur_scratch::<f64>(n, true, Par::Seq.shape(), Default::default()),
        apply_block_householder_sequence_on_the_right_in_place_scratch::<f64>(n - 1, bs, n - 1),
    ]));
    hessenberg::hessenberg_in_place(
        a.as_mut(), coeff.as_mut(), Par::Seq, MemStack::new(&mut mem), Default::default(),
    );
    for j in 0..n { for i in j + 2..n { a[(i, j)] = 0.0; } }
    a
}

fn median(mut v: Vec<f64>) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

fn timed_batch(mut f: impl FnMut(), reps: usize) -> f64 {
    // warm 200 ms, then samples of a batch >= 2 ms
    let t0 = Instant::now();
    let mut calls = 0usize;
    while t0.elapsed().as_secs_f64() < 0.20 { f(); calls += 1; }
    let per = 0.20 / calls as f64;
    let batch = ((2e-3 / per).ceil() as usize).max(1);
    let mut s: Vec<f64> = (0..reps).map(|_| {
        let t = Instant::now();
        for _ in 0..batch { f(); }
        t.elapsed().as_secs_f64() * 1e6 / batch as f64
    }).collect();
    s.sort_by(f64::total_cmp);
    s[reps / 2]
}

fn main() {
    let reps: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(31);
    let sizes: Vec<usize> = if std::env::args().len() > 2 {
        std::env::args().skip(2).map(|s| s.parse().unwrap()).collect()
    } else { vec![16, 32, 64, 96, 128] };
    unsafe {
        openblas_set_num_threads(1);
        let p = openblas_get_config();
        if !p.is_null() {
            let mut len = 0;
            while *p.add(len) != 0 { len += 1; }
            let s = std::slice::from_raw_parts(p as *const u8, len);
            println!("openblas={}", String::from_utf8_lossy(s));
        }
    }
    println!("n,profile,colmat_us,ob_us,ratio");
    for n in sizes {
        let h = issue_matrix(n);
        let mut mem = MemBuffer::new(hessenberg_schur_scratch::<f64>(n, true, Par::Seq.shape(), Default::default()));
        let mut q = Mat::<f64>::zeros(n, n);
        let mut re = Col::<f64>::zeros(n);
        let mut im = Col::<f64>::zeros(n);
        let mut a = Mat::<f64>::zeros(n, n);
        let mut run_colmat = |want_q: bool| {
            a.copy_from(&h);
            q.fill(0.0);
            for k in 0..n { q[(k, k)] = 1.0; }
            hessenberg_schur_real(
                a.as_mut(), if want_q { Some(q.as_mut()) } else { None },
                re.as_mut(), im.as_mut(), Par::Seq, MemStack::new(&mut mem), Default::default(),
            ).unwrap();
        };
        let mut ob_h = vec![0.0f64; n * n];
        let mut ob_z = vec![0.0f64; n * n];
        let mut ob_wr = vec![0.0f64; n];
        let mut ob_wi = vec![0.0f64; n];
        // workspace query
        let lw: i32 = {
            let ni = n as i32; let one = 1; let mut info = 0; let mut wq = 0.0; let m1 = -1;
            unsafe { dhseqr_(b"S".as_ptr(), b"V".as_ptr(), &ni, &one, &ni, ob_h.as_mut_ptr(), &ni,
                ob_wr.as_mut_ptr(), ob_wi.as_mut_ptr(), ob_z.as_mut_ptr(), &ni, &mut wq, &m1, &mut info, 1, 1); }
            (wq as i32).max(n as i32)
        };
        let mut ob_work = vec![0.0f64; lw as usize];
        let mut run_ob = |job: u8, compz: u8, want_z: bool| {
            for j in 0..n { for i in 0..n { ob_h[i + j * n] = h[(i, j)]; } }
            if want_z {
                ob_z.fill(0.0);
                for k in 0..n { ob_z[k + k * n] = 1.0; }
            }
            let ni = n as i32; let one = 1; let mut info = 0;
            unsafe { dhseqr_(&job, &compz, &ni, &one, &ni, ob_h.as_mut_ptr(), &ni,
                ob_wr.as_mut_ptr(), ob_wi.as_mut_ptr(), ob_z.as_mut_ptr(), &ni,
                ob_work.as_mut_ptr(), &lw, &mut info, 1, 1); }
            assert_eq!(info, 0);
        };
        // interleave profiles and take medians of 3 rounds for each cell
        for &(profile, want_q) in &[("Some(q)", true), ("None", false)] {
            let mut cs = Vec::new();
            let mut os = Vec::new();
            for _ in 0..3 {
                let tc = timed_batch(|| run_colmat(want_q), reps);
                let to = if profile == "Some(q)" {
                    timed_batch(|| run_ob(b'S', b'V', true), reps)
                } else {
                    timed_batch(|| run_ob(b'S', b'N', false), reps)
                };
                cs.push(tc); os.push(to);
            }
            let c = median(cs);
            let o = median(os);
            println!("{n},{profile},{c:.1},{o:.1},{:.2}", c / o);
        }
        // extra: None against JOB='E' (values only, no T)
        let mut cs = Vec::new(); let mut os = Vec::new();
        for _ in 0..3 {
            cs.push(timed_batch(|| run_colmat(false), reps));
            os.push(timed_batch(|| run_ob(b'E', b'N', false), reps));
        }
        let (c, o) = (median(cs), median(os));
        println!("{n},None_vs_E,{c:.1},{o:.1},{:.2}", c / o);
    }
}

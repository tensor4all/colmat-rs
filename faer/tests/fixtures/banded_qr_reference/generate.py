# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Generates `banded_qr.txt`, the reference fixture read by `faer/tests/banded_qr.rs`
(tensor4all/colmat-rs#406).

Run once, offline, and check the output in:

    uv run --no-project faer/tests/fixtures/banded_qr_reference/generate.py \
        > faer/tests/fixtures/banded_qr_reference/banded_qr.txt

SciPy 1.16.3 (BSD-3-Clause, https://github.com/scipy/scipy, commit
b9105ccc2237f57acb1060202cd77f6dd264fb34) supplies two kinds of reference values. Only the
output is used as a test oracle; no SciPy code is copied here.

* `scipy.interpolate._dierckx.{data_matrix, qr_reduce, fpback}` (the private module that backs
  `make_lsq_spline(..., method="qr")`; `qr_reduce` and `fpback` are `__fitpack.cc`) reduce and
  solve real spline least-squares problems. The `spline_*` cases hold the packed design matrix
  from `data_matrix`, the packed `R` and the rotated right-hand side after `qr_reduce`, and the
  coefficients from `fpback`.
* `scipy.linalg.lapack.{dgels, zgels, dgeqrf, zgeqrf}` (the LAPACK that SciPy wheels link, i.e.
  `?GELS` and `?GEQRF`) solve and factor the densified matrix. They cover the real spline cases,
  random banded complex cases and an underdetermined case (`R` only).

Each block is `<name> <rows> <cols>` followed by the values row by row, one row per line.
Complex entries are written as `re im`. Doubles use 17 significant digits (exact round trip).
"""
import sys

import numpy as np
import scipy
from scipy.interpolate import _dierckx
from scipy.linalg import lapack

assert scipy.__version__ == "1.16.3", scipy.__version__
out = []


def fmt(v):
    if np.iscomplexobj(v):
        return f"{v.real:.17g} {v.imag:.17g}"
    return f"{v:.17g}"


def block(name, a):
    a = np.atleast_2d(a)
    out.append(f"{name} {a.shape[0]} {a.shape[1]}")
    for row in a:
        out.append(" ".join(fmt(v) for v in row))


def dense(packed, offsets, nc):
    m, nz = packed.shape
    a = np.zeros((m, nc), dtype=packed.dtype)
    for i in range(m):
        a[i, offsets[i] : offsets[i] + nz] = packed[i]
    return a


def lapack_part(a, b, nc):
    """`?GEQRF` upper trapezoid `R` and, when m >= nc, the `?GELS` solution."""
    m = a.shape[0]
    cplx = np.iscomplexobj(a)
    geqrf = lapack.zgeqrf if cplx else lapack.dgeqrf
    gels = lapack.zgels if cplx else lapack.dgels
    qr, _tau, _w, info = geqrf(np.asfortranarray(a))
    assert info == 0
    block("r_lapack", np.triu(qr[: min(m, nc), :]))
    if m >= nc:
        _lqr, x, info = gels(np.asfortranarray(a), np.asfortranarray(b))[:3]
        assert info == 0
        block("x_lapack", x[:nc])


def header(name, dtype, m, nz, nc, k):
    out.append(f"case {name} {dtype} {m} {nz} {nc} {k}")


def spline_case(name, k, x, interior, rng, ncols, w=None):
    t = np.r_[[0.0] * (k + 1), interior, [1.0] * (k + 1)]
    if w is None:
        w = rng.uniform(0.5, 2.0, size=len(x))
    y = rng.standard_normal((len(x), ncols))
    a, offset, nc = _dierckx.data_matrix(x, t, k, w)
    offset = np.asarray(offset, dtype=np.int64)
    a = np.ascontiguousarray(a)
    nz = a.shape[1]
    yw = np.ascontiguousarray(y * w[:, None])
    m = len(x)
    header(name, "f64", m, nz, nc, ncols)
    block("offsets", offset[None, :])
    block("packed", a)
    block("rhs", yw)
    dense_a = dense(a, offset, nc)
    assert np.linalg.cond(dense_a) < 1e8, (name, np.linalg.cond(dense_a))
    block("cond", np.array([[np.linalg.cond(dense_a)]]))
    lapack_part(dense_a, yw, nc)
    # SciPy's own reduction, in one shot and by appending the last rows (startrow).
    r1, y1, o1 = a.copy(), yw.copy(), offset.copy()
    _dierckx.qr_reduce(r1, o1, nc, y1)
    c1 = _dierckx.fpback(r1, nc, y1)
    m1 = m // 2
    r2, y2, o2 = a[:m1].copy(), yw[:m1].copy(), offset[:m1].copy()
    _dierckx.qr_reduce(r2, o2, nc, y2)
    r3 = np.ascontiguousarray(np.vstack([r2, a[m1:]]))
    y3 = np.ascontiguousarray(np.vstack([y2, yw[m1:]]))
    o3 = np.r_[o2, offset[m1:]].astype(np.int64)
    _dierckx.qr_reduce(r3, o3, nc, y3, startrow=m1)
    assert np.allclose(r1, r3, rtol=0, atol=1e-13) and np.allclose(y1, y3, rtol=0, atol=1e-13)
    block("scipy_r", r1)
    block("scipy_y", y1)
    block("scipy_x", c1)
    out.append("end")


def random_case(name, dtype, m, nz, nc, ncols, rng, solve=True):
    cplx = dtype == "c64"
    off = np.zeros(m, dtype=np.int64)
    for i in range(1, m):
        off[i] = min(off[i - 1] + rng.integers(0, 4), i, nc - nz)
    if nz == 1:
        # Every column needs a row, or the matrix is rank deficient.
        off = np.sort(np.r_[np.arange(nc), rng.integers(0, nc, size=m - nc)])

    def draw(*shape):
        v = rng.standard_normal(shape)
        return v + 1j * rng.standard_normal(shape) if cplx else v

    a = draw(m, nz)
    b = draw(m, ncols)
    header(name, dtype, m, nz, nc, ncols)
    block("offsets", off[None, :])
    block("packed", a)
    block("rhs", b)
    dense_a = dense(a, off, nc)
    block("cond", np.array([[np.linalg.cond(dense_a)]]))
    lapack_part(dense_a, b, nc)
    out.append("end")


rng = np.random.default_rng(406)
# Spline design matrices (k = degree, nz = k + 1).
x = np.sort(np.r_[0.0, rng.uniform(0, 1, 38), 1.0])
spline_case("spline_cubic", 3, x, np.linspace(0, 1, 8)[1:-1], rng, 3)
x = np.sort(np.r_[0.0, rng.uniform(0, 1, 23), 1.0])
spline_case("spline_linear", 1, x, np.linspace(0, 1, 10)[1:-1], rng, 2)
x = np.sort(np.r_[0.0, rng.uniform(0, 1, 10), 1.0])
spline_case("spline_piecewise_constant", 0, x, np.linspace(0, 1, 6)[1:-1], rng, 2)
base = np.sort(np.r_[0.0, rng.uniform(0, 1, 14), 1.0])
# Repeated abscissae give rows with identical offsets.
x = np.sort(np.r_[base, base[3:9]])
spline_case("spline_quintic_repeated", 5, x, np.linspace(0, 1, 6)[1:-1], rng, 1)
# m == nc: interpolation at the Greville abscissae (Schoenberg-Whitney holds).
k = 3
interior = np.linspace(0, 1, 10)[1:-1]
t = np.r_[[0.0] * (k + 1), interior, [1.0] * (k + 1)]
nc = len(t) - k - 1
x = np.array([t[i + 1 : i + k + 1].mean() for i in range(nc)])
spline_case("spline_square", k, x, interior, rng, 2)

# Random banded matrices, with repeated offsets and jumps.
random_case("real_tall", "f64", 30, 4, 12, 3, rng)
random_case("complex_tall", "c64", 28, 3, 11, 2, rng)
random_case("complex_square", "c64", 9, 4, 9, 2, rng)
random_case("complex_single_band", "c64", 15, 1, 8, 2, rng)
random_case("real_underdetermined", "f64", 6, 3, 10, 1, rng)
random_case("complex_underdetermined", "c64", 5, 2, 9, 2, rng)
print(f"# generated by faer/tests/fixtures/banded_qr_reference/generate.py")
print(f"# numpy {np.__version__}, scipy {scipy.__version__} (commit b9105ccc2237f57acb1060202cd77f6dd264fb34)")
print("\n".join(out))

"""Coupled shape and connectivity optimisation for the Model 1 material complex."""

import ctypes as ct
from itertools import combinations
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from scipy.optimize import minimize


def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "quality.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffast-math",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(target),
            ],
            check=True,
        )
        return ct.CDLL(str(target))


def subdivide(x, t, r, f, ext, curves, m):
    """Bisect long edges near large movements in the pilot. Keep curve numbering fixed."""
    ns = f.max() + 1
    parent = np.arange(len(f))
    n = ns
    edges = np.unique(np.sort(np.vstack(list(curves.values())), axis=1), axis=0)
    pairs = np.array(list(combinations(range(3), 2)))
    for step in range(6):
        lengths = np.linalg.norm(x[f[:, pairs[:, 0]]] - x[f[:, pairs[:, 1]]], axis=2)
        k = lengths.argmax(1)
        L = lengths.max(1)
        take = (m[f].max(1) > 6) & (L > 34)
        ab = np.sort(f[np.arange(len(f)), pairs[k, 0]][:, None], axis=1)
        ab = np.sort(np.c_[ab, f[np.arange(len(f)), pairs[k, 1]]], axis=1)[take]
        active = np.zeros(len(x), bool)
        active[ext] = 1
        active[edges.ravel()] = 1
        chosen = []
        for u, v in ab[np.argsort(-L[take])]:
            if active[u] or active[v]:
                continue
            active[u] = active[v] = True
            chosen.append([u, v])
        if not chosen:
            break
        print("bisect", len(chosen))
        mid = np.array(chosen)
        tag = np.full(len(x) + len(mid), -1)
        tag[mid] = np.arange(len(chosen))[:, None] + len(x)

        # Repeat the lookup so both children inherit an opposite marked edge.
        def bisect(a, b):
            for l, k in combinations(range(a.shape[1]), 2):
                j = np.where((tag[a] >= 0).sum(1) >= 2)[0]
                sel = tag[a[j]]
                use = j[(sel[:, l] >= 0) & (sel[:, l] == sel[:, k])]
                new = a[use].copy()
                idx = tag[new[:, l]]
                new[:, l] = idx
                a[use, k] = idx
                if len(use):
                    a = np.vstack([a, new])
                    b = np.r_[b, b[use]]
            return a, b

        f, parent = bisect(f, parent)
        t, r = bisect(t, r)
        x = np.vstack([x, x[mid].mean(1)])
        m = np.r_[m, np.zeros(len(x) - len(m) - len(mid)), m[mid].mean(1)]
        n += len(chosen)
    order = np.r_[
        np.arange(ns), np.arange(len(x) - (n - ns), len(x)), np.arange(ns, len(x) - (n - ns))
    ]
    inv = np.argsort(order).astype("i")
    f = inv[f]
    t = inv[t]
    x = x[order]
    return x, t, r, f, parent


def optimise(lib, s, x, t, r, f, parent, e, ext, pilot):
    """Alternate reconnections and vertex relaxation, then expand the remaining bad stars."""
    fun = lib.loss
    fun.restype = ct.c_double
    fun.argtypes = [ct.c_void_p] * 3 + [
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_double,
        ct.c_void_p,
        ct.c_void_p,
    ]

    def ptr(a):
        return a.ctypes.data

    X = x.copy()
    G = np.zeros_like(x)
    S = np.empty(len(f))
    Q = np.empty(len(t))

    def get():
        fun(ptr(X), ptr(G), ptr(t), len(t), ptr(f), len(f), ptr(e), len(e), 0.2, ptr(Q), ptr(S))

    def report():
        get()
        print(
            "min",
            Q.min(),
            np.histogram(Q, [-10, 0, 0.01, 0.1, 0.18, 0.2])[0],
            "tri",
            S.min(),
            (S < 0.2).sum(),
            "tip",
            np.linalg.norm(X[e[:, 1]] - X[e[:, 0]], axis=1).max(),
            "mv",
            np.percentile(np.linalg.norm((X - x)[:ns], axis=1), [95, 99, 100]),
            flush=True,
        )

    Proj = np.zeros((len(x), 3, 3))
    diagonal = np.arange(3)
    Proj[:, diagonal, diagonal] = 1
    for label in ["Upper", "Lower", "West", "South", "North", "East"]:
        ids = np.unique(f[s[label][parent].astype(bool)])
        A = x[ids] / np.linalg.norm(x[ids], axis=1)[:, None]
        if label not in ("Upper", "Lower"):
            ll = np.c_[np.arctan2(A[:, 1], A[:, 0]), np.arcsin(A[:, 2])]
            v = np.c_[-np.sin(ll[:, 0]), np.cos(ll[:, 0]), np.zeros(len(ids))]
            b = np.cross(A, v)
            v /= np.cos(ll[:, 1:2])
            # fit the local domain rotation directly from the reference perimeter
            w = np.linalg.eigh(np.cov(ll.T))[1][:, 0]
            A = v * w[0] + b * w[1]
            A /= np.linalg.norm(A, axis=1)[:, None]
        Proj[ids] = Proj[ids] @ (np.eye(3) - A[:, :, None] * A[:, None, :])
    triples = np.c_[e[:-1, 0], e[:-1, 1], e[1:, 1]][e[:-1, 1] == e[1:, 0]].astype("i")

    def tippen(G, X, tr):
        a, b, c = tr.T
        u = X[b] - X[a]
        v = X[c] - X[b]
        A = np.linalg.norm(u, axis=1)[:, None]
        B = np.linalg.norm(v, axis=1)[:, None]
        u /= A
        v /= B
        cos = (u * v).sum(1)[:, None]
        l = cos - 0.878
        bad = l[:, 0] < 0
        l = l[bad]
        u = u[bad]
        v = v[bad]
        cos = cos[bad]
        da = (v - u * cos) / A[bad] * l * 0.35
        dc = (u - v * cos) / B[bad] * l * 0.35
        np.add.at(G, a[bad], -da)
        np.add.at(G, c[bad], dc)
        np.add.at(G, b[bad], da - dc)
        return 0.175 * (l * l).sum()

    def solve(moving, h, pen, nit):
        if not len(moving):
            return
        select = np.zeros(len(x), bool)
        select[moving] = True
        I = np.flatnonzero(select)
        T = t[select[t].any(1)]
        F = f[select[f].any(1)]
        E = e[select[e].any(1)]
        scale = np.full(len(x), np.inf)
        for j in range(4):
            a = T[:, j]
            b = T[:, (j + 1) % 4]
            l = np.linalg.norm(X[a] - X[b], axis=1)
            np.minimum.at(scale, a, l)
            np.minimum.at(scale, b, l)
        sc = scale[I, None] / np.sqrt(np.bincount(T.ravel(), minlength=len(x))[I, None])
        ref = x[I]
        start = X[I].copy()
        bb = np.flatnonzero(np.isin(I, ext))
        tr = triples[select[triples].any(1)]
        w = pen * np.where(I[:, None] < f.max() + 1, 1.0, 0.03)

        def obj(z):
            step = z.reshape(-1, 3) * sc
            step[bb] = np.einsum("ijk,ik->ij", Proj[I[bb]], step[bb])
            X[I] = start + step
            G[I] = 0
            val = fun(ptr(X), ptr(G), ptr(T), len(T), ptr(F), len(F), ptr(E), len(E), h, None, None)
            val += tippen(G, X, tr)
            delta = X[I] - ref
            grad = (G[I] + w * delta) * sc
            grad[bb] = np.einsum("ijk,ij->ik", Proj[I[bb]], grad[bb])
            return val + 0.5 * (w * delta**2).sum(), grad.ravel()

        tic = time.time()
        result = minimize(
            obj,
            np.zeros(len(I) * 3),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": nit, "ftol": 1e-15, "gtol": 1e-11, "maxcor": 6, "maxls": 50},
        )
        obj(result.x)
        print("solve", len(I), len(T), result.nit, result.fun, time.time() - tic)
        report()

    swap = lib.swapcells
    swap.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_double,
    ] + [ct.c_void_p] * 4
    ns = f.max() + 1

    def flip(h):
        nonlocal t, r, Q
        bad = np.flatnonzero(Q < h)
        bad = bad[np.argsort(Q[bad])].astype("i")
        out = np.empty((len(bad) * 26, 4), "i")
        labels = np.empty(len(out), "i")
        dead = np.zeros(len(t), "i")
        n = swap(
            ptr(X),
            len(x),
            ptr(t),
            len(t),
            ptr(r),
            int(ns),
            ptr(bad),
            len(bad),
            h,
            ptr(Q),
            ptr(dead),
            ptr(out),
            ptr(labels),
        )
        print("swap", dead.sum(), n)
        if not n:
            return
        keep = dead == 0
        t = np.vstack([t[keep], out[:n]])
        r = np.r_[r[keep], labels[:n]]
        Q = np.empty(len(t))
        get()

    def select(h):
        return np.unique(
            np.r_[
                t[Q < h].ravel(),
                f[S < h].ravel(),
                e[np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) > 2.495].ravel(),
            ]
        )

    get()
    for i in range(20):
        flip(0.216 if i < 8 else 0.206)
        mov = np.union1d(select(0.207), e)
        if i in (3, 8, 14):
            mov = np.unique(t[np.isin(t, mov).any(1)])
        solve(
            mov,
            0.206 if i < 9 else 0.202,
            max(2.0e-6, (1.0e-4 if pilot else 2.0e-4) * 0.73**i),
            120,
        )
    for i in range(6 if pilot else 12):
        flip(0.206 if i < 4 else 0.202)
        mov = select(0.2015)
        if not len(mov):
            break
        for _ in range(2 if i in (1, 5, 8) else 1):
            mov = np.unique(t[np.isin(t, mov).any(1)])
        solve(mov, 0.2015 if i < 7 else 0.2003, max(1e-12, 1e-6 * 0.25**i), 400)
    return X, t, r


def repair(grid, skin, curves, deep):
    lib = kernel()
    x = np.ascontiguousarray(grid.points, dtype=np.float64)
    t = np.ascontiguousarray(grid.cells_dict[10], dtype=np.int32)
    r = np.ascontiguousarray(grid.cell_data["Material"], dtype=np.int32)
    f = np.ascontiguousarray(skin.regular_faces, dtype=np.int32)
    deep = np.ascontiguousarray(deep, dtype=np.int32)
    if (
        t.min() < 0
        or t.max() >= len(x)
        or f.min() < 0
        or f.max() >= skin.n_points
        or deep.min() < 0
        or deep.max() >= skin.n_points
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid Model 1 coordinates or connectivity")
    ext = np.unique(
        f[
            np.logical_or.reduce(
                [skin[k] for k in ("Upper", "Lower", "West", "East", "South", "North")]
            )
        ]
    )
    pilot, _, _ = optimise(lib, skin, x, t, r, f, np.arange(len(f)), deep, ext, True)
    movement = np.linalg.norm(pilot[: skin.n_points] - x[: skin.n_points], axis=1)
    x, t, r, f, parent = subdivide(x, t.copy(), r, f.copy(), ext, curves, movement)
    X, t, r = optimise(lib, skin, x, t, r, f, parent, deep, ext, False)
    return x, X, t, r, f, parent

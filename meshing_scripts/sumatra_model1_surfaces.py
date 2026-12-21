# %% [markdown]
# # Model 1 — remesh the full surface network before volume meshing.
# Use the serial amr-dev kernel after running sumatra_model1.py. The input
# checkpoint supplies the original contact geometry. Its volume cells are
# discarded before filling the six corrected shells. Outputs go to mmgs_all.
# A surface pass only certifies triangles. Check volumes.json separately.

# %%
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyvista as pv
import vtk
from scipy.spatial import cKDTree

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
folder = root / "output/model_1"
out = folder / "mmgs_all"
out.mkdir(exist_ok=True)
petsc = Path(os.getenv("PETSC_DIR") or Path(sys.prefix) / "opt/petsc")
mmgs = next(
    p / "bin/mmgs_O3"
    for p in (petsc / os.getenv("PETSC_ARCH", ""), petsc, Path(sys.prefix) / "opt/petsc")
    if (p / "bin/mmgs_O3").is_file()
)

# %% Recover each material pair from DMPlex support, including exterior facets.
with h5py.File(folder / "conforming.h5") as h:

    def label(name, tag=1):
        return h[f"labels/{name}/{tag}/indices"][:].ravel().astype(int)

    sizes = h["topology/cones"][:].ravel()
    nc, nv, nf, ne = (int((sizes == n).sum()) for n in (4, 0, 3, 2))
    assert np.array_equal(sizes, np.repeat([4, 0, 3, 2], [nc, nv, nf, ne]))
    assert np.array_equal(h["topology/order"][:].ravel(), np.arange(len(sizes)))
    x = h["geometry/vertices"][:] * 6371.0
    topo = h["topology/cells"]
    material = np.zeros(nc, np.int8)
    for k in range(1, 7):
        material[label("Material", k)] = k
    assert material.min() > 0
    start = nc + nv
    cf = topo[: 4 * nc, 0].reshape(-1, 4) - start
    lo, hi = np.full(nf, 7, np.int8), np.zeros(nf, np.int8)
    np.minimum.at(lo, cf, material[:, None])
    np.maximum.at(hi, cf, material[:, None])
    hi[np.bincount(cf.ravel()) == 1] = 0
    ids = np.flatnonzero(lo != hi)
    sides = np.c_[lo[ids], hi[ids]]
    edges = topo[4 * nc + 3 * nf :, 0].reshape(-1, 2) - nc
    fe = topo[4 * nc : 4 * nc + 3 * nf, 0].reshape(-1, 3)[ids] - (start + nf)
    vertices = np.sort(edges[fe].reshape(-1, 6), axis=1)
    assert np.array_equal(vertices[:, ::2], vertices[:, 1::2])
    tri = vertices[:, ::2].copy()
    curves = {
        name: edges[label(name) - (start + nf)] for name in ("SundaTrench", "SlabEdge", "SlabTip")
    }
    labels = {}
    for name in h["labels"]:
        if name in {"celltype", "Elements", "Material", "UW_Boundaries", "All_Boundaries"}:
            continue
        for tag in h["labels"][name]:
            a = label(name, tag) - start
            a = a[(a >= 0) & (a < nf)]
            if len(a):
                labels[name] = np.isin(ids, a)
                assert labels[name].sum() == len(a)
    del cf, edges, fe, lo, hi, sizes

_, ref = np.unique(np.column_stack([sides, *labels.values()]), axis=0, return_inverse=True)
ref = ref.ravel() + 1


def surface(x, t):
    return pv.PolyData(x, np.c_[np.full(len(t), 3), t])


def quality(x, t):
    return np.asarray(surface(x, t).cell_quality("scaled_jacobian")["scaled_jacobian"])


def edge_table(t):
    e = np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    key = e[:, 0].astype(np.int64) * nv + e[:, 1]
    order = key.argsort()
    first = np.r_[0, np.where(np.diff(key[order]))[0] + 1]
    return e[order[first]], order, first, np.diff(np.r_[first, len(order)])


def boundaries(t):
    e, order, first, count = edge_table(t)
    tags = ref[order // 3]
    mask = (count != 2) | (tags[first] != tags[first + count - 1])
    return e[mask]


seams = boundaries(tri)
rim_nodes = np.unique(np.vstack([seams, *curves.values()]))
q0 = quality(x, tri)


def remesh(x, tri, refs, protected, name):
    with TemporaryDirectory() as work:
        src, dst = (Path(work) / name for name in ("source.mesh", "trial.mesh"))
        with src.open("w") as f:
            print("MeshVersionFormatted 2\nDimension 3\nVertices", len(x), sep="\n", file=f)
            np.savetxt(f, np.c_[x, np.zeros(len(x))], fmt="%.17g %.17g %.17g %d")
            print("Triangles", len(tri), sep="\n", file=f)
            np.savetxt(f, np.c_[tri + 1, refs], fmt="%d")

            print("Edges", len(protected), sep="\n", file=f)
            np.savetxt(f, np.c_[protected + 1, np.ones(len(protected))], fmt="%d")
            print("RequiredEdges", len(protected), sep="\n", file=f)
            np.savetxt(f, np.arange(1, len(protected) + 1), fmt="%d")
            print("End", file=f)
        run = subprocess.run(
            [mmgs, "-in", src, "-out", dst, "-optim", "-noinsert", "-nomove", "-v", "5"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (out / f"{name}.log").write_text(run.stdout)
        run.check_returncode()
        tokens = dst.read_text().split()
        i = tokens.index("Vertices")
        n = int(tokens[i + 1])
        coords = np.array(tokens[i + 2 : i + 2 + 4 * n], float).reshape(-1, 4)[:, :3]
        err, perm = cKDTree(x).query(coords)
        print("Vertex error (km)", err.max(), n)
        assert n == len(x) == len(np.unique(perm)) and err.max() < 1e-8
        i = tokens.index("Triangles")
        nt = int(tokens[i + 1])
        rows = np.array(tokens[i + 2 : i + 2 + 4 * nt], int).reshape(-1, 4)
        return perm[rows[:, :3] - 1], rows[:, 3]


# %% Run MMGS once per patch, sharing the same vertex IDs across contacts.
def pair(a, b):
    return (a, b) if a < b else (b, a)


def patch_trials():
    suggestions = set()
    for tag in np.unique(ref):
        subset = tri[ref == tag]
        nodes, inv = np.unique(subset, return_inverse=True)
        t = inv.reshape(-1, 3)
        e, _, _, cnt = edge_table(t)
        rim = e[cnt != 2]
        t = (
            surface(x[nodes], t)
            .compute_normals(split_vertices=False, consistent_normals=True)
            .regular_faces
        )
        new, refs = remesh(x[nodes], t, np.full(len(t), tag), rim, f"patch_{tag}")
        assert (refs == tag).all()
        new_edges, _, _, degree = edge_table(new)
        assert np.array_equal(new_edges[degree != 2], rim)
        diff = set(map(tuple, new_edges)) - set(map(tuple, e))
        suggestions.update(pair(int(nodes[a]), int(nodes[b])) for a, b in diff)
    return suggestions


suggestions = patch_trials()
print("MMGS proposed", len(suggestions), "new diagonals")


# %% Transfer a swap only if the two children improve their worst angle.
# Do not move a contact across a crease or existing feature line.
def swaps(points, faces, proposed):
    t = faces.copy()
    e, order, first, count = edge_table(t)
    k = first[count == 2]
    u, v = order[k], order[k + 1]
    a, b = e[count == 2].T
    i, j = u // 3, v // 3
    c, d = t[i, (u + 2) % 3], t[j, (v + 2) % 3]
    allowed = (ref[i] == ref[j]) & (c != d)
    diagonal = np.minimum(c, d).astype(np.int64) * nv + np.maximum(c, d)
    allowed &= np.isin(diagonal, [int(m) * nv + n for m, n in proposed])
    allowed &= ~np.isin(diagonal, e[:, 0].astype(np.int64) * nv + e[:, 1])
    i, j, a, b, c, d = (arr[allowed] for arr in (i, j, a, b, c, d))
    A, B, C, D = (points[arr] for arr in (a, b, c, d))
    M = np.stack([B - A, C - D], axis=2)
    mt = M.swapaxes(1, 2)
    params = np.linalg.solve(mt @ M + 1e-14 * np.eye(2), mt @ (C - A)[:, :, None])
    offset = np.linalg.norm((M @ params)[:, :, 0] - (C - A), axis=1)
    convex = ((params > 0) & (params < 1)).all(axis=(1, 2))
    new = np.stack((np.c_[c, d, b], np.c_[d, c, a]), axis=1)
    q = quality(points, t)
    gain = quality(points, new.reshape(-1, 3)).reshape(-1, 2).min(1) - np.minimum(q[i], q[j])
    good = convex & (gain > 1e-6) & (offset < 0.05)
    used = set()
    for l in np.argsort(-gain):
        if good[l] and i[l] not in used and j[l] not in used:
            t[[i[l], j[l]]] = new[l]
            used.update([i[l], j[l]])
    assert np.array_equal(boundaries(t), seams)
    print("Swaps accepted", len(used) // 2)
    return t


# %% Stitch the open rims once. Gaussian diffusion along each outline
# keeps branch points shared, including where the trench meets a wall.
from scipy.optimize import minimize
from scipy.sparse import coo_matrix

source = Path.home() / "phd_tg/phd_b2023/model_shapes_3d/model_83_120_-18_25_rot/qgis_files"
sw, se, ne, nw = np.loadtxt(source / "rotated_box_coords.txt", delimiter=",").reshape(4, -1, 2)[
    :, 0
]
basis = np.stack([se - sw, nw - sw])


def coordinates(p):
    a, b, c = p.T
    ll = np.degrees(np.c_[np.arctan2(b, a), np.arctan2(c, np.hypot(a, b))])
    return np.c_[(ll - sw) @ np.linalg.inv(basis), np.linalg.norm(p, axis=1)]


def xyz(z):
    lon, lat = np.radians(sw + z[:, :2] @ basis).T
    return z[:, 2, None] * np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]


wallmask = np.zeros((nv, 3), bool)
for k, name in enumerate(["West", "East", "South", "North", "Lower", "Upper"]):
    wallmask[tri[labels[name]], k // 2] = True
original_coords = coordinates(x)


def project(p, ids):
    z = coordinates(p)
    m = wallmask[ids]
    z[m] = original_coords[ids][m]
    return xyz(z)


def contours(p, edges):
    a, b = np.vstack([edges, edges[:, ::-1]]).T
    degree = np.bincount(a, minlength=nv)
    ids = np.flatnonzero(degree == 2)
    u, v = b[np.argsort(a)][np.cumsum(degree)[ids, None] - [1, 2]].T
    y = p.copy()
    for _ in range(5):
        l = np.linalg.norm(y[u] - y[ids], axis=1)
        r = np.linalg.norm(y[v] - y[ids], axis=1)
        target = (y[u] * r[:, None] + y[v] * l[:, None]) / (l + r)[:, None]
        y[ids] = 0.55 * y[ids] + 0.45 * target
    return y


def diffuse(p, t):
    e, _, _, _ = edge_table(t)
    a, b = np.vstack([e, e[:, ::-1]]).T
    lengths = np.linalg.norm(p[a] - p[b], axis=1)
    h = np.full(nv, np.inf)
    np.minimum.at(h, a, lengths)
    w = 1 / lengths
    W = coo_matrix((w / np.bincount(a, w, minlength=nv)[a], (a, b)), shape=(nv, nv)).tocsr()
    y = contours(p, seams)
    delta = y - p
    # Fade the shared curve motion into both adjacent surfaces.
    for _ in range(5):
        delta = 0.8 * (W @ delta)
        delta[rim_nodes] = y[rim_nodes] - p[rim_nodes]
    ids = np.unique(t)
    delta *= np.minimum(
        1, np.minimum(0.36 * h, 4) / np.maximum(1e-12, np.linalg.norm(delta, axis=1))
    )[:, None]
    result = p.copy()
    result[ids] = project(p[ids] + delta[ids], ids)
    return result


def normals(p, t):
    a, b, c = p[t].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    return n / np.linalg.norm(n, axis=1)[:, None]


# %% Improve the worst corner of each affected triangle. Penalise the
# signed projected area so an inverted face cannot count as a good one.
def separators(points, t, pairs):
    # Find an original separating axis for each pair of disjoint triangles.
    A, B = points[t[pairs]].transpose(1, 0, 2, 3)
    u, v = np.roll(A, 1, axis=1) - A, np.roll(B, 1, axis=1) - B
    na, nb = np.cross(u[:, 0], u[:, 1]), np.cross(v[:, 0], v[:, 1])
    axes = np.concatenate(
        [
            na[:, None],
            nb[:, None],
            np.cross(u[:, :, None], v[:, None, :]).reshape(-1, 9, 3),
            np.cross(u, na[:, None]),
            np.cross(v, nb[:, None]),
        ],
        axis=1,
    )
    axes = np.concatenate([axes, -axes], axis=1)
    axes /= np.maximum(1e-14, np.linalg.norm(axes, axis=-1, keepdims=True))
    gaps = ((B - A[:, :1]) @ axes.swapaxes(1, 2)).min(1) - (
        (A - A[:, :1]) @ axes.swapaxes(1, 2)
    ).max(1)
    assert gaps.max(1).min() > 0
    return axes[np.arange(len(A)), gaps.argmax(1)], np.minimum(0.05, gaps.max(1) * 0.4)


def folds(p, t):
    e, order, first, count = edge_table(t)
    assert np.all(count == 2)
    a, b = e.T
    u, v = order[first], order[first + 1]
    c, d = t[u // 3, (u + 2) % 3], t[v // 3, (v + 2) % 3]
    l = p[b] - p[a]
    i, j = np.cross(l, p[c] - p[a]), np.cross(l, p[d] - p[a])
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(i, j), axis=1), (i * j).sum(1)))
    return angles, np.c_[a, b, c, d]


def hinges(p, t):
    pieces = []
    for k in range(1, 7):
        ang, quad = folds(p, t[(sides == k).any(1)])
        pieces.append(quad[ang < 35])
    return np.unique(np.vstack(pieces), axis=0)


def hinge_values(p, h):
    a, b, c, d = p[h].transpose(1, 0, 2)
    l, u, v = b - a, c - a, d - a
    weight = np.linalg.norm(l, axis=1) / (
        np.linalg.norm(np.cross(l, u), axis=1) * np.linalg.norm(np.cross(l, v), axis=1)
    )
    return (l * np.cross(u, v)).sum(1), weight


def corners(edges):
    a, b = np.vstack([edges, edges[:, ::-1]]).T
    mid = np.flatnonzero(np.bincount(a, minlength=nv) == 2)
    left, right = b[np.argsort(a)][np.cumsum(np.bincount(a))[mid, None] - [1, 2]].T
    return np.c_[left, mid, right]


def bend_penalty(P):
    a, b, c = P.transpose(1, 0, 2)
    u, v = b - a, c - b
    l, r = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    u /= l[:, None]
    v /= r[:, None]
    cos = (u * v).sum(1)
    diff = np.minimum(0, cos - 0.65)
    g = (v - cos[:, None] * u) * (diff / l)[:, None]
    h = (u - cos[:, None] * v) * (diff / r)[:, None]
    return diff, np.stack([-g, g - h, h], axis=1)


def improve(p, t, base, pairs, target=0.225):
    if len(pairs):
        axis, gap = separators(base, t, pairs)
        sep = t[pairs]
    n = normals(base, t)
    hinges0 = hinges(p, t)
    orient = np.sign(hinge_values(base, hinges0)[0])
    turns = np.unique(np.vstack([corners(seams), *(corners(e) for e in curves.values())]), axis=0)
    for it in range(6):
        q = quality(p, t) * np.sum(normals(p, t) * n, axis=1)
        bad = q < target - 0.001
        print("Surface pass", it, q.min(), bad.sum(), (q <= 0.2).sum())
        if len(pairs):
            a, b = p[sep].transpose(1, 0, 2, 3)
            sep_error = ((b[:, :, None] - a[:, None, :]) * axis[:, None, None]).sum(3).min((1, 2))
            bad[pairs[sep_error < gap * 0.8]] = True
        vols, hfactor = hinge_values(p, hinges0)
        hfactor *= orient
        tight = vols * hfactor < 0.22
        sharp = bend_penalty(p[turns])[0] < -0.03
        print("folds/bends", tight.sum(), sharp.sum())
        if not bad.any() and not tight.any() and not sharp.any():
            break
        ids = np.unique(np.r_[t[bad].ravel(), hinges0[tight].ravel(), turns[sharp].ravel()])
        selection = np.isin(t, ids).any(1)
        faces = t[selection]
        N = n[selection]
        lookup = np.full(nv, len(ids))
        lookup[ids] = np.arange(len(ids))
        indices = lookup[faces]
        if len(pairs):
            ia, ib = lookup[sep].transpose(1, 0, 2)
            pa, pb = p[sep].transpose(1, 0, 2, 3)
        H = lookup[hinges0]
        T = lookup[turns]
        points = p[faces]
        lengths = np.linalg.norm(points - np.roll(points, 1, axis=1), axis=2)
        scale = np.full(len(ids) + 1, np.inf)
        np.minimum.at(scale, indices.ravel(), np.repeat(lengths.min(1), 3))
        scale = scale[:-1]
        # Tangent projection in geographic coordinates at each active node.
        z = coordinates(p[ids])
        tangent = np.array([xyz(z + step) - p[ids] for step in np.eye(3) * 1e-6]).transpose(1, 2, 0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None, :]
        tangent *= ~wallmask[ids, None, :]
        tangent *= scale[:, None, None]

        def loss(d):
            delta = np.einsum("ijk,ik->ij", tangent, d.reshape(-1, 3))
            X = points + np.vstack([delta, [0, 0, 0]])[indices]
            u = np.roll(X, -1, axis=1) - X
            v = np.roll(X, 1, axis=1) - X
            l2 = np.maximum(1e-24, (u * u).sum(2))
            m2 = np.maximum(1e-24, (v * v).sum(2))
            factor = 2 / np.sqrt(3 * l2 * m2)
            value = factor * (np.cross(u, v) * N[:, None, :]).sum(2)
            error = np.minimum(0, value - target)
            du = factor[:, :, None] * np.cross(v, N[:, None, :]) - (value / l2)[:, :, None] * u
            dv = factor[:, :, None] * np.cross(N[:, None, :], u) - (value / m2)[:, :, None] * v
            du *= error[:, :, None]
            dv *= error[:, :, None]
            g = np.roll(du, 1, axis=1) + np.roll(dv, -1, axis=1) - du - dv
            grad = np.column_stack(
                [
                    np.bincount(indices.ravel(), g[:, :, j].ravel(), minlength=len(ids) + 1)[:-1]
                    for j in range(3)
                ]
            )
            penalty = 0
            if len(pairs):
                shifted = np.vstack([delta, [0, 0, 0]])
                distance = (pb + shifted[ib])[:, :, None] - (pa + shifted[ia])[:, None, :]
                violation = np.minimum(
                    0, (distance * axis[:, None, None]).sum(3) - gap[:, None, None]
                )
                penalty = (violation**2).sum()
                derivative = violation[:, :, :, None] * axis[:, None, None]
                add = np.zeros((len(ids) + 1, 3))
                np.add.at(add, ib, derivative.sum(2))
                np.add.at(add, ia, -derivative.sum(1))
                grad += add[:-1]
            shifted = np.vstack([delta, [0, 0, 0]])
            A, B, C, D = (p[hinges0] + shifted[H]).transpose(1, 0, 2)
            L, U, V = B - A, C - A, D - A
            err = np.minimum(0, (L * np.cross(U, V)).sum(1) * hfactor - 0.245)
            gb, gc, gd = np.cross(U, V), np.cross(V, L), np.cross(L, U)
            gradients = (
                np.stack([-gb - gc - gd, gb, gc, gd], axis=1) * (err * hfactor)[:, None, None]
            )
            bends, db = bend_penalty(p[turns] + shifted[T])
            add = np.zeros((len(ids) + 1, 3))
            np.add.at(add, H, gradients)
            np.add.at(add, T, 0.04 * db)
            grad += add[:-1]
            penalty += err @ err + 0.04 * (bends @ bends)
            motion = p[ids] + delta - base[ids]
            mag = np.linalg.norm(motion, axis=1)
            excess = np.maximum(0, mag - 4)
            weight = 0.00015 if it < 4 else 0.000018
            penalty += weight * (excess @ excess)
            grad += weight * motion * (excess / np.maximum(mag, 1e-12))[:, None]
            reg = 2e-4
            return (
                0.5 * (penalty + (error**2).sum() + reg * (d @ d)),
                np.einsum("ijk,ij->ik", tangent, grad).ravel() + reg * d,
            )

        sol = minimize(
            loss,
            np.zeros(3 * len(ids)),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=90, ftol=1e-13),
        )
        p[ids] = project(p[ids] + np.einsum("ijk,ik->ij", tangent, sol.x.reshape(-1, 3)), ids)
    return p


# %% Test disjoint triangles for crossings, grouping by size to prune distant pairs.
def intersecting(xyz, f):
    a = xyz[f]
    lo = a.min(1)
    hi = a.max(1)
    centers = (lo + hi) / 2
    r = np.linalg.norm((lo - hi) / 2, axis=1)
    groups = np.floor(np.log2(np.maximum(1, r))).astype(int)
    groups = [np.flatnonzero(groups == k) for k in np.unique(groups)]
    bad = []
    for k, g in enumerate(groups):
        t = cKDTree(centers[g])
        for h in groups[k:]:
            l = t.sparse_distance_matrix(
                cKDTree(centers[h]), r[g].max() + r[h].max(), output_type="coo_matrix"
            )
            i, j = g[l.row], h[l.col]
            ok = ((lo[i] <= hi[j]) & (hi[i] >= lo[j])).all(1)
            if g is h:
                ok &= i < j
            i, j = i[ok], j[ok]
            ok = ~(f[i, :, None] == f[j, None, :]).any((1, 2))
            for u, v in zip(i[ok], j[ok]):
                if vtk.vtkTriangle.TrianglesIntersect(*a[u], *a[v]):
                    bad.append((u, v))
    return np.array(bad, dtype=int).reshape(-1, 2)


clean = swaps(x, tri, suggestions)
initial = diffuse(x, clean)
y = initial.copy()
pairs = np.empty((0, 2), int)
for attempt in range(8):
    y = improve(y, clean, x, pairs)
    q = quality(y, clean)
    print(
        "Final surface quality",
        q.min(),
        (q <= 0.2).sum(),
        "shift",
        np.percentile(np.linalg.norm(y[rim_nodes] - x[rim_nodes], axis=1), [50, 95, 100]),
    )
    crossings = intersecting(y, clean)
    print("Crossings", len(crossings))
    if not len(crossings):
        break
    pairs = np.unique(np.vstack([pairs, crossings]), axis=0)
assert not len(crossings) and q.min() > 0.2
# A straight outline has a zero turning angle. Larger values mean sharper bends.


# %% Report each named surface once, even where two horizons coincide.
def bend_angles(p, e):
    a, b, c = p[corners(e)].transpose(1, 0, 2)
    u, v = b - a, c - b
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1)))


motion = np.linalg.norm(y - x, axis=1)


def stats(d):
    return dict(median=float(np.median(d)), p95=float(np.percentile(d, 95)), maximum=float(d.max()))


def rim(t):
    e, _, _, count = edge_table(t)
    return e[count == 1]


def metrics(mask):
    before, after = q0[mask], q[mask]
    edges = rim(tri[mask])
    assert np.array_equal(edges, rim(clean[mask]))
    result = dict(
        faces=int(mask.sum()),
        before_min=float(before.min()),
        after_min=float(after.min()),
        before_le_02=int((before <= 0.2).sum()),
        after_le_02=int((after <= 0.2).sum()),
        before_median=float(np.median(before)),
        after_median=float(np.median(after)),
        displacement_km=stats(motion[np.unique(tri[mask])]),
    )
    if len(edges):
        result["rim_motion_km"] = stats(motion[np.unique(edges)])
        result["branch_vertices"] = int((np.bincount(edges.ravel()) > 2).sum())
    return result


report = dict(
    surface={k: metrics(m) for k, m in labels.items()},
    all_faces=metrics(np.ones(len(q), bool)),
    curves={},
)
for name, e in dict(curves, AllSeams=seams).items():
    report["curves"][name] = dict(
        edges=len(e),
        displacement_km=stats(motion[np.unique(e)]),
        bend_before_deg=stats(bend_angles(x, e)),
        bend_after_deg=stats(bend_angles(y, e)),
    )
assert all(set(map(tuple, np.sort(e, axis=1))) <= set(map(tuple, seams)) for e in curves.values())
report["shell_min_angles_deg"] = {
    str(k): float(folds(y, clean[(sides == k).any(1)])[0].min()) for k in range(1, 7)
}
assert all(v.get("branch_vertices", 0) == 0 for v in report["surface"].values())
print(report["curves"])
(out / "surfaces.json").write_text(json.dumps(report, indent=2))


def dataset(p, t, values):
    ids, local = np.unique(t, return_inverse=True)
    obj = surface(p[ids], local.reshape(-1, 3))
    obj.point_data["ModelVertex"] = ids
    obj.point_data["Displacement (km)"] = motion[ids]
    obj.cell_data["Scaled Jacobian"] = values
    obj.cell_data["Materials"] = sides
    for name, m in labels.items():
        obj.cell_data[name] = m.astype(np.uint8)
    return obj


before = dataset(x, tri, q0)
after = dataset(y, clean, q)
after.save(out / "surfaces.vtp")


def polyline(p, e):
    ids, local = np.unique(e, return_inverse=True)
    obj = pv.PolyData()
    obj.points = p[ids]
    obj.lines = np.c_[np.full(len(e), 2), local.reshape(-1, 2)]
    obj.point_data["ModelVertex"] = ids
    obj.point_data["Displacement (km)"] = motion[ids]
    return obj


lines = polyline(y, seams)
for name, e in curves.items():
    keys = set(map(tuple, np.sort(e, axis=1)))
    lines.cell_data[name] = np.array([tuple(edge) in keys for edge in seams], np.uint8)
lines.save(out / "outlines.vtp")


# %% Inspect the two rims and the full geological network.
def show(plot, name):
    plot.screenshot(out / f"{name}.png")
    page = out / f"{name}.html"
    plot.trame.export_html(page)
    if plot.notebook:
        from IPython.display import display
        from html import escape

        display(
            {
                "text/html": f'<iframe style="width:100%;aspect-ratio:1.8;border:0" srcdoc="{escape(page.read_text())}"></iframe>'
            },
            raw=True,
        )
    elif not plot.off_screen:
        plot.show()
    plot.close()


def comparison(name):
    plot = pv.Plotter(shape=(1, 2), window_size=(1540, 840), border=False)
    edge = curves[name]
    ids = np.unique(edge)
    center = x[ids[np.argmin(np.abs(x[ids, 2]))]]
    view = center / np.linalg.norm(center)
    for col, (p, data, title) in enumerate([(x, before, "Original"), (y, after, "Smoothed")]):
        plot.subplot(0, col)
        plot.set_background("#f7f9fa")
        patch = data.extract_cells(labels["SlabCrustTop"])
        plot.add_mesh(
            patch,
            scalars="Scaled Jacobian",
            cmap="RdYlBu",
            clim=(0, 1),
            lighting=False,
            show_edges=True,
            edge_color="#384c5c",
            show_scalar_bar=False,
        )
        plot.add_mesh(polyline(p, edge), color="#bc1558", line_width=6, lighting=False)
        plot.camera_position = [center + view * 5000, center, (0, 0, 1)]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 95
        plot.reset_camera_clipping_range()
        plot.add_text(title, position="lower_left", font_size=15, color="#112739", shadow=False)
    plot.link_views()
    show(plot, name)


comparison("SundaTrench")
comparison("SlabTip")

plot = pv.Plotter(window_size=(1540, 840))
plot.set_background("#f7f9fa")
for name, color in [
    ("OceanicCrustTop", "#17777e"),
    ("SlabCrustTop", "#de5b49"),
    ("SlabCrustBottom", "#dc913b"),
    ("SlabLithosphereBottom", "#813344"),
    ("OceanicLithosphereBottom", "#3495b2"),
    ("UpperPlateBottom", "#f2b742"),
]:
    plot.add_mesh(
        after.extract_cells(labels[name]), scalars=None, color=color, opacity=0.84, label=name
    )
plot.add_mesh(lines.extract_cells(lines["SundaTrench"] == 1), color="#172a49", line_width=4)
plot.view_vector(x[rim_nodes].mean(0) + np.array([0, 0, -8500]), viewup=(0, 0, 1))
plot.enable_parallel_projection()
plot.reset_camera()
plot.add_legend(size=(0.22, 0.24), bcolor="#e2e9f2", loc="lower left")
show(plot, "network")

# Zoom to the largest displacement on the slab tip. Keep a common camera.
tip = curves["SlabTip"]
ids = np.unique(tip)
peak = ids[np.argmax(motion[ids])]
centre = (x[peak] + y[peak]) / 2
plot = pv.Plotter(window_size=(1320, 850))
plot.set_background("#f7f9fa")
for p, color, name in [(x, "#697886", "Original"), (y, "#c1235c", "Smoothed")]:
    plot.add_mesh(polyline(p, tip), line_width=5, color=color, label=name)
    plot.add_points(p[[peak]], color=color, point_size=17, render_points_as_spheres=True)
plot.add_mesh(pv.Line(x[peak], y[peak]), color="#182b40", line_width=3)
plot.add_text(f"Slab tip   |   maximum shift {motion[peak]:.2f} km", font_size=16, color="#142640")
plot.add_legend(size=(0.2, 0.12), loc="lower left", bcolor="#ebeff2")
view = np.cross(centre, [1, 0, 0])
view = view / np.linalg.norm(view)
plot.camera_position = [centre + view * 5000, centre, centre]
plot.enable_parallel_projection()
plot.camera.parallel_scale = 85
plot.reset_camera_clipping_range()
show(plot, "peak")

# %% Embed the corrected patches using the same shared triangulation on both sides.
from underworld3.utilities import place_surface as ps


def packed(t, n):
    a, b, c = np.sort(t.astype(np.int64), axis=1).T
    return (a * n + b) * n + c


def verify_fill(c, local, n):
    f = c[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    key = packed(f, n)
    order = np.argsort(key)
    match = np.flatnonzero(np.diff(key[order]) == 0)
    assert np.all(np.diff(match) > 1)
    a, b, d = f.T
    parity = (a > b) ^ (a > d) ^ (b > d)
    assert np.all(parity[order[match]] != parity[order[match + 1]])
    single = np.ones(len(order), bool)
    single[match] = False
    single[match + 1] = False
    np.testing.assert_array_equal(key[order[single]], np.sort(packed(local, n)))


def embed(y, clean, sides):
    nodes = np.unique(clean)
    g = np.full(len(y), -1)
    g[nodes] = np.arange(len(nodes))
    pts = [y[nodes]]
    cells = []
    codes = []
    offset = len(nodes)
    for code in (4, 3, 1, 2, 5, 6):
        ids, local = np.unique(clean[(sides == code).any(1)], return_inverse=True)
        local = local.reshape(-1, 3)
        print("Filling material", code, len(ids))
        points, tet, moved, n = ps._gmsh_fill_plain_3d(y[ids], local, 80.0 if code == 6 else 20.0)
        assert not moved and n == len(ids)
        verify_fill(tet, local, len(points))
        cells.append(np.r_[g[ids], offset + np.arange(len(points) - n)][tet])
        pts.append(points[n:])
        offset += len(points) - n
        codes.append(np.full(len(tet), code, np.int32))
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: np.vstack(cells)}, np.vstack(pts))
    grid.cell_data["Material"] = np.concatenate(codes)
    grid.point_data["ModelVertex"] = np.r_[nodes, np.full(offset - len(nodes), -1)]
    grid = grid.cell_quality("scaled_jacobian")
    quality3 = grid.cell_data["scaled_jacobian"]
    print(
        "Embedded cells, minimum, median, count <=0.2",
        len(quality3),
        quality3.min(),
        np.median(quality3),
        (quality3 <= 0.2).sum(),
    )
    assert quality3.min() > 0
    grid.save(out / "volume_trial.vtu")
    return grid


grid = embed(y, clean, sides)


# %% Cut through the new tetrahedra across central Sumatra.
def section_view(grid):
    trench = y[np.unique(curves["SundaTrench"])]
    centre = trench[np.argmin(abs(np.degrees(np.arcsin(trench[:, 2] / 6371)) + 2))] / 6371
    east = np.cross([0, 0, 1], centre)
    east /= np.linalg.norm(east)
    axis = (east + np.cross(centre, east)) / np.sqrt(2)
    cut = grid.slice(normal=np.cross(centre, axis), origin=(0, 0, 0))
    p = cut.points
    cut.points = np.c_[
        6371 * np.arctan2(p @ axis, p @ centre), np.zeros(len(p)), np.linalg.norm(p, axis=1) - 6371
    ]
    section = cut.clip_box(bounds=(-370, 760, -1, 1, -460, 1), invert=False)
    plot = pv.Plotter(window_size=(1500, 820))
    plot.set_background("#f7f9fa")
    colors = ["#14b4be", "#22618a", "#ed6449", "#983858", "#edb44d", "#9faebb"]
    names = [
        "Oceanic crust",
        "Oceanic mantle",
        "Slab crust",
        "Slab mantle",
        "Upper plate",
        "Mantle",
    ]
    for i, (name, color) in enumerate(zip(names, colors), 1):
        patch = section.extract_cells(section["Material"] == i)
        if patch.n_cells:
            plot.add_mesh(
                patch,
                color=color,
                lighting=False,
                label=name,
                show_edges=True,
                edge_opacity=0.23,
                edge_color="#274257",
            )
    plot.add_legend(bcolor="#edf2f6", size=(0.18, 0.23), loc="lower right")
    plot.add_text("Sumatra   /   Remeshed section", font_size=16, color="#253b51")
    plot.camera_position = [(195, -2000, -230), (195, 0, -230), (0, 0, 1)]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 330
    show(plot, "section")


section_view(grid)

# %% Export a separate UW3 trial checkpoint with the same DMPlex label values.
from enum import Enum
import underworld3 as uw
from petsc4py import PETSc


def checkpoint(grid):
    X = grid.points
    cells = grid.cells_dict[10]
    region = grid.cell_data["Material"]
    original = grid.point_data["ModelVertex"]
    ids = np.flatnonzero(original >= 0)
    new = np.full(nv, -1)
    new[original[ids]] = ids
    assert (new[clean] >= 0).all()
    np.testing.assert_allclose(X[ids], y[original[ids]], rtol=0, atol=1e-8)
    materials = [
        "OceanicCrust",
        "OceanicMantle",
        "SlabCrust",
        "SlabMantle",
        "OverridingPlate",
        "Mantle",
    ]
    R = 6371.0
    dm = PETSc.DMPlex().createFromCellList(
        3,
        np.ascontiguousarray(cells[:, [1, 0, 2, 3]], dtype=PETSc.IntType),
        np.ascontiguousarray(X / R),
        interpolate=True,
        comm=PETSc.COMM_WORLD,
    )

    v0, v1 = dm.getDepthStratum(0)
    assert v1 - v0 == len(X) and dm.getHeightStratum(0) == (0, len(cells))

    def label(name, value, points):
        if not dm.hasLabel(name):
            dm.createLabel(name)
        index = PETSc.IS().createGeneral(
            np.asarray(points, dtype=PETSc.IntType), comm=PETSc.COMM_SELF
        )
        dm.getLabel(name).setStratumIS(value, index)
        index.destroy()

    label("Elements", 99999, np.arange(len(cells)))
    for value, name in enumerate(materials, 1):
        points = np.flatnonzero(region == value)
        label("Material", value, points)

    def entities(f):
        return np.array(
            [dm.getFullJoin(row).item() for row in np.asarray(f + v0, dtype=PETSc.IntType)]
        )

    codes = dict(Lower=1, Upper=2, South=3, North=4, West=5, East=6)
    exterior = []
    for name, code in codes.items():
        f = entities(new[clean[labels[name]]])
        label(name, code, f)
        dm.labelComplete(dm.getLabel(name))
        exterior.extend(f)
    label("All_Boundaries", 1001, exterior)
    contacts = [
        "OceanicMoho",
        "CrustJoin",
        "LithosphereJoin",
        "OceanicLAB",
        "SlabMoho",
        "Megathrust",
        "SlabCrustMantleContact",
        "SlabMantleContact",
        "UpperPlateBase",
    ]
    for code, name in enumerate(contacts, 11):
        codes[name] = code
        f = entities(new[clean[labels[name]]])
        assert all(dm.getSupportSize(int(face)) == 2 for face in f)
        label(name, code, f)
    volumes = {name: np.flatnonzero(region == code) for code, name in enumerate(materials, 1)}
    volumes["OceanicLithosphere"] = volumes["OceanicMantle"]
    volumes["SlabLithosphere"] = volumes["SlabMantle"]
    objects = uw.meshing.label_geological_objects(
        dm,
        polylines={k: new[e] for k, e in curves.items()},
        surfaces={k: new[clean[m]] for k, m in labels.items() if k not in codes},
        volumes=volumes,
    )
    model = uw.discretisation.Mesh(
        dm,
        degree=1,
        boundaries=Enum("boundaries", codes),
        coordinate_system_type=uw.coordinates.CoordinateSystemType.SPHERICAL,
    )
    path = out / "volume_trial.h5"
    model.write(str(path), petsc_format=True)
    with h5py.File(path) as h:
        for name, count in objects.items():
            assert len(h[f"labels/{name}/1/indices"]) == count
        for name in contacts:
            assert len(h[f"labels/{name}/{codes[name]}/indices"]) == labels[name].sum()
        assert len(h["labels/All_Boundaries/1001/indices"]) == len(exterior)
    print("Verified", path)


checkpoint(grid)


# %% Track volume quality separately. Surface acceptance does not imply
# that the tetrahedra satisfy the same limit.
def volume_statistics(mesh):
    q = mesh.cell_data["scaled_jacobian"]
    report = dict(
        nodes=mesh.n_points,
        cells=len(q),
        minimum=float(q.min()),
        median=float(np.median(q)),
        le_02=int((q <= 0.2).sum()),
        le_001=int((q <= 0.01).sum()),
        inverted=int((q <= 0).sum()),
    )
    report["material_counts"] = {}
    for k in range(1, 7):
        v = q[mesh.cell_data["Material"] == k]
        report["material_counts"][k] = dict(
            total=len(v), minimum=float(v.min()), le_02=int((v <= 0.2).sum())
        )
    return report


volumes = dict(
    original=volume_statistics(pv.read(folder / "conforming.vtu")), embedded=volume_statistics(grid)
)
(out / "volumes.json").write_text(json.dumps(volumes, indent=2))
print(volumes)


# A tet with scaled Jacobian > 0.2 must make a dihedral angle of at least
# asin(0.2/sqrt(2)) at every edge. At a convex seam below twice this
# angle, two tets cannot fit. The only possible single tet is fixed by
# the two surface triangles. Count those whose quality is already too low.
def forced_cells(grid):
    ids = grid.point_data["ModelVertex"]
    index = np.full(nv, -1)
    valid = ids >= 0
    index[ids[valid]] = np.flatnonzero(valid)
    cells = grid.cells_dict[10]
    q = grid.cell_data["scaled_jacobian"]
    limit = np.degrees(2 * np.arcsin(0.2 / np.sqrt(2)))
    result = []
    for k in range(1, 7):
        angles, h = folds(y, clean[(sides == k).any(1)])
        sel = angles < limit
        h = index[h[sel]]
        candidates = np.flatnonzero(grid.cell_data["Material"] == k)
        for angle, (a, b, c, d) in zip(angles[sel], h):
            local = candidates[(cells[candidates] == a).any(1)]
            incident = local[(cells[local] == b).any(1)]
            if len(incident) == 1 and q[incident[0]] <= 0.2:
                i = int(incident[0])
                assert set(cells[i]) == {a, b, c, d}
                result.append((k, i, int(a), int(b), float(angle), float(q[i])))
    print("Forced low-quality cells", len(set(z[1] for z in result)), result[:3])
    return result


forced = forced_cells(grid)
np.savetxt(
    out / "constrained_edges.csv",
    np.array(forced).reshape(-1, 6),
    delimiter=",",
    fmt=["%d", "%d", "%d", "%d", "%.8f", "%.9f"],
    header="Material,Cell,VertexA,VertexB,WedgeDegrees,ScaledJacobian",
    comments="",
)

"""Shared topology and intersection checks for Model 1."""

import numpy as np
import vtk
from scipy.spatial import cKDTree


def separated(a, b):
    # VTK can flag disjoint children of one flat face. A positive projected
    # gap proves the triangles are disjoint, even for nearly coplanar pairs.
    n = np.cross(a[1] - a[0], a[2] - a[0])
    axes = np.cross(n, np.vstack([np.roll(v, 1, axis=0) - v for v in (a, b)]))
    axes /= np.maximum(np.linalg.norm(axes, axis=1)[:, None], 1e-30)
    left, right = a @ axes.T, b @ axes.T
    return ((left.min(0) > right.max(0) + 1e-8) | (right.min(0) > left.max(0) + 1e-8)).any()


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
                if vtk.vtkTriangle.TrianglesIntersect(*a[u], *a[v]) and not separated(a[u], a[v]):
                    bad.append((u, v))
    return np.array(bad, dtype=int).reshape(-1, 2)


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


from underworld3.utilities.tetrahedral_smoothing import _signed_quality


# At a tetrahedron edge with dihedral angle theta, SJ <= sqrt(2)*sin(theta).
# Below twice the limiting angle a convex wedge can hold only one passing
# tetrahedron. Its four vertices are determined by the two bounding faces.
def constrained_edges(points, cells, r, tri, pairs):
    from scipy.sparse import csr_matrix

    limit = 2 * np.arcsin(0.2 / np.sqrt(2))
    rows = []

    def angle(a, b, c, d):
        axis = points[b] - points[a]
        u = np.cross(axis, points[c] - points[a])
        v = np.cross(axis, points[d] - points[a])
        return np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(-1))

    for k in range(1, 7):
        f = tri[(pairs == k).any(1)]
        e = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        key = e[:, 0].astype(np.int64) * len(points) + e[:, 1]
        order = key.argsort()
        u, v = order[::2], order[1::2]
        np.testing.assert_array_equal(key[u], key[v])
        a, b = e[u].T
        c, d = f[u // 3, (u + 2) % 3], f[v // 3, (v + 2) % 3]
        angles = angle(a, b, c, d)
        low = np.flatnonzero(angles < limit)
        if not len(low):
            continue
        block = cells[r == k]
        inc = csr_matrix(
            (np.ones(block.size, bool), (block.ravel(), np.repeat(np.arange(len(block)), 4))),
            shape=(len(points), len(block)),
        )
        for i in low:
            left, right = a[i], b[i]
            star = block[inc.indices[inc.indptr[left] : inc.indptr[left + 1]]]
            fan = star[(star == right).any(1)]
            others = fan[(fan != left) & (fan != right)].reshape(-1, 2)
            # Sum the actual fan to exclude reflex angles.
            theta = angle(left, right, *others.T).sum()
            if theta >= limit:
                continue
            np.testing.assert_allclose(theta, angles[i], atol=1e-8)
            single = abs(_signed_quality(points[[left, right, c[i], d[i]]][None])[0])
            if single <= 0.2:
                rows.append((k, left, right, np.degrees(theta), single))
    return rows

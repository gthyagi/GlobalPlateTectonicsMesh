# %% [markdown]
# # Sumatra Model 1 — UW3 volume quality repair with a 1 km interface displacement limit
# Run after sumatra_model1_mmg3d.py with the serial amr-dev kernel.
# A rejected run saves diagnostics and raises before exporting any mesh.

# %%
from pathlib import Path
import sys
import json
import numpy as np
import pyvista as pv
from scipy.optimize import minimize
from underworld3.meshing.geological_repair import _bisect, _children, _scores
from underworld3.utilities.tetrahedral_smoothing import _loss, _signed_quality

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
base = root / "output/model_1/mmgs_all/relaxed"
out = base / "quality" / "bounded"
out.mkdir(exist_ok=True, parents=True)
grid = pv.read(base / "volume.vtu")
surface = pv.read(base / "surfaces.vtp")
nodes = np.asarray(surface["VolumeVertex"])
faces = nodes[surface.regular_faces]
x = np.array(grid.points)
np.testing.assert_array_equal(x[nodes], surface.points)
fixed = np.zeros(len(x), bool)
fixed[nodes] = True
t = np.array(grid.cells_dict[10])
r = np.array(grid.cell_data["Material"])
q = np.array(grid.cell_data["scaled_jacobian"])
assert np.all(q > 0)


def summary(q):
    return dict(
        count=len(q),
        minimum=float(q.min()),
        median=float(np.median(q)),
        below_01=int((q < 0.01).sum()),
        le_02=int((q <= 0.2).sum()),
    )


print("Input", summary(q))


# %% Solve the UW3 smoothing objective over affected stars. Expand the
# active set when the first ring alone cannot reach the requested floor.
def fit(x, t, fixed, goal=0.0108, iterations=55):
    free = np.unique(t)
    free = free[~fixed[free]]
    idx = np.full(len(x), len(free))
    idx[free] = np.arange(len(free))
    local = idx[t]
    old = x[t]
    scale = np.full(len(free) + 1, np.inf)
    np.minimum.at(scale, local, np.linalg.norm(np.ptp(old, axis=1), axis=1)[:, None])
    scale = scale[:-1, None]
    sol = minimize(
        _loss,
        np.zeros(3 * len(free)),
        args=(old, scale, local, np.full(len(t), goal), 1.0e-10),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": iterations, "ftol": 1e-15, "gtol": 1e-11},
    )
    xx = x.copy()
    xx[free] += scale * sol.x.reshape(-1, 3)
    q = _signed_quality(xx[t])
    return xx, q, np.sum(np.minimum(0, q - goal) ** 2)


def boundary(t):
    tri = t[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, ind, cnt = np.unique(np.sort(tri, axis=1), axis=0, return_index=True, return_counts=True)
    assert cnt.max() <= 2
    return tri[ind[cnt == 1]]


from underworld3.utilities import place_surface as ps

# %% Local repairs selected for this specific MMG3D checkpoint.
# These IDs are in the VTU input numbering. Split complete stars on
# both sides of the interface, keeping inserted points on parent edges.
splits = [(60335, 55002, 0.5), (60335, 55000, 0.6750000000000002), (44064, 55002, 0.5)]
assert len(t) == 2993426 and (q < 0.01).sum() == 15
assert set(np.unique(t[q < 0.01])) - set(nodes) == {
    331368,
    338303,
    338907,
    338908,
    349492,
    505773,
    487634,
    487261,
    507165,
}
assert (r[q < 0.01] == 6).all()
parent = np.arange(len(faces))
for a, b, frac in splits:
    edge = np.isin(faces, [a, b]).sum(1) == 2
    assert edge.sum() == 2
    assert (surface.cell_data["Materials"][parent[edge]] == [5, 6]).all()
    faces, mask = _children(faces, (a, b), len(x))
    parent = np.r_[parent[~mask], parent[mask], parent[mask]]
    x, t, r, _ = _bisect(x, r, t, [(a, b, frac)])
fixed = np.r_[fixed, np.ones(3, bool)]

# Remove the enclosed mantle vertices and refill against the subdivided skin.
free = np.array([331368, 338303, 338907, 338908, 349492, 505773])
sel = np.isin(t, free).any(1)
# Include the complete mantle fan around the three added points.
sel |= (r == 6) & (t >= len(grid.points)).any(1)
assert np.all(r[sel] == 6)
skin = boundary(t[sel])
ids, inv = np.unique(skin, return_inverse=True)
p, c, moved, n = ps._gmsh_fill_plain_3d(x[ids], inv.reshape(-1, 3), 100.0)
assert len(p) == n and not moved
fill = ids[c]
assert {tuple(sorted(f)) for f in boundary(fill)} == {tuple(sorted(f)) for f in skin}
t = np.vstack([t[~sel], fill])
r = np.r_[r[~sel], np.full(len(fill), 6)]
# The second gap needs a single new interior vertex. The third needs
# only smoothing of the two free vertices.
x, t, r, _ = _bisect(x, r, t, [(162791, 487634, 0.5)])
fixed = np.r_[fixed, False]
for selected in ([338727, 371671, 382579, 507815], [487634, len(x) - 1], [487261, 507165]):
    assert not fixed[selected].any()
    moving = np.zeros(len(x), bool)
    moving[selected] = True
    patch = t[moving[t].any(1)]
    x, qq, cost = fit(x, patch, ~moving, iterations=250)
    print("Fitted", len(patch), qq.min())
q = _scores(x, t)
print("Critical repair", summary(q))
assert q.min() > 0.01


# %% Optimise free nodes in each material, with the same UW3 loss.
# The second pass focuses on tetrahedra just below the target.
def smooth(x, t, q, fixed, goal, focus=0, iterations=70, penalty=1e-7):
    moving = np.unique(t[(q <= goal) & (q >= focus)])
    moving = moving[~fixed[moving]]
    if not len(moving):
        return
    index = np.full(len(x), len(moving))
    index[moving] = np.arange(len(moving))
    ids = np.flatnonzero((index[t] < len(moving)).any(1))
    local = index[t[ids]]
    old = x[t[ids]]
    scale = np.full(len(moving) + 1, np.inf)
    np.minimum.at(scale, local, np.linalg.norm(np.ptp(old, axis=1), axis=1)[:, None])
    scale = scale[:-1, None]
    floor = np.maximum(0.78 * q[ids], 1.07 * goal)
    if focus:
        floor = np.where(q[ids] < focus, np.maximum(0.024, 0.90 * q[ids]), floor)
    print("Solve", goal, len(moving), len(ids))
    sol = minimize(
        _loss,
        np.zeros(3 * len(moving)),
        args=(old, scale, local, floor, penalty),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": iterations, "ftol": 1e-14, "gtol": 1e-10, "maxcor": 5},
    )
    initial = x[moving].copy()
    x[moving] += sol.x.reshape(-1, 3) * scale
    new = _scores(x, t[ids])
    print("Proposed", new.min(), (new <= goal).sum())
    # Restore stars that drop below 0.015 or worsen an already lower score.
    while True:
        bad = new < np.minimum(q[ids], 0.015) - 1e-11
        if not bad.any():
            break
        reset = np.unique(local[bad])
        reset = reset[reset < len(moving)]
        if not len(reset) or np.array_equal(x[moving[reset]], initial[reset]):
            raise RuntimeError("Invalid locked star")
        x[moving[reset]] = initial[reset]
        new = _scores(x, t[ids])
    q[ids] = new
    print("Accepted", summary(q))


guard = fixed.copy()
guard[t[q < 0.012]] = True
for cutoff in (0.0, 0.155):
    for k in range(1, 7):
        sel = r == k
        sub = q[sel]
        previous = x.copy()
        smooth(x, t[sel], sub, guard, 0.20001, focus=cutoff, iterations=55, penalty=0.00003)
        if (sub <= 0.2).sum() < (q[sel] <= 0.2).sum() and sub.min() > 0.01:
            q[sel] = sub
        else:
            x = previous
    print("Overall", cutoff, summary(q))

# %% Repartition shallow cavities within each material only.
from underworld3.meshing.geological_repair import _reconnect


def reconnect(x, t, r, q, depth=1):
    blocks = []
    for k in range(1, 7):
        m = r == k
        block = _reconnect(x, t[m], r[m], q[m], 0.200001, depth)
        print("Material", k, "before", (q[m] <= 0.2).sum(), "after", summary(block[2]))
        blocks.append(block)
    return tuple(np.concatenate(arr) for arr in zip(*blocks))


t, r, q = reconnect(x, t, r, q)

# %% Revisit the marginal cells after connectivity changes.
guard = fixed.copy()
guard[t[q < 0.015]] = True
for cutoff in (0.18, 0.19, 0.197, 0.199):
    for k in range(1, 7):
        sel = r == k
        sub = q[sel]
        previous = x.copy()
        smooth(x, t[sel], sub, guard, 0.20001, focus=cutoff, iterations=35, penalty=0.00001)
        if (sub <= 0.2).sum() < (q[sel] <= 0.2).sum() and sub.min() > 0.01:
            q[sel] = sub
        else:
            x = previous
    print("Overall", cutoff, summary(q))

# %% Compact unused interior vertices and independently verify shell winding.
from scipy.spatial import cKDTree


def packed(f, n):
    a, b, c = np.sort(f.astype(np.int64), axis=1).T
    return (a * n + b) * n + c


def shell(c, n):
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
    return key[order[single]]


def supports(t, codes, f, n):
    keys = packed(f, n)
    order = np.argsort(keys)
    assert np.all(np.diff(keys[order]) > 0)
    assert set(np.unique(codes)) == set(range(1, 7))
    sides = np.zeros((len(f), 2), int)
    for k in range(1, 7):
        boundary = shell(t[codes == k], n)
        rows = order[np.searchsorted(keys[order], boundary)]
        np.testing.assert_array_equal(keys[rows], boundary)
        assert (sides[rows, 1] == 0).all()
        sides[rows, (sides[rows, 0] > 0).astype(int)] = k
    assert sides[:, 0].min() > 0
    return sides


def area(vertices, rows):
    a, b, c = vertices[rows].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


np.testing.assert_array_equal(x[nodes], surface.points)
area0 = area(surface.points, surface.regular_faces)
np.testing.assert_allclose(np.bincount(parent, area(x, faces)), area0, rtol=1e-9)
used = np.unique(t)
renum = np.full(len(x), -1)
renum[used] = np.arange(len(used))
assert (renum[faces] >= 0).all()
points = x[used]
cells = renum[t]
tri = renum[faces]
pairs = supports(cells, r, tri, len(points))
np.testing.assert_array_equal(pairs, surface["Materials"][parent])
labels = {
    k: surface.cell_data[k][parent].astype(bool)
    for k in surface.cell_data
    if k not in ("Materials", "Changed", "scaled_jacobian")
}
lines = pv.read(base.parent / "outlines.vtp")
dist, idx = cKDTree(points).query(lines.points)
assert dist.max() < 1e-8
segments = idx[lines.lines.reshape(-1, 3)[:, 1:]]


def edge_keys(edges):
    a, b = np.sort(edges, axis=1).T
    return a.astype(np.int64) * len(points) + b


assert np.isin(
    edge_keys(segments), edge_keys(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2))
).all()
curves = {k: segments[lines[k].astype(bool)] for k in lines.cell_data}


# %% Allow up to one kilometre of cumulative interface displacement.
# Work on both sides of each contact together. Keep the outer domain fixed.
def reshape(points, cells, tri, pairs, q, original, iterations=100, focus=None):
    external = np.zeros(len(points), bool)
    external[tri[pairs[:, 1] == 0]] = True
    geological = np.zeros(len(points), bool)
    geological[tri] = True
    active_bad = q <= 0.2
    if focus is not None:
        active_bad &= q >= focus
    moving = np.unique(cells[active_bad])
    moving = moving[~external[moving]]
    if not len(moving):
        return points.copy()
    index = np.full(len(points), len(moving))
    index[moving] = np.arange(len(moving))
    active = np.flatnonzero((index[cells] < len(moving)).any(1))
    local = index[cells[active]]
    geo = geological[moving]
    ref = points.copy()
    ref[moving[geo]] = original[moving[geo]]
    old = ref[cells[active]]
    surface_ids = tri[(index[tri] < len(moving)).any(1)]
    sf = index[surface_ids]
    src = ref[surface_ids]
    scale = np.full(len(moving) + 1, np.inf)
    np.minimum.at(scale, local, np.linalg.norm(np.ptp(old, axis=1), axis=1)[:, None])
    scale = scale[:-1, None]
    if focus is None:
        scale[geo] = 1.0
    else:
        scale *= 0.2
    floor = np.full(len(active), 0.214)
    if focus is not None:
        floor = np.where(q[active] < focus, np.maximum(0.018, 0.99 * q[active]), 0.201)
    print("Active tetrahedra", len(active), "moving vertices", len(moving), "interface", geo.sum())

    def project(z):
        w = z.reshape(-1, 3).copy()
        length = np.maximum(
            1.0, np.linalg.norm(w[geo] * scale[geo], axis=1, keepdims=True) / 0.999999
        )
        w[geo] /= length
        return w, length

    def objective(z):
        w, length = project(z)
        loss, grad = _loss(w.ravel(), old, scale, local, floor, 1e-8)
        # Penalise small triangle angles using the gradient of the cosine.
        surface = src + np.vstack((scale * w, np.zeros(3)))[sf]
        edges = surface[:, [1, 2, 0]] - surface
        sizes = np.linalg.norm(edges, axis=2)
        u = edges / sizes[:, :, None]
        cosine = -(u * u[:, [2, 0, 1]]).sum(2)
        target = np.sqrt(1 - 0.75 * 0.23**2)
        i, j = np.where(abs(cosine) > target)
        co = cosine[i, j]
        gap = co - np.sign(co) * target
        loss += 5 * (gap @ gap)
        du = u[i, j]
        dv = -u[i, j - 1]
        left = 10 * gap[:, None] * (dv - co[:, None] * du) / sizes[i, j, None]
        right = 10 * gap[:, None] * (du - co[:, None] * dv) / sizes[i, j - 1, None]
        g = np.zeros((len(scale) + 1, 3))
        np.add.at(g, sf[i, (j + 1) % 3], left)
        np.add.at(g, sf[i, j - 1], right)
        np.add.at(g, sf[i, j], -left - right)
        g = g[:-1] * scale + grad.reshape(-1, 3)
        direction = w[geo] * scale[geo] / 0.999999
        grad_geo = g[geo]
        g[geo] = (
            grad_geo
            - np.where(length > 1, direction * (grad_geo * direction).sum(1, keepdims=True), 0)
        ) / length
        return loss, g.ravel()

    start = (points[moving] - ref[moving]) / scale
    sol = minimize(
        objective,
        start.ravel(),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=iterations, ftol=1e-14, maxcor=6, gtol=1e-10),
    )
    candidate = ref.copy()
    candidate[moving] += scale * project(sol.x)[0]
    # Roll back every affected star if a surface or volume floor is breached.
    while True:
        qa = _scores(candidate, cells[active])
        edges = candidate[surface_ids[:, [1, 2, 0]]] - candidate[surface_ids]
        sizes = np.linalg.norm(edges, axis=2)
        sj = (
            2
            / np.sqrt(3)
            * np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
            / (sizes * sizes[:, [2, 0, 1]]).max(1)
        )
        bad = qa < np.minimum(q[active], 0.015) - 1e-10
        print(summary(qa), sj.min(initial=1.0), bad.sum())
        if not bad.any() and sj.min(initial=1.0) > 0.2:
            break
        reset = np.unique(np.r_[cells[active[bad]].ravel(), surface_ids[sj <= 0.2].ravel()])
        if np.array_equal(candidate[reset], points[reset]):
            raise RuntimeError("No feasible rollback")
        candidate[reset] = points[reset]
    return candidate


def focus_quality(x, cells, tri, pairs, q, original):
    for focus in (0.115, 0.175, 0.195, 0.199, 0.19995, 0.199999):
        y = reshape(x, cells, tri, pairs, q, original, iterations=55, focus=focus)
        quality = _scores(y, cells)
        print("Focused", focus, summary(quality))
        if (quality <= 0.2).sum() < (q <= 0.2).sum():
            q = quality
            x = y
    return x, q


# Only revisit cavities touched by a change in the previous pass.
def converge_reconnections(points, cells, r, q, previous):
    while (q <= 0.2).any():
        # UW3 appends replacements to the retained cells of each material.
        nearby = np.zeros(len(points), bool)
        for k in range(1, 7):
            a = previous[k - 1]
            b = cells[r == k]
            # New tetrahedra always use vertices of a removed cavity.
            key = (
                lambda v: np.ascontiguousarray(np.sort(v, axis=1), dtype=np.int64)
                .view("V32")
                .ravel()
            )
            new = b[~np.isin(key(b), key(a))]
            nearby[new] = True
        if not nearby.any():
            break
        previous = [cells[r == k] for k in range(1, 7)]
        for _ in range(2):
            nearby[cells[nearby[cells].any(1)]] = True
        region = nearby[cells].all(1)
        if not (q[region] <= 0.2).any():
            break
        blocks = []
        for k in range(1, 7):
            m = (r == k) & region
            keep = (r == k) & ~region
            sub = _reconnect(points, cells[m], r[m], q[m], 0.200001, 2)
            blocks.extend([(cells[keep], r[keep], q[keep]), sub])
        t, s, quality = (np.concatenate(a) for a in zip(*blocks))
        print("Remaining", (quality <= 0.2).sum())
        if (quality <= 0.2).sum() >= (q <= 0.2).sum():
            break
        cells, r, q = t, s, quality
    return cells, r, q


original = points.copy()
points = reshape(points, cells, tri, pairs, q, original)
cells, r, q = reconnect(points, cells, r, _scores(points, cells))
points, q = focus_quality(points, cells, tri, pairs, q, original)

# Revisit the changed contacts with one and then two layers of neighbours.
for depth in (1, 2):
    if (q > 0.2).all():
        break
    if depth == 2:
        previous = [cells[r == k] for k in range(1, 7)]
    cells, r, q = reconnect(points, cells, r, q, depth)
    if depth == 2:
        cells, r, q = converge_reconnections(points, cells, r, q, previous)
        del previous

# %% Measure both sides of each layer and let MMGS suggest local surface density.
if str(root / "meshing_scripts") in sys.path:
    import _model1_adaptive as adaptive
else:
    from meshing_scripts import _model1_adaptive as adaptive

out = base / "quality" / "bounded" / "adaptive"
out.mkdir(parents=True, exist_ok=True)
metric = adaptive.measure(points, cells, r, q, tri, pairs, labels, out)
if metric is not None:
    size, hot, spacing = metric
    suggested = adaptive.propose(points, tri, labels, size, hot, out)

# %% Regenerate cavities with Gmsh and compare MMG3D on the worst stars.
if metric is not None:
    points, cells, r = adaptive.cavities(points, cells, r, q, tri, size, out)
    q = _scores(points, cells)
    print("After cavity trials", summary(q))

# %% Refine shared contacts and regenerate the two adjoining volume patches.
if metric is not None:
    old_faces = tri
    points, cells, r, tri, source = adaptive.refine_contacts(
        points, cells, r, q, tri, suggested, curves, out
    )
    points, cells, tri, curves, original = adaptive.compact(
        points, cells, tri, curves, original, old_faces, source
    )
    pairs = pairs[source]
    parent = parent[source]
    labels = {key: v[source] for key, v in labels.items()}
    np.testing.assert_array_equal(supports(cells, r, tri, len(points)), pairs)
    q = _scores(points, cells)
    print("After shared splits", summary(q))
    points, q = focus_quality(points, cells, tri, pairs, q, original)

# %% Recheck newly exposed free vertices. Stop when the failure count stalls.
if metric is not None:
    from itertools import count

    visited = set()
    for iteration in count(1):
        if (q > 0.2).all():
            break
        work = out / f"pass_{iteration}"
        work.mkdir(exist_ok=True)
        size = np.full(len(points), np.inf)
        np.minimum.at(
            size,
            tri,
            np.linalg.norm(points[tri] - points[tri[:, [1, 2, 0]]], axis=2).mean(1)[:, None],
        )
        y, tags, regions = adaptive.cavities(
            points, cells, r, q, tri, size, work, visited if iteration >= 4 else None
        )
        trial = _scores(y, tags)
        print("Gmsh repeat", iteration, summary(trial))
        if (trial <= 0.2).sum() >= (q <= 0.2).sum():
            break
        points, cells, tri, curves, original = adaptive.compact(
            y, tags, tri, curves, original, tri, np.arange(len(tri))
        )
        r, q = regions, trial

# %% Verify topology after reconnection and report cumulative displacement.
np.testing.assert_array_equal(supports(cells, r, tri, len(points)), pairs)
surface_edges = edge_keys(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2))
for edges in curves.values():
    assert np.isin(edge_keys(edges), surface_edges).all()
for key, mask in labels.items():
    np.testing.assert_array_equal(mask, surface[key][parent].astype(bool))
np.testing.assert_allclose(np.bincount(parent, area(original, tri)), area0, rtol=1e-9)
displacement = np.linalg.norm(points - original, axis=1)
geological_ids = np.unique(tri)
outer_ids = np.unique(tri[pairs[:, 1] == 0])
assert not displacement[outer_ids].any()
if displacement[geological_ids].max() > 1:
    raise RuntimeError("Geological displacement exceeds 1 km")


def displacement_stats(vertices):
    values = displacement[np.unique(vertices)]
    return dict(
        vertices=len(values),
        moved=int((values > 1e-9).sum()),
        maximum=float(values.max()),
        mean=float(values.mean()),
        p95=float(np.percentile(values, 95)),
    )


motion = {"all": displacement_stats(geological_ids)}
motion.update({name: displacement_stats(tri[mask]) for name, mask in labels.items() if mask.any()})
motion.update({name: displacement_stats(edges) for name, edges in curves.items() if len(edges)})
print("Geological displacement (km)", motion["all"])

volume = pv.UnstructuredGrid({10: cells}, points).cell_quality("scaled_jacobian")
volume.cell_data["Material"] = r
volume.point_data["ModelVertex"] = np.arange(len(points))
ids, inv = np.unique(tri, return_inverse=True)
skin = pv.PolyData(points[ids], np.c_[np.full(len(tri), 3), inv.reshape(-1, 3)]).cell_quality(
    "scaled_jacobian"
)
skin.point_data["VolumeVertex"] = ids
skin.point_data["ReshapeKm"] = displacement[ids]
skin.cell_data["Materials"] = pairs
skin.cell_data["ParentFace"] = parent
for name, m in labels.items():
    skin.cell_data[name] = m.astype(np.uint8)
qs = np.asarray(skin["scaled_jacobian"])
qv = np.asarray(volume["scaled_jacobian"])
np.testing.assert_allclose(qv, q, atol=1e-11)


# Intermediate smoothing floors do not qualify a mesh for export.
failures = adaptive.quality_failures(qs, qv)


def volumes(g):
    return np.bincount(
        g["Material"], weights=g.compute_cell_sizes(area=False, length=False)["Volume"]
    )[1:]


v0, v1 = volumes(grid), volumes(volume)
np.testing.assert_allclose(v1.sum(), v0.sum(), rtol=1e-9)
report = dict(
    required_scaled_jacobian="> 0.2",
    failures=failures,
    displacement_km=motion,
    accepted=not any(failures.values()),
    before=summary(grid["scaled_jacobian"]),
    after=summary(qv),
    surface_before=summary(surface["scaled_jacobian"]),
    surface_after=summary(qs),
    volume_change_fraction=(v1 / v0 - 1).tolist(),
    materials={str(k): summary(qv[r == k]) for k in range(1, 7)},
)
failed_ids = np.flatnonzero((qv <= 0.2) | ~np.isfinite(qv))
centroids = points[cells[failed_ids]].mean(axis=1)
np.savetxt(
    out / "failing_cells.csv",
    np.c_[failed_ids, r[failed_ids], qv[failed_ids], centroids],
    delimiter=",",
    header="Cell,Material,ScaledJacobian,X_km,Y_km,Z_km",
    comments="",
    fmt=["%d", "%d", "%.12g", "%.8f", "%.8f", "%.8f"],
)
print("Quality checks", failures)
if failures["volume"]:
    adaptive.measure(points, cells, r, qv, tri, pairs, labels, out, "remaining_interfaces.csv")
(out / "comparison.json").write_text(json.dumps(report, indent=2))


# %% Test whether the fixed triangles permit a volume minimum above 0.2.
# At a tetrahedron edge with dihedral angle theta, SJ <= sqrt(2)*sin(theta).
# Below twice the limiting angle a convex wedge can hold only one passing
# tetrahedron. Its four vertices are determined by the two bounding faces.
def constrained_edges(points, cells, r, tri, pairs):
    from scipy.sparse import csr_matrix

    limit = 2 * np.arcsin(0.2 / np.sqrt(2))
    rows = []
    corners = []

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
                # Subdivision must retain the first segment at each endpoint.
                # Its two surface rays stay in the original face sectors if
                # the adjacent faces are creased. Bound their sine factors.
                for start, end in ((left, right), (right, left)):
                    axis = points[end] - points[start]
                    rays = points[[c[i], d[i]]] - points[start]
                    cosines = rays @ axis / (np.linalg.norm(axis) * np.linalg.norm(rays, axis=1))
                    factors = np.sqrt(1 - np.clip(cosines, 0, 1) ** 2)
                    bound = np.sqrt(2) * np.sin(theta) * factors.prod()
                    if bound > 0.2:
                        continue
                    bends = []
                    for face, other in ((u[i] // 3, c[i]), (v[i] // 3, d[i])):
                        adjacent = np.flatnonzero((f == start).any(1) & (f == other).any(1))
                        (neighbour,) = adjacent[adjacent != face]
                        a0, b0, c0 = points[f[[face, neighbour]]].transpose(1, 0, 2)
                        normals = np.cross(b0 - a0, c0 - a0)
                        n0, n1 = normals / np.linalg.norm(normals, axis=1)[:, None]
                        bends.append(np.linalg.norm(np.cross(n0, n1)))
                    if min(bends) > 1e-7:
                        corners.append((k, start, end, c[i], d[i], np.degrees(theta), bound))
    np.savetxt(
        out / "corner_bounds.csv",
        np.asarray(sorted(corners, key=lambda row: row[-1])).reshape(-1, 7),
        delimiter=",",
        fmt=["%d"] * 5 + ["%.8f", "%.9f"],
        header="Material,Start,End,OppositeA,OppositeB,WedgeDegrees,MaxSJBound",
        comments="",
    )
    return rows


forced = constrained_edges(points, cells, r, tri, pairs)
print("Constrained material edges", len(forced), forced[:3])
np.savetxt(
    out / "constrained_edges.csv",
    np.asarray(forced).reshape(-1, 5),
    delimiter=",",
    fmt=["%d", "%d", "%d", "%.8f", "%.9f"],
    header="Material,VertexA,VertexB,WedgeDegrees,SingleTetSJ",
    comments="",
)


# %% Inspect the failing volume cells and the subdivided contact in PyVista.
def compare_quality(detail=False):
    plot = pv.Plotter(shape=(1, 2), window_size=(1600, 900), border=False)
    name = "contact" if detail else "quality"
    title = "#132f46"
    if detail:
        changed = np.flatnonzero(
            (np.bincount(skin["ParentFace"]) > 1) & (surface["UpperPlateBase"] == 1)
        )
        a, b, c = grid.points[[60335, 55002, 55000]]
        centre = (a + b) / 2
        direction = np.cross(b - a, c - a)
        up = np.cross(direction, b - a)
        scale = 38
    else:
        outline = (
            surface.extract_cells(surface["Upper"] == 1)
            .extract_surface(algorithm="dataset_surface")
            .extract_feature_edges(
                feature_edges=False, manifold_edges=False, non_manifold_edges=False
            )
        )
        trench = lines.extract_cells(lines["SundaTrench"] == 1)
        centre = np.asarray(outline.center)
        direction = centre
        up = (0, 0, 1)
        scale = 3550
    for col, (caption, g, s) in enumerate(
        [
            ("Before", grid, surface),
            ("Rejected" if any(failures.values()) else "Passed", volume, skin),
        ]
    ):
        plot.subplot(0, col)
        plot.set_background("#f6f9fc")
        if detail:
            patch = s.extract_cells(np.isin(s["ParentFace"], changed) if col else changed)
            plot.add_mesh(
                patch,
                scalars="scaled_jacobian",
                cmap="viridis",
                clim=(0.2, 0.5),
                show_edges=True,
                edge_color="#0b1321",
                line_width=4,
                lighting=False,
                scalar_bar_args=dict(
                    title=f"{caption} scaled Jacobian",
                    position_y=0.12,
                    position_x=0.2,
                    width=0.6,
                    height=0.12,
                    color=title,
                    fmt="%.2f",
                    n_labels=4,
                ),
            )
            heading = f"{caption}   |   Upper plate base"
            foot = f"{patch.n_cells} triangles    /    Local minimum SJ  {patch['scaled_jacobian'].min():.4f}"
        else:
            plot.add_mesh(outline, color="#7896ab", line_width=2)
            if col:
                trench = pv.PolyData(
                    points[curves["SundaTrench"]].reshape(-1, 3),
                    lines=np.c_[
                        np.full(len(curves["SundaTrench"]), 2),
                        np.arange(2 * len(curves["SundaTrench"])).reshape(-1, 2),
                    ],
                )
            plot.add_mesh(trench, color=title, line_width=4)
            quality = np.asarray(g["scaled_jacobian"])
            low = quality <= 0.2
            centres = g.points[g.cells_dict[10][low]].mean(1)
            if len(centres):
                plot.add_points(centres, color="#097f91", point_size=4, lighting=False)
            critical = centres[quality[low] < 0.01]
            if len(critical):
                plot.add_points(critical, color="#f44424", point_size=18, lighting=False)
            heading = f"{caption}   |   {len(centres):,} tetrahedra with SJ <= 0.2"
            foot = f"{len(critical)} below 0.01 (red)    /    Minimum SJ  {quality.min():.5f}"
        plot.add_text(heading, position="upper_left", font_size=16, color=title)
        plot.add_text(foot, position="lower_left", font_size=14, color=title)
        plot.camera_position = [
            centre + direction / np.linalg.norm(direction) * scale * 3,
            centre,
            up,
        ]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = scale
        plot.reset_camera_clipping_range()
    plot.link_views()
    plot.screenshot(out / f"{name}.png")
    path = out / f"{name}.html"
    plot.trame.export_html(path)
    if plot.notebook:
        from IPython.display import display
        from html import escape

        display(
            {
                "text/html": f'<iframe style="width:100%;aspect-ratio:1.78;border:0" srcdoc="{escape(path.read_text())}"></iframe>'
            },
            raw=True,
        )
    elif not plot.off_screen:
        plot.show()
    plot.close()


compare_quality()
compare_quality(detail=True)


# %% Export only after both quality checks pass.
adaptive.require_quality(skin["scaled_jacobian"], volume["scaled_jacobian"])
volume.save(out / "volume.vtu")
skin.save(out / "surfaces.vtp")

# Restore the named curves, surfaces and volume regions in UW3.
if str(root / "meshing_scripts") in sys.path:
    from _model1_checkpoint import checkpoint
else:
    from meshing_scripts._model1_checkpoint import checkpoint
checkpoint(volume, out / "volume.h5", tri, labels, curves)
import h5py

with h5py.File(base / "volume.h5") as original, h5py.File(out / "volume.h5") as repaired:
    assert set(original["labels"]) == set(repaired["labels"])
    assert len(repaired["labels/Megathrust/16/indices"]) == labels["Megathrust"].sum()
    for key in ("SundaTrench/1", "SlabEdge/1", "SlabTip/1"):
        path = f"labels/{key}/indices"
        assert len(original[path]) == len(repaired[path])

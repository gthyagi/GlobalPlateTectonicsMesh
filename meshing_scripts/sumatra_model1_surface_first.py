# %% Model 1. Reconstruct the common surface complex before filling any region.
# PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 output/gmsh5/uw3-gmsh5 -u meshing_scripts/sumatra_model1_surface_first.py
# Uses only the labelled line and triangle elements of the hybrid reference.
# All reconstruction coordinates are in km. Saved UW3 meshes use Earth radii.
import json
from pathlib import Path
import gmsh
import numpy as np
import pyvista as pv
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

root = Path("output/gmsh5")
source = root / "hybrid_build"
out = root / "model1_surface_first" / "model1_full"
R = 6371.0
model, mesh = gmsh.model, gmsh.model.mesh
materials = [1, 2, 3, 4, 6, 7, 8, 9]


def keys(f, n):
    a, b, c = np.sort(f.astype(np.int64), axis=1).T
    return (a * n + b) * n + c


def edges(f, n):
    a, b = np.sort(np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()], axis=1).T
    return a.astype(np.int64) * n + b


def read_surfaces():
    out.mkdir(parents=True, exist_ok=True)
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(source / "model1_full/mesh.msh"))
        groups = [
            (
                int(d),
                int(k),
                model.getPhysicalName(d, k),
                model.getEntitiesForPhysicalGroup(d, k).tolist(),
            )
            for d, k in model.getPhysicalGroups()
        ]
        lines = {
            str(k): mesh.getElementsByType(1, k)[1].reshape(-1, 2) for _, k in model.getEntities(1)
        }
        patches = {
            k: mesh.getElementsByType(2, k)[1].reshape(-1, 3) for _, k in model.getEntities(2)
        }
        ids, xyz, _ = mesh.getNodes()
        f = np.vstack(list(patches.values()))
        tags = np.repeat(list(patches), list(map(len, patches.values())))
        nodes = np.unique(f)
        lookup = np.full(int(ids.max()) + 1, -1, np.int32)
        lookup[ids] = np.arange(len(ids))
        x = xyz.reshape(-1, 3)[lookup[nodes]] * R
        lookup.fill(-1)
        lookup[nodes] = np.arange(len(nodes))
        f = lookup[f]
        np.savez(out / "lines.npz", **{k: lookup[v] for k, v in lines.items()})
        (out / "groups.json").write_text(json.dumps(groups))
    finally:
        gmsh.finalize()
    # Shared surfaces face from the smaller region ID to the larger one.
    # Split the external skin at interface traces. Each connected patch
    # touches only the contacts of its owning region.
    n = len(x)
    skin = tags <= 6
    side = np.zeros((len(f), 2), np.int8)
    side[~skin] = np.c_[tags[~skin] // 10, tags[~skin] % 10]
    e = edges(f[skin], n)
    i, j = e.argsort().reshape(-1, 2).T
    assert np.array_equal(e[i], e[j])
    internal = edges(f[~skin], n)
    seam = np.isin(e[i], internal)
    a, b = i[~seam] // 3, j[~seam] // 3
    count, cc = connected_components(
        csr_matrix((np.ones(len(a)), (a, b)), shape=(skin.sum(),) * 2), directed=False
    )
    for k in range(count):
        border = np.r_[e[i[seam & (cc[i // 3] == k)]], e[j[seam & (cc[j // 3] == k)]]]
        codes = tags[~skin][np.isin(internal, border).reshape(-1, 3).any(1)]
        votes = np.bincount(np.r_[codes // 10, codes % 10], minlength=10)
        assert votes.max() > 0 and (votes == votes.max()).sum() == 1
        side[np.flatnonzero(skin)[cc == k], 0] = votes.argmax()
    print("Surface template", len(x), "nodes", len(f), "triangles")
    np.savez(out / "template.npz", x=x, f=f, tags=tags, side=side)


def shell(f, side, k):
    return np.vstack([f[side[:, 0] == k], f[side[:, 1] == k, ::-1]])


def cross(x, f):
    a, b, c = x[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def metrics(x, f, tags):
    report = {}
    for k in (18, 19, 89, 26, 37, 78, 12, 13):
        cells = f[tags == k]
        normals = cross(x, cells)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        e = edges(cells, len(x))
        order = e.argsort()
        j = np.flatnonzero(np.diff(e[order]) == 0)
        dp = (normals[order[j] // 3] * normals[order[j + 1] // 3]).sum(1)
        angle = np.degrees(np.arccos(np.clip(dp, -1, 1)))
        report[str(k)] = [
            float(np.median(angle)),
            float(np.percentile(angle, 95)),
            float(np.mean(angle > 30) * 100),
        ]
        print(k, np.round(report[str(k)], 3))
    return report


def norm(a):
    return np.sqrt(np.einsum("ij,ij->i", a, a))


def quality(x, f):
    a, b, c = x[f].transpose(1, 0, 2)
    l, m, n = norm(a - b), norm(b - c), norm(c - a)
    return (
        (2 / np.sqrt(3)) * norm(np.cross(a - b, c - b)) / np.maximum.reduce([l * m, m * n, n * l])
    )


# %% Reconstruct the slab and the two plates on one shared network.
def smooth(x, f, tags, steps=16):
    # Couple the Moho and LAB across the bend. Slide junctions along their seams.
    locked = np.zeros(len(x), bool)
    locked[f[(tags <= 6) | np.isin(tags, [12, 13, 14, 78, 67])]] = True
    active = np.unique(f[np.isin(tags, [18, 19, 89, 26, 37, 38, 29, 68, 28, 39, 48, 49])])
    moving = np.zeros(len(x), bool)
    moving[active] = True
    moving[locked] = False
    star = moving[f].any(1)
    triangles = f[star]
    e, count = np.unique(edges(triangles, len(x)), return_counts=True)
    a, b = np.divmod(e, len(x))
    seam = count >= 3
    n = len(x)
    degree = np.bincount(np.r_[a[seam], b[seam]], minlength=n)
    moving[(degree != 2) & (degree != 0)] = False
    i, j = np.r_[a, b], np.r_[b, a]
    use = ((degree[i] == 0) | np.tile(seam, 2)) & moving[i]
    i, j = i[use], j[use]
    weight = 1 / norm(x[i] - x[j])
    weight /= np.bincount(i, weights=weight, minlength=n)[i]
    average = csr_matrix((weight, (i, j)), shape=(n, n))
    h = np.bincount(i, weights=weight * norm(x[i] - x[j]), minlength=n)
    limit = np.minimum(1.25 * h, 8.0)
    limit[degree > 0] *= 0.45
    target = guide(x, f, tags)
    print("source guide", np.count_nonzero(norm(target)))
    y = x.copy()
    for step in range(steps):
        proposal = average @ y
        z = y.copy()
        z[moving] += 0.52 * (proposal[moving] - y[moving])
        # Pull the fair surface gently towards local tangent planes measured on the slab.
        guided = moving & (norm(target) > 0)
        z[guided] += 0.09 * (x[guided] + target[guided] - z[guided])
        z = x + (z - x) * np.minimum(1, limit / np.maximum(norm(z - x), 1e-14))[:, None]
        check = triangles
        for _ in range(14):
            bad = (quality(z, check) < 0.25) | ((cross(y, check) * cross(z, check)).sum(1) <= 0)
            if not bad.any():
                break
            ids = np.unique(check[bad])
            z[ids] = y[ids] + 0.35 * (z[ids] - y[ids])
            affected = np.zeros(n, bool)
            affected[ids] = True
            check = triangles[affected[triangles].any(1)]
        y = z
        if step % 4 == 3:
            print(
                "step",
                step,
                "displacement",
                np.percentile(norm(y - x)[moving], [50, 95, 100]),
                quality(y, triangles).min(),
            )
    return y


def wedges(x, f, side):
    faults = []
    for k in materials:
        cell = shell(f, side, k)
        e = edges(cell, len(x))
        i, j = e.argsort().reshape(-1, 2).T
        assert np.array_equal(e[i], e[j])
        a, b = np.divmod(e[i], len(x))
        c, d = cell[i // 3, (i % 3 + 2) % 3], cell[j // 3, (j % 3 + 2) % 3]
        u = x[b] - x[a]
        v = np.cross(u, x[c] - x[a])
        w = np.cross(u, x[d] - x[a])
        angle = np.degrees(
            np.arccos(np.clip(np.einsum("ij,ij->i", v, w) / norm(v) / norm(w), -1, 1))
        )
        bad = angle < 23
        print(k, angle.min(), bad.sum(), (angle < 25).sum())
        faults.append(np.c_[a, b, c, d][bad])
    return np.vstack(faults)


def archived():
    from sumatra_sampling import archive

    path = archive.parents[2] / "slab2_data_mod/sum/sum_lld_files"

    def points(name):
        lon, lat, d = np.loadtxt(path / f"sum_5up_{name}_lld.txt", delimiter=",").T
        lon, lat = np.radians([lon, lat])
        return (R - d[:, None]) * np.c_[
            np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
        ]

    return points("top_layer"), points("bot_layer_var")


def guide(x, f, tags):
    top, base = archived()
    # Fit the paired data in 3D, without projecting steep limbs onto longitude and latitude.
    unit = (base - top) / norm(base - top)[:, None]
    crust = pv.read(source / "model1_crust/thickness.vtp")
    ids = np.unique(crust.regular_faces[crust["PlateID"] == 2])
    tree = cKDTree(crust.points[ids] / norm(crust.points[ids])[:, None])
    thick = crust["SolidColumn_km"][ids[tree.query(top / norm(top)[:, None])[1]]]
    moho = top + unit * thick[:, None]
    target = np.zeros_like(x)
    for tag, data in [(18, top), (19, base), (89, moho)]:
        ix = np.unique(f[tags == tag])
        dist, near = cKDTree(data).query(x[ix], k=12)
        samples = data[near]
        centre = samples.mean(1)
        dz = samples - centre[:, None]
        val, vec = np.linalg.eigh(dz.transpose(0, 2, 1) @ dz)
        axis = vec[:, :, 0]
        shift = np.einsum("ij,ij->i", centre - x[ix], axis)
        good = (dist[:, 0] < 12) & (val[:, 0] < 0.15 * val[:, 1]) & (norm(x[ix]) < R - 65)
        target[ix[good]] = axis[good] * shift[good, None].clip(-5, 5)
    return target


# %% Detect crossings, narrow wedges and low-quality triangles before filling.
def intersections(y, f, moving):
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
    from vtkmodules.vtkCommonCore import vtkIdList

    loc = vtkStaticCellLocator()
    surface = pv.PolyData.from_regular_faces(y, f)
    loc.SetNumberOfCellsPerNode(1)
    loc.SetDataSet(surface)
    loc.BuildLocator()
    hit = vtkIdList()
    result = []
    # Test non-incident edges against triangles in the surface complex.
    points = y[f]
    lo, hi = points.min(1), points.max(1)
    active = moving[f].any(1)
    todo = np.flatnonzero(active)
    for block in np.array_split(todo, 1 + len(todo) // 12000):
        pairs = []
        for k in block:
            loc.FindCellsWithinBounds(
                (lo[k, 0], hi[k, 0], lo[k, 1], hi[k, 1], lo[k, 2], hi[k, 2]), hit
            )
            pairs.append(np.fromiter((hit.GetId(j) for j in range(hit.GetNumberOfIds())), int))
        i = np.repeat(block, list(map(len, pairs)))
        j = np.concatenate(pairs)
        valid = ((i < j) | ~active[j]) & (hi[i] >= lo[j]).all(1) & (lo[i] <= hi[j]).all(1)
        a, b = i[valid], j[valid]
        if not len(a):
            continue
        for s, t in [(a, b), (b, a)]:
            for k in range(3):
                edge = f[s][:, [k, (k + 1) % 3]]
                test = ~(edge[:, :, None] == f[t, None, :]).any((1, 2))
                p, q = y[edge[test]].transpose(1, 0, 2)
                u, v, w = points[t[test]].transpose(1, 0, 2)
                d = q - p
                normal = np.cross(v - u, w - u)

                def dot(a, b):
                    return np.einsum("ij,ij->i", a, b)

                den = dot(normal, d)
                den[den == 0] = np.nan
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = dot(normal, u - p) / den
                    h = np.cross(d, p - u)
                    l = dot(h, w - u) / den
                    m = -dot(h, v - u) / den
                crossing = (r > 0) & (r < 1) & (l >= 0) & (m >= 0) & (l + m <= 1)
                if crossing.any():
                    result.extend([s[test][crossing], t[test][crossing]])
    return np.unique(np.concatenate(result)) if result else np.empty(0, int)


def constrain(x, y, f, tags, side):
    # Reduce fairing locally at thin contacts, with a gradual transition across four rings.
    active = norm(x - y) > 0
    for j in range(12):
        narrow = wedges(y, f, side)
        crossings = intersections(y, f, active)
        thin = quality(y, f) < 0.245
        print("triangles below buffer", thin.sum(), "crossing faces", len(crossings))
        if not (thin.any() or len(narrow) or len(crossings)):
            return y
        strength = np.zeros(len(x))
        strength[narrow] = 1
        strength[f[crossings]] = 1
        strength[f[thin]] = 1
        for _ in range(5):
            m = strength[f].max(1) - 0.17
            for col in f.T:
                np.maximum.at(strength, col, m)
        z = y - (y - x) * 0.72 * strength[:, None]
        active = norm(z - y) > 0
        y = z
    raise ValueError("Incompatible surfaces")


def blend(y, f, tags, side):
    # Fair each through-going horizon across the material seam. The short
    # plate-front faces belong to the same horizon as the two limbs.
    n = len(y)
    immutable = np.zeros(n, bool)
    immutable[f[(tags <= 6) | np.isin(tags, [13, 14, 24, 46, 47, 48, 49, 67, 78, 38])]] = True
    z = y.copy()
    for codes, band in [([12, 19], 100), ([26, 28, 89], 40)]:
        g = f[np.isin(tags, codes)]
        e, counts = np.unique(edges(g, n), return_counts=True)
        a, b = np.divmod(e, n)
        seam = np.intersect1d(f[tags == codes[0]], f[np.isin(tags, codes[1:])])
        dist = cKDTree(y[seam]).query(y, distance_upper_bound=band)[0]
        move = (dist < band) & ~immutable
        move[np.r_[a[counts != 2], b[counts != 2]]] = False
        i, j = np.r_[a, b], np.r_[b, a]
        weight = 1 / norm(y[i] - y[j])
        weight /= np.bincount(i, weights=weight, minlength=n)[i]
        avg = csr_matrix((weight, (i, j)), shape=(n, n))
        move &= np.bincount(i, minlength=n) > 0
        triangles = f[move[f].any(1)]
        mix = 0.55 * np.cos(np.pi / 2 * dist[move] / band) ** 2
        for _ in range(25):
            trial = z.copy()
            trial[move] += mix[:, None] * ((avg @ z)[move] - z[move])
            check = triangles
            for _ in range(12):
                bad = (quality(trial, check) < 0.245) | (
                    (cross(z, check) * cross(trial, check)).sum(1) <= 0
                )
                if not bad.any():
                    break
                ids = np.unique(check[bad])
                trial[ids] = z[ids] + 0.3 * (trial[ids] - z[ids])
                check = triangles[np.isin(triangles, ids).any(1)]
            z = trial
        print(codes, len(seam), move.sum(), np.percentile(norm(z - y)[move], [50, 95, 100]))
    return constrain(y, z, f, tags, side)


def corners(x, y, f, tags, side):
    # A short seam opposite two long faces can bound a sliver even at right angles.
    # Test the corner spanned by adjacent faces from distinct surface patches.
    def measure(p, a, b, c, d):
        u = p[b] - p[a]
        v = np.cross(u, p[c] - p[a])
        w = np.cross(u, p[d] - p[a])
        cosine = np.einsum("ij,ij->i", v, w) / norm(v) / norm(w)
        v6 = np.abs(np.einsum("ij,ij->i", v, p[d] - p[a]))
        lengths = np.array(
            [norm(p[i] - p[j]) for i, j in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))]
        )
        ab, ac, ad, bc, bd, cd = lengths
        worst = np.maximum.reduce([ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd])
        return cosine, np.sqrt(2) * v6 / worst

    result = []
    for k in materials:
        faces = shell(f, side, k)
        labels = np.r_[tags[side[:, 0] == k], tags[side[:, 1] == k]]
        e = edges(faces, len(x))
        i, j = e.argsort().reshape(-1, 2).T
        keep = labels[i // 3] != labels[j // 3]
        i, j = i[keep], j[keep]
        a, b = np.divmod(e[i], len(x))
        c, d = faces[i // 3, (i % 3 + 2) % 3], faces[j // 3, (j % 3 + 2) % 3]
        _, before = measure(x, a, b, c, d)
        cos, q = measure(y, a, b, c, d)
        risky = (cos > np.cos(np.radians(100))) & (q < 0.16) & (q < 0.92 * before)
        candidates = np.c_[a, b, c, d][risky]
        if not len(candidates):
            continue
        # Estimate the best scaled Jacobian reachable within the movement budget.
        anchor = y[candidates]
        p = anchor.copy()
        idx = np.arange(len(p) * 4).reshape(-1, 4).T

        def score(v):
            return measure(v.reshape(-1, 3), *idx)[1]

        for _ in range(8):
            g = np.zeros_like(p)
            initial = score(p)
            for i in range(4):
                for j in range(3):
                    v = p.copy()
                    v[:, i, j] += 1e-5
                    g[:, i, j] = (score(v) - initial) / 1e-5
            p = anchor + g / np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-12)
        bad = score(p) < 0.201
        print("corner risk", k, bad.sum())
        result.append(candidates[bad])
    return np.vstack(result) if result else np.empty((0, 4), int)


def protect_corners(x, y, f, tags, side):
    risk = corners(x, y, f, tags, side)
    level = np.zeros(len(x))
    level[risk] = 1.0
    for _ in range(3):
        spread = level[f].max(1) - 0.25
        for col in f.T:
            np.maximum.at(level, col, spread)
    z = y + 0.58 * level[:, None] * (x - y)
    candidate = constrain(y, z, f, tags, side)
    # Avoid transferring a narrow wedge into the fitted upper-plate contact.
    contact = np.zeros(len(x), bool)
    contact[f[np.isin(tags, [38, 39])]] = True
    moho = f[tags == 89]
    for _ in range(3):
        contact[moho[contact[moho].any(1)]] = True
    candidate[contact] = y[contact]
    return constrain(y, candidate, f, tags, side)


def reconstruct():
    read_surfaces()
    x, f, tags, side = np.load(out / "template.npz").values()
    y = constrain(x, smooth(x, f, tags), f, tags, side)
    y = blend(y, f, tags, side)
    y = protect_corners(x, y, f, tags, side)
    metrics(y, f, tags)
    preflight(y, f, tags, side)
    np.save(out / "surfaces.npy", y)


def preflight(x, f, tags, side):
    q = quality(x, f)
    print("surface minimum", q.min())
    assert np.all(q > 0.2)
    for k in materials:
        a = shell(f, side, k)
        e = a.ravel().astype(np.int64) * len(x) + np.roll(a, -1, axis=1).ravel()
        assert len(e) == len(np.unique(e))
        assert np.all(np.unique(edges(a, len(x)), return_counts=True)[1] == 2)
        assert (x[a[:, 0]] * cross(x, a)).sum() > 0
    surf = pv.PolyData.from_regular_faces(x / R, f)
    surf["Entity"] = tags
    surf["scaled_jacobian"] = q
    surf.save(out / "surfaces.vtp")


# %% Gmsh fills one closed solid per material and UW3 optimises its interior.
def modules():
    import benchmark_sumatra_tets as shell_module

    shell_module.OUT = source / "sumatra_tets"
    import sumatra_model1_full as full

    return full


def fill(k, refinement=None):
    b = modules().b
    y = np.load(out / "surfaces.npy")
    _, f, tags, side = np.load(out / "template.npz").values()
    a = shell(f, side, k)
    ids, tri = np.unique(a, return_inverse=True)
    path = out / f"solid{k}.msh"
    b.fill_closed(y[ids] / R, tri.reshape(-1, 3), k, path, refinement)
    points, t = b.read(path)
    d, j = cKDTree(points).query(y[ids] / R)
    assert not d.any()
    q = b.terrain.shell.quality(pv.UnstructuredGrid({10: t}, points))
    print(k, len(t), q.min(), sum(q <= 0.2))
    assert q.min() > 0


def combine():
    full = modules()
    y = np.load(out / "surfaces.npy") / R
    original, f, tags, side = np.load(out / "template.npz").values()
    pieces = []
    for k in materials:
        points, t = np.load(out / f"solid{k}.npz").values()
        ids = np.unique(shell(f, side, k))
        d, j = cKDTree(points).query(y[ids])
        assert not d.any()
        row = np.full(len(points), -1, np.int32)
        row[j] = ids
        free = row < 0
        row[free] = len(y) + np.arange(free.sum())
        y = np.vstack([y, points[free]])
        surface = pv.UnstructuredGrid({10: t}, points).extract_surface(algorithm="dataset_surface")
        actual = row[surface["vtkOriginalPointIds"][surface.regular_faces]]
        np.testing.assert_array_equal(
            np.sort(keys(actual, len(y))), np.sort(keys(shell(f, side, k), len(y)))
        )
        pieces.append(row[t])
    m = np.repeat(np.array(materials, dtype=np.uint8), list(map(len, pieces)))
    cells = np.vstack(pieces)
    np.savez(out / "joined.npz", y=y, t=cells, m=m)


def improve(k):
    full = modules()
    path = out / f"solid{k}.msh"
    points, t = full.b.read(path)
    points, t = full.b.improve(points, t)
    q = full.cv.quality(pv.UnstructuredGrid({10: t}, points))
    print("after topology", k, len(t), q.min(), (q <= 0.2).sum())
    np.savez(out / f"solid{k}.npz", points=points, t=t)


def optimise():
    full = modules()
    from scipy.optimize import minimize
    from underworld3.utilities.tetrahedral_smoothing import _loss, _signed_quality

    y, t, m = np.load(out / "joined.npz").values()
    _, f, tags, side = np.load(out / "template.npz").values()
    n = len(np.load(out / "surfaces.npy"))
    fixed = np.zeros(len(y), bool)
    fixed[f[tags <= 6]] = True
    q = full.cv.quality(pv.UnstructuredGrid({10: t}, y))
    print("After connectivity optimisation", q.min(), np.sum(q <= 0.2))
    # A shared node moves once for all incident volumes. Preserve the outer
    # boundary and limit interface motion to one kilometre in three dimensions.
    z = y.copy()
    moving = np.unique(t[q < 0.201])
    for exponent in range(4, 10):
        moving = moving[~fixed[moving]]
        if not len(moving):
            break
        lookup = np.full(len(y), len(moving), np.int32)
        lookup[moving] = np.arange(len(moving))
        ix = np.flatnonzero((lookup[t] != len(moving)).any(1))
        local = lookup[t[ix]]
        original = y[t[ix]] * R
        scale = np.full(len(moving) + 1, np.inf)
        np.minimum.at(scale, local, norm(np.ptp(original, axis=1))[:, None])
        scale = scale[:-1, None]
        boundary = moving < n

        def project(u):
            # Project onto the actual displacement ball, avoiding a preferred axis.
            v = u.reshape(-1, 3).copy()
            length = norm(v) * scale[:, 0]
            active = boundary & (length > 1.0)
            v[active] /= length[active, None]
            return v, active, length

        def objective(u):
            v, active, length = project(u)
            value, gradient = _loss(v.ravel(), original, scale, local, floor, 10.0 ** (-exponent))
            axis = v[active] * scale[active]
            g = gradient.reshape(-1, 3)
            g[active] = (g[active] - axis * (g[active] * axis).sum(1)[:, None]) / length[
                active, None
            ]
            return value, g.ravel()

        start = ((z[moving] - y[moving]) * R / scale).ravel()
        floor = np.maximum(0.203, 0.65 * q[ix])
        sol = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-15, "gtol": 1e-11},
        )
        z[moving] = y[moving] + scale * project(sol.x)[0] / R
        after = _signed_quality(z[t[ix]])
        print(
            exponent,
            len(moving),
            after.min(),
            np.sum(after <= 0.2),
            np.max(norm(z[:n] - y[:n])) * R,
        )
        if after.min() > 0.2:
            break
        moving = np.union1d(moving, t[ix[after < 0.202]])
    q = full.cv.quality(pv.UnstructuredGrid({10: t}, z))
    print("Final quality", q.min(), np.sum(q <= 0.2), quality(z, f).min())
    np.save(out / "optimised.npy", z)
    assert quality(z, f).min() > 0.2
    np.testing.assert_array_equal(z[fixed], y[fixed])
    return q.min() > 0.2


def adapt():
    # Refill only unresolved solids. Keep the same surface nodes and labels
    # while adding a local Gmsh size constraint around low-quality cells.
    full = modules()
    for factor in (0.45, 0.3, 0.22):
        with np.load(out / "joined.npz") as a:
            y, t, m = a["y"], a["t"], a["m"]
        z = np.load(out / "optimised.npy")
        q = full.cv.quality(pv.UnstructuredGrid({10: t}, z))
        if q.min() > 0.2:
            return
        for k in np.unique(m[q <= 0.2]):
            patch = y[t[(m == k) & (q <= 0.2)]]
            size = norm(np.ptp(patch, axis=1)) * R * factor
            print("Refilling", k, size)
            fill(int(k), (patch.mean(1), size))
            improve(int(k))
        combine()
        if optimise():
            return
    raise ValueError("Volume quality floor could not be reached")


# %% Export the original physical groups and verify the shared faces in UW3.
def write_gmsh(y, t, m, f, tags):
    groups = json.loads((out / "groups.json").read_text())
    lines = np.load(out / "lines.npz")
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model.add("Surface-first Model 1")
        for d, ids in [
            (1, map(int, lines.files)),
            (2, np.unique(tags)),
            (3, [70 + k for k in materials]),
        ]:
            for tag in ids:
                model.addDiscreteEntity(d, int(tag))
        for d, tag, label, entities in groups:
            model.addPhysicalGroup(d, entities, tag, name=label)
        mesh.addNodes(3, 71, np.arange(1, len(y) + 1), y.ravel())
        for tag, v in lines.items():
            assert v.min() >= 0
            mesh.addElementsByType(int(tag), 1, [], v.ravel() + 1)
        for tag in np.unique(tags):
            mesh.addElementsByType(int(tag), 2, [], f[tags == tag].ravel() + 1)
        for k in materials:
            mesh.addElementsByType(70 + k, 4, [], t[m == k].ravel() + 1)
        mesh.reclassifyNodes()
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(out / "mesh.msh"))
    finally:
        gmsh.finalize()


def check_export():
    full = modules()
    _, f, tags, side = np.load(out / "template.npz").values()
    s = np.load(out / "surfaces.npy")
    y = np.load(out / "optimised.npy")
    with np.load(out / "joined.npz") as a:
        t, m = a["t"], a["m"]
    # Restore the exact floating-point terrain coordinates after the km round trip.
    top = pv.read(source / "model1_boundaries/terrain.vtp")
    np.testing.assert_allclose(y[: top.n_points], top.points, atol=1e-15, rtol=0)
    y[: top.n_points] = top.points
    q = full.cv.quality(pv.UnstructuredGrid({10: t}, y))
    assert np.all(q > 0.2)
    delta = norm(y[: len(s)] * R - s)
    report = dict(
        tetrahedra=len(t),
        minimum=float(q.min()),
        failed=int((q <= 0.2).sum()),
        movement_km_max=float(delta.max()),
        gmsh=gmsh.__version__,
        material_ids=full.materials,
        depth_km=1000,
    )
    print(report)
    assert delta.max() <= 1.0000001
    preflight_final = quality(y, f)
    assert preflight_final.min() > 0.2
    report["reconstruction_displacement_km_p50_p95_max"] = np.percentile(
        norm(s - np.load(out / "template.npz")["x"]), [50, 95, 100]
    ).tolist()
    report["surface_minimum"] = float(preflight_final.min())
    report["surface_triangles"] = len(f)
    report["angles_p50_p95_pct_above_30"] = metrics(y, f, tags)
    report["reference_angles_p50_p95_pct_above_30"] = metrics(
        np.load(out / "template.npz")["x"], f, tags
    )
    crossings = intersections(y[: len(s)] * R, f, delta > 1e-9)
    assert not len(crossings)
    report["crossing_faces_after_optimisation"] = len(crossings)
    faces, labels = full.shells(y, t, m, report)
    # The generated mesh must reproduce every pre-defined interface triangle and pair.
    for k in np.unique(labels):
        np.testing.assert_array_equal(
            np.sort(keys(faces[labels == k], len(y))), np.sort(keys(f[tags == k], len(y)))
        )
    assert len(faces) == (tags > 6).sum()
    write_gmsh(y, t, m, f, tags)
    full.assess(out, y, faces, labels, report)
    (out / "geometry.json").write_text(json.dumps(report, indent=2))
    report.update(full.verify(out, y, t, m, faces, labels))
    (out / "verified.json").write_text(json.dumps(report, indent=2))


def fields(full, y, t, m):
    # Resample thermal and sediment properties on the new nodes, never material IDs.
    import sumatra_sampling as sampling

    hwr = full.cv.hwr
    ocean = (m == 2) | (m == 6)
    upper = (m == 3) | (m == 7)
    ids = np.unique(t[ocean | upper])
    ll = sampling.geographic(y[ids])
    top = pv.read(source / "model1_boundaries/terrain.vtp")
    surface = sampling.Sphere(sampling.geographic(top.points))
    elevation = surface.linear(top["Elevation_m"], ll) / 1000
    depth = np.zeros(len(y))
    depth[ids] = R * (1 - norm(y[ids])) + elevation
    depth[: top.n_points] = 0.0
    values = {}
    a = np.unique(t[ocean])
    age = np.zeros(len(y))
    age[a] = sampling.ocean_age(sampling.geographic(y[a]))
    ao = age[t[ocean]].mean(1)
    z = depth[t[ocean]].mean(1).clip(min=0)
    for key, data in dict(
        Age_Ma=ao, HWR2_C=hwr.temperature(ao, z), HWR2_km=hwr.thickness(ao), DepthBelowFloor_km=z
    ).items():
        values[key] = np.full(len(t), np.nan, np.float32)
        values[key][ocean] = data
    thickness = values["HWR2_km"].copy()
    thickness[m == 4] = 90
    targets = pv.read(source / "model1_plates/volume.vtu")
    a = np.unique(t[upper])
    d, j = cKDTree(targets.points).query(top.points)
    assert not d.any()
    thickness_node = np.zeros(len(y))
    thickness_node[a] = surface.linear(
        targets["UpperBaseDepth_km"][j] + top["Elevation_m"] / 1000, sampling.geographic(y[a])
    )
    thickness[upper] = thickness_node[t[upper]].mean(1).clip(0, 90)
    values["TargetThickness_km"] = thickness
    crust = pv.read(source / "model1_crust/thickness.vtp")
    sediment = np.zeros(len(t), np.float32)
    for k, plate in [(6, 2), (7, 3), (8, 8)]:
        nodes, local = np.unique(t[m == k], return_inverse=True)
        if k == 8:
            sample = full.slab_fields(y[nodes])
            signed = sample[:, 4] - sample[:, 0]
        else:
            ix = np.unique(crust.regular_faces[crust["PlateID"] == plate])
            profile = sampling.Sphere(sampling.geographic(crust.points[ix]))
            signed = (
                profile.linear(crust["Sediment_km"][ix], sampling.geographic(y[nodes]))
                - depth[nodes]
            )
        sediment[m == k] = full.cv.crust.positive_fraction(signed[local.reshape(-1, 4)])
    values["SedimentFraction"] = sediment
    values["CrystallineFraction"] = np.isin(m, [6, 7, 8]).astype(np.float32) - sediment
    return values


def export():
    full = modules()
    report = json.loads((out / "verified.json").read_text())
    _, f, tags, side = np.load(out / "template.npz").values()
    y = np.load(out / "optimised.npy")
    top = pv.read(source / "model1_boundaries/terrain.vtp")
    y[: top.n_points] = top.points
    with np.load(out / "joined.npz") as a:
        t, m = a["t"], a["m"]
    grid = pv.UnstructuredGrid({10: t}, y)
    grid["MaterialID"] = m
    grid["scaled_jacobian"] = full.cv.quality(grid)
    for key, value in fields(full, y, t, m).items():
        grid.cell_data[key] = value
    inside = tags > 6
    full.export_labels(out, grid, m, y, f[inside], tags[inside], report)
    del grid
    report.update(
        method="Reconstructed shared surfaces, eight Gmsh 5 fills, UW3 optimisation",
        coordinates="Earth radii",
        template=str(source / "model1_full/mesh.msh"),
    )
    reference = json.loads((source / "model1_full/quality.json").read_text())
    assert report["material_ids"] == reference["material_ids"]
    assert report["curve_labels"] == reference["curve_labels"]
    assert report["contacts"] == reference["contacts"]
    assert report["megathrust_faces"] == reference["megathrust_faces"]
    (out / "quality.json").write_text(json.dumps(report, indent=2))
    full.show(out)
    full.interactive(out)
    compare(y * R, out / "comparison.png")


# %% Compare the measured interfaces using the same camera and flat shading.
def compare(y, path):
    # Use identical flat lighting on both geometries. No plot-time smoothing.
    x, f, tags, side = np.load(out / "template.npz").values()
    slab = f[tags == 18]
    plot = pv.Plotter(shape=(2, 2), window_size=(1960, 1420), off_screen=True, border=False)
    lon = np.radians(101.0)
    radial = np.array([np.cos(lon), np.sin(lon), 0.0])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([0.0, 0.0, 1.0])
    centre = radial * (R - 260) - east * 168
    for col, (title, p) in enumerate(
        [("Hybrid reference", x), ("Surface-first reconstruction", y)]
    ):
        plot.subplot(0, col)
        plot.set_background("#eef3f6")
        heading = plot.add_text(
            title + "   /   Slab top", position=(24, 654), font_size=12, color="#153653"
        )
        heading.GetTextProperty().SetBackgroundColor(0.933, 0.953, 0.965)
        heading.GetTextProperty().SetBackgroundOpacity(1.0)
        part = pv.PolyData.from_regular_faces(p, slab)
        plot.add_mesh(part, color="#4e94ae", ambient=0.16, diffuse=0.84, smooth_shading=False)
        plot.camera_position = [centre + radial * 1150 + east * 1250 + north * 520, centre, north]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 506
        plot.reset_camera_clipping_range()
        plot.subplot(1, col)
        plot.set_background("#ffffff")
        plot.add_text(title + "   /   Equatorial section", font_size=14, color="#153653")
        for ids, color, label in [
            ([18, 38, 78, 67], "#007389", "Top"),
            ([89, 28, 26], "#e3812c", "Moho"),
            ([19, 12], "#492781", "Base and rim"),
        ]:
            selected = np.isin(tags, ids)
            if 18 in ids:
                selected |= (tags == 1) & (side[:, 0] == 6)
            profile = pv.PolyData.from_regular_faces(p, f[selected]).slice(
                normal=north, origin=(0, 0, 0)
            )
            plot.add_mesh(profile, color=color, line_width=4, label=label)
        plot.add_legend(
            bcolor="white",
            loc="lower left",
            size=(0.24, 0.19),
            face="rectangle",
            font_family="arial",
        )
        plot.camera_position = [centre - 1400 * north, centre, radial]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 334
        plot.reset_camera_clipping_range()
    plot.screenshot(path)
    plot.close()


def plot_errors():
    """Map discrepancies in the archived slab samples and reconstructed Moho."""
    samples = pv.read(out / "geometry_errors.vtp")
    chart = pv.Plotter(shape=(1, 3), window_size=(2100, 860), off_screen=True, border=False)
    centre = np.array(samples.center)
    radial = centre / np.linalg.norm(centre)
    for i, (tag, title) in enumerate(
        [(18, "Deep slab top"), (19, "Slab base and rim"), (89, "Moho thickness residual")]
    ):
        chart.subplot(0, i)
        chart.set_background("#f4f7fa")
        select = samples["PairID"] == tag
        err = samples["Error_km"][select]
        cloud = pv.PolyData(samples.points[select])
        cloud["Error_km"] = err
        chart.add_text(title, font_size=16, color="#16344a")
        chart.add_text(
            f"95th percentile {np.percentile(err,95):.2f} km    /    Max {err.max():.2f} km",
            position=(12, 753),
            font_size=11,
            color="#16344a",
        )
        chart.add_mesh(
            cloud,
            scalars="Error_km",
            point_size=6,
            cmap="viridis",
            clim=(0, 10),
            above_color="#d02829",
            lighting=False,
            scalar_bar_args=dict(
                title=f"{title} error (km)",
                color="#16344a",
                above_label=">10",
                fmt="%.0f",
                n_labels=3,
                title_font_size=18,
                label_font_size=16,
            ),
        )
        chart.camera_position = [centre + radial, centre, (0, 0, 1)]
        chart.enable_parallel_projection()
        chart.camera.parallel_scale = 0.44
        chart.reset_camera_clipping_range()
    chart.screenshot(out / "errors.png")
    chart.close()


def audit():
    """Reopen the saved files and verify groups and VTK quality independently."""
    new, old = out, source / "model1_full"

    def names(path):
        with (path / "mesh.msh").open("rb") as f:
            for line in f:
                if line.strip() == b"$PhysicalNames":
                    return sorted(next(f).decode().strip() for _ in range(int(next(f))))
        raise ValueError(path)

    before = names(old)
    assert names(new) == before, (set(before) - set(names(new)), set(names(new)) - set(before))
    audit = {}
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(new / "mesh.msh"))
        model = gmsh.model
        mesh = model.mesh
        audit["groups"] = {}
        for dim, tag in model.getPhysicalGroups():
            label = model.getPhysicalName(dim, tag)
            n = sum(
                len(arr)
                for entity in model.getEntitiesForPhysicalGroup(dim, tag)
                for arr in mesh.getElements(dim, entity)[1]
            )
            assert n > 0, label
            audit["groups"][label] = dict(dimension=int(dim), id=int(tag), count=n)
        assert len(audit["groups"]) == len(before)
        ids, x, _ = mesh.getNodes()
        lut = np.full(int(ids.max()) + 1, -1)
        lut[ids] = np.arange(len(ids))
        for name, etype, size, vtk in [("surface", 2, 3, 5), ("volume", 4, 4, 10)]:
            nodes = mesh.getElementsByType(etype)[1]
            cells = lut[nodes].reshape(-1, size)
            assert cells.min() >= 0
            grid = pv.UnstructuredGrid({vtk: cells}, x.reshape(-1, 3))
            q = grid.cell_quality("scaled_jacobian")["scaled_jacobian"]
            audit[name] = dict(count=len(q), minimum=float(q.min()), failed=int((~(q > 0.2)).sum()))
            print(name, audit[name])
            assert np.all(q > 0.2)
            del cells, grid, nodes, q
    finally:
        gmsh.finalize()
    original = json.loads((old / "quality.json").read_text())
    report = json.loads((new / "quality.json").read_text())
    assert original["material_ids"] == report["material_ids"]
    assert set(original["contacts"]) == set(report["contacts"])
    assert original["curve_labels"] == report["curve_labels"]
    assert report["tetrahedra"] == audit["volume"]["count"]
    assert report["megathrust_faces"] == audit["groups"]["Megathrust"]["count"]
    print("Preserved", len(before), "physical groups")
    for name in ["model1.vtu", "interfaces.vtp"]:
        g = pv.read(new / name)
        if name.endswith(".vtu"):
            assert np.count_nonzero(g.celltypes == 10) == report["tetrahedra"]
            assert set(np.unique(g["MaterialID"][g.celltypes == 10])) == set(
                map(int, original["material_ids"])
            )
        else:
            assert int(g["Megathrust"].sum()) == report["megathrust_faces"]
            assert set(original["contacts"]).issubset(g.cell_data.keys())
        del g
    (new / "audit.json").write_text(json.dumps(audit, indent=2))


# %% No tetrahedra are created until all eight surface shells pass preflight.
def run():
    if not gmsh.__version__.startswith("5.") or not __debug__:
        raise RuntimeError("Run with Gmsh 5 and assertions enabled.")
    reconstruct()
    for k in materials:
        fill(k)
        improve(k)
    combine()
    if not optimise():
        adapt()
    check_export()
    export()
    audit()
    plot_errors()


if __name__ == "__main__":
    run()

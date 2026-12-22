# %% Sumatra Model 1 — extend the HWR-2 plates into the mantle.
# Run from the repository root with output/gmsh5/uw3-gmsh5.
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

if __package__:
    from . import sumatra_model1_crust_volumes as cv
else:
    import sumatra_model1_crust_volumes as cv

b = cv.hwr.bases
terrain = b.terrain
R = cv.R
output = cv.output.parent / "model1_full"
archive = terrain.archive.parents[2] / "slab2_data_mod/sum/sum_lld_files"


# %% Keep the original correspondence between samples, including steep dips.
def source():
    def read(name):
        return np.loadtxt(archive / ("sum_" + name + "_lld.txt"), delimiter=",")

    raw = read("top_layer")
    top = read("5up_top_layer")
    base = read("5up_bot_layer_var")
    ij = np.rint(raw[:, :2] * 20).astype(int)
    ij -= ij.min(0) - 1
    grid = np.full(ij.max(0) + 2, -1)
    grid[tuple(ij.T)] = np.arange(len(ij))
    neighbours = grid[
        tuple((ij[:, None] + np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])).transpose(2, 0, 1))
    ]
    rim = (neighbours < 0).any(1) & (top[:, 2] > 150)

    def cart(a):
        return terrain.shell.points(*a.T) * R

    assert top.shape == base.shape == raw.shape
    return cart(top), cart(base), rim


def sizing(skin):
    top, base, rim = source()
    pts = []
    sizes = []
    for data, size in [(top, 5.0), (base, 13.0), (top[rim], 2.5), (base[rim], 2.5)]:
        _, ix = np.unique(np.rint(data / (size * 1.7)), axis=0, return_index=True)
        pts.append(data[ix])
        sizes.extend([size] * len(ix))
    # Respect the fixed coarse side-wall triangulation where the deep slab
    # exits the domain. Keep refinement that can grade back to the shell.
    points = np.vstack(pts)
    sizes = np.array(sizes)
    f = skin.regular_faces
    a, c = f.ravel(), np.roll(f, 1, axis=1).ravel()
    h = np.bincount(
        a, weights=R * np.linalg.norm(skin.points[a] - skin.points[c], axis=1)
    ) / np.bincount(a)
    d, idx = cKDTree(skin.points * R).query(points, k=6)
    lower = np.max(0.78 * h[idx] - 0.30 * d, axis=1)
    bins = np.array([2.5, 5, 8, 13, 20, 32, 50, 80, 100])
    sizes = bins[np.searchsorted(bins, np.maximum(lower, sizes).clip(max=100))]
    return points / R, sizes


def mantle(folder):
    g = pv.read(cv.output / "model1.vtu")
    t = g.cells_dict[10]
    cells = t[g["MaterialID"][: len(t)] == 1]
    skin = pv.UnstructuredGrid({10: cells}, g.points).extract_surface(algorithm="dataset_surface")
    assert skin.n_open_edges == 0
    path = folder / "mantle.msh"
    b.fill_closed(skin.points, skin.regular_faces, 1, path, sizing(skin))
    x, t = b.read(path)
    print(len(x), len(t))
    return x, t, skin


# %% Retain every node on the existing mantle shell during UW3 optimisation.
def optimise(x, t, skin):
    d, ids = cKDTree(x).query(skin.points)
    assert not d.any()
    walls = {1: ids[skin.regular_faces]}
    # Try UW3 connectivity changes before smoothing fully constrained tetrahedra.
    # The patch keeps the mantle shell fixed, including all shared plate faces.
    x, t = b.improve(x, t)
    # Consume only unresolved low-quality cavities and test the new mesh after each change.
    q = cv.quality(pv.UnstructuredGrid({10: t}, x))
    while q.min() <= 0.2:
        new_x, new_t = cavity(x, t, int(q.argmin()))
        if len(new_x) == len(x):
            break
        x, t = new_x, new_t
        q = cv.quality(pv.UnstructuredGrid({10: t}, x))
    x = b.optimise(x, t, walls, {})
    exterior = pv.UnstructuredGrid({10: t}, x).extract_surface(algorithm="dataset_surface")
    actual = exterior["vtkOriginalPointIds"][exterior.regular_faces]
    np.testing.assert_array_equal(
        np.sort(face_keys(actual, len(x))), np.sort(face_keys(walls[1], len(x)))
    )
    np.testing.assert_array_equal(x[ids], skin.points)
    return x, t


# %% Interpolate local normal depth and thickness from the archived paired columns.
def slab_fields(x):
    a, z, _ = source()
    length = np.linalg.norm(z - a, axis=1)
    normal = (z - a) / length[:, None]
    foot = cv.crust.output / "thickness.vtp"
    columns = pv.read(foot)
    ocean = np.unique(columns.regular_faces[columns.cell_data["PlateID"] == 2])
    # Carry the closest incoming column down the slab, including sediment cover.
    sites = terrain.sampling.Sphere(terrain.geographic(columns.points[ocean]))
    ix = ocean[sites.nearest(terrain.geographic(a))]
    profiles = np.c_[a, z, columns["SolidColumn_km"][ix], columns["Sediment_km"][ix]]

    # Locate the closest depth layer in 3D before interpolating on the sphere.
    # Keep the original lateral support and 45 km search radius.
    fractions = np.linspace(0, 1, 16)
    layers = np.array([a + s * (z - a) for s in fractions])
    tree = cKDTree(layers.reshape(-1, 3))
    values = np.zeros((len(x), 5))
    values[:, 2] = -45
    layer = np.full(len(x), -1)
    closest = np.zeros(len(x), int)
    for block in np.array_split(np.arange(len(x)), len(x) // 30000 + 1):
        part = x[block] * R
        distance, j = tree.query(part, k=8, distance_upper_bound=45)
        i = j % len(a)
        offset = part[:, None] - a[i]
        depth = np.sum(offset * normal[i], axis=2)
        lateral = np.linalg.norm(offset - depth[:, :, None] * normal[i], axis=2)
        lateral[~np.isfinite(distance)] = np.inf
        valid = np.isfinite(distance[:, 0])
        rows = block[valid]
        values[rows, 2] = 10 - lateral[valid].min(1)
        layer[rows], closest[rows] = np.divmod(j[valid, 0], len(a))

    for k, s in enumerate(fractions):
        rows = np.flatnonzero(layer == k)
        if not len(rows):
            continue
        sites = terrain.sampling.Sphere(terrain.geographic(layers[k]))
        query = terrain.geographic(x[rows])
        field = np.column_stack([sites.linear(col, query) for col in profiles.T])
        # At folds and open edges a spherical triangle can bridge unrelated
        # columns. Keep the local paired observation if it is closer in 3D.
        point = x[rows] * R
        near = closest[rows]
        predicted = (1 - s) * field[:, :3] + s * field[:, 3:6]
        fallback = np.linalg.norm(predicted - point, axis=1) > np.linalg.norm(
            layers[k, near] - point, axis=1
        )
        field[fallback] = profiles[near[fallback]]
        axis = field[:, 3:6] - field[:, :3]
        values[rows, 1] = np.linalg.norm(axis, axis=1)
        values[rows, 0] = np.sum((point - field[:, :3]) * axis, axis=1) / values[rows, 1]
        values[rows, 3:] = field[:, 6:]
    return values


# %% Shared faces form the outer slab shell and the internal slab Moho.
def partition(x, t, score, weight):
    p = cv.p
    pair, _, _ = p.neighbours(t, np.empty((0, 3), int), int(t.max()) + 1)
    group = p.cut(score, pair, weight)
    for j in range(60):
        cc = p.components(group, pair)
        changed = False
        for side in (False, True):
            rows = np.flatnonzero(group == side)
            counts = np.bincount(cc[rows])
            other = rows[cc[rows] != counts.argmax()]
            if len(other):
                group[other] = not side
                changed = True
                break
        if changed:
            continue
        for side in (True, False):
            bad = p.split_stars(t, pair, group == side)
            if len(bad):
                # Resolve disconnected fans around a vertex together.
                mask = np.zeros(int(t.max()) + 1, bool)
                mask[bad] = True
                group[mask[t].any(1)] = not side
                print("fans", j, side, len(bad), flush=True)
                break
        else:
            # At triple junctions, a connected vertex fan can still wrap an
            # edge twice. Make each such edge star single-valued.
            repair = False
            for side in (True, False):
                skin = pv.UnstructuredGrid({10: t[group == side]}, x).extract_surface(
                    algorithm="dataset_surface"
                )
                if not skin.n_open_edges:
                    continue
                f = skin["vtkOriginalPointIds"][skin.regular_faces]
                edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
                a, c = np.sort(edges, axis=1).T
                key, count = np.unique(a * len(x) + c, return_counts=True)
                bad = key[count > 2]
                print("edge fans", j, side, len(bad))
                mark = np.zeros(len(x), bool)
                mark[np.r_[bad // len(x), bad % len(x)]] = True
                group[mark[t].sum(1) >= 2] = not side
                repair = True
                break
            if repair:
                continue
            print("connected", j, group.sum(), len(group))
            return group
    raise ValueError("Material contacts did not converge")


def classify(x, t, fields):
    depth, length, edge, _, _ = fields.T
    signed = np.minimum.reduce([depth, length - depth, edge])
    score = signed[t].mean(1) / np.maximum(2, np.ptp(signed[t], axis=1))
    # Increase the penalty on exposed faces only if the initial cut creates
    # tunnels or pinched contacts. Keep the source fields and mesh fixed.
    for weight in (0.22, 0.35, 0.55):
        slab = partition(x, t, score, weight)
        for region in (slab, ~slab):
            skin = pv.UnstructuredGrid({10: t[region]}, x).extract_surface(
                algorithm="dataset_surface"
            )
            if skin.n_open_edges or skin.n_points - skin.n_cells // 2 != 2:
                break
            topology(skin)
        else:
            print("Slab partition weight", weight)
            return close_crust(x, t, layers(x, t, fields, slab))
    raise ValueError("No slab partition produced closed genus-zero slab and mantle surfaces")


def close_crust(x, t, m):
    # Suppress isolated windows in the crust at the outer edge of the slab.
    # Keep the principal exposed patch of lithospheric mantle.
    rows = np.flatnonzero(m >= 8)
    cells = t[rows]

    def shell(c):
        skin = pv.UnstructuredGrid({10: c}, x).extract_surface(algorithm="dataset_surface")
        return skin["vtkOriginalPointIds"][skin.regular_faces]

    outer = shell(cells)
    keys = face_keys(outer, len(x))
    pair, _, _ = cv.p.neighbours(cells, np.empty((0, 3), int), len(x))
    for _ in range(12):
        rock = m[rows] == 9
        mantle = shell(cells[rock])
        exposed = mantle[np.isin(face_keys(mantle, len(x)), keys)]
        surf = pv.PolyData.from_regular_faces(x, exposed).clean().connectivity()
        main = exposed[surf.cell_data["RegionId"] == 0]
        pinches = np.setdiff1d(np.intersect1d(outer, mantle), main)
        cover = shell(cells[~rock])
        front = cover[np.isin(face_keys(cover, len(x)), keys)]
        pinches = np.union1d(pinches, np.setdiff1d(np.intersect1d(outer, cover), front))
        bad = np.union1d(pinches, cv.p.split_stars(cells, pair, rock))
        if not len(bad):
            break
        take = rock & np.isin(cells, bad).any(1)
        print("cover", len(bad), take.sum())
        m[rows[take]] = 8
    for k in (8, 9):
        skin = pv.UnstructuredGrid({10: t[m == k]}, x).extract_surface(algorithm="dataset_surface")
        print("shell", k, skin.n_open_edges, skin.n_points - skin.n_cells // 2)
        assert not skin.n_open_edges and skin.n_points - skin.n_cells // 2 == 2
        assert skin.connectivity().cell_data["RegionId"].max() == 0
    return m


def layers(x, t, fields, slab):
    depth, length, edge, thick, _ = fields.T
    cells = t[slab]
    h = thick - depth
    score = h[cells].mean(1) / np.maximum(2, np.ptp(h[cells], axis=1))
    # The slab must have a continuous crust even where one tetrahedron spans
    # the entire incoming thickness. Pin the exterior one-ring on the top side.
    shell = pv.UnstructuredGrid({10: cells}, x).extract_surface(algorithm="dataset_surface")
    f = shell["vtkOriginalPointIds"][shell.regular_faces]
    level = depth[f].mean(1)
    width = length[f].mean(1)
    top = (width > 0) & (level < np.minimum(0.38 * width, thick[f].mean(1) + 5))
    constrained = np.zeros(len(x), bool)
    constrained[f[top]] = True
    score[constrained[cells].any(1)] = 10
    crust = partition(x, cells, score, 0.15)
    m = np.ones(len(t), np.uint8)
    m[slab] = np.where(crust, 8, 9)
    for k in [1, 8, 9]:
        skin = pv.UnstructuredGrid({10: t[m == k]}, x).extract_surface(algorithm="dataset_surface")
        print(k, skin.n_open_edges, skin.n_points - skin.n_cells // 2, cv.quality(skin).min())
        assert not skin.n_open_edges
    return m


# %% Weld the two meshes at their common shell, preserving original terrain ordering.
materials = {
    1: "Mantle",
    2: "OceanicLithosphericMantle",
    3: "UpperPlateLithosphericMantle",
    4: "IncomingContinental",
    **cv.names,
    8: "SlabCrust",
    9: "SlabLithosphericMantle",
}
contacts = {
    18: "SlabTop",
    19: "SlabBaseAndRim",
    89: "SlabMoho",
    68: "CrustJoin",
    29: "LithosphereJoin",
    28: "OceanMantleSlabCrust",
    69: "OceanCrustSlabMantle",
    48: "ContinentalSlabCrust",
    49: "ContinentalSlabMantle",
    38: "UpperMantleSlabCrust",
    78: "UpperCrustSlabCrust",
    39: "UpperMantleSlabMantle",
    79: "UpperCrustSlabMantle",
}


# %% Join the incoming crust to the slab around the fixed forearc toe.
def bend(g):
    front = pv.read(cv.hwr.output / "interfaces.vtp")

    def vertices(k):
        return np.unique(front.regular_faces[front["InterfaceID"] == k])

    toe = np.intersect1d(vertices(12), vertices(23))
    assert len(toe) > 0
    d, ix = cKDTree(g.points).query(front.points[toe])
    assert not d.any()
    t = g.cells_dict[10]
    mat = g["MaterialID"][: len(t)]
    rows = np.flatnonzero(np.isin(mat, [2, 6]))
    cells = t[rows].astype(np.int32)
    original = mat[rows] == 6
    star = np.zeros(g.n_points, bool)
    star[ix] = True
    score = np.where(original | star[cells].any(1), 5.0, -5.0)
    fitted = partition(g.points, cells, score, 0.2)
    print("bend", len(ix), sum(fitted & ~original), sum(original & ~fitted), flush=True)
    assert not (original & ~fitted).any()
    assert np.all(fitted[star[cells].any(1)])
    g["MaterialID"][rows[fitted]] = 6
    return int((fitted & ~original).sum())


def join(g, x, t, m, skin):
    old = g.cells_dict[10]
    keep = g["MaterialID"][: len(old)] != 1
    valid = np.zeros(g.n_points, bool)
    valid[old[keep]] = True
    ids = skin["vtkOriginalPointIds"]
    valid[ids] = True
    oldids = valid.cumsum() - 1
    d, j = cKDTree(x).query(skin.points)
    assert not d.any()
    newids = np.full(len(x), -1, np.int32)
    newids[j] = oldids[ids]
    add = newids < 0
    newids[add] = valid.sum() + np.arange(add.sum())
    y = np.vstack([g.points[valid], x[add]])
    cells = np.vstack([oldids[old[keep]], newids[t]]).astype(np.int32)
    mat = np.r_[g["MaterialID"][: len(old)][keep], m]
    return y, cells, mat, keep


def face_keys(f, n):
    a, c, d = np.sort(f.astype(np.int64), axis=1).T
    return (a * n + c) * n + d


def topology(skin):
    # Connect corners around each vertex through paired edges. A closed surface
    # can still have two disjoint fans touching at a single point.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    f = skin.regular_faces
    i = np.arange(f.size).reshape(-1, 3)
    a = np.r_[i.ravel(), np.roll(i, 1, axis=1).ravel()]
    c = np.r_[np.roll(i, 1, axis=1).ravel(), i.ravel()]
    h = f.ravel().astype(np.int64)
    keys = h[a] * len(h) + h[c]
    order = np.argsort(keys)
    np.testing.assert_array_equal(keys[order[::2]], keys[order[1::2]])
    u, w = a[order[::2]], a[order[1::2]]
    graph = csr_matrix((np.ones(len(u), bool), (u, w)), shape=(len(h),) * 2)
    fans = connected_components(graph, directed=False, return_labels=False)
    assert fans == skin.n_points
    return dict(
        euler=int(skin.n_points - skin.n_cells // 2),
        open_edges=skin.n_open_edges,
        pinched_vertices=int(fans - skin.n_points),
    )


def shells(y, cells, mat, report):
    faces = []
    side = []
    report["regions"] = {}
    for k, name in materials.items():
        group = cells[mat == k]
        mesh = pv.UnstructuredGrid({10: group}, y)
        skin = mesh.extract_surface(algorithm="dataset_surface")
        assert skin.n_open_edges == 0
        stats = terrain.quality(skin)
        if k in [1, 8, 9]:
            stats.update(topology(skin))
        assert stats["minimum"] > 0.2
        faces.append(skin["vtkOriginalPointIds"][skin.regular_faces])
        side.append(np.full(skin.n_cells, k, np.uint8))
        q = cv.quality(mesh)
        assert q.min() > 0.2
        report["regions"][name] = dict(count=len(group), skin=stats, minimum=float(q.min()))
    f = np.vstack(faces)
    codes = np.concatenate(side)
    keys = face_keys(f, len(y))
    idx = np.argsort(keys, kind="stable")
    ordered = keys[idx]
    pairs = np.flatnonzero(ordered[:-1] == ordered[1:])
    assert np.all(np.diff(pairs) > 1)
    a, c = idx[pairs], idx[pairs + 1]
    labels = codes[a] * 10 + codes[c]
    print("interfaces", len(labels))
    assert {18, 19, 68, 29, 89}.issubset(np.unique(labels))
    assert np.isin(labels, [38, 78]).any()
    report["external_faces"] = len(f) - 2 * len(a)
    return f[a], labels


def parent(code):
    if code in cv.mohos:
        return code
    a, c = sorted({6: 2, 7: 3, 8: 1, 9: 1}.get(i, i) for i in divmod(code, 10))
    return 10 * a + c if a != c else None


# %% Represent coincident contacts by multiple physical labels on one triangulation.
def write(folder, y, cells, mat, faces, labels, report):
    gmsh.initialize([], readConfigFiles=False)
    model = gmsh.model
    mesh = model.mesh
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(cv.output / "mesh.msh"))
        tags, xyz, _ = mesh.getNodes()
        dist, index = cKDTree(y).query(xyz.reshape(-1, 3))
        lookup = np.full(int(tags.max()) + 1, -1)
        lookup[tags[dist == 0]] = index[dist == 0]
        original = {}
        groups = []
        for dim, tag in model.getEntities():
            if dim == 1 or (dim == 2 and tag <= 6):
                original[dim, tag] = lookup[mesh.getElementsByType(dim, tag)[1]]
                assert original[dim, tag].min() >= 0
        assert (
            sum(len(v) // 3 for (dim, _), v in original.items() if dim == 2)
            == report["external_faces"]
        )
        for dim, tag in model.getPhysicalGroups():
            if dim == 1 or (dim == 2 and tag <= 6):
                groups.append(
                    (
                        dim,
                        tag,
                        model.getPhysicalName(dim, tag),
                        model.getEntitiesForPhysicalGroup(dim, tag),
                    )
                )
        # Check geometry against the previous model, including the fixed upper Moho.
        old = {**cv.p.interfaces, **cv.mohos}
        entities = list(map(int, np.unique(labels)))
        for tag, name in old.items():
            ids = [k for k in entities if parent(k) == tag]
            before = lookup[mesh.getElementsByType(2, tag)[1]].reshape(-1, 3)
            after = faces[np.isin(labels, ids)]
            if tag == 26:
                diff = np.setxor1d(face_keys(before, len(y)), face_keys(after, len(y)))
                report["oceanic_moho_changed_faces"] = len(diff)
            else:
                np.testing.assert_array_equal(
                    np.sort(face_keys(before, len(y))), np.sort(face_keys(after, len(y)))
                )
            groups.append((2, tag, name, ids))
        model.add("Sumatra")
        for dim, tag in original:
            model.addDiscreteEntity(dim, tag)
        for tag in entities:
            model.addDiscreteEntity(2, tag)
            if tag in contacts:
                groups.append((2, tag, contacts[tag], [tag]))
        groups.append((2, 90, "Megathrust", [k for k in entities if k in (38, 78)]))
        for dim, tag, name, ids in groups:
            model.addPhysicalGroup(dim, ids, tag, name=name)
        for k, name in materials.items():
            model.addDiscreteEntity(3, 70 + k)
            model.addPhysicalGroup(3, [70 + k], 80 + k if k in (2, 3) else 70 + k, name=name)
        for tag, name, ids in [
            (72, "OceanicLithosphere", [72, 76]),
            (73, "UpperPlate", [73, 77]),
            (75, "IncomingPlate", [72, 74, 76]),
            (80, "Slab", [78, 79]),
            (81, "SubductingPlate", [72, 74, 76, 78, 79]),
            (99999, "Elements", [70 + k for k in materials]),
        ]:
            model.addPhysicalGroup(3, ids, tag, name=name)
        mesh.addNodes(3, 71, np.arange(1, len(y) + 1), y.ravel())
        for (dim, tag), v in original.items():
            mesh.addElementsByType(tag, dim, [], v + 1)
        for tag in entities:
            mesh.addElementsByType(tag, 2, [], faces[labels == tag].ravel() + 1)
        for k in materials:
            mesh.addElementsByType(70 + k, 4, [], cells[mat == k].ravel() + 1)
        mesh.reclassifyNodes()
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(folder / "mesh.msh"))
    finally:
        gmsh.finalize()


# %% Export the volume fields and named shared surfaces for PyVista.
def export(folder, g, y, cells, mat, keep, faces, labels, slab_mat, slab_cells, fields, report):
    model = pv.UnstructuredGrid({10: cells}, y)
    q = cv.quality(model)
    model.cell_data["scaled_jacobian"] = q
    model.cell_data["MaterialID"] = mat
    report.update(
        tetrahedra=len(cells),
        minimum=float(q.min()),
        failed=int((q <= 0.2).sum()),
        gmsh=gmsh.__version__,
        material_ids=materials,
        depth_km=1000,
    )
    for name in ("Age_Ma", "HWR2_C", "HWR2_km", "DepthBelowFloor_km", "TargetThickness_km"):
        model.cell_data[name] = np.r_[
            g[name][: len(keep)][keep], np.full(len(slab_mat), np.nan, np.float32)
        ]
    fraction = np.zeros(len(slab_mat), np.float32)
    fraction[slab_mat == 8] = cv.crust.positive_fraction(
        (fields[:, 4] - fields[:, 0])[slab_cells[slab_mat == 8]]
    )
    model.cell_data["SedimentFraction"] = np.r_[g["SedimentFraction"][: len(keep)][keep], fraction]
    model.cell_data["CrystallineFraction"] = (
        np.isin(mat, [6, 7, 8]).astype(np.float32) - model["SedimentFraction"]
    )
    export_labels(folder, model, mat, y, faces, labels, report)


def export_labels(folder, model, mat, y, faces, labels, report):
    """Attach the same material, line and shared-face labels to either build."""
    for k, name in materials.items():
        model.cell_data[name] = (mat == k).astype(np.uint8)
    for name, ids in {
        "Slab": [8, 9],
        "UpperPlate": [3, 7],
        "IncomingPlate": [2, 4, 6],
        "OceanicLithosphere": [2, 6],
        "SubductingPlate": [2, 4, 6, 8, 9],
    }.items():
        model.cell_data[name] = np.isin(mat, ids).astype(np.uint8)
    curves = pv.read(b.b.output / "boundaries.vtp")
    features = json.loads((b.b.output / "quality.json").read_text())["features"]
    b.b.export_model(model, curves, features, folder / "model1.vtu")
    ids, index = np.unique(faces, return_inverse=True)
    skin = pv.PolyData.from_regular_faces(y[ids], index.reshape(-1, 3))
    skin.cell_data["PairID"] = labels
    skin.cell_data["Megathrust"] = np.isin(labels, [38, 78]).astype(np.uint8)
    skin.cell_data["scaled_jacobian"] = cv.quality(skin)
    skin.point_data["Depth_km"] = (1 - np.linalg.norm(skin.points, axis=1)) * R
    report["megathrust_faces"] = int(skin["Megathrust"].sum())
    report["interface_minimum"] = float(skin["scaled_jacobian"].min())
    report["contacts"] = {}
    for code, name in {**contacts, **cv.mohos}.items():
        if np.any(labels == code):
            skin.cell_data[name] = (labels == code).astype(np.uint8)
            report["contacts"][name] = int((labels == code).sum())
    for code, name in cv.p.interfaces.items():
        skin.cell_data[name] = np.isin(
            labels, [k for k in np.unique(labels) if parent(int(k)) == code]
        ).astype(np.uint8)
    skin.set_active_scalars("PairID")
    skin.save(folder / "interfaces.vtp")


# %% Great-circle sections through the labelled tetrahedra.
def show(folder):
    from matplotlib.figure import Figure
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    g = pv.read(folder / "model1.vtu")
    t = g.cells_dict[10]
    solid = pv.UnstructuredGrid({10: t}, g.points)
    solid.cell_data["id"] = np.asarray(g["MaterialID"][: len(t)]).copy()
    np.testing.assert_array_equal(g["scaled_jacobian"][: len(t)], cv.quality(solid))
    for k, name in materials.items():
        np.testing.assert_array_equal(g["MaterialID"] == k, g[name])
    curves = pv.read(b.b.output / "boundaries.vtp")
    trench = curves.extract_cells(curves["SundaTrench"] == 1)
    assert g["SundaTrench"].sum() == trench.n_cells
    ink = "#143249"
    colors = {
        1: "#e4eef1",
        2: "#80b6c8",
        3: "#e7b88d",
        4: "#b1a2bf",
        6: "#005971",
        7: "#bb5521",
        8: "#005971",
        9: "#80b6c8",
    }
    fig = Figure(figsize=(13, 10), layout="constrained")
    fig.suptitle(
        "Sumatra Model 1   /   Incoming plate and subducted slab",
        weight="bold",
        color=ink,
        fontsize=17,
    )
    ll = terrain.geographic(trench.points)
    for i, (label, coord, axis, strike) in enumerate(
        [("Andaman", 10, 1, 0), ("Sumatra", 0, 1, 0), ("Java", 112, 0, 1)]
    ):
        v = trench.points[np.argmin(abs(ll[:, axis] - coord))]
        v = v / np.linalg.norm(v)
        east = np.cross([0, 0, 1], v)
        east /= np.linalg.norm(east)
        u = np.cross(v, east) if strike else east
        part = solid.slice(normal=np.cross(v, u), origin=(0, 0, 0)).triangulate()
        x = part.points
        planar = np.c_[R * np.arctan2(x @ u, x @ v), R * (1 - np.linalg.norm(x, axis=1))]
        for col in range(2):
            ax = fig.add_subplot(3, 2, 2 * i + col + 1)
            vlim, depth = ((-200, 350), 170) if not col else ((-350, 1050), 1000)
            polys = planar[part.regular_faces]
            ax.add_collection(
                PolyCollection(
                    polys,
                    facecolors=[colors[k] for k in part["id"]],
                    edgecolors="face",
                    linewidth=0.24,
                    antialiased=False,
                )
            )
            ax.axvline(0, color=ink, lw=0.8, ls=":")
            ax.set(xlim=vlim, ylim=(depth, -10), ylabel="Depth (km)")
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_title(
                label + ("    /    Trench" if not col else "    /    Full depth"),
                loc="left",
                color=ink,
                weight="bold",
            )
            if i == 2:
                ax.set_xlabel("Distance from trench (km)")
    fig.legend(
        handles=[
            Patch(color=colors[k], label=label)
            for k, label in [
                (6, "Incoming and slab crust"),
                (2, "Plate and slab mantle"),
                (7, "Upper crust"),
                (3, "Upper plate mantle"),
                (1, "Mantle"),
                (4, "Continental"),
            ]
        ],
        loc="outside lower center",
        ncol=6,
    )
    fig.savefig(folder / "sections.png", dpi=150)


# %% Audit the model against the deep archived samples in the regional domain.
def assess(folder, y, faces, labels, report):
    from matplotlib.path import Path as Polygon

    top, base, rim = source()
    inside = Polygon(terrain.corners).contains_points(terrain.geographic(top))
    deep = inside & (R - np.linalg.norm(top, axis=1) > 150)
    report["deep"] = {}
    samples = []

    def record(points, code, errors):
        part = pv.PolyData(points)
        part.point_data["PairID"] = np.full(len(points), code, np.uint8)
        part.point_data["Error_km"] = np.asarray(errors, float)
        samples.append(part)

    for name, code, points in [("top", 18, top), ("base", 19, base)]:
        f = faces[labels == code]
        ids, tri = np.unique(f, return_inverse=True)
        obj = pv.PolyData.from_regular_faces(y[ids] * R, tri.reshape(-1, 3))
        local = Polygon(terrain.corners).contains_points(terrain.geographic(points))
        sample = points[deep & local]
        _, closest = obj.find_closest_cell(sample, return_closest_point=True)
        err = np.linalg.norm(sample - closest, axis=1)
        edge = np.unique(
            np.sort(np.vstack([f[:, [0, 1]], f[:, [0, 2]], f[:, [1, 2]]]), axis=1), axis=0
        )
        a, c = y[edge.T] * R
        dist = cKDTree(points[rim & inside & local]).query((a + c) * 0.5)[0]
        near = np.linalg.norm((a - c)[dist < 10], axis=1)
        record(sample / R, code, err)
        worst = sample[err.argmax()]
        ll = terrain.geographic(sample)
        # Separate truncation at the regional sides from the interior surface fit.
        boundary = terrain.perimeter.reshape(-1, 2)
        wall = cKDTree(terrain.shell.points(*boundary.T, np.zeros(len(boundary))) * R)
        distance = wall.query(sample * R / np.linalg.norm(sample, axis=1)[:, None])[0]
        report["deep"][name] = dict(
            above_10_km=int((err > 10).sum()),
            worst_lon_lat_depth=[*ll[err.argmax()].tolist(), float(R - np.linalg.norm(worst))],
            worst_distance_from_perimeter_km=float(distance[err.argmax()]),
            interior_max_beyond_100km_from_wall=float(err[distance > 100].max()),
            samples=len(err),
            distance_km_p50_p95_max=np.percentile(err, [50, 95, 100]).tolist(),
            rim_edges=len(near),
            rim_length_km_p50_p95_max=(
                np.percentile(near, [50, 95, 100]).tolist() if len(near) else None
            ),
        )
    # Measure crust thickness along the local source normal at Moho vertices.
    ids = np.unique(faces[labels == 89])
    depth, _, edge, target, _ = slab_fields(y[ids]).T
    valid = edge > 0
    report["slab_moho"] = dict(
        interior_vertices=int(valid.sum()),
        total=len(ids),
        target_km_p05_p50_p95=np.percentile(target[valid], [5, 50, 95]).tolist(),
        normal_depth_km_p05_p50_p95=np.percentile(depth[valid], [5, 50, 95]).tolist(),
        abs_error_km_p50_p95_max=np.percentile(
            abs(depth[valid] - target[valid]), [50, 95, 100]
        ).tolist(),
    )
    record(y[ids[valid]], 89, abs(depth[valid] - target[valid]))
    audit = pv.merge(samples, merge_points=False)
    audit.set_active_scalars("Error_km")
    audit.save(folder / "geometry_errors.vtp")
    report["error_fields"] = {
        "18": "Deep top sample to nearest slab top face",
        "19": "Deep base sample to nearest base or rim face",
        "89": "Moho vertex normal depth residual against extended incoming crust",
    }
    print(report["deep"], report["slab_moho"], flush=True)


def verify(folder, y, cells, mat, faces, labels):
    active = {k: v for k, v in contacts.items() if (labels == k).any()}
    return cv.verify(
        folder / "mesh.msh",
        y,
        cells,
        mat,
        faces,
        labels,
        extra_regions={k: materials[k] for k in [8, 9]},
        extra_contacts={**active, 90: "Megathrust"},
        aggregate_contacts={90: [38, 78]},
    )


def load_model():
    return b.b.load_model(output / "mesh.msh")


def interactive(folder):
    surface = pv.read(folder / "interfaces.vtp")
    curves = pv.read(b.b.output / "boundaries.vtp")
    view = pv.Plotter(off_screen=True, window_size=(1350, 980))
    view.set_background("white")
    slab = surface.extract_cells(np.isin(surface["PairID"], [18, 19, 38, 78, 39, 79]))
    view.add_mesh(
        slab,
        scalars="Depth_km",
        cmap="viridis_r",
        scalar_bar_args=dict(title="Depth (km)", color="#143249"),
    )
    view.add_mesh(curves, color="#556778", line_width=1)
    view.add_mesh(curves.extract_cells(curves["SundaTrench"] == 1), color="#cc4d13", line_width=5)
    center = slab.points.mean(0)
    eye = center / np.linalg.norm(center)
    view.camera_position = [center + eye - [0, 0, 0.68], center, (0, 0, 1)]
    view.enable_parallel_projection()
    view.camera.parallel_scale = 0.45
    view.reset_camera_clipping_range()
    view.trame.export_html(folder / "slab.html")
    view.close()


def cavity(x, t, target):
    # Sample candidate interior points around a weak cell. Expand across
    # faces whose cone fails the signed quality floor, stopping at fixed faces.
    from scipy.stats import qmc

    corners = x[t[target]]
    rows = np.flatnonzero(np.isin(t, t[target]).any(1))
    cells = t[rows]
    faces = cells[:, cv.p.local_faces]
    keys = face_keys(faces.reshape(-1, 3), len(x))
    neighbour = np.full(len(keys), -1)
    order = np.argsort(keys)
    a = np.flatnonzero(np.diff(keys[order]) == 0)
    neighbour[order[a]] = order[a + 1] // 4
    neighbour[order[a + 1]] = order[a] // 4
    neighbour = neighbour.reshape(-1, 4)
    start = int(np.searchsorted(rows, target))
    points = (qmc.Halton(3, scramble=False).random(12000) - 0.5) * np.linalg.norm(
        np.ptp(corners, axis=0)
    ) + corners.mean(0)
    active = np.zeros((len(points), len(rows)), bool)
    active[:, start] = True
    valid = np.ones(len(points), bool)
    pending = active.copy()
    from underworld3.utilities.tetrahedral_smoothing import _signed_quality

    while pending.any():
        i, j = np.where(pending)
        cones = np.empty((len(i), 4, 4, 3))
        cones[:, :, 0] = points[i, None]
        cones[:, :, 1:] = x[faces[j]]
        weak = _signed_quality(cones.reshape(-1, 4, 3)).reshape(-1, 4) < 0.201
        bad, side = np.where(weak)
        who = i[bad]
        other = neighbour[j[bad], side]
        valid[who[other < 0]] = False
        pending[:] = False
        pending[who, other] = True
        pending &= ~active
        pending[~valid] = False
        active |= pending
    print("choices", valid.sum())
    if not valid.any():
        return x, t
    best = np.argmin(np.where(valid, active.sum(1), len(rows) + 1))
    chosen = active[best]
    take = chosen[:, None] & ((neighbour < 0) | ~chosen[neighbour])
    shell = faces[take]
    new = np.c_[np.full(len(shell), len(x)), shell].astype(t.dtype)

    def volume(v):
        return np.linalg.det(v[:, 1:] - v[:, :1]).sum()

    y = np.vstack([x, points[best]])
    assert _signed_quality(y[new]).min() > 0.2
    np.testing.assert_allclose(volume(y[new]), volume(x[cells[chosen]]), rtol=1e-10, atol=1e-20)
    return y, np.vstack([np.delete(t, rows[chosen], axis=0), new])


def publish(folder, report):
    report.update(
        source=str(archive),
        coordinates="Earth radii",
        method="Gmsh 5 graded mantle fill and UW3 optimisation. Mesh-aligned slab from paired PhD samples.",
        crust="Incoming CRUST1.0 column extended from the nearest oceanic terrain sample, with a one-element minimum cover.",
        temperature="HWR-2 temperature retained on the incoming plate only.",
        megathrust="Shared faces of slab crust and upper plate, with no assigned slip law.",
    )
    (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    output.mkdir(exist_ok=True)
    for name in [
        "mesh.msh",
        "model1.vtu",
        "interfaces.vtp",
        "geometry_errors.vtp",
        "sections.png",
        "slab.html",
        "quality.json",
    ]:
        (folder / name).replace(output / name)


def assemble(folder, x, t, m, v, skin):
    g = pv.read(cv.output / "model1.vtu")
    report = dict(bend_added_cells=bend(g))
    y, cells, mat, keep = join(g, x, t, m, skin)
    faces, labels = shells(y, cells, mat, report)
    assess(folder, y, faces, labels, report)
    write(folder, y, cells, mat, faces, labels, report)
    export(folder, g, y, cells, mat, keep, faces, labels, m, t, v, report)
    return report, y, cells, mat, faces, labels


def run():
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        x, t, skin = mantle(folder)
        x, t = optimise(x, t, skin)
        v = slab_fields(x)
        m = classify(x, t, v)
        report, *data = assemble(folder, x, t, m, v, skin)
        del x, t, m, v, skin
        show(folder)
        interactive(folder)
        report.update(verify(folder, *data))
        publish(folder, report)
    print(output)


if __name__ == "__main__":
    run()

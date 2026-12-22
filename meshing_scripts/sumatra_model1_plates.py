# %% [markdown]
# # Model 1 incoming lithosphere and overriding plate
# Run from the project root with the UW3 amr-dev / Gmsh 5 launcher
# PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_plates.py
# In model1.vtu, MaterialID 0 marks line cells and IDs 1–4 mark tetrahedra.
# Positive MarginOffset_km selects IncomingBaseDepth_km. Use UpperBaseDepth_km on the other side.
# Retain the original tetrahedra. Each material interface is a set of shared faces.

# %% Input geometry and material IDs
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import h5py
import numpy as np
import pyvista as pv
from matplotlib.path import Path as Polygon
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow, breadth_first_order

try:
    import sumatra_model1_boundaries as boundaries
except ModuleNotFoundError:
    from meshing_scripts import sumatra_model1_boundaries as boundaries

terrain = boundaries.terrain
R, archive = terrain.R, terrain.archive
source = boundaries.output
output = source.parent / "model1_plates"
materials = {1: "Mantle", 2: "OceanicLithosphere", 3: "UpperPlate", 4: "IncomingContinental"}
age_file = archive / "age_data_73_143_-35_35.nc"
slab_file = archive / "sum_slab2_dep_87_135_-16_30_top90.nc"


# %% Use the archived Model 1 half-space cooling law and continental masks.
def cooling(age):
    seconds = age * 1e6 * 365 * 24 * 3600
    return np.where(age <= 100, 2.32 * np.sqrt(1e-6 * seconds) / 1000, 130.0)


def continental(ll):
    inside = np.zeros(len(ll), bool)
    for plate in ("ind", "aus"):
        mask = archive.parents[1] / "make_boundary_pts" / f"{plate}_cont_bd.csv"
        polygon = Polygon(np.loadtxt(mask, delimiter=",", skiprows=1, usecols=(1, 2)))
        sel = np.all((ll >= polygon.vertices.min(0)) & (ll <= polygon.vertices.max(0)), axis=1)
        inside[sel] |= polygon.contains_points(ll[sel])
    return inside


def ocean_age(ll):
    with h5py.File(age_file) as f:
        x, y, z = f["lon"][:], f["lat"][:], f["z"][:] / 100.0
    # Missing ages use the nearest valid grid pixel, as in the archived notebook.
    missing = ~np.isfinite(z)
    nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
    age = RegularGridInterpolator((x, y), z[tuple(nearest)].T)(ll)
    assert np.isfinite(age).all() and age.min() >= 0
    return age


# %% The upper plate tapers down to the archived shallow Slab2 surface in the forearc.
def upper_base(ll, margin, elev):
    bottom = np.loadtxt(archive / "up_plate_bot_bd.txt", delimiter=",")
    wall = set(map(tuple, terrain.perimeter.reshape(-1, 2)))
    rim = np.array([v for v in bottom if tuple(v) not in wall])
    # Extend the two end segments past the side walls for robust inside tests.
    sw, se, ne, nw = terrain.corners
    shift = (se - sw) * 0.1
    full = Polygon(
        np.vstack(
            [
                rim,
                rim[-1] + shift,
                ne + shift + (nw - sw) * 0.1,
                nw - shift + (nw - sw) * 0.1,
                rim[0] - shift,
            ]
        )
    )
    wedge = ~full.contains_points(ll)
    with h5py.File(slab_file) as f:
        x, y, z = f["x"][:], f["y"][:], f["z"][:]
    j, i = np.where(np.isfinite(z))
    xy = np.c_[x[i], y[j]]
    keep = Polygon(np.loadtxt(archive / "up_plate_bd.txt", delimiter=",")).contains_points(
        xy
    ) & ~full.contains_points(xy)
    points = np.vstack([margin, rim, xy[keep]])
    values = np.r_[np.zeros(len(margin)), np.full(len(rim), 90.0), z[j, i][keep]]
    depth = LinearNDInterpolator(points, values)(ll[wedge])
    missing = ~np.isfinite(depth)
    depth[missing] = values[cKDTree(points).query(ll[wedge][missing])[1]]
    base = 90.0 - elev
    base[wedge] = np.clip(depth, -elev[wedge], base[wedge])
    return base


def fields(pts, top, edges):
    # Measure depth from the actual meshed GEBCO surface. Slab2 depths use sea level.
    ll = terrain.geographic(pts)
    depth = R * (1 - np.linalg.norm(pts, axis=1))
    skin = np.unique(top)
    dist, near = cKDTree(ll[skin]).query(ll, k=4)
    weights = 1 / np.maximum(dist, 1e-10) ** 2
    elev = np.average(-depth[skin[near]], weights=weights, axis=1)
    margin = np.unique(edges)
    a, b = edges.T
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(pts),) * 2)
    order = breadth_first_order(
        graph, margin[ll[margin, 1].argmax()], directed=False, return_predecessors=False
    )
    assert len(order) == len(margin)
    # The margin runs north to south, ending on the east wall.
    sw, se, ne, nw = terrain.corners
    outside = (se - sw) * 0.1
    outline = np.vstack(
        [
            ll[order],
            ll[order[-1]] + outside,
            se + outside - (nw - sw) * 0.1,
            sw - outside - (nw - sw) * 0.1,
            ll[order[0]] - outside,
        ]
    )
    incoming = Polygon(outline).contains_points(ll)
    lateral = cKDTree(ll[margin]).query(ll)[0] * np.pi * R / 180
    lateral[~incoming] *= -1
    lateral[margin] = 0
    age = ocean_age(ll)
    cont = continental(ll)
    thickness = np.where(cont, 90.0, cooling(age))
    base = np.full(len(pts), np.nan)
    sel = lateral <= 0
    base[sel] = upper_base(ll[sel], ll[margin], elev[sel])
    base[~sel] = 0
    base[margin] = -elev[margin]
    return dict(
        depth=depth, elev=elev, age=age, cont=cont, lateral=lateral, thickness=thickness, base=base
    )


# %% Match the surface triangles and neighbouring cells by their shared vertex IDs.
local_faces = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


def neighbours(t, top, n):
    def code(f):
        a, b, c = np.sort(f, axis=1).astype(np.int64).T
        return (a * n + b) * n + c

    keys = np.concatenate([code(t[:, idx]) for idx in local_faces])
    order = np.argsort(keys)
    ordered = keys[order]
    j = np.flatnonzero(ordered[1:] == ordered[:-1])
    pair = (np.c_[order[j], order[j + 1]] % len(t)).astype(np.int32)
    faceid = order[j].astype(np.int32)
    it = np.searchsorted(ordered, code(top))
    assert np.array_equal(ordered[it], code(top))
    owner = order[it] % len(t)
    assert len(np.unique(owner)) == len(top)
    return pair, faceid, owner


def cut(score, pair, weight):
    # Minimise classification error plus the number of exposed tetrahedral faces.
    # Only scores within the maximum cost of the four adjacent faces can change sign.
    inside = score > 0
    free = np.flatnonzero(np.abs(score) < 4 * weight)
    n = len(free)
    if not n:
        return inside
    row = np.where(inside, n, n + 1).astype(np.int32)
    row[free] = np.arange(n)
    a, b = row[pair].T
    keep = (a < n) | (b < n)
    a, b = a[keep], b[keep]
    i = np.arange(n)
    j = np.where(inside[free], n, n + 1)
    costs = np.r_[np.full(len(a), weight), np.abs(score[free])]
    graph = csr_matrix(
        (np.rint(costs * 1000).astype(np.int32), (np.r_[a, i], np.r_[b, j])), shape=(n + 2, n + 2)
    )
    graph = graph + graph.T
    result = maximum_flow(graph, n, n + 1)
    reachable = breadth_first_order(graph - result.flow, n, return_predecessors=False)
    inside[free] = False
    inside[free[reachable[reachable < n]]] = True
    return inside


def classify(pts, t, top, pair, owner, f, weight):
    depth = f["depth"]
    width = np.ptp(depth[t], axis=1)

    def mean(v):
        return v[t].mean(axis=1)

    along = mean(f["lateral"])
    oc = np.minimum(along, mean(f["thickness"] - depth - f["elev"])) / width
    top_in = f["lateral"][top].sum(1) > 0
    oc[owner] = np.where(top_in, 10.0, -10.0)
    incoming = cut(oc, pair, weight)
    up = np.minimum(-along, mean(f["base"] - depth)) / width
    # Retain at least one connected layer at the unresolved thin end of the wedge.
    above = np.zeros(len(pts), bool)
    above[np.unique(top)] = True
    above[f["lateral"] > 0] = False
    up[above[t].any(axis=1)] = 10.0
    up[owner] = np.where(top_in, -10.0, 10.0)
    up[incoming] = -10.0
    overriding = cut(up, pair, weight)
    land = mean(f["cont"]) - 0.5
    land[~incoming] = -10.0
    continent = cut(land, pair, weight * 0.5)
    return np.select([continent, incoming, overriding], [4, 2, 3], default=1).astype(np.uint8)


def shared(t, pair, fid, mat):
    different = mat[pair[:, 0]] != mat[pair[:, 1]]
    i = fid[different]
    faces = t[(i % len(t))[:, None], local_faces[i // len(t)]]
    return faces, mat[pair[different]]


def components(mat, pair):
    a, b = pair.T
    same = mat[a] == mat[b]
    graph = csr_matrix(
        (np.ones(same.sum(), dtype=np.uint8), (a[same], b[same])), shape=(len(mat),) * 2
    )
    _, cl = connected_components(graph, directed=False)
    return cl


def connected(mat, pair):
    cl = components(mat, pair)
    old = mat.copy()
    count = np.bincount(cl)
    # India and Australia are separate continental pieces on the incoming side.
    for k, neighbour in [(1, 3), (2, 4), (3, 1), (4, 2)]:
        groups = np.unique(cl[old == k])
        retain = 2 if k == 4 else 1
        for g in groups[np.argsort(count[groups])[:-retain]]:
            mat[cl == g] = neighbour
    return mat


def split_stars(t, pair, group):
    # Test face connectivity separately at each vertex of a material boundary.
    a, b = pair.T
    where = group[a] != group[b]
    active = np.zeros(int(t.max()) + 1, bool)
    active[t[a[where]]] = True
    active[t[b[where]]] = True
    cells = np.flatnonzero(group & active[t].any(1))
    v = t[cells]
    row = np.full(len(t), -1, dtype=np.int32)
    row[cells] = np.arange(len(cells))
    keep = (row[a] >= 0) & (row[b] >= 0)
    i, j = row[a[keep]], row[b[keep]]
    # The three shared vertices give three independent links between cell corners.
    ix, u, w = np.nonzero(v[i, :, None] == v[j, None, :])
    n = 4 * len(cells)
    links = csr_matrix(
        (np.ones(len(ix), dtype=np.uint8), (4 * i[ix] + u, 4 * j[ix] + w)), shape=(n, n)
    )
    _, cc = connected_components(links, directed=False)
    lo = np.full(len(active), n)
    hi = np.zeros(len(active), int)
    np.minimum.at(lo, v.ravel(), cc)
    np.maximum.at(hi, v.ravel(), cc)
    return np.flatnonzero((lo < hi) & active)


# %% Write one Gmsh volume group per material, retaining all earlier physical names.
interfaces = {
    12: "OceanicMantleContact",
    13: "UpperPlateBase",
    14: "ContinentalMantleContact",
    23: "OceanicUpperContact",
    24: "OceanContinentContact",
    34: "ContinentalUpperContact",
}


def write_mesh(path, pts, t, mat, faces, labels, *, walls=None):
    m, mesh = gmsh.model, gmsh.model.mesh
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(source / "mesh.msh"))
        tags, coords, _ = mesh.getNodes()
        dist, index = cKDTree(pts).query(coords.reshape(-1, 3))
        if walls is None:
            assert dist.max() == 0 and len(np.unique(index)) == len(pts)
        lookup = np.full(int(tags.max()) + 1, -1)
        lookup[tags[dist == 0]] = index[dist == 0]
        exterior = {}
        groups = []
        for dim in (1, 2):
            for _, tag in m.getEntities(dim):
                if dim == 2 and walls is not None:
                    exterior[dim, tag] = walls[tag].ravel()
                else:
                    nodes = mesh.getElementsByType(dim, tag)[1]
                    exterior[dim, tag] = lookup[nodes]
                    assert np.all(exterior[dim, tag] >= 0)
            for _, tag in m.getPhysicalGroups(dim):
                groups.append(
                    (dim, tag, m.getPhysicalName(dim, tag), m.getEntitiesForPhysicalGroup(dim, tag))
                )
        m.add("Model1Plates")
        for dim, tag in exterior:
            m.addDiscreteEntity(dim, tag)
        for dim, tag, name, entities in groups:
            m.addPhysicalGroup(dim, entities, tag, name=name)
        for k, name in materials.items():
            m.addDiscreteEntity(3, 70 + k)
            m.addPhysicalGroup(3, [70 + k], 70 + k, name=name)
        m.addPhysicalGroup(3, [72, 74], 75, name="IncomingPlate")
        m.addPhysicalGroup(3, [71, 72, 73, 74], 99999, name="Elements")
        mesh.addNodes(3, 71, np.arange(1, len(pts) + 1), pts.ravel())
        for (dim, tag), nodes in exterior.items():
            mesh.addElementsByType(tag, dim, [], nodes + 1)
        for k in materials:
            mesh.addElementsByType(70 + k, 4, [], t[mat == k].ravel() + 1)
        # Orient each shared triangle from the lower to the higher material ID.
        for code, name in interfaces.items():
            sel = labels == code
            if not sel.any():
                continue
            m.addDiscreteEntity(2, code)
            m.addPhysicalGroup(2, [code], code, name=name)
            mesh.addElementsByType(code, 2, [], faces[sel].ravel() + 1)
        mesh.reclassifyNodes()
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def split_materials(pts, t, top, edges):
    f = fields(pts, top, edges)
    pair, fid, owner = neighbours(t, top, len(pts))
    print("Assigning plate volumes")
    mat = connected(classify(pts, t, top, pair, owner, f, weight=0.28), pair)
    # Remove edge-only and point-only connections while pinning the terrain.
    pin = np.zeros(len(pts), bool)
    pin[np.unique(top)] = True
    pin = pin[t].any(1)

    def regularise(k, other):
        while True:
            bad = split_stars(t, pair, mat == k if k else mat != 1)
            if not len(bad):
                return
            mask = np.zeros(len(pts), bool)
            mask[bad] = True
            change = mask[t].any(1) & ((mat == k) if k else (~pin & (mat != 1)))
            assert change.any()
            mat[change] = other

    regularise(1, 3)
    regularise(2, 4)
    regularise(4, 2)
    regularise(0, 1)

    # On the coarse mesh a vertical cut can remove most of a trench column.
    # Give the incoming side priority at depth, leaving the forearc and top fixed.
    width = np.ptp(f["depth"][t], axis=1)
    bias = np.minimum(9.0, 0.15 * np.maximum(0, f["depth"][t].mean(1) - 12))
    front = f["lateral"][t].mean(1) + bias
    base = (f["thickness"] - f["depth"] - f["elev"])[t].mean(1)
    score = np.minimum(front, base) / width
    score[mat == 3] = -10
    score[owner] = np.where(mat[owner] == 3, -10.0, 10.0)
    inc = cut(score, pair[(mat[pair] != 3).all(1)], 0.28)
    inc[mat != 1] = np.isin(mat[mat != 1], [2, 4])
    for k in (True, False):
        cl = components(np.where(mat == 3, 3, inc), pair)
        groups, counts = np.unique(cl[(inc == k) & (mat != 3)], return_counts=True)
        inc[np.isin(cl, groups[counts < counts.max()])] = not k
    mat = np.where(mat == 3, 3, np.where(inc, 2, 1)).astype(np.uint8)
    regularise(1, 2)
    inc = mat == 2
    score = f["cont"][t].mean(1) - 0.5
    score[~inc] = -10
    mat[cut(score, pair[inc[pair].all(1)], 0.14)] = 4
    regularise(0, 1)
    regularise(4, 2)
    regularise(2, 4)
    mat = connected(mat, pair)
    assert np.array_equal(mat[owner] == 3, f["lateral"][top].sum(1) < 0)
    cl = components(mat, pair)
    for k in materials:
        assert len(np.unique(cl[mat == k])) == (2 if k == 4 else 1)
    faces, pairs = shared(t, pair, fid, mat)
    flip = pairs[:, 0] > pairs[:, 1]
    faces[flip] = faces[flip, ::-1]
    labels = 10 * pairs.min(1) + pairs.max(1)
    # The exact margin, including its northern continuation, bounds the shared contact.
    contacts = faces[np.isin(labels, [23, 34])]
    contact_edges = contacts[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    keys, counts = np.unique(boundaries.edge_keys(contact_edges, len(pts)), return_counts=True)
    assert (
        counts.max() == 2
        and np.isin(boundaries.edge_keys(edges, len(pts)), keys[counts == 1]).all()
    )
    print("Material counts", np.bincount(mat))
    return f, mat, faces, labels


def inputs():
    g = pv.read(source / "volume.vtu")
    top = pv.read(source / "terrain.vtp")
    curves = pv.read(source / "boundaries.vtp")
    tree = cKDTree(g.points)

    def match(points):
        dist, idx = tree.query(points)
        assert dist.max() == 0
        return idx

    faces = match(top.points)[top.regular_faces]
    lines = match(curves.points)[curves.lines.reshape(-1, 3)[:, 1:]]
    return g, top, curves, faces, lines


def verify_uw(path, g, mat, faces, labels, top, lines, curves, report):
    # Compare coordinate-matched DMPlex strata to the original mesh after reordering.
    model = boundaries.load_model(path, names=report["curve_labels"])
    dm = model.dm
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    dist, idx = cKDTree(xyz).query(g.points)
    assert dist.max() == 0 and len(np.unique(idx)) == len(xyz)
    v0, v1 = dm.getDepthStratum(0)

    def group(name, tag, depth):
        lo, hi = dm.getDepthStratum(depth)
        ids = dm.getStratumIS(name, tag).getIndices().copy()
        return ids[(ids >= lo) & (ids < hi)]

    lookup = {k: lines[curves["FeatureID"] == k] for k in np.unique(curves["FeatureID"])}
    _, info = boundaries.network()
    verified = {}
    boundaries.verify_curves(dm, xyz, idx[top], g.points, lookup, info, verified)
    assert report["curve_labels"] == verified["curve_labels"]
    for w in terrain.shell.Walls:
        ids = group(w.name, w.value, 2)
        assert len(ids) == report["labels"][w.name] and all(dm.getSupportSize(i) == 1 for i in ids)
    cells = g.cells_dict[10]

    def vertices(i):
        closure = dm.getTransitiveClosure(i)[0]
        return closure[(closure >= v0) & (closure < v1)] - v0

    def canonical(a):
        a = np.sort(a, axis=1)
        return a[np.lexsort(a.T)]

    def check(name, tag, depth, expected):
        ids = group(name, tag, depth)
        print("Checking", name, len(ids))
        assert len(ids) == len(expected)
        if depth == 2:
            assert all(dm.getSupportSize(i) == 2 for i in ids)
        actual = np.array([vertices(i) for i in ids])
        np.testing.assert_array_equal(canonical(actual), canonical(idx[expected]))

    assert len(group("Elements", 99999, 3)) == len(cells)
    assert len(group("IncomingPlate", 75, 3)) == np.isin(mat, [2, 4]).sum()
    for k, name in materials.items():
        check(name, 70 + k, 3, cells[mat == k])
    for k, name in interfaces.items():
        check(name, k, 2, faces[labels == k])
    report["uw3_verified"] = True


# %% Inspect actual material shells and measure thickness along independent radial sections.
def assess(g, mat, f, faces, labels, top, report, *, ocean_thickness=cooling):
    t = g.cells_dict[10]
    volumes = g.compute_cell_sizes(length=False, area=False, volume=True)["Volume"] * R**3
    assert volumes.min() > 0
    report["volume"] = terrain.quality(g)
    assert report["volume"]["minimum"] > 0.2
    report["surface"] = terrain.quality(g.extract_surface(algorithm="dataset_surface"))
    assert report["surface"]["minimum"] > 0.2
    interface = pv.PolyData.from_regular_faces(g.points, faces).clean()
    interface.cell_data["InterfaceID"] = labels
    report["internal"] = terrain.quality(interface)
    assert report["internal"]["minimum"] > 0.2
    report["interfaces"] = {
        name: dict(id=k, count=int((labels == k).sum())) for k, name in interfaces.items()
    }
    report["materials"] = {}
    for k, name in materials.items():
        mask = mat == k
        surface = pv.UnstructuredGrid({10: t[mask]}, g.points).extract_surface(
            algorithm="dataset_surface"
        )
        quality = terrain.quality(surface)
        assert quality["minimum"] > 0.2 and surface.n_open_edges == 0
        assert surface.n_points - surface.n_cells // 2 == (4 if k == 4 else 2)
        report["materials"][name] = dict(
            id=k,
            gmsh=70 + k,
            count=int(mask.sum()),
            volume_km3=float(volumes[mask].sum()),
            surface=quality,
            minimum=float(g["scaled_jacobian"][mask].min()),
        )
    # Random terrain triangles avoid sampling exactly on a mesh edge or junction.
    # Measure the first material exit, including the taper at the leading edge.
    sample = top[np.random.default_rng(1).choice(len(top), 8000, replace=False)]
    starts = g.points[sample].mean(1)
    depth = R * (1 - np.linalg.norm(starts, axis=1))
    incoming = f["lateral"][sample].sum(1) > 0
    land = f["cont"][sample].sum(1) >= 2
    target = np.where(
        incoming,
        np.where(land, 90.0, ocean_thickness(f["age"][sample].mean(1))),
        np.maximum(0.0, f["base"][sample].mean(1) - depth),
    )
    actual = np.full(len(sample), np.nan)
    for mask, codes in [(incoming, [12, 14, 23, 34]), (~incoming, [13, 23, 34])]:
        base = pv.PolyData.from_regular_faces(g.points, faces[np.isin(labels, codes)]).clean()
        for i in np.flatnonzero(mask):
            hit, _ = base.ray_trace(starts[i], starts[i] * 0.96, first_point=True)
            if len(hit):
                actual[i] = R * np.linalg.norm(starts[i] - hit)
    assert np.isfinite(actual).mean() > 0.999
    report["radial_samples"] = len(actual)
    report["missed_rays"] = int(np.isnan(actual).sum())
    for k, mask in [(2, incoming & ~land), (3, ~incoming), (4, incoming & land)]:
        error = np.abs(actual[mask] - target[mask])
        stats = report["materials"][materials[k]]
        stats["samples"] = int(mask.sum())
        stats["target_range_km"] = [float(target[mask].min()), float(target[mask].max())]
        stats["absolute_thickness_error_km_p50_p95_max"] = np.nanpercentile(
            error, [50, 95, 100]
        ).tolist()
        print(materials[k], stats)
    return interface


def export(g, mat, f, interface, folder, *, traces=None, ocean_thickness=cooling):
    t = g.cells_dict[10]
    age = np.full(len(t), np.nan, dtype=np.float32)
    age[mat == 2] = f["age"][t[mat == 2]].mean(1)
    thickness = np.full(len(t), np.nan, dtype=np.float32)
    thickness[mat == 2] = ocean_thickness(age[mat == 2])
    thickness[mat == 4] = 90.0
    thickness[mat == 3] = (f["base"] + f["elev"])[t[mat == 3]].mean(1).clip(0, 90)
    fields = {"MaterialID": mat, "Age_Ma": age, "TargetThickness_km": thickness}
    for k, name in materials.items():
        fields[name] = (mat == k).astype(np.uint8)
    fields["IncomingPlate"] = np.isin(mat, [2, 4]).astype(np.uint8)
    for name, val in fields.items():
        g.cell_data[name] = val
    # Store both target horizons for comparison with the discrete tetrahedral faces.
    g.point_data["IncomingBaseDepth_km"] = (f["thickness"] - f["elev"]).astype(np.float32)
    g.point_data["UpperBaseDepth_km"] = f["base"].astype(np.float32)
    g.point_data["MarginOffset_km"] = f["lateral"].astype(np.float32)
    g.GetPointData().SetActiveScalars(None)
    g.set_active_scalars("MaterialID", preference="cell")
    g.save(folder / "volume.vtu")
    interface.set_active_scalars("InterfaceID")
    interface.save(folder / "interfaces.vtp")
    if traces is not None:
        curves, features = traces
        boundaries.export_model(g, curves, features, folder / "model1.vtu")
        return
    model = pv.read(source / "model1.vtu")
    np.testing.assert_array_equal(model.points, g.points)
    np.testing.assert_array_equal(model.cells_dict[10], t)
    n = model.n_cells - len(t)
    assert np.all(model.celltypes[: len(t)] == 10) and np.all(model.celltypes[len(t) :] == 3)
    for name, val in fields.items():
        fill = np.nan if val.dtype.kind == "f" else 0
        model.cell_data[name] = np.r_[val, np.full(n, fill, dtype=val.dtype)]
    for name, values in g.point_data.items():
        model.point_data[name] = values
    model.GetPointData().SetActiveScalars(None)
    model.set_active_scalars("MaterialID", preference="cell")
    model.save(folder / "model1.vtu")


# %% Show the actual tetrahedra in radial sections and an interactive cutaway.
def show(g, curves, folder):
    ink = "#143249"
    background = "#f6f9fc"
    colours = ["#b6c8d3", "#147b9d", "#ed9550", "#5b957d"]
    style = dict(
        scalars="MaterialID",
        cmap=colours,
        clim=(0.5, 4.5),
        n_colors=4,
        preference="cell",
        show_scalar_bar=False,
    )

    def radial(lon, lat=0):
        return terrain.shell.points(np.array([lon]), np.array([lat]), np.zeros(1))[0]

    north = np.array([0.0, 0.0, 1.0])
    view = radial(108, -30)
    centre = 0.92 * radial(104, -1)
    plot = pv.Plotter(shape="1|2", splitting_position=0.47, window_size=(3000, 1620), border=False)
    plot.subplot(0)
    plot.set_background(background)
    plot.add_text("Sumatra   /   Model 1", position=(50, 1510), font_size=28, color=ink)
    plot.add_text(
        "GEBCO terrain    •    1,000 km deep spherical mesh",
        position=(50, 1440),
        font_size=17,
        color=ink,
    )
    skin = g.extract_surface(algorithm="dataset_surface")
    plot.add_mesh(skin, **style, ambient=0.5, diffuse=0.5)
    for k in [0, 1]:
        part = curves.extract_cells(curves["SundaTrench"] == k)
        actor = plot.add_mesh(
            part, color=ink if k else "white", line_width=7 if k else 3, lighting=False
        )
        actor.position = view * (0.007 if k else 0.004)
    plot.camera_position = [centre + view, centre, north]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 3530 / R
    for k, x, y, label in [
        (1, 60, 92, "Oceanic lithosphere"),
        (2, 740, 92, "Upper plate"),
        (3, 60, 28, "Incoming continent"),
        (0, 740, 28, "Mantle"),
    ]:
        plot.add_text(
            label, position=(x, y), font_size=19, color=colours[k] if k != 0 else "#6e8697"
        )

    # Unroll each great-circle section into distance and depth in kilometres.
    for i, (name, v, along) in enumerate(
        [
            ("Sumatra   /   Equator", radial(98), radial(188)),
            ("Java   /   112° E", radial(112, -10), radial(112, 80)),
        ],
        1,
    ):
        plot.subplot(i)
        plot.set_background(background)
        normal = np.cross(v, along)
        cut = g.slice(normal=normal, origin=(0, 0, 0))

        def arc(points):
            return R * np.arctan2(points @ along, points @ v)

        a, b = curves.lines.reshape(-1, 3)[curves["SundaTrench"] == 1, 1:].T
        offset = curves.points @ normal
        idx = np.flatnonzero(offset[a] * offset[b] <= 0)
        assert len(idx) == 1
        j = idx[0]
        u = offset[a[j]] / (offset[a[j]] - offset[b[j]])
        zero = arc((1 - u) * curves.points[a[j]] + u * curves.points[b[j]])
        x = arc(cut.points) - zero
        y = (np.linalg.norm(cut.points, axis=1) - 1) * R * 3
        cut.points = np.c_[x, y, np.zeros(len(y))]
        cut = cut.clip_box((-800, 800, -600, 50, -1, 1), invert=False)
        plot.add_mesh(
            cut,
            **style,
            lighting=False,
            show_edges=True,
            edge_color="#455c69",
            line_width=0.5,
            edge_opacity=0.38,
        )
        # Compare the actual mesh interfaces to the target horizons along this section.
        trace = skin.slice(normal=normal, origin=(0, 0, 0))
        x = arc(trace.points) - zero
        near = (np.abs(x) < 800) & (np.linalg.norm(trace.points, axis=1) > 1 - 11 / R)
        for mask, key in [(x < 0, "IncomingBaseDepth_km"), (x >= 0, "UpperBaseDepth_km")]:
            ids = np.flatnonzero(mask & near)
            ids = ids[np.argsort(x[ids])]
            line = pv.lines_from_points(np.c_[x[ids], -3 * trace[key][ids], np.full(len(ids), 2.0)])
            plot.add_mesh(line, color=ink, line_width=4, lighting=False)
        plot.add_text(name, position=(100, 725), font_size=24, color=ink)
        note = "West to east" if i == 1 else "South to north"
        plot.add_text(
            note + "   •   Depth in km (3×)   •   Dark lines show target bases",
            position=(100, 667),
            font_size=15,
            color=ink,
        )
        plot.camera_position = [(0, -260, 2000), (0, -260, 0), (0, 1, 0)]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 485
        for z in [0, 50, 100, 150, 200]:
            plot.add_text(
                str(z),
                position=(54, int(405 + (260 - z * 3) * 405 / 485) - 14),
                font_size=13,
                color=ink,
            )
        for x in [-750, -500, -250, 0, 250, 500, 750]:
            plot.add_text(
                str(x) if x else "Trench",
                position=(int(795 + x * 405 / 485) - 28, 68),
                font_size=13,
                color=ink,
            )
        plot.add_text("Distance from the trench (km)", position=(560, 10), font_size=14, color=ink)
    plot.show(screenshot=folder / "view.png")
    plot = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    plot.set_background(background)
    half = g.clip(normal=north, origin=(0, 0, 0), invert=False, crinkle=False)
    plot.add_mesh(half.extract_surface(algorithm="dataset_surface"), **style)
    plot.add_mesh(
        curves.clip(normal=north, origin=(0, 0, 0), invert=False), color=ink, line_width=4
    )
    focus = 0.93 * radial(102, 9)
    plot.camera_position = [focus + radial(103, -42), focus, north]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 2050 / R
    plot.reset_camera_clipping_range()
    plot.trame.export_html(folder / "view.html")
    plot.close()


# %% Verify the mixed VTU independently, then publish alongside the input mesh.
def verify_export(folder, report):
    assert report["uw3_verified"]
    model = pv.read(folder / "model1.vtu")
    g = pv.read(folder / "volume.vtu")
    np.testing.assert_array_equal(model.points, g.points)
    np.testing.assert_array_equal(model.cells_dict[10], g.cells_dict[10])
    np.testing.assert_array_equal(model["MaterialID"][: g.n_cells], g["MaterialID"])
    assert np.all(g["scaled_jacobian"] > 0.2)
    assert model.active_scalars_name == "MaterialID"
    for k, name in materials.items():
        assert int((model["MaterialID"] == k).sum()) == report["materials"][name]["count"]
    lines = model.celltypes == 3
    curves = pv.read(source / "boundaries.vtp")
    np.testing.assert_array_equal(
        model.points[model.cells_dict[3]], curves.points[curves.lines.reshape(-1, 3)[:, 1:]]
    )
    for name in curves.cell_data.keys():
        np.testing.assert_array_equal(model[name][lines], curves[name])
    names = model.GetCellData().GetAbstractArray("FeatureName")
    ids = model["FeatureID"]
    assert all(report["features"][names.GetValue(i)]["id"] == ids[i] for i in np.flatnonzero(lines))


def publish(folder, report):
    verify_export(folder, report)
    report["parent_mesh"] = str(source / "mesh.msh")
    report["age_grid"] = str(age_file)
    report["forearc_grid"] = str(slab_file)
    report["upper_plate_reference_km"] = 90
    report["geometry"] = "Fixed GEBCO tetrahedra, face-based regions. No subducted slab volume."
    report["front_assignment"] = (
        "Incoming preference below 12 km, increasing by 0.15 km/km up to 9 km. Top faces and upper plate fixed."
    )
    report["radial_test"] = (
        "First exit from incoming or upper plate from randomly sampled terrain triangle centres."
    )
    report["contact_margin_edges"] = report["curve_labels"]["Model1Margin"]
    report["material_id_0"] = "Boundary line"
    report["incoming_plate_tag"] = 75
    for key in (
        "before_smoothing",
        "wall_nodes_slid_radially",
        "wall_max_slide_km",
        "interior_nodes_moved",
    ):
        report.pop(key, None)
    (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    output.mkdir(exist_ok=True)
    for name in (
        "mesh.msh",
        "model1.vtu",
        "volume.vtu",
        "interfaces.vtp",
        "quality.json",
        "view.png",
        "view.html",
    ):
        (folder / name).replace(output / name)


def load_model():
    return boundaries.load_model(output / "mesh.msh")


def run():
    g, _, curves, top, lines = inputs()
    t = g.cells_dict[10].astype(np.int32)
    f, mat, faces, labels = split_materials(g.points, t, top, lines[curves["Model1Margin"] == 1])
    report = json.loads((source / "quality.json").read_text())
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        path = folder / "mesh.msh"
        write_mesh(path, g.points, t, mat, faces, labels)
        verify_uw(path, g, mat, faces, labels, top, lines, curves, report)
        interface = assess(g, mat, f, faces, labels, top, report)
        export(g, mat, f, interface, folder)
        show(g, curves, folder)
        publish(folder, report)
    return g, curves


if __name__ == "__main__":
    volume, boundary_lines = run()

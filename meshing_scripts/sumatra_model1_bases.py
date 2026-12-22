# %% [markdown]
# # Sumatra Model 1 with conforming lithospheric bases
# Uses the Model 1 boundary and plate outputs. Only the original terrain,
# boundary lines and target depths are reused. The volume mesh is regenerated.
# PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_bases.py
# In interfaces.vtp, threshold IncomingBase or UpperPlateBase to 1 to isolate each base.

# %% Keep the original terrain, plate margins and archived thickness targets.
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

try:
    import sumatra_model1_plates as plates
except ModuleNotFoundError:
    from meshing_scripts import sumatra_model1_plates as plates

b = plates.boundaries
terrain = plates.terrain
R = terrain.R
km = R * np.pi / 180
box = terrain.corners * km
output = plates.output.parent / "model1_bases"
m, mesh, geo, opt = gmsh.model, gmsh.model.mesh, gmsh.model.geo, gmsh.option.setNumber


def xyz(p):
    return terrain.shell.points(*(p[:, :2] / km).T, p[:, 2])


def original():
    top = pv.read(b.output / "terrain.vtp")
    curves = pv.read(b.output / "boundaries.vtp")
    vol = pv.read(plates.output / "volume.vtu")
    d, idx = cKDTree(vol.points).query(top.points)
    assert not np.any(d)
    d, v = cKDTree(top.points).query(curves.points)
    assert not np.any(d)
    lines = v[curves.lines.reshape(-1, 3)[:, 1:]]
    a, c = lines[curves["Model1Margin"] == 1].T
    graph = csr_matrix((np.ones(len(a)), (a, c)), shape=(top.n_points,) * 2)
    ll = terrain.geographic(top.points) * km
    nodes = np.unique(np.r_[a, c])
    margin = breadth_first_order(
        graph, nodes[ll[nodes, 1].argmax()], directed=False, return_predecessors=False
    )
    assert len(margin) == len(nodes) and len(a) == len(nodes) - 1
    points = np.c_[ll, -top["Elevation_m"] / 1000]
    offset = vol["MarginOffset_km"][idx]
    on_incoming = offset[top.regular_faces].sum(1) > 0
    return (
        points,
        top,
        curves,
        lines,
        margin,
        on_incoming,
        offset,
        vol["IncomingBaseDepth_km"][idx],
        vol["UpperBaseDepth_km"][idx],
    )


# %% Reconstruct each horizon from its own side of the trench.
def horizons(x, offset, incoming, upper):
    step = 3.0
    origin = x[:, :2].min(0) - step * 2
    ij = np.rint((x[:, :2] - origin) / step).astype(int)
    shape = tuple(ij.max(0) + 3)

    def smooth(values, sel, sigma):
        i, j = ij[sel].T
        n = np.zeros(shape)
        z = np.zeros(shape)
        np.add.at(n, (i, j), 1)
        np.add.at(z, (i, j), values[sel])
        z /= np.maximum(n, 1)
        # Uniform geographic bins prevent the densely sampled trench dominating the fit.
        empty = n == 0
        from scipy.ndimage import distance_transform_edt

        nearest = distance_transform_edt(empty, return_distances=False, return_indices=True)
        field = gaussian_filter(z[tuple(nearest)], sigma / step)
        return lambda ll: map_coordinates(field, ((ll - origin) / step).T, order=1, mode="nearest")

    oc = smooth(incoming, offset >= 0, 18.0)
    up = smooth(upper, offset < 0, 9.0)

    def forearc(ll):
        # A finite leading edge avoids a zero-angle wedge at the trench.
        return np.maximum(12.0, up(ll))

    return oc, forearc


def grade(dist, start, end, cap):
    # Integrate an edge-size ramp from both ends of each curve.
    u = np.linspace(0, dist, 1001)
    h = np.minimum.reduce((start + 0.22 * u, end + 0.22 * (dist - u), np.full_like(u, cap)))
    total = np.r_[0, np.cumsum(np.diff(u) * 2 / (h[1:] + h[:-1]))]
    return np.interp(np.linspace(0, total[-1], max(1, round(total[-1])) + 1), total, u) / dist


# %% Triangulate polygons with Gmsh, keeping the same nodes along every shared seam.
def triangulate(uv, cap, rate):
    gmsh.clear()
    m.add("chart")
    pts = [geo.addPoint(*p, 0.0) for p in uv]
    edges = [geo.addLine(i, j) for i, j in zip(pts, pts[1:] + pts[:1])]
    face = geo.addPlaneSurface([geo.addCurveLoop(edges)])
    geo.synchronize()
    for tag in edges:
        mesh.setTransfiniteCurve(tag, 2)
    sizes = np.linalg.norm(uv - np.roll(uv, 1, axis=0), axis=1)
    sizes = np.minimum(sizes, np.roll(sizes, -1))
    sizes = np.maximum(1.0, np.round(sizes))
    fields = []
    for h in np.unique(sizes[sizes < cap]):
        field = mesh.field
        d = field.add("Distance")
        field.setNumbers(d, "PointsList", np.asarray(pts)[sizes == h])
        th = field.add("Threshold")
        for key, val in dict(
            InField=d, SizeMin=h, SizeMax=cap, DistMin=h / 2, DistMax=h / 2 + (cap - h) / rate
        ).items():
            field.setNumber(th, key, val)
        fields.append(th)
    if fields:
        tag = mesh.field.add("Min")
        mesh.field.setNumbers(tag, "FieldsList", fields)
        mesh.field.setAsBackgroundMesh(tag)
    opt("Mesh.MeshSizeExtendFromBoundary", 0)
    opt("Mesh.MeshSizeFromPoints", 0)
    opt("Mesh.MeshSizeMax", cap)
    opt("Mesh.Algorithm", 6)
    mesh.generate(2)
    ids, p, _ = mesh.getNodes()
    inv = np.empty(int(ids.max()) + 1, int)
    inv[ids] = np.arange(len(ids))
    coords = p.reshape(-1, 3)[:, :2]
    d, ix = cKDTree(coords).query(uv)
    assert not d.any() and len(np.unique(ix)) == len(uv)
    return coords, ix, inv[mesh.getElementsByType(2, face)[1].reshape(-1, 3)]


class Shell:
    def __init__(self, x):
        self.x = x
        self.surfaces = {}

    def add(self, pts):
        n = len(self.x)
        self.x = np.vstack([self.x, pts])
        return np.arange(n, len(self.x))

    def edge(self, a, c, h0, h1, cap):
        p, q = self.x[[a, c]]
        s = grade(np.linalg.norm(q - p), h0, h1, cap)[1:-1, None]
        return np.r_[a, self.add(p + s * (q - p)), c]

    def patch(self, name, ring, project, lift, cap, rate=0.24):
        nodes = np.concatenate([r[:-1] for r in ring])
        assert all(i[-1] == j[0] for i, j in zip(ring, ring[1:] + ring[:1]))
        uv, border, faces = triangulate(project(self.x[nodes]), cap, rate)
        ids = np.full(len(uv), -1)
        ids[border] = nodes
        free = ids < 0
        ids[free] = self.add(lift(uv[free]))
        self.surfaces[name] = ids[faces]
        print(name, len(faces), flush=True)

    def base(self, name, ring, depth, cap):
        self.patch(name, ring, lambda x: x[:, :2], lambda u: np.c_[u, depth(u)], cap, 0.16)


def perimeter(x, top, margin):
    e = top[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    ids, count = np.unique(b.edge_keys(e, len(x)), return_counts=True)
    border = np.unique(np.divmod(ids[count == 1], len(x)))
    d, corners = cKDTree(x[:, :2]).query(box)
    assert d.max() < 1e-6
    # Walk anticlockwise from the SW corner. The trench ends on the west and east walls.
    s, e, n, w = corners
    cut = [s, e, margin[-1], n, w, margin[0]]
    sides = []
    for a, c in zip(cut, cut[1:] + cut[:1]):
        start, end = x[[a, c], :2]
        direction = end - start
        u = (x[border, :2] - start) @ direction / (direction @ direction)
        sel = (
            (u >= -1e-7)
            & (u <= 1 + 1e-7)
            & (np.linalg.norm(x[border, :2] - (start + u[:, None] * direction), axis=1) < 1e-6)
        )
        sides.append(border[sel][np.argsort(u[sel])])
    assert sum(len(s) - 1 for s in sides) == len(border)
    return sides


def curtain(sh, name, r0, r1, left, right, u0, u1):
    # Interpolate between two arclength-parameterised edges of the plate contact.
    def curve(r, u, s):
        return np.column_stack([np.interp(s, u, z) for z in sh.x[r].T])

    def lift(uv):
        a = curve(r0, u0, uv[:, 0])
        c = curve(r1, u1, uv[:, 0])
        return a + (c - a) * ((uv[:, 1] - a[:, 2]) / (c[:, 2] - a[:, 2]))[:, None]

    arc = np.r_[u0[:-1], np.full(len(right) - 1, u0[-1]), u1[:0:-1], np.zeros(len(left) - 1)]
    sh.patch(name, [r0, right, r1[::-1], left[::-1]], lambda x: np.c_[arc, x[:, 2]], lift, 22.0)


def build(*, ocean_thickness=None):
    x, top, _, _, margin, inc, off, oc0, up0 = original()
    if ocean_thickness is not None:
        ll = terrain.geographic(top.points)
        ocean = (off >= 0) & ~plates.continental(ll)
        oc0 = oc0.astype(float)
        oc0[ocean] = x[ocean, 2] + ocean_thickness(plates.ocean_age(ll[ocean]))
    oc, up = horizons(x, off, oc0, up0)
    sh = Shell(x)
    sh.surfaces["incoming"] = top.regular_faces[inc]
    sh.surfaces["overriding"] = top.regular_faces[~inc]
    sides = perimeter(x, top.regular_faces, margin)
    path = x[margin, :2]
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

    def trace(stride, sigma, dep):
        ll = gaussian_filter1d(path, sigma / 2.3, axis=0, mode="nearest")
        ll[[0, -1]] = path[[0, -1]]
        idx = np.rint(np.linspace(0, len(path) - 1, round((len(path) - 1) / stride) + 1)).astype(
            int
        )
        ll = ll[idx]
        return sh.add(np.c_[ll, dep(ll)]), u[idx]

    toe, u1 = trace(2, 4, up)
    root, u2 = trace(6, 12, oc)
    lower = sh.add(np.c_[box, np.full(4, terrain.depth)])
    # Perimeter order is SW, SE, east trench, NE, NW, west trench.
    bottom = [sh.edge(lower[i], lower[(i + 1) % 4], 115, 115, 115) for i in range(4)]
    corners = [sides[i][0] for i in (0, 1, 3, 4)]
    basement = sh.add(np.c_[box, np.r_[oc(box[:2]), up(box[2:])]])
    risers = []
    deep = []
    for i, k in enumerate(corners):
        h = np.linalg.norm(x[k, :2] - x[sides[(0, 1, 3, 4)[i]][1], :2])
        risers.append(sh.edge(k, basement[i], h, 22, 22))
        deep.append(sh.edge(basement[i], lower[i], 22, 115, 115))
    short = [sh.edge(margin[k], toe[k], 2.3, 4.6, 4.6) for k in (0, -1)]
    long = [sh.edge(toe[k], root[k], 4.6, 14, 14) for k in (0, -1)]

    def level(a, c, ha, hc, dep):
        edge = sh.edge(a, c, ha, hc, 22)
        sh.x[edge, 2] = dep(sh.x[edge, :2])
        return edge

    sw, se, ne, nw = basement
    edges = [
        level(sw, se, 22, 22, oc),
        level(se, root[-1], 22, 14, oc),
        level(toe[-1], ne, 4.6, 22, up),
        level(ne, nw, 22, 22, up),
        level(nw, toe[0], 22, 4.6, up),
        level(root[0], sw, 14, 22, oc),
    ]
    sh.base("oceanbase", [edges[0], edges[1], root[::-1], edges[5]], oc, 22)
    sh.base("upperbase", [toe, edges[2], edges[3], edges[4]], up, 22)
    sh.base("floor", bottom, lambda a: np.full(len(a), terrain.depth), 115)
    curtain(sh, "join", margin, toe, *short, u, u1)
    curtain(sh, "front", toe, root, *long, u1, u2)

    def wall(name, i, ring, cap):
        start = box[i]
        delta = box[(i + 1) % 4] - start
        unit = delta / np.linalg.norm(delta)
        sh.patch(
            name,
            ring,
            lambda x: np.c_[(x[:, :2] - start) @ unit, x[:, 2]],
            lambda p: np.c_[start + p[:, :1] * unit, p[:, 1]],
            cap,
        )

    down = [risers[0], risers[1], short[1], risers[2], risers[3], short[0]]
    at_end = down[1:] + down[:1]
    at_end[1] = np.r_[short[1][:-1], long[1]]
    down[5] = np.r_[short[0][:-1], long[0]]
    for i, k in enumerate([0, 1, 1, 2, 3, 3]):
        wall("cap" + str(i), k, [sides[i], at_end[i], edges[i][::-1], down[i][::-1]], 22)
    for i, paths in enumerate(
        [[edges[0]], [edges[1], long[1][::-1], edges[2]], [edges[3]], [edges[4], long[0], edges[5]]]
    ):
        wall("deep" + str(i), i, paths + [deep[(i + 1) % 4], bottom[i][::-1], deep[i][::-1]], 115)
    points = xyz(sh.x)
    points[: len(x)] = top.points
    return points, sh.surfaces


# %% Fill the three closed regions with a common triangulation on each contact.
regions = {
    1: "oceanbase upperbase front floor deep0 deep1 deep2 deep3",
    2: "incoming oceanbase front join cap0 cap1 cap5",
    3: "overriding upperbase join cap2 cap3 cap4",
}


def boundary(x, surfaces, k):
    ids, local = np.unique(
        np.vstack([surfaces[s] for s in regions[k].split()]), return_inverse=True
    )
    skin = pv.PolyData.from_regular_faces(x[ids], local.reshape(-1, 3))
    assert skin.n_open_edges == 0 and skin.n_points - skin.n_cells // 2 == 2
    skin = skin.compute_normals(
        auto_orient_normals=True, consistent_normals=True, split_vertices=False
    )
    assert np.array_equal(skin.points, x[ids])
    return ids, skin.regular_faces.copy()


def fill(x, surfaces, k, path):
    ids, faces = boundary(x, surfaces, k)
    fill_closed(x[ids], faces, k, path)


def fill_closed(points, faces, k, path, refinement=None):
    """Fill an oriented triangular shell, optionally grading toward interior samples."""
    print("Filling", k, len(points), len(faces))
    gmsh.initialize([], readConfigFiles=False)
    try:
        opt("General.NumThreads", 1)
        opt("General.Verbosity", 2)
        m.add("Solid")
        m.addDiscreteEntity(2, 1)
        mesh.addNodes(2, 1, np.arange(1, len(points) + 1), points.ravel())
        mesh.addElementsByType(1, 2, [], faces.ravel() + 1)
        geo.addVolume([geo.addSurfaceLoop([1])], tag=1)
        geo.synchronize()
        m.addPhysicalGroup(2, [1], 1, name="Skin")
        m.addPhysicalGroup(3, [1], k + 70, name="Solid")
        # Grade away from the local triangle sizes using UW3's distance field.
        a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
        length = np.linalg.norm(points[a] - points[b], axis=1) * R
        h = np.bincount(a, weights=length) / np.bincount(a)
        bins = np.array([2.4, 3.5, 5, 7, 10, 14, 19, 25, 36, 52, 80])
        h = bins[np.abs(h[:, None] - bins).argmin(1)]
        take = []
        for size in np.unique(h):
            group = np.where(h == size)[0]
            _, j = np.unique(np.rint(points[group] * R / (size * 2)), axis=0, return_index=True)
            take.extend(group[j])
        geo.setMaxTag(0, 10000)
        centres, sizes = points[take], h[take]
        if refinement is not None:
            centres = np.vstack((centres, refinement[0]))
            sizes = np.r_[sizes, refinement[1]]
        terrain.shell._set_size_field(geo, centres, sizes / R, 120 / R, 0.32)
        opt("Mesh.Algorithm3D", 1)
        opt("Mesh.Optimize", 0)
        opt("Mesh.OptimizeNetgen", 0)
        opt("Mesh.MshFileVersion", 4.1)
        opt("Mesh.Binary", 1)
        mesh.generate(3)
        opt("Mesh.OptimizeThreshold", 0.65)
        mesh.optimize("")
        mesh.optimize("Netgen")
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def read(path):
    gmsh.initialize([], readConfigFiles=False)
    try:
        opt("General.Terminal", 0)
        gmsh.open(str(path))
        tags, points, _ = mesh.getNodes()
        inv = np.full(int(tags.max()) + 1, -1, dtype=np.int32)
        inv[tags] = np.arange(len(tags))
        t = inv[mesh.getElementsByType(4)[1].reshape(-1, 4)]
        assert t.min() == 0 and len(np.unique(t)) == len(tags)
        return points.reshape(-1, 3), t
    finally:
        gmsh.finalize()


# %% Weld the common interfaces by their original node IDs.
def assemble(folder, x, sh):
    cells = []
    for k in regions:
        ids = np.unique(np.vstack([sh[name] for name in regions[k].split()]))
        p, t = read(folder / f"{k}.msh")
        dist, index = cKDTree(p).query(x[ids])
        assert not dist.any() and len(np.unique(index)) == len(index)
        lookup = np.full(len(p), -1, dtype=np.int32)
        lookup[index] = ids
        inside = lookup < 0
        lookup[inside] = len(x) + np.arange(inside.sum())
        x = np.vstack((x, p[inside]))
        cells.append(lookup[t])
    return x, cells


def improve(x, t, threshold=0.201):
    # Build only the affected vertex stars. Lock their outer faces in DMPlex
    # so UW3 can insert interior points without retriangulating a shared surface.
    from petsc4py import PETSc
    from underworld3.utilities.tetrahedral_quality import _Patch
    from underworld3.utilities.tetrahedral_smoothing import _signed_quality

    q = terrain.shell.quality(pv.UnstructuredGrid({10: t}, x))
    bad = q < threshold
    if not bad.any():
        return x, t
    active = np.zeros(len(x), bool)
    active[t[bad]] = True
    sel = active[t].any(1)
    ids, c = np.unique(t[sel], return_inverse=True)
    c = c.reshape(-1, 4)
    targets = np.flatnonzero(bad[sel])
    print("patch", len(c), len(targets))
    dm = PETSc.DMPlex().createFromCellList(
        3, c[:, [1, 0, 2, 3]].astype(PETSc.IntType), x[ids], interpolate=True, comm=PETSc.COMM_SELF
    )
    try:
        dm.markBoundaryFaces("Skin")
        dm.labelComplete(dm.getLabel("Skin"))
        patch = _Patch(dm, x[ids], c, targets, threshold, face_insertion=True)
    finally:
        dm.destroy()
    new = np.asarray([cell for i, cell in patch.cells.items() if i >= len(c)], int).reshape(-1, 4)
    inv = _signed_quality(patch.x[new]) < 0
    # Match the positive Gmsh orientation for the newly created cells.
    new[inv] = new[inv][:, [2, 3, 1, 0]]
    newids = np.r_[ids, np.arange(len(x), len(x) + patch.next_vertex - len(ids))]
    keep = np.ones(len(t), bool)
    keep[np.flatnonzero(sel)[patch.removed]] = False
    print("replaced", len(patch.removed), "created", len(new), "left", bad[keep].sum())
    return np.vstack((x, patch.x[len(ids) : patch.next_vertex])), np.vstack(
        (t[keep], newids[new])
    ).astype(t.dtype)


def continents(x, t):
    # The PhD masks subdivide only the incoming solid. Its base is fixed.
    ids, local = np.unique(t, return_inverse=True)
    score = plates.continental(terrain.geographic(x[ids]))[local.reshape(t.shape)].mean(1) - 0.5
    pair, _, _ = plates.neighbours(t, np.empty((0, 3), int), len(x))
    mat = np.where(plates.cut(score, pair, 0.14), 4, 2).astype(np.uint8)
    for _ in range(6):
        mat = plates.connected(mat, pair)
        for k in (4, 2):
            bad = plates.split_stars(t, pair, mat == k)
            if len(bad):
                mat[(mat == k) & np.isin(t, bad).any(1)] = 6 - k
                break
        else:
            cl = plates.components(mat, pair)
            assert len(np.unique(cl[mat == 2])) == 1 and len(np.unique(cl[mat == 4])) == 2
            return mat
    raise ValueError("Non-manifold ocean–continent contact")


def contacts(x, t, mat, sh, walls):
    exterior = np.vstack(list(walls.values()))
    pair, fid, _ = plates.neighbours(t, np.empty((0, 3), int), len(x))
    assert len(exterior) + 2 * len(pair) == 4 * len(t)
    faces, pairs = plates.shared(t, pair, fid, mat)
    flip = pairs[:, 0] > pairs[:, 1]
    faces[flip] = faces[flip, ::-1]
    labels = 10 * pairs.min(1) + pairs.max(1)

    def keys(f):
        a, c, d = np.sort(f, axis=1).astype(np.int64).T
        return np.sort((a * len(x) + c) * len(x) + d)

    for codes, names in [
        ([12, 14], ["oceanbase", "front"]),
        ([13], ["upperbase"]),
        ([23, 34], ["join"]),
    ]:
        np.testing.assert_array_equal(
            keys(faces[np.isin(labels, codes)]), keys(np.vstack([sh[name] for name in names]))
        )
    skin = pv.UnstructuredGrid({10: t}, x).extract_surface(algorithm="dataset_surface")
    np.testing.assert_array_equal(
        keys(skin["vtkOriginalPointIds"][skin.regular_faces]), keys(exterior)
    )
    return faces, labels


def exterior(sh):
    return {
        1: np.vstack([sh["incoming"], sh["overriding"]]),
        2: sh["floor"][:, ::-1],
        3: np.vstack([sh["cap0"], sh["deep0"]])[:, ::-1],
        4: np.vstack([sh["cap3"], sh["deep2"]])[:, ::-1],
        5: np.vstack([sh["cap1"], sh["cap2"], sh["deep1"]])[:, ::-1],
        6: np.vstack([sh["cap4"], sh["cap5"], sh["deep3"]])[:, ::-1],
    }


def optimise(x, t, walls, report):
    from underworld3.utilities.tetrahedral_smoothing import _smooth

    q = terrain.shell.quality(pv.UnstructuredGrid({10: t}, x))
    report["before_smoothing"] = dict(
        count=len(q), minimum=float(q.min()), failed=int((q <= 0.2).sum())
    )
    fixed = np.zeros(len(x), bool)
    fixed[np.vstack(list(walls.values()))] = True
    print(report["before_smoothing"], "fixed", np.bincount(fixed[t[q <= 0.2]].sum(1)), flush=True)
    # Optimise both sides of each interface together. UW3 uses DMPlex orientation.
    y = _smooth(x, t[:, [1, 0, 2, 3]], q.copy(), fixed, 0.201)
    np.testing.assert_array_equal(y[fixed], x[fixed])
    move = np.linalg.norm(y - x, axis=1) * R
    report["interior_nodes_moved"] = int((move > 0).sum())
    report["max_motion_km"] = float(move.max())
    print("motion", report["interior_nodes_moved"], move.max(), flush=True)
    after = terrain.shell.quality(pv.UnstructuredGrid({10: t}, y))
    print("final quality", after.min(), sum(after <= 0.2), flush=True)
    assert after.min() > 0.2
    return y


def metadata(walls, t):
    report = json.loads((b.output / "quality.json").read_text())
    for key in (
        "wall_nodes_slid_radially",
        "wall_max_slide_km",
        "max_perimeter_error_km",
        "surface",
        "volume",
    ):
        report.pop(key, None)
    report["labels"] = {
        w.name: len(walls[i]) for w, i in zip(terrain.shell.Walls, (2, 1, 3, 4, 6, 5))
    }
    report["labels"]["Elements"] = len(t)
    report["gmsh"] = gmsh.__version__
    return report


# %% Measure the constructed interfaces separately from the vertical plate front.
def describe(x, y, sh, interface, report):
    report["horizons"] = {}
    # The contact labels refer to material pairs. Separate flags allow extracting
    # just the two bases without including the near-vertical face at the trench.
    d, idx = cKDTree(y).query(interface.points)
    assert not d.any()

    def keys(f):
        a, c, d = np.sort(f, axis=1).astype(np.int64).T
        return (a * len(y) + c) * len(y) + d

    all_faces = keys(idx[interface.regular_faces])
    for name, chart in [
        ("IncomingBase", "oceanbase"),
        ("UpperPlateBase", "upperbase"),
        ("IncomingFront", "front"),
        ("PlateContact", "join"),
    ]:
        faces = sh[chart]
        sel = np.isin(all_faces, keys(faces))
        assert sel.sum() == len(faces)
        interface.cell_data[name] = sel.astype(np.uint8)
        ids = np.unique(faces)
        stats = terrain.quality(pv.PolyData.from_regular_faces(y, faces))
        stats["max_optimisation_motion_km"] = float(
            R * np.linalg.norm(y[ids] - x[ids], axis=1).max()
        )
        stats["depth_km_min_max"] = np.percentile(
            R * (1 - np.linalg.norm(y[ids], axis=1)), [0, 100]
        ).tolist()
        report["horizons"][name] = stats
    interface.point_data["Depth_km"] = R * (1 - np.linalg.norm(interface.points, axis=1))
    interface.GetPointData().SetActiveScalars(None)
    interface.set_active_scalars("InterfaceID", preference="cell")
    previous = json.loads((plates.output / "quality.json").read_text())
    field = "absolute_thickness_error_km_p50_p95_max"
    report["previous_" + field] = {
        name: stats[field] for name, stats in previous["materials"].items() if field in stats
    }
    report.update(
        parent_mesh=str(b.output / "mesh.msh"),
        targets=str(plates.output / "volume.vtu"),
        age_grid=str(plates.age_file),
        forearc_grid=str(plates.slab_file),
        geometry="Two conforming basal horizons joined by a steep front. No subducted slab volume.",
        smoothing_sigma_nominal_km=dict(incoming=18, upper=9),
        shallowest_fitted_upper_base_below_sea_level_km=12,
        upper_plate_reference_km=90,
        material_id_0="Boundary line",
        incoming_plate_tag=75,
        radial_test="First exit from each plate, including the leading edge, from the same terrain triangles as the stepped model.",
        contact_margin_edges=report["curve_labels"]["Model1Margin"],
    )
    base_seam = np.intersect1d(sh["upperbase"], sh["join"])
    depths = R * (1 - np.linalg.norm(y[base_seam], axis=1))
    report["upper_edge_depth_km_p0_p50_p100"] = np.percentile(depths, [0, 50, 100]).tolist()


def compare(interface, curves, folder):
    """Slice the actual shared triangles so the original stair steps remain visible."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    old = pv.read(plates.output / "interfaces.vtp")
    a, c = curves.lines.reshape(-1, 3)[curves["SundaTrench"] == 1, 1:].T
    v, w = curves.points[a], curves.points[c]
    (i,) = np.flatnonzero(v[:, 2] * w[:, 2] <= 0)
    crossing = v[i] + (w[i] - v[i]) * v[i, 2] / (v[i, 2] - w[i, 2])
    zero = np.arctan2(crossing[1], crossing[0])
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    for surface, style in [
        (old, [([12, 13, 14], "#98a6af", "Previous mesh", 1.25)]),
        (
            interface,
            [([12, 14], "#006983", "Incoming plate", 2.0), ([13], "#ce6519", "Upper plate", 2.0)],
        ),
    ]:
        section = surface.slice(normal=(0, 0, 1), origin=(0, 0, 0))
        x, y, _ = section.points.T
        xy = np.c_[R * (np.arctan2(y, x) - zero), R * (1 - np.linalg.norm(section.points, axis=1))]
        for codes, color, label, width in style:
            segments = section.lines.reshape(-1, 3)[np.isin(section["InterfaceID"], codes), 1:]
            ax.add_collection(
                LineCollection(xy[segments], colors=color, label=label, linewidth=width)
            )
    ax.set(
        xlim=(-750, 750),
        ylim=(160, 0),
        ylabel="Depth below sea level (km)",
        xlabel="Distance from the Sunda trench (km)",
    )
    ax.set_xticks(np.arange(-750, 751, 250))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e9ed")
    ax.set_axisbelow(True)
    ax.set_title(
        "Sumatra  /  Equatorial section", loc="left", pad=16, weight="bold", color="#143249"
    )
    ax.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
    fig.savefig(folder / "comparison.png", dpi=175)
    plt.close(fig)


def publish(folder, report):
    plates.verify_export(folder, report)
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
        "comparison.png",
    ):
        (folder / name).replace(output / name)


def load_model():
    return b.load_model(output / "mesh.msh")


def check_exits(g, top, interface, report, *, ocean_thickness=plates.cooling):
    # The near-vertical front and the incoming base have the same material pair.
    # Distinguish paths leaving through that front from basal thickness samples.
    sample = top[np.random.default_rng(1).choice(len(top), 8000, replace=False)]
    sample = sample[g["MarginOffset_km"][sample].sum(1) > 0]
    starts = g.points[sample].mean(1)
    margin = np.abs(g["MarginOffset_km"][sample]).mean(1)
    is_land = (
        plates.continental(terrain.geographic(g.points[sample].reshape(-1, 3)))
        .reshape(-1, 3)
        .sum(1)
        >= 2
    )
    target = np.where(
        is_land,
        90.0,
        ocean_thickness(
            plates.ocean_age(terrain.geographic(g.points[sample].reshape(-1, 3)))
            .reshape(-1, 3)
            .mean(1)
        ),
    )
    mask = np.isin(interface["InterfaceID"], [12, 14, 23, 34])
    basal = interface["IncomingBase"][mask].astype(bool)
    skin = pv.PolyData.from_regular_faces(interface.points, interface.regular_faces[mask]).clean()
    errors = np.zeros(len(sample))
    base = np.zeros(len(sample), bool)
    for i, a in enumerate(starts):
        hit, face = skin.ray_trace(a, 0.96 * a, first_point=True)
        assert len(face)
        base[i] = basal[face[0]]
        errors[i] = abs(R * np.linalg.norm(hit - a) - target[i])
    report["incoming_rays"] = dict(
        samples=len(base),
        side_exits=int((~base).sum()),
        max_side_exit_offset_from_margin_km=float(margin[~base].max(initial=0)),
        max_side_exit_error_km=float(errors[~base].max(initial=0)),
        ocean_basal_hits=int((base & ~is_land).sum()),
        ocean_base_error_km_p50_p95_max=np.percentile(
            errors[base & ~is_land], [50, 95, 100]
        ).tolist(),
    )
    print(report["incoming_rays"])


# %% Generate, verify and publish only the mesh that passes all checks.
def combine(folder, x, sh):
    x, cells = assemble(folder, x, sh)
    initial = len(x)
    counts = []
    for i, t in enumerate(cells):
        x, cells[i] = improve(x, t)
        counts.append(len(cells[i]))
    mat = np.repeat(np.array([1, 2, 3], np.uint8), counts)
    mat[mat == 2] = continents(x, cells[1])
    t = np.vstack(cells)
    walls = exterior(sh)
    faces, labels = contacts(x, t, mat, sh, walls)
    report = metadata(walls, t)
    report["uw3_points_added"] = len(x) - initial
    y = optimise(x, t, walls, report)
    return pv.UnstructuredGrid({10: t}, y), mat, faces, labels, report


def run():
    gmsh.initialize([], readConfigFiles=False)
    try:
        opt("General.NumThreads", 1)
        opt("General.Verbosity", 2)
        x, sh = build()
    finally:
        gmsh.finalize()
    for f in sh.values():
        assert terrain.shell.quality(pv.PolyData.from_regular_faces(x, f)).min() > 0.2
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        for k in regions:
            fill(x, sh, k, folder / f"{k}.msh")
        g, mat, faces, labels, report = combine(folder, x, sh)
        plates.write_mesh(
            folder / "mesh.msh", g.points, g.cells_dict[10], mat, faces, labels, walls=exterior(sh)
        )
        _, top, curves, lines, *_ = original()
        top = top.regular_faces.copy()
        plates.verify_uw(folder / "mesh.msh", g, mat, faces, labels, top, lines, curves, report)
        fields = plates.fields(g.points, top, lines[curves["Model1Margin"] == 1])
        interface = plates.assess(g, mat, fields, faces, labels, top, report)
        describe(x, g.points, sh, interface, report)
        plates.export(g, mat, fields, interface, folder, traces=(curves, report["features"]))
        check_exits(g, top, interface, report)
        compare(interface, curves, folder)
        plates.show(g, curves, folder)
        publish(folder, report)


# %%
if __name__ == "__main__":
    run()

# %% [markdown]
# # Sumatra Model 1 from the archived geological data
# Use a fresh amr-dev kernel or output/gmsh5/uw3-gmsh5. Work in kilometres.
# Each stage writes diagnostics. Only the final acceptance step may publish a mesh.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory
import os, sys, json, hashlib, inspect
import numpy as np
import pyvista as pv
import h5py
from scipy.spatial import cKDTree
from matplotlib.path import Path as Polygon

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
sdk = root / "output/gmsh5"
if "gmsh" not in sys.modules and (sdk / "sdk-5.0.0").exists():
    os.environ["GMSH_HOME"] = str(sdk / "config") + os.sep
    sys.path.insert(0, str(sdk / "sdk-5.0.0"))
import gmsh
import underworld3 as uw

if not gmsh.__version__.startswith("5.") or uw.mpi.size != 1:
    raise RuntimeError("Start a fresh serial Gmsh 5 kernel")
if gmsh.isInitialized():
    raise RuntimeError("Finish the open Gmsh session first")
gmsh.initialize()
try:
    version = gmsh.option.getString("General.Version")
    if version != gmsh.__version__ or gmsh.option.getNumber("Mesh.MshFileVersion") != 4.1:
        raise RuntimeError("Check the Gmsh SDK and PETSc MSH 4.1 configuration")
finally:
    gmsh.finalize()
source = Path.home() / "phd_tg/phd_b2023/model_shapes_3d/model_83_120_-18_25_rot/qgis_files"
baseline = root / "output/model_1/blended_lab_2p5km"
out = root / "output/model_1/northern_margin"
tip_spacing_km = 2.5
out.mkdir(parents=True, exist_ok=True)
R = 6371.0


def read(name):
    return np.loadtxt(source / (name + ".txt"), delimiter=",")


def xyz(ll):
    return np.column_stack(uw.coordinates.geographic_to_cartesian(*ll.T, 0, 1, 1))


def report(name, **data):
    print(name, data, flush=True)
    file = out / (name + ".json")
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(file)


def quality(grid):
    q = np.asarray(grid.cell_quality("scaled_jacobian")["scaled_jacobian"])
    if not len(q) or not np.isfinite(q).all():
        raise ValueError("Invalid cell quality data")
    return dict(
        count=len(q),
        minimum=float(q.min()),
        median=float(np.median(q)),
        failed=int((q <= 0.2).sum()),
    )


def view(name, title, items, oblique=False):
    plot = pv.Plotter(window_size=(1250, 1000))
    plot.set_background("#f5f9fc")
    for obj, options in items:
        plot.add_mesh(obj, **options)
    plot.add_text(title, color="#163147", font_size=16)
    radial = xyz(corners).mean(0)
    centre = radial * R
    offset = np.array([-5200, 0, -10000]) if oblique else 0
    plot.camera_position = [centre + radial * 13000 + offset, centre, (0, 0, 1)]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 3500
    plot.reset_camera_clipping_range()
    plot.screenshot(out / (name + ".png"))
    plot.trame.export_html(out / (name + ".html"))
    if plot.notebook:
        from IPython.display import display, HTML
        from html import escape

        display(
            HTML(
                f'<iframe style="width:100%;aspect-ratio:5/4;border:0" srcdoc="{escape((out/(name+".html")).read_text())}"></iframe>'
            )
        )
    elif not plot.off_screen:
        plot.show()
    plot.close()


# %% 1. Compare the UW3 reference domain with all 800 perimeter samples.
box = read("rotated_box_coords")
corners = box.reshape(4, -1, 2)[:, 0]
sw, se, ne, nw = corners


def domain():
    with TemporaryDirectory() as work:
        mesh = uw.meshing.RegionalSphericalBox(
            SWcorner=sw,
            SEcorner=se,
            NEcorner=ne,
            NWcorner=nw,
            radiusOuter=1.0,
            radiusInner=1 - 1000 / R,
            simplex=True,
            cellSize=85 / R,
            refinement_points=xyz(corners),
            refinement_sizes=50 / R,
            filename=str(Path(work) / "domain.msh"),
        )
        mesh.vtk(str(Path(work) / "domain.vtu"))
        grid = pv.read(Path(work) / "domain.vtu")
        before = quality(grid)
        if before["failed"]:
            mesh = mesh.improve_mesh_quality(min_scaled_jacobian=0.200001)
            mesh.vtk(str(Path(work) / "fixed.vtu"))
            grid = pv.read(Path(work) / "fixed.vtu")
    grid.points = grid.points.astype(float) * R
    dm = mesh.dm
    first, last = dm.getDepthStratum(0)
    points = dm.getCoordinatesLocal().array.reshape(-1, 3).copy() * R

    def nodes(name):
        ids = dm.getStratumIS(name, mesh.boundaries[name].value).getIndices().copy()
        vs = np.unique(np.concatenate([dm.getTransitiveClosure(int(i))[0] for i in ids]))
        return vs[(vs >= first) & (vs < last)] - first

    upper = nodes("Upper")
    errors = {}
    for name, rad in (("Upper", R), ("Lower", R - 1000)):
        errors[name] = float(abs(np.linalg.norm(points[nodes(name)], axis=1) - rad).max())
    for key, ll in zip(("South", "East", "North", "West"), box.reshape(4, -1, 2)):
        ref = xyz(ll) * R
        edge = points[np.intersect1d(upper, nodes(key))]
        poly = pv.lines_from_points(edge[np.argsort((edge - ref[0]) @ (ref[-1] - ref[0]))])
        _, p = poly.find_closest_cell(ref, return_closest_point=True)
        errors[key] = float(np.linalg.norm(p - ref, axis=1).max())
    stats = quality(grid)
    report("01_domain", gmsh=version, error_km=errors, before=before, reference=stats)
    if max(errors.values()) > 1 or stats["minimum"] <= 0:
        raise ValueError("Invalid regional reference")
    grid.save(out / "01_reference.vtu")
    return grid


cache = out / "01_reference.vtu"
fingerprint = hashlib.sha256(
    box.tobytes()
    + version.encode()
    + inspect.getsource(domain).encode()
    + inspect.getsource(uw.meshing.RegionalSphericalBox).encode()
).hexdigest()
stamp = out / "01_key"
if stamp.exists() and stamp.read_text() == fingerprint and cache.exists():
    grid = pv.read(cache)
else:
    grid = domain()
    stamp.write_text(fingerprint)
view(
    "01_domain",
    "Model 1    /    UW3 domain and archived perimeter",
    [
        (
            grid.extract_surface(algorithm="dataset_surface"),
            dict(color="#95c9d7", show_edges=True, edge_color="#39617a"),
        ),
        (pv.lines_from_points(xyz(box) * R), dict(color="#f2a926", line_width=5)),
    ],
    True,
)

# %% 2. A single constrained chain separates the plates. No face-centre classification.
ocean, upper = read("oc_plate_bd"), read("up_plate_bd")
wall = set(map(tuple, box))


def interior(ring):
    return ring[next(i for i, p in enumerate(ring) if tuple(p) not in wall) : -1]


trace = interior(ocean)
np.testing.assert_array_equal(trace, interior(upper)[::-1])
# The archived plate polygons bracket the endpoints on each side wall.
east = (ocean[-len(trace) - 2] + upper[0]) / 2
west = (upper[-len(trace) - 2] + ocean[0]) / 2
chain = np.vstack([east, trace, west])
km = np.pi * R / 180


def footprint(algorithm):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("Model1")
        geo = gmsh.model.geo
        mesh = gmsh.model.mesh

        def vertex(p):
            return geo.addPoint(*(p * km), 0)

        a, b, c, d = map(vertex, corners)
        trench = list(map(vertex, chain))
        e, w = trench[0], trench[-1]

        def path(ids):
            return [geo.addLine(i, j) for i, j in zip(ids, ids[1:])]

        shared = path(trench)
        sectors = [path([w, a, b, e]) + shared, path([e, c, d, w]) + [-s for s in shared[::-1]]]
        surfaces = [geo.addPlaneSurface([geo.addCurveLoop(s)]) for s in sectors]
        geo.synchronize()
        field = mesh.field
        dist = field.add("Distance")
        field.setNumbers(dist, "PointsList", trench)
        grade = field.add("Threshold")
        field.setNumber(grade, "InField", dist)
        for key, val in dict(SizeMin=6, SizeMax=42, DistMin=9, DistMax=210).items():
            field.setNumber(grade, key, val)
        field.setAsBackgroundMesh(grade)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.Algorithm", algorithm)
        mesh.generate(2)
        tags, p, _ = mesh.getNodes()
        idx = np.full(int(max(tags)) + 1, -1)
        idx[tags] = np.arange(len(tags))
        ll = p.reshape(-1, 3)[:, :2] / km
        faces = [idx[mesh.getElementsByType(2, s)[1].reshape(-1, 3)] for s in surfaces]
        edges = np.vstack([idx[mesh.getElementsByType(1, s)[1].reshape(-1, 2)] for s in shared])
    finally:
        gmsh.finalize()
    for f in faces:
        assert boundary_set(f).issuperset(map(tuple, np.sort(edges, axis=1)))
    assert boundary_set(faces[0]) & boundary_set(faces[1]) == set(
        map(tuple, np.sort(edges, axis=1))
    )
    assert cKDTree(ll[np.unique(edges)]).query(chain)[0].max() < 1.0e-7
    surf = pv.PolyData.from_regular_faces(xyz(ll) * R, np.vstack(faces))
    surf["Plate"] = np.repeat([1, 2], list(map(len, faces)))
    surf["LonLat"] = ll
    return surf, edges


def boundary_edges(f):
    edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    u, n = np.unique(edges, axis=0, return_counts=True)
    if n.max() > 2:
        raise ValueError("Non-manifold patch")
    return u[n == 1]


def boundary_set(f):
    return set(map(tuple, boundary_edges(f)))


def lines(points, edges):
    return pv.PolyData(
        points[edges].reshape(-1, 3),
        lines=np.c_[np.full(len(edges), 2), np.arange(edges.size).reshape(-1, 2)],
    )


options = {}
for algorithm in (5, 6):
    s, edges = footprint(algorithm)
    options[algorithm] = (quality(s), s, edges)
winner = min(
    options,
    key=lambda k: (
        options[k][0]["failed"],
        -options[k][0]["minimum"],
        -options[k][0]["median"],
        options[k][0]["count"],
    ),
)
stats, surface, trench_edges = options[winner]
report(
    "02_plates",
    algorithms={str(k): v[0] for k, v in options.items()},
    selected=winner,
    shared_edges=len(trench_edges),
)
surface.save(out / "02_plates.vtp")
line = lines(surface.points, trench_edges)
line.save(out / "02_trench.vtp")
view(
    "02_plates",
    "Incoming and upper plates    /    shared Sunda trench",
    [
        (
            surface,
            dict(
                scalars="Plate", cmap=["#61acc3", "#e7c17d"], show_scalar_bar=False, lighting=False
            ),
        ),
        (line, dict(line_width=4, color="#ab2141")),
    ],
)


# %% 3. Reconstruct the age field and paired PhD profiles before clipping.
def samples(filename, axes):
    with h5py.File(source / filename) as data:
        x, y = (data[key][:] for key in axes)
        coords = np.column_stack([np.tile(x, len(y)), np.repeat(y, len(x))])
        return coords, data["z"][:].ravel().astype(float)


coords, raw_age = samples("age_data_73_143_-35_35.nc", ("lon", "lat"))
inside = Polygon(ocean).contains_points(coords)
age_xy, age = coords[inside], raw_age[inside] / 100
valid = np.isfinite(raw_age)
missing = ~np.isfinite(age)
nearest = cKDTree(coords[valid]).query(age_xy[missing])[1]
age[missing] = raw_age[valid][nearest] / 100

# Model 1 treats continental fragments within the incoming plate separately.
continental = np.zeros(len(age), dtype=bool)
material_masks = {}
for region in ("ind", "aus"):
    path = source.parents[1] / "make_boundary_pts" / f"{region}_cont_bd.csv"
    outline = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2))
    material_masks[region] = Polygon(outline)
    continental |= material_masks[region].contains_points(age_xy)

# Half-space cooling to 100 Ma, then the original 130 km asymptote.
seconds = age * 1e6 * 365 * 24 * 3600
lab = np.where(age <= 100, 2.32 * np.sqrt(1e-6 * seconds) / 1000, 130)
lab[continental] = 90
moho = 30 * np.minimum(lab / 80, 1)
age[continental] = np.nan
assert np.all((lab > moho) & (moho > 0))
# %% Load the paired Slab2 surfaces used in the original Model 1 notebook.
# Pair by row before clipping. The Moho and LAB are laterally offset
# from the top, so independently cropped files have different lengths.
slab_source = source.parents[2] / "slab2_data_mod/sum/sum_lld_files"


def slab_samples(layer):
    return np.loadtxt(slab_source / f"sum_5up_{layer}_lld.txt", delimiter=",")


profiles = np.stack(
    [slab_samples(k) for k in ("top_layer", "bot_layer_-30", "bot_layer_var")], axis=1
)


# create_uw_surfaces.ipynb selects each horizon independently. An offset
# profile can cross the eastern wall even when its top is inside the domain.
def clip_horizon(samples):
    x, y, _ = samples.T
    return (
        (x >= 83)
        & (x <= 124)
        & (y >= -15)
        & (y <= 22.5)
        & Polygon(box).contains_points(samples[:, :2])
    )


clouds = [layer[clip_horizon(layer)] for layer in profiles.transpose(1, 0, 2)]
profiles = profiles[clip_horizon(profiles[:, 0])]
top_samples = profiles[:, 0]
print(f"{len(profiles):,} paired slab profiles")


from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ll = np.asarray(surface["LonLat"])
directions = xyz(ll)
faces = surface.regular_faces
ocean_faces, upper_faces = [faces[surface["Plate"] == code] for code in (1, 2)]
seam = np.unique(trench_edges)
outer = np.unique(boundary_edges(faces))
n = len(ll)


def largest(f):
    edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, inv = np.unique(edges, axis=0, return_inverse=True)
    a = csr_matrix((np.ones(len(edges)), (np.repeat(np.arange(len(f)), 3), inv.ravel())))
    _, groups = connected_components(a @ a.T, directed=False)
    return groups == np.bincount(groups).argmax()


def footprint_slab():
    distance = cKDTree(top_samples[:, :2]).query(ll)[0]
    take = ((distance < 0.05) | np.isin(np.arange(n), seam))[upper_faces].any(1)
    take[take] = largest(upper_faces[take])
    while True:
        v, c = np.unique(boundary_edges(upper_faces[take]), return_counts=True)
        if c.max() == 2:
            break
        take |= np.isin(upper_faces, v[c > 2]).any(1)
    return upper_faces[take]


slab_faces = footprint_slab()
assert boundary_set(slab_faces).issuperset(map(tuple, np.sort(trench_edges, axis=1)))
slab_ids = np.unique(slab_faces)


def estimate(data, query, values, k=16):
    ds, idx = cKDTree(data).query(query, k=k)
    weights = 1 / (ds**2 + 0.015**2)
    return np.einsum("ij,ij...->i...", weights / weights.sum(1, keepdims=True), values[idx])


incoming = estimate(age_xy, ll, np.c_[moho, lab])
sampled = estimate(top_samples[:, :2], ll[slab_ids], profiles)
offset = sampled[:, 1:] - sampled[:, :1]
separation = cKDTree(directions[seam] * R).query(directions * R)[0]
roof = np.zeros(n)
roof[slab_ids] = np.maximum(sampled[:, 0, 2], 0)
roof = np.minimum(roof, 3 * separation)
roof[seam] = 0
# The forearc base and shallow slab share vertex IDs. Preserve the deep tip.
# Use the archived top-90 grid at the forearc, including shallow samples
# beyond the clipped footprint. Deeper slab samples detach from the base.
xy90, z90 = samples("sum_slab2_dep_87_135_-16_30_top90.nc", ("x", "y"))
usable = np.isfinite(z90) & (z90 > 0) & (z90 <= 90) & (xy90[:, 1] <= 22.5)
ring = read("up_plate_bot_bd")
cap_depth = np.full(n, 90.0)
forearc = ~Polygon(ring).contains_points(ll)
cap_depth[forearc] = estimate(
    np.vstack([xy90[usable], ring]), ll[forearc], np.r_[z90[usable], np.full(len(ring), 90.0)]
)
cap_depth = np.minimum(cap_depth, 3 * separation)
cap_depth[slab_ids] = np.minimum(cap_depth[slab_ids], roof[slab_ids])
cap_depth[np.isclose(cap_depth, 90, atol=1e-6, rtol=0)] = 90.0
roof[slab_ids] = np.where(cap_depth[slab_ids] < 90 - 1e-6, cap_depth[slab_ids], roof[slab_ids])
cap_depth[seam] = 0
slab_thickness = np.linalg.norm(offset * [110, 110, 1], axis=2)
join = np.searchsorted(slab_ids, seam)
slab_thickness[join] = incoming[seam]
local_edges = np.searchsorted(slab_ids, trench_edges)
base = slab_thickness[:, 1].copy()
smooth = uw.meshing.blend_plate_thickness(directions[slab_ids] * R, base, local_edges, width=18.0)
slab_thickness[:, 1] = base + np.clip(smooth - base, -0.95, 0.95)
assert (slab_thickness[:, 1] > slab_thickness[:, 0]).all()
# Fade the lateral dip offsets into the shared trench and radial side walls.
frame = np.array([se - sw, nw - sw])
uv = (ll - sw) @ np.linalg.inv(frame)
wall_dist = (np.minimum(uv, 1 - uv) * np.linalg.norm(frame, axis=1)).min(1)
fade = np.clip(np.minimum(separation / (km * 1.5), wall_dist / 1.65), 0, 1)
fade[outer] = 0


def dipping(j, thickness):
    shift = offset[:, j, :2] * fade[slab_ids, None]
    dep = roof.copy()
    dep[slab_ids] += np.sqrt(np.maximum(thickness**2 - (shift**2).sum(1) * 110**2, 0))
    p = directions * (R - dep[:, None])
    p[slab_ids] = xyz(ll[slab_ids] + shift) * (R - dep[slab_ids, None])
    p[seam] = directions[seam] * (R - incoming[seam, j, None])
    return p


top = directions * R
oc_m, oc_b = [directions * (R - a[:, None]) for a in incoming.T]
cap = directions * (R - cap_depth[:, None])
sl_top = directions * (R - roof[:, None])
sl_m = dipping(0, slab_thickness[:, 0])
sl_b = dipping(1, slab_thickness[:, 1])
raw_b = dipping(1, base)


# %% Reconstruct the eastern dip from independent Moho and base samples.
# The east wall removes the across-wall component of a profile. Its tangential
# offset is physical and must not be added to the radial depth.
def east_patch():
    # Independently clip each dipping layer, as in the archived Model 1 workflow.
    rim = np.unique(boundary_edges(slab_faces))
    span = np.linalg.norm(frame, axis=1) * km
    x = (1 - uv[:, 0]) * span[0]
    active = slab_ids[(x[slab_ids] < 400) & (separation[slab_ids] > 0.01)]
    j = np.searchsorted(slab_ids, active)
    # Replace the former 1.65 degree wall taper, blending to the interior
    # across 215 km. Keep the existing trench transition.
    weight = np.clip((400 - x[active]) / 215, 0, 1) * np.clip(separation[active] / 160, 0, 1)
    tip = np.isin(active, rim) & ~np.isin(active, outer) & (roof[active] > 400)
    east = active[np.isin(active, outer)]
    tip |= active == east[roof[east].argmax()]
    for k, layer in [(1, sl_m), (2, sl_b)]:
        cloud = clouds[k]
        uvz = (cloud[:, :2] - sw) @ np.linalg.inv(frame)
        a = (1 - uvz[:, 0]) * span[0]
        y = uvz[:, 1] * span[1]
        d = cloud[:, 2]
        # Interpolate in a dipping cross section, avoiding the vertical projection of steep profiles.
        projected = (ll[active] + offset[j, k - 1, :2] - sw) @ np.linalg.inv(frame)
        s0 = projected[:, 1] * span[1] + sampled[j, k, 2]
        xq = x[active]
        dist, nn = cKDTree(np.c_[a, y + d]).query(np.c_[xq, s0], k=12)
        w = 1 / (dist**2 + 1)
        w /= w.sum(1)[:, None]
        v = (w * y[nn]).sum(1)
        dep = (w * d[nn]).sum(1)
        # Locate the deep envelope in a narrow cross section. At the wall
        # restrict the search to the last sample row (about 5 km spacing).
        for q in np.where(tip)[0]:
            choose = np.where(abs(a - xq[q]) < (4 if xq[q] < 1 else 12))[0]
            if not len(choose):
                raise ValueError("Missing samples at the eastern tip")
            i = choose[np.argmax(d[choose])]
            v[q], dep[q] = y[i], d[i]
        xy = sw + np.c_[uv[active, 0], v / span[1]] @ frame
        target = xyz(xy) * (R - dep[:, None])
        for g in [layer] if k == 1 else [layer, raw_b]:
            g[active] += (target - g[active]) * weight[:, None]


east_patch()


# The coarser interior footprint misses some deep extrema. Use the nearest
# deep envelope within 60 km, penalising distant samples. Partial radial
# and lateral steps preserve the curved rim where full projection folds it.
def fit_deep_envelope():
    x = (1 - uv[:, 0]) * np.linalg.norm(frame[0]) * km
    rim = np.unique(boundary_edges(slab_faces))
    pick = rim[(roof[rim] > 480) & (x[rim] > 190) & (x[rim] < 1880)]
    q = clouds[2]
    xyzq = xyz(q[:, :2]) * (R - q[:, 2, None])
    for node in pick:
        unit = sl_b[node] / np.linalg.norm(sl_b[node])
        near = np.flatnonzero((np.linalg.norm(xyzq - sl_b[node], axis=1) < 60) & (q[:, 2] > 500))
        if not len(near):
            continue
        d = np.linalg.norm(xyzq[near] - sl_b[node], axis=1)
        k = near[np.argmax(q[near, 2] - 0.25 * d)]
        if q[k, 2] < R - np.linalg.norm(sl_b[node]):
            continue
        shift = xyzq[k] - sl_b[node]
        radial = unit @ shift
        for a in [sl_b, raw_b]:
            a[node] += 0.7 * radial * unit + 0.23 * (shift - radial * unit)


fit_deep_envelope()


# %% Restore the deep Java termination from the archived contour and profiles.
def fit_java_tip():
    archive = source.parents[2] / "data_sets/Slab2_AComprehe/Slab2Distribute_Mar2018"
    contour = np.loadtxt(
        archive / "Slab2_CONTOURS/sum_slab2_dep_02.23.18_contours.in", comments=">"
    )
    guide = contour[(contour[:, 2] == -640) & (contour[:, 0] > 110) & (contour[:, 0] < 112)]
    # The deepest continuous top contour here is 640 km. Follow the last
    # sampled row in each 0.05 degree column to its paired basal endpoint.
    top, base = profiles[:, 0], profiles[:, 2]
    use = np.where((top[:, 2] > 600) & (cKDTree(guide[:, :2]).query(top[:, :2])[0] < 0.22))[0]
    cols = np.round(top[use, 0], 2)
    last = [q[top[q, 2].argmax()] for lon in np.unique(cols) for q in [use[cols == lon]]]
    samples = base[last]
    rim = np.unique(boundary_edges(slab_faces))
    lon = np.degrees(np.arctan2(sl_b[rim, 1], sl_b[rim, 0]))
    for k, x in zip(rim, lon):
        if not 110 < x < 111.55 or R - np.linalg.norm(sl_b[k]) < 650:
            continue
        # Keep along-strike order. Penalise distant extrema to avoid
        # assigning two coarse rim vertices to the same deep sample.
        scale = np.pi * np.linalg.norm(sl_b[k, :2]) / 180
        distance = (samples[:, 0] - x) * scale
        near = abs(distance) < 16
        dep = np.max(samples[near, 2] - distance[near] ** 2 / 22)
        # Fit latitude against longitude and depth on the steep limb.
        # Projecting vertically onto this part of the slab is ambiguous.
        dx = (base[:, 0] - x) * scale
        dz = base[:, 2] - dep
        section = (abs(dx) < 17) & (abs(dz) < 42) & (top[:, 2] > 600)
        design = np.c_[np.ones(section.sum()), dx[section], dz[section]]
        coeff, _, rank, _ = np.linalg.lstsq(design, base[section, 1], rcond=None)
        if rank != 3:
            raise ValueError("Insufficient deep Java profile coverage")
        y = coeff[0]
        target = np.array([x, y, dep])
        point = xyz(target[None, :2])[0] * (R - target[2])
        sl_b[k] = raw_b[k] = point


fit_java_tip()


# %% Blend both archived bases along the entire trench.
# Undo the original 16 degree rotation before fitting or checking samples.
def archive_points(file, skip=0):
    data = np.loadtxt(source.parent / "uw_surfaces" / (file + ".txt"), delimiter=",", skiprows=skip)
    co, si = np.cos(np.radians(16)), np.sin(np.radians(16))
    radius = R * np.linalg.norm(data, axis=1)
    angles = np.degrees(np.arctan2(data[:, :2], data[:, 2:]))
    coords = angles @ np.array([[co, -si], [si, co]]) + corners.mean(0)
    return coords, R - radius


def smoothstep(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def transition_depth(unit, width):
    # A shared moving plane follows both datasets. Weight samples by their
    # represented area so the finer Slab2 grid cannot dominate the age grid.
    query = unit * R
    east = np.cross([0.0, 0.0, 1.0], unit)
    east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(unit, east)
    system = np.zeros((len(unit), 3, 3))
    rhs = np.zeros((len(unit), 3, 1))
    for name, skip in [("oc_litho_surface", 0), ("sum_litho_volume", len(profiles))]:
        coords, depth = archive_points(name, skip)
        pts = xyz(coords) * R
        tree = cKDTree(pts)
        # Estimate local sampling density, including the denser boundary rows.
        area = tree.query(pts, k=7)[0][:, -1] ** 2
        for start in range(0, len(query), 512):
            part = slice(start, start + 512)
            dist, index = tree.query(query[part], k=256)
            delta = pts[index] - query[part, None]
            x = np.einsum("ijk,ik->ij", delta, east[part]) / width
            y = np.einsum("ijk,ik->ij", delta, north[part]) / width
            design = np.stack([np.ones_like(x), x, y], axis=2)
            weights = area[index] * np.exp(-0.5 * (dist / width) ** 2)
            weighted = design.transpose(0, 2, 1) * weights[:, None, :]
            system[part] += weighted @ design
            rhs[part] += weighted @ depth[index, None]
    # Dampen extrapolation beyond the northern limit of the slab archive.
    for k in (1, 2):
        system[:, k, k] += 0.35 * system[:, 0, 0]
    return np.linalg.solve(system, rhs)[:, 0, 0]


def northern_margin(nodes, unit, target):
    # Only the northern reach intersects the Indian continental margin.
    # Use a padded 2 km grid so smoothing spans multiple source samples.
    sigma = 8.0
    sel = ll[nodes, 1] > 18
    xy_n = np.degrees(np.c_[np.arctan2(unit[sel, 1], unit[sel, 0]), np.arcsin(unit[sel, 2])])
    from scipy.ndimage import gaussian_filter, map_coordinates

    scale = np.array([km * np.cos(np.radians(21)), km])
    origin = xy_n.min(0) - 0.65
    dims = np.ceil((xy_n.max(0) + 0.65 - origin) * scale / 2).astype(int)
    grid = np.indices(dims).reshape(2, -1).T * 2 / scale + origin
    binary = material_masks["ind"].contains_points(grid).reshape(dims).astype(float)
    field = gaussian_filter(binary, sigma / 2)
    weight = map_coordinates(field, ((xy_n - origin) * scale / 2).T, order=3).clip(0, 1)
    # Favour dipping profiles 2:1 in the mixed band. Both pure end
    # members retain their source depths, including the 90 km continent.
    weight = weight / (weight + 2 * (1 - weight))
    # Infer the local dipping base independently of the continental grid.
    sample = clouds[2]
    sources = xyz(sample[:, :2]) * R
    ds, nn = cKDTree(sources).query(unit[sel] * R, k=48)
    wt = np.exp(-(ds**2 - ds[:, :1] ** 2) / (2 * 10**2))
    slab_depth = (wt * sample[nn, 2]).sum(1) / wt.sum(1)
    # Taper back to the joint fit away from the margin.
    factor = smoothstep(
        map_coordinates(gaussian_filter(binary, 10), ((xy_n - origin) * scale / 2).T, order=3)
        / 0.25
    )
    target[sel] += factor * (90 * weight + slab_depth * (1 - weight) - target[sel])
    support = np.zeros(len(nodes))
    support[sel] = factor
    return support


def fair_margin(nodes, unit, radius, support):
    sel = support > 0
    strength = 40.0
    # Fit the radial slopes of the two triangles on each shared edge.
    # The sparse solve trades slope continuity against radial movement.
    from scipy.sparse import coo_matrix, eye
    from scipy.sparse.linalg import spsolve

    idx = np.full(len(ll), -1)
    idx[nodes] = np.arange(len(nodes))
    faces = idx[np.vstack([ocean_faces, slab_faces])]
    faces = faces[(faces >= 0).all(1) & sel[faces].all(1)]
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys = edges[:, 0] * len(nodes) + edges[:, 1]
    order = np.argsort(keys)
    shared = np.where(np.diff(keys[order]) == 0)[0]
    ab = edges[order[shared]]
    shared = shared[np.isin(nodes[ab], seam).all(1)]
    ab = edges[order[shared]]
    pair = order[np.c_[shared, shared + 1]]
    other = faces[:, [2, 0, 1]].ravel()[pair]
    a, b = (unit[ab] * R).transpose(1, 0, 2)
    line = b - a
    rel = unit[other] * R - a[:, None]
    frac = (rel * line[:, None]).sum(2) / (line * line).sum(1)[:, None]
    inv = 1 / np.linalg.norm(rel - frac[:, :, None] * line[:, None], axis=2)
    coeff = np.c_[((frac - 1) * inv).sum(1), -(frac * inv).sum(1), inv]
    J = coo_matrix(
        (coeff.ravel(), (np.repeat(np.arange(len(ab)), 4), np.c_[ab, other].ravel())),
        shape=(len(ab), len(nodes)),
    ).tocsr()
    free = np.where(support > 0.01)[0]
    B = J[:, free]
    radius[free] += spsolve(eye(len(free)) + strength * (B.T @ B), -strength * (B.T @ (J @ radius)))


def fit_basal_join(width=12):
    # Centre the shared edge between the trench and first basal sample row.
    xy = ll * km
    trace = xy[seam]
    boundary = cKDTree(trace)
    neighbors = trace[boundary.query(trace, k=13)[1]]
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    normal = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)[1][:, :, 0]
    basal = clouds[2][:, :2] * km
    delta = basal[cKDTree(basal).query(trace, k=90)[1]] - trace[:, None]
    normal *= -np.sign((normal * delta.mean(axis=1)).sum(axis=1))[:, None]
    across = np.einsum("ijk,ik->ij", delta, normal)
    along = np.einsum("ijk,ik->ij", delta, normal[:, ::-1] * [-1, 1])
    reach = np.maximum(0, (across - along**2 / 35).max(1))
    nodes = np.union1d(slab_ids, np.unique(ocean_faces))
    nodes = nodes[separation[nodes] < 75]
    dist, idx = boundary.query(xy[nodes], k=36)
    w = np.exp(-(dist**2 - dist[:, :1] ** 2) / (2 * 18**2))
    w /= w.sum(1, keepdims=True)
    shift = 0.5 * np.einsum("ij,ijk->ik", w, (normal * reach[:, None])[idx])
    taper = smoothstep((75 - separation[nodes]) / 45)
    shift *= (taper * smoothstep(wall_dist[nodes] * km / 55))[:, None]
    shift[np.isin(nodes, outer)] = 0
    slab = np.isin(nodes, slab_ids)
    current = np.where(slab[:, None], sl_b[nodes], oc_b[nodes])
    length = np.linalg.norm(current, axis=1)
    unit = current / length[:, None] + (xyz(ll[nodes] + shift / km) - directions[nodes])
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    target = transition_depth(unit, width)
    support = northern_margin(nodes, unit, target)
    radius = length + taper * (R - target - length)
    fair_margin(nodes, unit, radius, support * taper)
    joined = unit * radius[:, None]
    ocean = np.isin(nodes, np.unique(ocean_faces))
    oc_b[nodes[ocean]] = joined[ocean]
    sl_b[nodes[slab]] = raw_b[nodes[slab]] = joined[slab]


fit_basal_join()

assert np.linalg.norm(sl_b - raw_b, axis=1).max() <= 1


def poly(p, f):
    ids, ind = np.unique(f, return_inverse=True)
    return pv.PolyData.from_regular_faces(p[ids], ind.reshape(-1, 3))


# %% 3b. Build the three continuous horizons before assigning material patches.
# The trench is an internal edge chain on the shared footprint. Cutting the
# face adjacency graph there gives two labels without duplicating seam nodes.
plate_faces = np.vstack((ocean_faces, slab_faces))
plate_pairs = {
    "CrustTop": ("OceanicCrustTop", "SlabCrustTop"),
    "CrustBottom": ("OceanicCrustBottom", "SlabCrustBottom"),
    "LithosphereBottom": ("OceanicLithosphereBottom", "SlabLithosphereBottom"),
}


def split_footprint(triangles, trench, size):
    rows = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys = rows[:, 0] * size + rows[:, 1]
    a, b = np.sort(trench, axis=1).T
    cut = a * size + b
    keep = ~np.isin(keys, cut)
    _, inv = np.unique(keys[keep], return_inverse=True)
    incidence = csr_matrix(
        (np.ones(keep.sum()), (np.repeat(np.arange(len(triangles)), 3)[keep], inv.ravel()))
    )
    count, part = connected_components(incidence @ incidence.T, directed=False)
    if count != 2 or (~keep).sum() != 2 * len(cut):
        raise ValueError("The trench must split one plate footprint into two patches")
    incoming = part == part[0]
    shared = boundary_set(triangles[incoming]) & boundary_set(triangles[~incoming])
    if shared != set(map(tuple, np.sort(trench, axis=1))):
        raise ValueError("Unexpected plate boundary")
    return incoming


def continuous_layers():
    # Each column owns one point per horizon, including along the trench.
    incoming = np.stack((top, oc_m, oc_b))
    dipping = np.stack((sl_top, sl_m, sl_b))
    np.testing.assert_array_equal(incoming[:, seam], dipping[:, seam])
    incoming[:, slab_ids] = dipping[:, slab_ids]
    return incoming


plate = continuous_layers()
ocean_side = split_footprint(plate_faces, trench_edges, len(top))
np.testing.assert_array_equal(plate_faces[ocean_side], ocean_faces)
np.testing.assert_array_equal(plate_faces[~ocean_side], slab_faces)
ocean_faces, slab_faces = plate_faces[ocean_side], plate_faces[~ocean_side]


def horizon_mesh(points, triangles, slab_side):
    ids, inv = np.unique(triangles, return_inverse=True)
    mesh = pv.PolyData.from_regular_faces(points[ids], inv.reshape(-1, 3))
    mesh.point_data["NodeId"] = ids
    mesh.point_data["DepthKm"] = R - np.linalg.norm(mesh.points, axis=1)
    mesh.cell_data["Subducted"] = np.asarray(slab_side, dtype=np.uint8)
    return mesh


def save_horizons():
    scores = {}
    for name, points in zip(plate_pairs, plate):
        m = horizon_mesh(points, plate_faces, ~ocean_side)
        m.save(out / (name + ".vtp"))
        scores[name] = quality(m)
    # Retain the existing filenames as views of each parent surface.
    for name, i, patch in [
        ("OceanicMoho", 1, ocean_faces),
        ("OceanicLAB", 2, ocean_faces),
        ("SlabTop", 0, slab_faces),
        ("SlabMoho", 1, slab_faces),
        ("SlabLAB", 2, slab_faces),
        ("UpperPlateBase", None, upper_faces),
    ]:
        m = poly(cap if i is None else plate[i], patch)
        m["DepthKm"] = R - np.linalg.norm(m.points, axis=1)
        m.save(out / (name + ".vtp"))
        scores[name] = quality(m)
    report(
        "03_horizons",
        profiles=len(profiles),
        blend_max_km=float(np.linalg.norm(raw_b - sl_b, axis=1).max()),
        scores=scores,
    )


save_horizons()
view(
    "03_horizons",
    "Continuous crust top    /    oceanic plate to slab",
    [
        (
            pv.read(out / "CrustTop.vtp"),
            dict(
                scalars="DepthKm",
                cmap="inferno_r",
                scalar_bar_args=dict(title="Depth (km)", color="black"),
            ),
        ),
        (line, dict(color="#b2294a", line_width=3)),
    ],
    True,
)

np.savez(
    out / "03_inputs.npz",
    top=top,
    oc_m=oc_m,
    oc_b=oc_b,
    cap=cap,
    sl_top=sl_top,
    sl_m=sl_m,
    sl_b=sl_b,
    raw_b=raw_b,
    faces=faces,
    ocean_faces=ocean_faces,
    upper_faces=upper_faces,
    slab_faces=slab_faces,
    uv=uv,
    seam=seam,
    trench_edges=trench_edges,
    outer=outer,
    corners=corners,
)

# Join sub-kilometre residual gaps only along the existing contact front.
# Retain each input surface for separate, bidirectional validation.
separation_km = np.linalg.norm(sl_top - cap, axis=1)
touching = np.unique(slab_faces[(separation_km[slab_faces] < 1e-7).any(1)])
near = touching[(separation_km[touching] > 1e-7) & (separation_km[touching] <= 1.8)]
near = np.setdiff1d(near, outer)
mid = (sl_top[near] + cap[near]) / 2
report("04_junction", joined=len(near), max_km=float(separation_km[near].max(initial=0) / 2))
sl_top[near] = cap[near] = plate[0, near] = mid


# %% 4. Store each interface once. Use identical node IDs along every seam.
def east_mantle(points, refs, groups):
    # Re-triangulate the mantle side in along-wall distance and depth.
    # Keep all boundary edges verbatim so neighbouring labels remain conforming.
    key = ("East", 6, 0)
    rows = np.vstack(groups[key])
    r = np.linalg.norm(points, axis=1)
    # Replace the local mantle patch below 120 km on the Sumatra side.
    # The Cartesian z window spans the southern end and its transition.
    sel = (
        (r[rows].min(1) < R - 120)
        & (points[rows, 2].mean(1) > -1180)
        & (points[rows, 2].mean(1) < -270)
    )
    edges = boundary_edges(rows[sel])
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in adj.values()):
        raise ValueError("side loops")
    remaining = set(adj)
    length = np.linalg.norm(frame[1]) * km
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("East")
        geo = gmsh.model.geo
        node_map = {}
        while remaining:
            a = min(remaining)
            path = [a, adj[a][0]]
            while path[-1] != a:
                path.append(next(v for v in adj[path[-1]] if v != path[-2]))
            remaining.difference_update(path)
            q = points[path[:-1]]
            lonlat = np.degrees(
                np.c_[np.arctan2(q[:, 1], q[:, 0]), np.arcsin(q[:, 2] / r[path[:-1]])]
            )
            v = ((lonlat - sw) @ np.linalg.inv(frame))[:, 1] * length
            xy = np.c_[v, R - r[path[:-1]]]
            loop = [geo.addPoint(x, y, 0) for x, y in xy]
            seg = [geo.addLine(i, j) for i, j in zip(loop, loop[1:] + loop[:1])]
            for line in seg:
                geo.mesh.setTransfiniteCurve(line, 2)
            geo.addPlaneSurface([geo.addCurveLoop(seg)])
            node_map.update(zip(loop, path))
        geo.synchronize()
        mesh = gmsh.model.mesh
        gmsh.option.setNumber("Mesh.MeshSizeMax", 40)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        mesh.generate(2)
        tags, coords, _ = mesh.getNodes()
        _, el = mesh.getElementsByType(2)
        idx = np.full(tags.max().item() + 1, -1)
        for i, j in node_map.items():
            idx[mesh.getNodes(0, i)[0]] = j
        new = idx[tags] < 0
        y, dep, _ = coords.reshape(-1, 3)[new].T
        extra = xyz(se + np.outer(y / length, ne - se)) * (R - dep[:, None])
        idx[tags[new]] = len(points) + np.arange(len(extra))
        panel = idx[el].reshape(-1, 3)
        if boundary_set(panel) != set(map(tuple, edges)):
            raise ValueError("wall mismatch")
        groups[key] = [rows[~sel], panel]
        refs.extend(extra)
        return np.vstack([points, extra])
    finally:
        gmsh.finalize()


def network():
    from collections import defaultdict

    n = len(top)
    # Keep the existing global point order for cached fills. Each horizon
    # has one index map covering both the incoming and subducted parts.
    stack = np.stack([top, plate[1], plate[2], cap, *plate, top * (1 - 1000 / R)])
    ref = stack.copy()
    ref[6] = raw_b
    ids = np.arange(8 * n).reshape(8, n)
    ids[3, seam] = ids[0, seam]
    contact = np.linalg.norm(cap - sl_top, axis=1) < 1e-7
    ids[4, contact] = ids[3, contact]
    ocean_nodes = np.unique(ocean_faces)
    ids[4:7, ocean_nodes] = ids[:3, ocean_nodes]
    horizon = ids[4:7, plate_faces]
    incoming = horizon[:, ocean_side]
    subducted = horizon[:, ~ocean_side]
    pts = list(stack.reshape(-1, 3))
    refs = list(ref.reshape(-1, 3))
    exterior = {tuple(e) for e in boundary_edges(faces)}
    trench = {tuple(e) for e in np.sort(trench_edges, axis=1)}
    ocwall = boundary_set(ocean_faces)
    slwall = boundary_set(slab_faces)
    sides = defaultdict(list)
    for k, patch, a, b in [
        (1, ocean_faces, 0, 1),
        (2, ocean_faces, 1, 2),
        (3, slab_faces, 4, 5),
        (4, slab_faces, 5, 6),
        (5, upper_faces, 0, 3),
    ]:
        for e in boundary_edges(patch):
            sides[tuple(e)].append((k, a, b))
    for e in exterior:
        if e in ocwall:
            sides[e].append((6, 2, 7))
        elif e in slwall:
            sides[e].extend([(6, 3, 4), (6, 6, 7)])
        else:
            sides[e].append((6, 3, 7))
    # Discretise the vertical junctions before triangulating the side panels.
    layers = defaultdict(set)
    h = {}
    for (i, j), panels in sides.items():
        length = np.linalg.norm(top[j] - top[i])
        for v in (i, j):
            h[v] = min(h.get(v, 80), length)
            for _, a, b in panels:
                layers[v].update((ids[a, v], ids[b, v]))
    columns = {}
    for v, lev in layers.items():
        # At steep contacts the LAB can be shallower than its paired Moho
        # vertex. Use the geological layer order, even for an overturned end.
        ordered = (
            (uv[v, 0] > 0.99999 or (uv[v, 0] > 0.85 and roof[v] > 250))
            and v in slab_ids
            and v not in seam
        )
        order = sorted(lev) if ordered else sorted(lev, key=lambda i: -np.linalg.norm(pts[i]))
        col = [order[0]]
        for a, b in zip(order, order[1:]):
            length = np.linalg.norm(pts[a] - pts[b])
            step = max(h[v], 4)
            if a // n in (2, 6) or (a // n == 3 and b // n == 7):
                step = max(step, 9)
            for m in np.linspace(0, 1, max(1, round(length / step)) + 1)[1:-1]:
                col.append(len(pts))
                pts.append((1 - m) * pts[a] + m * pts[b])
                refs.append((1 - m) * refs[a] + m * refs[b])
            col.append(b)
        columns[v] = col
    points = np.array(pts)

    def column(v, a, b):
        col = columns[v]
        first, last = [col.index(ids[k, v]) for k in (a, b)]
        if first > last:
            raise ValueError(f"Reversed levels {v} {a} {b}")
        return col[first : last + 1]

    def bridge(i, j, a, b):
        left, right = column(i, a, b), column(j, a, b)
        u = v = 0
        while u + 1 < len(left) or v + 1 < len(right):
            l, g = left[u], right[v]
            if v + 1 == len(right) or (
                u + 1 < len(left)
                and np.linalg.norm(points[left[u + 1]] - points[g])
                <= np.linalg.norm(points[right[v + 1]] - points[l])
            ):
                u += 1
                yield (l, g, left[u])
            else:
                v += 1
                yield (l, g, right[v])

    groups = defaultdict(list)

    def put(key, f):
        if len(f):
            groups[key].append(np.asarray(f, int))

    put(("Upper", 1, 0), incoming[0])
    put(("Upper", 5, 0), upper_faces)
    put(("Lower", 6, 0), ids[7, faces])
    put(("OceanicMoho", 1, 2), incoming[1])
    put(("OceanicLAB", 2, 6), incoming[2])
    put(("SlabMoho", 3, 4), subducted[1])
    put(("SlabMantleContact", 4, 6), subducted[2])
    joined = contact[slab_faces].all(1)
    put(("Megathrust", 3, 5), subducted[0, joined])
    put(("SlabCrustMantleContact", 3, 6), subducted[0, ~joined])
    shared = set(map(tuple, slab_faces[joined]))
    put(("UpperPlateBase", 5, 6), ids[3, [list(f) for f in upper_faces if tuple(f) not in shared]])
    for (i, j), panels in sides.items():
        mid = uv[[i, j]].mean(0)
        side = ("West", "South", "East", "North")[np.argmin(np.r_[mid, 1 - mid])]
        for k, a, b in panels:
            if (i, j) in exterior:
                key = (side, k, 0)
            elif (i, j) in trench:
                if k >= 3:
                    continue
                key = ("CrustJoin", 1, 3) if k == 1 else ("LithosphereJoin", 2, 4)
            else:
                key = ("SlabCrustMantleContact", 3, 6) if k == 3 else ("SlabMantleContact", 4, 6)
            put(key, list(bridge(i, j, a, b)))
    points = east_mantle(points, refs, groups)
    f = np.vstack([np.vstack(g) for g in groups.values()])
    codes = np.repeat(np.arange(len(groups)), [sum(map(len, g)) for g in groups.values()])
    keep, inv = np.unique(f, return_inverse=True)
    renumber = np.full(len(points), -1)
    renumber[keep] = np.arange(len(keep))
    rim = np.array(sorted(slwall - trench))
    curves = {
        "SundaTrench": renumber[trench_edges],
        "SlabEdge": renumber[ids[4, rim]],
        "SlabTip": renumber[ids[6, rim]],
    }
    return points[keep], np.asarray(refs)[keep], inv.reshape(-1, 3), list(groups), codes, curves


def check_shells(f, pairs):
    result = {}
    for k in range(1, 7):
        ff = f[(pairs == k).any(1)]
        e = np.sort(ff[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        _, count = np.unique(e, axis=0, return_counts=True)
        result[str(k)] = {
            "faces": len(ff),
            "open": int((count == 1).sum()),
            "nonmanifold": int((count > 2).sum()),
        }
    return result


points, reference, tri, groups, codes, curves = network()
pairs = np.array([k[1:] for k in groups])[codes]
names = np.array([k[0] for k in groups])[codes]
shell_stats = check_shells(tri, pairs)


def sj(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    u, v, w = [np.linalg.norm(x, axis=1) for x in (a - b, b - c, c - a)]
    return (
        2
        / np.sqrt(3)
        * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        / np.maximum.reduce([u * v, v * w, u * w])
    )


q = sj(points, tri)
report(
    "04_network",
    shells=shell_stats,
    minimum=float(q.min()),
    defects={
        str(name): int((names[q <= 0.2] == name).sum()) for name in np.unique(names[q <= 0.2])
    },
)
np.savez(
    out / "04_network.npz",
    points=points,
    reference=reference,
    tri=tri,
    groups=groups,
    codes=codes,
    pairs=pairs,
    names=names,
    **curves,
)

# %% 5. Check thickness and test MMGS on failing patches with protected rims.
if str(root / "meshing_scripts") in sys.path:
    import _model1_adaptive as adaptive
    from _model1_checkpoint import checkpoint
else:
    from meshing_scripts import _model1_adaptive as adaptive
    from meshing_scripts._model1_checkpoint import checkpoint


def sizing():
    # Pair profiles before measuring thickness. Keep both edge lengths for comparison.
    layers = [
        ("crust", ocean_faces, top, oc_m),
        ("lithosphere", ocean_faces, oc_m, oc_b),
        ("slab_crust", slab_faces, sl_top, sl_m),
        ("slab_mantle", slab_faces, sl_m, sl_b),
        ("upper_plate", upper_faces, top, cap),
    ]
    result = {}
    for name, f, a, b in layers:
        distance = np.linalg.norm(a - b, axis=1)
        width = distance[f].mean(1)
        longest = np.maximum.reduce(
            [np.linalg.norm(x[f] - x[f[:, [1, 2, 0]]], axis=2).max(1) for x in (a, b)]
        )
        result[name] = dict(
            minimum_mean_thickness_km=float(width.min()),
            long_edges=int((longest > 2 * width).sum()),
        )
    report("05_sizing", **result)


sizing()


def mmgs_trials():
    # Independent remeshes are comparisons only. A shared rim must stay conforming.
    trials = {}
    for k, (name, left, right) in enumerate(groups):
        m = codes == k
        if (q[m] > 0.2).all():
            continue
        idx, inv = np.unique(tri[m], return_inverse=True)
        f = inv.reshape(-1, 3)
        x = points[idx]
        size = np.full(len(x), np.inf)
        edges = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        d = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
        np.minimum.at(size, edges, d[:, None])
        result = adaptive.mmg("mmgs", x, f, None, out, "mmgs" + str(k), np.clip(size, 4, 42))
        key = f"{name}_{left}"
        trials[key] = None if result is None else quality(poly(*result))
    report("05_mmgs", **trials)


mmgs_trials()

# %% 6. Refine the worst surface triangles across all incident material patches.
# Thin strips require splitting both long sides. Test new diagonals only within a patch.
import vtk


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


from scipy.optimize import minimize


def split_long(p, ref, f, tags, curves):
    q = sj(p, f)
    a = f[q <= 0.2]
    length = np.linalg.norm(p[a] - p[a[:, [1, 2, 0]]], axis=2)
    marked = np.unique(
        np.sort(a[:, [[0, 1], [1, 2], [2, 0]]][length > length.max(1)[:, None] * 0.57], axis=1),
        axis=0,
    )
    # Inherit an edge label through every subdivision, including shared rims.
    additions = {tuple(edge): len(p) + i for i, edge in enumerate(marked)}
    for name, path in curves.items():
        children = []
        for u, v in path:
            m = additions.get(tuple(sorted((u, v))))
            children.extend([(u, v)] if m is None else [(u, m), (m, v)])
        curves[name] = np.asarray(children)
    mask = np.isin(f, marked).sum(1) >= 2
    rows = {i: tuple(row) for i, row in enumerate(f[mask])}
    kinds = dict(enumerate(tags[mask]))
    from collections import defaultdict

    around = defaultdict(set)
    for i, row in rows.items():
        for v in row:
            around[v].add(i)
    counter = len(rows)
    for m, (u, v) in enumerate(marked, start=len(p)):
        for i in list(around[u] & around[v]):
            old = rows.pop(i)
            for w in old:
                around[w].remove(i)
            for w in (u, v):
                new = tuple(m if vert == w else vert for vert in old)
                rows[counter] = new
                kinds[counter] = kinds[i]
                for h in new:
                    around[h].add(counter)
                counter += 1
    new = np.vstack([f[~mask], list(rows.values())])
    groups = np.r_[tags[~mask], [kinds[i] for i in rows]]
    return np.vstack([p, p[marked].mean(1)]), np.vstack([ref, ref[marked].mean(1)]), new, groups


def east_fit(points):
    # The reconstructed east wing has steep, widely spaced facets. Give it
    # more of the existing 1 km repair budget while retaining the west limit.
    return np.degrees(np.arctan2(points[:, 1], points[:, 0])) > 116


def swap(p, f, tags, curves):
    q = sj(p, f)
    hot = np.unique(f[q <= 0.21])
    idx = np.flatnonzero(np.isin(f, hot).sum(1) >= 2)
    g = f[idx]
    ed = np.sort(g[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys = ed[:, 0] * len(p) + ed[:, 1]
    order = np.argsort(keys)
    pos = np.flatnonzero(np.diff(keys[order]) == 0)
    u, v = order[pos], order[pos + 1]
    a, b = ed[u].T
    c, d = g[u // 3, (u + 2) % 3], g[v // 3, (v + 2) % 3]
    i, j = idx[u // 3], idx[v // 3]
    trials = np.stack([a, c, d, b, c, d], axis=1).reshape(-1, 3)
    score = sj(p, trials).reshape(-1, 2).min(1)
    prev = np.minimum(q[i], q[j])
    old = p[b] - p[a]
    other = p[d] - p[c]
    cross = np.cross(old, other)
    dist = p[c] - p[a]
    scale = (cross * cross).sum(1) + 1.0e-24
    r = (np.cross(dist, other) * cross).sum(1) / scale
    s = (np.cross(dist, old) * cross).sum(1) / scale
    height = abs((dist * cross).sum(1)) / np.sqrt(scale)
    valid = (
        (tags[i] == tags[j])
        & (score > prev + 1e-6)
        & (prev <= 0.205)
        & (
            height
            < np.where(
                tags[i] == lab_tag,
                np.where(east_fit(p[a]), 0.45, 0.03),
                np.where(tags[i] == upper_base_tag, 0.7, 1.4),
            )
        )
        & (r > 0)
        & (r < 1)
        & (s > 0)
        & (s < 1)
    )
    valid &= ~np.isin(np.minimum(c, d) * len(p) + np.maximum(c, d), keys)
    protected = np.sort(np.vstack(list(curves.values())), axis=1)
    valid &= ~np.isin(a * len(p) + b, protected[:, 0] * len(p) + protected[:, 1])
    used = np.zeros(len(f), bool)
    for k in np.argsort(np.where(valid, prev, 2)):
        if not valid[k]:
            break
        if used[i[k]] or used[j[k]]:
            continue
        f[i[k]], f[j[k]] = trials[2 * k], trials[2 * k + 1]
        used[[i[k], j[k]]] = True
    return used.sum() // 2


def fit(p, ref, f, locked, tags, limit_tip=None, moving=None, bends=None):
    score = sj(p, f)
    if moving is None:
        moving = np.unique(f[score <= 0.205])
        if limit_tip is not None:
            moving = np.unique(f[np.isin(f, moving).any(1)])
    moving = np.setdiff1d(moving, locked)
    if not len(moving):
        return p
    idx = np.full(len(p), len(moving))
    idx[moving] = np.arange(len(moving))
    g = f[np.isin(f, moving).any(1)]
    local = idx[g]
    start = p.copy()
    start[moving] = ref[moving]
    normals = np.cross(p[g[:, 1]] - p[g[:, 0]], p[g[:, 2]] - p[g[:, 0]])
    limit = np.where(
        np.isin(moving, np.unique(f[tags == lab_tag])),
        np.where(east_fit(p[moving]), 0.98, 0.35),
        0.9999,
    )[:, None]
    if limit_tip is not None:
        limit = limit_tip[moving, None]
    wall = np.isin(tags, wall_tags)
    idxwall = np.flatnonzero(np.isin(moving, f[wall]))
    normals_wall = np.zeros_like(p)
    if len(idxwall):
        a, b, c = p[f[wall]].transpose(1, 0, 2)
        normalsw = np.cross(b - a, c - a)
        normalsw /= np.linalg.norm(normalsw, axis=1, keepdims=True)
        normalsw[normalsw[:, 0] < 0] *= -1
        np.add.at(normals_wall, f[wall], normalsw[:, None, :])
    vec = normals_wall[moving[idxwall]]
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)

    def tangent(w):
        w = w.copy()
        w[idxwall] -= vec * (vec * w[idxwall]).sum(1, keepdims=True)
        return w

    def project(z):
        w = tangent(z.reshape(-1, 3))
        length = np.maximum(1.0, np.linalg.norm(w, axis=1, keepdims=True) / limit)
        return w / length, length

    def loss(z):
        w, length = project(z)
        points = start[g] + np.vstack([w, np.zeros(3)])[local]
        e = points[:, [1, 2, 0]] - points
        mag = np.linalg.norm(e, axis=2)
        v = e / mag[:, :, None]
        # Signed corner sines prevent a low-quality patch from folding over.
        normal = np.cross(v[:, 0], v[:, 1])
        signed = (normal * normals).sum(1)
        score = np.linalg.norm(np.cross(v, -v[:, [2, 0, 1]]), axis=2) * np.sign(signed[:, None])
        i, j = np.where(score < 0.215 * np.sqrt(0.75))
        a = v[i, j]
        b = -v[i, j - 1]
        co = score[i, j]
        gap = co - 0.215 * np.sqrt(0.75)
        axis = np.cross(a, b) / (co[:, None] + 1e-22)
        da = gap[:, None] * (np.cross(b, axis) - co[:, None] * a) / mag[i, j, None]
        db = gap[:, None] * (np.cross(axis, a) - co[:, None] * b) / mag[i, j - 1, None]
        grad = np.zeros((len(moving) + 1, 3))
        np.add.at(grad, local[i, (j + 1) % 3], da)
        np.add.at(grad, local[i, j - 1], db)
        np.add.at(grad, local[i, j], -da - db)
        penalty = 0.0
        if bends is not None:
            pos = start[bends] + np.vstack([w, np.zeros(3)])[idx[bends]]
            left, right = pos[:, 0] - pos[:, 1], pos[:, 2] - pos[:, 1]
            l = np.linalg.norm(left, axis=1, keepdims=True)
            r = np.linalg.norm(right, axis=1, keepdims=True)
            a, b = left / l, right / r
            cos = (a * b).sum(1, keepdims=True)
            gap_turn = np.maximum(0, cos + np.cos(np.radians(26)))
            dl = np.maximum(l - (tip_spacing_km - 0.01), 0)
            dr = np.maximum(r - (tip_spacing_km - 0.01), 0)
            penalty = 0.015 * (gap_turn**2).sum() + 0.25 * (dl**2 + dr**2).sum()
            da = 0.03 * gap_turn * (b - cos * a) / l + 0.5 * dl * a
            db = 0.03 * gap_turn * (a - cos * b) / r + 0.5 * dr * b
            np.add.at(grad, idx[bends[:, 0]], da)
            np.add.at(grad, idx[bends[:, 1]], -da - db)
            np.add.at(grad, idx[bends[:, 2]], db)
        u = w / limit
        gr = grad[:-1]
        gr = (gr - np.where(length > 1, u * (gr * u).sum(1, keepdims=True), 0)) / length
        return penalty + 0.5 * (gap @ gap + 1e-11 * (z @ z)), tangent(gr).ravel() + 1e-11 * z

    sol = minimize(
        loss,
        (p[moving] - ref[moving]).ravel(),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=160, gtol=1e-11, ftol=1e-14),
    )
    ans = start.copy()
    ans[moving] += project(sol.x)[0]
    return ans


def refine(points, reference, tri, codes, groups, curves):
    p, ref, f, c = points.copy(), reference.copy(), tri.copy(), codes.copy()
    group_names = np.asarray([row[0] for row in groups])
    fixed = np.unique(f[np.asarray([int(row[2]) == 0 for row in groups])[c]])
    history = []
    for step in range(12):
        for _ in range(12):
            if not swap(p, f, c, curves):
                break
        p = fit(p, ref, f, fixed, c)
        q = sj(p, f)
        history.append(dict(step=step, minimum=float(q.min()), failed=int((q <= 0.2).sum())))
        print("Surface", history[-1])
        if q.min() > 0.2:
            break
        if step < 11:
            p, ref, f, c = split_long(p, ref, f, c, curves)
    # Snap newly inserted side nodes to the union of the wall's material patches.
    for k in ["East", "West"]:
        rows = tri[group_names[codes] == k]
        m = poly(points, rows)
        nodes = np.unique(f[group_names[c] == k])
        nodes = nodes[nodes >= len(points)]
        if len(nodes):
            _, new = m.find_closest_cell(p[nodes], return_closest_point=True)
            p[nodes] = new
    np.testing.assert_array_equal(p[fixed], points[fixed])
    edge = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys = edge[:, 0] * len(p) + edge[:, 1]
    for path in curves.values():
        a, b = np.sort(path, axis=1).T
        assert np.isin(a * len(p) + b, keys).all()
    return p, ref, f, c, history


def geometric_error(x, f, tags, y, g, codes):
    # Check vertices and interiors in both directions within each named patch.
    errors = {}
    for k in np.unique(codes):

        def error(a, t, b, u):
            pts = a[t]
            dst = poly(b, u)
            query = np.vstack(
                [a[np.unique(t)], pts.mean(1), ((pts + pts[:, [1, 2, 0]]) / 2).reshape(-1, 3)]
            )
            _, close = dst.find_closest_cell(query, return_closest_point=True)
            return np.linalg.norm(query - close, axis=1).max()

        old = f[tags == k]
        new = g[codes == k]
        if np.array_equal(np.sort(old, axis=0), np.sort(new, axis=0)) and np.array_equal(
            x[old], y[new]
        ):
            continue
        errors[str(k)] = float(max(error(x, old, y, new), error(y, new, x, old)))
    return errors


lab_tag = groups.index(("SlabMantleContact", 4, 6))
upper_base_tag = groups.index(("UpperPlateBase", 5, 6))
wall_tags = [
    i for i, (side, mat, _) in enumerate(groups) if side in ("East", "West") and mat in (3, 4, 5, 6)
]
p, ref, f, c, history = refine(points, reference, tri, codes, groups, curves)


# %% Round the deep termination after the shared interfaces pass their first repair.
def red_green(p, ref, f, tags, curves, marked):
    # If a transition would create a sliver, split all three sides instead.
    from collections import defaultdict

    adj = defaultdict(list)
    local = np.flatnonzero(np.isin(f, marked).any(1))
    for i in local:
        for edge in zip(f[i], f[i, [1, 2, 0]]):
            adj[tuple(sorted(edge))].append(i)
    edges = set(map(tuple, marked))
    while True:
        touched = sorted({i for edge in edges for i in adj[edge]})
        if not touched:
            raise ValueError("Tip edges missing from surface network")
        ids = np.array(sorted(edges))
        lookup = {tuple(row): k + len(p) for k, row in enumerate(ids)}
        xyz = np.vstack((p, p[ids].mean(1)))
        new = []
        parent = []
        for i in touched:
            a, b, c = f[i]
            u, v, w = [lookup.get(tuple(sorted(pair))) for pair in [(a, b), (b, c), (c, a)]]
            if u and v and w:
                children = [(a, u, w), (b, v, u), (c, w, v), (u, v, w)]
            else:
                while not u or w:
                    a, b, c = b, c, a
                    u, v, w = v, w, u
                if not v:
                    children = [(a, u, c), (u, b, c)]
                elif np.linalg.norm(xyz[u] - xyz[c]) < np.linalg.norm(xyz[a] - xyz[v]):
                    children = [(a, u, c), (u, v, c), (u, b, v)]
                else:
                    children = [(a, u, v), (a, v, c), (u, b, v)]
            new.extend(children)
            parent.extend([i] * len(children))
        new = np.array(new)
        parent = np.array(parent)
        bad = np.unique(parent[sj(xyz, new) <= 0.2000001])
        if not len(bad):
            break
        extra = (
            set(map(tuple, np.sort(f[bad][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)))
            - edges
        )
        if not extra:
            raise ValueError("Invalid parent")
        outside = np.setdiff1d(np.flatnonzero(np.isin(f, list(extra)).any(1)), local)
        for i in outside:
            for edge in zip(f[i], f[i, [1, 2, 0]]):
                adj[tuple(sorted(edge))].append(i)
        local = np.r_[local, outside]
        edges.update(extra)
    keep = np.ones(len(f), bool)
    keep[touched] = False
    for name, path in curves.items():
        children = []
        for a, b in path:
            m = lookup.get(tuple(sorted((a, b))))
            children.extend([(a, m), (m, b)] if m else [(a, b)])
        curves[name] = np.array(children)
    return (
        xyz,
        np.vstack((ref, ref[ids].mean(1))),
        np.vstack((f[keep], new)),
        np.r_[tags[keep], tags[parent]],
    )


def tip_path(points, edges, exterior):
    from collections import defaultdict

    adj = defaultdict(list)
    depth = R - np.linalg.norm(points, axis=1)
    for i, j in edges[~np.isin(edges, exterior).all(1)]:
        adj[i].append(j)
        adj[j].append(i)
    # Follow the deepest continuous branch to its 300 km transitions or side walls.
    i = max(adj, key=lambda v: depth[v])

    def walk(j):
        path = [i, j]
        while len(adj[path[-1]]) == 2 and depth[path[-1]] > 300:
            if len(path) > len(adj):
                raise ValueError("Closed deep tip")
            path.append(next(k for k in adj[path[-1]] if k != path[-2]))
        return path

    if len(adj[i]) == 1:
        return np.array(walk(adj[i][0]))
    a, b = map(walk, adj[i])
    return np.array(a[::-1] + b[1:])


def tip_stats(p, path):
    u = np.diff(p[path], axis=0)
    h = np.linalg.norm(u, axis=1)
    v = u / h[:, None]
    turn = np.degrees(np.arccos(np.clip((v[1:] * v[:-1]).sum(1), -1, 1)))
    return dict(
        edges=len(u),
        median_km=float(np.median(h)),
        longest_km=float(h.max()),
        max_turn=float(turn.max()),
        sharp=int((turn > 45).sum()),
    )


def tip_refine(p, ref, f, tags, curves):
    exterior = np.unique(f[np.array([int(row[2]) == 0 for row in groups])[tags]])
    keys = ("SlabEdge", "MohoEdge", "SlabTip")
    paths = [tip_path(p, curves[k], exterior) for k in keys]
    before = {k: tip_stats(p, path) for k, path in zip(keys, paths)}
    for key, path in zip(keys, paths):
        curves["Deep" + key] = np.column_stack((path[:-1], path[1:]))
    for step in range(10):
        marked = []
        for key in keys:
            edge = curves["Deep" + key]
            length = np.linalg.norm(p[edge[:, 0]] - p[edge[:, 1]], axis=1)
            marked.extend(edge[length > tip_spacing_km])
        if not marked:
            break
        p, ref, f, tags = red_green(p, ref, f, tags, curves, np.unique(np.sort(marked), axis=0))
        print("Tip refinement", step, len(marked), "edges", len(f), "faces")

    fixed = np.unique(f[np.array([int(row[2]) == 0 for row in groups])[tags]])
    raw = p.copy()
    # Round each 3D corner with a tangent quadratic Bezier segment.
    # Its midpoint offset is bounded by 3.88 / 4 km before clipping to
    # the remaining displacement budget at each vertex.
    after = []
    for k, path in zip(keys, paths):
        chain = curves["Deep" + k]
        ids = np.r_[chain[:, 0], chain[-1, 1]]
        x = raw[ids]
        arc = np.r_[0, np.linalg.norm(np.diff(x, axis=0), axis=1).cumsum()]
        delta = np.zeros_like(x)
        at = dict(zip(ids, range(len(ids))))
        for a, b, h in zip(path, path[1:], path[2:]):
            u, v = raw[a] - raw[b], raw[h] - raw[b]
            l, r = np.linalg.norm(u), np.linalg.norm(v)
            direction = u / l + v / r
            length = min(0.45 * min(l, r), 3.88 / max(np.linalg.norm(direction), 1e-6))
            dist = np.abs(arc - arc[at[b]])
            delta += np.maximum(length - dist[:, None], 0) ** 2 / (4 * length) * direction
        delta[np.isin(ids, fixed)] = 0
        delta[[0, -1]] = 0
        scale = np.maximum(0.000001, 0.9999 - np.linalg.norm(ref[ids] - raw[ids], axis=1))
        delta *= np.minimum(1, scale / np.maximum(1e-10, np.linalg.norm(delta, axis=1)))[:, None]
        p[ids] += delta
        after.append(ids)

    delta = p - raw
    active = np.flatnonzero(np.linalg.norm(delta, axis=1) > 0)
    lock = np.unique(np.r_[fixed, np.concatenate(after)])
    local = cKDTree(raw[active]).query(raw, distance_upper_bound=20)[0] < 20
    select = local[f].any(1)
    area = f[select]
    limit_tip = np.minimum(0.55, np.maximum(0.000001, 0.9999 - np.linalg.norm(raw - ref, axis=1)))

    lock = np.union1d(lock, np.flatnonzero(~local))
    for step in range(6):
        p = fit(p, raw, area, lock, tags[select], limit_tip)
        q = sj(p, f)
        cross = intersecting(p, area)
        bad = np.unique(np.r_[area[cross].ravel(), f[q <= 0.2].ravel()])
        print("Tip fit", len(cross), "crossings", q.min(), "minimum", len(bad), "vertices")
        if not len(bad):
            break
        if len(cross):
            ids = np.unique(area[cross])
            p[ids] = raw[ids]
            lock = np.union1d(lock, ids)
        if step > 1:
            near = np.unique(f[np.isin(f, bad).any(1)])
            p[near] = raw[near] + 0.65 * (p[near] - raw[near])
    for step in range(40):
        q = sj(p, area)
        if q.min() > 0.2:
            break
        bad = np.unique(area[q <= 0.2])
        p[bad] = raw[bad] + 0.55 * (p[bad] - raw[bad])

    p = polish_tip(p, raw, ref, f, tags, fixed, after)
    np.testing.assert_array_equal(p[fixed], raw[fixed])
    change = float(np.linalg.norm(p - raw, axis=1).max())
    refined = {k: tip_stats(p, path) for k, path in zip(keys, after)}
    report("06_tip", before=before, after=refined, maximum_move_km=change)
    if change > 1 or any(
        a["longest_km"] > tip_spacing_km or a["max_turn"] > 30 for a in refined.values()
    ):
        raise ValueError("Deep tip exceeded spacing, turn or movement limit")
    np.savez(
        out / "06_tip_curves.npz",
        **{k: p[path] for k, path in zip(keys, after)},
        **{"old_" + k: raw[path] for k, path in zip(keys, paths)},
    )
    return p, ref, f, tags


def polish_tip(p, raw, ref, f, tags, fixed, after):
    # Optimise only the remaining tight bends and their incident triangles.
    bends = np.vstack([np.lib.stride_tricks.sliding_window_view(path, 3) for path in after])
    limit = np.maximum(0.000001, 0.9999 - np.linalg.norm(raw - ref, axis=1))
    for step in range(4):
        v = p[bends[:, [0, 2]]] - p[bends[:, 1, None]]
        length = np.linalg.norm(v, axis=2)
        dot = np.sum(v[:, 0] * v[:, 1], axis=1) / length.prod(1)
        hot = bends[(dot > -np.cos(np.radians(28))) | (length.max(1) > tip_spacing_km)]
        low = f[sj(p, f) <= 0.2]
        near = np.unique(np.r_[hot.ravel(), low.ravel()])
        print("Tip bends", len(hot), "poor faces", len(low))
        if not len(near):
            break
        moving = np.unique(f[np.isin(f, near).any(1)])
        active = np.isin(f, moving).any(1)
        turns = bends[np.isin(bends, moving).any(1)]
        p = fit(p, raw, f[active], fixed, tags[active], limit, moving, turns)

    return p


curves["MohoEdge"] = boundary_edges(f[c == groups.index(("SlabMoho", 3, 4))])
p, ref, f, c = tip_refine(p, ref, f, c, curves)
del curves["MohoEdge"]  # Only the deep part is a separate geological label.


def object_labels(f, c, groups):
    names = np.array([row[0] for row in groups])[c]
    pairs = np.array([row[1:] for row in groups], int)[c]
    masks = {k: names == k for k in np.unique(names)}
    masks["OceanicCrustTop"] = masks["OceanicPlate"] = masks["Upper"] & (pairs[:, 0] == 1)
    masks["UpperPlateTop"] = masks["UpperPlate"] = masks["Upper"] & (pairs[:, 0] == 5)
    masks["OceanicCrustBottom"] = masks["OceanicMoho"]
    masks["OceanicLithosphereBottom"] = masks["OceanicLAB"]
    masks["UpperPlateBottom"] = masks["UpperPlateBase"] | masks["Megathrust"]
    masks["SlabCrustBottom"] = masks["SlabMoho"]
    masks["SlabCrustTop"] = masks["Megathrust"] | masks["SlabCrustMantleContact"]
    masks["SlabLithosphereBottom"] = masks["SlabMantleContact"]
    return pairs, masks


pairs_new, masks = object_labels(f, c, groups)


# Separate each horizon from the lateral contact sharing its material pair.
def largest_without_rim(mask, edge):
    ff = f[mask]
    links = np.sort(ff[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    rim = np.sort(edge, axis=1)
    keep = ~np.isin(links[:, 0] * len(p) + links[:, 1], rim[:, 0] * len(p) + rim[:, 1])
    _, inv = np.unique(links[keep], axis=0, return_inverse=True)
    incidence = csr_matrix(
        (np.ones(keep.sum()), (np.repeat(np.arange(len(ff)), 3)[keep], inv.ravel())),
        shape=(len(ff), int(inv.max() + 1)),
    )
    _, lab = connected_components(incidence @ incidence.T, directed=False)
    result = mask.copy()
    result[mask] = lab == np.bincount(lab).argmax()
    return result


for name, edge in (("SlabCrustTop", "SlabEdge"), ("SlabLithosphereBottom", "SlabTip")):
    masks[name] = largest_without_rim(masks[name], curves[edge])
for name, (incoming_label, slab_label) in plate_pairs.items():
    masks[name] = masks[incoming_label] | masks[slab_label]
skin = pv.PolyData.from_regular_faces(p, f)
for key, values in masks.items():
    skin.cell_data[key] = values.astype(np.uint8)
skin.cell_data["scaled_jacobian"] = sj(p, f)
skin.point_data["DisplacementKm"] = np.linalg.norm(p - ref, axis=1)
squality = quality(skin)
np.testing.assert_allclose(
    skin["scaled_jacobian"], skin.cell_quality("scaled_jacobian")["scaled_jacobian"], atol=1e-10
)
stats = check_shells(f, pairs_new)
crossings = intersecting(p, f)
errors = geometric_error(reference, tri, codes, p, f, c)
report(
    "06_surfaces",
    quality=squality,
    history=history,
    shells=stats,
    intersections=len(crossings),
    sampled_errors_km=errors,
    curve_edges={key: len(e) for key, e in curves.items()},
)
if (
    squality["failed"]
    or len(crossings)
    or max(errors.values(), default=0) > 1
    or skin["DisplacementKm"].max() > 1
    or any(v["open"] or v["nonmanifold"] for v in stats.values())
):
    raise RuntimeError("Surface checks failed. See 06_surfaces.json")
np.savez(out / "05_selected.npz", p=p, f=f, c=c)
np.savez(out / "06_curves.npz", **curves)
skin.save(out / "06_interfaces.vtp")
view(
    "06_interfaces",
    "Slab Moho    /    scaled Jacobian",
    [
        (
            skin.extract_cells(masks["SlabMoho"]),
            dict(scalars="scaled_jacobian", cmap="viridis", clim=(0.2, 1), lighting=False),
        ),
        (line, dict(color="firebrick", line_width=3)),
    ],
    True,
)


# %% Inspect the actual 3D termination and the sharpest original bend.
def view_tip(skin):
    directory = out / "deep_tip"
    directory.mkdir(exist_ok=True)
    data = np.load(out / "06_tip_curves.npz")
    plot = pv.Plotter(shape=(1, 2), window_size=(1600, 720), border=False)
    plot.set_background("#f5f9fc")
    wall = (
        skin["SlabMantleContact"].astype(bool) & ~skin["SlabLithosphereBottom"].astype(bool)
    ) | (skin["SlabCrustMantleContact"].astype(bool) & ~skin["SlabCrustTop"].astype(bool))
    top = data["SlabEdge"]
    base = data["SlabTip"]
    # Exclude the lateral and shallow ends from the deep-tip view.
    cells = skin.regular_faces[wall]
    proximity = cKDTree(np.vstack([top, base, data["MohoEdge"]])).query(skin.points[cells].mean(1))[
        0
    ]
    tip = poly(skin.points, cells[proximity < 90])
    tip.cell_data["scaled_jacobian"] = skin["scaled_jacobian"][wall][proximity < 90]
    tip.save(directory / "end_surface.vtp")
    plot.add_mesh(tip, color="#b6cbd1", lighting=True, smooth_shading=False)
    for key, color in [("SlabEdge", "#086b83"), ("MohoEdge", "#c19022"), ("SlabTip", "#bd482c")]:
        curve = pv.lines_from_points(data[key])
        curve.save(directory / (key + ".vtp"))
        plot.add_mesh(curve, color=color, line_width=4, lighting=False)
    plot.add_text("Deep slab termination", font_size=18, color="#183449")
    center = top.mean(0)
    radial = center / np.linalg.norm(center)
    plot.camera_position = [center + np.array([0, 0, 6000]) + radial * 800, center, radial]
    plot.enable_parallel_projection()
    plot.reset_camera()
    plot.camera.zoom(1.2)
    plot.subplot(0, 1)
    plot.set_background("#f5f9fc")
    old = data["old_SlabTip"]
    tangents = np.diff(old, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    i = 1 + np.argmin((tangents[:-1] * tangents[1:]).sum(1))
    center = old[i]
    normal = np.cross(tangents[i - 1], tangents[i])
    normal /= np.linalg.norm(normal)
    line = base[np.linalg.norm(base - center, axis=1) < 9]
    plot.add_mesh(
        pv.lines_from_points(
            np.array([center - 8 * tangents[i - 1], center, center + 8 * tangents[i]])
        ),
        color="#687d8c",
        line_width=3,
        label="Original",
    )
    plot.add_mesh(pv.lines_from_points(line), color="#bd482c", line_width=5, label="Rounded")
    plot.add_mesh(pv.PolyData(line), color="#bd482c", point_size=10, render_points_as_spheres=True)
    plot.add_text(
        "Slab base    /    original and rounded", position=(24, 652), font_size=16, color="#183449"
    )
    plot.add_text("Original", position=(24, 64), font_size=14, color="#526376")
    plot.add_text("Rounded", position=(24, 24), font_size=14, color="#bd482c")
    mid = center + (tangents[i] - tangents[i - 1]) * 2.5
    plot.camera_position = [mid + normal * 60, mid, tangents[i] - tangents[i - 1]]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 7.5
    plot.reset_camera_clipping_range()
    plot.screenshot(directory / "tip.png")
    plot.trame.export_html(directory / "tip.html")
    if plot.notebook:
        from IPython.display import display, Image

        display(Image(filename=str(directory / "tip.png")))
    elif not plot.off_screen:
        plot.show()
    plot.close()


view_tip(skin)


# %% Compare the same archived UW2 samples with both triangulations.
def basal_section(old, skin, anchor, ocean, slab):
    # Cut the labelled meshes across the Indian margin. Project archive
    # samples within half an age-grid interval into the same vertical plane.
    up = anchor / np.linalg.norm(anchor)
    east = np.cross([0, 0, 1], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    center = anchor + 18 * up
    normal = -north
    plot = pv.Plotter(shape=(1, 2), window_size=(1800, 680), border=False)
    for col, mesh in enumerate((old, skin)):
        plot.subplot(0, col)
        plot.set_background("#f4f7fa")
        plot.add_text(
            ("Before", "With Indian mask")[col], position=(35, 599), font_size=22, color="#122f46"
        )
        for label, samples, color, caption, x in [
            ("OceanicLAB", ocean, "#b35921", "Incoming plate", 35),
            ("SlabLithosphereBottom", slab, "#006c86", "Slab base", 330),
        ]:
            section = mesh.extract_cells(mesh[label].astype(bool)).slice(
                normal=normal, origin=anchor
            )
            plot.add_mesh(section, color=color, line_width=5, lighting=False)
            offset = samples - anchor
            mask = (np.abs(offset @ normal) < 4.7) & (np.linalg.norm(offset, axis=1) < 65)
            dots = samples[mask] + (1 - offset[mask] @ normal)[:, None] * normal
            plot.add_mesh(pv.PolyData(dots), color=color, point_size=14, lighting=False)
            plot.add_text(caption, position=(x, 535), font_size=15, color=color)
        plot.add_text(
            "Dots show PhD samples    /    Lines show the mesh",
            position=(35, 28),
            font_size=13,
            color="#354657",
        )
        plot.add_mesh(
            pv.Line(center - 48 * east - 24 * up, center - 38 * east - 24 * up),
            color="#354657",
            line_width=4,
        )
        plot.add_text("10 km", position=(175, 109), font_size=11, color="#354657")
        plot.camera_position = [center + 500 * normal, center, up]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 40
        plot.reset_camera_clipping_range()
    plot.screenshot(out / "basal_section.png")
    plot.close()


def join_metrics(mesh, ocean, slab, trench):
    # Match incident triangles by their global edge IDs on the final surface.
    faces = mesh.regular_faces
    patches = [faces[mesh[key].astype(bool)] for key in ("OceanicLAB", "SlabLithosphereBottom")]
    edge_ids = []
    for patch in patches:
        edges = np.sort(patch[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        edge_ids.append(edges[:, 0] * mesh.n_points + edges[:, 1])
    shared, left, right = np.intersect1d(*edge_ids, return_indices=True)
    normals = []
    for patch, side in zip(patches, (left, right)):
        a, b, c = mesh.points[patch[side // 3]].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal *= np.sign((normal * a).sum(1))[:, None]
        normals.append(normal / np.linalg.norm(normal, axis=1)[:, None])
    angles = np.degrees(np.arccos(np.clip((normals[0] * normals[1]).sum(1), -1, 1)))
    result = dict(
        edges=len(shared),
        median_deg=float(np.median(angles)),
        p95_deg=float(np.percentile(angles, 95)),
        maximum_deg=float(angles.max()),
    )
    combined = poly(mesh.points, np.vstack(patches))
    for label, samples, patch in zip(("ocean", "slab"), (ocean, slab), patches):
        projected = samples * (R / np.linalg.norm(samples, axis=1))[:, None]
        local = samples[trench.query(projected)[0] <= 30]
        lat = np.degrees(np.arcsin(local[:, 2] / np.linalg.norm(local, axis=1)))
        north = lat > 19
        result[label] = dict(samples=len(local), northern_samples=int(north.sum()))
        for key, surface in [("label", poly(mesh.points, patch)), ("combined", combined)]:
            _, near = surface.find_closest_cell(local, return_closest_point=True)
            residual = np.linalg.norm(local - near, axis=1)
            result[label][key] = dict(
                north_p95_km=float(np.percentile(residual[north], 95)),
                north_maximum_km=float(residual[north].max()),
                median_km=float(np.median(residual)),
                p95_km=float(np.percentile(residual, 95)),
                maximum_km=float(residual.max()),
            )
    return result


def compare_slab_base(sample, ll, error, skin, ocean):
    with np.load(out / "03_inputs.npz") as inputs:
        trench = cKDTree(inputs["top"][inputs["seam"]])
    scores = {"Blended": join_metrics(skin, ocean, sample, trench)}
    previous = baseline / "06_interfaces.vtp"
    if not previous.exists():
        report("join_quality", **scores)
        print("Previous 2.5 km run unavailable. See 07_archive.json for absolute residuals.")
        return
    old = pv.read(previous)
    scores["Before"] = join_metrics(old, ocean, sample, trench)
    report("join_quality", **scores)
    prior = poly(old.points, old.regular_faces[old["SlabLithosphereBottom"].astype(bool)])
    _, old_near = prior.find_closest_cell(sample, return_closest_point=True)
    old_error = np.linalg.norm(old_near - sample, axis=1)
    # Cross the northern overlap where the archived age and slab bases diverge.
    i = cKDTree(ll).query([91.8, 21.6])[1]
    depth = R - np.linalg.norm(sample, axis=1)
    anchor = sample[i]
    basal_section(old, skin, anchor, ocean, sample)
    # View both sides of the lithospheric join at the same scale.
    radial = anchor / np.linalg.norm(anchor)
    east = np.cross([0.0, 0.0, 1.0], radial)
    east /= np.linalg.norm(east)
    north = np.cross(radial, east)
    look = 0.62 * east - north + 0.65 * radial
    center = anchor + radial * 16
    subset = np.linalg.norm(sample - anchor, axis=1) < 65
    cloud = pv.PolyData(sample)
    cloud["BeforeKm"] = old_error
    cloud["AfterKm"] = error
    cloud["DepthKm"] = depth
    cloud.save(out / "base_residuals.vtp")
    plot = pv.Plotter(shape=(1, 2), window_size=(1700, 800), border=False)
    metrics = {}
    for col, (name, mesh, q) in enumerate([("Before", old, old_error), ("Blended", skin, error)]):
        j = q.argmax()
        metrics[name] = dict(
            samples=len(q),
            original_site_km=float(q[i]),
            maximum_km=float(q[j]),
            peak_lon_lat=ll[j].tolist(),
            median_km=float(np.median(q)),
            p95_km=float(np.percentile(q, 95)),
            over_1km=int((q > 1).sum()),
            over_20km=int((q > 20).sum()),
            local_p95_km=float(np.percentile(q[subset], 95)),
        )
        plot.subplot(0, col)
        plot.set_background("#f4f7fa")
        for label, color, edge in [
            ("OceanicLAB", "#e7ad77", "#99582a"),
            ("SlabLithosphereBottom", "#68b1c4", "#316679"),
        ]:
            faces = mesh.regular_faces[mesh[label].astype(bool)]
            patch = faces[np.linalg.norm(mesh.points[faces].mean(1) - anchor, axis=1) < 60]
            plot.add_mesh(
                poly(mesh.points, patch),
                color=color,
                show_edges=True,
                edge_color=edge,
                lighting=False,
            )
        plot.add_text(
            ("Before", "With Indian mask")[col], position=(32, 715), font_size=23, color="#122f46"
        )
        plot.add_text(
            "Northern margin    /    21.6° N", position=(32, 672), font_size=13, color="#354657"
        )
        plot.add_text("Incoming plate", position=(32, 26), font_size=14, color="#99582a")
        plot.add_text("Slab base", position=(318, 26), font_size=14, color="#006c86")
        plot.camera_position = [center + look * 1500, center, radial]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 76
        plot.reset_camera_clipping_range()
    plot.link_views()
    plot.screenshot(out / "base_comparison.png")
    plot.trame.export_html(out / "base_comparison.html")
    if plot.notebook:
        from IPython.display import display, Image

        display(Image(filename=str(out / "base_comparison.png")))
    elif not plot.off_screen:
        plot.show()
    plot.close()
    # A corresponding column can move much farther than the nearest surface.
    # Report that separately from subsequent quality-repair displacements.
    changes = {}
    if (baseline / "03_inputs.npz").exists():
        with np.load(baseline / "03_inputs.npz") as old_inputs, np.load(
            out / "03_inputs.npz"
        ) as current:
            if np.array_equal(old_inputs["top"], current["top"]) and np.array_equal(
                old_inputs["slab_faces"], current["slab_faces"]
            ):
                ids = np.unique(current["slab_faces"])
                for layer in ["sl_top", "sl_m", "sl_b"]:
                    distance = np.linalg.norm(old_inputs[layer][ids] - current[layer][ids], axis=1)
                    changes[layer] = dict(
                        max_km=float(distance.max()), over_1km=int((distance > 1).sum())
                    )
    report(
        "base_comparison",
        site_lon_lat_depth=[*ll[i].tolist(), float(depth[i])],
        column_changes=changes,
        **metrics,
    )


# %% Compare the fitted interfaces with the independent UW2 point clouds.
# The archived cubed-sphere frame was rotated. Only undo it for this check.
def compare_archive(skin, source, corners, profile_count):
    files = {
        "OceanicMoho": "oc_crustal_surface",
        "OceanicLAB": "oc_litho_surface",
        "UpperPlateBottom": "up_plate_volume",
        "SlabCrustTop": "sum_5up_top_layer_surface",
        "SlabCrustBottom": "sum_crustal_volume",
        "SlabLithosphereBottom": "sum_litho_volume",
    }
    result = {}
    for label, file in files.items():
        skip = profile_count if file.startswith("sum_") and file.endswith("volume") else 0
        ll, depth = archive_points(file, skip)
        radius = R - depth
        sample = xyz(ll) * radius[:, None]
        if label == "UpperPlateBottom":
            sample, ll = sample[radius < R - 0.01], ll[radius < R - 0.01]
        surface = poly(skin.points, skin.regular_faces[skin[label].astype(bool)])
        _, near = surface.find_closest_cell(sample, return_closest_point=True)
        error = np.linalg.norm(near - sample, axis=1)
        if label == "OceanicLAB":
            ocean = sample
        if label == "SlabLithosphereBottom":
            compare_slab_base(sample, ll, error, skin, ocean)
        result[label] = dict(
            samples=len(error),
            over_1km=int((error > 1).sum()),
            peak_lon_lat=ll[error.argmax()].tolist(),
            median_km=float(np.median(error)),
            p95_km=float(np.percentile(error, 95)),
            maximum_km=float(error.max()),
        )
    report("07_archive", **result)
    return result


def export_surfaces(skin, curves):
    """Bundle the checked surfaces, curve connectivity and original mask classifications."""
    from zipfile import ZipFile, ZIP_DEFLATED

    final = skin.copy()
    faces = final.regular_faces
    incoming = final["OceanicLAB"].astype(bool)
    centers = final.points[faces[incoming]].mean(1)
    coords = np.degrees(
        np.c_[
            np.arctan2(centers[:, 1], centers[:, 0]),
            np.arcsin(centers[:, 2] / np.linalg.norm(centers, axis=1)),
        ]
    )
    for key, name in [("ind", "IndianContinent"), ("aus", "AustralianContinent")]:
        mask = np.zeros(len(faces), dtype=np.uint8)
        mask[incoming] = material_masks[key].contains_points(coords)
        final.cell_data[name] = mask
    final.save(out / "model1_surfaces.vtp")
    # Use the same point numbering for both VTK datasets, including subcurves.
    edges = np.unique(np.sort(np.vstack(list(curves.values())), axis=1), axis=0)
    wire = pv.PolyData(final.points, lines=np.c_[np.full(len(edges), 2), edges])
    keys = edges[:, 0] * final.n_points + edges[:, 1]
    for label, chain_edges in curves.items():
        a, b = np.sort(chain_edges, axis=1).T
        wire.cell_data[label] = np.isin(keys, a * final.n_points + b).astype(np.uint8)
        assert wire[label].sum() == len(chain_edges)
    wire.save(out / "model1_curves.vtp")
    files = [
        "model1_surfaces.vtp",
        "model1_curves.vtp",
        "06_curves.npz",
        "06_surfaces.json",
        "06_tip.json",
        "07_archive.json",
        "join_quality.json",
        "deep_tip/tip.html",
    ]
    if (baseline / "06_interfaces.vtp").exists():
        files.extend(
            [
                "base_comparison.html",
                "basal_section.png",
                "base_comparison.png",
                "base_comparison.json",
            ]
        )
    with ZipFile(out / "sumatra_model1_surfaces.zip", "w", ZIP_DEFLATED) as bundle:
        for name in files:
            bundle.write(out / name, name)
        bundle.writestr(
            "README.txt",
            """Sumatra Model 1 | Regional spherical geometry in kilometres

Open model1_surfaces.vtp in PyVista or ParaView. Select LithosphereBottom = 1
to isolate the continuous base. OceanicLAB and SlabLithosphereBottom identify
the two patches. IndianContinent and AustralianContinent mark incoming-base
triangle centres inside the original PhD polygons. They are geographic
classifications, not independent material volumes.

model1_curves.vtp uses the same point IDs. The ordered curves in 06_curves.npz
refer to those IDs. The 2.5 km spacing applies to the three deep tip curves.
06_surfaces.json reports triangle quality and shell checks. See 07_archive.json
for distances to original samples. Overlapping inputs have different depths,
so the reconstructed surface cannot pass through every sample.

This is the surface model. Mechanical validation and volume acceptance are separate.
""",
        )


if "--surfaces-only" in sys.argv:
    compare_archive(skin, source, corners, len(profiles))
    export_surfaces(skin, curves)
    raise SystemExit(0)


# %% 7. Fill each region from the identical shared triangles and verify every face.


def fill(p, f, h, algorithm, optimize=False):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("material")
        s = gmsh.model.addDiscreteEntity(2)
        mesh = gmsh.model.mesh
        mesh.addNodes(2, s, np.arange(1, len(p) + 1), p.ravel())
        mesh.addElementsByType(s, 2, [], (f + 1).ravel())
        geo = gmsh.model.geo
        v = geo.addVolume([geo.addSurfaceLoop([s])])
        geo.synchronize()
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.3 * h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 1.2 * h)
        mesh.generate(3)
        if optimize:
            mesh.optimize("Netgen", niter=3)
        tags, pts, _ = mesh.getNodes()
        _, cells = mesh.getElementsByType(4, v)
        order = np.argsort(tags)
        tags = tags[order]
        x = pts.reshape(-1, 3)[order]
        t = np.searchsorted(tags, cells).reshape(-1, 4)
        np.testing.assert_array_equal(x[: len(p)], p)
        verify_fill(t, f, len(x))
        vol = pv.UnstructuredGrid({10: t}, x)
        result = quality(vol)
        if result["minimum"] <= 0:
            raise ValueError("Invalid orientation")
        return x, t, result
    finally:
        gmsh.finalize()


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


from underworld3.utilities.tetrahedral_smoothing import _loss
from underworld3.meshing.geological_repair import _scores, _reconnect
from scipy.optimize import minimize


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


def counts(q):
    return {
        "count": len(q),
        "minimum": float(q.min()),
        "failed": int((q <= 0.2).sum()),
        "median": float(np.median(q)),
    }


def rank(q):
    return (int((q <= 0.2).sum()), int((q < 0.01).sum()), -float(q.min()))


def improve(x, t, nt, faces, k, work):
    """Compare fixed-shell alternatives. Never move the interface vertices."""
    scores = _scores(x, t)
    stats = {"Netgen": counts(scores)}
    if k in (1, 3, 4):
        result = adaptive.mmg("mmg3d", x, faces, t, work, "optimization_" + str(k))
        checked = adaptive.check_fill(x[:nt], faces, result)
        if checked is not None:
            y, c, v = checked
            stats["MMG3D"] = counts(v)
            if rank(v) < rank(scores):
                x, t, scores = y, c, v
        else:
            stats["MMG3D"] = "Rejected changed shell or invalid orientation"
    for step, focus in enumerate([0.0, 0.16, 0.19, 0.199]):
        if np.min(scores) > 0.2:
            break
        y = x.copy()
        v = scores.copy()
        smooth(
            y, t, v, np.arange(len(x)) < nt, 0.200001, focus=focus, iterations=60, penalty=0.00001
        )
        if rank(v) < rank(scores):
            x, scores = y, v
        stats["smooth_" + str(step)] = counts(scores)
        if step == 1:
            t, _, scores = _reconnect(x, t, np.full(len(t), k), scores, 0.200001, 1)
            stats["reconnect"] = counts(scores)
    verify_fill(t, faces, len(x))
    report("07_material_" + str(k), **stats)
    return x, t, scores


# %% 8. Reuse a material only when the coordinates, connectivity and recipe match.
def material(k):
    ids, inv = np.unique(f[(pairs_new == k).any(1)], return_inverse=True)
    shell = inv.reshape(-1, 3)
    directory = out / "optimized"
    directory.mkdir(exist_ok=True)
    key = hashlib.sha256(
        p[ids].tobytes() + shell.tobytes() + version.encode() + inspect.getsource(fill).encode()
    ).hexdigest()
    file = directory / f"region_{k}_1.npz"
    stamp = file.with_suffix(".key")
    if file.exists() and stamp.exists() and stamp.read_text() == key:
        with np.load(file) as a:
            np.testing.assert_array_equal(ids, a["ids"])
            y, t = np.vstack([p[ids], a["points"]]), a["cells"]
        verify_fill(t, shell, len(y))
    else:
        y, t, _ = fill(p[ids], shell, 80 if k == 6 else 20, 1, True)
        np.savez(file, ids=ids, points=y[len(ids) :], cells=t)
        stamp.write_text(key)
    result = directory / f"stage_{k}.npz"
    recipe = (
        key
        + hashlib.sha256(
            "".join(inspect.getsource(fn) for fn in (smooth, rank, improve)).encode()
        ).hexdigest()
    )
    mark = result.with_suffix(".key")
    if not result.exists() or not mark.exists() or mark.read_text() != recipe:
        y, t, qm = improve(y, t, len(ids), shell, k, out)
        np.savez(result, ids=ids, points=y[len(ids) :], cells=t)
        mark.write_text(recipe)
    with np.load(result) as a:
        np.testing.assert_array_equal(ids, a["ids"])
        extra, t = a["points"], a["cells"]
    verify_fill(t, shell, len(ids) + len(extra))
    return ids, extra, t


def assemble():
    blocks = []
    materials = []
    vertices = [p]
    offset = len(p)
    for k in range(1, 7):
        ids, extra, t = material(k)
        blocks.append(np.r_[ids, offset + np.arange(len(extra))][t])
        vertices.append(extra)
        offset += len(extra)
        materials.append(np.full(len(t), k, dtype=np.int32))
    return np.vstack(vertices), np.vstack(blocks), np.concatenate(materials)


if "--check-fills" in sys.argv:
    # Test exact conformity independently of the expensive repair passes.
    compare_archive(skin, source, corners, len(profiles))
    trials = {}
    for k in (3, 4, 6, 1, 2, 5):
        ids, inv = np.unique(f[(pairs_new == k).any(1)], return_inverse=True)
        _, _, trial = fill(p[ids], inv.reshape(-1, 3), 80 if k == 6 else 20, 1, False)
        trials[str(k)] = trial
        report("06_gmsh_check", **trials)
    raise SystemExit(0)

X, T, regions = assemble()


# %% 8b. Relax connected geological stars, then check the original horizons again.
def joint_fit(x, t, skin, reference, tri, curves):
    """Move interior interface stars with their adjacent tetrahedra, within 1 km."""
    f = skin.regular_faces
    n = skin.n_points
    locked = np.zeros(len(x), bool)
    locked[np.unique(f[pairs_new[:, 1] == 0])] = True
    locked[np.unique(np.vstack(list(curves.values())))] = True
    # Only reshape original, unmodified triangles. This bounds the motion of
    # every barycentric point, including the reverse map to the reference.
    unchanged = np.zeros(n, bool)
    unchanged[: len(reference)] = (x[: len(reference)] == reference).all(axis=1)
    safe = unchanged[f].all(1) & np.isin(packed(f, n), packed(tri, n))
    locked[np.unique(f[~safe])] = True
    y = x.copy()
    q = _scores(y, t)
    stats = [counts(q)]
    for focus in [0.0, 0.14, 0.18, 0.195, 0.199, 0.17, 0.19, 0.198, 0.1999]:
        pick = np.unique(t[(q <= 0.2) & (q >= focus)])
        moving = pick[~locked[pick]]
        if not len(moving):
            break
        idx = np.full(len(x), len(moving))
        idx[moving] = np.arange(len(moving))
        star = np.flatnonzero((idx[t] < len(moving)).any(1))
        local = idx[t[star]]
        base = y.copy()
        base[moving] = x[moving]
        scale = np.where(moving < n, 0.999, 6.0)[:, None]
        floor = np.maximum(0.21, 0.75 * q[star])
        floor[q[star] < focus] = np.maximum(0.01, 0.95 * q[star][q[star] < focus])
        old = base[t[star]]

        def project(a):
            z = a.reshape(-1, 3)
            norm = np.maximum(1.0, np.linalg.norm(z, axis=1, keepdims=True))
            return z / norm, norm

        def loss(a):
            u, norm = project(a)
            value, g = _loss(u.ravel(), old, scale, local, floor, 1e-8)
            g = g.reshape(-1, 3)
            return (
                value,
                ((g - np.where(norm > 1, u * (u * g).sum(1, keepdims=True), 0)) / norm).ravel(),
            )

        z = minimize(
            loss,
            ((y[moving] - x[moving]) / scale).ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 45, "maxcor": 5, "ftol": 1e-13},
        )
        base[moving] += project(z.x)[0] * scale
        while True:
            test = _scores(base, t[star])
            bad = t[star[test < np.minimum(q[star], 0.025) - 1e-11]]
            surface = f[sj(base, f) <= 0.2]
            if not len(bad) + len(surface):
                break
            restore = np.unique(np.r_[bad.ravel(), surface.ravel()])
            if np.array_equal(base[restore], y[restore]):
                raise ValueError("Unable to restore star")
            base[restore] = y[restore]
        if rank(test) < rank(q[star]):
            y = base
            q[star] = test
        stats.append(counts(q))
        print("Joint fit", stats[-1])
    np.testing.assert_array_equal(y[locked], x[locked])
    return y, stats


def horizon_error(skin):
    """Compare each complete horizon against the unjoined input, including the rim."""
    errors = {}
    with np.load(out / "03_inputs.npz") as a:
        for label, points, patch in [
            ("UpperPlateBottom", "cap", "upper_faces"),
            ("SlabCrustTop", "sl_top", "slab_faces"),
            ("SlabCrustBottom", "sl_m", "slab_faces"),
            ("SlabLithosphereBottom", "raw_b", "slab_faces"),
            ("OceanicMoho", "oc_m", "ocean_faces"),
            ("OceanicLAB", "oc_b", "ocean_faces"),
        ]:
            new = skin.regular_faces[skin[label].astype(bool)]
            old = a[patch]
            delta = geometric_error(
                a[points], old, np.zeros(len(old), int), skin.points, new, np.zeros(len(new), int)
            )
            errors[label] = delta.get("0", 0.0)
    return errors


# Fixed-interface review keeps the validated 2.5 km curves unchanged.
review_volume = "--review-volume" in sys.argv
if review_volume:
    np.testing.assert_array_equal(X[: len(p)], skin.points)
else:
    X, passes = joint_fit(X, T, skin, reference, tri, curves)
    skin.points = X[: len(p)].copy()
    skin.cell_data["scaled_jacobian"] = sj(skin.points, f)
    skin.point_data["DisplacementKm"] = np.linalg.norm(skin.points - ref, axis=1)
    squality = quality(skin)
    err = horizon_error(skin)
    patches = geometric_error(reference, tri, codes, skin.points, f, c)
    cross = intersecting(skin.points, f)
    maximum = float(skin["DisplacementKm"].max())
    report(
        "07_joint",
        history=passes,
        horizons_km=err,
        patches_km=patches,
        maximum_km=maximum,
        intersections=len(cross),
        surface=squality,
    )
    if len(cross) or squality["failed"] or max(maximum, *err.values(), *patches.values()) > 1:
        raise RuntimeError("Joint fit exceeded surface tolerances")
    skin.save(out / "07_interfaces.vtp")


# %% Export the refined parent surfaces first. NodeId refers to the UW3 mesh.
def save_plate_surfaces(skin):
    folder = out / "plate_surfaces"
    folder.mkdir(exist_ok=True)
    stats = {}
    plot = pv.Plotter(shape=(1, 3), window_size=(1800, 830), border=False)
    radial = xyz(corners).mean(0)
    for col, (name, (ocean, slab)) in enumerate(plate_pairs.items()):
        full = skin[name].astype(bool)
        sub = skin[slab].astype(bool)[full]
        triangles = skin.regular_faces[full]
        mesh = horizon_mesh(skin.points, triangles, sub)
        # Local diagonal swaps can reverse individual faces. Orient the whole
        # sheet before extracting either part, retaining the global node IDs.
        mesh = mesh.compute_normals(
            consistent_normals=True, split_vertices=False, point_normals=False
        )
        np.testing.assert_array_equal(
            np.sort(mesh["NodeId"][mesh.regular_faces]), np.sort(triangles)
        )
        mesh.cell_data["scaled_jacobian"] = skin["scaled_jacobian"][full]
        boundary_edges(triangles)
        joint = boundary_set(triangles[sub]) & boundary_set(triangles[~sub])
        if not joint or not largest(triangles).all():
            raise ValueError(f"Disconnected {name}")
        mesh.save(folder / (name + ".vtp"))
        for key, select in [(ocean, ~sub), (slab, sub)]:
            np.testing.assert_array_equal(
                triangles[select], skin.regular_faces[skin[key].astype(bool)]
            )
            child = horizon_mesh(mesh.points, mesh.regular_faces[select], sub[select])
            child["NodeId"] = mesh["NodeId"][child["NodeId"]]
            child.cell_data["scaled_jacobian"] = mesh["scaled_jacobian"][select]
            child.save(folder / (key + ".vtp"))
        stats[name] = dict(
            **quality(mesh), shared_edges=len(joint), ocean=int((~sub).sum()), slab=int(sub.sum())
        )
        plot.subplot(0, col)
        plot.set_background("#f5f9fc")
        plot.add_mesh(mesh, scalars="Subducted", cmap=["#147e9c", "#d16536"], show_scalar_bar=False)
        plot.add_mesh(lines(skin.points, np.array(sorted(joint))), color="#172c3e", line_width=2)
        plot.add_text(
            ["Crust top", "Crust bottom", "Lithosphere bottom"][col], font_size=16, color="#17374d"
        )
        center = radial * (R - 180)
        plot.camera_position = [
            center + radial * 13000 + np.array([-5200, 0, -10000]),
            center,
            (0, 0, 1),
        ]
        plot.enable_parallel_projection()
        plot.reset_camera()
        plot.camera.zoom(1.30)
    plot.link_views()
    plot.screenshot(folder / "horizons.png")
    plot.trame.export_html(folder / "horizons.html")
    if plot.notebook:
        from IPython.display import display, Image

        display(Image(filename=str(folder / "horizons.png")))
    elif not plot.off_screen:
        plot.show()
    plot.close()
    report("07_plate_surfaces", **stats)


save_plate_surfaces(skin)


archive = compare_archive(skin, source, corners, len(profiles))
if review_volume:
    export_surfaces(skin, curves)

# %% 9. Verify the entire material complex and locate limiting dihedral angles.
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


def validate_volume():
    for k in range(1, 7):
        verify_fill(T[regions == k], f[(pairs_new == k).any(1)], len(X))
    verify_fill(T, f[pairs_new[:, 1] == 0], len(X))
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: T}, X)
    grid.cell_data["Material"] = regions
    grid = grid.cell_quality("scaled_jacobian")
    qv = grid["scaled_jacobian"]
    np.testing.assert_allclose(qv, _scores(X, T), atol=1e-10)
    if not np.isfinite(qv).all() or qv.min() <= 0:
        raise ValueError("Invalid volume cells")
    forced = constrained_edges(X, T, regions, f, pairs_new)
    limits = np.asarray(forced).reshape(-1, 5)
    np.savetxt(
        out / "08_wedges.csv",
        limits,
        delimiter=",",
        fmt=["%d", "%d", "%d", "%.8f", "%.9f"],
        header="Material,VertexA,VertexB,WedgeDegrees,SingleTetSJ",
        comments="",
    )
    bad = np.flatnonzero(qv <= 0.2)
    centers = X[T[bad]].mean(1)
    np.savetxt(
        out / "08_failures.csv",
        np.c_[bad, regions[bad], qv[bad], centers],
        delimiter=",",
        fmt=["%d", "%d", "%.10g", "%.6f", "%.6f", "%.6f"],
        header="Cell,Material,SJ,Xkm,Ykm,Zkm",
        comments="",
    )
    by_region = {str(k): counts(qv[regions == k]) for k in range(1, 7)}
    impossible = int((limits[:, 3] < np.degrees(np.arcsin(0.2 / np.sqrt(2)))).sum())
    report(
        "08_volume",
        volume=counts(qv),
        surface=squality,
        materials=by_region,
        locked_wedges=len(forced),
        below_single_tet_angle=impossible,
        accepted=False if len(bad) else None,
    )
    return grid, centers


volume, centers = validate_volume()
if review_volume:
    volume.save(out / "review_volume.vtu")


# %% Compare actual cuts through the northern tip, central Sumatra and Java.
def sections():
    plot = pv.Plotter(shape=(1, 3), window_size=(1800, 760), border=False)
    for column, (name, latitude) in enumerate(
        [("Northern tip", 22.2), ("Sumatra", 0.0), ("Java", -10.0)]
    ):
        i = int(np.argmin(abs(chain[:, 1] - latitude)))
        radial = xyz(chain[i : i + 1])[0]
        tangent = (
            xyz(chain[min(i + 9, len(chain) - 1) : min(i + 9, len(chain) - 1) + 1])[0]
            - xyz(chain[max(i - 9, 0) : max(i - 9, 0) + 1])[0]
        )
        along = tangent - tangent.dot(radial) * radial
        along /= np.linalg.norm(along)
        center = radial * (R - 165)
        section = volume.slice(normal=along, origin=center)
        plot.subplot(0, column)
        plot.set_background("#f4f7f9")
        plot.add_mesh(
            section,
            scalars="Material",
            cmap=["#0c7890", "#164667", "#bd4a35", "#ec9f46", "#5b996c", "#cddce1"],
            clim=(1, 6),
            show_scalar_bar=False,
            lighting=False,
        )
        plot.add_text(name, font_size=16, color="#17374d")
        plot.camera_position = [center + along * 8000, center, radial]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 450
        plot.reset_camera_clipping_range()
    plot.screenshot(out / "08_sections.png")
    plot.trame.export_html(out / "08_sections.html")
    if plot.notebook:
        from IPython.display import display, Image

        display(Image(filename=str(out / "08_sections.png")))
    plot.close()


sections()
features = [
    (line, dict(color="#20394f", line_width=3)),
    (pv.lines_from_points(xyz(box) * R), dict(color="#8ca6b1")),
]
if len(centers):
    features.append((pv.PolyData(centers), dict(color="#bc4329", point_size=5, lighting=False)))
view("08_volume", f"Model 1    /    {len(centers):,} tetrahedra at or below 0.2", features)

# %% 10. Validate geological objects in UW3. Only a passing mesh can be published.
sizes = checkpoint(volume, None, f, masks, curves)
report("09_labels", **sizes)
max_error = max(v["maximum_km"] for v in archive.values())
report(
    "10_acceptance",
    archive_max_km=max_error,
    failed_surface=squality["failed"],
    failed_volume=len(centers),
    labels=len(sizes),
    accepted=False,
)
if review_volume:
    print("Review mesh only. See 10_acceptance.json before mechanical use.")
    raise SystemExit(0)
adaptive.require_quality(skin["scaled_jacobian"], volume["scaled_jacobian"])
if max_error > 1:
    raise RuntimeError("Rejected mesh. Check archived horizon discrepancies in 07_archive.json")
with TemporaryDirectory(dir=out) as temp:
    checkpoint(volume, Path(temp) / "model1.h5", f, masks, curves)
    volume.save(Path(temp) / "model1.vtu")
    for name in ("model1.h5", "model1.vtu"):
        (Path(temp) / name).replace(out / name)
report(
    "10_acceptance",
    archive_max_km=max_error,
    failed_surface=0,
    failed_volume=0,
    labels=len(sizes),
    accepted=True,
)

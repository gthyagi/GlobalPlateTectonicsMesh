# %% [markdown]
# # Model 1 — allow local retriangulation during MMG3D optimisation
# Run after sumatra_model1_surfaces.py in the serial amr-dev kernel.
# Retain the trial mesh and compare the actual contact geometry in kilometres.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import meshio
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
base = root / "output/model_1/mmgs_all"
out = base / "relaxed"
out.mkdir(exist_ok=True)
grid = pv.read(base / "volume_trial.vtu")
original = pv.read(base / "surfaces.vtp")
lines = pv.read(base / "outlines.vtp")
tri = original.regular_faces
np.testing.assert_array_equal(grid.points[: original.n_points], original.points)


# %% Repeat the original optimisation, keeping the output for geometry checks.
def optimise():
    mmg3d = Path(sys.prefix) / "opt/petsc/bin/mmg3d_O3"
    with TemporaryDirectory() as work:
        a, b = Path(work) / "input.mesh", Path(work) / "result.meshb"
        meshio.write_points_cells(
            a,
            grid.points,
            [("triangle", tri.astype(np.int32)), ("tetra", grid.cells_dict[10].astype(np.int32))],
            cell_data={
                "medit:ref": [np.ones(len(tri), np.int32), grid["Material"].astype(np.int32)]
            },
        )
        run = subprocess.run(
            [mmg3d, "-in", a, "-out", b, "-nosurf", "-optim", "-v", "4", "-m", "5000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        (out / "mmg3d.log").write_text(run.stdout)
        run.check_returncode()
        result = meshio.read(b)
    return (
        result.points,
        result.cells_dict["tetra"],
        result.cells_dict["triangle"],
        result.cell_data_dict["medit:ref"]["tetra"],
    )


p, t, f, codes = optimise()


# %% Derive the real material pairs from the output tetrahedra.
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


n = len(p)
old = original.points
err, idx = cKDTree(p).query(old)
assert err.max() < 1e-8 and len(np.unique(idx)) == len(old)
old_faces = idx[tri]
shared, src, dst = np.intersect1d(packed(old_faces, n), packed(f, n), return_indices=True)
removed = np.setdiff1d(np.arange(len(tri)), src)
added = np.setdiff1d(np.arange(len(f)), dst)
new_nodes = np.setdiff1d(np.unique(f), idx)
print(
    "Unchanged, removed, added, new surface vertices",
    len(src),
    len(removed),
    len(added),
    len(new_nodes),
)
print("Old vertex shift (km)", err.max())
sides = supports(t, codes, f, n)
was = original.cell_data["Materials"]
np.testing.assert_array_equal(was[src], sides[dst])
print("New faces", np.unique(sides[added], axis=0, return_counts=True))


# %% Transfer overlapping geological labels from the same material pair.
def surface(points, faces):
    nodes, inv = np.unique(faces, return_inverse=True)
    return pv.PolyData(points[nodes], np.c_[np.full(len(faces), 3), inv.reshape(-1, 3)])


parent = np.full(len(f), -1)
parent[dst] = src
for pair in np.unique(sides[added], axis=0):
    selected = added[(sides[added] == pair).all(1)]
    adjacent = removed[(was[removed] == pair).all(1)]
    patch = surface(old, tri[adjacent])
    parent[selected] = adjacent[patch.find_closest_cell(p[f[selected]].mean(1))]
assert np.all(parent >= 0)
names = [k for k in original.cell_data if k not in {"Scaled Jacobian", "Materials"}]
labels = {k: original.cell_data[k][parent].astype(bool) for k in names}
mesh = pv.UnstructuredGrid({10: t}, p).cell_quality("scaled_jacobian")
mesh.cell_data["Material"] = codes
q = mesh["scaled_jacobian"]
assert q.min() > 0
print("Volume", len(q), q.min(), np.median(q), (q <= 0.2).sum(), (q <= 0.01).sum())
surf = surface(p, f).cell_quality("scaled_jacobian")
qs = surf["scaled_jacobian"]
print("Surface", len(qs), qs.min(), np.median(qs), (qs <= 0.2).sum())
for k in names:
    mask = original.cell_data[k].astype(bool)
    if mask[removed].any():
        print(k, mask[removed].sum(), labels[k][added].sum())


# %% Check the outline of each label, allowing an existing edge to be split.
def rim(faces):
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    a, b = np.sort(edges.astype(np.int64), axis=1).T
    keys, count = np.unique(a * n + b, return_counts=True)
    return keys[count == 1]


def edges_of(faces):
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    a, b = np.sort(edges.astype(np.int64), axis=1).T
    return np.unique(a * n + b)


old_keys = edges_of(old_faces)
new_keys = edges_of(f)
_, mapline = cKDTree(old).query(lines.points)
np.testing.assert_allclose(old[mapline], lines.points, rtol=0, atol=1e-9)
a, b = np.sort(idx[mapline[lines.lines.reshape(-1, 3)[:, 1:]]], axis=1).T
line_keys = a * n + b
assert np.isin(line_keys, old_keys).all()
lost = line_keys[~np.isin(line_keys, new_keys)]
print("Missing seam edges", len(lost))
curves = {k: np.c_[a, b][lines.cell_data[k].astype(bool)] for k in lines.cell_data}


def areas(pts, faces):
    a, b, c = pts[faces].transpose(1, 0, 2)
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def sample_distances(A, B):
    # Sample vertices, edges and interiors in both directions.
    weights = np.array([(i, j, 32 - i - j) for i in range(33) for j in range(33 - i)]) / 32.0
    target = surface(p, B)
    d = []
    for pos in range(0, len(A), 250):
        probes = (weights @ p[A[pos : pos + 250]]).reshape(-1, 3)
        _, nearest = target.find_closest_cell(probes, return_closest_point=True)
        d.append(np.linalg.norm(probes - nearest, axis=1))
    return np.concatenate(d)


def compare(m, k):
    prior = old_faces[removed[m[removed]]]
    current = f[added[labels[k][added]]]
    old_rim = rim(old_faces[m])
    new_rim = rim(f[labels[k]])
    changed = np.setxor1d(old_rim, new_rim)
    print(k, "rim differences", len(changed))
    if not len(prior) and not len(current):
        return None
    distances = np.r_[sample_distances(prior, current), sample_distances(current, prior)] * 1000
    stats = dict(
        removed=len(prior),
        added=len(current),
        rim_delta=len(changed),
        old_area_km2=float(areas(p, prior).sum()),
        new_area_km2=float(areas(p, current).sum()),
        max_sampled_m=float(distances.max()),
        p95_sampled_m=float(np.percentile(distances, 95)),
    )
    print(k, stats)
    return stats


changes = {k: compare(original.cell_data[k].astype(bool), k) for k in names}
assert len(lost) == 0 and np.isin(idx, np.unique(f)).all()
assert all(v is None or v["rim_delta"] == 0 for v in changes.values())
assert qs.min() > 0.2


# %% Store this result beside the original. Vertex IDs below index the new volume.
def stats(values):
    return dict(
        count=len(values),
        minimum=float(values.min()),
        median=float(np.median(values)),
        le_02=int((values <= 0.2).sum()),
        le_001=int((values <= 0.01).sum()),
    )


def volumes(m):
    vol = m.compute_cell_sizes(length=False, area=False)["Volume"]
    return np.bincount(m.cell_data["Material"].astype(int), weights=vol)[1:]


v0, v1 = volumes(grid), volumes(mesh)
report = dict(
    shared=len(src),
    removed=len(removed),
    added=len(added),
    new_vertices=len(new_nodes),
    vertex_error_km=float(err.max()),
    changes=changes,
    surface_before=stats(original["Scaled Jacobian"]),
    surface_after=stats(qs),
    volume_before=stats(grid["scaled_jacobian"]),
    volume_after=stats(q),
    material_volume_change_percent=(100 * (v1 / v0 - 1)).tolist(),
)
(out / "comparison.json").write_text(json.dumps(report, indent=2))
mesh.point_data["ModelVertex"] = np.arange(n)
surf.point_data["VolumeVertex"] = np.unique(f)
surf.cell_data["Materials"] = sides
for k, mask in labels.items():
    surf.cell_data[k] = mask.astype(np.uint8)
surf.cell_data["Changed"] = np.isin(np.arange(len(f)), added).astype(np.uint8)
mesh.save(out / "volume.vtu")
surf.save(out / "surfaces.vtp")
print("Volume differences (%)", report["material_volume_change_percent"])

# %% Persist DMPlex labels on the new faces and check the resulting file.
if str(root / "meshing_scripts") in sys.path:
    from _model1_checkpoint import checkpoint
else:
    from meshing_scripts._model1_checkpoint import checkpoint
checkpoint(mesh, out / "volume.h5", f, labels, curves)


# %% Inspect new faces on the oceanic Moho and the largest local change.
def inspect_changes():
    if not len(added):
        return
    # Use the full Moho as the distance target to include unchanged neighbours.
    name = "OceanicMoho"
    if not (labels[name][added].all() and original[name][removed].all()):
        return
    A = old_faces[original[name].astype(bool)]
    B = f[labels[name]]
    directions = [(old_faces[removed], B), (f[added], A)]
    peak = 0.0
    for patch, other in directions:
        target = surface(p, other)
        w = np.array([(i, j, 96 - i - j) for i in range(97) for j in range(97 - i)]) / 96.0
        probe = (w @ p[patch]).reshape(-1, 3)
        _, nearest = target.find_closest_cell(probe, return_closest_point=True)
        distance = np.linalg.norm(probe - nearest, axis=1)
        if distance.max() > peak:
            peak = float(distance.max())
            centre = probe[distance.argmax()]
    print("Peak sampled Moho difference (m)", 1000 * peak, "location", centre)
    report["peak_moho_m"] = 1000 * peak
    report["peak_lon_lat_deg"] = [
        float(np.degrees(np.arctan2(centre[1], centre[0]))),
        float(np.degrees(np.arctan2(centre[2], np.hypot(*centre[:2])))),
    ]
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    plot = pv.Plotter(shape=(1, 2), window_size=(1550, 840), border=False)
    direction = centre / np.linalg.norm(centre)
    for col, (faces, changed, title) in enumerate(
        [(A, old_faces[removed], "Before"), (B, f[added], "After MMG3D")]
    ):
        plot.subplot(0, col)
        plot.set_background("#f5f7fa")
        sub = surface(p, faces)
        selected = np.isin(packed(faces, n), packed(changed, n))
        rgb = np.tile([205, 218, 229], (len(faces), 1))
        rgb[selected] = [235, 147, 79] if col == 0 else [35, 175, 161]
        sub.cell_data["Faces"] = rgb.astype(np.uint8)
        plot.add_mesh(
            sub, scalars="Faces", rgb=True, show_edges=True, edge_color="#304861", lighting=False
        )
        if col:
            plot.add_points(
                p[new_nodes], point_size=11, color="#a21e51", render_points_as_spheres=True
            )
        plot.add_text(title, position="upper_left", font_size=17, color="#152d43")
        plot.camera_position = [centre + direction * 5000, centre, (0, 0, 1)]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 65
        plot.reset_camera_clipping_range()
    plot.link_views()
    plot.screenshot(out / "moho.png")
    plot.trame.export_html(out / "moho.html")
    if plot.notebook:
        from IPython.display import display
        from html import escape

        html = escape((out / "moho.html").read_text())
        display(
            {
                "text/html": f'<iframe style="width:100%;aspect-ratio:1.84;border:0" srcdoc="{html}"></iframe>'
            },
            raw=True,
        )
    elif not plot.off_screen:
        plot.show()
    plot.close()


inspect_changes()

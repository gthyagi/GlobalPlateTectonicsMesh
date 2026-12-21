"""Repair a Model 1 review volume. Keep geometry changes separate from the source run."""

# %% Inputs
from pathlib import Path
import json
import numpy as np
import pyvista as pv
import sys
import h5py

root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
if str(root / "meshing_scripts") in sys.path:
    from _model1_checks import verify_fill, intersecting, constrained_edges
    from _model1_checkpoint import checkpoint
    from _model1_repair import repair
else:
    from meshing_scripts._model1_checks import verify_fill, intersecting, constrained_edges
    from meshing_scripts._model1_checkpoint import checkpoint
    from meshing_scripts._model1_repair import repair

base = root / "output/model_1"
source = base / "northern_margin"
out = base / "quality_repair"
out.mkdir(exist_ok=True)
old = pv.read(source / "review_volume.vtu")
skin = pv.read(source / "model1_surfaces.vtp")
curves = dict(np.load(source / "06_curves.npz"))
deep = np.vstack([v for k, v in curves.items() if k.startswith("Deep")]).astype("i")
np.testing.assert_array_equal(old.points[: skin.n_points], skin.points)

# %% Rebuild from the original complex after finding where subdivision is needed.
x, X, t, r, f, parent = repair(old, skin, curves, deep)
# Remove unused interior nodes left by collapses. Surface and curve IDs stay fixed.
ns = f.max() + 1
idx, inv = np.unique(t, return_inverse=True)
np.testing.assert_array_equal(idx[:ns], np.arange(ns))
T = inv.reshape(-1, 4)
X = X[idx]
grid = pv.UnstructuredGrid({pv.CellType.TETRA: T}, X)
grid.cell_data["Material"] = r
surf = pv.PolyData.from_regular_faces(X[:ns], f)
for name, mask in skin.cell_data.items():
    if name != "scaled_jacobian":
        surf.cell_data[name] = mask[parent]
move = np.linalg.norm(X[:ns] - x[:ns], axis=1)
surf.point_data["DisplacementKm"] = move
surf.point_data["OriginalPositionKm"] = x[:ns]
surf.cell_data["ParentFace"] = parent


# %% Measure all cells independently in VTK. Check the entire labelled complex.
def measure(mesh):
    mesh = mesh.cell_quality("scaled_jacobian")
    q = mesh.cell_data["scaled_jacobian"]
    print(len(q), q.min(), (q <= 0.2).sum())
    if not np.all(np.isfinite(q) & (q > 0.2)):
        raise ValueError("Scaled Jacobian failed")
    return mesh


grid = measure(grid)
surf = measure(surf)
tip = float(np.linalg.norm(X[deep[:, 0]] - X[deep[:, 1]], axis=1).max())
assert tip <= 2.5
pairs = np.load(source / "04_network.npz")["groups"][:, 1:].astype(int)[
    np.load(source / "05_selected.npz")["c"]
][parent]
for k in range(1, 7):
    verify_fill(T[r == k], f[(pairs == k).any(1)], len(X))
verify_fill(T, f[pairs[:, 1] == 0], len(X))
print("Shells match")
wedges = constrained_edges(X, T, r, f, pairs)
print("Wedges", len(wedges))
assert not wedges
cross = intersecting(X, f)
print("Intersections", len(cross))
assert not len(cross)
grid.save(out / "volume.vtu")
surf.save(out / "surfaces.vtp")
np.savez(out / "curves.npz", **curves)
labels = {
    k: surf.cell_data[k].astype(bool)
    for k in pv.read(source / "06_interfaces.vtp").cell_data.keys()
    if k != "scaled_jacobian"
}
checkpoint(grid, out / "quality_mesh.h5", f, labels, curves)
names = json.loads((source / "09_labels.json").read_text())
with h5py.File(out / "quality_mesh.h5") as archive:
    assert set(names).issubset(archive["labels"].keys())


# %% Quantify geometric changes separately from element quality.
def quality(mesh):
    q = mesh.cell_data["scaled_jacobian"]
    return dict(count=len(q), minimum=float(q.min()), failed=int((q <= 0.2).sum()))


def shifts(v):
    return dict(
        max_km=float(v.max()), p95_km=float(np.percentile(v, 95)), over_1km=int((v > 1).sum())
    )


def distances(key):
    faces = f[surf.cell_data[key].astype(bool)]
    ids = np.unique(faces)
    ids = ids[move[ids] > 1.0e-8]
    target = pv.PolyData.from_regular_faces(x[:ns], faces)
    _, closest = target.find_closest_cell(X[ids], return_closest_point=True)
    return float(np.linalg.norm(X[ids] - closest, axis=1).max(initial=0))


def audit_wedges(points, cells, regions, original):
    """Measure each original narrow material fan around its persistent edge."""
    rows = []
    for material, a, b, angle, _ in original:
        left, right = int(a), int(b)
        fan = cells[(regions == material) & (cells == left).any(1) & (cells == right).any(1)]
        if not len(fan):
            raise ValueError("Missing original wedge edge")
        c, d = fan[(fan != left) & (fan != right)].reshape(-1, 2).T
        axis = points[right] - points[left]
        u = np.cross(axis, points[c] - points[left])
        v = np.cross(axis, points[d] - points[left])
        theta = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1))
        rows.append((material, left, right, angle, np.degrees(theta.sum())))
    np.savetxt(
        out / "wedges.csv",
        rows,
        delimiter=",",
        fmt=["%d", "%d", "%d", "%.8f", "%.8f"],
        header="Material,VertexA,VertexB,BeforeDegrees,AfterDegrees",
        comments="",
    )
    return min(row[-1] for row in rows)


old_wedges = np.loadtxt(source / "08_wedges.csv", delimiter=",", skiprows=1)
threshold = np.degrees(np.arcsin(0.2 / np.sqrt(2)))
report = dict(
    minimum_repaired_angle_deg=float(
        audit_wedges(X, T, r, old_wedges[old_wedges[:, 3] < threshold])
    ),
    verified_labels=sorted(names),
    before=dict(
        volume=quality(old),
        surface=quality(skin),
        narrow_wedges=int((old_wedges[:, 3] < threshold).sum()),
    ),
    volume=quality(grid),
    surface=quality(surf),
    locked_wedges=len(wedges),
    intersections=len(cross),
    deepest_edges_max_km=tip,
    deep_vertices=shifts(move[np.unique(deep)]),
    original_vertices=shifts(move[: skin.n_points]),
    all_surface_vertices=shifts(move),
    max_vertex_to_original_surface_km={
        k: distances(k)
        for k in ("SlabCrustTop", "SlabCrustBottom", "SlabLithosphereBottom", "UpperPlateBottom")
    },
    materials={k: quality(grid.extract_cells(r == k)) for k in range(1, 7)},
    geometry_within_1km=bool(move.max() <= 1),
)
print(report)
(out / "quality.json").write_text(json.dumps(report, indent=2) + "\n")


# %% Compare the failing cells and the movement of the repaired slab.
def compare(old, skin, surf, grid):
    plot = pv.Plotter(shape=(1, 2), window_size=(1820, 960), border=False, off_screen=True)
    for column, (s, g) in enumerate([(skin, old), (surf, grid)]):
        plot.subplot(0, column)
        plot.set_background("#f4f7fa")
        select = (s["SlabCrustTop"] > 0) | (s["SlabLithosphereBottom"] > 0)
        slab = s.extract_cells(select).extract_surface(algorithm="dataset_surface")
        q = g.cell_data["scaled_jacobian"]
        bad = q <= 0.2
        if column:
            plot.add_text(
                "Surface vertex movement (km)", position=(275, 117), font_size=12, color="#142c48"
            )
            plot.add_mesh(
                slab,
                scalars="DisplacementKm",
                clim=(0, 10),
                cmap="viridis",
                above_color="#e45024",
                scalar_bar_args=dict(
                    title="",
                    height=0.065,
                    fmt="%.1f",
                    width=0.6,
                    position_x=0.2,
                    position_y=0.045,
                    color="#142c48",
                    title_font_size=19,
                    label_font_size=16,
                ),
            )
        else:
            plot.add_mesh(slab, color="#86b6c3", opacity=0.36)
            poor = g.extract_cells(bad).extract_surface(algorithm="dataset_surface")
            plot.add_mesh(poor, color="#de451c")
        tipline = pv.PolyData(s.points, lines=np.c_[np.full(len(deep), 2), deep])
        plot.add_mesh(tipline, color="#258bff", line_width=3)
        title = "Repaired" if column else "Original"
        plot.add_text(
            f"{title}    |    {bad.sum():,} tetrahedra at or below 0.2",
            position=(32, 897),
            font_size=17,
            color="#142c48",
        )
        plot.add_text(
            f"Minimum scaled Jacobian     volume {q.min():.6f}    surface {s['scaled_jacobian'].min():.6f}",
            position=(32, 856),
            font_size=11,
            color="#415873",
        )
        if not column:
            plot.add_text(
                "Orange   failing tetrahedra       Blue   deep slab edges",
                position=(40, 55),
                font_size=12,
                color="#142c48",
            )
        center = np.array(slab.center)
        radial = center / np.linalg.norm(center)
        east = np.cross([0, 0, 1], radial)
        north = np.cross(radial, east)
        plot.camera_position = [center + 9000 * (radial + east * 0.6), center, north]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 2900
        plot.reset_camera_clipping_range()
    plot.link_views()
    plot.show(screenshot=out / "comparison.png", auto_close=False)
    plot.trame.export_html(out / "comparison.html")
    plot.close()


compare(old, skin, surf, grid)

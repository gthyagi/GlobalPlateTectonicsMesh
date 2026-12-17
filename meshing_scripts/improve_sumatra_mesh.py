# %% Improve the remaining low-quality cells after repair_sumatra_mesh.py.
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pyvista as pv
from scipy.optimize import minimize
from scipy.spatial import cKDTree

# %% Require matching PETSc and VTK exports. Keep slab and exterior vertices fixed.
root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
folder = root / "output/sumatra_slab2_mesh"
grid = pv.read(folder / "repaired.vtu")
cells = grid.cells_dict[pv.CellType.TETRA]
points = grid.points.copy()
before = grid.cell_quality("scaled_jacobian")["scaled_jacobian"]
targets = np.flatnonzero(before < 0.01)
assert len(targets) == 1011 and before.min() > 0
moving = np.unique(cells[targets])


slab = pv.read(folder / "slab.vtk")
distance, fixed = cKDTree(points).query(slab.points)
assert distance.max() < 1e-12 and len(np.unique(fixed)) == slab.n_points
wall = grid.extract_surface(algorithm="dataset_surface")["vtkOriginalPointIds"]
locked = np.zeros(len(points), dtype=bool)
locked[np.r_[fixed, wall]] = True
moving = moving[~locked[moving]]
with h5py.File(folder / "repaired.h5") as checkpoint:
    assert np.array_equal(checkpoint["geometry/vertices"][:], points)


# %% Each corner has a scaled Jacobian. Its denominator is the product of
# the three incident edge lengths. Penalise shortfalls at all four corners.
def positions(x):
    return original + np.vstack((scale * x.reshape(-1, 3), np.zeros(3)))[local]


def loss(x):
    p = positions(x)
    a, b, c = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    volume = np.sqrt(2) * np.sum(a * np.cross(b, c), axis=1)
    ab, ac, ad, bc, bd, cd = [np.linalg.norm(e, axis=1) for e in (a, b, c, b - a, c - a, c - b)]
    products = np.array([ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd]).T
    scores = volume[:, None] / products
    i, j = np.where(scores < floor[:, None])
    weight = np.minimum(1.0, 0.05 / floor[i])
    gap = (scores[i, j] - floor[i]) * weight
    # Even permutations preserve the orientation in the derivative of the signed volume.
    order = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
    verts = order[j]
    corners = p[i[:, None], verts]
    edges = corners[:, 1:] - corners[:, :1]
    grad = (
        np.sqrt(2) * np.cross(edges[:, [1, 2, 0]], edges[:, [2, 0, 1]]) / products[i, j, None, None]
    )
    grad -= scores[i, j, None, None] * edges / np.sum(edges**2, axis=2, keepdims=True)
    # Sum contributions at shared vertices. The final row collects fixed corners.
    g = np.zeros((len(moving) + 1, 3))
    ids = local[i[:, None], verts]
    grad *= (gap * weight)[:, None, None]
    np.add.at(g, ids[:, 1:], grad)
    np.add.at(g, ids[:, 0], -grad.sum(axis=1))
    return 0.5 * (gap @ gap + penalty * (x @ x)), (g[:-1] * scale).ravel() + penalty * x


# %% Solve overlapping patches together. Scale motion by the smallest incident
# cell span. Relax the motion penalty and expand around unmet constraints.
updated = points.copy()
for stage, penalty in enumerate(
    [0.0001, 0.00001, 0.000001, 0.0000001, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]
):
    affected = np.flatnonzero(np.isin(cells, moving).any(axis=1))
    patch = cells[affected]
    index = np.full(len(points), len(moving))
    index[moving] = np.arange(len(moving))
    local = index[patch]
    original = points[patch]
    scale = np.full(len(moving) + 1, np.inf)
    np.minimum.at(scale, local, np.linalg.norm(np.ptp(original, axis=1), axis=1)[:, None])
    scale = scale[:-1, None]
    floor = np.maximum(0.912 * before[affected], 0.0106)
    x = ((updated[moving] - points[moving]) / scale).ravel()
    sol = minimize(
        loss,
        x,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-9, "maxcor": 5},
    )
    updated[moving] = points[moving] + scale * sol.x.reshape(-1, 3)
    q = pv.UnstructuredGrid({pv.CellType.TETRA: patch}, updated).cell_quality("scaled_jacobian")[
        "scaled_jacobian"
    ]
    print(
        f"Pass {stage+1}, {len(moving)} free vertices, {np.sum(q<0.01)} affected cells still below 0.01"
    )
    if q.min() > 0.01 and np.min(q / before[affected]) > 0.90:
        break
    active = q < floor - 0.00001
    moving = np.union1d(moving, patch[active])
    moving = moving[~locked[moving]]

# %% Verify every cell, including cells outside the optimisation region.
grid.points = updated
after = grid.cell_quality("scaled_jacobian")["scaled_jacobian"]
immovable = np.isin(cells[targets], fixed).all(axis=1)
residual = targets[immovable]
assert np.array_equal(updated[locked], points[locked])
assert np.array_equal(np.flatnonzero(after < 0.01), residual)
assert np.array_equal(before[residual], after[residual])
assert np.all(after >= before * 0.9) and np.all(after > 0)
assert np.all(after[targets[~immovable]] > 0.01)
movement = 6371 * np.linalg.norm(updated - points, axis=1)
print("Maximum movement (km)", movement.max())
print("Minimum corrected quality", after[targets[~immovable]].min())

# %% Preserve the original numbering, labels and all earlier mesh files.
changed = np.flatnonzero(movement > 0)
copyfile(folder / "repaired.h5", folder / "improved.h5")
with h5py.File(folder / "improved.h5", "r+") as f:
    f["geometry/vertices"][changed] = updated[changed]
grid.save(folder / "improved.vtu")
quality_table = np.c_[
    targets, before[targets], after[targets], immovable, movement[cells[targets]].max(axis=1)
]
np.savetxt(
    folder / "quality_1011.csv",
    quality_table,
    delimiter=",",
    fmt=["%d", "%.12g", "%.12g", "%d", "%.6f"],
    header="vtu_cell_id,before,after,all_corners_on_slab,max_motion_km",
    comments="",
)
remaining = grid.extract_cells(residual)
remaining.cell_data["scaled_jacobian"] = after[residual]
remaining.save(folder / "slab_locked.vtu")

# %% Locate the fixed tetrahedra on the original slab. Markers are enlarged for visibility.
plot = pv.Plotter(off_screen=True, window_size=(1100, 960))
plot.set_background("#f5f8fa")
plot.add_mesh(slab, color="#aec6d6", opacity=0.55, lighting=False)
plot.add_points(
    remaining.cell_centers().points, color="#c32b19", point_size=11, render_points_as_spheres=True
)
plot.add_text(
    f"{len(residual)} tetrahedra with all four corners on Slab2",
    font_size=16,
    color="#19354c",
    position=(28, 894),
)
direction = slab.points.mean(axis=0)
centre = np.array(slab.center)
plot.camera_position = [centre + direction * 2, centre, (0, 0, 1)]
plot.enable_parallel_projection()
plot.camera.parallel_scale = 0.39
plot.reset_camera_clipping_range()
plot.screenshot(folder / "slab_locked.png")
plot.trame.export_html(folder / "slab_locked.html")
if plot.notebook:
    plot.show(jupyter_backend="html")
plot.close()

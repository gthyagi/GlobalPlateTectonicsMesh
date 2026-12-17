# %% Improve the five isolated slivers in the full Sumatra mesh.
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
grid = pv.read(folder / "embedded.vtu")
cells = grid.cells_dict[pv.CellType.TETRA]
points = grid.points.copy()
before = grid.cell_quality("scaled_jacobian")["scaled_jacobian"]
targets = np.flatnonzero(before < 1e-4)
assert len(targets) == 5 and before.min() > 0
moving = np.unique(cells[targets])
assert len(moving) == 20

slab = pv.read(folder / "slab.vtk")
distance, fixed = cKDTree(points).query(slab.points)
assert distance.max() < 1e-12 and len(np.unique(fixed)) == slab.n_points
wall = grid.extract_surface(algorithm="dataset_surface")["vtkOriginalPointIds"]
assert not np.isin(moving, np.r_[fixed, wall]).any()
with h5py.File(folder / "embedded.h5") as checkpoint:
    assert np.array_equal(checkpoint["geometry/vertices"][:], points)


# %% Use the signed volume and the largest product of incident edge lengths.
def scaled_jacobian(p):
    a, b, c = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    volume6 = np.sum(a * np.cross(b, c), axis=1)
    lengths = np.linalg.norm(p[:, :, None] - p[:, None, :], axis=3)
    lengths[:, range(4), range(4)] = 1
    return np.sqrt(2) * volume6 / lengths.prod(axis=2).max(axis=1)


# %% Minimise motion in each patch. Preserve weak neighbours and limit the
# quality loss of stronger ones to 10%. The small margin keeps targets above 0.01.
def repair(index):
    free = cells[index]
    ids = np.flatnonzero(np.isin(cells, free).any(axis=1))
    patch = cells[ids]
    corners = points[patch]
    old = before[ids]
    np.testing.assert_allclose(scaled_jacobian(corners), old, atol=1e-12)
    floor = np.maximum(0.90 * old, np.minimum(old, 0.0101))
    floor[ids == index] = 0.0101
    length = np.linalg.norm(np.ptp(points[free], axis=0))
    weights = (patch[:, :, None] == free).astype(float)

    def constraints(x):
        delta = x.reshape(4, 3) * length
        return scaled_jacobian(corners + weights @ delta) - floor

    result = minimize(lambda x: x @ x, np.zeros(12), method="SLSQP",
                      bounds=[(-0.1, 0.1)] * 12,
                      constraints={"type": "ineq", "fun": constraints},
                      options={"ftol": 1e-9, "maxiter": 80})
    if not result.success or constraints(result.x).min() < -1e-8:
        raise RuntimeError(f"Cell {index} failed quality constraints. {result.message}")
    return result.x.reshape(4, 3) * length


# %% Validate all tetrahedra together before exporting either format.
updated = points.copy()
for index in targets:
    updated[cells[index]] += repair(index)
grid.points = updated
after = grid.cell_quality("scaled_jacobian")["scaled_jacobian"]
assert after.min() >= 1e-4 and after[targets].min() > 0.01
assert np.all(after >= np.maximum(0.90 * before, np.minimum(before, 0.01)) - 1e-8)
assert np.array_equal(updated[fixed], points[fixed])
assert np.array_equal(updated[wall], points[wall])
motion = 6371 * np.linalg.norm(updated - points, axis=1)
print(f"Minimum scaled Jacobian {before.min():.6g} -> {after.min():.6g}")
print(f"Maximum displacement {motion.max():.3f} km")

# %% Copy the UW3 checkpoint so all topology, labels and metadata are retained.
copyfile(folder / "embedded.h5", folder / "repaired.h5")
with h5py.File(folder / "repaired.h5", "r+") as checkpoint:
    checkpoint["geometry/vertices"][moving] = updated[moving]
grid.save(folder / "repaired.vtu")
np.savetxt(folder / "repair_quality.csv", np.c_[targets, before[targets], after[targets],
           motion[cells[targets]].max(axis=1)], fmt=["%d", "%.10g", "%.10g", "%.6f"],
           delimiter=",", header="vtu_cell_id,before,after,max_motion_km", comments="")

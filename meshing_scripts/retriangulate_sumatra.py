# %% Repair the tetrahedra whose four vertices are fixed on the Sumatra slab.
from pathlib import Path

import numpy as np
import pyvista as pv
import underworld3 as uw
import underworld3.visualisation as vis
from scipy.spatial import cKDTree

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
folder = root / "output/sumatra_slab2_mesh"

# %% Start from the vertex-smoothed checkpoint. Run this cell in a fresh kernel
# if the original regional mesh is still in memory.
mesh = uw.discretisation.Mesh(str(folder / "improved.h5"))
result = mesh.improve_mesh_quality(min_scaled_jacobian=0.01, verbose=True)

# %% Check that the labelled internal triangles still match Slab2.
slab = pv.read(folder / "slab.vtk")
labelled = vis.labelled_facets_to_pv_mesh(result, "Slab")
distance, ids = cKDTree(labelled.points).query(slab.points)
assert distance.max() == 0 and labelled.n_points == slab.n_points
assert set(map(tuple, np.sort(ids[slab.regular_faces], axis=1))) == set(
    map(tuple, np.sort(labelled.regular_faces, axis=1))
)
dm = result.dm
start, end = dm.getHeightStratum(1)
faces = dm.getStratumIS("Slab", result.boundaries.Slab.value).getIndices().copy()
faces = faces[(faces >= start) & (faces < end)]
assert len(faces) == slab.n_faces
assert all(dm.getSupportSize(int(face)) == 2 for face in faces)

# %% Save separately and check signed element quality in the volume export.
result.write(str(folder / "quality.h5"), petsc_format=True)
result.vtk(str(folder / "quality.vtu"))
volume = pv.read(folder / "quality.vtu")
quality = volume.cell_quality("scaled_jacobian")["scaled_jacobian"]
print(f"{len(faces):,} slab faces, {volume.n_cells:,} tetrahedra")
print(f"Minimum scaled Jacobian {quality.min():.8f}")
print(f"Cells below 0.01: {np.count_nonzero(quality < 0.01)}")
assert quality.min() >= 0.01

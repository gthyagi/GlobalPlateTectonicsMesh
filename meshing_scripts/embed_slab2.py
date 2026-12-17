# %% [markdown]
# # Embed a Sumatra Slab2 patch in UW3
#
# Build a spherical mesh in which the slab surface is a set of shared
# tetrahedron faces. The slab has no assigned thickness or slip law.
# Run the cells in order with the UW3 `amr-dev` kernel.

# %%
from contextlib import contextmanager
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import underworld3 as uw
from IPython import get_ipython
from IPython.display import Image, display

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
data = root / "data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT"
output = root / "output/slab2"
views = output / "views"
views.mkdir(parents=True, exist_ok=True)
interactive = True  # Set False for inline PNGs instead of interactive HTML.
R = 6371.0  # Earth radius in km

# %% Local axes and shared PyVista settings
# East, north and up at the patch centre orient the camera and section planes.
# Each view is saved as HTML and PNG under output/slab2/views/.
centre = np.radians(100.5)
east = np.array([-np.sin(centre), np.cos(centre), 0])
up = np.array(uw.coordinates.geographic_to_cartesian(100.5, -1.5, 0, a=R, b=R)) / R
north = np.cross(up, east)
mesh_style = dict(color="#cfdeeb", show_edges=True, edge_color="#57728a", lighting=False)


@contextmanager
def view(name):
    """Save each view and display it in the interactive window."""
    path = views / name
    plot = pv.Plotter(off_screen=True, window_size=(1000, 670))
    try:
        plot.set_background("#f5f8fb")
        yield plot
        plot.view_vector(0.65 * east - north + 0.55 * up, viewup=up)
        plot.camera.zoom(1.18)
        plot.screenshot(path.with_suffix(".png"))
        plot.trame.export_html(path.with_suffix(".html"))
    finally:
        plot.close()

    if get_ipython() is None:
        return
    if interactive:
        page = escape(path.with_suffix(".html").read_text())
        frame = f'<iframe title="{name}" width="100%" height="560" srcdoc="{page}"></iframe>'
        display({"text/html": frame}, raw=True)
    else:
        display(Image(filename=str(path.with_suffix(".png"))))


def add_depth(plot, geometry, limits=(20, 120), **style):
    geometry["Depth (km)"] = R * (1 - np.linalg.norm(geometry.points, axis=1))
    plot.add_mesh(geometry, scalars="Depth (km)", cmap="viridis_r", clim=limits,
                  scalar_bar_args={"color": "#213754", "fmt": "%.0f"}, **style)


# %% [markdown]
# ## 1. Load Sumatra depths
#
# Slab2 stores longitude and latitude in degrees and depth in kilometres,
# negative below the surface. UW3 expects positive-down depth. The red marker
# shows where the selected patch lies beneath the Earth's surface.

# %%
lon, lat, z = np.loadtxt(data / "sum_slab2_dep_02.23.18.xyz", delimiter=",", unpack=True)
valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(z)
lon, lat, depth = lon[valid], lat[valid], -z[valid]
# Equal axes define a sphere. Divide by R to match the mesh's unit outer radius.
xyz = uw.coordinates.geographic_to_cartesian(lon, lat, depth, a=R, b=R)
points = np.column_stack(xyz) / R

with view("01_sumatra") as plot:
    add_depth(plot, pv.PolyData(points), (0, 700), point_size=3)
    plot.add_mesh(pv.Sphere(radius=0.012, center=up), color="#ef4938")

# %% [markdown]
# ## 2. Select a complete 21 × 21 grid
#
# The 100–101°E, 2–1°S window has a sample every 0.05° in both directions.
# Check each location before triangulating so missing values cannot leave
# triangles spanning gaps in the data.

# %%
window = (100 <= lon) & (lon <= 101) & (-2 <= lat) & (lat <= -1)
patch = points[window]
axis = np.arange(21) * 0.05
grid = np.array(np.meshgrid(100 + axis, -2 + axis)).reshape(2, -1).T
samples = np.column_stack((lon[window], lat[window]))
order = np.lexsort((samples[:, 0], samples[:, 1]))
np.testing.assert_allclose(samples[order], grid, atol=1e-8, rtol=0)
assert 0 < depth[window].min() <= depth[window].max() < 175

with view("02_samples") as plot:
    add_depth(plot, pv.PolyData(patch), point_size=10, render_points_as_spheres=True)

# %% [markdown]
# ## 3. Triangulate the slab
#
# UW3 connects the 441 samples into an open sheet of 800 triangles.
# Inspect the edges for gaps or folds before embedding the sheet.

# %%
slab = uw.meshing.FaultSurface("Slab", patch)
slab.triangulate()
surface = pv.PolyData.from_regular_faces(slab.points, slab.triangles)

with view("03_triangles") as plot:
    add_depth(plot, surface, show_edges=True, edge_color="#23344c")

# %% [markdown]
# ## 4. Build a spherical mesh
#
# The mesh extends 0.5° beyond the patch on each side and down to 175 km.
# The shallow end is only 29 km deep, so the tetrahedra must be small enough
# for UW3 to remesh around the slab without reaching the surface.

# %%
background = uw.meshing.RegionalSphericalBox(
    SWcorner=[99.5, -2.5], NEcorner=[101.5, -0.5],
    radiusOuter=1.0, radiusInner=1 - 175 / R,
    numElementsLon=28, numElementsLat=28, numElementsDepth=22,
    simplex=True, filename=str(output / "background.msh"),
)
background.vtk(str(output / "background.vtu"))
base = pv.read(output / "background.vtu")
with view("04_background") as plot:
    plot.add_mesh(base, **mesh_style)

# %% [markdown]
# ## 5. Embed the slab
#
# `add_conforming_sheet` rebuilds nearby tetrahedra so their faces follow
# the input triangles. The cutaway hides the southern half of the volume
# to show the original sheet in orange. The mesh itself stays intact.

# %%
mesh = background.add_conforming_sheet(slab.points, slab.triangles, name="Slab")
mesh.vtk(str(output / "embedded.vtu"))
volume = pv.read(output / "embedded.vtu")

with view("05_cutaway") as plot:
    plot.add_mesh(volume.clip(normal=north, origin=up, invert=False), **mesh_style)
    plot.add_mesh(surface, color="#ff793f", lighting=False)
    plot.add_mesh(base.extract_feature_edges(feature_angle=45), color="#728698")

# %% [markdown]
# ## 6. Verify the Slab label
#
# Read the `Slab` label from the new mesh. Each of the 800 triangles should
# have a tetrahedron on both sides. An exterior face would have only one.

# %%
dm = mesh.dm
faces = dm.getStratumIS("Slab", mesh.boundaries.Slab.value).getIndices().copy()
first, end = dm.getHeightStratum(1)
faces = faces[(faces >= first) & (faces < end)]
assert len(faces) == slab.n_triangles == 800
assert all(dm.getSupportSize(int(face)) == 2 for face in faces)
start, stop = dm.getHeightStratum(0)
print(f"{stop - start:,} tetrahedra, {len(faces)} internal Slab faces")

# %% Reconstruct the surface from the labelled PETSc faces.
# The dark outline should follow the four sides of the patch, 20 edges per side.
section = dm.getCoordinateSection()
coordinates = dm.getCoordinatesLocal()
corners = np.array([dm.getVecClosure(section, coordinates, int(face)) for face in faces])
vertices, ids = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
labelled = pv.PolyData.from_regular_faces(vertices, ids.reshape(-1, 3))
rim = labelled.extract_feature_edges(
    feature_edges=False, manifold_edges=False, non_manifold_edges=False
)
assert rim.n_cells == 80
with view("06_labelled_faces") as plot:
    add_depth(plot, labelled, lighting=False)
    plot.add_mesh(rim, color="#142c45", line_width=5)

# %% [markdown]
# ## 7. Save the mesh and inspect two perpendicular slices
#
# The HDF5 file preserves the mesh labels. The VTK file holds the original
# slab for comparison with the east–west and north–south sections.

# %%
mesh.write(str(output / "embedded.h5"), petsc_format=True)
slab.to_vtk(str(output / "slab.vtk"))
cross_section = volume.slice(normal=north, origin=up)

with view("07_saved_mesh") as plot:
    plot.add_mesh(cross_section, **mesh_style)
    plot.add_mesh(volume.slice(normal=east, origin=up), **mesh_style)
    plot.add_mesh(surface, color="#ff793f", lighting=False)

# %% [markdown]
# ## 8. Trace the interface on the central section
#
# The 3D view traces the labelled faces in red. The 2D plot below cuts
# the original slab along the same plane. Both traces should follow the
# edges of the sliced tetrahedra.

# %%
trace = labelled.slice(normal=north, origin=up)
with view("08_section") as plot:
    plot.add_mesh(cross_section, **mesh_style)
    plot.add_mesh(trace, color="#c23216", line_width=6)

# %% Compare the mesh with the original slab in kilometres.
fig, ax = plt.subplots(figsize=(10, 7))
original = surface.slice(normal=north, origin=up)
for lines, colour, width in [(cross_section.extract_all_edges(), "#8b9eb0", 0.4),
                             (original, "#b73319", 2.5)]:
    edges = lines.lines.reshape(-1, 3)[:, 1:]
    distance = R * (lines.points @ east)
    depth_km = R * (1 - np.linalg.norm(lines.points, axis=1))
    ax.plot(distance[edges].T, depth_km[edges].T, color=colour, lw=width)

ax.set(xlabel="Eastward distance from 100.5°E (km)", ylabel="Depth (km)",
       title="Sumatra  |  Slab2 interface in the UW3 mesh", ylim=(175, 0))
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(output / "section.png", dpi=150)
if get_ipython() is None:
    plt.close(fig)
else:
    plt.show()

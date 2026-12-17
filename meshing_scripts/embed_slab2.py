# %% [markdown]
# # Embed a Slab2 surface in an Underworld3 mesh
#
# Run the cells in order using the **UW3 amr-dev** Python kernel, in serial. The result is an
# open, curved sheet of internal triangular faces named `Slab`. The tetrahedra on both sides
# share those faces. We leave the nodes connected here. Slip mechanics would be a separate
# step.
#
# ## 1. Locate the Sumatra depth grid
#
# Use the [local data link](../data/README.md). Start the kernel in the repository root or in
# `meshing_scripts/`.

# %%
from pathlib import Path
import matplotlib.pyplot as plt
import pyvista as pv
import numpy as np
import underworld3 as uw

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
data = root / "data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT"
output = root / "output/slab2"
output.mkdir(exist_ok=True, parents=True)

# %% [markdown]
# ### View the geometry in 3D
#
# Drag to rotate, scroll to zoom and shift-drag to pan. Each view is also saved in
# `output/slab2/views/` as a standalone HTML file and a PNG. If your notebook viewer restricts
# interactive content, set `interactive = False` below. All coordinates use the same
# Earth-centred frame. The camera looks from the south-east with local up towards the top.

# %%
from html import escape
from IPython import get_ipython
from IPython.display import Image, display

interactive = True
views = output / "views"
views.mkdir(exist_ok=True)
R = 6371.0
centre = np.radians(100.5)
east = np.array([-np.sin(centre), np.cos(centre), 0])
up = np.array(uw.coordinates.geographic_to_cartesian(100.5, -1.5, 0, a=R, b=R)) / R
north = np.cross(up, east)


def scene():
    plot = pv.Plotter(off_screen=True, window_size=(1000, 670))
    plot.set_background("#f5f8fb")
    return plot


def show(plot, name):
    plot.camera_position = [plot.center + 0.65 * east - north + 0.55 * up, plot.center, up]
    plot.reset_camera()
    plot.camera.zoom(1.18)
    plot.screenshot(views / f"{name}.png")
    page = views / f"{name}.html"
    plot.trame.export_html(page)
    plot.close()
    if get_ipython() is None:
        print(f"Saved {page}")
        return
    if interactive:
        html = escape(page.read_text())
        frame = (f'<iframe title="{name}" width="100%" height="560" '
                     f'style="border:0" srcdoc="{html}"></iframe>')
        display({'text/html': frame}, raw=True)
    else:
        display(Image(filename=str(views / f"{name}.png")))


def depth_view(plot, geometry, limits, **style):
    geometry["Depth (km)"] = R * (1 - np.linalg.norm(geometry.points, axis=1))
    plot.add_mesh(geometry, scalars="Depth (km)", cmap="viridis_r", clim=limits,
                  scalar_bar_args={"color": "#213754", "fmt": "%.0f", "n_labels": 5},
                  **style)


def rock(plot, grid):
    plot.add_mesh(grid, color="#cfdeeb", show_edges=True, edge_color="#57728a",
                  diffuse=0.6, ambient=0.4)

# %% [markdown]
# **1 · Regional context.** The red marker locates the surface above the centre of the
# selected patch on the full Sumatra grid. Colour shows depth below the spherical surface.

# %%
lon, lat, z = np.loadtxt(data / "sum_slab2_dep_02.23.18.xyz", delimiter=",", unpack=True)
valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(z)
coords = uw.coordinates.geographic_to_cartesian(lon[valid], lat[valid], -z[valid], a=R, b=R)
cloud = pv.PolyData(np.column_stack(coords) / R)
plot = scene()
depth_view(plot, cloud, (0, 700), point_size=3)
plot.add_mesh(pv.Sphere(radius=0.012, center=up), color="#ef4938")
show(plot, "01_sumatra")

# %% [markdown]
# ## 2. Select a complete patch
#
# The USGS file stores longitude, latitude and signed elevation in kilometres. Reverse the
# sign for positive-down depth. We use **100–101°E, 2–1°S** so the shallow end has room below
# the top boundary. Check for a complete 21 × 21 grid before triangulating. A full slab would
# need its clipping polygon to preserve gaps and concave edges.

# %%
window = (100 <= lon) & (lon <= 101) & (-2 <= lat) & (lat <= -1)
lon, lat, depth = lon[window], lat[window], -z[window]
# Do not let triangulation bridge missing samples in this patch.
axis = np.arange(21) * 0.05
grid = np.array(np.meshgrid(100 + axis, -2 + axis)).reshape(2, -1).T
order = np.lexsort((lon, lat))
np.testing.assert_allclose(np.column_stack((lon, lat))[order], grid, atol=1e-8, rtol=0)
assert np.isfinite(depth).all() and 0 < depth.min() <= depth.max() < 175
print(f"{len(depth)} samples, {depth.min():.2f}–{depth.max():.2f} km deep")

# %%
# UW3 returns kilometres. Scale the sample coordinates to Earth radii.
xyz = uw.coordinates.geographic_to_cartesian(lon, lat, depth, a=R, b=R)
points = np.column_stack(xyz) / R
plot = scene()
depth_view(plot, pv.PolyData(points), (20, 120), point_size=10, render_points_as_spheres=True)
show(plot, "02_samples")

# %% [markdown]
# ## 3. Triangulate the spherical patch
#
# Start with a **sphere**. The same radius applies to the depth conversion and mesh, and the
# outer surface has radius one. This keeps the geometry easy to check. For data tied to an
# ellipsoid, use matching axes and a geographic mesh throughout.
#
# UW3 returns Cartesian coordinates in km. Divide by the Earth radius to express them in mesh
# units.

# %%
slab = uw.meshing.FaultSurface("Slab", points)
slab.triangulate()
print(f"{slab.n_triangles} slab triangles")

# %%
surface = pv.PolyData.from_regular_faces(slab.points, slab.triangles)
plot = scene()
depth_view(plot, surface, (20, 120), show_edges=True, edge_color="#23344c")
show(plot, "03_triangles")

# %% [markdown]
# ## 4. Build a surrounding tetrahedral mesh
#
# The box extends half a degree beyond each edge of the sheet and down to 175 km. UW3 needs
# space to replace cells near the interface without reaching an unrelated wall. A coarser grid
# can fail even when every sample is inside the box.

# %%
background = uw.meshing.RegionalSphericalBox(
    SWcorner=[99.5, -2.5], NEcorner=[101.5, -0.5],
    radiusOuter=1.0, radiusInner=1 - 175 / R,
    numElementsLon=28, numElementsLat=28, numElementsDepth=22,
    simplex=True, filename=str(output / "background.msh"),
)

# %%
background.vtk(str(output / "background.vtu"))
base = pv.read(output / "background.vtu")
plot = scene()
rock(plot, base)
show(plot, "04_background")

# %% [markdown]
# ## 5. Embed the sheet
#
# This is the key call. UW3 rebuilds the tetrahedra around the sheet and returns a new mesh.
# The original background mesh remains available. Keep the original triangle connectivity for
# this curved surface.

# %%
mesh = background.add_conforming_sheet(slab.points, slab.triangles, name="Slab")

# %% [markdown]
# **Cutaway.** Remove the southern part of the mesh from the view to reveal the input surface
# in orange. Only the view is clipped. The next step extracts the actual labelled faces.

# %%
mesh.vtk(str(output / "embedded.vtu"))
volume = pv.read(output / "embedded.vtu")
plot = scene()
rock(plot, volume.clip(normal=north, origin=up, invert=False))
plot.add_mesh(surface, color="#ff793f", show_edges=True, edge_color="#813c2a")
plot.add_mesh(base.extract_feature_edges(feature_angle=45), color="#728698")
show(plot, "05_cutaway")

# %% [markdown]
# ## 6. Verify the internal faces
#
# Each triangle must have two neighbouring volume cells. A triangle on an outer wall would
# have only one. The label belongs to the new mesh.

# %%
dm = mesh.dm
tag = mesh.boundaries.Slab.value
faces = dm.getStratumIS("Slab", tag).getIndices().copy()
first, end = dm.getHeightStratum(1)  # Faces in the PETSc mesh
faces = faces[(faces >= first) & (faces < end)]
assert len(faces) == slab.n_triangles == 800
assert all(dm.getSupportSize(int(face)) == 2 for face in faces)
start, stop = dm.getHeightStratum(0)
print(f"{stop - start:,} tetrahedra, {len(faces)} internal Slab faces")

# %% [markdown]
# **Check the label in 3D.** Read the triangle corners directly from the labelled PETSc faces.
# The dark perimeter marks the free rim of the sheet.

# %%
section = dm.getCoordinateSection()
coordinates = dm.getCoordinatesLocal()
corners = np.array([dm.getVecClosure(section, coordinates, int(face)) for face in faces])
vertices, ids = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
labelled = pv.PolyData.from_regular_faces(vertices, ids.reshape(-1, 3))
rim = labelled.extract_feature_edges(
    boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False
)
assert rim.n_cells == 80
plot = scene()
depth_view(plot, labelled, (20, 120), lighting=False)
plot.add_mesh(rim, color="#142c45", line_width=5)
show(plot, "06_labelled_faces")

# %% [markdown]
# ## 7. Save the result
#
# The PETSc HDF5 mesh retains the labels. The VTU file contains the volume for viewing, and
# the VTK file contains the original surface for comparison. Rerunning replaces these outputs.
# The earlier cutaway cell wrote the volume to VTU. Here we view the saved surface and volume
# together with two perpendicular cuts.

# %%
mesh.write(str(output / "embedded.h5"), petsc_format=True)
slab.to_vtk(str(output / "slab.vtk"))

# %%
saved = pv.read(output / "embedded.vtu")
plot = scene()
for direction in (east, north):
    rock(plot, saved.slice(normal=direction, origin=up))
plot.add_mesh(pv.read(output / "slab.vtk"), color="#ff793f", lighting=False)
show(plot, "07_saved_mesh")

# %% [markdown]
# ## 8. Inspect a section through the slab
#
# Cut the volume and original surface with the same plane. The red line should follow edges of
# the grey cells. The section is a visual check alongside the face test above.

# %%
plot = scene()
rock(plot, volume.slice(normal=north, origin=up))
trace = labelled.slice(normal=north, origin=up)
plot.add_mesh(trace, color="#c23216", line_width=6)
show(plot, "08_section")

# %%
fig, ax = plt.subplots(figsize=(10, 7))
for file, colour, width in [("embedded.vtu", "#8b9eb0", 0.4), ("slab.vtk", "#b73319", 2.5)]:
    section = pv.read(output / file).slice(normal=north, origin=up)
    lines = section.extract_all_edges() if file.endswith("vtu") else section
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

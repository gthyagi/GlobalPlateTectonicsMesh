# %% [markdown]
# # Embed a Sumatra Slab2 patch in UW3
#
# Build a spherical mesh in which the slab surface is a set of shared
# tetrahedron faces. The slab has no assigned thickness or slip law.
# Run in order with the UW3 `amr-dev` kernel. Plots appear below each cell.

# %%
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyvista as pv
import underworld3 as uw
import underworld3.visualisation as vis

# %% Data paths and settings
root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
data = root / "data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT"
output = root / "output" / "sumatra_slab2_mesh"
output.mkdir(parents=True, exist_ok=True)
R = 6371.0  # Earth radius in km

# %% Local axes and shared PyVista settings
# East, north and up at the patch centre orient the camera and section planes.
# Each view is saved as HTML and PNG in the same directory as the mesh.
centre = np.radians(100.5)
east = np.array([-np.sin(centre), np.cos(centre), 0])
up = np.array(uw.coordinates.geographic_to_cartesian(100.5, -1.5, 0, a=R, b=R)) / R
north = np.cross(up, east)
mesh_style = dict(color="#cfdeeb", show_edges=True, edge_color="#57728a", lighting=False)


def fit_view(plot, margin=0.06, footer=0.0):
    """Fit the projected geometry without distorting the spherical mesh."""
    plot.enable_parallel_projection()
    camera = plot.camera
    camera.OrthogonalizeViewUp()
    axes = np.array([np.cross(camera.direction, camera.up), camera.up])
    xy = np.vstack([mesh.points for mesh in plot.meshes]) @ axes.T
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    width, height = hi - lo
    aspect = plot.window_size[0] / plot.window_size[1]
    scale = max(width / (aspect * (1 - 2 * margin)), height / (1 - 2 * margin - footer))

    # Shift the mesh above the depth legend while keeping the viewing direction.
    centre = (lo + hi) / 2 - [0, footer * scale / 2]
    shift = (centre - axes @ camera.focal_point) @ axes
    camera.position += shift
    camera.focal_point += shift
    camera.parallel_scale = scale / 2
    plot.reset_camera_clipping_range()


def show_view(plot, title, margin=0.06, footer=0.0):
    """Fit the output to the notebook pane or a resizable desktop window."""
    if plot.notebook:
        from IPython.display import display

        # Keep the camera's aspect ratio as the VS Code output pane changes width.
        width, height = plot.window_size
        widget = plot.show(
            jupyter_backend="html", return_viewer=True,
            jupyter_kwargs={"width": "calc(100% - 2px)", "height": "calc(100% - 2px)"},
        )
        widget.layout.width = "100%"
        widget.value = f'<div style="aspect-ratio: {width} / {height}">{widget.value}</div>'
        display(widget)
        return

    def resize(window, event):
        if min(window.GetSize()) > 0:
            fit_view(plot, margin, footer)

    plot.render_window.AddObserver("WindowResizeEvent", resize)
    plot.show(title=title)


@contextmanager
def view(name):
    """Display inline in Jupyter or in a native window from the terminal."""
    path = output / name
    plot = pv.Plotter(window_size=(1000, 670))
    try:
        plot.set_background("#f5f8fb")
        yield plot
        plot.view_vector(0.65 * east - north + 0.55 * up, viewup=up)
        footer = 0.13 if plot.scalar_bars else 0.0
        fit_view(plot, footer=footer)
        # Save the initial camera view before the user rotates or closes the window.
        if not plot.off_screen:
            plot.show(title=name, interactive=False, auto_close=False)
        plot.screenshot(path.with_suffix(".png"))
        plot.trame.export_html(path.with_suffix(".html"))
        show_view(plot, name, footer=footer)
    finally:
        plot.close()


def add_depth(plot, geometry, **style):
    geometry["Depth (km)"] = R * (1 - np.linalg.norm(geometry.points, axis=1))
    plot.add_mesh(geometry, scalars="Depth (km)", cmap="viridis_r",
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
    add_depth(plot, pv.PolyData(points), point_size=3)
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
base = vis.mesh_to_pv_mesh(background, jupyter_backend="html")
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
volume = vis.mesh_to_pv_mesh(mesh, jupyter_backend="html")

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

# %% Inspect the UW3 interface and its 20 boundary edges per side.
labelled = vis.labelled_facets_to_pv_mesh(mesh, "Slab")
assert labelled.n_faces == len(faces)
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
original = surface.slice(normal=north, origin=up)
plot = pv.Plotter(window_size=(1100, 800))
for lines, colour, width in [(cross_section.extract_all_edges(), "#8b9eb0", 1),
                             (original, "#b73319", 4)]:
    distance = R * (lines.points @ east)
    depth_km = R * (1 - np.linalg.norm(lines.points, axis=1))
    lines.points = np.column_stack((distance, depth_km, np.zeros_like(distance)))
    plot.add_mesh(lines, color=colour, line_width=width)

# Look along the section normal with increasing depth down the page.
plot.view_vector((0, 0, -1), viewup=(0, -1, 0))
fit_view(plot, margin=0.12)
plot.show_bounds(xtitle="East (km)", ytitle="Depth (km)", show_zaxis=False,
                 n_xlabels=5, n_ylabels=6, fmt="%.0f")
if not plot.off_screen:
    plot.show(title="Sumatra section", interactive=False, auto_close=False)
plot.screenshot(output / "section.png")
show_view(plot, "Sumatra section", margin=0.12)
plot.close()

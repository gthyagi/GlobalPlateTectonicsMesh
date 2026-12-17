# %% [markdown]
# # Test native UW3 embedding of the full Sumatra Slab2 surface
#
# Use the full 0.05° depth grid to build a regional spherical shell with shared
# tetrahedron faces. The slab has no assigned thickness or slip law.
# Run in order with the UW3 `amr-dev` kernel. Plots appear below each cell.

# %%
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree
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
shell_depth = 1000.0
southwest, northeast = [87, -16], [138, 31]
nx, ny, nz = 13, 12, 3
levels = 2  # Local refinement levels after the initial uniform refinement

# %% Local axes and shared PyVista settings
# East, north and up at the section centre orient the camera and section planes.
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
def view(name, *, section=False):
    """Display inline in Jupyter or in a native window from the terminal."""
    path = output / name
    plot = pv.Plotter(window_size=(1000, 670))
    try:
        plot.set_background("#f5f8fb")
        yield plot
        if section:
            plot.view_vector(0.35 * east - north + 0.25 * up, viewup=up)
        else:
            plot.view_vector(up + 0.16 * east - 0.12 * north, viewup=north)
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
# ## 1. Read the complete Sumatra model
#
# Slab2 records negative depths in km. Keep every finite sample and use
# the original grid indices to distinguish neighbouring points from gaps.

# %%
lon, lat, z = np.loadtxt(data / "sum_slab2_dep_02.23.18.xyz", delimiter=",", unpack=True)
valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(z)
lon, lat, depth = lon[valid], lat[valid], -z[valid]
assert 0 < depth.min() <= depth.max() < shell_depth
xyz = uw.coordinates.geographic_to_cartesian(lon, lat, depth, a=R, b=R)
points = np.column_stack(xyz) / R
print(f"{len(points):,} samples at depths of {depth.min():.2f}–{depth.max():.2f} km")

with view("01_sumatra") as plot:
    add_depth(plot, pv.PolyData(points), point_size=3)

# %% [markdown]
# ## 2. Build the regional background
#
# UW3 provides the curved regional shell. The orange points show the footprint
# of the slab projected onto the outer sphere, before depth is applied.

# %%
inner = 1 - shell_depth / R
background = uw.meshing.RegionalSphericalBox(
    SWcorner=southwest, NEcorner=northeast,
    radiusOuter=1.0, radiusInner=inner,
    numElementsLon=nx, numElementsLat=ny, numElementsDepth=nz,
    simplex=True, refinement=1,
    filename=str(output / "background.msh"),
)
upper = vis.labelled_facets_to_pv_mesh(background, "Upper")
directions = points / np.linalg.norm(points, axis=1)[:, None]

with view("02_footprint") as plot:
    plot.add_mesh(upper, **mesh_style)
    plot.add_points(directions, color="#f06b37", point_size=3)

# %% [markdown]
# ## 3. Triangulate the full depth grid
#
# Work in grid indices so a triangle cannot span a missing row or column.
# Keep the measured 3D positions and supply this connectivity directly to UW3.

# %%
ij = np.rint(np.column_stack((lon, lat)) / 0.05).astype(int)
assert len(np.unique(ij, axis=0)) == len(points)
cells = Delaunay(ij).simplices
triangles = cells[(np.ptp(ij[cells], axis=1) <= 1).all(axis=1)]
assert len(np.unique(triangles)) == len(points)
surface = pv.PolyData.from_regular_faces(points, triangles)
print(f"{surface.n_faces:,} triangles, {surface.n_open_edges:,} rim edges")
with view("03_surface") as plot:
    add_depth(plot, surface, lighting=False)
surface.save(output / "slab.vtk")

# %% [markdown]
# ## 4. Refine near the trench
#
# Use the shallow part of Slab2 as a proxy for the trench. The target edge
# length grows with distance from it. The level limit bounds refinement,
# so inspect the actual mesh before attempting the full sheet.

# %%
shallow = points[depth <= 40]
if not len(shallow):
    raise ValueError("The grid has no samples within 40 km of the surface.")
trench = cKDTree(shallow)


def trench_metric(centres):
    distance, _ = trench.query(centres[:, :3])
    target = 1.0 / R + 0.9 * distance
    return 1.0 / target**2


refined = background.adapt(trench_metric, max_levels=levels, verbose=True)
refined.vtk(str(output / "refined.vtu"))
grid = pv.read(output / "refined.vtu")
start, stop = background.dm.getHeightStratum(0)
print(f"Regional mesh refined from {stop-start:,} to {grid.n_cells:,} tetrahedra")
# A point can lie inside the region but still share a tetrahedron with a wall.
containing = grid.find_containing_cell(points)
assert np.all(containing >= 0), "Some Slab2 samples lie outside the regional mesh"
skin = grid.extract_surface(algorithm="dataset_surface")
at_wall = np.isin(containing, skin.cell_data["vtkOriginalCellIds"])
print(f"{at_wall.sum():,} slab samples in boundary tetrahedra")

with view("04_refined") as plot:
    plot.add_mesh(vis.labelled_facets_to_pv_mesh(refined, "Upper"), **mesh_style)
    if at_wall.any():
        # Highlight locations where the sheet may be too close to a wall.
        plot.add_points(directions[at_wall], color="#f06b37", point_size=3)

# %% Inspect the input sheet against the refined mesh before cutting it.
with view("05_cutaway") as plot:
    for side in ("Lower", "North", "West", "East"):
        plot.add_mesh(vis.labelled_facets_to_pv_mesh(refined, side), **mesh_style)
    plot.add_mesh(surface, color="#ff793f", lighting=False)

# %% [markdown]
# ## 5. Embed the sheet using UW3
#
# This can take several minutes. If the remeshing cavity reaches a wall,
# UW3 raises an error. The saved slab and refined background are inputs only.

# %%
mesh = None  # Discard a previous notebook result if this attempt fails.
mesh = refined.add_conforming_sheet(points, triangles, name="Slab", verbose=True)

# %% [markdown]
# ## 6. Check the embedded interface
#
# Every labelled triangle must have a tetrahedron on each side. Compare the
# extracted UW3 vertices with the original data to detect any displacement.

# %%
dm = mesh.dm
first, end = dm.getHeightStratum(1)
faces = dm.getStratumIS("Slab", mesh.boundaries.Slab.value).getIndices().copy()
faces = faces[(faces >= first) & (faces < end)]
assert len(faces) == len(triangles)
assert all(dm.getSupportSize(int(face)) == 2 for face in faces)
labelled = vis.labelled_facets_to_pv_mesh(mesh, "Slab")
assert labelled.n_points == len(points) and labelled.n_faces == len(triangles)
error, ids = cKDTree(labelled.points).query(points)
assert error.max() < 1e-12 and len(np.unique(ids)) == len(points)
mesh.vtk(str(output / "embedded.vtu"))
volume = pv.read(output / "embedded.vtu")
print(f"{volume.n_cells:,} tetrahedra, {len(faces):,} internal Slab faces")
quality = volume.cell_quality("scaled_jacobian")["scaled_jacobian"]
assert quality.min() > 0
print(f"Minimum scaled Jacobian {quality.min():.3g}. Check element quality before solving.")

rim = labelled.extract_feature_edges(
    feature_edges=False, manifold_edges=False, non_manifold_edges=False
)
assert rim.n_cells == surface.n_open_edges
with view("06_labelled_faces") as plot:
    add_depth(plot, labelled, lighting=False)
    plot.add_mesh(rim, color="#142c45", line_width=3)

# %% [markdown]
# ## 7. Save the mesh and inspect the full slab
#
# The PETSc file retains the Slab label. The VTK file contains the input sheet.

# %%
mesh.write(str(output / "embedded.h5"), petsc_format=True)
with view("07_saved_mesh", section=True) as plot:
    add_depth(plot, labelled, lighting=False)
    plot.add_mesh(labelled.slice(normal=north, origin=up), color="red", line_width=5)

# %% [markdown]
# ## 8. Inspect an east–west section near Sumatra
#
# Zoom the section to 800 km on either side of the centre. Compare the
# labelled mesh trace in red with the original slab in the depth plot.

# %%
cross_section = volume.slice(normal=north, origin=up)
for side in (east, -east):
    cross_section = cross_section.clip(normal=side, origin=side * 800 / R)
trace = labelled.slice(normal=north, origin=up)
with view("08_section", section=True) as plot:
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

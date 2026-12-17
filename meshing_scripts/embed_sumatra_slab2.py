# %% [markdown]
# # Embed the full Sumatra Slab2 surface in UW3
#
# Use the full 0.05° depth grid to build a regional spherical shell with shared
# tetrahedron faces. The slab has no assigned thickness or slip law.
# Run in order with the UW3 `amr-dev` kernel. Plots appear below each cell.

# %%
from contextlib import contextmanager
from enum import Enum
from pathlib import Path

import meshio
import numpy as np
from scipy.ndimage import distance_transform_edt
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
shell_depth = 1000.0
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
    SWcorner=[87, -16], NEcorner=[138, 31],
    radiusOuter=1.0, radiusInner=inner,
    numElementsLon=26, numElementsLat=24, numElementsDepth=5, simplex=True,
    filename=str(output / "background.msh"),
)
upper = vis.labelled_facets_to_pv_mesh(background, "Upper")
directions = points / np.linalg.norm(points, axis=1)[:, None]

with view("02_footprint") as plot:
    plot.add_mesh(upper, **mesh_style)
    plot.add_points(directions, color="#f06b37", point_size=3)

# %% [markdown]
# ## 3. Triangulate the footprint on the sphere
#
# Add a transition from the 0.05° grid to the regional grid outside the slab.
# A gnomonic projection keeps the four great-circle edges straight.
# Only triangles inside one original grid cell can carry the Slab label.

# %%
spacing = 0.05
ij = np.rint((np.column_stack((lon, lat)) - [lon.min(), lat.min()]) / spacing).astype(int)
assert len(np.unique(ij, axis=0)) == len(points)
padding = 64
mask = np.zeros(ij.max(axis=0) + 1 + 2 * padding, dtype=bool)
mask[tuple((ij + padding).T)] = True
distance = distance_transform_edt(~mask)

# Double the spacing in successive bands outside the data footprint.
bands = []
for step in (2, 4, 8, 16, 32):
    sampled = distance[::step, ::step]
    indices = np.argwhere((sampled >= step) & (sampled < 2 * step))
    x, y = (indices * step - padding).T * spacing + np.array([[lon.min()], [lat.min()]])
    bands.append(np.column_stack(uw.coordinates.geographic_to_cartesian(x, y, 0, a=1, b=1)))

tree = cKDTree(directions)
outside = upper.points[tree.query(upper.points)[0] > np.radians(60 * spacing)]
region = np.vstack([directions, *bands, outside])
# Project onto a plane tangent to the equator at the central meridian.
angle = np.radians(112.5)
radial = np.array([np.cos(angle), np.sin(angle), 0])
across = np.array([-np.sin(angle), np.cos(angle), 0])
xy = np.column_stack((region @ across, region[:, 2])) / (region @ radial)[:, None]
lo, hi = xy[-len(outside):].min(axis=0), xy[-len(outside):].max(axis=0)
assert np.all((xy[:-len(outside)] > lo) & (xy[:-len(outside)] < hi))
# Snap round-off along each straight edge to avoid slivers on the walls.
for bound in (lo, hi):
    xy = np.where(np.isclose(xy, bound, atol=1e-10, rtol=0), bound, xy)
footprint = Delaunay(xy)
shell_faces = footprint.simplices
local = shell_faces[(shell_faces < len(points)).all(axis=1)]
triangles = local[(np.ptp(ij[local], axis=1) <= 1).all(axis=1)]
assert len(np.unique(triangles)) == len(points)
surface = pv.PolyData.from_regular_faces(points, triangles)
print(f"{surface.n_faces:,} triangles, {surface.n_open_edges:,} rim edges")

with view("03_surface") as plot:
    add_depth(plot, surface, lighting=False)

# %% [markdown]
# ## 4. Fit a radial layer to the slab
#
# At the shallow end only 3 km separate the slab and the free surface.
# Construct the mesh around the measured interface. Outside the footprint,
# taper the intermediate layer to mid-shell depth and leave it unlabelled.

# %%
extra = region[len(points):]
gap, nearest = tree.query(extra)
weight = np.clip(gap / np.radians(4), 0, 1)
extra_depth = (1 - weight) * depth[nearest] + weight * shell_depth / 2
middle = np.vstack([points, extra * (1 - extra_depth[:, None] / R)])
nodes = np.vstack([region, middle, inner * region])
n = len(region)

with view("04_regional_layer") as plot:
    layer = pv.PolyData.from_regular_faces(middle, shell_faces)
    plot.add_mesh(layer, color="#a0b7cd", opacity=0.45)
    plot.add_mesh(surface, color="#ee6733", lighting=False)

# %% [markdown]
# ## 5. Create conforming tetrahedra
#
# Each surface triangle defines a radial prism above and below the middle
# layer. Sorting the vertex IDs gives adjacent prisms the same diagonal on
# shared walls. Only the measured part of the middle layer is a fault surface.

# %%
a, b, c = np.sort(shell_faces, axis=1).T
top = np.vstack([
    np.column_stack((a, b, c, c+n)),
    np.column_stack((a, b, b+n, c+n)),
    np.column_stack((a, a+n, b+n, c+n)),
])
tetra = np.vstack([top, top + n])
# Gmsh expects positive orientation. Process blocks to limit peak memory.
for block in np.array_split(tetra, 20):
    corners = nodes[block]
    determinant = np.linalg.det(corners[:, 1:] - corners[:, :1])
    assert np.all(determinant != 0)
    flip = determinant < 0
    block[flip] = block[flip][:, [1, 0, 2, 3]]


class Boundary(Enum):
    Lower = 1
    Upper = 2
    South = 3
    North = 4
    West = 5
    East = 6
    Slab = 7


# %% Label the shell and its four walls using the same diagonals as the prisms.
surfaces = {Boundary.Upper: shell_faces, Boundary.Lower: shell_faces + 2*n,
            Boundary.Slab: triangles + n}
edges = np.sort(footprint.convex_hull, axis=1)
for side, axis, value in [(Boundary.West, 0, lo[0]), (Boundary.East, 0, hi[0]),
                          (Boundary.South, 1, lo[1]), (Boundary.North, 1, hi[1])]:
    i, j = edges[(xy[edges, axis] == value).all(axis=1)].T
    wall = np.vstack([np.column_stack((i, j, j+n)), np.column_stack((i, i+n, j+n))])
    surfaces[side] = np.vstack([wall, wall + n])

facets = np.vstack(list(surfaces.values()))
tags = np.repeat([side.value for side in surfaces], [len(f) for f in surfaces.values()])
groups = [tags.astype("int32"), np.full(len(tetra), 99999, dtype="int32")]
names = {b.name: [b.value, 2] for b in Boundary}
names["Elements"] = [99999, 3]
filename = output / "sumatra.msh"
meshio.write_points_cells(
    filename, nodes, [("triangle", facets), ("tetra", tetra)],
    cell_data={"gmsh:physical": groups, "gmsh:geometrical": groups},
    field_data=names, file_format="gmsh22", binary=True,
)
mesh = uw.discretisation.Mesh(
    str(filename), boundaries=Boundary, markVertices=True, useMultipleTags=True,
    useRegions=True, coordinate_system_type=uw.coordinates.CoordinateSystemType.SPHERICAL,
)
mesh.vtk(str(output / "embedded.vtu"))
volume = pv.read(output / "embedded.vtu")
with view("05_cutaway") as plot:
    # Leave the top and front open so the entire slab is visible.
    for side in ("Lower", "North", "West", "East"):
        wall = vis.labelled_facets_to_pv_mesh(mesh, side)
        plot.add_mesh(wall, **mesh_style)
    plot.add_mesh(surface, color="#ff793f", lighting=False)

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
# This two-layer mesh resolves the interface but has elongated radial cells.
# Refine the volume and assess convergence before using it for a flow solve.

# %%
mesh.write(str(output / "embedded.h5"), petsc_format=True)
surface.save(output / "slab.vtk")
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

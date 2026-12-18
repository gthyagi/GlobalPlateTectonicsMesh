# %% [markdown]
# # Embed the full Sumatra Slab2 surface
#
# Sample the Slab2 grid at 0.25° and embed the surface as shared
# tetrahedron faces. Set regional_ribbon=True for a 5 km unsplit weak zone.
# Set adaptive_ribbon=True to refine the slab before creating the 5 km zone.
# Neither representation assigns a material or slip law.
# Run in order with the UW3 `amr-dev` kernel. Plots appear below each cell.

# %%
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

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
global_shell = True  # Set False for the smaller regional model.
spacing = 0.25  # Degrees. Use 0.05 for the original Slab2 grid.
if "--spacing" in sys.argv:
    spacing = float(sys.argv[sys.argv.index("--spacing") + 1])
adaptive_ribbon = "--adaptive-ribbon" in sys.argv
regional_ribbon = "--regional-ribbon" in sys.argv or adaptive_ribbon
if regional_ribbon:
    global_shell = False
domain = "global" if global_shell else "regional"
output = root / "output" / f"sumatra_{domain}_{spacing:.2f}deg"
if regional_ribbon:
    output = output.with_name(output.name + "_ribbon_5km")
if adaptive_ribbon:
    output = output / "adaptive"
output.mkdir(parents=True, exist_ok=True)
R = 6371.0  # Earth radius in km
shell_depth = R - 3480.0 if global_shell else 1000.0
southwest, northeast = [87, -16], [138, 31]
far_size = 450.0 if global_shell else 110.0  # Target edge length in km away from the slab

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
    if plot.off_screen and not plot.notebook:
        return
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
def view(name, *, section=False, direction=None):
    """Display inline in Jupyter or in a native window from the terminal."""
    path = output / name
    plot = pv.Plotter(window_size=(1000, 670))
    try:
        plot.set_background("#f5f8fb")
        yield plot
        if direction is not None:
            plot.view_vector(direction, viewup=up)
        elif section:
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


# %% Optional 5 km ribbon test. Run this cell, then call sumatra_ribbon() in Jupyter.
def sumatra_ribbon():
    """Embed a complete 1° patch at native Slab2 spacing without splitting nodes."""
    from underworld3.utilities.place_surface import place_fault_ribbon

    folder = root / "output/sumatra_ribbon_5km"
    folder.mkdir(parents=True, exist_ok=True)
    xyz = np.loadtxt(data / "sum_slab2_dep_02.23.18.xyz", delimiter=",")
    lon, lat = xyz[:, :2].T
    patch = xyz[(100 <= lon) & (lon <= 101) & (-2 <= lat) & (lat <= -1)]
    patch = patch[np.lexsort((patch[:, 1], patch[:, 0]))]
    assert np.isfinite(patch).all() and patch.shape == (441, 3)
    lon, lat, z = patch.T
    np.testing.assert_allclose(lon, np.repeat(np.linspace(100, 101, 21), 21))
    np.testing.assert_allclose(lat, np.tile(np.linspace(-2, -1, 21), 21))
    sheet = np.column_stack(uw.coordinates.geographic_to_cartesian(lon, lat, -z, a=R, b=R))
    sheet = sheet.reshape(21, 21, 3) / R
    print(f"Patch depths: {-z.max():.2f}–{-z.min():.2f} km")

    # Leave room around the extrapolated rim inside the regional shell.
    with TemporaryDirectory() as work:
        base = uw.meshing.RegionalSphericalBox(
            SWcorner=[99.5, -2.5], NEcorner=[101.5, -0.5],
            radiusOuter=1, radiusInner=1 - 175/R, simplex=True,
            numElementsLon=30, numElementsLat=30, numElementsDepth=24,
            filename=str(Path(work) / "patch.msh"),
        )
    mesh, _, info = place_fault_ribbon(
        base, sheet, width=5/R, label="Slab", band_label="Band",
        margin_rings=1, mid_level=False, split=False, verbose=True,
    )
    band = mesh.cells_labelled("Band", 71)
    zone = info["footprint"]
    # UW3 extends the grid by one ring. Only the footprint is a candidate weak zone.
    assert zone.any() and not np.any(zone & ~band)
    print(f"{zone.sum():,} weak-zone cells, {(band & ~zone).sum():,} margin cells")
    dm = mesh.dm
    dm.createLabel("WeakZone")
    first = dm.getHeightStratum(0)[0]
    for cell in np.flatnonzero(zone):
        dm.setLabelValue("WeakZone", int(first + cell), 72)
    # Measure the separation of opposite ribbon nodes along the local slab normal.
    normal = np.cross(*np.gradient(sheet, axis=(0, 1)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    save_ribbon(mesh, zone, folder, sheet, normal, sheet[10, 10], band)
    return mesh


def save_ribbon(mesh, zone, folder, sheet, normal, centre_point, band=None):
    """Save the tagged mesh, check all three layers and plot a local section."""
    mesh.write(str(folder / "mesh.h5"), petsc_format=True)
    path = folder / "mesh.vtu"
    mesh.vtk(str(path))
    volume = pv.read(path)
    assert np.array_equal(volume.points, mesh.X.coords)
    if band is not None:
        volume.cell_data["Band"] = band.astype(np.uint8)
    volume.cell_data["WeakZone"] = zone.astype(np.uint8)
    quality = volume.cell_quality("scaled_jacobian")["scaled_jacobian"]
    assert quality.min() > 0, quality.min()
    volume.cell_data["ScaledJacobian"] = quality
    volume.save(path)
    print(f"{volume.n_cells:,} tetrahedra, minimum scaled Jacobian {quality.min():.6f}")
    print(f"{(quality < 0.01).sum():,} below 0.01, {(quality[zone] < 0.01).sum():,} in the weak zone")

    tree = cKDTree(volume.points)
    rails = []
    for shift in (-2.5, 0, 2.5):
        distance, ids = tree.query(sheet + shift * normal / R)
        assert distance.max() < 1e-12
        rails.append(volume.points[ids])
    width = R * np.linalg.norm(rails[2] - rails[0], axis=-1)
    np.testing.assert_allclose(width, 5, rtol=1e-10)
    print(f"Thickness at {width.size} grid nodes: {width.min():.6f}–{width.max():.6f} km")

    # Cut through the mesh slightly north of the centre row to avoid slicing along edges.
    slab = vis.labelled_facets_to_pv_mesh(mesh, "Slab")
    origin = centre_point + north / R
    weak = volume.extract_cells(zone)
    weak.save(folder / "weak_zone.vtu")
    cut = volume.slice(normal=north, origin=origin)
    trace = slab.slice(normal=north, origin=origin)
    orange = dict(color="#ee7734", edge_color="#8a3212", show_edges=True, lighting=False)
    if band is None:
        with view(folder / "ribbon") as plot:
            for side in ("Lower", "West", "North"):
                wall = vis.labelled_facets_to_pv_mesh(mesh, side)
                plot.add_mesh(wall, **mesh_style, opacity=0.23)
            add_depth(plot, weak.extract_surface(algorithm="dataset_surface"), lighting=False)
            plot.add_text("Sumatra  /  5 km weak zone", font_size=15, color="#19354c")
    else:
        with view(folder / "ribbon", direction=0.4*east - north + 0.95*up) as plot:
            plot.add_mesh(cut, **mesh_style)
            plot.add_mesh(weak, **orange)
            plot.add_text("Sumatra  /  5 km weak zone", font_size=15, color="#19354c")

    # Show the true cross-section at equal horizontal and vertical scales.
    with view(folder / "section", direction=-north) as plot:
        for axis, km in [(east, 74), (-east, 74), (up, 62), (-up, 44)]:
            cut = cut.clip(normal=axis, origin=origin + km * axis / R)
            trace = trace.clip(normal=axis, origin=origin + km * axis / R)
        inside = cut.cell_data["WeakZone"].astype(bool)
        plot.add_mesh(cut.extract_cells(~inside), **mesh_style)
        plot.add_mesh(cut.extract_cells(inside), **orange)
        plot.add_mesh(trace, color="#102945", line_width=4)
        plot.add_text("East–west section  /  Slab2 in navy", font_size=15, color="#19354c")
        plot.add_ruler(origin - 67*east/R - 33*up/R, origin - 17*east/R - 33*up/R,
                       label_format="%.0f", scale=R, title="km", label_color="#17354c",
                       tick_color="#17354c", number_labels=3)
    return volume


if __name__ == "__main__" and "--ribbon" in sys.argv:
    sumatra_ribbon()
    raise SystemExit


def slab_normals(points, triangles):
    """Reconstruct area-weighted normals to verify both sides of the zone."""
    a, b, c = points[triangles].transpose(1, 0, 2)
    normal = np.zeros_like(points)
    np.add.at(normal, triangles.ravel(), np.cross(b - a, c - a).repeat(3, axis=0))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return normal


# %% Improve an existing regional ribbon without overwriting the input mesh.
def repair_ribbon(*, subdivide=False, steiner=False, exterior=False):
    """Repair the full mesh or refine the ribbon interior or exterior separately."""
    from underworld3.utilities._plex_topology import closure_points

    source = root / "output" / f"sumatra_regional_{spacing:.2f}deg_ribbon_5km"
    if adaptive_ribbon:
        source = source / "adaptive"
    baseline = source / "quality" if subdivide else source
    folder = source / ("subdivision" if subdivide else "quality")
    if steiner:
        baseline, folder = source / "subdivision", source / "steiner"
    if exterior:
        baseline, folder = source / "quality", source / "exterior"
    original = uw.discretisation.Mesh(str(baseline / "mesh.h5"), simplex=True)
    slab = pv.read(source / ("refined_slab.vtk" if adaptive_ribbon else "slab.vtk"))
    normals = slab["OffsetNormal"] if adaptive_ribbon else slab_normals(slab.points, slab.regular_faces)
    before = pv.read(baseline / "mesh.vtu")
    print(f"Before repair: {(before['ScaledJacobian'] < 0.01).sum():,} cells below 0.01")
    if exterior:
        # Fix the shallow gap between the wall and the labelled ribbon rim.
        repaired = original.improve_ribbon_exterior("WeakZone", 72, min_scaled_jacobian=0.01)
    elif subdivide or steiner:
        # Each accepted pass reduces the number of cells below the target.
        repaired = original
        while True:
            child = repaired.improve_ribbon_quality(
                "WeakZone", 72, min_scaled_jacobian=0.01, steiner=steiner
            )
            if child is repaired:
                break
            repaired = child
            print(f"Updated ribbon: {repaired.cells_labelled('WeakZone', 72).sum():,} cells")
        np.testing.assert_array_equal(repaired.X.coords[:before.n_points], original.X.coords)
        if steiner:
            print(f"Added {len(repaired.X.coords) - before.n_points:,} interior points")
    else:
        repaired = original.improve_mesh_quality(min_scaled_jacobian=0.01, verbose=True)

    # UW3 keeps the original vertex indices when adding interior points.
    # Compare the triangular faces under each label, including the ribbon skin.
    def faces(mesh, name, value):
        dm = mesh.dm
        first, end = dm.getHeightStratum(1)
        ids = dm.getLabel(name).getStratumIS(value).getIndices()
        ids = ids[(ids >= first) & (ids < end)]
        assert len(ids), name
        vertices = closure_points(dm, ids, 0) - dm.getDepthStratum(0)[0]
        return np.unique(np.sort(vertices, axis=1), axis=0)

    labels = [(b.name, b.value) for b in original.boundaries]
    for name, value in labels + [("WeakZone_skin", 72)]:
        fixed = faces(original, name, value)
        np.testing.assert_array_equal(faces(repaired, name, value), fixed)
        ids = np.unique(fixed)
        np.testing.assert_array_equal(repaired.X.coords[ids], original.X.coords[ids])

    zone = repaired.cells_labelled("WeakZone", 72)
    folder.mkdir(exist_ok=True)
    centre_id = np.argmin(np.linalg.norm(slab.points / np.linalg.norm(
        slab.points, axis=1, keepdims=True) - up, axis=1))
    result = save_ribbon(repaired, zone, folder, slab.points, normals, slab.points[centre_id])
    if exterior:
        # Compare connectivity and coordinates of every protected tetrahedron.
        def ribbon_cells(grid):
            cells = grid.cells_dict[pv.CellType.TETRA][grid["WeakZone"].astype(bool)]
            return np.unique(np.sort(cells, axis=1), axis=0)

        fixed_cells = ribbon_cells(before)
        np.testing.assert_array_equal(ribbon_cells(result), fixed_cells)
        ids = np.unique(fixed_cells)
        np.testing.assert_array_equal(result.points[ids], before.points[ids])
    old_zone = before.extract_cells(before["WeakZone"].astype(bool))
    np.testing.assert_allclose([result.volume, result.extract_cells(zone).volume],
                               [before.volume, old_zone.volume], rtol=1e-10, atol=0)
    return repaired


repair_modes = {"--exterior-ribbon", "--repair-ribbon", "--subdivide-ribbon", "--steiner-ribbon"}
if __name__ == "__main__" and repair_modes.intersection(sys.argv):
    repair_ribbon(subdivide="--subdivide-ribbon" in sys.argv, steiner="--steiner-ribbon" in sys.argv,
                  exterior="--exterior-ribbon" in sys.argv)
    raise SystemExit


# %% [markdown]
# ## 1. Read the complete Sumatra model
#
# Slab2 records negative depths in km. Sample the 0.05° grid at the
# requested spacing, retaining original coordinates and depths.

# %%
lon, lat, z = np.loadtxt(data / "sum_slab2_dep_02.23.18.xyz", delimiter=",", unpack=True)
valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(z)
lon, lat, depth = lon[valid], lat[valid], -z[valid]
stride = round(spacing / 0.05)
if stride < 1 or not np.isclose(stride * 0.05, spacing):
    raise ValueError("Spacing must be a positive multiple of 0.05 degrees")
indices = np.rint(np.column_stack((lon, lat)) / 0.05).astype(int)
keep = (indices % stride == 0).all(axis=1)
lon, lat, depth = lon[keep], lat[keep], depth[keep]
ij = indices[keep] // stride
assert 0 < depth.min() <= depth.max() < shell_depth
xyz = uw.coordinates.geographic_to_cartesian(lon, lat, depth, a=R, b=R)
points = np.column_stack(xyz) / R
print(f"{len(points):,} samples at depths of {depth.min():.2f}–{depth.max():.2f} km")

with view("01_sumatra") as plot:
    add_depth(plot, pv.PolyData(points), point_size=3)

# %% [markdown]
# ## 2. Triangulate the sampled depth grid
#
# Work in grid indices so a triangle cannot span a missing row or column.
# Keep the measured 3D positions and supply this connectivity directly to UW3.

# %%
assert len(np.unique(ij, axis=0)) == len(points)
cells = Delaunay(ij).simplices
triangles = cells[(np.ptp(ij[cells], axis=1) <= 1).all(axis=1)]
assert len(np.unique(triangles)) == len(points)
surface = pv.PolyData.from_regular_faces(points, triangles)
print(f"{surface.n_faces:,} triangles, {surface.n_open_edges:,} rim edges")
with view("02_surface") as plot:
    add_depth(plot, surface, lighting=False)
surface.save(output / "slab.vtk")

# %% [markdown]
# ## 3. Grade the spherical mesh near the trench
#
# Project shallow samples onto the upper sphere. Use smaller target lengths
# where less rock separates the sheet from the surface. Extra size samples
# between shallow nodes guide refinement without changing the fault triangles.

# %%
directions = points / np.linalg.norm(points, axis=1)[:, None]
shallow = depth < 128
if adaptive_ribbon:
    from underworld3.utilities.place_surface import ribbon_background

    # UW3 may thin sizing samples while keeping the full slab for extrusion.
    targets, sizes = ribbon_background(
        directions, depth, ij, triangles, radius=R, width=5, cell_size=far_size
    )
    print(f"{len(targets):,} background targets, minimum edge target {sizes.min():.2f} km")
else:
    tip = triangles[depth[triangles].min(axis=1) < 10]
    centres = directions[tip].mean(axis=1)
    centres /= np.linalg.norm(centres, axis=1)[:, None]
    targets = np.vstack([directions[shallow], centres])

    # Keep the extra samples in the finest three bands along the trench.
    target_depth = np.r_[depth[shallow], np.minimum(depth[tip].mean(axis=1), 10)]
    bands = np.searchsorted([4.5, 7, 10, 16, 26, 48, 90], target_depth)
    sizes = np.array([0.85, 1.1, 1.4, 2.5, 5, 9, 18, 32])[bands]
    if stride > 1:
        # Scale the trench targets with the coarser slab while limiting mantle sizes.
        sizes = np.minimum(sizes * 2 * stride, 40)
    if global_shell:
        # Keep a buffer around the deeper slab as the mesh coarsens into the mantle.
        targets = np.vstack([targets, points[~shallow]])
        sizes = np.r_[sizes, np.minimum(110.0, 10 * np.ceil(depth[~shallow] / 30))]
    sizes = np.minimum(sizes, far_size / 2)

with view("03_targets") as plot:
    plot.add_mesh(pv.PolyData(targets), scalars=sizes, cmap="viridis", point_size=3,
                    scalar_bar_args={"title": "Target edge (km)", "color": "#213754"})

# %% Generate a graded spherical mesh with UW3. All lengths are in Earth radii.
# The Gmsh and conversion files are needed only while UW3 builds the mesh.
with TemporaryDirectory() as work:
    settings = dict(
        radiusOuter=1.0, radiusInner=1 - shell_depth / R, cellSize=far_size / R,
        refinement_points=targets, refinement_sizes=sizes / R, grading=0.30,
        filename=str(Path(work) / "background.msh"),
    )
    if global_shell:
        refined = uw.meshing.SphericalShell(**settings)
    else:
        refined = uw.meshing.RegionalSphericalBox(
            SWcorner=southwest, NEcorner=northeast, simplex=True, **settings
        )
refined.vtk(str(output / "refined.vtu"))
grid = pv.read(output / "refined.vtu")
print(f"{grid.n_cells:,} tetrahedra before embedding")

# %% [markdown]
# ## 4. Check resolution and clearance
#
# Measure actual mesh edges near the trench and far away. Orange points flag
# samples inside boundary tetrahedra. With fixed walls, these cells can
# be remeshed while the outer triangles stay in place.

# %%
centroids = grid.cell_centers().points
trench = cKDTree(directions[depth <= max(6, depth.min())])
footprint = cKDTree(directions[shallow])
near = np.isfinite(trench.query(centroids, distance_upper_bound=4/R)[0])
far = np.isinf(footprint.query(centroids, distance_upper_bound=500/R)[0])
for label, mask in [("Trench", near), ("Far field", far)]:
    if mask.any():
        corners = grid.points[grid.cells_dict[pv.CellType.TETRA][mask]]
        lengths = [np.linalg.norm(corners[:, i] - corners[:, j], axis=1) * R
                   for i in range(4) for j in range(i)]
        print(f"{label} median edge length: {np.median(lengths):.2f} km")

# A point can lie inside the region but still share a tetrahedron with a wall.
containing = grid.find_containing_cell(points)
assert np.all(containing >= 0), "Some Slab2 samples lie outside the shell"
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
    if global_shell:
        upper = vis.labelled_facets_to_pv_mesh(refined, "Upper")
        plot.add_mesh(upper.clip(normal=up, origin=(0, 0, 0)), **mesh_style)
    for side in (("Lower",) if global_shell else ("Lower", "North", "West", "East")):
        plot.add_mesh(vis.labelled_facets_to_pv_mesh(refined, side), **mesh_style)
    plot.add_mesh(surface, color="#ff793f", lighting=False)

# %% Full regional weak zone. In Jupyter set regional_ribbon=True and stop here.
if regional_ribbon:
    from underworld3.utilities.place_surface import place_fault_ribbon

    mesh, _, info = place_fault_ribbon(
        refined, points, width=5/R, triangles=triangles, label="Slab",
        band_label="WeakZone", band_value=72, margin_rings=0,
        clearance="auto" if adaptive_ribbon else 0.7,
        mid_level=False, split=False, verbose=True,
        refine_to=0.01 if adaptive_ribbon else None,
    )
    sheet, faces = points, triangles
    if adaptive_ribbon:
        # Midpoints lie on the sampled surface. Parent IDs trace each new face
        # to the input triangle. UW3 interpolates the original vertex normals.
        print(f"Clearances tried: {info['clearance_attempts']}")
        sheet, faces = info["sheet_points"], info["sheet_triangles"]
        normal = info["sheet_normals"]
        np.testing.assert_array_equal(sheet[:len(points)], points)
        refined_slab = pv.PolyData.from_regular_faces(sheet, faces)
        refined_slab.cell_data["ParentFace"] = info["parent_faces"]
        refined_slab.point_data["OffsetNormal"] = normal
        refined_slab.save(output / "refined_slab.vtk")
        print(f"Added {len(sheet) - len(points):,} points on the Slab2 surface")
        with view("06_refinement") as plot:
            plot.add_mesh(refined_slab, **mesh_style)
            if len(sheet) > len(points):
                plot.add_points(sheet[len(points):], color="#e05217", point_size=6)
            plot.add_text("Sumatra  /  added surface nodes in orange", font_size=14, color="#19354c")
    else:
        normal = slab_normals(points, triangles)
    assert info["n_slit_faces"] == len(faces)
    zone = mesh.cells_labelled("WeakZone", 72)
    assert zone.sum() == 6 * len(faces)
    centre_point = points[np.argmin((lon - 100.5)**2 + (lat + 1.5)**2)]
    volume = save_ribbon(mesh, zone, output, sheet, normal, centre_point)
    if adaptive_ribbon:
        assert volume["ScaledJacobian"][zone].min() >= 0.01
    np.testing.assert_allclose(volume.volume, grid.volume, rtol=1e-10, atol=0)
    print(f"{zone.sum():,} weak-zone cells, {info['n_slit_faces']:,} mid-surface faces")
    if {"--regional-ribbon", "--adaptive-ribbon"}.intersection(sys.argv):
        raise SystemExit

# %% [markdown]
# ## 5. Embed the sheet using UW3
#
# For coarse tests the cavity can reach the surface near the trench.
# Keep those exterior triangles fixed while UW3 fills around the shallow slab.

# %%
if regional_ribbon:
    raise SystemExit("Ribbon complete. The remaining cells are for the zero-thickness sheet.")
# Remove vertices within 0.3 local cell diameters of the sheet.
embedded = refined.add_conforming_sheet(
    points, triangles, name="Slab", clearance=0.3, fixed_wall=stride > 1, verbose=True
)

# %% [markdown]
# ## 6. Improve the tetrahedra
#
# Smooth interior vertices and retriangulate local cavities while keeping
# Slab2 and the exterior fixed.

# %%
print("Improving tetrahedra below 0.01")
mesh = embedded.improve_mesh_quality(min_scaled_jacobian=0.01, verbose=True)

# %% [markdown]
# ## 7. Check the embedded interface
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
assert set(map(tuple, np.sort(ids[triangles], axis=1))) == set(
    map(tuple, np.sort(labelled.regular_faces, axis=1))
)
mesh.vtk(str(output / "quality.vtu"))
volume = pv.read(output / "quality.vtu")
print(f"{volume.n_cells:,} tetrahedra, {len(faces):,} internal Slab faces")
quality = volume.cell_quality("scaled_jacobian")["scaled_jacobian"]
assert quality.min() > 0
print(f"Minimum scaled Jacobian {quality.min():.8g}, {np.count_nonzero(quality < 0.01)} below 0.01")

rim = labelled.extract_feature_edges(
    feature_edges=False, manifold_edges=False, non_manifold_edges=False
)
assert rim.n_cells == surface.n_open_edges
with view("06_labelled_faces") as plot:
    add_depth(plot, labelled, lighting=False)
    plot.add_mesh(rim, color="#142c45", line_width=3)

# %% [markdown]
# ## 8. Save the mesh and inspect the full slab
#
# The PETSc file retains the Slab label. The VTK file contains the improved volume mesh.

# %%
mesh.write(str(output / "quality.h5"), petsc_format=True)
with view("07_saved_mesh", section=True) as plot:
    add_depth(plot, labelled, lighting=False)
    plot.add_mesh(labelled.slice(normal=north, origin=up), color="red", line_width=5)

# %% [markdown]
# ## 9. Inspect an east–west section near Sumatra
#
# Zoom the section to 800 km on either side of the centre. Compare the
# labelled mesh trace in red with the original slab in the depth plot.

# %%
cross_section = volume.slice(normal=north, origin=up)
if global_shell:
    # Keep the upper mantle below Sumatra and exclude the antipodal section.
    cross_section = cross_section.clip(normal=-up, origin=up * (1 - 1000 / R))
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

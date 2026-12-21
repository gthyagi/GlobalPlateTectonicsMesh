# %% [markdown]
# # Sumatra Model 1 — plate footprints and volumes
#
# Run the cells in order with the UW3 amr-dev kernel, on one process.
# The UW3 surface triangles define the tops of separate radial wedge volumes.
# These are geometry for later embedding in the regional tetrahedral mesh.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyvista as pv
import underworld3 as uw
from matplotlib.path import Path as Polygon
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# %% Read the rotated Model 1 domain and the original surface polygons.
root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
source = (Path.home() / "phd_tg/phd_b2023/model_shapes_3d"
          / "model_83_120_-18_25_rot/qgis_files")
output = root / "output/model_1"
output.mkdir(parents=True, exist_ok=True)
R = 6371.0  # km
if uw.mpi.size != 1:
    raise RuntimeError("Run this notebook on a single process.")


def read_outline(name):
    return np.loadtxt(source / f"{name}.txt", delimiter=",")


def xyz(lonlat):
    """Earth-centred model coordinates in units of Earth radius."""
    return np.column_stack(uw.coordinates.geographic_to_cartesian(*lonlat.T, 0, 1, 1))


box = read_outline("rotated_box_coords")
sw, se, ne, nw = box.reshape(4, -1, 2)[:, 0]
ocean = read_outline("oc_plate_bd")
upper = read_outline("up_plate_bd")

# The files traverse the shared trench in opposite directions. Each starts
# with its own section of the domain perimeter and repeats its first point.
wall = set(map(tuple, box))
n_oc, n_up = [next(i for i, p in enumerate(ring) if tuple(p) not in wall)
              for ring in (ocean, upper)]
trench = ocean[n_oc:-1]
np.testing.assert_array_equal(trench, upper[n_up:-1][::-1])

# Join each trench tip to the midpoint between adjacent wall samples.
east = (ocean[n_oc - 1] + upper[0]) / 2
west = (upper[n_up - 1] + ocean[0]) / 2
ocean_ring = np.vstack([west, ocean[:n_oc], east, trench, west])
upper_ring = np.vstack([east, upper[:n_up], west, trench[::-1], east])
print(f"{len(trench)} common trench samples, east to west")


# %% Inspect the two outlines and their shared boundary in geographic space.
ocean_color, upper_color, trench_color = "#2185a5", "#dfaa60", "#9b2048"
radial = xyz(box).mean(axis=0)
radial /= np.linalg.norm(radial)


def show(plot, name, tilt=0, legend=True, direction=None):
    """Fit each view to the notebook and save a standalone interactive copy."""
    plot.set_background("#f6f8fa")
    if direction is None:
        direction = radial + tilt * np.array([-0.4, 0, -1])
    plot.view_vector(direction, viewup=(0, 0, 1))
    plot.enable_parallel_projection()
    plot.reset_camera()
    plot.camera.zoom(1.23 if legend else 1.02)
    if not legend:
        plot.camera.SetWindowCenter(0, -0.1)
    if legend:
        plot.add_legend(bcolor="#e7edf2", size=(0.24, 0.13), loc="lower left")
    plot.screenshot(output / f"{name}.png")
    html = output / f"{name}.html"
    plot.trame.export_html(html)
    if plot.notebook:
        from IPython.display import display
        from html import escape

        page = escape(html.read_text(), quote=True)
        frame = f'<iframe style="width:100%;aspect-ratio:5/4;border:0" srcdoc="{page}"></iframe>'
        display({"text/html": frame}, raw=True)
    elif not plot.off_screen:
        plot.show()
    plot.close()


plot = pv.Plotter(window_size=(1100, 880))
for ring, color, label in [(ocean_ring, ocean_color, "Oceanic plate"),
                           (upper_ring, upper_color, "Upper plate"),
                           (trench, trench_color, "Sunda trench")]:
    plot.add_mesh(pv.lines_from_points(xyz(ring)), color=color, line_width=5, label=label)
show(plot, "plate_outlines")


# %% Reconstruct the age field from the original Model 1 NetCDF grids.
# GMT stores age in hundredths of Ma. Fill missing ocean ages from the
# nearest valid grid sample before assigning continental thickness.
def samples(filename, axes):
    with h5py.File(source / filename) as data:
        x, y = (data[key][:] for key in axes)
        coords = np.column_stack([np.tile(x, len(y)), np.repeat(y, len(x))])
        return coords, data["z"][:].ravel().astype(float)


def geographic(points_km):
    lon, lat, _ = uw.coordinates.cartesian_to_geographic(*points_km.T, a=R, b=R)
    return np.column_stack((lon, lat))


coords, raw_age = samples("age_data_73_143_-35_35.nc", ("lon", "lat"))
inside = Polygon(ocean).contains_points(coords)
age_xy, age = coords[inside], raw_age[inside] / 100
valid = np.isfinite(raw_age)
missing = ~np.isfinite(age)
nearest = cKDTree(coords[valid]).query(age_xy[missing])[1]
age[missing] = raw_age[valid][nearest] / 100

# Model 1 treats continental fragments within the incoming plate separately.
continental = np.zeros(len(age), dtype=bool)
for region in ("ind", "aus"):
    path = source.parents[1] / "make_boundary_pts" / f"{region}_cont_bd.csv"
    outline = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2))
    continental |= Polygon(outline).contains_points(age_xy)

# Half-space cooling to 100 Ma, then the original 130 km asymptote.
seconds = age * 1e6 * 365 * 24 * 3600
lab = np.where(age <= 100, 2.32 * np.sqrt(1e-6 * seconds) / 1000, 130)
lab[continental] = 90
moho = 30 * np.minimum(lab / 80, 1)
age[continental] = np.nan
assert np.all((lab > moho) & (moho > 0))
print(f"Grid thickness (km): crust {moho.min():.2f}–{moho.max():.2f}, "
      f"lithosphere {lab.min():.2f}–{lab.max():.2f}")


# %% Refine the trench and sharp changes in basal depth. The Model 1
# forearc ends at 22.5°N, where the shallow surface meets the flat base.
basal_ring = read_outline("up_plate_bot_bd")
contour = np.array([p for p in basal_ring if tuple(p) not in wall])
neighbors = cKDTree(age_xy).query(age_xy[continental], k=9)[1]
margin = age_xy[continental][~continental[neighbors].all(axis=1)]
north = np.linspace([91.8, 22.5], [95.5, 22.5], 48)
targets = np.vstack((trench, contour, margin, north))
# The input corners already include the rotation of the original model.
with TemporaryDirectory() as work:
    mesh = uw.meshing.RegionalSphericalBox(
        SWcorner=sw, SEcorner=se, NEcorner=ne, NWcorner=nw,
        radiusOuter=1, radiusInner=1 - 1000 / R, simplex=True,
        cellSize=85 / R, refinement_points=xyz(targets), refinement_sizes=8 / R,
        filename=str(Path(work) / "regional.msh"),
    )


# %% Label the actual triangular faces of UW3's Upper boundary.
# A face belongs to the polygon containing its centre. This leaves the volume
# connectivity intact and approximates the trench by existing mesh edges.
dm = mesh.dm
first, last = dm.getDepthStratum(0)
points = dm.getCoordinatesLocal().array.reshape(-1, 3).copy()
f0, f1 = dm.getHeightStratum(1)
ids = dm.getStratumIS("Upper", mesh.boundaries.Upper.value).getIndices().copy()
faces = ids[(ids >= f0) & (ids < f1)]


def vertices(entity):
    closure = dm.getTransitiveClosure(int(entity))[0]
    return closure[(closure >= first) & (closure < last)] - first


tri = np.array([vertices(face) for face in faces])
centres = points[tri].mean(axis=1)
lon, lat, _ = uw.coordinates.cartesian_to_geographic(*centres.T, a=1, b=1)
locations = np.column_stack((lon, lat))
oceanic = Polygon(ocean_ring).contains_points(locations)
overriding = Polygon(upper_ring).contains_points(locations)
assert np.all(oceanic ^ overriding), "Check for gaps or overlaps in the footprints"


# Near the model walls a centroid can leave an isolated triangle touching
# its plate at one vertex. Extruding that contact creates a non-manifold edge.
def connected_patch(triangles):
    pairs = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, edge = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    rows = np.repeat(np.arange(len(triangles)), 3)
    incidence = csr_matrix((np.ones(len(rows)), (rows, edge.ravel())))
    _, groups = connected_components(incidence @ incidence.T, directed=False)
    return groups == np.bincount(groups).argmax()


isolated = ~connected_patch(tri[overriding])
print(f"Isolated upper-plate faces reassigned at the wall: {isolated.sum()}")
overriding[overriding] = ~isolated
oceanic = ~overriding
assert connected_patch(tri[oceanic]).all()


def label_entities(name, entities):
    dm.createLabel(name)
    for entity in entities:
        dm.setLabelValue(name, int(entity), 1)
    print(name, len(entities))


label_entities("OceanicPlate", faces[oceanic])
label_entities("UpperPlate", faces[overriding])


# %% Extract the shared mesh edges and check for a single, unbranched trench.
def edges_of(selected):
    return np.unique(np.concatenate([dm.getCone(int(face)) for face in selected]))


edges = np.intersect1d(edges_of(faces[oceanic]), edges_of(faces[overriding]))
segments = np.array([vertices(edge) for edge in edges])
nodes, degree = np.unique(segments, return_counts=True)
tips = nodes[degree == 1]
assert len(tips) == 2 and degree.max() == 2
for side in ("East", "West"):
    wall_ids = dm.getStratumIS(side, mesh.boundaries[side].value).getIndices().copy()
    wall_faces = wall_ids[(wall_ids >= f0) & (wall_ids < f1)]
    wall_nodes = np.concatenate([vertices(face) for face in wall_faces])
    assert len(np.intersect1d(tips, wall_nodes)) == 1
line = pv.PolyData(points, lines=np.column_stack((np.full(len(edges), 2), segments)))
line = line.clean()
assert line.connectivity()["RegionId"].max() == 0
label_entities("SundaTrench", edges)
_, nearest = line.find_closest_cell(xyz(trench), return_closest_point=True)
error = R * np.linalg.norm(xyz(trench) - nearest, axis=1)
print(f"Trench to mesh edge distance (km) — mean {error.mean():.2f}, max {error.max():.2f}")

# Save the UW3 labels and a compact surface with coordinates in kilometres.
mesh.write(str(output / "plates.h5"), petsc_format=True)
surface = pv.PolyData(points * R, np.column_stack((np.full(len(tri), 3), tri))).clean()
surface.cell_data["Plate"] = np.where(oceanic, 1, 2)
surface.save(output / "plates.vtp")
line.points *= R
line.save(output / "trench.vtp")


# %% View the two labelled footprints and the trench on the regional shell.
with TemporaryDirectory() as work:
    mesh.vtk(str(Path(work) / "mesh.vtu"))
    grid = pv.read(Path(work) / "mesh.vtu")
grid.points *= R
shell = grid.extract_surface(algorithm="dataset_surface")
# The remaining exterior triangles are the four walls and the bottom.
radii = np.linalg.norm(shell.points, axis=1)
on_top = np.isclose(radii[shell.regular_faces], R, rtol=1e-6).all(axis=1)
assert on_top.sum() == len(faces)
walls = shell.extract_cells(~on_top)
quality = grid.cell_quality("scaled_jacobian")["scaled_jacobian"]
assert quality.min() > 0
print(f"{grid.n_cells:,} tetrahedra, minimum scaled Jacobian {quality.min():.4f}")

plot = pv.Plotter(window_size=(1100, 880))
plot.add_mesh(walls, color="#97a7b8", show_edges=True, edge_color="#62778c")
for code, color, name in [(1, ocean_color, "Oceanic plate"), (2, upper_color, "Upper plate")]:
    patch = surface.extract_cells(surface["Plate"] == code)
    plot.add_mesh(patch, color=color, label=name, show_edges=True,
                  edge_color="#243945", edge_opacity=0.3)
plot.add_mesh(line, color=trench_color, line_width=6, label="Mesh trench")
show(plot, "plate_boundaries", tilt=0.7)


# %% Compare the two traces near the largest offset, at the scale of individual faces.
centre = xyz(trench)[error.argmax()] * R
local = surface.extract_cells(np.linalg.norm(surface.cell_centers().points - centre, axis=1) < 65)
reference = pv.lines_from_points(xyz(trench) * R)
plot = pv.Plotter(window_size=(1100, 880))
plot.add_mesh(local, scalars="Plate", cmap=[ocean_color, upper_color], show_scalar_bar=False,
              show_edges=True, edge_color="#567182", lighting=False)
for curve, color, label in [(line, trench_color, "Mesh trench"),
                            (reference, "#152338", "Original trench")]:
    part = curve.extract_cells(np.linalg.norm(curve.cell_centers().points - centre, axis=1) < 65)
    trace = part.extract_surface(algorithm="dataset_surface")
    plot.add_mesh(trace.tube(radius=0.34), color=color, lighting=False, label=label)
show(plot, "trench_detail")


# %% Transfer thicknesses to the UW3 surface vertices. The shallow Slab2
# grid defines the inclined base of the forearc up to the 90 km contour.
def footprint(code):
    faces = surface.regular_faces[surface.cell_data["Plate"] == code]
    ids, indices = np.unique(faces.ravel(), return_inverse=True)
    patch = pv.PolyData.from_regular_faces(surface.points[ids], indices.reshape(-1, 3))
    return patch.compute_normals(cell_normals=True, point_normals=False, consistent_normals=True)


incoming, overriding_plate = footprint(1), footprint(2)
oc_xy = geographic(incoming.points)
oc_indices = cKDTree(age_xy).query(oc_xy)[1]
incoming["Age (Ma)"] = age[oc_indices]
incoming["LAB depth (km)"] = lab[oc_indices]
incoming["Crust (km)"] = moho[oc_indices]

slab_xy, depth = samples("sum_slab2_dep_87_135_-16_30_top90.nc", ("x", "y"))
shallow = np.isfinite(depth) & (depth > 0) & (depth <= 90)
# Match the geographic crop used for the archived upper plate.
shallow &= (slab_xy[:, 0] <= 124) & (slab_xy[:, 1] >= -15) & (slab_xy[:, 1] <= 22.5)
shallow[shallow] = Polygon(box).contains_points(slab_xy[shallow])
up_xy = geographic(overriding_plate.points)
inland = Polygon(basal_ring).contains_points(up_xy)
# At the northern cutoff both surfaces have samples in the same area.
# Retain the 90 km base inside the archived basal polygon.
up_depth = np.full(len(up_xy), 90.)
# Include the 90 km contour so round-off at a domain wall cannot
# extrapolate a shallow slab depth across the back arc.
base_xy = np.vstack((slab_xy[shallow], basal_ring))
base_z = np.r_[depth[shallow], np.full(len(basal_ring), 90.)]
slab_distance, index = cKDTree(base_xy).query(up_xy[~inland])
up_depth[~inland] = base_z[index]
overriding_plate["Base depth (km)"] = up_depth
print(f"Forearc nodes {len(index)}, farthest base sample {slab_distance.max():.3f} degrees")


# %% Build a radial wedge for each surface triangle. Shared crust and
# mantle nodes lie on the same Moho, so thickness is never counted twice.
def volume(patch, top, bottom):
    directions = patch.points / R
    xyz_top = directions * (R - np.broadcast_to(top, patch.n_points)[:, None])
    xyz_base = directions * (R - bottom[:, None])
    faces = patch.regular_faces.copy()
    # Order each base triangle outwards, followed by the matching top.
    if np.dot(patch.cell_normals[0], directions[faces[0, 0]]) < 0:
        faces = faces[:, ::-1]
    wedges = np.column_stack((faces, faces + patch.n_points))
    body = pv.UnstructuredGrid({pv.CellType.WEDGE: wedges}, np.vstack((xyz_base, xyz_top)))
    body["Depth (km)"] = R - np.linalg.norm(body.points, axis=1)
    body.cell_data["Thickness (km)"] = (bottom - top)[faces].mean(axis=1)
    jac = body.cell_quality("scaled_jacobian")["scaled_jacobian"]
    assert jac.min() > 0 and body.n_cells == patch.n_cells
    body.cell_data["Scaled Jacobian"] = jac
    return body


crust = volume(incoming, 0, incoming["Crust (km)"])
mantle_lid = volume(incoming, incoming["Crust (km)"], incoming["LAB depth (km)"])
upper_body = volume(overriding_plate, 0, up_depth)
np.testing.assert_allclose(crust.points[:incoming.n_points], mantle_lid.points[incoming.n_points:])
layers = {"Oceanic crust": crust, "Lithospheric mantle": mantle_lid, "Upper plate": upper_body}
for name, body in layers.items():
    skin = body.extract_surface(algorithm="dataset_surface")
    assert skin.is_manifold and skin.n_open_edges == 0
    print(f"{name}: {body.n_cells:,} wedges, {body.volume:,.0f} km³")
    body.save(output / (name.lower().replace(" ", "_") + ".vtu"))


# %% Validate the actual triangulated bases against the archived boundary clouds.
# UW2 stored local cubed-sphere coordinates after a 16 degree rotation.
# Undo that transform only for the reference data. The new mesh stays geographic.
def archived_surface(filename):
    file = source.parent / "uw_surfaces" / f"{filename}.txt"
    local = np.loadtxt(file, delimiter=",")
    angles = np.degrees(np.arctan2(local[:, :2], local[:, 2:]))
    angle = np.radians(16)
    c, s = np.cos(angle), np.sin(angle)
    lonlat = angles @ np.array([[c, -s], [s, c]]) + np.mean([sw, se, ne, nw], axis=0)
    return lonlat, R * (1 - np.linalg.norm(local, axis=1))


def compare_base(name, patch, body, locations, depths):
    base = pv.PolyData.from_regular_faces(body.points[:patch.n_points], patch.regular_faces)
    reference = xyz(locations) * (R - depths[:, None])
    _, closest = base.find_closest_cell(reference, return_closest_point=True)
    distance = np.linalg.norm(closest - reference, axis=1)
    print(f"{name} ({len(distance):,} samples): mean {distance.mean():.3f}, "
          f"95th percentile {np.percentile(distance, 95):.3f}, max {distance.max():.3f} km")
    return distance


cr_xy, cr_depth = archived_surface("oc_crustal_surface")
lab_xy, lab_depth = archived_surface("oc_litho_surface")
up_ref, up_z = archived_surface("up_plate_volume")
# The volume lists the top first, followed by the inclined and flat bases.
base_start = np.flatnonzero(up_z > 0.01)[0]
np.testing.assert_allclose(cr_xy[-len(ocean):], ocean, atol=0.0001, rtol=0)
np.testing.assert_allclose(cr_depth, 30, atol=0.006)
cr_error = compare_base("Moho", incoming, crust, cr_xy, cr_depth)
lab_error = compare_base("LAB", incoming, mantle_lid, lab_xy, lab_depth)
up_error = compare_base("Upper plate", overriding_plate, upper_body,
                        up_ref[base_start:], up_z[base_start:])


# %% Save the comparison and map the largest local discrepancies.
with (output / "geometry_errors.csv").open("w") as report:
    print("surface,samples,mean_km,p95_km,max_km,peak_lon,peak_lat", file=report)
    for name, locations, errors in [("Moho", cr_xy, cr_error), ("LAB", lab_xy, lab_error),
                                    ("Upper plate", up_ref[base_start:], up_error)]:
        assert np.isfinite(errors).all()
        peak = locations[errors.argmax()]
        print(name, len(errors), errors.mean(), np.percentile(errors, 95), errors.max(),
              *peak, sep=",", file=report)

plot = pv.Plotter(window_size=(1100, 880))
plot.add_mesh(surface, color="#dce4e9", lighting=False)
for locations, errors in [(lab_xy, lab_error), (up_ref[base_start:], up_error)]:
    large = errors > 1
    plot.add_points(xyz(locations[large]) * (R + 3), scalars=errors[large],
                    cmap="inferno_r", point_size=5, clim=(1, max(lab_error.max(), up_error.max())),
                    scalar_bar_args=dict(title="Base misfit above 1 km (km)", color="#253b51", fmt="%.1f"))
show(plot, "base_misfit", legend=False)


# %% Compare age and thickness. Grey marks the continental age mask.
for field, name in [("Age (Ma)", "seafloor_age"), ("LAB depth (km)", "lithosphere_depth")]:
    plot = pv.Plotter(window_size=(1100, 880))
    plot.add_mesh(overriding_plate, color="#e0e6eb", lighting=False)
    plot.add_mesh(incoming, scalars=field, cmap="viridis", lighting=False,
                  nan_color="#98a2ac", scalar_bar_args=dict(color="#253b51", fmt="%.0f"))
    plot.add_mesh(line, color=trench_color, line_width=3)
    show(plot, name, legend=False)


# %% Inspect the two basal surfaces with the overlying material hidden.
plot = pv.Plotter(window_size=(1100, 880))
for patch, body in [(incoming, mantle_lid), (overriding_plate, upper_body)]:
    base = pv.PolyData.from_regular_faces(body.points[:patch.n_points], patch.regular_faces)
    base["Depth (km)"] = R - np.linalg.norm(base.points, axis=1)
    plot.add_mesh(base, scalars="Depth (km)", cmap="magma_r", clim=(0, 131),
                  scalar_bar_args=dict(color="#253b51", fmt="%.0f"), lighting=False)
plot.add_mesh(line, color=trench_color, line_width=3)
show(plot, "plate_bases", legend=False)


# %% Separate the layers for viewing only. The VTU files retain true radii.
colors = ["#25adc0", "#274b78", upper_color]
plot = pv.Plotter(window_size=(1100, 880))
plot.add_text("Model 1    /    Crust lifted for visibility", font_size=14, color="#253b51")
for (name, body), color, offset in zip(layers.items(), colors, [480, 0, 0]):
    skin = body.extract_surface(algorithm="dataset_surface")
    skin.points = skin.points + offset * radial
    plot.add_mesh(skin, color=color, label=name, smooth_shading=False)
show(plot, "plate_volumes", tilt=2)


# %% Slice the true volumes across central Sumatra. Flatten the section to
# arc distance and depth to see the thin layers without distorting the mesh.
anchor = xyz(trench)[np.argmin(np.abs(trench[:, 1] + 2))]
eastward = np.cross([0, 0, 1], anchor)
eastward /= np.linalg.norm(eastward)
across = (eastward + np.cross(anchor, eastward)) / np.sqrt(2)
normal = np.cross(anchor, across)
plot = pv.Plotter(window_size=(1100, 660))
for (name, body), color in zip(layers.items(), colors):
    cut = body.slice(normal=normal, origin=anchor * R)
    coords = cut.points
    distance = R * np.arctan2(coords @ across, coords @ anchor)
    cut.points = np.column_stack((distance, np.zeros(len(coords)), np.linalg.norm(coords, axis=1) - R))
    window = cut.clip_box(bounds=(-370, 370, -1, 1, -160, 1), invert=False)
    plot.add_mesh(window, color=color, label=name, lighting=False)
for z in (0, -30, -90, -130):
    plot.add_point_labels([[-440., 0., z]], [f"{-z} km"], show_points=False,
                          shape=None, font_size=15, text_color="#253b51", always_visible=True)
plot.set_scale(zscale=2)
plot.add_text("SW   /   Sumatra, 2°S   /   NE       Vertical scale ×2", font_size=14, color="#253b51")
show(plot, "plate_section", direction=(0, -1, 0))

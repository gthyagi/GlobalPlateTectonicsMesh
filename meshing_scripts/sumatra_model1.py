# %% [markdown]
# # Sumatra Model 1 — plate footprints and volumes
#
# Run the cells in order with the UW3 amr-dev kernel, on one process.
# The incoming plate and slab share nodes across their crust and mantle layers.
# The final cells rebuild the interior as six conforming tetrahedral regions.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyvista as pv
import underworld3 as uw
from matplotlib.path import Path as Polygon
from scipy.optimize import minimize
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


def show(plot, name, tilt=0, legend=True, direction=None, scale=None):
    """Fit each view to the notebook and save a standalone interactive copy."""
    plot.set_background("#f6f8fa")
    if direction is None:
        direction = radial + tilt * np.array([-0.4, 0, -1])
    plot.view_vector(direction, viewup=(0, 0, 1))
    plot.enable_parallel_projection()
    plot.reset_camera()
    plot.camera.zoom(1.23 if legend else 1.02)
    if scale is not None:
        plot.camera.parallel_scale = scale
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


# %% Load the paired Slab2 surfaces used in the original Model 1 notebook.
# Pair by row before clipping. The Moho and LAB are laterally offset
# from the top, so independently cropped files have different lengths.
slab_source = source.parents[2] / "slab2_data_mod/sum/sum_lld_files"


def slab_samples(layer):
    return np.loadtxt(slab_source / f"sum_5up_{layer}_lld.txt", delimiter=",")


profiles = np.stack([slab_samples(k) for k in
                     ("top_layer", "bot_layer_-30", "bot_layer_var")], axis=1)
x, y, z = profiles[:, 0].T
keep = (x >= 83) & (x <= 124) & (y >= -15) & (y <= 22.5)
# The deep edge of the archived LAB was clipped independently.
bx, by, bz = profiles[:, 2].T
base_limit = bz[(by <= 22.5) & Polygon(box).contains_points(profiles[:, 2, :2])].max()
profiles = profiles[keep & Polygon(box).contains_points(profiles[:, 0, :2])]
top_samples = profiles[:, 0]
print(f"{len(profiles):,} paired slab profiles")


# %% Refine the trench and sharp changes in basal depth. The Model 1
# forearc ends at 22.5°N, where the shallow surface meets the flat base.
basal_ring = read_outline("up_plate_bot_bd")
contour = np.array([p for p in basal_ring if tuple(p) not in wall])
neighbors = cKDTree(age_xy).query(age_xy[continental], k=9)[1]
margin = age_xy[continental][~continental[neighbors].all(axis=1)]
north = np.linspace([91.8, 22.5], [95.5, 22.5], 48)
# Resolve the downdip end on the surface triangulation as well.
deep_targets = top_samples[top_samples[:, 2] > 75, :2][::3]
targets = np.vstack((trench, contour, margin, north, deep_targets))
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


# %% Select the slab footprint on the same triangulation as the upper plate.
# Share all three incoming-plate horizons along the trench, including its
# two wall endpoints. Use the original surface vertex IDs for the join.
oc_nodes, up_nodes = [np.unique(surface.regular_faces[surface["Plate"] == k]) for k in (1, 2)]
seam, ocean_join, upper_join = np.intersect1d(oc_nodes, up_nodes, return_indices=True)
assert len(seam) == line.n_points
tree = cKDTree(top_samples[:, :2])
uf = overriding_plate.regular_faces
distance, nearest = tree.query(up_xy)
on_seam = np.isin(np.arange(len(up_xy)), upper_join)
# Keep the sampled slab and the forearc, with one row of triangles at the rim.
selected = ((distance < 0.045) | on_seam)[uf].any(axis=1)
selected &= (up_xy[uf, 1].mean(axis=1) <= 22.5) | on_seam[uf].any(axis=1)
selected[selected] = connected_patch(uf[selected])


# Fill pinches where adjacent lobes of the footprint touch only at a vertex.
def boundary_edges(faces):
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique, count = np.unique(np.sort(sides, axis=1), return_counts=True, axis=0)
    assert count.max() == 2
    return unique[count == 1]


while True:
    rim, counts = np.unique(boundary_edges(uf[selected]), return_counts=True)
    if counts.max() == 2:
        break
    selected |= np.isin(uf, rim[counts > 2]).any(axis=1)
assert counts.max() == 2
ids, inverse = np.unique(uf[selected].ravel(), return_inverse=True)
sf = inverse.reshape(-1, 3)
join = np.searchsorted(ids, upper_join)
assert np.array_equal(ids[join], upper_join)
print(f"{len(sf):,} slab columns and {len(join):,} shared trench nodes per horizon")

# %% Reconstruct dipping columns, retaining the original normal offsets.
# Sample across several neighbours to avoid stairs in the steep slab.
slab_ll = up_xy[ids]
dist, ix = tree.query(slab_ll, k=8)
w = 1 / np.maximum(dist, 1.0e-6) ** 2
w /= w.sum(axis=1, keepdims=True)
sampled = np.einsum("ij,ijkl->ikl", w, profiles[ix])
offset = sampled[:, 1:] - sampled[:, :1]
roof = np.maximum(sampled[:, 0, 2], up_depth[ids])
roof[up_depth[ids] < 90] = up_depth[ids][up_depth[ids] < 90]
# Avoid a vertical 90 km step at the cropped northern trench tip.
# Taper both sides of the contact over the first few surface elements.
separation = (
    R * cKDTree(overriding_plate.points[upper_join] / R).query(overriding_plate.points / R)[0]
)
up_depth = np.minimum(up_depth, 3 * separation)
roof = np.minimum(roof, 3 * separation[ids])
roof[join] = 0
direction = overriding_plate.points[ids] / R
slab_top = direction * (R - roof[:, None])

# Fade the lateral shift into the vertical incoming columns at the trench
# and keep side-wall nodes on their original radial lines.
wall_frame = np.array([se - sw, nw - sw])
uv = (slab_ll - sw) @ np.linalg.inv(wall_frame)
reach = np.min(np.minimum(uv, 1 - uv) * np.linalg.norm(wall_frame, axis=1), axis=1)
near = cKDTree(slab_ll[join]).query(slab_ll)[0]
blend = np.clip(near / 1.5, 0, 1)
thickness = np.linalg.norm(offset * [110, 110, 1], axis=2)
thickness[join, 0] = 30
thickness[join, 1] = R - np.linalg.norm(mantle_lid.points[ocean_join], axis=1)
if np.dot(overriding_plate.cell_normals[selected][0], direction[sf[0, 0]]) < 0:
    sf = sf[:, ::-1]


def shifted_columns(scale, column_thickness):
    levels = [slab_top]
    for j in range(2):
        shift = offset[:, j, :2] * scale[:, None]
        wall_shift = shift @ np.linalg.inv(wall_frame)
        taper = np.clip(np.minimum(uv, 1 - uv) * np.linalg.norm(wall_frame, axis=1) / 1.65, 0, 1)
        # Where the deep tip ends inside the box, retain the inward dip.
        inward = wall_shift * (uv - 0.5) < 0
        taper = np.maximum(taper, inward * np.clip((roof[:, None] - 350) / 200, 0, 1))
        shift = (wall_shift * taper) @ wall_frame
        vertical = np.sqrt(np.maximum(column_thickness[:, j] ** 2 - (shift**2).sum(1) * 110**2, 0))
        # Restrict the tip to the observed basal extent before local repair.
        if j == 1:
            vertical = np.minimum(vertical, base_limit - roof)
        levels.append(xyz(slab_ll + shift) * (R - roof - vertical)[:, None])
    return levels


def wedge_block(faces, top, bottom):
    cells = np.column_stack((faces, faces + len(bottom)))
    return pv.UnstructuredGrid({pv.CellType.WEDGE: cells}, np.vstack((bottom, top)))


def jacobians(levels):
    return np.minimum.reduce(
        [
            wedge_block(sf, a, b).cell_quality("scaled_jacobian")["scaled_jacobian"]
            for a, b in zip(levels, levels[1:])
        ]
    )


# %% Blend total thickness across the trench before constructing the dipping columns.
# Use the same spherical reference surface for every column, independent of slab depth.
transition_km = 18.0
trench_edges = boundary_edges(sf)
trench_edges = trench_edges[np.isin(trench_edges, join).all(axis=1)]
assert len(trench_edges) == line.n_cells
unblended_base = shifted_columns(blend, thickness)[2]
# Use the depth uncertainty from the same 2018 Slab2 release as Model 1.
# Treat it as a geometric proxy. Outside one grid spacing, keep the sample.
unc_file = (
    root
    / "data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018"
    / "sum_slab2_unc_02.23.18.grd"
)
unc_xy, sigma = samples(unc_file, ("x", "y"))
valid = np.isfinite(sigma) & (sigma > 0)
distance_deg, nearest = cKDTree(unc_xy[valid]).query(slab_ll)
uncertainty = np.where(distance_deg <= 0.05, sigma[valid][nearest], 0.0)

# Keep the fixed-width prediction for a controlled comparison before meshing.
fixed_columns = thickness.copy()
fixed_columns[:, 1] = uw.meshing.blend_plate_thickness(
    direction * R, thickness[:, 1], trench_edges, width=transition_km
)
fixed_base = shifted_columns(blend, fixed_columns)[2]
# Use a modelling limit of 2.5 times local depth uncertainty, capped at 18 km.
uncertainty_factor = 2.5
blended = thickness.copy()
blended[:, 1] = uw.meshing.blend_plate_thickness(
    direction * R,
    thickness[:, 1],
    trench_edges,
    width=transition_km,
    uncertainty=uncertainty,
    top_depth=roof,
    uncertainty_factor=uncertainty_factor,
)
np.testing.assert_array_equal(blended[join, 1], thickness[join, 1])
assert (blended[:, 1] > blended[:, 0]).all()
change = blended[:, 1] - thickness[:, 1]
limit = np.minimum(transition_km, uncertainty_factor * uncertainty)
assert np.all(np.abs(change) <= limit + np.spacing(thickness[:, 1]))
print(
    "Unconstrained by data, left unchanged",
    ((uncertainty == 0) & (fixed_columns[:, 1] != thickness[:, 1])).sum(),
)
print(
    "Maximum blend width (km)",
    transition_km,
    "columns",
    np.count_nonzero(change),
    "largest change (km)",
    np.abs(change).max(),
)
levels = shifted_columns(blend, blended)
blended_base = levels[2].copy()
# %% Keep the top and the shared trench fixed while untangling local folds.
# The wedge Jacobian is linear across each triangular section and quadratic
# through its thickness. Bound its three Bernstein coefficients at each corner.


def determinants(layers, faces, derivative=False):
    top, base = layers[:, faces]
    u = top[:, 1] - top[:, 0]
    v = top[:, 2] - top[:, 0]
    a = base[:, 1] - base[:, 0]
    b = base[:, 2] - base[:, 0]
    height = top - base
    normals = np.stack(
        [np.cross(u, v), (np.cross(u, b) + np.cross(a, v)) / 2, np.cross(a, b)], axis=1
    )
    det = normals @ height.transpose(0, 2, 1)
    if not derivative:
        return det
    return det, normals, height, u, v, a, b


def untangle(levels):
    start = np.array(levels)
    repaired = start.copy()
    # Use local face area times column length as a fixed volume scale.
    scales = []
    for top, base in zip(start, start[1:]):
        a, b, c = top[sf].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        scales.append(area * np.linalg.norm((top - base)[sf], axis=2).mean(axis=1))
    scales = np.array(scales)
    for step in range(9):
        ratio = (
            np.array([determinants(repaired[j : j + 2], sf).min(axis=(1, 2)) for j in range(2)])
            / scales
        )
        quality = jacobians(repaired)
        bad = (ratio.min(axis=0) < 0.008) | (quality < 0.01)
        print(f"Pass {step}: {bad.sum()} columns below the quality targets")
        if step:
            scales[:, bad] *= 1.4
        if not bad.any():
            return repaired
        active = np.unique(sf[bad])
        for _ in range(1 + step):
            active = np.unique(sf[np.isin(sf, active).any(axis=1)])
        free = active[~fixed[active]]
        mask = np.isin(sf, free).any(axis=1)
        faces = sf[mask]

        def objective(delta):
            delta = delta.reshape(2, -1, 3)
            repaired[1:, free] = start[1:, free] + delta
            cost = 0.5 * (delta**2).sum()
            gradient = np.zeros_like(repaired)
            # Penalise changes in crustal thickness while resolving folds.
            h = repaired[1, free] - repaired[0, free]
            length = np.linalg.norm(h, axis=1)
            diff = length - np.linalg.norm(start[1, free] - start[0, free], axis=1)
            cost += 20 * np.dot(diff, diff)
            gradient[1, free] += 40 * (diff / length)[:, None] * h
            for j in range(2):
                det, normals, height, u, v, a, b = determinants(repaired[j : j + 2], faces, True)
                scale = scales[j, mask, None, None]
                margin = det / scale - 0.055
                failed = (margin < 0).any(axis=(1, 2))
                penalty = np.minimum(margin[failed], 0)
                weight = 1.0e5
                cost += 0.5 * weight * (penalty**2).sum()
                coeff = weight * penalty / scale[failed]
                gn = coeff @ height[failed]
                gh = coeff.transpose(0, 2, 1) @ normals[failed]
                n, m, k = gn.transpose(1, 0, 2)
                du = np.cross(v[failed], n) + np.cross(b[failed], m) / 2
                dv = np.cross(n, u[failed]) + np.cross(m, a[failed]) / 2
                da = np.cross(b[failed], k) + np.cross(v[failed], m) / 2
                db = np.cross(k, a[failed]) + np.cross(m, u[failed]) / 2
                np.add.at(gradient[j], faces[failed], gh + np.stack([-du - dv, du, dv], axis=1))
                np.add.at(
                    gradient[j + 1], faces[failed], -gh + np.stack([-da - db, da, db], axis=1)
                )
            return cost, (gradient[1:, free] + delta).ravel()

        result = minimize(
            objective,
            (repaired - start)[1:, free].ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 400},
        )
        objective(result.x)
    raise RuntimeError("Slab quality targets not reached")


fixed = (near < 1.0e-6) | (reach < 1.0e-5)
levels = untangle(levels)
q = jacobians(levels)
assert q.min() >= 0.01
print(f"Minimum slab scaled Jacobian {q.min():.5f}")
column_length = np.linalg.norm(levels[1] - levels[0], axis=1)
print("Crust column length in km (min, median, max)", np.percentile(column_length, [0, 50, 100]))


# %% Fit the upper plate to the dipping contact.
# Taper the overriding plate to zero on the shared edge. A prism with
# one or two collapsed columns becomes a pyramid or tetrahedron.
def taper_upper():
    t = uf.copy()
    if np.dot(overriding_plate.cell_normals[0], overriding_plate.points[t[0, 0]]) < 0:
        t = t[:, ::-1]
    collapse = on_seam[t].sum(axis=1)
    n = len(up_xy)
    bottom = overriding_plate.points * (1 - up_depth[:, None] / R)
    top = overriding_plate.points
    t0 = t[collapse == 0]

    def rotate_faces(faces, first):
        order = (first[faces].argmax(1)[:, None] + np.arange(3)) % 3
        return np.take_along_axis(faces, order, axis=1).T

    i, j, k = rotate_faces(t[collapse == 1], on_seam)
    a, b, c = rotate_faces(t[collapse == 2], ~on_seam)
    # Three collapsed columns have no volume at the trench.
    cells = {
        pv.CellType.WEDGE: np.column_stack((t0, t0 + n)),
        pv.CellType.PYRAMID: np.column_stack((j, j + n, k + n, k, i + n)),
        pv.CellType.TETRA: np.column_stack((a, b + n, c + n, a + n)),
    }
    cap = pv.UnstructuredGrid(cells, np.vstack((bottom, top))).remove_unused_points()
    return cap


cap = taper_upper()
skin = cap.extract_surface(algorithm="dataset_surface")
assert skin.is_manifold and cap.compute_cell_sizes()["Volume"].min() > 0
assert cap.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > 0
assert np.all(roof >= up_depth[ids] - 1.0e-8)
cap.save(output / "upper_plate_tapered.vtu")


# %% Connect the three horizons by index. The two crustal volumes share
# their vertical end faces, as do the two lithospheric mantle volumes.
n_oc_nodes = incoming.n_points
ocean_levels = np.array(
    [crust.points[n_oc_nodes:], crust.points[:n_oc_nodes], mantle_lid.points[:n_oc_nodes]]
)
np.testing.assert_allclose(levels[:, join], ocean_levels[:, ocean_join], atol=1e-8, rtol=0)
levels[:, join] = ocean_levels[:, ocean_join]
interior = np.setdiff1d(np.arange(len(ids)), join)
slab_ids = np.empty(len(ids), dtype=int)
slab_ids[join] = ocean_join
slab_ids[interior] = n_oc_nodes + np.arange(len(interior))
horizons = np.concatenate((ocean_levels, levels[:, interior]), axis=1)
stride = horizons.shape[1]
oc_faces = crust.cells_dict[pv.CellType.WEDGE][:, :3]
joined_faces = np.vstack((oc_faces, slab_ids[sf]))
assert connected_patch(joined_faces).all()


# Each interior edge in the original trench must appear on both sides.
def join_edges(faces):
    rim = boundary_edges(faces)
    return rim[np.isin(rim, ocean_join).all(axis=1)]


shared = join_edges(oc_faces)
np.testing.assert_array_equal(shared, join_edges(slab_ids[sf]))
assert len(shared) == line.n_cells
cells = np.column_stack((joined_faces + stride, joined_faces))
plate = pv.UnstructuredGrid(
    {pv.CellType.WEDGE: np.vstack((cells, cells + stride))}, horizons.reshape(-1, 3)
)
plate.cell_data["Layer"] = np.repeat([1, 2], len(joined_faces))
plate.cell_data["Subducted"] = np.tile(np.arange(len(joined_faces)) >= len(oc_faces), 2).astype(int)
plate.point_data["Depth (km)"] = R - np.linalg.norm(plate.points, axis=1)
plate.cell_data["Scaled Jacobian"] = plate.cell_quality("scaled_jacobian")["scaled_jacobian"]
assert plate.cell_data["Scaled Jacobian"].min() >= 0.01
assert plate.extract_surface(algorithm="dataset_surface").is_manifold
assert plate.connectivity()["RegionId"].max() == 0
plate.save(output / "connected_plate.vtu")
print(f"{plate.n_cells:,} wedges, {2*len(shared):,} shared trench faces")
for code, name in [(1, "slab_crust"), (2, "slab_mantle")]:
    part = plate.extract_cells((plate["Layer"] == code) & (plate["Subducted"] == 1))
    assert part.extract_surface(algorithm="dataset_surface").is_manifold
    part.save(output / f"{name}.vtu")


# %% Check all three horizons in the original geographic frame. Compare
# archive points to triangles and mesh vertices to their nearest sample.
files = ["sum_5up_top_layer_surface", "sum_crustal_volume", "sum_litho_volume"]
slab_surfaces = [pv.PolyData.from_regular_faces(level, sf) for level in levels]
for a, b in [(0, 1), (1, 2), (0, 2)]:
    assert slab_surfaces[a].collision(slab_surfaces[b])[1] == 0
residuals = []
with (output / "slab_errors.csv").open("w") as report:
    print(
        "surface,samples,mean_km,p95_km,max_km,peak_lon,peak_lat,node_to_sample_p95_km,"
        "node_to_sample_max_km",
        file=report,
    )
    for name, file, layer in zip(("Top", "Moho", "LAB"), files, levels):
        ll, dep = archived_surface(file)
        if file.endswith("volume"):
            # The top is repeated first in both archived volume files.
            ll, dep = ll[len(profiles) :], dep[len(profiles) :]
        ref = xyz(ll) * (R - dep[:, None])
        base = pv.PolyData.from_regular_faces(layer, sf)
        _, close = base.find_closest_cell(ref, return_closest_point=True)
        errors = np.linalg.norm(close - ref, axis=1)
        reverse = cKDTree(ref).query(layer)[0]
        assert np.isfinite(errors).all() and np.isfinite(reverse).all()
        p95 = np.percentile(errors, 95)
        print(
            name,
            len(errors),
            errors.mean(),
            p95,
            errors.max(),
            *ll[errors.argmax()],
            np.percentile(reverse, 95),
            reverse.max(),
            sep=",",
            file=report,
        )
        print(f"{name}: mean {errors.mean():.2f}, p95 {p95:.2f}, max {errors.max():.2f} km")
        residuals.append((ref, errors))
        print(f"Mesh node to nearest {name} sample: maximum {reverse.max():.2f} km")


# %% Locate deviations at the clipped edges and the deep tip.
plot = pv.Plotter(window_size=(1100, 880))
points_ref, error_lab = residuals[-1]
plot.add_points(
    points_ref,
    scalars=error_lab,
    point_size=4,
    cmap="inferno_r",
    scalar_bar_args=dict(title="Slab LAB misfit (km)", color="#253b51", fmt="%.1f"),
)
show(plot, "slab_misfit", legend=False)


# %% Inspect the connected plate with the overriding plate hidden.
plot = pv.Plotter(window_size=(1100, 880))
for layer, color, name in zip((1, 2), colors, ("Crust", "Lithospheric mantle")):
    part = plate.extract_cells(plate["Layer"] == layer)
    plot.add_mesh(
        part.extract_surface(algorithm="dataset_surface"), color=color, label=name, ambient=0.38
    )
plot.add_mesh(line, color=trench_color, line_width=4, label="Sunda trench")
show(plot, "connected_plate", direction=radial + np.array([0, 0, 3]))


# %% Inspect the slab top and the depth reached along the Sunda margin.
plot = pv.Plotter(window_size=(1100, 880))
top = pv.PolyData.from_regular_faces(levels[0], sf)
top["Depth (km)"] = np.maximum(R - np.linalg.norm(top.points, axis=1), 0)
plot.add_mesh(
    top,
    scalars="Depth (km)",
    cmap="viridis_r",
    lighting=False,
    scalar_bar_args=dict(color="#253b51", fmt="%.0f"),
)
plot.add_mesh(line, color=trench_color, line_width=3)
show(plot, "slab_depth", legend=False)


# %% Slice the connected bodies across Sumatra and Java at true scale.
def plate_section(latitude, name):
    centre = xyz(trench)[np.argmin(np.abs(trench[:, 1] - latitude))]
    east = np.cross([0, 0, 1], centre)
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    axis = (east + north) / np.sqrt(2) if latitude == -2 else north
    plane = np.cross(centre, axis)
    plot = pv.Plotter(window_size=(1100, 880))
    for body, color, label in zip(
        (plate.extract_cells(plate["Layer"] == 1), plate.extract_cells(plate["Layer"] == 2), cap),
        colors,
        ("Crust", "Lithospheric mantle", "Upper plate"),
    ):
        cut = body.slice(normal=plane, origin=centre * R)
        coords = cut.points
        distance = R * np.arctan2(coords @ axis, coords @ centre)
        cut.points = np.column_stack(
            (distance, np.zeros(len(coords)), np.linalg.norm(coords, axis=1) - R)
        )
        window = cut.clip_box(bounds=(-350, 750, -1, 1, -750, 1), invert=False)
        plot.add_mesh(window, color=color, label=label, lighting=False)
    for depth in (0, 90, 300, 660):
        plot.add_point_labels(
            [[-440.0, 0.0, -depth]],
            [f"{depth} km"],
            show_points=False,
            shape=None,
            font_size=16,
            text_color="#253b51",
            always_visible=True,
        )
    plot.add_text(f"{name}    /    No vertical exaggeration", font_size=14, color="#253b51")
    show(plot, name.lower() + "_slab_section", direction=(0, -1, 0), scale=580)


plate_section(-2, "Sumatra")
plate_section(-11, "Java")


# %% [markdown]
# ## Conforming regional mesh
#
# Keep the original upper and lower triangles. Rebuild the interior and
# walls together so the plate interfaces share vertices with the mantle.
# The UW3 utilities below are internal to the fault-surfaces branch.

# %%
from enum import Enum
from itertools import permutations, combinations
import vtk
from petsc4py import PETSc
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from underworld3.utilities import place_surface as ps
from underworld3.utilities.tetrahedral_quality import _metrics
from underworld3.utilities.tetrahedral_smoothing import _loss


def uv(x):
    a, b, c = x.T
    ll = np.degrees(np.column_stack([np.arctan2(b, a), np.arctan2(c, np.hypot(a, b))]))
    return (ll - sw) @ np.linalg.inv(np.array([se - sw, nw - sw]))


def walls(x):
    a, b = uv(x).T
    return np.column_stack([b, 1 - a, 1 - b, a])


def signed(x, t):
    a, b, c = (x[t[:, 1:]] - x[t[:, :1]]).transpose(1, 0, 2)
    return np.sum(a * np.cross(b, c), axis=1)


# Recover the upper-plate top and base by matching the saved surface directions
st = surface.regular_faces
up = st[surface["Plate"] == 2]

n = len(plate.points) // 3
plate_tri = plate.cells_dict[pv.CellType.WEDGE][: plate.n_cells // 2, 3:]
u = np.unique(up)
up_xy = surface.points[u]
d, idx = cKDTree(up_xy).query(cap.points * (R / np.linalg.norm(cap.points, axis=1))[:, None])
assert d.max() < 1e-6
depth = np.zeros(len(surface.points))
np.maximum.at(depth, u[idx], R - np.linalg.norm(cap.points, axis=1))
depth[depth < 1e-6] = 0
d, ix = cKDTree(surface.points).query(
    plate.points[:n] * (R / np.linalg.norm(plate.points[:n], axis=1))[:, None]
)
assert d.max() < 1e-6
slab = plate_tri[plate["Subducted"][: len(plate_tri)] == 1]
slab_faces = ix[slab]


def outward(f):
    a, b, c = surface.points[f].transpose(1, 0, 2)
    return np.where((np.sum(a * np.cross(b - a, c - a), axis=1) > 0)[:, None], f, f[:, ::-1])


up = outward(up)
slab_faces = outward(slab_faces)
print("topology", len(plate_tri), len(slab), len(up), len(ix), len(np.unique(ix)))
# %% Merge touching horizons so zero-thickness layers collapse to shared faces.
top = np.arange(len(depth))
bot = top.copy()
bot[depth > 0] = len(top) + np.arange((depth > 0).sum())
X = np.vstack((surface.points, surface.points[depth > 0] * (1 - depth[depth > 0, None] / R)))
pad = R - np.linalg.norm(plate.points[:n], axis=1) - depth[ix]
print("min gap", pad.min(), "thin count", ((pad > 1e-6) & (pad < 1)).sum())
assert pad.min() > -1.0e-6
pids = bot[ix].copy()
gap = pad > 1.0e-6
pids[gap] = len(X) + np.arange(gap.sum())
X = np.vstack([X, plate.points[:n][gap]])
slab_top = np.full(len(depth), -1)
slab_top[ix] = pids


# %% Subdivide the tapered upper plate and mantle wedge in radial steps.
def tet_quality(x, t):
    return _metrics(x[t])[1] * np.sign(signed(x, t))


def divide(lo, hi, faces):
    wedges = np.column_stack((lo[faces], hi[faces]))
    ranks = np.argsort(np.argsort(faces, axis=1), axis=1)
    pieces = []
    for perm in permutations(range(3)):
        pattern = ps._prism_tets(range(6), [*perm, 3, 4, 5])
        w = wedges[(ranks == perm).all(1)]
        pieces.append(w[:, pattern].reshape(-1, 4))
    t = np.vstack(pieces)
    return t[(np.diff(np.sort(t, axis=1), axis=1) > 0).all(1)]


def rim(f):
    e, c = np.unique(
        np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)), axis=0, return_counts=True
    )
    return e[c == 1]


# per-column interpolation with collapsed pockets
def stack(lo, hi, faces, max_spacing):
    global X
    v = np.unique(faces)
    steps = np.zeros(len(lo), int)
    steps[v] = np.ceil(np.linalg.norm(X[hi[v]] - X[lo[v]], axis=1) / max_spacing)
    prev = lo
    cells = []
    for step in range(1, steps.max() + 1):
        nxt = hi.copy()
        active = np.flatnonzero(steps > step)
        if len(active):
            nxt[active] = len(X) + np.arange(len(active))
            X = np.vstack(
                [X, X[lo[active]] + (step / steps[active, None]) * (X[hi[active]] - X[lo[active]])]
            )
        cells.append(divide(prev, nxt, faces[(steps[faces] >= step).any(1)]))
        prev = nxt
    return np.vstack(cells)


# %% Pick one consistent prism diagonal per edge. Evaluate the six UW3
# templates only near low quality cells and flip compatible pairs jointly.
perms = np.array(list(permutations(range(3))))
patterns = np.array([ps._prism_tets(range(6), [*r, 3, 4, 5]) for r in perms])
bits = np.array([[r[j] < r[i] for i, j in [(0, 1), (1, 2), (2, 0)]] for r in perms])
lookup = np.full(8, -1)
lookup[bits @ [1, 2, 4]] = np.arange(6)


def split_layer(lo, hi, faces):
    w = np.column_stack((lo[faces], hi[faces]))
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]]
    edge, inv = np.unique(np.sort(sides.reshape(-1, 2)), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    rev = sides[:, :, 0] > sides[:, :, 1]
    key = rev @ [1, 2, 4]
    quality = np.full((len(faces), 8), -1.0)
    for k, p in zip(bits @ [1, 2, 4], patterns):
        t = w[:, p].reshape(-1, 4)
        quality[:, k] = tet_quality(X, t).reshape(-1, 3).min(1)
    row = np.arange(len(faces))
    # For each edge compare both adjacent worst scores before and after flipping.
    order = np.argsort(inv.ravel())
    ids, begin, count = np.unique(inv.ravel()[order], return_index=True, return_counts=True)
    pair = np.stack((order[begin], order[begin + count - 1]), axis=1)
    fi, bit = pair // 3, 1 << (pair % 3)
    for it in range(18):
        old = quality[fi, key[fi]]
        new = quality[fi, key[fi] ^ bit]
        benefit = new.min(1) - old.min(1)
        better = np.flatnonzero((benefit > 1e-12) & (old.min(1) < 0.03))
        if not len(better):
            break
        used = np.zeros(len(faces), bool)
        for j in better[np.argsort(-benefit[better])]:
            if not used[fi[j]].any():
                key[fi[j]] ^= bit[j]
                used[fi[j]] = True
    # Resolve blocked flips on small patches. Forbid invalid states and
    # minimise the number of sub-threshold wedges with compatible diagonals.
    for threshold in [0.01, 1.0e-6]:
        bad = quality[row, key] < threshold
        if not bad.any():
            continue

        for radius in (1, 2, 4):
            active = bad.copy()
            for _ in range(radius):
                active[fi[active[fi].any(1)].ravel()] = True
            f, k = np.where((quality > 0) & active[:, None])
            mid = active[fi].all(1)
            interior = np.where(mid)[0]

            outside = np.zeros(len(edge), bool)
            outside[inv[~active]] = True
            valid = ~(((key[f, None] ^ k[:, None]) & [1, 2, 4]).astype(bool) & outside[inv[f]]).any(
                1
            )
            f, k = f[valid], k[valid]
            var = np.arange(len(f))
            # signed direction on each internal edge must cancel
            rows = np.r_[f, len(faces) + inv[f].ravel()]
            cols = np.r_[var, np.repeat(var, 3)]
            sign = 2 * (((k[:, None] & [1, 2, 4]) != 0)).astype(float) - 1
            A = coo_matrix(
                (np.r_[np.ones(len(var)), sign.ravel()], (rows, cols)),
                shape=(len(faces) + len(edge), len(var)),
            ).tocsr()
            use = np.r_[np.flatnonzero(active), len(faces) + interior[count[interior] == 2]]
            b = (use < len(faces)).astype(float)
            score = quality[f, k]
            cost = (score < 0.01).astype(float) + 1e-4 / score + 0.001 * (k != key[f])
            res = milp(
                cost,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(A[use], b, b),
                options={"time_limit": 12.0},
            )
            if res.x is not None:
                chosen = res.x > 0.5
                key[f[chosen]] = k[chosen]
                break
    q = quality[row, key]
    assert q.min() > 0
    t = w[row[:, None, None], patterns[lookup[key]]]
    return t.reshape(-1, 4)


def solid_layers():
    global X
    prev = pids
    blocks = []
    for layer, steps in enumerate([2, 4]):
        for i in range(1, steps + 1):
            nxt = len(X) + np.arange(n)
            X = np.vstack(
                (
                    X,
                    plate.points[n * layer : n * (layer + 1)] * (1 - i / steps)
                    + plate.points[n * (layer + 1) : n * (layer + 2)] * (i / steps),
                )
            )
            blocks.append(split_layer(nxt, prev, plate_tri))
            prev = nxt
    return np.vstack(blocks)


# %% Use two crustal layers and four lithospheric mantle layers.
upper_base = bot.copy()
upper = stack(bot, top, up, 36)
wedge = stack(slab_top, bot, slab_faces, 34)
for t in (upper, wedge):
    q = tet_quality(X, t)
    print("tet quality", len(t), q.min(), (q < 0.01).sum())
solid = solid_layers()


# %% Isolate the unfilled mantle cavity.
def exposed(t):
    f = t[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    a, b, c = np.sort(f, axis=1).T
    key = (a * len(X) + b) * len(X) + c
    _, idx, cnt = np.unique(key, return_index=True, return_counts=True)
    assert cnt.max() == 2
    return f[idx[cnt == 1]]


def outside(f):
    a, b, c = np.sort(f, axis=1).T
    _, idx, cnt = np.unique((a * len(X) + b) * len(X) + c, return_index=True, return_counts=True)
    assert cnt.max() == 2
    return f[idx[cnt == 1]]


outer = outside(np.vstack([exposed(t) for t in [upper, wedge, solid]]))
W = walls(X)
on_side = (W[outer] < 1.0e-6).all(1)
on_top = (np.linalg.norm(X[outer], axis=2) > R - 1.0e-6).all(1)
print("outer", len(outer), on_side.sum(0), on_top.sum(), len(st))
inner = outer[~(on_top | on_side.any(1))]
border = rim(inner)

# %% Tie the four remeshed walls to the original lower boundary.
start = len(X)
shell = grid.extract_surface(algorithm="dataset_surface")
bot = shell.regular_faces[
    (np.linalg.norm(shell.points, axis=1)[shell.regular_faces] < R - 999.99).all(1)
]
ids, ind = np.unique(bot, return_inverse=True)
lower = ind.reshape(-1, 3) + len(X)
X = np.vstack([X, shell.points[ids]])
print(len(lower), len(X))
lowrim = rim(lower)
corners = []
for edge in [border, lowrim]:
    v = np.unique(edge)
    mid = walls(X[v]) < 1e-6
    corners.append([v[mid[:, j] & mid[:, j - 1]].item() for j in range(4)])
lines = []
for a, b in zip(*corners):
    path = np.linspace(X[a], X[b], 13)
    nodes = np.r_[a, len(X) + np.arange(len(path) - 2), b]
    X = np.vstack((X, path[1:-1]))
    lines.append(np.column_stack([nodes[:-1], nodes[1:]]))
ends = np.array([sw, se, ne, nw])
sides = []
for j in range(4):
    edges = np.vstack([border, lowrim])
    edge = edges[(walls(X[edges.ravel()])[:, j] < 1e-6).reshape(-1, 2).all(1)]
    loop = ps._single_loop(np.vstack([edge, lines[j], lines[(j + 1) % 4]]), "wall")
    a, b = ends[[j, (j + 1) % 4]]
    length = np.linalg.norm(b - a) * 110
    param = uv(X[loop])[:, j % 2]
    xy = np.column_stack(
        [(param if j < 2 else 1 - param) * length, np.linalg.norm(X[loop], axis=1)]
    )
    faces, extra = ps._gmsh_fill_2d(xy, list(range(len(loop))), [], size_of=lambda x, y: 80.0)
    extra = np.array(extra)
    ll = np.radians(a + (b - a) * extra[:, :1] / length)
    lon, lat = ll.T
    new = (
        np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
        * extra[:, 1:2]
    )
    sides.append(np.r_[loop, len(X) + np.arange(len(new))][faces])
    X = np.vstack((X, new))
    print("side", j, len(faces))
mantle_shell = np.vstack([inner, lower, *sides])
assert not len(rim(mantle_shell))
ids, ind = np.unique(mantle_shell, return_inverse=True)


# %% Test disjoint triangles for crossings, grouping by size to prune distant pairs.
def intersecting(xyz, f):
    a = xyz[f]
    lo = a.min(1)
    hi = a.max(1)
    centers = (lo + hi) / 2
    r = np.linalg.norm((lo - hi) / 2, axis=1)
    groups = np.floor(np.log2(np.maximum(1, r))).astype(int)
    groups = [np.flatnonzero(groups == k) for k in np.unique(groups)]
    bad = []
    for k, g in enumerate(groups):
        t = cKDTree(centers[g])
        for h in groups[k:]:
            l = t.sparse_distance_matrix(
                cKDTree(centers[h]), r[g].max() + r[h].max(), output_type="coo_matrix"
            )
            i, j = g[l.row], h[l.col]
            ok = ((lo[i] <= hi[j]) & (hi[i] >= lo[j])).all(1)
            if g is h:
                ok &= i < j
            i, j = i[ok], j[ok]
            ok = ~(f[i, :, None] == f[j, None, :]).any((1, 2))
            for u, v in zip(i[ok], j[ok]):
                if vtk.vtkTriangle.TrianglesIntersect(*a[u], *a[v]):
                    bad.append((u, v))
    return np.array(bad, dtype=int).reshape(-1, 2)


# %% Repair deep edge crossings before filling. Move only the six layers
# below the slab top, penalising thin cells around the repaired edge.
T = mantle_shell
bad = intersecting(X[ids], ind.reshape(-1, 3))
print(len(bad), "crossing pairs")
n = len(plate.points) // 3
end = start - 6 * n
columns = plate_tri
e, c = np.unique(
    np.sort(columns[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)), axis=0, return_counts=True
)
e = e[c == 1]
neighbors = csr_matrix((np.ones(len(e)), e.T), shape=(n, n))
neighbors = (neighbors + neighbors.T) / 2


def touched(bad):
    b = np.unique(T[bad])
    return np.unique((b[(b >= end) & (b < start)] - end) % n)


X0 = X.copy()


def grow(faces, ids):
    return np.unique(faces[np.isin(faces, ids).any(1)])


def fit(x, tet, active, target):
    t = tet[np.isin(tet, active).any(1)]
    v, ix = np.unique(t, return_inverse=True)
    ix = ix.reshape(-1, 4)
    j = np.searchsorted(v, active)
    local = x[v].copy()
    reference = local[j].copy()
    edges = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    h = np.linalg.norm(local[ix[:, :, None]] - local[ix[:, edges]], axis=3).prod(2).max(1)

    def obj(d):
        local[j] = reference + d.reshape(-1, 3)
        a, b, c = (local[ix[:, 1:]] - local[ix[:, :1]]).transpose(1, 0, 2)
        volume = np.sum(a * np.cross(b, c), axis=1)
        margin = volume / h - 0.018
        k = margin < 0
        err = local[j] - target
        fac = 1e6
        cost = 0.5 * ((err**2).sum() + fac * (margin[k] ** 2).sum())
        u, v, w = np.cross(b[k], c[k]), np.cross(c[k], a[k]), np.cross(a[k], b[k])
        g = np.zeros_like(local)
        np.add.at(
            g,
            ix[k],
            (fac * margin[k] / h[k])[:, None, None] * np.stack((-u - v - w, u, v, w), axis=1),
        )
        return cost, (err + g[j]).ravel()

    result = minimize(
        obj, np.zeros(reference.size), jac=True, method="L-BFGS-B", options={"maxiter": 300}
    )
    obj(result.x)
    x[active] = local[j]
    assert signed(x, t).min() > 0


hot = touched(bad)
for it in range(6):
    if not len(bad):
        break
    local = grow(e, grow(e, hot))
    active = grow(columns, local)
    assert not np.isin(active, plate_tri[: len(oc_faces)]).any()
    indices = end + np.arange(6)[:, None] * n + active
    target = X[indices].copy()
    match = np.searchsorted(active, local)
    for k in range(6):
        a = X[end + k * n : end + (k + 1) * n]
        smoothed = neighbors @ (neighbors @ a)
        target[k, match] = 0.15 * a[local] + 0.85 * (neighbors @ smoothed)[local]
    fit(X, solid, indices.ravel(), target.reshape(-1, 3))
    patch = np.flatnonzero(np.isin(T, indices).any(1))
    # all nearby triangles
    subset = np.unique(
        np.concatenate(cKDTree(X[T].mean(1)).query_ball_point(X[np.unique(T[patch])], 100.0))
    )
    bad = subset[intersecting(X, T[subset])]
    print(it, "bad", len(bad))
    if not len(bad):
        break
    hot = touched(bad)

assert not len(intersecting(X[ids], ind.reshape(-1, 3)))
shift = np.linalg.norm(X - X0, axis=1)
print("Deep edge repair:", (shift > 1.0e-8).sum(), "nodes, maximum shift (km)", shift.max())

# %% Fill the remaining mantle and check every cavity triangle.
added, t, moved, m = ps._gmsh_fill_plain_3d(X[ids], ind.reshape(-1, 3), 80.0)
assert not moved and m == len(ids)
mantle = np.r_[ids, len(X) + np.arange(len(added) - m)][t]
X = np.vstack((X, added[m:]))

assert not len(outside(np.vstack([mantle_shell, exposed(mantle)])))
assert signed(X, mantle).min() > 0

# %% Match each material interface by its three global vertex IDs.
ocean_count = (plate["Subducted"] == 0).sum() // 2
n_faces = plate.n_cells // 2
materials = [
    "OceanicCrust",
    "OceanicMantle",
    "SlabCrust",
    "SlabMantle",
    "OverridingPlate",
    "Mantle",
]
blocks = solid.reshape(6, n_faces, 3, 4)
parts = [
    blocks[:2, :ocean_count],
    blocks[2:, :ocean_count],
    blocks[:2, ocean_count:],
    blocks[2:, ocean_count:],
    upper,
    np.vstack([wedge, mantle]),
]
parts = [np.ascontiguousarray(t.reshape(-1, 4)) for t in parts]


def keys(f):
    a, b, c = np.sort(f, axis=1).T.astype(np.int64)
    return (a * len(X) + b) * len(X) + c


skins = [exposed(t) for t in parts]
face_keys = [keys(f) for f in skins]
pairs = {}
for i, j in combinations(range(6), 2):
    k, a, b = np.intersect1d(face_keys[i], face_keys[j], return_indices=True)
    if len(k):
        pairs[i, j] = skins[i][a]
        print(materials[i], materials[j], len(k))
skin = outside(np.vstack(skins))
D = walls(X)
tags = {}
for j, name in enumerate(["South", "East", "North", "West"]):
    tags[name] = skin[(D[skin, j] < 1.0e-6).all(1)]
r = np.linalg.norm(X, axis=1)
tags["Upper"] = skin[(r[skin] > R - 1e-6).all(1)]
tags["Lower"] = skin[(r[skin] < R - 999.999999).all(1)]
print("skin", len(skin), {k: len(t) for k, t in tags.items()})
assert len(np.unique(np.concatenate([np.unique(t) for t in parts]))) == len(X)
assert D.min() > -1e-5 and r.min() >= R - 1000 - 1e-6 and r.max() <= R + 1e-6
assert sum(map(len, tags.values())) == len(skin)
np.testing.assert_array_equal(np.sort(keys(tags["Upper"])), np.sort(keys(surface.regular_faces)))


def scores(t):
    return np.concatenate(
        [np.sign(signed(X, b)) * _metrics(X[b])[1] for b in np.array_split(t, 1 + len(t) // 80000)]
    )


# %% Smooth low-quality cells with boundaries and interfaces locked.
fixed = np.zeros(len(X), bool)
fixed[np.vstack(skins)] = True
# Optimise free vertices only. Reject moves that create poor neighbours.
for name, t in zip(materials, parts):
    q = scores(t)
    for step in range(3):
        free = np.unique(t[q < 0.01])
        free = free[~fixed[free]]
        if not len(free):
            break
        index = np.full(len(X), len(free))
        index[free] = np.arange(len(free))
        rows = np.flatnonzero((index[t] < len(free)).any(1))
        patch = t[rows]
        local = index[patch]
        original = X[patch]
        scale = np.full(len(free) + 1, np.inf)
        np.minimum.at(scale, local, np.linalg.norm(np.ptp(original, axis=1), axis=1)[:, None])
        scale = scale[:-1, None]
        floor = np.maximum(0.91 * q[rows], 0.0106)
        result = minimize(
            _loss,
            np.zeros(3 * len(free)),
            args=(original, scale, local, floor, 1e-7),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=150, ftol=1e-14),
        )
        before = X[free].copy()
        X[free] += scale * result.x.reshape(-1, 3)
        updated = scores(patch)
        while True:
            reject = updated < np.minimum(0.01, q[rows]) - 1e-10
            if not reject.any():
                break
            reset = np.unique(local[reject])
            reset = reset[reset < len(free)]
            X[free[reset]] = before[reset]
            updated = scores(patch)
        q[rows] = updated
    assert q.min() > 0
    print(name, len(t), q.min(), (q < 0.01).sum())
# %% Check the final tetrahedra independently in VTK convention.
def validate_faces(tets, n_vertices, n_exterior):
    """Every interior face must occur exactly twice with opposite winding."""
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    a, b, c = faces.T
    parity = (a > b) ^ (a > c) ^ (b > c)
    a, b, c = np.sort(faces, axis=1).T
    key = (a * n_vertices + b) * n_vertices + c
    order = key.argsort()
    ordered = key[order]
    pairs = np.flatnonzero(ordered[1:] == ordered[:-1])
    assert np.all(np.diff(pairs) > 1)
    assert len(faces) - 2 * len(pairs) == n_exterior
    assert np.all(parity[order[pairs]] != parity[order[pairs + 1]])
    print(f"{len(pairs):,} shared faces, {n_exterior:,} exterior faces")


cells = np.vstack(parts)
validate_faces(cells, len(X), len(skin))
# %% Keep the full geological surfaces separate from material-pair contacts.
# Each interface inherits the same vertex IDs on both sides of the trench.
ocean = plate_tri[:ocean_count]
moho = end + n + np.arange(n)
lab = start - n + np.arange(n)
upper_faces = up[(depth[up] > 0).any(axis=1)]
horizon = dict(
    OceanicCrustTop=pids[ocean],
    OceanicCrustBottom=moho[ocean],
    OceanicLithosphereBottom=lab[ocean],
    SlabCrustTop=pids[slab],
    SlabCrustBottom=moho[slab],
    SlabLithosphereBottom=lab[slab],
    UpperPlateTop=upper_faces,
    UpperPlateBottom=upper_base[upper_faces],
)
for contact in ("SlabCrustTop", "UpperPlateBottom"):
    assert np.isin(keys(pairs[2, 4]), keys(horizon[contact])).all()


def edge_keys(edges):
    a, b = np.sort(edges, axis=1).T
    return a * len(X) + b


slab_rim = rim(pids[slab])
at_trench = np.isin(edge_keys(slab_rim), edge_keys(rim(pids[ocean])))
edge = slab_rim[~at_trench]
on_wall = (walls(X[edge.ravel()]).reshape(-1, 2, 4) < 1e-6).all(1).any(1)
# Model 1 terminates on a free downdip rim or at the regional side walls.
curves = dict(SundaTrench=slab_rim[at_trench], SlabEdge=edge, SlabTip=edge[~on_wall])
assert len(curves["SundaTrench"]) == line.n_cells
print("Polyline edges", {k: len(v) for k, v in curves.items()})

# %% Reconstruct radial depths without moving the exterior or open slab rim.
# Count the megathrust once. Keep the flat upper-plate base outside the contact.
pinned = np.zeros(len(X), bool)
pinned[skin] = True
for ids_layer in (pids, moho, lab):
    pinned[rim(ids_layer[plate_tri])] = True
faces_to_fit = np.vstack([ids_layer[plate_tri] for ids_layer in (pids, moho, lab)])
original_xyz = X.copy()
X = uw.meshing.reconstruct_horizons(original_xyz, faces_to_fit, cells, fixed=pinned, max_shift=2.0)
motion = np.linalg.norm(X - original_xyz, axis=1)
assert motion[pinned].max() == 0
print("Moved nodes", (motion > 1e-8).sum(), "max displacement (km)", motion.max())


def join_angles(x, faces, seam):
    """Dihedral angles between adjacent incoming and slab triangles."""
    a, b, c = x[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    edges = edge_keys(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2))
    order = edges.argsort()
    rows = np.searchsorted(edges[order], edge_keys(seam))
    assert (edges[order[rows + 1]] == edge_keys(seam)).all()
    cosine = (normals[order[rows] // 3] * normals[order[rows + 1] // 3]).sum(1)
    return np.degrees(np.arccos(cosine.clip(-1, 1)))


for name, layer in zip(("Top", "Moho", "LAB"), (pids, moho, lab)):
    seam = rim(slab)
    seam = seam[np.isin(edge_keys(seam), edge_keys(rim(ocean)))]
    print(
        name,
        "median and p95 trench angles (degrees), before and after",
        [
            np.percentile(join_angles(x, layer[plate_tri], layer[seam]), [50, 95])
            for x in (original_xyz, X)
        ],
    )

# %% Repair the LAB ridge and low-quality cells, preserving every sampled vertex.
# Keep named curves and exterior triangles intact. Subdivide internal labels
# together so the two sides of every geological contact still coincide.
before_xyz, before_cells = X, cells
before_region = np.repeat(np.arange(1, 7, dtype=np.int32), list(map(len, parts)))
before_lab = lab[plate_tri]
lab_join = lab[seam]
bends = join_angles(before_xyz, before_lab, lab_join)
ridges = lab_join[bends > 90]
before_quality = scores(cells)
locked = np.zeros(len(X), bool)
locked[skin] = True
for edges in curves.values():
    locked[edges] = True
X, cells, region, refined = uw.meshing.repair_geological_mesh(
    before_xyz,
    before_cells,
    before_region,
    {**horizon, **pairs},
    fixed=locked,
    max_shift=1.2,
    threshold=0.01,
    creases=ridges,
    horizon=before_lab,
)
np.testing.assert_array_equal(X[: len(before_xyz)], before_xyz)
parts = [cells[region == code] for code in range(1, 7)]
pairs = {key: refined[key] for key in pairs}
horizon = {name: refined[name] for name in horizon}
after_lab = np.vstack([horizon["OceanicLithosphereBottom"], horizon["SlabLithosphereBottom"]])
after_bends = join_angles(X, after_lab, lab_join)
print("Trench angles above 90 degrees", len(ridges), "remaining", (after_bends > 90).sum())
print("Peak bend before and after (degrees)", bends.max(), after_bends.max())
assert after_bends.max() < 90
validate_faces(cells, len(X), len(skin))
for key in ("SlabCrustTop", "UpperPlateBottom"):
    assert np.isin(keys(pairs[2, 4]), keys(horizon[key])).all()
print("Original vertices retained", len(before_xyz), "inserted", len(X) - len(before_xyz))
print("Poor cells before repair", (before_quality < 0.01).sum())

# %% Write the repaired mesh and save the original problem cells for comparison.
volume = pv.UnstructuredGrid({pv.CellType.TETRA: cells}, X)
quality = volume.cell_quality("scaled_jacobian")["scaled_jacobian"]
print("Final", len(cells), quality.min(), (quality < 0.01).sum())
assert quality.min() >= 0.01
volume.cell_data["Material"] = region
volume.cell_data["scaled_jacobian"] = quality
volume.save(output / "conforming.vtu")
before_bad = before_quality < 0.01
poor = pv.UnstructuredGrid(
    {pv.CellType.TETRA: before_cells[before_bad]}, before_xyz
).remove_unused_points()
poor.cell_data["Material"] = before_region[before_bad]
poor.cell_data["scaled_jacobian"] = before_quality[before_bad]
poor.save(output / "before_repair.vtu")
# %% DMPlex uses the opposite tetrahedron orientation and Earth radii.
dm = PETSc.DMPlex().createFromCellList(
    3,
    np.ascontiguousarray(cells[:, [1, 0, 2, 3]], dtype=PETSc.IntType),
    np.ascontiguousarray(X / R),
    interpolate=True,
    comm=PETSc.COMM_WORLD,
)

v0, v1 = dm.getDepthStratum(0)
assert v1 - v0 == len(X) and dm.getHeightStratum(0) == (0, len(cells))


def label(name, value, points):
    if not dm.hasLabel(name):
        dm.createLabel(name)
    index = PETSc.IS().createGeneral(np.asarray(points, dtype=PETSc.IntType), comm=PETSc.COMM_SELF)
    dm.getLabel(name).setStratumIS(value, index)
    index.destroy()


label("Elements", 99999, np.arange(len(cells)))
for value, name in enumerate(materials, 1):
    points = np.flatnonzero(region == value)
    label("Material", value, points)



def entities(f):
    return np.array([dm.getFullJoin(row).item() for row in np.asarray(f + v0, dtype=PETSc.IntType)])


codes = dict(Lower=1, Upper=2, South=3, North=4, West=5, East=6)
exterior_ids = []
for name, faces in tags.items():
    points = entities(faces)
    assert all(dm.getSupportSize(int(p)) == 1 for p in points)
    exterior_ids.append(points)
    label(name, codes[name], points)
    dm.labelComplete(dm.getLabel(name))
    print(name, len(points))
label("All_Boundaries", 1001, np.concatenate(exterior_ids))
interfaces = {
    (0, 1): "OceanicMoho",
    (0, 2): "CrustJoin",
    (1, 3): "LithosphereJoin",
    (1, 5): "OceanicLAB",
    (2, 3): "SlabMoho",
    (2, 4): "Megathrust",
    (2, 5): "SlabCrustMantleContact",
    (3, 5): "SlabMantleContact",
    (4, 5): "UpperPlateBase",
}
assert pairs.keys() == interfaces.keys()
for value, ((i, j), name) in enumerate(interfaces.items(), 11):
    points = entities(pairs[i, j])
    support = np.array([dm.getSupport(int(p)).copy() for p in points])
    assert (np.sort(region[support], axis=1) == [i + 1, j + 1]).all()
    codes[name] = value
    label(name, value, points)
    print(name, len(points))
# %% Add independent object labels. A contact can belong to both horizons.
volumes = {name: np.flatnonzero(region == i) for i, name in enumerate(materials, 1)}
volumes["OceanicLithosphere"] = volumes["OceanicMantle"]
volumes["SlabLithosphere"] = volumes["SlabMantle"]
objects = uw.meshing.label_geological_objects(
    dm,
    polylines=curves,
    surfaces=dict(
        horizon, OceanicPlate=surface.regular_faces[surface["Plate"] == 1], UpperPlate=up
    ),
    volumes=volumes,
)
print("Geological labels", objects)
model = uw.discretisation.Mesh(
    dm,
    degree=1,
    boundaries=Enum("boundaries", codes),
    coordinate_system_type=uw.coordinates.CoordinateSystemType.SPHERICAL,
)

model.write(str(output / "conforming.h5"), petsc_format=True)
# Check persisted label counts, including the combined exterior.
with h5py.File(output / "conforming.h5") as checkpoint:

    def count(name, code=1):
        return len(checkpoint[f"labels/{name}/{code}/indices"])

    for code, name in enumerate(materials, 1):
        assert count("Material", code) == count(name) == len(parts[code - 1])
    assert count("All_Boundaries", 1001) == len(skin)
    assert count("Elements", 99999) == len(cells)
    for name, size in objects.items():
        assert count(name) == size and size > 0
    assert count("SundaTrench") == line.n_cells
    for key, name in interfaces.items():
        assert count(name, codes[name]) == len(pairs[key])
    for code, name in enumerate(["OceanicPlate", "UpperPlate"], 1):
        assert count(name) == (surface["Plate"] == code).sum()
    for name in tags:
        assert count(name, codes[name]) == dm.getLabel(name).getStratumSize(codes[name])
print("Checkpoint labels verified")
# %% Slice the actual tetrahedra across Sumatra, without vertical exaggeration.
centre = line.points[np.argmin(abs(np.degrees(np.arcsin(line.points[:, 2] / R)) + 2))] / R
east = np.cross([0, 0, 1], centre)
east /= np.linalg.norm(east)
axis = (east + np.cross(centre, east)) / np.sqrt(2)
cut = volume.slice(normal=np.cross(centre, axis), origin=(0, 0, 0))
p = cut.points
cut.points = np.column_stack(
    (R * np.arctan2(p @ axis, p @ centre), np.zeros(len(p)), np.linalg.norm(p, axis=1) - R)
)
section = cut.clip_box(bounds=(-420, 880, -1, 1, -740, 1), invert=False)
palette = ["#14b4be", "#22618a", "#ed6449", "#983858", "#edb44d", "#9faebb"]
names = ["Oceanic crust", "Oceanic mantle", "Slab crust", "Slab mantle", "Upper plate", "Mantle"]
plot = pv.Plotter(window_size=(1250, 900))
for i, (name, color) in enumerate(zip(names, palette), 1):
    patch = section.extract_cells(section["Material"] == i)
    if patch.n_cells:
        plot.add_mesh(patch, color=color, lighting=False, label=name)
plot.add_text("Sumatra   /   Conforming regions", font_size=17, color="#253b51")
for z in (0, 90, 300, 660):
    plot.add_point_labels(
        [[-510.0, 0.0, -z]],
        [f"{z} km"],
        show_points=False,
        shape=None,
        font_size=17,
        text_color="#253b51",
        always_visible=True,
    )
plot.add_legend(bcolor="#eff1f3", size=(0.22, 0.2), loc="lower right")
show(plot, "conforming_section", direction=(0, -1, 0), scale=565, legend=False)

# %% Inspect the joined plate and slab in 3D with the overriding plate hidden.
plot = pv.Plotter(window_size=(1100, 880))
for i in (1, 2, 3, 4):
    part = volume.extract_cells(volume["Material"] == i)
    plot.add_mesh(
        part.extract_surface(algorithm="dataset_surface"),
        color=palette[i - 1],
        label=names[i - 1],
        ambient=0.38,
    )
plot.add_mesh(line, color="#283543", line_width=3, label="Sunda trench")
show(plot, "conforming_plate", direction=radial + np.array([0, 0, 3]))


# %% Zoom in on the trench to inspect the shared tetrahedral faces.
detail = cut.clip_box(bounds=(-100, 190, -1, 1, -145, 1), invert=False)
plot = pv.Plotter(window_size=(1250, 900))
for i, color in enumerate(palette, 1):
    patch = detail.extract_cells(detail["Material"] == i)
    if patch.n_cells:
        plot.add_mesh(patch, color=color, lighting=False, show_edges=True, edge_color="#253b51")
plot.add_text("Sunda trench   /   Mesh section", font_size=17, color="#253b51")
show(plot, "conforming_trench", direction=(0, -1, 0), scale=115, legend=False)


# %% Trace the labelled horizons through the Sumatra section.
plot = pv.Plotter(window_size=(1250, 900))
for i, color in enumerate(palette, 1):
    patch = detail.extract_cells(detail["Material"] == i)
    if patch.n_cells:
        plot.add_mesh(patch, color=color, lighting=False, opacity=0.3)


def section_line(x, triangles):
    trace = pv.PolyData.from_regular_faces(x, triangles).slice(
        normal=np.cross(centre, axis), origin=(0, 0, 0)
    )
    p = trace.points
    trace.points = np.column_stack(
        (R * np.arctan2(p @ axis, p @ centre), -np.ones(len(p)), np.linalg.norm(p, axis=1) - R)
    )
    return trace.clip_box(bounds=(-100, 190, -2, 0, -145, 1), invert=False)


for layer, color, name in zip(
    (pids, moho, lab), ("#126878", "#7a2865", "#18395a"), ("Top", "Moho", "LAB")
):
    triangles = layer[plate_tri]
    plot.add_mesh(
        section_line(original_xyz, triangles),
        color="#9b9b9b",
        line_width=6,
        label="Before" if name == "Top" else None,
    )
    if name == "LAB":
        triangles = after_lab
    plot.add_mesh(section_line(X, triangles), color=color, line_width=3, label=name)
plot.add_mesh(section_line(X, pairs[2, 4]), color="#cb4322", line_width=5, label="Megathrust")
plot.add_text("Sumatra   /   Reconstructed horizons", font_size=16, color="#253b51")
show(plot, "geological_section", direction=(0, -1, 0), scale=132)

# %% View geological objects independently of the volume material IDs.
plot = pv.Plotter(window_size=(1200, 960))
for name, faces, color in [
    ("Oceanic Moho", horizon["OceanicCrustBottom"], "#257595"),
    ("Slab Moho", horizon["SlabCrustBottom"], "#ab4b64"),
    ("Upper plate base", horizon["UpperPlateBottom"], "#e6b467"),
    ("Megathrust", pairs[2, 4], "#d04120"),
]:
    if name == "Upper plate base":
        faces = faces[~np.isin(keys(faces), keys(pairs[2, 4]))]
    plot.add_mesh(
        pv.PolyData.from_regular_faces(X, faces).clean(), color=color, label=name, ambient=0.4
    )
for name, color in [("SundaTrench", "#172c43"), ("SlabTip", "#562453")]:
    edges = curves[name]
    path = pv.PolyData(X, lines=np.column_stack((np.full(len(edges), 2), edges))).clean()
    plot.add_mesh(path, color=color, line_width=4, label=name)
show(plot, "geological_objects", direction=radial + np.array([0, 0, 3]))


# %% Isolate the effect of thickness blending before untangling or smoothing.
# Shared incoming columns and the cross-section plane are identical in both runs.
raw_lab = horizons[2].copy()
raw_lab[slab_ids] = unblended_base
fixed_lab = raw_lab.copy()
fixed_lab[slab_ids] = fixed_base
fitted_lab = raw_lab.copy()
fitted_lab[slab_ids] = blended_base
for title, coords in (("Sampled", raw_lab), ("Fixed", fixed_lab), ("Adaptive", fitted_lab)):
    angles = join_angles(coords, plate_tri, seam)
    print(title, "LAB trench angles (median, p95 in degrees)", np.percentile(angles, [50, 95]))

plot = pv.Plotter(window_size=(1200, 770))
window = (-34, 66, -3, 1, -142, -74)
for z in (85, 105, 125):
    plot.add_mesh(pv.Line((-34, 0, -z), (66, 0, -z)), color="#cbd5e1", line_width=1)
    plot.add_point_labels(
        [[-40.0, 0.0, -z]],
        [f"{z} km"],
        shape=None,
        show_points=False,
        text_color="#34465b",
        always_visible=True,
        font_size=17,
    )
for x, label in [(-24, "Incoming plate"), (38, "Slab")]:
    plot.add_point_labels(
        [[float(x), 0.0, -77.0]],
        [label],
        shape=None,
        show_points=False,
        text_color="#34465b",
        always_visible=True,
        font_size=19,
    )
plot.add_mesh(pv.Line((0, 0, -82), (0, 0, -129)), color="#8d9aaa", line_width=2)
plot.add_point_labels(
    [[0.0, 0.0, -77.0]],
    ["Trench"],
    shape=None,
    show_points=False,
    text_color="#34465b",
    always_visible=True,
    font_size=17,
)
for coords, color, label, size in [
    (raw_lab, "#929baa", "Sampled", 10),
    (fixed_lab, "#d05a36", "Fixed 18 km", 7),
    (fitted_lab, "#006e80", "Adaptive", 4),
]:
    profile = section_line(coords, plate_tri).clip_box(bounds=window, invert=False)
    profile.points[:, 1] -= {"Sampled": 0, "Fixed 18 km": 0.1, "Adaptive": 0.2}[label]
    plot.add_mesh(profile, color=color, lighting=False, line_width=size, label=label)
plot.add_text("Sumatra   /   Lithosphere base across the trench", font_size=16, color="#253b51")
show(plot, "thickness_blend", direction=(0, -1, 0), scale=42)


# %% Compare the same trench edges through each stage of reconstruction.
stages = [(fixed_lab, "Fixed 18 km"), (fitted_lab, "Adaptive"), (X, "Repaired mesh")]
plot = pv.Plotter(shape=(1, 3), window_size=(1800, 730))
for col, (x, title) in enumerate(stages):
    plot.subplot(0, col)
    plot.set_background("#f6f8fa")
    edges, faces = (lab_join, after_lab) if col == 2 else (seam, plate_tri)
    angle = join_angles(x, faces, edges)
    path = pv.PolyData(x, lines=np.column_stack((np.full(len(edges), 2), edges))).clean()
    path.cell_data["Bend (degrees)"] = angle
    plot.add_mesh(
        pv.PolyData.from_regular_faces(x, faces).clean(), color="#dfe6e9", lighting=False
    )
    plot.add_mesh(
        path.tube(radius=32),
        scalars="Bend (degrees)",
        cmap="plasma",
        clim=(0, 30),
        lighting=False,
        show_scalar_bar=col == 1,
        scalar_bar_args=dict(
            title="Bend (degrees, capped at 30)", color="#253b51", fmt="%.0f", position_y=0.02
        ),
    )
    # Flag the sharpest fold beyond a right angle in each view.
    if np.any(angle > 90):
        peak = x[edges[angle.argmax()]].mean(axis=0)
        plot.add_point_labels(
            [peak],
            [f"Peak {angle.max():.1f}°"],
            point_color="#9b2048",
            point_size=12,
            text_color="#7d1839",
            shape_color="#fff5f5",
            shape_opacity=0.92,
            font_size=18,
            always_visible=True,
        )
    plot.add_text(f"{title}    /    Median {np.median(angle):.1f}°", font_size=13, color="#253b51")
    plot.view_vector(radial, viewup=(0, 0, 1))
    plot.enable_parallel_projection()
    plot.reset_camera()
    plot.camera.zoom(1.23)
plot.link_views()
show(plot, "trench_bends", legend=False)


# %% Cut perpendicular to the original ridge at its midpoint, at true scale.
ridge = lab_join[bends.argmax()]
origin = before_xyz[ridge].mean(0)
normal = X[ridge[1]] - X[ridge[0]]
normal /= np.linalg.norm(normal)
across = np.cross(normal, origin)
across /= np.linalg.norm(across)
vertical = np.cross(across, normal)
plot = pv.Plotter(window_size=(1200, 820))
for shift, faces, color, title in [
    (0.0, before_lab, "#d55a39", f"Before   {bends.max():.1f}°"),
    (-0.02, after_lab, "#006e80", f"After   {after_bends[bends.argmax()]:.1f}°"),
]:
    local = faces[np.isin(faces, ridge).any(axis=1)]
    trace = pv.PolyData.from_regular_faces(X, local).clean().slice(normal=normal, origin=origin)
    offset = trace.points - origin
    trace.points = np.column_stack(
        (offset @ across, np.full(len(offset), shift), offset @ vertical)
    )
    close = trace.clip_box(bounds=(-1.5, 1.5, -1, 1, -2.1, 0.1), invert=False)
    plot.add_mesh(close, color=color, line_width=6, label=title, lighting=False)
for z in (0.0, -0.5, -1.0, -1.5, -2.0):
    plot.add_point_labels(
        [[-1.55, 0.0, z]],
        [f"{abs(z):g} km"],
        shape=None,
        show_points=False,
        always_visible=True,
        text_color="#253b51",
        font_size=17,
    )
    plot.add_mesh(pv.Line((-1.3, 0.1, z), (1.3, 0.1, z)), color="#cad3dd", line_width=1)
plot.add_text("Northern LAB   /   Depth below the ridge", font_size=16, color="#253b51")
show(plot, "northern_fold", direction=(0, -1, 0), scale=1.65)


# %% Compare all original low-quality cells with the refined mesh in their neighbourhoods.
plot = pv.Plotter(shape=(1, 2), window_size=(1500, 880))
for col, (points, elements, scores_here, title) in enumerate(
    [(before_xyz, before_cells, before_quality, "Before"), (X, cells, quality, "After")]
):
    plot.subplot(0, col)
    plot.set_background("#f6f8fa")
    bed = before_lab if col == 0 else after_lab
    plot.add_mesh(
        pv.PolyData.from_regular_faces(points, bed).clean(),
        color="#96b3c3",
        opacity=0.32,
        lighting=False,
    )
    plot.add_mesh(line, color="#264257", line_width=3)
    local = np.isin(elements, before_cells[before_bad]).any(axis=1)
    patch = pv.UnstructuredGrid({pv.CellType.TETRA: elements[local]}, points).remove_unused_points()
    plot.add_mesh(patch.extract_surface(algorithm="dataset_surface"), color="#b8c9d5", opacity=0.45)
    poor_ids = scores_here < 0.01
    if poor_ids.any():
        centres = points[elements[poor_ids]].mean(axis=1)
        plot.add_points(centres, color="#b81735", point_size=12, render_points_as_spheres=True)
    plot.add_text(f"{title}   /   {poor_ids.sum()} below 0.01", font_size=15, color="#253b51")
    plot.view_vector(radial, viewup=(0, 0, 1))
    plot.enable_parallel_projection()
    plot.reset_camera()
plot.link_views()
show(plot, "quality_repair", legend=False)

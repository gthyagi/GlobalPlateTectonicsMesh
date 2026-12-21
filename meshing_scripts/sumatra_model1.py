# %% [markdown]
# # Sumatra Model 1 — plate footprints and volumes
#
# Run the cells in order with the UW3 amr-dev kernel, on one process.
# The incoming plate and slab share nodes across their crust and mantle layers.
# These are geometry for later embedding in the regional tetrahedral mesh.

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


def shifted_columns(scale):
    levels = [slab_top]
    for j in range(2):
        shift = offset[:, j, :2] * scale[:, None]
        wall_shift = shift @ np.linalg.inv(wall_frame)
        taper = np.clip(np.minimum(uv, 1 - uv) * np.linalg.norm(wall_frame, axis=1) / 1.65, 0, 1)
        # Where the deep tip ends inside the box, retain the inward dip.
        inward = wall_shift * (uv - 0.5) < 0
        taper = np.maximum(taper, inward * np.clip((roof[:, None] - 350) / 200, 0, 1))
        shift = (wall_shift * taper) @ wall_frame
        vertical = np.sqrt(np.maximum(thickness[:, j] ** 2 - (shift**2).sum(1) * 110**2, 0))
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


levels = shifted_columns(blend)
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

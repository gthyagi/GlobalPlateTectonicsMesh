# %% [markdown]
# # Sumatra Model 1 — plate footprints
#
# Run the cells in order with the UW3 amr-dev kernel, on one process.
# The two footprints partition the outer shell. The dipping slab and plate
# thicknesses are separate steps in the reconstruction.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyvista as pv
import underworld3 as uw
from matplotlib.path import Path as Polygon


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


def show(plot, name, tilt=0):
    """Fit each view to the notebook and save a standalone interactive copy."""
    plot.set_background("#f6f8fa")
    plot.view_vector(radial + tilt * np.array([-0.4, 0, -1]), viewup=(0, 0, 1))
    plot.enable_parallel_projection()
    plot.reset_camera()
    plot.camera.zoom(1.23)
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


# %% Generate the spherical domain, refining the outer shell along the trench.
# The input corners already include the rotation of the original model.
with TemporaryDirectory() as work:
    mesh = uw.meshing.RegionalSphericalBox(
        SWcorner=sw, SEcorner=se, NEcorner=ne, NWcorner=nw,
        radiusOuter=1, radiusInner=1 - 1000 / R, simplex=True,
        cellSize=85 / R, refinement_points=xyz(trench), refinement_sizes=8 / R,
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

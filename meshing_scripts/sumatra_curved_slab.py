# %% [markdown]
# # A curved slab with a free lower edge
# From the repository root run ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_curved_slab.py
# The synthetic slab is an open cylindrical patch inside a single spherical volume.

# %% Imports
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import gmsh
import numpy as np
import pyvista as pv

try:
    import sumatra_dipping_surface as planar
except ModuleNotFoundError as exc:
    if exc.name != "sumatra_dipping_surface":
        raise
    from meshing_scripts import sumatra_dipping_surface as planar

shell = planar.shell
output = shell.OUT.parent / "curved_slab"
R = shell.R
geo = gmsh.model.geo
mesh = gmsh.model.mesh

# %% A 400 km circular arc steepens eastward from 5 to 65 degrees.
# The midpoint is 230 km below the equator at 99 E. Distances are in km.
up, north, east, centre = planar.up, planar.north, planar.east, planar.centre
start, end = np.radians([5.0, 65.0])
radius = 400 / (end - start)


def radial(angle):
    return np.cos(angle) * up + np.sin(angle) * east


axis = centre - radius * radial((start + end) / 2)


def build_surface():
    arcs = []
    for offset in (-120, 120):
        base = axis + offset * north
        centre_tag = geo.addPoint(*(base / R))
        a, b = [geo.addPoint(*((base + radius * radial(angle)) / R)) for angle in [start, end]]
        arcs.append((a, b, geo.addCircleArc(a, centre_tag, b)))
    (a, b, first), (d, c, last) = arcs
    tip = geo.addLine(b, c)
    loop = geo.addCurveLoop([first, tip, -last, geo.addLine(d, a)])
    face = geo.addSurfaceFilling([loop])
    geo.synchronize()
    mesh.embed(2, [face], 3, 1)
    gmsh.model.addPhysicalGroup(2, [face], 7, name="DippingSurface")
    gmsh.model.addPhysicalGroup(1, [tip], 8, name="SlabTip")
    return face, tip


# The tip target leaves a small margin below 2.5 km. The smallest requested size wins.
def refine(face, tip, rate, growth, surface_band=(10, 10)):
    field = mesh.field
    fields = [shell.radial_field(rate)]
    # Keep the outer extent of the original size ramp when widening the fine band.
    for name, tag, size, width, reference, sampling in [
        ("SurfacesList", face, *surface_band, 10, 60),
        ("CurvesList", tip, 2.45, 2.45, 2.45, 200),
    ]:
        dist = field.add("Distance")
        field.setNumbers(dist, name, [tag])
        field.setNumber(dist, "Sampling", sampling)
        local = field.add("Threshold")
        for key, value in dict(
            InField=dist,
            SizeMin=size / R,
            SizeMax=120 / R,
            DistMin=width / R,
            DistMax=(reference + (120 - reference) / growth) / R,
        ).items():
            field.setNumber(local, key, value)
        fields.append(local)
    combo = field.add("Min")
    field.setNumbers(combo, "FieldsList", fields)
    field.setAsBackgroundMesh(combo)


# %% Gmsh skips Netgen for embedded entities. Use the native tetrahedral optimiser.
def generate(
    path, *, geometry=build_surface, rate=0.18, growth=0.2, threshold=0.6, surface_band=(10, 10)
):
    try:
        shell.start_shell()
        shell.close_shell()
        face, tip = geometry()
        refine(face, tip, rate=rate, growth=growth, surface_band=surface_band)
        shell.generate(1)
        x, c, _ = shell.arrays()
        before = planar.measure(pv.UnstructuredGrid({10: c}, x))
        gmsh.option.setNumber("Mesh.OptimizeThreshold", threshold)
        mesh.optimize("")
        x, c, f = shell.arrays()
        after = planar.measure(pv.UnstructuredGrid({10: c}, x))
        surface = planar.measure(pv.PolyData.from_regular_faces(x, f))
        if after["failed"] or surface["failed"]:
            raise ValueError(f"Scaled Jacobian gate failed: {after}, {surface}")
        log = "\n".join(gmsh.logger.get())
        assert "3D refinement terminated" in log and "Error:" not in log
        assert gmsh.model.getEntities(3) == [(3, 1)] and (2, face) in mesh.getEmbedded(3, 1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(path))
        return dict(
            gmsh=gmsh.__version__,
            radial_grading=rate,
            local_grading=growth,
            surface_size_km=surface_band[0],
            surface_band_km=surface_band[1],
            optimize_threshold=threshold,
            generated=before,
            optimized=after,
            patch_faces=len(mesh.getElementsByType(2, face)[0]),
            tip_edges=len(mesh.getElementsByType(1, tip)[0]),
        )
    finally:
        log = "\n".join(gmsh.logger.get())
        path.with_suffix(".log").write_text(log)
        gmsh.logger.stop()
        gmsh.finalize()


# %% Check the analytical cylinder and bound the error of the flat triangle interiors.
def check_curve(sheet, report):
    offsets = R * sheet.points - axis
    u, v = offsets @ up, offsets @ east
    angle = np.arctan2(v, u)
    error = float(np.abs(np.hypot(u, v) - radius).max())
    assert error < 1.0e-6
    np.testing.assert_allclose([angle.min(), angle.max()], [start, end], atol=1e-9, rtol=0)
    assert np.max(np.abs(offsets @ north)) <= 120 + 1.0e-6
    # The longest angular span bounds how far any triangle cuts inside the cylinder.
    span = np.ptp(angle[sheet.regular_faces], axis=1).max()
    deviation = float(error + radius * (1 - np.cos(span / 2)))
    assert deviation < 1.0
    area = sheet.area * R**2
    assert abs(area / (400 * 240) - 1) < 0.001
    report.update(area_km2=area, max_vertex_error_km=error, facet_error_bound_km=deviation)
    if sheet.cell_normals[0] @ up < 0:
        sheet = sheet.flip_faces()
    assert np.all(sheet.cell_normals @ up > 0)
    sheet.point_data["DipDegrees"] = np.degrees(angle)
    return sheet


# %% Read the labelled tip edges from PETSc and match them to the open rim.
def straight_tip(y):
    return axis + radius * radial(end) + y[:, None] * north


def free_tip(dm, sheet, nodes, report, tip_curve=straight_tip, north_limits=(-120, 120)):
    tag = dm.getStratumIS("SlabTip", 8)
    ids = tag.getIndices().copy()
    lo, hi = dm.getDepthStratum(1)
    edges = ids[(ids >= lo) & (ids < hi)]
    assert len(edges) == report["tip_edges"]
    first, _ = dm.getDepthStratum(0)
    pairs = np.array([dm.getCone(i).copy() for i in edges]) - first
    tip_ids = np.unique(pairs)
    assert len(tip_ids) == len(edges) + 1
    # Each tip edge belongs to one interface triangle and no external wall.
    triangles = nodes[sheet.regular_faces]
    all_edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique, count = np.unique(np.sort(all_edges, axis=1), axis=0, return_counts=True)
    assert count.max() == 2
    boundary = {tuple(row) for row in unique[count == 1]}
    assert all(tuple(row) in boundary for row in np.sort(pairs, axis=1))
    for wall in shell.Walls:
        index = dm.getStratumIS(wall.name, wall.value)
        assert not np.intersect1d(index.getIndices(), nodes + first).size
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    ordered = tip_ids[np.argsort(xyz[tip_ids] @ north)]
    chain = np.column_stack((ordered[:-1], ordered[1:]))
    assert {tuple(e) for e in np.sort(chain, axis=1)} == {tuple(e) for e in np.sort(pairs, axis=1)}
    points = xyz[ordered]
    y = R * points @ north
    np.testing.assert_allclose(y[[0, -1]], north_limits, rtol=0, atol=1.0e-6)
    tip_error = np.linalg.norm(R * points - tip_curve(y), axis=1).max()
    assert tip_error < 1.0e-6
    report["tip_vertex_error_km"] = float(tip_error)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1) * R
    assert lengths.max() <= 2.5
    report["labels"]["SlabTip"] = len(edges)
    report.update(max_tip_edge_km=float(lengths.max()), tip_length_km=float(lengths.sum()))
    return pv.lines_from_points(points)


# %% Only publish meshes that also pass after UW3 import.
def run(
    *,
    folder=output,
    shape_check=check_curve,
    tip_curve=straight_tip,
    north_limits=(-120, 120),
    tip_check=None,
    **settings,
):
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "mesh.msh"
        report = generate(path, **settings)
        model, grid, sheet, nodes = planar.read_interface(path, report)
        assert grid.n_cells == report["optimized"]["count"]
        np.testing.assert_allclose(
            report["volume"]["minimum"], report["optimized"]["minimum"], atol=1e-10
        )
        sheet = shape_check(sheet, report)
        tip = free_tip(model.dm, sheet, nodes, report, tip_curve, north_limits)
        depth = R * (1 - np.linalg.norm(tip.points, axis=1))
        tip.point_data["DepthKm"] = depth
        report["tip_depth_range_km"] = [float(depth.min()), float(depth.max())]
        if tip_check is not None:
            tip_check(tip, report)
        grid.save(folder / "volume.vtu")
        sheet.save(folder / "interface.vtp")
        tip.save(folder / "tip.vtp")
        for file in (path, path.with_suffix(".log")):
            copyfile(file, folder / file.name)
        (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report)
    return grid, sheet, tip


if __name__ == "__main__":
    volume, surface, tip = run()

# %% The blue edge is the imported free tip. The section uses true proportions.
if __name__ == "__main__":
    planar.show_mesh(volume, surface, output, tip=tip)

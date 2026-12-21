# %% [markdown]
# # An east-dipping surface in the Sumatra spherical shell
# Build the same finite plane as a shared CAD face and as an open embedded patch.
# From the repo root run PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 -u meshing_scripts/sumatra_dipping_surface.py
# Coordinates use Earth radii. The patch and sizing distances below use km.

# %% Imports
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import json
import gmsh
import numpy as np
import pyvista as pv
import underworld3 as uw

try:
    import benchmark_sumatra_tets as shell
except ModuleNotFoundError:
    from meshing_scripts import benchmark_sumatra_tets as shell

if gmsh.__version__ != "5.0.0" or uw.mpi.size != 1 or not __debug__:
    raise RuntimeError("Run with Gmsh 5.0.0 and one MPI rank, with assertions enabled.")
output = shell.OUT.parent / "dipping_surface"
R = shell.R
m = gmsh.model
geo = m.geo
mesh = m.mesh
labels = Enum("Boundaries", {**{w.name: w.value for w in shell.Walls}, "DippingSurface": 7})

# %% Plane at 99° E on the equator. Dip is relative to the local tangent plane.
lon, dip = np.radians([99.0, 30.0])
up = np.array([np.cos(lon), np.sin(lon), 0.0])
north = np.array([0.0, 0.0, 1.0])
east = np.cross(north, up)
down = east * np.cos(dip) - up * np.sin(dip)
centre = (R - 230) * up
corners = (
    np.array(
        [
            centre + u * down + v * north
            for u, v in [(-200, -120), (200, -120), (200, 120), (-200, 120)]
        ]
    )
    / R
)
normal = np.cross(down, north)


def patch():
    ids = [geo.addPoint(*p) for p in corners]
    edges = [geo.addLine(i, j) for i, j in zip(ids, ids[1:] + ids[:1])]
    loop = geo.addCurveLoop(edges)
    return loop, geo.addPlaneSurface([loop])


# %% Netgen skips volumes containing embedded entities. Extend the plane to the
# four side walls for meshing only. Both volumes have one material label.
def shared(directions):
    # Intersect each radial side edge with the plane through its centre.
    mid = directions * ((centre @ normal) / (directions @ normal))[:, None] / R
    base = [geo.addPoint(*v) for v in mid]
    pairs = [(1, 0), (0, 3), (3, 2), (2, 1)]
    rim = [geo.addLine(base[i], base[j]) for i, j in pairs]
    outer = geo.addCurveLoop(rim)
    inner, plane = patch()
    frame = geo.addPlaneSurface([outer, inner])
    sides = [[], [], [], []]
    for layer in range(2):
        lines = [geo.addLine(i + 2 + layer * 4, base[i]) for i in range(4)]
        for k, (a, b) in enumerate(pairs):
            loop = geo.addCurveLoop([4 * layer + k + 1, lines[b], -rim[k], -lines[a]])
            sides[k].append(geo.addSurfaceFilling([loop]))
        boundary = geo.addSurfaceLoop([layer + 1, plane, frame] + [s[layer] for s in sides])
        geo.addVolume([boundary], tag=layer + 1)
    geo.synchronize()
    groups = [[2], [1], sides[2], sides[0], sides[3], sides[1], [plane]]
    for wall, faces in zip(labels, groups, strict=True):
        m.addPhysicalGroup(2, faces, wall.value, name=wall.name)
    m.addPhysicalGroup(3, [1, 2], 99999, name="Elements")
    return plane


def embedded():
    shell.close_shell()
    _, face = patch()
    geo.synchronize()
    mesh.embed(2, [face], 3, 1)
    m.addPhysicalGroup(2, [face], 7, name="DippingSurface")
    return face


# %% Combine the radial size field with a 10 km target around the patch.
def refinement(radial, face):
    size = 10
    field = mesh.field
    distance = field.add("Distance")
    field.setNumbers(distance, "SurfacesList", [face])
    field.setNumber(distance, "Sampling", 60)
    local = field.add("Threshold")
    for k, v in dict(
        InField=distance,
        SizeMin=size / R,
        SizeMax=120 / R,
        DistMin=size / R,
        DistMax=(size + (120 - size) / 0.2) / R,
    ).items():
        field.setNumber(local, k, v)
    combo = field.add("Min")
    field.setNumbers(combo, "FieldsList", [radial, local])
    field.setAsBackgroundMesh(combo)


def measure(dataset):
    q = shell.quality(dataset)
    return dict(count=len(q), minimum=float(q.min()), failed=int((q <= 0.2).sum()))


def generate(mode, path):
    stages = {}
    try:
        directions = shell.start_shell()
        face = shared(directions) if mode == "shared" else embedded()
        # A gentler radial transition lets the open patch pass without Netgen.
        rate = 0.2 if mode == "shared" else 0.18
        refinement(shell.radial_field(rate), face)
        shell.generate(1)
        gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.5)
        for step in ("generated", "default", "Netgen"):
            if step != "generated":
                mesh.optimize("" if step == "default" else step)
            x, c, f = shell.arrays()
            stages[step] = measure(pv.UnstructuredGrid({10: c}, x))
        log = "\n".join(gmsh.logger.get())
        skipped = "Skipping Netgen" in log
        assert "3D refinement terminated" in log and "Error:" not in log
        assert skipped == (mode == "embedded")
        if not skipped:
            netgen = log.split("Optimizing mesh (Netgen)...")[-1]
            assert all(f"Optimizing volume {k}" in netgen for k in (1, 2))
        assert not stages["Netgen"]["failed"]
        tris = measure(pv.PolyData.from_regular_faces(x, f))
        assert not tris["failed"]
        count = len(mesh.getElementsByType(2, face)[0])
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(path))
        print(mode, stages, flush=True)
        return dict(
            mode=mode,
            gmsh=gmsh.__version__,
            radial_grading=rate,
            stages=stages,
            netgen_skipped=skipped,
            gmsh_triangles=tris,
            patch_faces=count,
        )
    finally:
        path.with_suffix(".log").write_text("\n".join(gmsh.logger.get()))
        gmsh.logger.stop()
        gmsh.finalize()


# %% Check the exported mesh from UW3, including the actual support of each labelled face.
def read_interface(path, report):
    model = uw.discretisation.Mesh(
        str(path),
        simplex=True,
        degree=1,
        qdegree=2,
        boundaries=labels,
        coordinate_system_type=uw.coordinates.CoordinateSystemType.SPHERICAL,
        markVertices=True,
        useRegions=True,
        useMultipleTags=True,
    )
    dm = model.dm
    model.vtk(str(path.with_suffix(".vtu")))
    grid = pv.read(path.with_suffix(".vtu"))
    assert np.all(grid.celltypes == 10)
    skin = grid.extract_surface(algorithm="dataset_surface")
    assert skin.n_open_edges == 0

    def stratum(key, value, start, end):
        index = dm.getStratumIS(key, value)
        ids = index.getIndices().copy()
        return ids[(ids >= start) & (ids < end)]

    lo, hi = dm.getHeightStratum(0)
    np.testing.assert_array_equal(np.sort(stratum("Elements", 99999, lo, hi)), np.arange(lo, hi))
    counts = {}
    exterior = []
    for label in labels:
        ids = stratum(label.name, label.value, *dm.getHeightStratum(1))
        counts[label.name] = len(ids)
        assert len(ids) > 0
        if label.name == "DippingSurface":
            interface = ids
        else:
            assert all(dm.getSupportSize(i) == 1 for i in ids)
            exterior.extend(ids)
    assert len(set(exterior)) == len(exterior) == skin.n_cells
    assert len(interface) == report["patch_faces"]
    assert len(interface) == len(set(interface))
    assert all(dm.getSupportSize(i) == 2 for i in interface)
    v0, v1 = dm.getDepthStratum(0)
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3).copy()
    assert len(xyz) == v1 - v0 == grid.n_points

    def vertices(i):
        ids = dm.getTransitiveClosure(i)[0]
        return ids[(ids >= v0) & (ids < v1)] - v0

    faces = np.array([vertices(i) for i in interface])
    assert faces.shape == (len(interface), 3)
    # The adjacent tetrahedra must straddle each actual triangular face.
    pair = np.array([dm.getSupport(i).copy() for i in interface])
    centres = np.array([xyz[vertices(i)].mean(axis=0) for i in pair.ravel()])
    a, b, c = xyz[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    side = np.einsum("ijk,ik->ij", centres.reshape(-1, 2, 3) - a[:, None, :], normals)
    assert np.all(side.prod(axis=1) < 0)
    nodes, local = np.unique(faces, return_inverse=True)
    sheet = pv.PolyData.from_regular_faces(xyz[nodes], local.reshape(-1, 3))
    for name, obj in [("volume", grid), ("exterior", skin), ("interface", sheet)]:
        report[name] = measure(obj)
        assert report[name]["failed"] == 0
        obj.cell_data["scaled_jacobian"] = shell.quality(obj)
    report.update(labels=counts, faces_with_two_cells=len(interface))
    return model, grid, sheet, nodes


def verify(path, report):
    model, grid, sheet, _ = read_interface(path, report)
    offsets = sheet.points * R - centre
    error = float(np.abs(offsets @ normal).max())
    area = sheet.area * R**2
    assert error < 1.0e-6 and np.isclose(area, 400 * 240, rtol=1.0e-9)
    assert (
        np.abs(offsets @ down).max() <= 200 + 1e-6 and np.abs(offsets @ north).max() <= 120 + 1e-6
    )
    np.testing.assert_allclose(
        report["volume"]["minimum"], report["stages"]["Netgen"]["minimum"], atol=1e-10
    )
    assert report["volume"]["count"] == report["stages"]["Netgen"]["count"]
    # Orient the standalone VTP towards the local surface for consistent display.
    if sheet.cell_normals[0] @ normal < 0:
        sheet = sheet.flip_faces()
    assert np.all(sheet.cell_normals @ normal > 0.99999)
    sheet.save(path.with_name("interface.vtp"))
    grid.save(path.with_name("volume.vtu"))
    report.update(area_km2=area, max_plane_error_km=error)
    path.with_name("quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    return grid, sheet


def run(mode):
    folder = output / mode
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "mesh.msh"
        report = generate(mode, path)
        grid, sheet = verify(path, report)
        for name in ("mesh.msh", "mesh.log", "interface.vtp", "volume.vtu", "quality.json"):
            copyfile(path.parent / name, folder / name)
    return grid, sheet


# %% Compare the same geometry with and without the auxiliary frame.
if __name__ == "__main__":
    volume, surface = run("shared")
    open_volume, open_surface = run("embedded")


# %% View the upper 500 km without vertical exaggeration. The saved volume extends to 2,891 km.
def show_mesh(grid, sheet, folder, tip=None):
    plot = pv.Plotter(shape=(1, 2), window_size=(2048, 1060), border=False)
    ink = "#14324c"
    orange = "#ed601b"
    title = "Dipping surface" if tip is None else "Curved slab"
    angle = "30° east dip" if tip is None else "5° to 65° east dip"
    caption = "Upper 500 km    /    Orange marks the labelled interface"
    if tip is not None:
        caption = "Upper 500 km    /    Orange interface    /    Blue free tip"
    origin = centre / R
    cut = (R - 500) * up / R
    for i in range(2):
        plot.subplot(0, i)
        plot.set_background("#f7f9fc")
        plot.add_text(
            [f"Sumatra   /   {title}", "Equatorial section   /   West to east"][i],
            position=(48, 963),
            font_size=20,
            color=ink,
        )
        plot.add_text(
            [
                f"{sheet.n_cells:,} shared triangles    |    400 x 240 km    |    {angle}",
                f"{grid.n_cells:,} tetrahedra    |    Minimum scaled Jacobian {grid['scaled_jacobian'].min():.4f}",
            ][i],
            position=(48, 910),
            font_size=13,
            color="#456581",
        )
        if i == 0:
            # Retain the far and west walls as context for the finite patch.
            skin = grid.extract_surface(algorithm="dataset_surface")
            centres = skin.cell_centers().points * R
            walls = skin.extract_cells((centres @ north > 180) | (centres @ east < -295)).clip(
                normal=up, origin=cut, invert=False
            )
            plot.add_mesh(
                walls, color="#d5e3eb", show_edges=True, edge_color="#91aebf", lighting=False
            )
            plot.add_mesh(
                sheet, color="#ff9655", show_edges=True, edge_color="#92370d", lighting=False
            )
            plot.add_mesh(
                sheet.extract_feature_edges(
                    boundary_edges=True,
                    feature_edges=False,
                    manifold_edges=False,
                    non_manifold_edges=False,
                ),
                color="#a6330f",
                line_width=4,
            )
            if tip is not None:
                plot.add_mesh(tip, color="#004cce", line_width=9, lighting=False)
            plot.add_text(
                caption,
                position=(48, 62),
                font_size=12,
                color=ink,
            )
            view = 0.52 * east - north + 0.64 * up
            scale = 535
        else:
            section = grid.slice(normal=north, origin=origin).clip(
                normal=up, origin=cut, invert=False
            )
            plot.add_mesh(
                section,
                scalars="scaled_jacobian",
                preference="cell",
                clim=(0.2, 1),
                cmap="viridis",
                lighting=False,
                show_edges=True,
                edge_color="#233446",
                line_width=0.45,
                scalar_bar_args=dict(
                    title="",
                    height=0.057,
                    width=0.66,
                    position_x=0.17,
                    position_y=0.04,
                    color=ink,
                    fmt="%.1f",
                    label_font_size=19,
                ),
            )
            plot.add_mesh(
                sheet.slice(normal=north, origin=origin), color=orange, line_width=7, lighting=False
            )
            if tip is not None:
                plot.add_mesh(
                    tip.slice(normal=north, origin=origin),
                    color="#004cce",
                    point_size=18,
                    render_points_as_spheres=True,
                    lighting=False,
                )
            plot.add_text(
                "Tetrahedron scaled Jacobian", position=(318, 120), font_size=13, color=ink
            )
            view = -north
            scale = 415
        target = origin + (30 if i == 0 else 0) * up / R
        plot.camera_position = [target + view, target, up]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = scale / R
        plot.reset_camera_clipping_range()
    plot.show(screenshot=folder / "view.png", auto_close=False)
    plot.trame.export_html(folder / "view.html")
    plot.close()


if __name__ == "__main__":
    show_mesh(volume, surface, output / "shared")
    show_mesh(open_volume, open_surface, output / "embedded")

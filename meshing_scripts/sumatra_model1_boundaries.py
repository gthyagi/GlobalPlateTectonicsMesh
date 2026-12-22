# %% [markdown]
# # Plate boundaries on the GEBCO surface of Sumatra Model 1
# Run with GDAL ogr2ogr on PATH from the project root
# PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_boundaries.py
# Boundary curves are constraints on the upper surface. They have no slip law or thickness.
# Use load_model() to reopen the saved mesh with all junction labels in UW3.
# In model1.vtu, colour by BoundaryClass (0 volume, 1 other boundaries, 2 Sunda trench).

# %% Model 1 and regional plate data
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import gmsh
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

try:
    import sumatra_model1_terrain as terrain
except ModuleNotFoundError:
    from meshing_scripts import sumatra_model1_terrain as terrain

shell, R, box = terrain.shell, terrain.R, terrain.corners
source = Path("data/PlateTectonicsTools/global_tectonics/plates&provinces/shp/plate_boundaries.shp")
output = shell.OUT.parent / "model1_boundaries"
m, geo, mesh, opt = gmsh.model, gmsh.model.geo, gmsh.model.mesh, gmsh.option.setNumber
scale = np.pi / 180
# The northern collision zone (323) continues the margin beyond the subduction zone.
contact = (323, 324, 488, 57, 489, 487)
sunda = contact[1:]


def key(p):
    return tuple(p.round(7))


def resample(x, spacing):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1)) * R * scale]
    u = np.linspace(0, d[-1], max(2, round(d[-1] / spacing) + 1))
    return np.column_stack([np.interp(u, d, a) for a in x.T])


def nearest_side(pt):
    edges = np.roll(box, -1, axis=0) - box
    t = np.einsum("ij,ij->i", pt - box, edges) / np.sum(edges**2, axis=1)
    proj = box + edges * t.clip(0, 1)[:, None]
    d = np.linalg.norm(pt - proj, axis=1)
    i = d.argmin()
    return i, proj[i], d[i]


# %% Clip the plate network and replace the duplicated margin with one PhD trace.
def network():
    polygon = "POLYGON ((" + ",".join(f"{x} {y}" for x, y in box[[0, 1, 2, 3, 0]]) + "))"
    data = subprocess.check_output(
        [
            "ogr2ogr",
            "-f",
            "GeoJSON",
            "/vsistdout/",
            str(source),
            "-clipsrc",
            polygon,
            "-explodecollections",
        ]
    )
    features = json.loads(data)["features"]
    info = {f["properties"]["feature_id"]: f["properties"] for f in features}
    lines = {
        f["properties"]["feature_id"]: np.array(f["geometry"]["coordinates"]) for f in features
    }
    assert len(lines) == len(features)
    # Split the margin wherever a branch ends, including joins inside a source feature.
    endpoints = {key(v) for x in lines.values() for v in x[[0, -1]]}
    trace = terrain.margin()[::-1]
    trace = resample(trace, 1.0)
    trace = gaussian_filter1d(trace, 4.0, axis=0, mode="nearest")
    trace = np.vstack([nearest_side(trace[0])[1], trace, nearest_side(trace[-1])[1]])
    nearest = cKDTree(trace)
    pieces = []
    replaced = {}
    for k in contact:
        joins = [key(pt) for pt in lines[k] if key(pt) in endpoints]
        indices = nearest.query(joins)[1]
        if k == contact[0]:
            indices[0] = 0
        if k == contact[-1]:
            indices[-1] = len(trace) - 1
        assert np.all(np.diff(indices) > 0)
        for j, i in zip(joins, indices):
            replaced[j] = trace[i]
        for i, j in zip(indices, indices[1:]):
            pieces.append((k, resample(trace[i : j + 1], 1.0)))
    for k, x in lines.items():
        if k in contact:
            continue
        x = x.copy()
        for i in (0, -1):
            if key(x[i]) in replaced:
                x[i] = replaced[key(x[i])]
        smooth = resample(x, 2.0)
        smooth[1:-1] = gaussian_filter1d(smooth, 1.0, axis=0, mode="nearest")[1:-1]
        pieces.append((k, smooth))
    return pieces, info


# %% Construct the six faces in a local chart. Split each rim at every line endpoint.
def chart(pieces):
    vertices = {}

    def vertex(p):
        if key(p) not in vertices:
            vertices[key(p)] = geo.addPoint(*(p * scale), 0.0)
        return vertices[key(p)]

    sides = [{} for _ in range(4)]
    curves = {}
    for k, x in pieces:
        for p in x[[0, -1]]:
            i, _, d = nearest_side(p)
            if d < 1e-6:
                sides[i][key(p)] = p
        tag = geo.addSpline([vertex(p) for p in x])
        curves[tag] = k
    nodes = [vertex(p) for p in box]
    bottom = [geo.addPoint(*(p * scale), -terrain.depth / R) for p in box]
    vertical = [geo.addLine(a, b) for a, b in zip(nodes, bottom)]
    rim, base = [], []
    for i, wall in enumerate([3, 5, 4, 6]):
        j = (i + 1) % 4
        points = sorted(sides[i].values(), key=lambda p: np.linalg.norm(p - box[i]))
        path = [nodes[i], *[vertex(p) for p in points], nodes[j]]
        edges = [geo.addLine(a, b) for a, b in zip(path, path[1:])]
        lower = geo.addLine(bottom[i], bottom[j])
        loop = geo.addCurveLoop([*edges, vertical[j], -lower, -vertical[i]])
        geo.addPlaneSurface([loop], tag=wall)
        rim.extend(edges)
        base.append(lower)
    geo.addPlaneSurface([geo.addCurveLoop(rim)], tag=1)
    geo.addPlaneSurface([geo.addCurveLoop(base)], tag=2)
    geo.synchronize()
    mesh.embed(1, list(curves), 2, 1)
    return curves


def sizes(t, pieces, flat):
    ll, elevation, h = terrain.relief_sizes(t)
    boundary = np.vstack([x for k, x in pieces])
    lengths = np.concatenate([np.full(len(x), 2.3 if k in contact else 5.0) for k, x in pieces])
    ll = np.vstack([ll, boundary])
    if flat:
        xyz = np.c_[ll * scale, np.zeros(len(ll))]
    else:
        xyz = shell.points(*ll.T, -np.r_[elevation, t.sample(boundary)] / 1000)
    shell._set_size_field(geo, xyz, np.r_[h, lengths] / R, 120 / R, 0.32)


def triangulate(t, pieces):
    gmsh.initialize([], readConfigFiles=False)
    try:
        opt("General.NumThreads", 1)
        opt("General.Verbosity", 3)
        m.add("Footprint")
        curves = chart(pieces)
        sizes(t, pieces, True)
        mesh.generate(2)
        ids, xyz, _ = mesh.getNodes()
        xyz = xyz.reshape(-1, 3)
        nodes = np.unique(mesh.getElementsByType(2)[1])
        ix = np.isin(ids, nodes)
        # Map to the four-corner UW3 spherical domain before adding terrain.
        pts = shell.points(*(xyz[ix, :2] / scale).T, -xyz[ix, 2] * R)
        mesh.setNodes(ids[ix], pts.ravel(), [])
        terrain.fit_terrain(t)
        terrain._flip_creased_sphere_edges()
        ids, x, _ = mesh.getNodes()
        row = np.full(int(ids.max()) + 1, -1)
        row[ids] = np.arange(len(ids))
        lookup = np.full(int(ids.max()) + 1, -1)
        lookup[nodes] = np.arange(len(nodes))

        def elements(tag, kind):
            return lookup[mesh.getElementsByType(kind, tag)[1]].reshape(-1, kind + 1)

        faces = {i: elements(i, 2) for i in range(1, 7)}
        lines = {
            k: np.vstack([elements(j, 1) for j in curves if curves[j] == k])
            for k in set(curves.values())
        }
        points = x.reshape(-1, 3)[row[nodes]]
        # Reject a missing constraint or a poor face before the expensive 3D fill.
        skin = pv.PolyData.from_regular_faces(points, np.vstack(list(faces.values())))
        assert shell.quality(skin).min() > 0.2
        check_terrain_edges(faces[1], np.vstack(list(lines.values())), len(points))
        return points, faces, lines
    finally:
        gmsh.finalize()


# %% Generate the mantle on the fixed, closed GEBCO shell.
def fill(t, pieces, x, faces, path):
    gmsh.initialize([], readConfigFiles=False)
    try:
        opt("General.NumThreads", 1)
        opt("General.Verbosity", 3)
        m.add("Model1")
        for i in faces:
            m.addDiscreteEntity(2, i)
        mesh.addNodes(2, 1, np.arange(1, len(x) + 1), x.ravel())
        for i, f in faces.items():
            mesh.addElementsByType(i, 2, [], (f if i == 1 else f[:, ::-1]).ravel() + 1)
        mesh.reclassifyNodes()
        geo.addVolume([geo.addSurfaceLoop(list(faces))], tag=1)
        geo.synchronize()
        for wall, tag in zip(shell.Walls, (2, 1, 3, 4, 6, 5)):
            m.addPhysicalGroup(2, [tag], wall.value, name=wall.name)
        m.addPhysicalGroup(3, [1], 99999, name="Elements")
        geo.setMaxTag(0, 10000)
        sizes(t, pieces, False)
        opt("Mesh.Algorithm3D", 1)
        opt("Mesh.Optimize", 0)
        opt("Mesh.OptimizeNetgen", 0)
        opt("Mesh.MshFileVersion", 4.1)
        opt("Mesh.Binary", 1)
        mesh.generate(3)
        opt("Mesh.OptimizeThreshold", 0.65)
        mesh.optimize("")
        mesh.optimize("Netgen")
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


# %% Preserve both the Hasterok feature IDs and the full aggregate curves.
def line_groups(info):
    groups = {
        7: ("PlateBoundaries", sorted(info)),
        8: ("SundaTrench", sunda),
        9: ("Model1Margin", contact),
    }
    for k, item in info.items():
        name = item["feature"] or (item["plate1"] + " " + item["plate2"])
        if k == 323:
            name = "NorthernMargin"
        groups[1000 + k] = (re.sub("[^A-Za-z0-9]", "", name) + f"_{k}", (k,))
    return groups


def label(path, x, lines, info, report):
    gmsh.initialize([], readConfigFiles=False)
    try:
        opt("General.Terminal", 0)
        gmsh.open(str(path))
        terrain.optimise(report, target=0.205)
        ids, xyz, _ = mesh.getNodes()
        dist, match = cKDTree(xyz.reshape(-1, 3)).query(x)
        assert np.unique(match).size == len(x)
        report["max_boundary_motion_km"] = float(dist.max() * R)
        # Only radial changes to unconstrained side-wall spacing are allowed.
        _, xyz = mesh.getNodesForPhysicalGroup(2, 2)
        surface = xyz.reshape(-1, 3)
        d, j = cKDTree(x).query(surface)
        assert d.max() * R < 1.0e-7 and np.unique(j).size == len(surface)
        report["max_terrain_motion_km"] = float(d.max() * R)
        for k, edges in lines.items():
            tag = m.addDiscreteEntity(1, 1000 + k)
            mesh.addElementsByType(tag, 1, [], ids[match[edges]].ravel())
        mesh.reclassifyNodes()
        for value, (name, keys) in line_groups(info).items():
            m.addPhysicalGroup(1, [1000 + k for k in keys], value, name=name)
        opt("Mesh.MshFileVersion", 4.1)
        opt("Mesh.Binary", 1)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


# %% Compare each UW3 edge stratum with the Gmsh constraint and its two terrain faces.
def load_model(path=output / "mesh.msh", *, names=None):
    """Load the mesh in UW3, including every incident curve at shared vertices."""
    path = Path(path)
    if names is None:
        names = json.loads(path.with_name("quality.json").read_text())["curve_labels"]
    model = terrain.load_mesh(path)
    dm = model.dm
    # A junction belongs to every incident line and to the terrain above the volume.
    for name in [*(wall.name for wall in shell.Walls), *names]:
        label = dm.getLabel(name)
        assert label is not None, name
        dm.labelComplete(label)
    return model


def edge_keys(pairs, n):
    a, b = np.sort(pairs, axis=1).astype(np.int64).T
    return a * n + b


def check_terrain_edges(top, pairs, n):
    surface = top[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(edge_keys(surface, n), return_counts=True)
    actual = edge_keys(pairs, n)
    assert np.isin(actual, edges[counts == 2]).all()
    assert len(np.unique(actual)) == len(actual)


def verify_curves(dm, xyz, top, x, lines, info, report):
    v0, v1 = dm.getDepthStratum(0)
    lo, hi = dm.getDepthStratum(1)
    upper = dm.getStratumIS("Upper", shell.Walls.Upper.value).getIndices().copy()
    np.testing.assert_array_equal(np.sort(upper[(upper >= v0) & (upper < v1)]) - v0, np.unique(top))
    ids = np.unique(np.vstack(list(lines.values())))
    dist, match = cKDTree(xyz).query(x[ids])
    assert dist.max() * R < 1.0e-7 and len(np.unique(match)) == len(ids)
    index = np.full(len(x), -1)
    index[ids] = match
    n = len(xyz)
    groups = line_groups(info)
    report["curve_labels"] = {}
    for value, (name, keys) in groups.items():
        stratum = dm.getStratumIS(name, value)
        assert stratum is not None, name
        points = stratum.getIndices().copy()
        selected = points[(points >= lo) & (points < hi)]
        pairs = np.array([dm.getCone(i).copy() for i in selected]) - v0
        expected = index[np.vstack([lines[k] for k in keys])]
        assert len(pairs) == len(expected) > 0, name
        actual = edge_keys(pairs, n)
        np.testing.assert_array_equal(np.sort(actual), np.sort(edge_keys(expected, n)))
        vertices = points[(points >= v0) & (points < v1)] - v0
        np.testing.assert_array_equal(np.sort(vertices), np.unique(expected))
        report["curve_labels"][name] = len(actual)
        if name == "PlateBoundaries":
            check_terrain_edges(top, pairs, n)
            degree = np.unique(pairs, return_counts=True)[1]
            report["triple_junctions"] = int((degree == 3).sum())
            assert degree.max() == 3
        else:
            # Every individual trace and both aggregate margin curves are open chains.
            degree = np.unique(pairs, return_counts=True)[1]
            assert (degree == 1).sum() == 2 and degree.max() == 2, name
            chain = pv.PolyData(xyz, lines=np.c_[np.full(len(pairs), 2), pairs]).clean()
            assert chain.connectivity()["RegionId"].max() == 0, name
    print("Verified edge groups", len(groups), report["curve_labels"]["PlateBoundaries"])


def traces(x, lines, report):
    pairs = np.vstack(list(lines.values()))
    keys = np.repeat(list(lines), [len(a) for a in lines.values()])
    length = R * np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
    ids, local = np.unique(pairs, return_inverse=True)
    result = pv.PolyData(x[ids], lines=np.c_[np.full(len(pairs), 2), local.reshape(-1, 2)])
    result.cell_data["FeatureID"] = keys.astype(np.int32)
    result.cell_data["SundaTrench"] = np.isin(keys, sunda).astype(np.uint8)
    result.cell_data["Model1Margin"] = np.isin(keys, contact).astype(np.uint8)
    result.cell_data["Length_km"] = length
    result.point_data["Elevation_m"] = (np.linalg.norm(result.points, axis=1) - 1) * R * 1000
    for name, mask in [
        ("SundaTrench", np.isin(keys, sunda)),
        ("Model1Margin", np.isin(keys, contact)),
    ]:
        report[name] = dict(
            length_km=float(length[mask].sum()), max_edge_km=float(length[mask].max())
        )
    # Horizontal error uses unit directions so trench depth does not bias the comparison.
    sel = result.extract_cells(result["Model1Margin"] == 1)
    sel.points /= np.linalg.norm(sel.points, axis=1)[:, None]
    # Measure at every archived sample, including the last point next to the wall.
    ll = terrain.margin_samples()
    report["margin_samples"] = len(ll)
    ref = shell.points(*ll.T, np.zeros(len(ll)))
    _, nearest = sel.find_closest_cell(ref, return_closest_point=True)
    report["margin_error_km_p50_p95_max"] = np.percentile(
        R * np.linalg.norm(ref - nearest, axis=1), [50, 95, 100]
    ).tolist()
    return result


# %% Keep a tetrahedra-only export and a combined file for picking lines in ParaView.
def export_model(grid, curves, features, path):
    from vtkmodules.vtkCommonCore import vtkStringArray

    # Reuse the volume vertex IDs so each line lies on its original mesh edge.
    distance, ids = cKDTree(grid.points).query(curves.points)
    assert distance.max() * R < 1e-7 and len(np.unique(ids)) == curves.n_points
    pairs = ids[curves.lines.reshape(-1, 3)[:, 1:]]
    cells = {pv.CellType.TETRA: grid.cells_dict[pv.CellType.TETRA], pv.CellType.LINE: pairs}
    model = pv.UnstructuredGrid(cells, grid.points)
    n = grid.n_cells
    assert np.all(model.celltypes[:n] == pv.CellType.TETRA)
    assert np.all(model.celltypes[n:] == pv.CellType.LINE)
    for name, values in grid.cell_data.items():
        # A line has no tetrahedral quality or partition rank.
        fill = np.nan if values.dtype.kind == "f" else (-1 if name == "Rank" else 0)
        model.cell_data[name] = np.r_[values, np.full(curves.n_cells, fill, dtype=values.dtype)]
    for name, values in grid.point_data.items():
        model.point_data[name] = values
    model.GetPointData().SetActiveScalars(None)
    for name, values in curves.cell_data.items():
        fill = np.nan if name == "Length_km" else 0
        model.cell_data[name] = np.r_[np.full(n, fill, dtype=values.dtype), values]
    model.cell_data["PlateBoundaries"] = (model.celltypes == pv.CellType.LINE).astype(np.uint8)
    model.cell_data["BoundaryClass"] = model["PlateBoundaries"] + model["SundaTrench"]
    active = "MaterialID" if "MaterialID" in grid.cell_data else "BoundaryClass"
    model.set_active_scalars(active, preference="cell")

    # Avoid allocating a fixed-width NumPy string for each of the millions of tetrahedra.
    lookup = {item["id"]: name for name, item in features.items()}
    names = vtkStringArray()
    names.SetName("FeatureName")
    names.SetNumberOfValues(model.n_cells)
    for i, feature in enumerate(curves["FeatureID"], start=n):
        names.SetValue(i, lookup[feature])
    model.GetCellData().AddArray(names)
    model.save(path)


def validate(path, t, x, lines, info, report):
    def check(dm, xyz, top):
        verify_curves(dm, xyz, top, x, lines, info, report)

    model = load_model(path, names=[name for name, _ in line_groups(info).values()])
    grid, top, walls = terrain.reload_shell(path, report, check_edges=check, model=model)
    curves = traces(x, lines, report)
    trench = x[np.unique(np.vstack([lines[k] for k in sunda]))]
    terrain.assess(top, t, trench, report)
    assert report["upper"]["failed"] == 0
    output.mkdir(exist_ok=True, parents=True)
    grid.save(output / "volume.vtu")
    top.save(output / "terrain.vtp")
    curves.save(output / "boundaries.vtp")
    path.replace(output / "mesh.msh")
    report["feature_source"] = str(source)
    report["margin_source"] = str(terrain.archive / "oc_plate_bd.txt")
    groups = line_groups(info)
    report["features"] = {
        groups[1000 + k][0]: dict(
            id=k,
            origin="Model 1" if k in contact else "Hasterok",
            classification=item["type"],
            plate_pair=[item["plate1"], item["plate2"]],
            description=item["comment"],
            length_km=float(curves["Length_km"][curves["FeatureID"] == k].sum()),
        )
        for k, item in info.items()
    }
    (output / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    export_model(grid, curves, report["features"], output / "model1.vtu")
    return top, walls, curves


# %% PyVista draws the verified line elements at three different scales.
def show(top, walls, curves):
    plot = pv.Plotter(shape="1|2", splitting_position=0.56, window_size=(3200, 1640), border=False)
    ink = "#0c2d49"
    north = np.array([0.0, 0.0, 1.0])

    def radial(lon, lat):
        return shell.points(np.array([lon]), np.array([lat]), np.zeros(1))[0]

    def panel(i, title, note, view, centre, extent):
        plot.subplot(i)
        height = 820 if i else 1640
        plot.set_background("#f6f9fc")
        plot.add_text(title, position=(44, height - 86), font_size=24, color=ink)
        plot.add_text(note, position=(44, height - 141), font_size=15, color="#48677e")
        local_north = north - view * view[2]
        local_north /= np.linalg.norm(local_north)
        if i:
            # Leave a margin for the caption above each close-up.
            edge = centre + local_north * (extent * 0.59 / R)
            terrain_view = top.clip(normal=local_north, origin=edge)
            traces = curves.clip(normal=local_north, origin=edge)
        else:
            terrain_view, traces = top, curves
            plot.add_mesh(
                walls, color="#9ab5c4", show_edges=True, edge_color="#334f66", line_width=0.4
            )
        style = dict(
            scalars="Elevation_m",
            cmap=terrain.relief_palette(),
            clim=(-10000, 4000),
            n_colors=1400,
            lighting=False,
            show_scalar_bar=i == 0,
        )
        if i == 2:
            style = dict(
                color="#c7dfea", show_edges=True, edge_color="#547b92", line_width=1, lighting=False
            )
        plot.add_mesh(
            terrain_view,
            **style,
            scalar_bar_args=dict(
                title="Elevation (m)",
                width=0.78,
                height=0.09,
                position_x=0.11,
                position_y=0.034,
                n_labels=8,
                title_font_size=23,
                label_font_size=20,
                fmt="%.0f",
                color=ink,
            ),
        )
        # Offset strokes along the orthographic view ray for the static illustration only.
        for trench, colour in [(False, "#ffffff"), (True, "#ff7926")]:
            group = traces.extract_cells(traces.cell_data["SundaTrench"] == trench)
            width = (7 if trench else 4) + i * 2
            for delta, w, c in [(1.0, width + 4, ink), (2.0, width, colour)]:
                actor = plot.add_mesh(group, color=c, line_width=w, lighting=False)
                actor.position = delta * view * extent / (180 * R)
        plot.camera_position = [centre + view, centre, north]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = extent / R
        plot.reset_camera_clipping_range()

    panel(
        0,
        "Sumatra   /   Model 1",
        "Orange marks the Sunda trench      White marks other plate boundaries",
        radial(112, -29),
        0.92 * radial(104, -1),
        3450,
    )
    a = radial(99, 0.5)
    panel(
        1,
        "Sumatra and the forearc",
        "The Sumatran Fault runs inland, east of the trench",
        a,
        a,
        645,
    )

    # The West Andaman Fault meets the trench at their shared endpoint.
    def vertices(k):
        cells = curves.lines.reshape(-1, 3)[curves["FeatureID"] == k, 1:]
        return np.unique(cells)

    junction = np.intersect1d(vertices(56), vertices(57))
    assert len(junction) == 1
    b = curves.points[junction[0]]
    panel(
        2,
        "West Andaman Fault   /   Trench junction",
        "The two traces share a vertex on the terrain mesh",
        b / np.linalg.norm(b),
        b + 5 * north / R,
        35,
    )
    plot.show(screenshot=output / "view.png")
    # The interactive scene uses the original unshifted mesh coordinates.
    plot = pv.Plotter(off_screen=True, window_size=(1400, 1200))
    plot.set_background("#f6f9fc")
    plot.add_mesh(walls, color="#9ab5c4", show_edges=True, edge_color="#334f66")
    plot.add_mesh(
        top,
        scalars="Elevation_m",
        cmap=terrain.relief_palette(),
        clim=(-10000, 4000),
        lighting=False,
        n_colors=1400,
        show_scalar_bar=False,
    )
    for trench, colour in [(False, "#ffffff"), (True, "#ff7926")]:
        group = curves.extract_cells(curves["SundaTrench"] == trench)
        plot.add_mesh(group, color=colour, line_width=5 if trench else 3, lighting=False)
    plot.camera_position = [
        0.92 * radial(104, -1) + radial(112, -29),
        0.92 * radial(104, -1),
        north,
    ]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = 3300 / R
    plot.reset_camera_clipping_range()
    plot.trame.export_html(output / "view.html")
    plot.close()


# %% Generate, optimise and reload before publishing any mesh.
def run():
    output.mkdir(parents=True, exist_ok=True)
    t = terrain.Terrain()
    pieces, info = network()
    x, faces, lines = triangulate(t, pieces)
    report = terrain.metadata()
    with TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / "mesh.msh"
        fill(t, pieces, x, faces, path)
        label(path, x, lines, info, report)
        return validate(path, t, x, lines, info, report)


if __name__ == "__main__":
    top, walls, curves = run()

# %% Inspect the full region, forearc and shared junction.
if __name__ == "__main__":
    show(top, walls, curves)

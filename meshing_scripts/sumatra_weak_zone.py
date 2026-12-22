# %% [markdown]
# # Sumatra Slab2 as a 5 km weak zone in the 1,000 km regional shell
# From the repo root run PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_weak_zone.py
# Mesh coordinates use Earth radii. Distances and reported thickness use km.
# Slab2 defines the upper interface. The zone extends into the downgoing slab.
# Labels describe geometry only. Assign rheology separately in the mechanical model.

# %% Inputs and shared Gmsh 5 / UW3 workflow
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import meshio
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from underworld3.utilities.place_surface import _prism_tets, _triangle_ribbon_data

try:
    import sumatra_slab2_full as slab
except ModuleNotFoundError as exc:
    if exc.name != "sumatra_slab2_full":
        raise
    from meshing_scripts import sumatra_slab2_full as slab

R, shell, measure = slab.R, slab.shell, slab.planar.measure
m, mesh = gmsh.model, gmsh.model.mesh
output = slab.output.parent / "weak_zone"
width = 5.0
wall_names = {w.value: w.name for w in shell.Walls}
regions = {71: "Mantle", 72: "WeakZone"}


# %% Triangulate the same trimmed spline. Resolve the end walls as well as the tip.
def surface():
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("General.Terminal", 0)
        m.add("Slab")
        face, edges, lengths = slab.build(slab.fit())
        tip = edges[2]
        for k in (1, 3):
            mesh.setTransfiniteCurve(edges[k], int(lengths[k] / 2.48) + 2)
        mesh.setTransfiniteCurve(tip, int(lengths[2] / 2.24) + 2)

        def sample(edge, count):
            t = np.linspace(*m.getParametrizationBounds(1, edge), count).ravel()
            return m.getValue(1, edge, t).reshape(-1, 3)

        rim = np.vstack([sample(tip, 15001), sample(edges[1], 601), sample(edges[3], 601)])
        jj = np.rint(slab.xy * 20).astype(int)
        d = slab.d
        keep = (d < 14) | ((jj % 2 == 0).all(1) & (d < 40)) | (jj % 3 == 0).all(1)
        xyz = shell.points(slab.x[keep], slab.y[keep], d[keep])
        h = d[keep]
        sizes = np.select(
            [h < 5, h < 8, h < 12, h < 18, h < 28], [1.55, 2.2, 3.15, 4.8, 8.0], default=18.0
        )
        m.geo.setMaxTag(0, 10000)
        shell._set_size_field(
            m.geo, np.vstack([rim, xyz]), np.r_[np.full(len(rim), 2.3), sizes] / R, 270 / R, 0.29
        )
        gmsh.option.setNumber("Mesh.MeshSizeMax", 8 / R)
        mesh.generate(2)
        ids, xyz, _ = mesh.getNodes()
        rows = np.full(int(ids.max()) + 1, -1)
        rows[ids] = np.arange(len(ids))

        def cells(kind, tag, arity):
            return rows[mesh.getElementsByType(kind, tag)[1].reshape(-1, arity)]

        top = cells(2, face, 3)
        border = np.vstack([cells(1, h, 2) for h in edges])
        return xyz.reshape(-1, 3) * R, top, cells(1, tip, 2), border
    finally:
        gmsh.finalize()


# %% Extrude along area-weighted normals. Both 2.5 km layers use UW3's
# globally consistent prism diagonals. Side faces share those diagonals.
def extrude(v, faces, tip, border):
    ids, local = np.unique(faces, return_inverse=True)
    back = np.full(len(v), -1)
    back[ids] = np.arange(len(ids))
    tip, border = back[tip], back[border]
    assert np.all(border >= 0) and np.all(tip >= 0)
    faces, top, normals = _triangle_ribbon_data(v[ids], local.reshape(-1, 3), None)
    assert np.all(np.sum(normals * top, axis=1) > 0)
    n = len(top)
    points = np.vstack([top - width * normals, top - width / 2 * normals, top])
    lo, hi = np.sort(border, axis=1).T
    quads = np.c_[lo, hi, hi + n, lo + n]
    sides = quads[:, [[0, 1, 2], [0, 2, 3]]]
    flip = border[:, 0] != lo
    sides[flip] = sides[flip, :, ::-1]
    sides = sides.reshape(-1, 3)
    return points, faces, tip, border, np.vstack([sides, sides + n])


def skin(points, faces, sides):
    n = len(points) // 3
    return np.vstack([faces + 2 * n, faces[:, ::-1], sides])


def zone_cells(points, faces):
    n = len(points) // 3
    ordered = np.sort(faces, axis=1)
    pattern = np.array(_prism_tets(range(6), range(6)))
    tets = np.c_[ordered, ordered + n][:, pattern].reshape(-1, 4)
    a, b, c, d = points[tets].transpose(1, 0, 2)
    reverse = (np.cross(b - a, c - a) * (d - a)).sum(1) < 0
    tets[reverse] = tets[reverse][:, [1, 0, 2, 3]]
    return np.vstack([tets, tets + n])


# %% Use the entire closed skin as the inner boundary of the mantle.
# The mantle and the zone meet on identical triangles without a contact split.
def mantle(path, points, faces, border, sides):
    n = len(points) // 3
    ids, local = np.unique(skin(points, faces, sides), return_inverse=True)
    surface = pv.PolyData.from_regular_faces(points[ids], local.reshape(-1, 3))
    assert surface.n_open_edges == 0 and shell.quality(surface).min() > 0.2
    try:
        shell.start_shell(slab.bounds, depth_km=slab.depth_km)
        m.addDiscreteEntity(2, 101)
        mesh.addNodes(2, 101, np.arange(len(ids)) + 1, (points[ids] / R).ravel())
        mesh.addElementsByType(101, 2, [], local.ravel() + 1)
        cavity = m.geo.addSurfaceLoop([101], tag=2)
        shell.close_shell(cavities=[cavity])
        m.addPhysicalGroup(2, [101], 7, name="Skin")

        # Grade away from both faces and the rim. Project shallow targets onto the sphere.
        rim = np.unique(border)
        top = points[2 * n :] / R
        base = points[:n] / R
        depth = R * (1 - np.linalg.norm(top, axis=1))
        sizes = np.select(
            [depth < 5, depth < 8, depth < 12, depth < 18], [1.4, 2.2, 3.15, 4.8], default=8.0
        )
        sel = (np.arange(n) % 4 == 0) | (depth < 10)
        shallow = (depth < 15) | ((depth < 40) & sel)
        projected = top[shallow] / np.linalg.norm(top[shallow], axis=1)[:, None]
        targets = np.vstack([top[rim], base[rim], top[sel], base[sel], projected])
        h = np.r_[np.full(len(rim) * 2, 2.3), sizes[sel], sizes[sel], sizes[shallow]]
        m.geo.setMaxTag(0, 10000)
        shell._set_size_field(m.geo, targets, h / R, 270 / R, 0.29)
        shell.generate(1)
        gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.67)
        mesh.optimize("")
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(path))
        log = "\n".join(gmsh.logger.get())
        assert "Found void region" in log and "Error:" not in log
    finally:
        gmsh.logger.stop()
        gmsh.finalize()


# %% Match the shared boundary by coordinates, then reuse its global node ids.
def improve(points, cells, faces, report, name):
    quality = shell.quality(pv.UnstructuredGrid({10: cells}, points))
    report[name + "_before"] = dict(
        count=len(cells), minimum=float(quality.min()), failed=int((quality <= 0.2).sum())
    )
    updated = slab.smooth(points, cells, faces, quality)
    dx = np.linalg.norm(updated - points, axis=1) * R
    report[name + "_motion_km"] = dict(count=int((dx > 0).sum()), maximum=float(dx.max()))
    return updated


def assemble(path, zone, report):
    points, faces, tip, border, sides = zone
    n = len(points) // 3
    envelope = skin(points, faces, sides)
    band = zone_cells(points, faces)
    points = improve(points / R, band, envelope, report, "zone")
    data = meshio.read(path)
    tets = data.get_cells_type("tetra")
    triangles = data.get_cells_type("triangle")
    tags = data.get_cell_data("gmsh:physical", "triangle")
    rock = improve(data.points, tets, triangles, report, "mantle")
    walls = {i: triangles[tags == i] for i in wall_names}
    shared = np.unique(envelope)
    skin_ids = np.unique(triangles[tags == 7])
    distance, match = cKDTree(rock[skin_ids]).query(points[shared])
    assert distance.max() * R < 1e-7 and len(np.unique(match)) == len(shared) == len(skin_ids)
    interior = np.setdiff1d(np.arange(len(points)), shared)
    index = np.empty(len(points), int)
    index[shared] = skin_ids[match]
    index[interior] = len(rock) + np.arange(len(interior))
    coords = np.vstack([rock, points[interior]])
    top, base = index[faces + 2 * n], index[faces]
    separation = R * np.linalg.norm(coords[index[2 * n :]] - coords[index[:n]], axis=1)
    np.testing.assert_allclose(separation, width, rtol=0, atol=1e-7)
    report["thickness_km"] = [float(separation.min()), float(separation.max())]
    surfaces = {**walls, 7: top, 9: base[:, ::-1], 10: index[sides]}
    lines = {8: index[tip + 2 * n], 11: index[tip]}
    return coords, lines, surfaces, {71: tets, 72: index[band]}


# %% Export both physical volumes and their common faces in a single Gmsh file.
def write_mesh(path, points, lines, surfaces, volumes):
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        m.add("Sumatra")
        names = {
            **wall_names,
            7: "DippingSurface",
            8: "SlabTip",
            9: "WeakZoneBase",
            10: "WeakZoneSides",
            11: "WeakZoneBaseTip",
            **regions,
        }
        for dim, group in enumerate([lines, surfaces, volumes], 1):
            for tag in group:
                m.addDiscreteEntity(dim, tag)
                m.addPhysicalGroup(dim, [tag], tag, name=names[tag])
        m.addPhysicalGroup(3, [71, 72], 99999, name="Elements")
        mesh.addNodes(3, 71, np.arange(len(points)) + 1, points.ravel())
        for kind, group in [(1, lines), (2, surfaces), (4, volumes)]:
            for tag, cells in group.items():
                mesh.addElementsByType(tag, kind, [], cells.ravel() + 1)
        mesh.reclassifyNodes()
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


# %% Check the exported Gmsh file. Each region must expose the same complete
# interface, and only the mantle may also touch the six external walls.
def verify_boundary(grid, expected):
    exterior = grid.extract_surface(algorithm="dataset_surface")
    assert exterior.n_open_edges == 0

    def keys(f):
        a, b, c = np.sort(f, axis=1).astype(np.int64).T
        return np.sort((a * grid.n_points + b) * grid.n_points + c)

    actual = exterior["vtkOriginalPointIds"][exterior.regular_faces]
    np.testing.assert_array_equal(keys(actual), keys(expected))


def validate(path, report):
    data = meshio.read(path)
    points = data.points
    radii = R * np.linalg.norm(points, axis=1)

    def read(kind):
        return data.get_cells_type(kind), data.get_cell_data("gmsh:physical", kind)

    faces, tags = read("triangle")
    lines, curves = read("line")
    cells, materials = read("tetra")
    assert set(np.unique(materials)) == set(regions)
    assert set(np.unique(tags)) == set(wall_names) | {7, 9, 10}
    assert set(np.unique(curves)) == {8, 11}
    for tag, radius in [(1, R - slab.depth_km), (2, R)]:
        np.testing.assert_allclose(radii[faces[tags == tag]], radius, rtol=0, atol=1e-6)

    label_ids = {1: curves, 2: tags, 3: materials}
    report["labels"] = {}
    for name, (tag, dim) in data.field_data.items():
        count = len(cells) if name == "Elements" else np.count_nonzero(label_ids[dim] == tag)
        report["labels"][name] = int(count)
    skin_faces = faces[tags >= 7]
    report["shared_faces"] = len(skin_faces)
    assert not np.intersect1d(skin_faces, faces[tags < 7]).size
    # The paired faces were exported in matching order with opposite winding.
    top, base = faces[tags == 7], faces[tags == 9, ::-1]
    offsets = R * (points[top] - points[base])
    np.testing.assert_allclose(np.linalg.norm(offsets, axis=2), width, rtol=0, atol=1e-7)
    report["paired_vertices"] = np.unique(top).size
    centres = np.linalg.norm(offsets.mean(axis=1), axis=1)
    report["paired_facet_centres_km"] = [float(centres.min()), float(centres.max())]
    for tag, name in {7: "top", 9: "base", 10: "sides", 0: "exterior"}.items():
        tri = faces[tags == tag] if tag else faces[tags < 7]
        report[name] = measure(pv.PolyData.from_regular_faces(points, tri))
        assert report[name]["failed"] == 0
    for tag, name in [(8, "top_tip"), (11, "base_tip")]:
        edges = lines[curves == tag]
        assert np.isin(edges, faces[tags == (7 if tag == 8 else 9)]).all()
        lengths = R * np.linalg.norm(np.diff(points[edges], axis=1)[:, 0], axis=1)
        assert lengths.min() > 0 and lengths.max() <= 2.5
        report[name + "_max_km"] = float(lengths.max())

    quality = np.empty(len(cells))
    for tag, name in regions.items():
        group = materials == tag
        region = pv.UnstructuredGrid({10: cells[group]}, points)
        verify_boundary(region, faces if tag == 71 else skin_faces)
        q = shell.quality(region)
        assert q.min() > 0.2
        quality[group] = q
        report[name] = dict(count=len(q), minimum=float(q.min()), failed=int((q <= 0.2).sum()))
        if tag == 72:
            report["zone_volume_km3"] = float(region.volume * R**3)
        del region

    grid = pv.UnstructuredGrid({10: cells}, points)
    grid.cell_data["Region"] = materials.astype(np.int32)
    grid.cell_data["WeakZone"] = (materials == 72).astype(np.uint8)
    grid.cell_data["scaled_jacobian"] = quality
    interface = pv.PolyData.from_regular_faces(points, skin_faces).clean()
    assert interface.n_open_edges == 0 and interface.connectivity()["RegionId"].max() == 0
    np.testing.assert_allclose(interface.volume * R**3, report["zone_volume_km3"], rtol=1.0e-6)
    interface.cell_data["Boundary"] = tags[tags >= 7].astype(np.int32)
    interface["DepthKm"] = R * (1 - np.linalg.norm(interface.points, axis=1))
    tip_edges = lines[curves == 8]
    tip = pv.PolyData(points, lines=np.c_[np.full(len(tip_edges), 2), tip_edges]).clean()
    assert tip.connectivity()["RegionId"].max() == 0
    return grid, interface, tip


# %% Run both meshes through the quality checks before writing the combined outputs.
def run():
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        gmsh=gmsh.__version__,
        depth_km=slab.depth_km,
        bounds_deg=slab.bounds,
        source=str(slab.source),
        source_samples=len(slab.x),
        width_km=width,
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        outer = Path(tmp) / "mantle.msh"
        combined = Path(tmp) / "mesh.msh"
        print("Fitting Slab2 and building the weak-zone boundary", flush=True)
        zone = extrude(*surface())
        points, faces, _, border, sides = zone
        print("Generating the surrounding mantle", flush=True)
        mantle(outer, points, faces, border, sides)
        print("Optimising the two volumes with the interfaces fixed", flush=True)
        write_mesh(combined, *assemble(outer, zone, report))
        print("Checking shared faces, material labels and scaled Jacobians", flush=True)
        grid, interface, tip = validate(combined, report)
        grid.save(output / "volume.vtu")
        interface.save(output / "interface.vtp")
        tip.save(output / "tip.vtp")
        combined.replace(output / "mesh.msh")
        (output / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    return grid, interface, tip


if __name__ == "__main__":
    grid, interface, tip = run()


# %% PyVista. Both sections show actual tetrahedral material labels at true scale.
def show(grid, interface, tip):
    plot = pv.Plotter(shape="1|2", window_size=(3200, 1540), border=False)
    ink, orange, cyan = "#123149", "#f88836", "#2574d0"

    def panel(number, title, detail):
        plot.subplot(number)
        height = 1540 if number == 0 else 770
        plot.set_background("#f7f9fc")
        plot.add_text(title, position=(42, height - 85), font_size=23, color=ink)
        plot.add_text(detail, position=(42, height - 143), font_size=14, color="#436480")

    def frame(lon, lat):
        l, b = np.radians([lon, lat])
        up = np.array([np.cos(l) * np.cos(b), np.sin(l) * np.cos(b), np.sin(b)])
        east = np.array([-np.sin(l), np.cos(l), 0.0])
        return up, east, np.cross(up, east)

    def camera(eye, focus, vertical, scale):
        plot.camera_position = [focus + eye, focus, vertical]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = scale / R
        plot.reset_camera_clipping_range()

    up, east, north = frame(115, -8)
    section = grid.slice(normal=east, origin=up)
    cut = interface.slice(normal=east, origin=up)
    end = tip.slice(normal=east, origin=up)
    assert end.n_points == 1
    panel(
        0,
        "Sumatra   /   5 km weak zone",
        f"{int(grid['WeakZone'].sum()):,} weak-zone tetrahedra      Blue shows the slab tip      Orange marks the section",
    )
    plot.add_mesh(
        interface,
        scalars="DepthKm",
        cmap="viridis_r",
        clim=(0, 680),
        lighting=False,
        scalar_bar_args=dict(
            title="Depth (km)",
            width=0.68,
            height=0.07,
            position_x=0.16,
            position_y=0.022,
            n_labels=5,
            title_font_size=21,
            label_font_size=20,
            fmt="%.0f",
            color=ink,
        ),
    )
    plot.add_mesh(tip, color=cyan, line_width=7, lighting=False)
    plot.add_mesh(cut, color=orange, line_width=6, lighting=False)
    view, _, vertical = frame(112, 7)
    camera(view, view, vertical, 2900)

    panel(
        1,
        "115° E   /   South to north",
        f"Full {slab.depth_km:,} km depth      {grid.n_cells:,} tetrahedra      Weak zone in orange",
    )
    plot.add_mesh(
        section,
        scalars="WeakZone",
        preference="cell",
        clim=(0, 1),
        cmap=["#9bbccf", orange],
        show_scalar_bar=False,
        show_edges=True,
        edge_color="#42617a",
        line_width=0.5,
        lighting=False,
    )
    # Highlight the section's actual boundary in the overview only.
    line = plot.add_mesh(cut, color=orange, line_width=4, lighting=False)
    line.position = east * 0.02 / R
    centre, _, _ = frame(115, np.mean(slab.bounds[2:]))
    camera(east, (1 - 410 / R) * centre, centre, 2240)

    panel(
        2,
        "Slab tip   /   Mesh detail",
        "Orange cells form the 5 km zone      Blue-grey cells are mantle",
    )
    focus = end.points[0] + (7 * up - 2 * north) / R
    detail = section.extract_cells(
        np.linalg.norm(section.cell_centers().points - focus, axis=1) < 80 / R
    ).clip(normal=up, origin=focus + 14 * up / R, invert=True)
    plot.add_mesh(
        detail,
        scalars="WeakZone",
        preference="cell",
        clim=(0, 1),
        cmap=["#c1d6e2", orange],
        show_scalar_bar=False,
        show_edges=True,
        edge_color=ink,
        line_width=1.5,
        lighting=False,
    )
    camera(east, focus, up, 24)
    plot.show(screenshot=output / "view.png", auto_close=False)
    plot.trame.export_html(output / "view.html")
    plot.close()


if __name__ == "__main__":
    show(grid, interface, tip)

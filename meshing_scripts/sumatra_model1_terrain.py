# %% [markdown]
# # Sumatra Model 1 with GEBCO 2026 terrain
# From the repository root run PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_terrain.py
# The mesh uses Earth radii. Positive heights are above mean sea level.

# %% The four archived sides run from SW to SE, NE, NW and back to SW.
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import h5py
import numpy as np
import pyvista as pv
import underworld3 as uw
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from underworld3.meshing._sphere_surface import _flip_creased_sphere_edges

try:
    import benchmark_sumatra_tets as shell
except ModuleNotFoundError:
    from meshing_scripts import benchmark_sumatra_tets as shell

if not gmsh.__version__.startswith("5.") or uw.mpi.size != 1 or not __debug__:
    raise RuntimeError("Use Gmsh 5 on a single MPI rank with assertions enabled.")

archive = Path.home() / "phd_tg/phd_b2023/model_shapes_3d/model_83_120_-18_25_rot/qgis_files"
source = Path("data/PlateTectonicsTools/GEBCO_2026/GEBCO_2026.nc")
output = shell.OUT.parent / "model1_terrain"
perimeter = np.loadtxt(archive / "rotated_box_coords.txt", delimiter=",").reshape(4, -1, 2)
corners = perimeter[:, 0]
R, depth = shell.R, 1000
m, mesh, opt = gmsh.model, gmsh.model.mesh, gmsh.option.setNumber


def geographic(xyz):
    x, y, z = xyz.T
    return np.degrees(np.column_stack((np.arctan2(y, x), np.arctan2(z, np.hypot(x, y)))))


# %% Read only Model 1 and a one-degree buffer. Retain pixel-centre registration.
class Terrain:
    def __init__(self):
        with h5py.File(source) as f:
            x, y = f["lon"][:], f["lat"][:]
            self.step = np.array([x[1] - x[0], y[1] - y[0]])
            np.testing.assert_allclose(self.step, 1 / 240)
            assert f["elevation"].attrs["units"] == b"m"
            start = np.floor(corners.min(0) - 1)
            stop = np.ceil(corners.max(0) + 1)
            l, r = np.searchsorted(x, [start[0], stop[0]])
            b, t = np.searchsorted(y, [start[1], stop[1]])
            self.origin = np.array([x[l], y[b]])
            self.z = f["elevation"][b:t, l:r]
        assert self.z.min() > -12000 and self.z.max() < 9000

    def sample(self, ll):
        ij = ((ll - self.origin) / self.step).T[::-1]
        return map_coordinates(self.z, ij, order=1, output=float, cval=np.nan)

    def heights(self, ll, h):
        # Average the native pixels, then filter at a scale set by the local edge length.
        rows, cols = self.z.shape
        base = self.z.reshape(rows // 3, 3, cols // 3, 3).mean(axis=(1, 3), dtype=np.float32)
        ij = (((ll - self.origin) / self.step - 1) / 3).T[::-1]
        levels = np.array([0, 1, 2, 4, 8])
        samples = []
        for sigma in levels:
            layer = gaussian_filter(base, sigma) if sigma else base
            samples.append(map_coordinates(layer, ij, order=1, cval=np.nan))
        s = np.clip(0.35 * h / (111.195 * 3 * self.step[0]), 0, levels[-1])
        k = np.searchsorted(levels, s, side="left").clip(1)
        w = (s - levels[k - 1]) / (levels[k] - levels[k - 1])
        i = np.arange(len(s))
        samples = np.asarray(samples)
        return (1 - w) * samples[k - 1, i] + w * samples[k, i]


# %% Grade the mesh toward the trench and areas with steep relief.
def margin_samples():
    ocean = np.loadtxt(archive / "oc_plate_bd.txt", delimiter=",")
    wall = set(map(tuple, perimeter.reshape(-1, 2)))
    return np.array([p for p in ocean if tuple(p) not in wall])


def margin():
    trace = margin_samples()
    return np.vstack([np.linspace(a, b, 4, endpoint=False) for a, b in zip(trace, trace[1:])])


def relief_sizes(terrain):
    # The local range in 0.2° blocks captures mountains and rough seafloor.
    z = terrain.z
    tiles = z.reshape(z.shape[0] // 48, 48, z.shape[1] // 48, 48)
    high = tiles.max((1, 3)).ravel()
    low = tiles.min((1, 3)).ravel()
    relief = high - low
    h = np.select([relief > 1400, relief > 600, high > -500], [5.0, 8.0, 10.0], default=18.0)
    y, x = np.divmod(np.arange(len(h)), z.shape[1] // 48)
    ll = terrain.origin + (np.c_[x, y] * 48 + 23.5) * terrain.step
    return ll, 0.5 * (high + low), h


def size_field(terrain):
    ll, elevation, h = relief_sizes(terrain)
    xyz = shell.points(*ll.T, -elevation / 1000)
    line = margin()
    trench = shell.points(*line.T, -terrain.sample(line) / 1000)
    shell._set_size_field(
        m.geo, np.vstack((xyz, trench)), np.r_[h, np.full(len(line), 2.0)] / R, 120 / R, 0.32
    )
    return trench


# %% Change the boundary before tetrahedralisation. Shared rim nodes move once.
def fit_terrain(terrain):
    ids, xyz, _ = mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    rows = np.full(int(ids.max()) + 1, -1)
    rows[ids] = np.arange(len(ids))
    top = rows[mesh.getElementsByType(2, 1)[1]].reshape(-1, 3)
    nodes = np.unique(top)
    a, b = top.ravel(), np.roll(top, 1, axis=1).ravel()
    edge = R * np.linalg.norm(xyz[a] - xyz[b], axis=1)
    h = np.bincount(a, weights=edge)[nodes] / np.bincount(a)[nodes]
    walls = np.unique(rows[np.concatenate([mesh.getElementsByType(2, k)[1] for k in range(3, 7)])])
    side = np.setdiff1d(walls, nodes)
    side = side[np.linalg.norm(xyz[side], axis=1) > 1 - 100 / R]
    ix = np.r_[nodes, side]
    ll = geographic(xyz[ix])
    hs = h[cKDTree(xyz[nodes]).query(xyz[side])[1]]
    height = terrain.heights(ll, np.r_[h, hs])
    radius = np.linalg.norm(xyz[ix], axis=1)
    np.testing.assert_allclose(radius[: len(nodes)], 1.0, atol=1e-9, rtol=0)
    taper = np.clip(1 - (1 - radius) * R / 100, 0, 1)
    xyz[ix] *= (1 + height * taper / (1000 * R * radius))[:, None]
    assert np.isfinite(xyz[ix]).all()
    mesh.setNodes(ids[ix], xyz[ix].ravel(), [])
    print(
        "Upper",
        len(nodes),
        "nodes, heights (m)",
        height.min(),
        height.max(),
        "sizes",
        np.percentile(h, [1, 50, 99]),
    )
    return xyz[nodes]


def optimise(report, *, target=0.21):
    # UW3 expects DMPlex vertex order. Keep the terrain and spherical base pinned.
    from underworld3.utilities.tetrahedral_smoothing import _smooth

    x, c, f = shell.arrays()
    fixed = np.zeros(len(x), bool)
    fixed[f] = True
    q = shell.quality(pv.UnstructuredGrid({10: c}, x))
    report["before_smoothing"] = dict(
        count=len(c), minimum=float(q.min()), failed=int((q <= 0.2).sum())
    )
    print(report["before_smoothing"], "fully constrained", int(fixed[c[q <= 0.2]].all(1).sum()))
    if q.min() <= 0.2:
        # At wall intersections a tetrahedron may have no interior vertex.
        # Permit radial spacing changes on side walls only for these cells.
        ids = mesh.getNodes()[0]
        radial = np.zeros(len(x), bool)
        radial[c[(q <= 0.2) & fixed[c].all(1)]] = True
        for tag in (1, 2):
            radial[np.isin(ids, mesh.getNodes(2, tag, True, False)[0])] = False
        new = _smooth(x, c[:, [1, 0, 2, 3]], q.copy(), fixed & ~radial, target)
        np.testing.assert_array_equal(x[fixed & ~radial], new[fixed & ~radial])
        if radial.any():
            ratio = np.linalg.norm(new[radial], axis=1) / np.linalg.norm(x[radial], axis=1)
            new[radial] = x[radial] * ratio[:, None]
        moved = np.any(new != x, axis=1)
        report["wall_nodes_slid_radially"] = int((radial & moved).sum())
        report["wall_max_slide_km"] = float(
            R * np.linalg.norm(new[radial] - x[radial], axis=1).max(initial=0)
        )
        mesh.setNodes(ids[moved], new[moved].ravel(), [])
        report["interior_nodes_moved"] = int((moved & ~fixed).sum())
        q = shell.quality(pv.UnstructuredGrid({10: c}, new))
        print("UW3 minimum", q.min(), "failures", (q <= 0.2).sum())
        assert q.min() > 0.2


def finish_volume(path, upper, report):
    # Reload just the physical elements, excluding standalone sizing points.
    gmsh.initialize([], readConfigFiles=False)
    try:
        opt("General.Terminal", 0)
        gmsh.open(str(path))
        optimise(report)
        actual = mesh.getNodesForPhysicalGroup(2, 2)[1].reshape(-1, 3)
        distances, match = cKDTree(upper).query(actual)
        assert len(np.unique(match)) == len(upper) == len(actual)
        report["max_terrain_motion_km"] = float(distances.max() * R)
        assert report["max_terrain_motion_km"] < 1e-7
        opt("Mesh.MshFileVersion", 4.1)
        opt("Mesh.Binary", 1)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def generate(path, terrain, report):
    try:
        shell.start_shell(corners=corners, depth_km=depth)
        shell.close_shell()
        trench = size_field(terrain)
        opt("Mesh.Algorithm3D", 1)
        opt("Mesh.Optimize", 0)
        opt("Mesh.OptimizeNetgen", 0)
        print("Triangulating the boundary")
        mesh.generate(2)
        upper = fit_terrain(terrain)
        _flip_creased_sphere_edges()
        print("Filling terrain shell")
        mesh.generate(3)
        opt("Mesh.OptimizeThreshold", 0.65)
        opt("Mesh.Binary", 1)
        mesh.optimize("")
        mesh.optimize("Netgen")
        gmsh.write(str(path))
    finally:
        gmsh.logger.stop()
        gmsh.finalize()
    finish_volume(path, upper, report)
    return trench


# %% Check the six labelled faces after UW3 has imported the saved Gmsh file.
def quality(grid):
    q = shell.quality(grid)
    grid.cell_data["scaled_jacobian"] = q
    return dict(count=len(q), minimum=float(q.min()), failed=int((q <= 0.2).sum()))


def load_mesh(path):
    print("Reading the spherical mesh in UW3", flush=True)
    return uw.discretisation.Mesh(
        str(path),
        simplex=True,
        degree=1,
        qdegree=2,
        boundaries=shell.Walls,
        coordinate_system_type=uw.coordinates.CoordinateSystemType.SPHERICAL,
        useRegions=True,
        useMultipleTags=True,
        markVertices=True,
    )


def reload_shell(path, report, *, check_edges=None, model=None):
    if model is None:
        model = load_mesh(path)
    dm = model.dm

    def group(name, value, height):
        lo, hi = dm.getHeightStratum(height)
        ids = dm.getStratumIS(name, value).getIndices().copy()
        return ids[(ids >= lo) & (ids < hi)]

    lo, hi = dm.getHeightStratum(0)
    np.testing.assert_array_equal(np.sort(group("Elements", 99999, 0)), np.arange(lo, hi))
    model.vtk(str(path.with_suffix(".vtu")))
    grid = pv.read(path.with_suffix(".vtu"))
    assert grid.n_cells == hi - lo and np.all(grid.celltypes == 10)
    assert len(np.unique(grid.cells_dict[10])) == grid.n_points
    skin = grid.extract_surface(algorithm="dataset_surface")
    assert skin.n_open_edges == 0 and skin.connectivity()["RegionId"].max() == 0
    report["volume"] = quality(grid)
    report["surface"] = quality(skin)
    print(report["volume"], report["surface"])
    assert report["surface"]["failed"] == report["volume"]["failed"] == 0
    v0, v1 = dm.getDepthStratum(0)
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    assert len(xyz) == v1 - v0 == grid.n_points
    labels = {}
    claimed = []
    for wall in shell.Walls:
        ids = group(wall.name, wall.value, 1)
        assert len(ids) and all(dm.getSupportSize(i) == 1 for i in ids)
        claimed.append(ids)
        labels[wall.name] = len(ids)
    all_ids = np.concatenate(claimed)
    assert len(all_ids) == len(np.unique(all_ids)) == skin.n_cells
    report["labels"] = {**labels, "Elements": grid.n_cells}

    def corners_of(i):
        vertices = dm.getTransitiveClosure(i)[0]
        return vertices[(vertices >= v0) & (vertices < v1)] - v0

    faces = np.array([corners_of(i) for i in all_ids])
    tags = np.repeat([w.value for w in shell.Walls], list(labels.values()))
    if check_edges is not None:
        check_edges(dm, xyz, faces[tags == shell.Walls.Upper.value])
    lower = xyz[np.unique(faces[tags == 1])]
    np.testing.assert_allclose(np.linalg.norm(lower, axis=1) * R, R - depth, atol=1.0e-6, rtol=0)
    ids, local = np.unique(faces[tags == 2], return_inverse=True)
    top = pv.PolyData.from_regular_faces(xyz[ids].copy(), local.reshape(-1, 3))
    report["upper"] = quality(top)
    # Compare all archived samples with the angular footprint, independent of elevation.
    errors = {}
    for name, ref in zip(("South", "East", "North", "West"), perimeter):
        edge = np.intersect1d(ids, faces[tags == shell.Walls[name].value])
        ll = geographic(xyz[edge])
        order = np.argsort((ll - ref[0]) @ (ref[-1] - ref[0]))
        chain = pv.lines_from_points(shell.points(*ll[order].T, np.zeros(len(ll))))
        guide = shell.points(*ref.T, np.zeros(len(ref)))
        _, projection = chain.find_closest_cell(guide, return_closest_point=True)
        errors[name] = float(np.linalg.norm(guide - projection, axis=1).max() * R)
    report["max_perimeter_error_km"] = errors
    assert max(errors.values()) < 1.0
    walls = pv.PolyData.from_regular_faces(xyz.copy(), faces[tags != 2]).clean()
    return grid, top, walls


# %% Compare surface triangles to the original 15 arc-second grid.
def assess(top, terrain, trench, report):
    def residuals(points):
        observed = terrain.sample(geographic(points))
        error = (np.linalg.norm(points, axis=1) - 1) * R * 1000 - observed
        assert np.isfinite(error).all()
        return error

    def summary(errors):
        p = np.percentile(np.abs(errors), [50, 95, 100])
        return dict(median=float(p[0]), p95=float(p[1]), maximum=float(p[2]))

    elev = (np.linalg.norm(top.points, axis=1) - 1) * R * 1000
    top.point_data["Elevation_m"] = elev
    top.point_data["Vertex_error_m"] = residuals(top.points)
    top.cell_data["Centre_error_m"] = residuals(top.cell_centers().points)
    report["elevation_range_m"] = [float(elev.min()), float(elev.max())]
    report["abs_vertex_error_m"] = summary(top["Vertex_error_m"])
    report["abs_centre_error_m"] = summary(top["Centre_error_m"])
    assert elev.min() < -5000 and elev.max() > 1000
    edges = top.extract_all_edges()
    lengths = edges.compute_cell_sizes()["Length"] * R
    close = cKDTree(trench).query(edges.cell_centers().points)[0] * R < 5.0
    report["surface_edge_km_p05_p50_p95"] = np.percentile(lengths, [5, 50, 95]).tolist()
    report["near_trench_edge_km_p05_p50_p95"] = np.percentile(lengths[close], [5, 50, 95]).tolist()
    print(report)


# %% Use the same sea-level break for each Model 1 view.
def relief_palette():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "relief",
        [
            (0, "#0a204e"),
            (0.15, "#104786"),
            (0.34, "#237db0"),
            (0.53, "#63bfc6"),
            (0.7139, "#cbecea"),
            (0.7143, "#346d54"),
            (0.76, "#94ae66"),
            (0.85, "#e6c17b"),
            (0.93, "#a45d39"),
            (1, "#fff6f1"),
        ],
        N=1024,
    )


# %% PyVista sections use the actual tetrahedra at true vertical scale.
def show(grid, top, walls):
    plot = pv.Plotter(shape="1|2", splitting_position=0.56, window_size=(3200, 1640), border=False)
    ink, muted, accent = "#103552", "#466278", "#ffaf36"

    def title(panel, heading, sub):
        plot.subplot(panel)
        h = 820 if panel else 1640
        plot.set_background("#f7f9fc")
        plot.add_text(heading, position=(44, h - 88), font_size=24, color=ink)
        plot.add_text(sub, position=(44, h - 145), font_size=15, color=muted)

    def camera(view, focus, up, scale):
        plot.camera_position = [focus + view, focus, up]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = scale / R
        plot.reset_camera_clipping_range()

    def radial(lon, lat=0):
        return shell.points(np.array([lon]), np.array([lat]), np.zeros(1))[0]

    z = np.array([0.0, 0.0, 1.0])
    section = grid.slice(normal=z, origin=(0, 0, 0))
    trace = top.slice(normal=z, origin=(0, 0, 0))
    title(0, "Sumatra   /   Model 1", "GEBCO 2026 terrain      Orange marks the equatorial section")
    plot.add_mesh(walls, color="#7996ac", show_edges=True, edge_color="#374f64", line_width=0.35)
    plot.add_mesh(
        top,
        scalars="Elevation_m",
        cmap=relief_palette(),
        clim=(-10000, 4000),
        n_colors=1400,
        lighting=False,
        scalar_bar_args=dict(
            title="Elevation (m)",
            width=0.78,
            height=0.068,
            position_x=0.11,
            position_y=0.024,
            n_labels=8,
            title_font_size=23,
            label_font_size=20,
            fmt="%.0f",
            color=ink,
        ),
    )
    overlay = plot.add_mesh(trace, color=accent, line_width=6, lighting=False)
    overlay.position = radial(112, -29) * 0.5 / R
    camera(radial(112, -29), radial(104, -1) * 0.92, z, 3450)
    title(
        1,
        "Equator   /   West to east",
        f"Base 1,000 km below sea level      {grid.n_cells:,} tetrahedra",
    )
    plot.add_mesh(
        section,
        color="#b1cede",
        show_edges=True,
        edge_color="#4b7289",
        line_width=0.45,
        lighting=False,
    )
    up = radial(104)
    camera(-z, up * (1 - 375 / R), up, 1370)
    title(2, "Sunda trench   /   97° E", "Equatorial mesh detail      True vertical scale")
    up = radial(97.13)
    focus = up * (1 - 16 / R)
    part = section.extract_cells(
        np.linalg.norm(section.cell_centers().points - focus, axis=1) < 120 / R
    )
    plot.add_mesh(
        part,
        color="#bee0eb",
        show_edges=True,
        edge_color="#234c66",
        line_width=1.15,
        lighting=False,
    )
    plot.add_mesh(trace, color="#ef791b", line_width=5, lighting=False)
    camera(-z, focus, up, 34)
    plot.show(screenshot=output / "view.png", auto_close=False)
    plot.trame.export_html(output / "view.html")
    plot.close()


# %% Save the mesh only after every element, wall and depth check passes.
def validate(path, terrain, trench, report):
    grid, top, walls = reload_shell(path, report)
    assess(top, terrain, trench, report)
    assert report["upper"]["failed"] == 0
    grid.save(output / "volume.vtu")
    top.save(output / "terrain.vtp")
    path.replace(output / "mesh.msh")
    (output / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return grid, top, walls


def metadata():
    return dict(
        gmsh=gmsh.__version__,
        source=str(source),
        corners_sw_se_ne_nw=corners.tolist(),
        reference_radius_km=R,
        bottom_radius_km=R - depth,
        depth_below_sea_level_km=depth,
        coordinate_unit="Earth radius",
        perimeter_samples=perimeter.shape[0] * perimeter.shape[1],
    )


def run():
    output.mkdir(parents=True, exist_ok=True)
    terrain = Terrain()
    report = metadata()
    with TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / "mesh.msh"
        trench = generate(path, terrain, report)
        return validate(path, terrain, trench, report)


if __name__ == "__main__":
    grid, terrain_surface, sides = run()

# %% Inspect the terrain and two equatorial sections.
if __name__ == "__main__":
    show(grid, terrain_surface, sides)

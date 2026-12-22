# %% [markdown]
# # Complete Sumatra Slab2 sheet in a regional spherical shell
# From the repo root run PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_slab2_full.py
# Gmsh and UW3 use Earth radii. Source depths, sizing and distances use km.

# %% Import the native depth grid and its matching published outline.
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile

import contourpy
import gmsh
import numpy as np
import pyvista as pv
from scipy import sparse as sp
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from underworld3.utilities.tetrahedral_smoothing import _loss, _signed_quality

try:
    import sumatra_dipping_surface as planar
except ModuleNotFoundError as exc:
    if exc.name != "sumatra_dipping_surface":
        raise
    from meshing_scripts import sumatra_dipping_surface as planar

shell, R = planar.shell, planar.R
m, mesh, occ = gmsh.model, gmsh.model.mesh, gmsh.model.occ
bounds = (87, 138, -16, 31)
depth_km = 1000
output = shell.OUT.parent / "slab2_full"
source = Path(
    "data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT/sum_slab2_dep_02.23.18.xyz"
)
x, y, z = np.loadtxt(source, delimiter=",", unpack=True)
i = np.isfinite(z)
x, y, d = x[i], y[i], -z[i]
xy = np.c_[x, y]
p = np.loadtxt(source.parents[1] / "Slab2Clips/sum_slab2_clp_02.23.18.csv")[:, :2]

# %% Use longitude and latitude as parameters. The eastern bend doubles back,
# so a single shallow-to-deep interval per latitude would bridge empty water.
low = np.array([91.0, -12.0])
span = np.array([43.0, 39.0])
a, r = np.radians([x, y])
xyz = (1 - d[:, None] / R) * np.c_[np.cos(a) * np.cos(r), np.sin(a) * np.cos(r), np.sin(r)]


# Fit a sparse bicubic surface. Only 16 basis functions act at each sample.
# Second differences regularise the extension beyond the data before trimming.
def fit(step=0.25):
    nu, nv = (span / step).astype(int) + 3

    def basis(t, n):
        knots = np.r_[np.zeros(3), np.linspace(0, 1, n - 2), np.ones(3)]
        return BSpline.design_matrix(t, knots, 3)

    u, v = (xy - low).T / span[:, None]
    U, V = basis(u, nu), basis(v, nv)
    indices = (V.indices.reshape(-1, 4, 1) * nu + U.indices.reshape(-1, 1, 4)).ravel()
    vals = (V.data.reshape(-1, 4, 1) * U.data.reshape(-1, 1, 4)).ravel()
    A = sp.csr_matrix((vals, indices, np.arange(len(x) + 1) * 16), shape=(len(x), nu * nv))

    def D(n):
        return sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))

    L = sp.vstack((sp.kron(D(nv), sp.eye(nu)), sp.kron(sp.eye(nv), D(nu))))
    Q = A.T @ A + 0.02 * (L.T @ L) + 1e-9 * sp.eye(A.shape[1])
    Q = Q.tocsc()
    P = spsolve(Q, A.T @ xyz)
    return P.reshape(nv, nu, 3)


# %% The two end cuts in the published outline separate the trench and deep rim.
# Trace the actual grid support to avoid crossing gaps in the clip polygon.
def outline(width=1.0):
    ij = np.rint((xy - xy.min(0)) * 20).astype(int) + 1
    A = np.zeros(ij.max(0) + 2)
    A[tuple(ij.T)] = 1
    lines = contourpy.contour_generator(z=A.T).lines(0.999)
    assert len(lines) == 1
    mask = (lines[0][:-1] - 1) * 0.05 + xy.min(0)
    cuts = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) > 2.5)
    east_end, north_end = cuts
    ends = cKDTree(mask).query(p[[0, east_end, east_end + 1, north_end]])[1]
    mask = np.roll(mask, -ends[0], axis=0)
    inds = np.r_[(ends - ends[0]) % len(mask), len(mask)]
    assert np.all(np.diff(inds) > 0)
    mask = np.vstack([mask, mask[0]])
    edges = []
    for start, end in zip(inds[:-1], inds[1:]):
        line = mask[start : end + 1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        S = np.linspace(0, s[-1], int(s[-1] / 0.09) + 1)
        arr = np.array([np.interp(S, s, v) for v in line.T]).T
        arr[1:-1] = gaussian_filter1d(arr, width, axis=0)[1:-1]
        if len(edges) == 2:
            # Compensate for inward smoothing on steep parts of the deep rim.
            normal = np.gradient(arr, axis=0)[:, ::-1] * [1, -1]
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            _, ix = cKDTree(arr).query(line)
            residual = np.sum((line - arr[ix]) * normal[ix], axis=1)
            delta = np.zeros(len(arr))
            np.maximum.at(delta, ix, residual)
            delta = gaussian_filter1d(maximum_filter1d(delta, size=3), 1)
            arr[1:-1] += normal[1:-1] * np.minimum(0.04, delta[1:-1, None]) * 0.92
        edges.append((arr - low) / span)
    return edges


# %% Trim the OpenCASCADE spline with a closed wire in parameter space.
def build(P):
    lines = outline()
    for i in range(3):
        occ.setMaxTag(i, 100)
    wires = []
    corners = [occ.addPoint(*s[0], 0) for s in lines]
    aux = []
    for i, s in enumerate(lines):
        ids = [occ.addPoint(*v, 0) for v in s[1:-1]]
        aux.extend(ids)
        wires.append(occ.addBSpline([corners[i], *ids, corners[(i + 1) % 4]]))
    wire = occ.addWire(wires, checkClosed=True)
    tags = [occ.addPoint(*point) for point in P.reshape(-1, 3)]
    nv, nu, _ = P.shape

    face = occ.addBSplineSurface(
        tags,
        nu,
        knotsU=np.linspace(0, 1, nu - 2),
        knotsV=np.linspace(0, 1, nv - 2),
        multiplicitiesU=[4] + [1] * (nu - 4) + [4],
        multiplicitiesV=[4] + [1] * (nv - 4) + [4],
        wireTags=[wire],
    )

    occ.remove([(1, k) for k in wires], recursive=True)
    occ.remove([(0, k) for k in tags + aux])
    occ.synchronize()

    edges = [e for _, e in m.getBoundary([(2, face)], oriented=False)]
    lengths = []
    for e in edges:
        samples = m.getValue(
            1, e, np.linspace(*m.getParametrizationBounds(1, e), 10001).ravel()
        ).reshape(-1, 3)
        dep = (1 - np.linalg.norm(samples, axis=1)) * R
        lengths.append(np.linalg.norm(np.diff(samples, axis=0), axis=1).sum() * R)
        assert 0 < dep.min() < dep.max() < 700
    assert len(edges) == 4 and lengths[0] > lengths[2] > max(lengths[1], lengths[3])
    return face, edges, lengths


# %% Embed one open face. Constrain spacing on the entire winding tip.
def setup():
    if d.max() >= depth_km:
        raise ValueError("The shell must extend below the deepest Slab2 sample.")
    shell.start_shell(bounds, depth_km=depth_km)
    shell.close_shell()
    face, edges, L = build(fit())
    tip = edges[2]
    mesh.embed(2, [face], 3, 1)
    m.addPhysicalGroup(2, [face], 7, name="DippingSurface")
    m.addPhysicalGroup(1, [tip], 8, name="SlabTip")
    mesh.setTransfiniteCurve(tip, int(L[2] / 2.36) + 2)
    # UW3 groups equal sizes into Gmsh Distance and Threshold fields.
    tip_samples = m.getValue(
        1, tip, np.linspace(*m.getParametrizationBounds(1, tip), 15001).ravel()
    ).reshape(-1, 3)
    jj = np.rint(xy * 20).astype(int)
    j = (d < 14) | ((jj % 2 == 0).all(1) & (d < 40)) | (jj % 3 == 0).all(1)
    X = shell.points(x[j], y[j], d[j])
    sizes = np.select(
        [d[j] < 5, d[j] < 8, d[j] < 12, d[j] < 18, d[j] < 28],
        [1.55, 2.2, 3.15, 4.8, 8.0],
        default=18.0,
    )
    # Refine both sides of the narrow gap between slab and outer sphere.
    shallow = d[j] < 40
    X = np.vstack([X, X[shallow] / np.linalg.norm(X[shallow], axis=1)[:, None]])
    sizes = np.r_[sizes, sizes[shallow]]
    m.geo.setMaxTag(0, 10000)
    shell._set_size_field(
        m.geo,
        np.vstack([tip_samples, X]),
        np.r_[np.full(len(tip_samples), 2.4), sizes] / R,
        270 / R,
        0.29,
    )
    return face, tip


# %% Penalise poor corners with the UW3 quality objective and a margin above 0.2.
# Keep the fitted slab and connectivity fixed throughout both automatic passes.
def smooth(X, c, f, q):
    fixed = np.zeros(len(X), bool)
    fixed[f] = True
    updated = X.copy()
    upper = fixed & (np.abs(np.linalg.norm(X, axis=1) - 1) < 1.0e-10)
    quality = q.copy()
    for slide in [False, True]:
        bad = quality <= 0.205
        if not bad.any():
            break
        # Interior motion first. When cells share an apex across a narrow
        # trench gap, also allow tangential motion on the outer sphere.
        targets = np.unique(c[bad])
        moving = targets[~fixed[targets] | (slide & upper[targets])]
        if not len(moving):
            continue
        sphere = upper[moving]
        ix = np.full(len(X), len(moving))
        ix[moving] = np.arange(len(moving))
        affected = np.flatnonzero((ix[c] != len(moving)).any(1))
        patch = c[affected]
        local = ix[patch]
        original = updated[patch]
        scale = np.full(len(moving) + 1, np.inf)
        np.minimum.at(scale, local, np.linalg.norm(np.ptp(original, axis=1), axis=1)[:, None])
        scale = scale[:-1, None]
        floor = np.full(len(patch), 0.212)

        def project(delta):
            delta = delta.reshape(-1, 3).copy()
            point = updated[moving[sphere]] + scale[sphere] * delta[sphere]
            norm = np.linalg.norm(point, axis=1, keepdims=True)
            unit = point / norm
            delta[sphere] = (unit - updated[moving[sphere]]) / scale[sphere]
            return delta, unit, norm

        def fun(x):
            delta, unit, norm = project(x)
            value, grad = _loss(delta.ravel(), original, scale, local, floor, 1e-6)
            g = grad.reshape(-1, 3)
            direction = g[sphere]
            g[sphere] = (direction - (direction * unit).sum(1, keepdims=True) * unit) / norm
            return value, g.ravel()

        result = minimize(
            fun,
            np.zeros(3 * len(moving)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 150, "ftol": 1e-13, "gtol": 1e-9, "maxcor": 5},
        )
        updated[moving] += scale * project(result.x)[0]
        quality[affected] = _signed_quality(updated[patch])
        print(f"Minimum scaled Jacobian {quality.min():.6f}, {(quality <= 0.2).sum()} failures")
    assert quality.min() > 0.2
    np.testing.assert_array_equal(updated[fixed & ~upper], X[fixed & ~upper])
    np.testing.assert_allclose(np.linalg.norm(updated[upper], axis=1), 1, rtol=0, atol=1e-10)
    return updated


def optimise(report):
    X, c, f = shell.arrays()
    q = shell.quality(pv.UnstructuredGrid({10: c}, X))
    report["native"] = dict(count=len(c), minimum=float(q.min()), failed=int((q <= 0.2).sum()))
    print("Gmsh", report["native"], flush=True)
    new = smooth(X, c, f, q)
    dx = R * np.linalg.norm(new - X, axis=1)
    moved = np.flatnonzero(dx > 0)
    tags = mesh.getNodes()[0]
    for k in moved:
        mesh.setNode(int(tags[k]), new[k], [])
    surface = np.unique(f)
    report.update(
        moved_nodes=len(moved),
        max_motion_km=float(dx.max()),
        outer_nodes_slid=int((dx[surface] > 0).sum()),
        max_slide_km=float(dx[surface].max()),
    )
    final, tets, tris = shell.arrays()
    assert np.array_equal(tets, c) and np.array_equal(f, tris) and np.array_equal(final, new)
    report["optimized"] = planar.measure(pv.UnstructuredGrid({10: tets}, final))
    report["all_triangles"] = planar.measure(pv.PolyData.from_regular_faces(final, tris))
    assert report["optimized"]["failed"] == report["all_triangles"]["failed"] == 0
    print("Optimised", report, flush=True)


def generate(path):
    try:
        face, tip = setup()
        print("Meshing the regional shell and complete Slab2 sheet", flush=True)
        shell.generate(1)
        gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.67)
        mesh.optimize("")
        assert (2, face) in mesh.getEmbedded(3, 1)
        report = dict(
            gmsh=gmsh.__version__,
            bounds_deg=bounds,
            depth_km=depth_km,
            patch_faces=len(mesh.getElementsByType(2, face)[0]),
            tip_edges=len(mesh.getElementsByType(1, tip)[0]),
        )
        optimise(report)
        log = "\n".join(gmsh.logger.get())
        assert "3D refinement terminated" in log and "Error:" not in log
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(path))
        path.with_suffix(".log").write_text(log)
        return report
    finally:
        gmsh.logger.stop()
        gmsh.finalize()


# %% The tip winds back on itself. Verify the actual labelled edge chain in PETSc.
def read_tip(dm, sheet, nodes, report):
    lo, hi = dm.getDepthStratum(1)
    ids = dm.getStratumIS("SlabTip", 8).getIndices().copy()
    edges = ids[(ids >= lo) & (ids < hi)]
    first, _ = dm.getDepthStratum(0)
    pairs = np.array([dm.getCone(i).copy() for i in edges]) - first
    assert len(edges) == report["tip_edges"]
    verts, local, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    assert (counts == 1).sum() == 2 and counts.max() == 2
    points = dm.getCoordinatesLocal().array.reshape(-1, 3)[verts].copy()
    lines = np.column_stack([np.full(len(edges), 2), local.reshape(-1, 2)])
    tip = pv.PolyData(points, lines=lines)
    assert tip.connectivity().cell_data["RegionId"].max() == 0
    triangles = nodes[sheet.regular_faces]
    links = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique, counts = np.unique(np.sort(links, axis=1), axis=0, return_counts=True)
    assert counts.max() == 2
    boundary = {tuple(e) for e in unique[counts == 1]}
    assert all(tuple(e) in boundary for e in np.sort(pairs, axis=1))
    for wall in shell.Walls:
        labels = dm.getStratumIS(wall.name, wall.value)
        assert not np.intersect1d(labels.getIndices(), nodes + first).size
    lengths = np.linalg.norm(np.diff(points[lines[:, 1:]], axis=1)[:, 0], axis=1) * R
    assert 0 < lengths.min() and lengths.max() <= 2.5
    depth = R * (1 - np.linalg.norm(points, axis=1))
    tip["DepthKm"] = depth
    report["labels"]["SlabTip"] = len(edges)
    report.update(
        max_tip_edge_km=float(lengths.max()),
        tip_length_km=float(lengths.sum()),
        tip_depth_range_km=[float(depth.min()), float(depth.max())],
    )
    return tip


def check_source(sheet, report):
    sheet = sheet.compute_normals(
        consistent_normals=True, point_normals=False, split_vertices=False
    )
    if sheet.cell_normals[0] @ sheet.points[sheet.regular_faces[0, 0]] < 0:
        sheet = sheet.flip_faces()
        del sheet.cell_data["Normals"]
        sheet = sheet.compute_normals(consistent_normals=False, point_normals=False)
    assert (
        np.einsum("ij,ij->i", sheet.cell_normals, sheet.points[sheet.regular_faces[:, 0]]) > 0
    ).all()
    sheet["DepthKm"] = R * (1 - np.linalg.norm(sheet.points, axis=1))
    _, closest = sheet.find_closest_cell(xyz, return_closest_point=True)
    errors = R * np.linalg.norm(xyz - closest, axis=1)
    report.update(
        source=str(source),
        source_samples=len(x),
        area_km2=sheet.area * R**2,
        sample_to_triangle_km=dict(
            median=float(np.median(errors)),
            p95=float(np.percentile(errors, 95)),
            maximum=float(errors.max()),
        ),
        largest_offset_lon_lat_deg=xy[errors.argmax()].tolist(),
    )
    return sheet


def validate(path, report):
    print("Reading the labelled Gmsh file through UW3", flush=True)
    model, grid, sheet, nodes = planar.read_interface(path, report)
    assert grid.n_cells == report["optimized"]["count"]
    radii = R * np.linalg.norm(grid.points, axis=1)
    inner, outer = float(radii.min()), float(radii.max())
    np.testing.assert_allclose([inner, outer], [R - depth_km, R], rtol=0, atol=1e-6)
    report.update(inner_radius_km=inner, outer_radius_km=outer)
    np.testing.assert_allclose(
        report["volume"]["minimum"], report["optimized"]["minimum"], atol=1e-10
    )
    tip = read_tip(model.dm, sheet, nodes, report)
    sheet = check_source(sheet, report)
    grid.save(output / "volume.vtu")
    sheet.save(output / "interface.vtp")
    tip.save(output / "tip.vtp")
    for src in [path, path.with_suffix(".log")]:
        copyfile(src, output / src.name)
    (output / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    return grid, sheet, tip


def run():
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "mesh.msh"
        report = generate(path)
        return validate(path, report)


if __name__ == "__main__":
    volume, surface, tip = run()


# %% Full footprint and two true-scale sections of the tetrahedral mesh.
def show(grid, sheet, tip):
    plot = pv.Plotter(shape="1|2", window_size=(3200, 1540), border=False)
    ink, blue, orange = "#173454", "#084dcb", "#ff6c1c"

    def panel(n, title, subtitle, height):
        plot.subplot(n)
        plot.set_background("#f7f9fc")
        plot.add_text(title, position=(40, height - 88), color=ink, font_size=22)
        plot.add_text(subtitle, position=(40, height - 140), color="#426489", font_size=14)

    def camera(eye, focus, vertical, scale):
        plot.camera_position = [focus + eye, focus, vertical]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = scale / R
        plot.reset_camera_clipping_range()

    def bar(title, height):
        return dict(
            title=title,
            title_font_size=21,
            width=0.68,
            height=height,
            position_x=0.16,
            position_y=0.018,
            label_font_size=19,
            n_labels=5,
            color=ink,
            fmt="%.2f" if height > 0.08 else "%.0f",
        )

    def frame(lon, lat):
        l, b = np.radians([lon, lat])
        up = np.array([np.cos(l) * np.cos(b), np.sin(l) * np.cos(b), np.sin(b)])
        east = np.array([-np.sin(l), np.cos(l), 0.0])
        return up, east, np.cross(up, east)

    up, east, north = frame(112, 7)
    panel(
        0,
        "Sumatra   /   Complete Slab2 surface",
        f"{len(x):,} source samples    |    {sheet.n_cells:,} triangles    |    Free tip in blue",
        1540,
    )
    plot.add_mesh(
        sheet,
        scalars="DepthKm",
        cmap="viridis_r",
        clim=(0, 680),
        lighting=False,
        scalar_bar_args=bar("Slab depth (km)", 0.063),
    )
    plot.add_mesh(
        sheet.contour(np.arange(100, 601, 100), scalars="DepthKm"),
        color="#273f58",
        line_width=2,
        lighting=False,
    )
    plot.add_mesh(tip, color=blue, line_width=8, lighting=False)
    camera(up, up, north, 2900)
    for col, lon, lat, depth, heading in [
        (1, 99, 0, 420, "Equator   /   West to east, upper 420 km"),
        (2, 115, -8, depth_km, f"115° E   /   South to north, full {depth_km:,} km"),
    ]:
        up, east, north = frame(lon, lat)
        eye = -north if col == 1 else east
        focus = up * (1 - depth / (2 * R))
        section = grid.slice(normal=eye, origin=focus)
        if depth < depth_km:
            section = section.clip(normal=up, origin=(1 - depth / R) * up, invert=False)
        trace = sheet.slice(normal=eye, origin=focus)
        end = tip.slice(normal=eye, origin=focus)
        plot.subplot(0)
        plot.add_mesh(trace, color=orange, line_width=7, lighting=False)
        plot.add_mesh(end, color=blue, point_size=17, render_points_as_spheres=True, lighting=False)
        panel(
            col,
            heading,
            (
                f"{grid.n_cells:,} tetrahedra    |    Minimum scaled Jacobian {grid['scaled_jacobian'].min():.4f}"
                if col == 1
                else "Orange traces the slab    |    Blue marks the free tip"
            ),
            770,
        )
        plot.add_mesh(
            section,
            scalars="scaled_jacobian",
            preference="cell",
            clim=(0.2, 1),
            cmap="viridis",
            show_edges=True,
            edge_color="#203555",
            lighting=False,
            line_width=0.45,
            show_scalar_bar=col == 2,
            scalar_bar_args=bar("Tetrahedron scaled Jacobian", 0.11),
        )
        # Offset only the display actors along the view axis to avoid coplanar flicker.
        line = plot.add_mesh(trace, color=orange, line_width=8, lighting=False)
        marker = plot.add_mesh(
            end, color=blue, point_size=18, render_points_as_spheres=True, lighting=False
        )
        line.position = marker.position = 0.02 * eye / R
        camera(eye, focus + up * depth * 0.045 / R, up, (0.79 if col == 1 else 0.87) * depth)
    plot.show(screenshot=output / "view.png", auto_close=False)
    plot.trame.export_html(output / "view.html")
    plot.close()


if __name__ == "__main__":
    show(volume, surface, tip)

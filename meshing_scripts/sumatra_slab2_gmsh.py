# %% [markdown]
# # A Sumatra Slab2 surface inside the regional spherical shell
# From the repository root run ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_slab2_gmsh.py
# Use complete trench-to-tip rows of the 2018 depth grid inside the 96–102° E shell.

# %% Imports and data
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import BSpline
from scipy.optimize import brentq

try:
    import sumatra_curved_slab as base
except ModuleNotFoundError as exc:
    if exc.name != "sumatra_curved_slab":
        raise
    from meshing_scripts import sumatra_curved_slab as base

gmsh, mesh, R = base.gmsh, base.mesh, base.R
output = base.output.parent / "slab2"
data = Path("data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT")
source = data / "sum_slab2_dep_02.23.18.xyz"
lon, lat, z = np.loadtxt(source, delimiter=",", unpack=True)
keep = np.isfinite(z) & (lat >= -0.4) & (lat <= 1.2)
lon, lat, depth = lon[keep], lat[keep], -z[keep]
assert 96 < lon.min() < lon.max() < 102 and depth.min() > 0
samples = base.shell.points(lon, lat, depth)
rows = np.unique(lat)
assert np.allclose(np.diff(rows), 0.05)


# %% Fit one bicubic surface to the native grid in Earth radii.
# Each row has a different width. Its last finite sample defines the deep edge.
# A small control net smooths the grid staircase while keeping both edges free.
def knots(n):
    return np.r_[np.zeros(3), np.linspace(0, 1, n - 2), np.ones(3)]


def basis(t, n):
    return BSpline.design_matrix(t, knots(n), 3).toarray()


def fit(nu=16, nv=9):
    u = np.empty_like(lon)
    for latitude in rows:
        ix = lat == latitude
        line = lon[ix]
        assert np.allclose(np.diff(line), 0.05)
        u[ix] = (line - line[0]) / np.ptp(line)
    v = (lat - lat.min()) / np.ptp(lat)
    design = (basis(v, nv)[:, :, None] * basis(u, nu)[:, None, :]).reshape(len(lon), -1)
    poles, _, rank, _ = np.linalg.lstsq(design, samples, rcond=None)
    assert rank == nu * nv
    return poles.reshape(nv, nu, 3), samples[u == 1]


poles, deep_edge = fit()
rim = BSpline(knots(len(poles)), poles[:, -1], 3)
limits = R * rim([0, 1])[:, 2]


# %% Use OpenCASCADE for the spline and the existing Gmsh kernel for the shell.
def build_surface():
    model = gmsh.model
    occ = model.occ
    for d in range(3):
        occ.setMaxTag(d, 100)  # Reserve lower tags for the spherical shell.
    tags = [occ.addPoint(*p) for p in poles.reshape(-1, 3)]
    face = occ.addBSplineSurface(tags, poles.shape[1])
    occ.synchronize()
    # Identify the deep curve by its endpoints, independent of CAD edge ordering.
    tips = []
    for _, edge in model.getBoundary([(2, face)], oriented=False):
        bounds = np.ravel(model.getParametrizationBounds(1, edge))
        ends = model.getValue(1, edge, bounds).reshape(2, 3)
        if np.allclose(ends[ends[:, 2].argsort()], rim([0, 1]), atol=1e-10, rtol=0):
            tips.append(edge)
    (tip,) = tips
    mesh.embed(2, [face], 3, 1)
    model.addPhysicalGroup(2, [face], 7, name="DippingSurface")
    model.addPhysicalGroup(1, [tip], 8, name="SlabTip")
    return face, tip


# %% Verify the fitted rim independently at every imported tip vertex.
def tip_curve(north_km):
    t = [brentq(lambda v: R * rim(v)[2] - y, 0, 1) for y in np.clip(north_km, *limits)]
    return R * rim(t)


def distances(points, surface):
    _, closest = surface.find_closest_cell(points, return_closest_point=True)
    return R * np.linalg.norm(closest - points, axis=1)


def summary(errors):
    return dict(
        median=float(np.median(errors)),
        p95=float(np.percentile(errors, 95)),
        maximum=float(errors.max()),
    )


def check_surface(sheet, report):
    # Orient the exported triangles consistently. Keep all imported nodes and faces.
    oriented = sheet.compute_normals(
        consistent_normals=True, point_normals=False, split_vertices=False
    )
    np.testing.assert_array_equal(sheet.points, oriented.points)
    np.testing.assert_array_equal(
        np.sort(sheet.regular_faces, axis=1), np.sort(oriented.regular_faces, axis=1)
    )
    if oriented.cell_normals[0] @ base.up < 0:
        oriented = oriented.flip_faces()
    del oriented.cell_data["Normals"]
    oriented = oriented.compute_normals(consistent_normals=False, point_normals=False)
    assert np.all(oriented.cell_normals @ base.up > 0)
    oriented["DepthKm"] = R * (1 - np.linalg.norm(oriented.points, axis=1))
    errors = distances(samples, oriented)
    worst = errors.argmax()
    report.update(
        source=str(source),
        source_samples=len(samples),
        latitude_deg=[float(rows.min()), float(rows.max())],
        grid_spacing_deg=0.05,
        control_net=list(poles.shape[:2]),
        area_km2=oriented.area * R**2,
        sample_to_triangle_km=summary(errors),
        largest_offset_lon_lat_deg=[float(lon[worst]), float(lat[worst])],
    )
    return oriented


def check_tip(tip, report):
    report["deep_edge_samples"] = len(deep_edge)
    report["deep_edge_to_tip_km"] = summary(distances(deep_edge, tip))


# %% Run the same Delaunay and native optimisation workflow with a wider fine band.
def build():
    grid, sheet, tip = base.run(
        folder=output,
        geometry=build_surface,
        shape_check=check_surface,
        tip_curve=tip_curve,
        north_limits=limits,
        tip_check=check_tip,
        surface_band=(8, 18),
        rate=0.15,
        growth=0.20,
        threshold=0.70,
    )
    return grid, sheet, tip


if __name__ == "__main__":
    volume, surface, tip = build()


# %% View the imported triangles, source edge samples and the equatorial section.
def show(grid, sheet, tip):
    plot = pv.Plotter(shape=(1, 3), window_size=(3000, 1024), border=False)
    up, north, east = base.up, base.north, base.east
    blue, ink, orange = "#0042bc", "#14324c", "#ff782b"
    cut = (1 - 400 / R) * up
    focus = (1 - 200 / R) * up

    def panel(col, title, detail):
        plot.subplot(0, col)
        plot.set_background("#f7f9fc")
        plot.add_text(title, position=(36, 920), font_size=21, color=ink)
        plot.add_text(detail, position=(36, 864), font_size=13, color="#456581")

    def camera(eye, target, height, vertical=up):
        plot.camera_position = [target + eye, target, vertical]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = height / R
        plot.reset_camera_clipping_range()

    def bar(title):
        return dict(
            title=title,
            title_font_size=21,
            width=0.7,
            height=0.085,
            position_x=0.15,
            position_y=0.025,
            label_font_size=20,
            n_labels=5,
            color=ink,
            fmt="%.1f",
        )

    panel(0, "Sumatra   /   Slab2", f"{sheet.n_cells:,} embedded triangles    |    Upper 400 km")
    skin = grid.extract_surface(algorithm="dataset_surface")
    centres = skin.cell_centers().points * R
    walls = skin.extract_cells((centres @ north > 190) | (centres @ east < -300)).clip(
        normal=up, origin=cut, invert=False
    )
    plot.add_mesh(walls, color="#e1ecf2", show_edges=True, edge_color="#a1bbc9", lighting=False)
    plot.add_mesh(sheet, color="#ff995a", show_edges=True, edge_color="#883818", lighting=False)
    plot.add_mesh(tip, color=blue, line_width=10, lighting=False)
    plot.add_text(
        "Blue shows the free tip    /    2.5 km target", position=(36, 55), font_size=13, color=ink
    )
    camera(east - 0.18 * north + 0.68 * up, focus + 45 * up / R, 530)

    panel(1, "Plan view   /   North up", f"{len(samples):,} depth samples    |    0.4° S to 1.2° N")
    plot.add_mesh(
        sheet,
        scalars="DepthKm",
        cmap="viridis_r",
        clim=(0, 280),
        lighting=False,
        scalar_bar_args=bar("Slab depth (km)"),
    )
    plot.add_mesh(sheet.contour(np.arange(50, 260, 50), scalars="DepthKm"), color=ink, line_width=2)
    plot.add_mesh(tip, color=blue, line_width=8, lighting=False)
    plot.add_points(deep_edge, color="#e63c12", point_size=13, lighting=False)
    plot.add_text(
        "Red dots mark the last Slab2 sample in each row",
        position=(36, 158),
        font_size=13,
        color=ink,
    )
    frame = sheet.points @ np.array([east, north, up]).T
    midpoint = (frame.min(axis=0) + frame.max(axis=0)) / 2
    camera(up, midpoint @ np.array([east, north, up]), 380, north)

    panel(
        2,
        "Equator   /   West to east",
        f"{grid.n_cells:,} tetrahedra    |    Minimum scaled Jacobian {grid['scaled_jacobian'].min():.4f}",
    )
    section = grid.slice(normal=north, origin=focus).clip(normal=up, origin=cut, invert=False)
    plot.add_mesh(
        section,
        scalars="scaled_jacobian",
        preference="cell",
        clim=(0.2, 1),
        cmap="viridis",
        show_edges=True,
        edge_color="#233446",
        line_width=0.45,
        lighting=False,
        scalar_bar_args=bar("Tetrahedron scaled Jacobian"),
    )
    plot.add_mesh(
        sheet.slice(normal=north, origin=focus), color=orange, line_width=8, lighting=False
    )
    plot.add_mesh(
        tip.slice(normal=north, origin=focus),
        color=blue,
        point_size=20,
        render_points_as_spheres=True,
        lighting=False,
    )
    camera(-north, focus, 385)
    plot.show(screenshot=output / "view.png", auto_close=False)
    plot.trame.export_html(output / "view.html")
    plot.close()


if __name__ == "__main__":
    show(volume, surface, tip)

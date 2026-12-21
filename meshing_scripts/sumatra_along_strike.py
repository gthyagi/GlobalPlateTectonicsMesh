# %% [markdown]
# # Sumatra shell with an along-strike bend and a variable-depth free tip
# From the repo root run ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_along_strike.py
# This synthetic surface uses the same spherical domain and labels as the circular slab.

# %% Imports
import numpy as np
import pyvista as pv

try:
    import sumatra_curved_slab as base
except ModuleNotFoundError as exc:
    if exc.name != "sumatra_curved_slab":
        raise
    from meshing_scripts import sumatra_curved_slab as base

output = base.output.parent / "along_strike"
R, geo, mesh, gmsh = base.R, base.geo, base.mesh, base.gmsh
up, north, east, axis = base.up, base.north, base.east, base.axis
start, end, radius = base.start, base.end, base.radius

# %% u runs down the slab from 0 to 1. t runs south to north from -1 to 1.
# Bow the slab 40 km west at mid-strike. Add a 30 km south-to-north depth
# difference and a 70 km central depression that grows towards the free tip.
bow, sag = 40.0, 70.0


def origin(t):
    return axis + 120 * t * north + (30 - 15 * t) * up


def point(u, t):
    arc = radius * base.radial(start + (end - start) * u)
    return (origin(t) + arc - (1 - t * t) * (bow * east + sag * u * up)) / R


def tip_curve(y):
    return np.array([R * point(1, t) for t in y / 120])


# %% Gmsh fills the two circular sides and two quadratic Bézier edges.
# Only the lower curve is labelled SlabTip. All four edges are internal.
def build_surface():
    sides = []
    for t in (-1, 1):
        anchor = geo.addPoint(*(origin(t) / R))
        a, b = [geo.addPoint(*point(u, t)) for u in (0, 1)]
        sides.append((a, b, geo.addCircleArc(a, anchor, b)))
    (a, b, first), (d, c, last) = sides

    def bend(u, i, j):
        control = 2 * point(u, 0) - 0.5 * (point(u, -1) + point(u, 1))
        return geo.addBezier([i, geo.addPoint(*control), j])

    tip = bend(1, b, c)
    shallow = bend(0, a, d)
    loop = geo.addCurveLoop([first, tip, -last, -shallow])
    face = geo.addSurfaceFilling([loop])
    geo.synchronize()
    mesh.embed(2, [face], 3, 1)
    gmsh.model.addPhysicalGroup(2, [face], 7, name="DippingSurface")
    gmsh.model.addPhysicalGroup(1, [tip], 8, name="SlabTip")
    return face, tip


# %% Invert the analytical coordinates at the imported vertices. Check the
# parameter triangles cover the full rectangle without reversing orientation.
def check_surface(sheet, report):
    offsets = sheet.points * R - axis
    t = offsets @ north / 120
    angle = np.arcsin((offsets @ east + bow * (1 - t * t)) / radius)
    u = (angle - start) / (end - start)
    np.testing.assert_allclose(
        [u.min(), u.max(), t.min(), t.max()], [0, 1, -1, 1], atol=1.0e-9, rtol=0
    )
    exact = np.array([point(i, j) for i, j in zip(u, t)])
    error = float(np.linalg.norm(sheet.points - exact, axis=1).max() * R)
    assert error < 1e-6
    # DMPlex stores each face in a local ordering. Make the VTP winding
    # consistent without changing any vertex or any triangle's membership.
    oriented = sheet.compute_normals(
        consistent_normals=True, split_vertices=False, point_normals=False
    )
    np.testing.assert_array_equal(sheet.points, oriented.points)
    np.testing.assert_array_equal(
        np.sort(sheet.regular_faces, axis=1), np.sort(oriented.regular_faces, axis=1)
    )
    sheet = oriented
    faces = sheet.regular_faces
    a, b, c = np.column_stack([u, t])[faces].transpose(1, 0, 2)
    signed = np.linalg.det(np.stack([b - a, c - a], axis=1))
    assert np.all(signed * signed[0] > 0)
    np.testing.assert_allclose(np.abs(signed).sum() / 2, 2, atol=1.0e-8, rtol=0)

    # Bound linear interpolation error from the second derivatives in u,t.
    # Each barycentric variance is at most one quarter of the squared span.
    du = np.ptp(u[faces], axis=1)
    dt = np.ptp(t[faces], axis=1)
    bound = (
        radius * (end - start) ** 2 * du**2 + 4 * sag * du * dt + 2 * np.hypot(bow, sag) * dt**2
    ) / 8
    assert error + bound.max() < 1
    if signed[0] < 0:
        sheet = sheet.flip_faces()
    del sheet.cell_data["Normals"]
    sheet = sheet.compute_normals(point_normals=False, consistent_normals=False)
    assert np.all(sheet.cell_normals @ up > 0)
    sheet.point_data["DepthKm"] = R * (1 - np.linalg.norm(sheet.points, axis=1))
    sheet.point_data["NorthKm"] = 120 * t
    report.update(
        area_km2=sheet.area * R**2,
        max_vertex_error_km=error,
        facet_error_bound_km=float(error + bound.max()),
        westward_bow_km=bow,
        tip_sag_km=sag,
    )
    return sheet


# %% Delaunay with distance fields and Gmsh's native tetrahedral optimiser.
def build():
    return base.run(
        folder=output,
        geometry=build_surface,
        shape_check=check_surface,
        tip_curve=tip_curve,
        rate=0.15,
        growth=0.22,
        threshold=0.65,
    )


if __name__ == "__main__":
    volume, surface, tip = build()


# %% Upper 500 km, along-strike depth, and the equatorial cut at true proportions.
def show(grid, sheet, rim):
    plot = pv.Plotter(shape=(1, 3), window_size=(2880, 1024), border=False)
    ink, orange, blue = "#14324c", "#f86c19", "#0042bc"
    origin = base.centre / R
    cut = (R - 500) * up / R
    depths = rim["DepthKm"]

    def panel(col, title, detail):
        plot.subplot(0, col)
        plot.set_background("#f7f9fc")
        plot.add_text(title, position=(38, 921), font_size=21, color=ink)
        plot.add_text(detail, position=(38, 864), font_size=13, color="#456581")

    def camera(direction, focus, scale):
        plot.camera_position = [focus + direction, focus, up]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = scale / R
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

    panel(
        0,
        "Sumatra   /   Curved slab",
        f"{sheet.n_cells:,} interface triangles    |    40 km westward bend",
    )
    skin = grid.extract_surface(algorithm="dataset_surface")
    centres = skin.cell_centers().points * R
    walls = skin.extract_cells((centres @ north > 180) | (centres @ east < -295)).clip(
        normal=up, origin=cut, invert=False
    )
    plot.add_mesh(walls, color="#e1ecf2", show_edges=True, edge_color="#a1bbc9", lighting=False)
    plot.add_mesh(sheet, color="#ff995a", show_edges=True, edge_color="#883818", lighting=False)
    plot.add_mesh(rim, color=blue, line_width=9, lighting=False)
    plot.add_text(
        "Upper 500 km    /    Free tip shown in blue", position=(38, 55), font_size=13, color=ink
    )
    camera(0.85 * east - 0.75 * north + 0.24 * up, origin + 10 * up / R, 508)

    panel(
        1,
        "Along strike   /   South to north",
        f"Tip depth    {depths.min():.1f} to {depths.max():.1f} km",
    )
    plot.add_mesh(
        sheet,
        scalars="DepthKm",
        cmap="viridis_r",
        clim=(100, 440),
        lighting=False,
        scalar_bar_args=bar("Slab depth (km)"),
    )
    contours = sheet.contour(isosurfaces=np.arange(150, 421, 50), scalars="DepthKm")
    plot.add_mesh(contours, color="#16394d", line_width=2, lighting=False)
    plot.add_mesh(rim, color=blue, line_width=9, lighting=False)
    camera(east, (R - 275) * up / R, 255)

    panel(
        2,
        "Equator   /   West to east",
        f"{grid.n_cells:,} tetrahedra    |    Minimum scaled Jacobian {grid['scaled_jacobian'].min():.4f}",
    )
    section = grid.slice(normal=north, origin=origin).clip(normal=up, origin=cut, invert=False)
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
        sheet.slice(normal=north, origin=origin), color=orange, line_width=7, lighting=False
    )
    plot.add_mesh(
        rim.slice(normal=north, origin=origin),
        color=blue,
        point_size=20,
        render_points_as_spheres=True,
        lighting=False,
    )
    camera(-north, origin, 418)
    plot.show(screenshot=output / "view.png", auto_close=False)
    plot.trame.export_html(output / "view.html")
    plot.close()


if __name__ == "__main__":
    show(volume, surface, tip)

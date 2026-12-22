# %% [markdown]
# # Sumatra Model 1 — sediment and crust in the HWR-2 mesh
# Run from the repo root with the UW3 amr-dev environment and Gmsh 5.
# PYVISTA_OFF_SCREEN=true ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_crust.py
# Use mesh, fields = load_model() to get the UW3 P0 volume fractions.

# %% Geometry and layer definitions
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyvista as pv
import stripy
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree

try:
    import sumatra_model1_hwr2 as hwr
except ModuleNotFoundError:
    from meshing_scripts import sumatra_model1_hwr2 as hwr

terrain = hwr.bases.terrain
R = hwr.R
source = hwr.output
output = source.parent / "model1_crust"
archive = terrain.archive.parents[2] / "compute_residual_topography/crust1.0"
plates = {2: "Oceanic", 3: "UpperPlate"}
names = ("OceanicCrust", "UpperPlateCrust", "Sediment")


# CRUST1.0 uses cell centres and positive-up boundary elevations, in km.
# https://igppweb.ucsd.edu/~gabi/crust1.html
def crust1():
    raw = np.loadtxt(archive / "crust1.bnds").reshape(180, 360, 9)
    sed = raw[:, :, 2] - raw[:, :, 5]
    crystal = raw[:, :, 5] - raw[:, :, 8]
    lon, lat = np.meshgrid(np.arange(-179.5, 180), np.arange(89.5, -90, -1))
    # The archived total crust file includes ice. Exclude it from our solid column.
    for name, expected in [("sedthk", sed), ("crsthk", raw[:, :, 1] - raw[:, :, 8])]:
        a = np.loadtxt(archive / (name + ".xyz"))
        np.testing.assert_allclose(
            a, np.column_stack([lon.ravel(), lat.ravel(), expected.ravel()]), atol=1e-10
        )
    return lon, lat, sed, crystal


# %% One spherical triangulation per plate. Fill the grid around each margin
# with the closest same-plate sample so the fit never borrows across the trench.
def plate_grid(lon, lat, valid, withheld=None):
    train = valid.copy()
    if withheld is not None:
        axis, fold = withheld
        train &= np.indices(valid.shape)[axis] % 5 != fold
    rng = np.random.default_rng(42)
    ids = rng.permutation(np.flatnonzero(train))
    sites = stripy.sTriangulation(np.radians(lon.flat[ids]), np.radians(lat.flat[ids]), tree=True)
    west, south = terrain.corners.min(0) - 3
    east, north = terrain.corners.max(0) + 3
    region = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
    if withheld is not None:
        region &= np.indices(valid.shape)[axis] % 5 != fold
    grid = rng.permutation(np.flatnonzero(region))
    x, y = np.radians(lon.flat[grid]), np.radians(lat.flat[grid])
    # Keep observed cells exact. Only query distances for missing profiles.
    missing = ~train.flat[grid]
    distance, nearest = sites.nearest_vertices(x[missing], y[missing])
    assert np.isfinite(distance).all()
    source_ids = grid.copy()
    source_ids[missing] = ids[nearest.ravel()]
    assert train.flat[source_ids].all()
    return stripy.sTriangulation(x, y), source_ids


def interpolate(mesh, data, query, **kwargs):
    v, status = mesh.interpolate(*np.radians(query).T, data, **kwargs)
    if np.any(status != 0) or not np.isfinite(v).all():
        raise ValueError(
            f"stripy interpolation failed or extrapolated: {np.unique(status,return_counts=True)}"
        )
    return v


# %% Interpolate the coarse thicknesses independently on each side of the trench.
def horizons(g, mat, folder):
    top = pv.read(hwr.bases.b.output / "terrain.vtp")
    xy = terrain.geographic(g.points)
    distance, ids = cKDTree(g.points).query(top.points)
    assert not distance.any()
    faces = ids[top.regular_faces]
    # Use the actual top triangles to locate each CRUST1 column and the local terrain.
    tri = Triangulation(*xy[ids].T, triangles=top.regular_faces.copy())
    find = tri.get_trifinder()
    rock = R * (1 - np.linalg.norm(g.points, axis=1))
    # Intersect each radial column with its existing terrain facet. Keep the
    # Gmsh surface connectivity, including the prescribed plate edges.
    face = find(*xy.T)
    missing = face < 0
    if missing.any():
        inside = xy[missing] + 1.0e-8 * (xy[ids].mean(0) - xy[missing])
        face[missing] = find(*inside.T)
    assert (face >= 0).all()
    a, b, c = top.points[top.regular_faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    direction = g.points / np.linalg.norm(g.points, axis=1)[:, None]
    radius = np.sum(normal * a, axis=1)[face] / np.sum(normal[face] * direction, axis=1)
    depth = rock + R * (radius - 1)
    depth[ids] = 0.0
    # Identify terrain material from the incident tetrahedron. Interior faces occur twice.
    skin = g.extract_surface(algorithm="dataset_surface")
    ext = skin["vtkOriginalPointIds"][skin.regular_faces]

    def key(f):
        a, b, c = np.sort(f.astype(np.int64), axis=1).T
        return (a * len(xy) + b) * len(xy) + c

    order = np.argsort(key(ext))
    row = order[np.searchsorted(key(ext)[order], key(faces))]
    assert np.array_equal(key(ext[row]), key(faces))
    owner = mat[skin["vtkOriginalCellIds"][row]]
    assert np.isin(owner, [2, 3, 4]).all()
    lon, lat, sed, crystal = crust1()
    locate = find(lon, lat)
    stats = {}
    values = {"points": g.points, "depth": depth}
    maps = []
    for k, name in plates.items():
        valid = (locate >= 0) & (owner[locate] == k)
        assert valid.any() and (sed[valid] >= 0).all() and (crystal[valid] > 0).all()
        sphere, samples = plate_grid(lon, lat, valid)
        # Linear interpolation preserves non-negative layer thicknesses.
        s, c = (interpolate(sphere, field.flat[samples], xy, order=1) for field in (sed, crystal))
        assert (s >= 0).all() and (c > 0).all()
        values[name] = np.stack([s, s + c])
        surface = pv.PolyData.from_regular_faces(g.points, faces[owner == k]).clean()
        d, ix = cKDTree(g.points).query(surface.points)
        assert not d.any()
        surface.cell_data["PlateID"] = np.full(surface.n_cells, k, np.uint8)
        for field, v in [
            ("Sediment_km", s),
            ("Crystalline_km", c),
            ("SolidColumn_km", s + c),
            ("MohoTargetDepth_km", s + c + rock),
        ]:
            surface.point_data[field] = v[ix]
        maps.append(surface)
        stats[name] = dict(source_cells=int(valid.sum()), triangles=surface.n_cells)
        print(name, stats[name], np.percentile(c[ix], [0, 50, 100]))
    pv.merge(maps, merge_points=False).save(folder / "thickness.vtp")
    np.savez_compressed(folder / "layers.npz", **values)
    return values, stats


# %% Integrate a linear interface through each tetrahedron without changing its shape.
def positive_fraction(signed):
    """Volume on the positive side, using the four signed vertex values per cell."""
    out = np.zeros(len(signed))
    count = (signed > 0).sum(1)
    out[count == 4] = 1
    for n in (1, 2, 3):
        mask = count == n
        # For a single positive corner, multiply the three incident edge ratios.
        if n != 2:
            v = np.sort(signed[mask] if n == 1 else -signed[mask], axis=1)
            p = v[:, 3:]
            r = np.divide(p, p - v[:, :3], out=np.zeros_like(v[:, :3]), where=p != v[:, :3])
            frac = r.prod(1)
            out[mask] = frac if n == 1 else 1 - frac
        else:
            # Two positive vertices bound a triangular prism. Sum three tet volumes.
            c, d, a, b = np.sort(signed[mask], axis=1).T
            ac, ad, bc, bd = a / (a - c), a / (a - d), b / (b - c), b / (b - d)
            out[mask] = ac * ad + (1 - ac) * bc * ad + (1 - ad) * bc * bd
    return out.clip(0, 1)


def fractions(t, mat, values):
    result = {n: np.zeros(len(t)) for n in names}
    for k, name in plates.items():
        rows = np.flatnonzero(mat == k)
        ds, dm = values[name] - values["depth"]
        for i in range(0, len(rows), 100000):
            r = rows[i : i + 100000]
            cover = positive_fraction(ds[t[r]])
            solid = positive_fraction(dm[t[r]])
            assert np.all(solid >= cover - 1e-12)
            result["Sediment"][r] = cover
            result[name + "Crust"][r] = np.maximum(0.0, solid - cover)
    assert np.max(sum(result.values())) <= 1 + 1e-12
    return result


# %% Recreate the same fractions in UW3's native cell order.
def attach(mesh, folder):
    from underworld3.utilities.place_surface import _tet_vertices
    import underworld3 as uw

    with np.load(folder / "layers.npz") as a:
        xyz = mesh.dm.getCoordinatesLocal().array.reshape(-1, 3)
        dist, idx = cKDTree(a["points"]).query(xyz)
        assert not dist.any() and len(np.unique(idx)) == len(a["points"])
        t = idx[_tet_vertices(mesh.dm)].astype(np.int32)
        mat = np.zeros(len(t), np.uint8)
        for k, name in hwr.plates.materials.items():
            sel = mesh.cells_labelled(name, 70 + k)
            assert sel.any() and not mat[sel].any()
            mat[sel] = k
        assert mat.all()
        print("UW3 material counts", np.bincount(mat))
        f = fractions(t, mat, a)
    del t, mat
    fields = {
        n: uw.discretisation.MeshVariable(n, mesh, 1, degree=0, continuous=False) for n in names
    }
    for n, var in fields.items():
        var.array[:, 0, 0] = f[n]
        np.testing.assert_allclose(var.array[:, 0, 0], f[n], atol=1.0e-12)
        print("UW3", n, float(f[n].sum()), flush=True)
    return fields


def load_model():
    mesh = hwr.load_model()
    return mesh, attach(mesh, output)


def verify(mesh, fields):
    report = json.loads((source / "quality.json").read_text())
    dm = mesh.dm
    lo, hi = dm.getDepthStratum(1)
    # Check every physical line, including edges with multiple memberships.
    _, info = hwr.bases.b.network()
    groups = hwr.bases.b.line_groups(info)
    for tag, (name, _) in groups.items():
        a = dm.getStratumIS(name, tag).getIndices().copy()
        assert ((a >= lo) & (a < hi)).sum() == report["curve_labels"][name]
    stats = {}
    for n, var in fields.items():
        a = np.asarray(var.array[:, 0, 0])
        stats[n] = dict(sum=float(a.sum()), nonzero=int((a > 1e-10).sum()))
    return dict(
        curve_groups=len(groups), edge_count=report["curve_labels"]["PlateBoundaries"], fields=stats
    )


# %% Check the subcell calculation independently with PyVista's tetrahedron clipper.
def check_fraction():
    signed = np.random.default_rng(11).uniform(-1, 1, (2000, 4))
    signed[:5] = [[1, 1, -1, -1], [1, -1, -1, -1], [0, 1, -1, -1], [1, 1, 1, 0], [1, 0, 0, 0]]
    cells = np.arange(signed.size).reshape(-1, 4)
    x = np.tile(np.vstack([np.zeros(3), np.eye(3)]), (len(signed), 1))
    x[:, 0] += np.repeat(2 * np.arange(len(signed)), 4)
    test = pv.UnstructuredGrid({10: cells}, x)
    test.point_data["d"] = signed.ravel()
    test.cell_data["id"] = np.arange(len(signed))
    cut = test.clip_scalar(scalars="d", value=0, invert=False).triangulate()
    volumes = cut.compute_cell_sizes(length=False, area=False)["Volume"]
    ref = np.bincount(cut["id"], weights=6 * abs(volumes), minlength=len(signed))
    error = abs(ref - positive_fraction(signed))
    print("Clip check", error.max(), ref[:5], positive_fraction(signed[:5]))
    assert error.max() < 1.0e-6
    return float(error.max())


def interfaces(g, mat, values, folder, report):
    # Contour only within the parent material. At the thin forearc edge the
    # crust ends on the plate contact wherever the Moho would lie below it.
    t = g.cells_dict[10]
    cuts = {"basement": [], "moho": []}
    for k, name in plates.items():
        for key, level in zip(cuts, values[name]):
            signed = level - values["depth"]
            rows = t[mat == k]
            side = signed[rows] > 0
            crossed = rows[side.any(1) & ~side.all(1)]
            part = pv.UnstructuredGrid({10: crossed}, g.points)
            part.point_data["distance"] = signed
            part.point_data["DepthBelowTerrain_km"] = values["depth"]
            part.point_data["CrystallineTarget_km"] = values[name][1] - values[name][0]
            cut = part.contour([0.0], scalars="distance")
            del cut.point_data["distance"]
            cut.point_data["DepthBelowSeaLevel_km"] = (1 - np.linalg.norm(cut.points, axis=1)) * R
            cut.cell_data["PlateID"] = np.full(cut.n_cells, k, np.uint8)
            assert cut.n_cells > 0 and np.isfinite(cut.points).all()
            report[name][key + "_triangles"] = cut.n_cells
            cuts[key].append(cut)
    for key, parts in cuts.items():
        merged = pv.merge(parts, merge_points=False)
        merged.set_active_scalars("PlateID", preference="cell")
        merged.save(folder / (key + ".vtp"))


def measure(folder, report):
    # A thin forearc can end above the target Moho. Measure the space available
    # inside the actual plate on independent, area-weighted vertical profiles.
    skin = pv.read(folder / "thickness.vtp")
    base = pv.read(source / "interfaces.vtp")
    faces = skin.regular_faces
    area = skin.compute_cell_sizes(length=False, volume=False)["Area"] * R**2
    rng = np.random.default_rng(2026)
    for k, name in plates.items():
        sel = skin.cell_data["PlateID"] == k
        w = area[sel]
        geo = faces[sel]
        stats = report[name]
        stats["surface_area_km2"] = float(w.sum())
        for field in ["Crystalline_km", "Sediment_km", "SolidColumn_km"]:
            v = skin[field][geo].mean(1)
            order = np.argsort(v)
            cw = np.cumsum(w[order]) / w.sum()
            stats[field + "_target_p05_p50_p95"] = np.interp(
                [0.05, 0.5, 0.95], cw, v[order]
            ).tolist()
        use = [12, 23, 24] if k == 2 else [13, 23, 34]
        boundary = pv.PolyData.from_regular_faces(
            base.points, base.regular_faces[np.isin(base["InterfaceID"], use)]
        ).clean()
        sample = geo[rng.choice(len(geo), 4000, p=w / w.sum())]
        starts = skin.points[sample].mean(1)
        h = np.full(len(sample), np.nan)
        for i, v in enumerate(starts):
            hit, _ = boundary.ray_trace(v, v * 0.96, first_point=True)
            if len(hit):
                h[i] = R * np.linalg.norm(v - hit)
        assert np.isfinite(h).all()
        sed = skin["Sediment_km"][sample].mean(1)
        moho = skin["SolidColumn_km"][sample].mean(1)
        stats["radial_profiles"] = len(h)
        stats["terminated_above_target"] = int((h < moho).sum())
        stats["sediment_only"] = int((h <= sed).sum())
        stats["available_crystalline_km_p05_p50_p95"] = np.percentile(
            (np.minimum(h, moho) - sed).clip(0), [5, 50, 95]
        ).tolist()
        print(name, stats, flush=True)


def export(folder, values, fields, report):
    g = pv.read(source / "volume.vtu")
    mat = g["MaterialID"]
    report["fraction_test_max_error"] = check_fraction()
    report["quality"] = terrain.quality(g)
    assert report["quality"]["minimum"] > 0.2
    vol = g.compute_cell_sizes(length=False, area=False)["Volume"] * R**3
    report["volume_km3"] = {n: float(vol @ a) for n, a in fields.items()}
    interfaces(g, mat, values, folder, report)
    del g
    measure(folder, report)
    model = pv.read(source / "model1.vtu")
    n = len(mat)
    np.testing.assert_array_equal(model["MaterialID"][:n], mat)
    assert np.all(model.celltypes[:n] == 10) and np.all(model.celltypes[n:] == 3)
    for key, v in fields.items():
        a = np.zeros(model.n_cells, dtype=np.float32)
        a[:n] = v
        model.cell_data[key + "Fraction"] = a
    model.cell_data["CrustFraction"] = (
        model["OceanicCrustFraction"] + model["UpperPlateCrustFraction"]
    )
    model.set_active_scalars("CrustFraction", preference="cell")
    model.save(folder / "model1.vtu")
    print("Saved Model 1")


# %% Map the source thicknesses, then cut through the layers inside the mesh.
def show(folder):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    skin = pv.read(folder / "thickness.vtp")
    curves = pv.read(hwr.bases.b.output / "boundaries.vtp")
    top = pv.read(hwr.bases.b.output / "terrain.vtp")
    margin = curves.extract_cells(curves["Model1Margin"] == 1)
    center = top.points.mean(0)
    eye = center / np.linalg.norm(center)
    ink = "#143249"
    fig = plt.figure(figsize=(13, 10.2))
    grid = fig.add_gridspec(
        3,
        2,
        left=0.08,
        right=0.96,
        top=0.874,
        bottom=0.11,
        height_ratios=[1.75, 1, 1],
        wspace=0.02,
        hspace=0.46,
    )
    fig.text(0.065, 0.953, "Sumatra   /   Crustal structure", fontsize=20, weight="bold", color=ink)
    fig.text(
        0.065,
        0.918,
        "CRUST1.0 crystalline thickness before clipping to plate contacts   •   Sediment and water excluded",
        fontsize=12,
        color=ink,
    )
    for i, (k, title, cmap, lim) in enumerate(
        [
            (2, "Incoming oceanic crust", "viridis", (6, 22)),
            (3, "Upper-plate crust", "magma", (6, 40)),
        ]
    ):
        ax = fig.add_subplot(grid[0, i])
        part = skin.extract_cells(skin["PlateID"] == k)
        pl = pv.Plotter(off_screen=True, window_size=(1140, 820))
        pl.set_background("white")
        pl.add_mesh(top, color="#e3ebef", lighting=False)
        pl.add_mesh(
            part,
            scalars="Crystalline_km",
            clim=lim,
            cmap=cmap,
            lighting=False,
            show_scalar_bar=False,
        ).position = (
            eye * 0.0002
        )
        pl.add_mesh(margin, color=ink, line_width=5, lighting=False).position = eye * 0.001
        pl.camera_position = [center + eye, center, (0, 0, 1)]
        pl.enable_parallel_projection()
        pl.camera.parallel_scale = 0.47
        pl.reset_camera_clipping_range()
        ax.imshow(pl.screenshot(return_img=True))
        pl.close()
        ax.set_axis_off()
        ax.set_title(title + " (km)", weight="bold", fontsize=13, color=ink)
        cb = fig.colorbar(
            ScalarMappable(norm=Normalize(*lim), cmap=cmap),
            cax=ax.inset_axes([0.14, -0.06, 0.72, 0.047]),
            orientation="horizontal",
            ticks=np.linspace(*lim, 5),
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, pad=4, labelsize=10)
    ocean = "#117c9d"
    upper = "#d6773d"
    sediment = "#ebc349"
    lith = "#9ebac5"
    colors = {2: ocean, 3: upper}
    a, b = curves.lines.reshape(-1, 3)[curves["SundaTrench"] == 1, 1:].T
    with np.load(folder / "layers.npz") as values:
        solid = pv.read(source / "volume.vtu")
        mat = solid["MaterialID"].copy()
        solid.clear_data()
        solid.cell_data["plate"] = mat
        for name in plates.values():
            solid.point_data[name + "S"], solid.point_data[name + "M"] = (
                values[name] - values["depth"]
            )

    def vector(lon):
        return np.array([np.cos(np.radians(lon)), np.sin(np.radians(lon)), 0])

    for i, (label, v, u) in enumerate(
        [
            ("Sumatra   /   Equator, west to east", vector(98), vector(188)),
            ("Java   /   112° E, south to north", vector(112), np.array([0, 0, 1])),
        ]
    ):
        ax = fig.add_subplot(grid[i + 1, :])
        normal = np.cross(v, u)
        offset = curves.points @ normal
        (j,) = np.flatnonzero(offset[a] * offset[b] <= 0)
        zero = curves.points[a[j]] + (curves.points[b[j]] - curves.points[a[j]]) * offset[a[j]] / (
            offset[a[j]] - offset[b[j]]
        )
        angle = np.arctan2(zero @ u, zero @ v)
        section = solid.slice(normal=normal, origin=(0, 0, 0)).triangulate()

        def shade(cut, color):
            surface = cut.extract_surface(algorithm="dataset_surface").triangulate()
            x = surface.points
            planar = np.c_[
                R * (np.arctan2(x @ u, x @ v) - angle), R * (1 - np.linalg.norm(x, axis=1))
            ]
            ax.add_collection(
                PolyCollection(
                    planar[surface.regular_faces], color=color, linewidth=0.12, antialiased=False
                )
            )

        shade(section, "#e4ebef")
        for k, name in plates.items():
            part = section.extract_cells(section["plate"] == k)
            shade(part, lith)
            shade(part.clip_scalar(scalars=name + "M", value=0, invert=False), colors[k])
            shade(part.clip_scalar(scalars=name + "S", value=0, invert=False), sediment)
        ax.axvline(0, color=ink, lw=1, ls=":")
        ax.set(xlim=(-600, 600), ylim=(60, -4), ylabel="Depth (km)", yticks=[0, 20, 40, 60])
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_title(label, loc="left", fontsize=12, color=ink, weight="bold")
    ax.set_xlabel("Distance from the trench (km)")
    legend = [
        (sediment, "Sediment"),
        (ocean, "Oceanic crust"),
        (upper, "Upper-plate crust"),
        (lith, "Lithospheric mantle"),
        ("#e4ebef", "Mantle"),
    ]
    fig.legend(
        handles=[Patch(color=c, label=l) for c, l in legend],
        loc="lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(folder / "crust.png", dpi=170)
    plt.close(fig)


def interactive(folder):
    moho = pv.read(folder / "moho.vtp")
    curves = pv.read(hwr.bases.b.output / "boundaries.vtp")
    trench = curves.extract_cells(curves["Model1Margin"] == 1)
    trench.clear_data()
    key = "DepthBelowSeaLevel_km"
    d = moho[key].copy()
    moho.clear_data()
    moho.point_data[key] = d
    view = pv.Plotter(off_screen=True, window_size=(1450, 1060))
    view.set_background("white")
    view.add_mesh(
        moho,
        scalars=key,
        cmap="viridis",
        lighting=False,
        scalar_bar_args=dict(title="Moho depth below sea level (km)", color="#143249", fmt="%.1f"),
    )
    view.add_mesh(trench, color="#b85517", line_width=4, lighting=False)
    center = moho.points.mean(0)
    eye = center / np.linalg.norm(center)
    view.camera_position = [center + eye, center, (0, 0, 1)]
    view.enable_parallel_projection()
    view.camera.parallel_scale = 0.54
    view.reset_camera_clipping_range()
    view.trame.export_html(folder / "view.html")
    view.close()


def verify_export(folder, report, fields):
    model = pv.read(folder / "model1.vtu")
    original = pv.read(source / "model1.vtu")
    np.testing.assert_array_equal(original.points, model.points)
    np.testing.assert_array_equal(original.cells, model.cells)
    np.testing.assert_array_equal(original.celltypes, model.celltypes)
    for key in original.cell_data.keys():
        if key != "FeatureName":
            np.testing.assert_array_equal(original[key], model[key])
    tags = original.GetCellData().GetAbstractArray("FeatureName")
    names_out = model.GetCellData().GetAbstractArray("FeatureName")
    assert all(
        tags.GetValue(i) == names_out.GetValue(i) for i in np.flatnonzero(model.celltypes == 3)
    )
    for n, a in fields.items():
        np.testing.assert_allclose(model[n + "Fraction"][: len(a)], a, atol=1e-7)
        assert not np.any(model[n + "Fraction"][len(a) :])
    report["original_cells_coordinates_fields_and_traces_verified"] = True


def publish(folder, report, uw_result, fields):
    for n, a in fields.items():
        np.testing.assert_allclose(uw_result["fields"][n]["sum"], a.sum(), rtol=1e-11)
        assert uw_result["fields"][n]["nonzero"] == int((a > 1e-10).sum())
    report.update(
        uw3=uw_result,
        source=str(archive / "crust1.bnds"),
        mesh=str(source / "mesh.msh"),
        grid_spacing_degrees=1,
        method="Separate stripy spherical linear thickness fields anchored to GEBCO. P0 material fractions integrate linear basement and Moho cuts inside parent cells.",
        scope="Crust and sediments occupy fractions of MaterialID 2 and 3. The solver mesh is unchanged. No crustal rheology is assigned.",
        units="Depth in km below sea level. Crystalline thickness excludes water, ice and sediment.",
        samples="Target percentiles weighted by terrain triangle area. Available thickness limited by distance to first plate exit on 4000 area-weighted rays per plate.",
    )
    (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    output.mkdir(exist_ok=True)
    for name in (
        "quality.json",
        "model1.vtu",
        "basement.vtp",
        "moho.vtp",
        "thickness.vtp",
        "layers.npz",
        "view.html",
        "crust.png",
    ):
        (folder / name).replace(output / name)


def run():
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        g = pv.read(source / "volume.vtu")
        t = g.cells_dict[10]
        mat = g["MaterialID"]
        values, report = horizons(g, mat, folder)
        f = fractions(t, mat, values)
        del g, t, mat
        export(folder, values, f, report)
        del values
        show(folder)
        interactive(folder)
        verify_export(folder, report, f)
        mesh = hwr.load_model()
        uw_result = verify(mesh, attach(mesh, folder))
        publish(folder, report, uw_result, f)


# %%
if __name__ == "__main__":
    run()

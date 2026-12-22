# %% [markdown]
# # Sumatra Model 1 — incoming plate cooling
# Reuse the Model 1 terrain, age grid, continental masks and upper plate.
# PYVISTA_OFF_SCREEN=true OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_hwr2.py

# %% Thermal constants from Holdt, White & Richards (2025), Tables 1–2 and Eq. 3.
# https://doi.org/10.1029/2024JB029890
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import numpy as np
import pyvista as pv
from scipy.optimize import brentq
from scipy.special import erf, erfinv

try:
    import sumatra_model1_bases as bases
except ModuleNotFoundError:
    from meshing_scripts import sumatra_model1_bases as bases

plates = bases.plates
R = bases.R
output = bases.output.parent / "model1_hwr2"
L = 105.0  # km below the seafloor
TB = 1326.0  # degrees C, surface at 0
LAB = 1300.0  # Chapter 3 of the PhD thesis
KAPPA = 3.8 / (3300.0 * 1171.52)
SECONDS_PER_MA = 1e6 * 365 * 86400


# %% Evaluate the finite-plate solution at depth below the local seafloor.
def temperature(age, depth):
    age, depth = np.broadcast_arrays(np.asarray(age, float), np.asarray(depth, float))
    if not np.all(np.isfinite(age) & (age > 0)) or not np.isfinite(depth).all():
        raise ValueError("Expected positive seafloor ages in Ma and finite depths in km")
    u = np.clip(depth / L, 0, 1)
    dt = KAPPA * SECONDS_PER_MA * age / (1000 * L) ** 2
    # Bound the Fourier tail using the youngest age in this batch.
    terms = int(np.ceil(np.sqrt(36 / dt.min()) / np.pi))
    theta = u.copy()
    for n in range(1, terms + 1):
        k = n * np.pi
        theta += (2 / k) * np.sin(k * u) * np.exp(-k * k * dt)
    return TB * theta


@lru_cache(maxsize=1)
def isotherm_table():
    # Bisection for the entire age grid avoids an iterative solve per vertex.
    ages = np.arange(1, 220.01, 0.01)
    lo, hi = np.zeros_like(ages), np.full_like(ages, L)
    for _ in range(35):
        mid = (lo + hi) / 2
        cool = temperature(ages, mid) < LAB
        lo[cool] = mid[cool]
        hi[~cool] = mid[~cool]
    return ages, (lo + hi) / 2


def thickness(age):
    ages, z = isotherm_table()
    age = np.asarray(age, float)
    if not np.all((age > 0) & (age <= ages[-1])):
        raise ValueError("Seafloor age outside the tabulated Model 1 range")
    # Below 1 Ma the lower boundary influence at this isotherm is negligible.
    young = 2 * erfinv(LAB / TB) * np.sqrt(KAPPA * SECONDS_PER_MA * age) / 1000
    return np.where(age < ages[0], young, np.interp(age, ages, z))


def reference_temperature(age, depth):
    # Chapter 3 prescribed a geometry, without a thermal solution. Reconstruct
    # a half-space profile whose 1300 °C contour follows that exact capped law.
    return LAB * erf(1.16 * np.maximum(depth, 0) / plates.cooling(age)) / erf(1.16)


# %% Rebuild the same three solids with only the incoming oceanic target changed.
def surfaces():
    gmsh.initialize([], readConfigFiles=False)
    try:
        bases.opt("General.NumThreads", 1)
        bases.opt("General.Verbosity", 2)
        x, sh = bases.build(ocean_thickness=thickness)
    finally:
        gmsh.finalize()
    for f in sh.values():
        assert bases.terrain.shell.quality(pv.PolyData.from_regular_faces(x, f)).min() > 0.2
    return x, sh


# %% Compare both laws on the same bathymetric triangles and depth samples.
def validate():
    ages = np.array([0.2, 1, 10, 42, 60, 80, 99.999, 100, 100.001, 120, 156])
    z = np.linspace(0, L, 211)
    T = temperature(ages[:, None], z)
    np.testing.assert_allclose(T[:, 0], 0)
    np.testing.assert_allclose(T[:, -1], TB)
    assert np.diff(T, axis=1).min() >= -1e-9 and np.diff(T, axis=0).max() < 1e-9
    np.testing.assert_allclose(reference_temperature(ages, plates.cooling(ages)), LAB)
    np.testing.assert_allclose(temperature(ages, thickness(ages)), LAB, atol=1e-5)
    # Independent image solution to the diffusion equation on a finite interval.
    scale = 2 * np.sqrt(KAPPA * SECONDS_PER_MA * ages[:, None]) / 1000
    images = sum(erf((z + 2 * i * L) / scale) for i in range(-6, 7))
    np.testing.assert_allclose(T, TB * images, atol=1e-8)
    roots = [brentq(lambda d: temperature(a, d) - LAB, 0, L) for a in ages]
    np.testing.assert_allclose(thickness(ages), roots, rtol=0, atol=1e-5)
    assert plates.cooling(101) == 130 and thickness(100) < L
    return dict(
        max_image_error_C=float(np.max(abs(T - TB * images))),
        max_root_error_km=float(np.max(abs(thickness(ages) - roots))),
    )


def differences(age, z):
    old = plates.cooling(age)
    new = thickness(age)
    ref = reference_temperature(age, z)
    hwr = temperature(age, z)
    # A separate uncapped half-space profile holds the basal temperature fixed.
    matched = TB * erf(1000 * z / (2 * np.sqrt(1e-6 * SECONDS_PER_MA * age)))
    return dict(
        PhD_km=old,
        HWR2_km=new,
        Delta_km=new - old,
        Reconstructed_C=ref,
        HWR2_C=hwr,
        Delta_C=hwr - ref,
        HalfSpace1326_C=matched,
        DeltaMatched_C=hwr - matched,
    )


def comparison(x, sh, folder):
    report = dict(
        source="https://doi.org/10.1029/2024JB029890",
        checks=validate(),
        basal_temperature_C=TB,
        surface_temperature_C=0,
        plate_scale_km=L,
        conductivity_W_mK=3.8,
        density_kg_m3=3300,
        heat_capacity_J_kgK=1171.52,
        diffusivity_m2_s=KAPPA,
        isotherm_C=LAB,
        temperature_depth_below_seafloor_km=80,
        sign="HWR-2 minus reference",
        reference="Chapter 3 thickness law. Temperature reconstructed from that capped depth with a half-space profile crossing 1300 C at the specified thickness.",
        reconstructed_asymptote_C=float(LAB / erf(1.16)),
        matched="Uncapped half-space control with the same 0 and 1326 C limits and PhD diffusivity.",
        sampling="Incoming oceanic terrain triangles outside the continental masks, weighted by triangle area. Thickness is the analytic target before mesh smoothing.",
    )
    f = sh["incoming"]
    ll = bases.terrain.geographic(x[f].mean(1))
    ocean = ~plates.continental(ll)
    age = plates.ocean_age(ll[ocean])
    skin = pv.PolyData.from_regular_faces(x, f[ocean]).clean()
    assert skin.n_cells == len(age)
    area = skin.compute_cell_sizes(length=False, volume=False)["Area"] * R**2
    skin.cell_data["Age_Ma"] = age
    skin.cell_data["Area_km2"] = area
    params = differences(age, 80.0)
    for k, v in params.items():
        skin.cell_data[k] = v
    skin.set_active_scalars("Delta_km")
    skin.save(folder / "ocean.vtp")

    def stats(v):
        return dict(
            min=float(v.min()), max=float(v.max()), area_mean=float(np.average(v, weights=area))
        )

    report["ocean"] = {k: stats(skin[k]) for k in ["Age_Ma", *params]}
    report["area_km2"] = float(area.sum())
    report["fraction_thinner"] = float(area[params["Delta_km"] < 0].sum() / area.sum())
    report["crossover_Ma"] = float(brentq(lambda a: thickness(a) - plates.cooling(a), 50, 90))
    for depth in [40, 60, 100]:
        report[f"delta_at_{depth}_km_C"] = stats(
            temperature(age, depth) - reference_temperature(age, depth)
        )
    ages = np.arange(40.0, 161.0, 0.25)
    depths = np.arange(0.0, 140.5, 0.5)
    a, z = np.meshgrid(ages, depths, indexing="ij")
    profiles = pv.StructuredGrid(a, -z, np.zeros_like(a))
    for k, v in dict(Age_Ma=a, Depth_km=z, **differences(a, z)).items():
        profiles.point_data[k] = v.ravel(order="F")
    profiles.set_active_scalars("Delta_C")
    profiles.save(folder / "profiles.vts")
    sample = np.array([42.0, 50, 60, 80, 100, 120, 150, 156])
    rows = dict(Age_Ma=sample, **differences(sample, 80))
    np.savetxt(
        folder / "comparison.csv",
        np.column_stack(list(rows.values())),
        delimiter=",",
        fmt="%.6f",
        header=",".join(rows),
        comments="",
    )
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["ocean"], report["checks"], report["fraction_thinner"], report["crossover_Ma"])
    return skin, profiles


# %% Render identical spherical views with PyVista. Use common scales across each pair.
def maps(skin, folder):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    terrain = pv.read(bases.b.output / "terrain.vtp")
    curves = pv.read(bases.b.output / "boundaries.vtp")
    trench = curves.extract_cells(curves["Model1Margin"] == 1)
    ocean = skin.copy()
    center = terrain.points.mean(0)
    direction = center / np.linalg.norm(center)
    # A small camera offset prevents z-fighting between coincident render layers.
    ocean.points += direction * 0.0002
    ink = "#163249"
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 9.5), facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.985, top=0.855, bottom=0.088, wspace=0.055, hspace=0.37)
    fig.text(
        0.036,
        0.953,
        "Sumatra   /   Incoming oceanic lithosphere",
        color=ink,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.036,
        0.912,
        "Model 1     •     1,300 °C thermal base     •     Temperature sampled 80 km below the seafloor",
        color="#496478",
        fontsize=12,
    )
    keys = ["PhD_km", "HWR2_km", "Delta_km", "Reconstructed_C", "HWR2_C", "Delta_C"]
    names = [
        "PhD thickness",
        "HWR-2 thickness",
        "Change in thickness",
        "Reconstructed temperature",
        "HWR-2 temperature",
        "Change in temperature",
    ]
    for i, (ax, key, title) in enumerate(zip(axes.flat, keys, names)):
        diff = i % 3 == 2
        if i < 3:
            lim = (-30, 30) if diff else (80, 135)
            ticks = [-30, -15, 0, 15, 30] if diff else [80, 95, 110, 125, 135]
            cmap = "RdBu_r" if diff else "viridis"
            unit = "km"
        else:
            lim = (-90, 90) if diff else (980, 1280)
            ticks = [-90, -45, 0, 45, 90] if diff else [980, 1055, 1130, 1205, 1280]
            cmap = "RdBu_r" if diff else "inferno"
            unit = "°C"
        pl = pv.Plotter(off_screen=True, window_size=(1060, 790))
        pl.set_background("white")
        pl.add_mesh(terrain, color="#e5ebef", lighting=False)
        pl.add_mesh(ocean, scalars=key, cmap=cmap, clim=lim, lighting=False, show_scalar_bar=False)
        pl.add_mesh(trench, color=ink, line_width=5, lighting=False).position = direction * 0.002
        pl.camera_position = [center + direction, center, (0, 0, 1)]
        pl.enable_parallel_projection()
        pl.camera.parallel_scale = 0.462
        pl.reset_camera_clipping_range()
        ax.imshow(pl.screenshot(return_img=True))
        pl.close()
        ax.set_axis_off()
        ax.set_title(title + " (" + unit + ")", fontsize=12.5, color=ink, weight="bold", pad=4)
        cax = ax.inset_axes([0.08, -0.06, 0.84, 0.046])
        cb = fig.colorbar(
            ScalarMappable(norm=Normalize(*lim), cmap=cmap),
            cax=cax,
            orientation="horizontal",
            ticks=ticks,
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=9, colors=ink, length=0, pad=4)
    fig.text(
        0.036,
        0.018,
        "Dark line   Model 1 margin       |       Grey   Outside the oceanic mask       |       Change   HWR-2 minus PhD reference",
        color=ink,
        fontsize=10,
    )
    fig.savefig(folder / "maps.png", dpi=165)
    plt.close(fig)


def sections(profiles, folder):
    import matplotlib.pyplot as plt

    # The VTS stores the same depth–age fields shown here for interactive inspection.
    a, z, _ = profiles.dimensions

    def array(key):
        return profiles[key].reshape((a, z), order="F").T

    age = array("Age_Ma")[0]
    depth = array("Depth_km")[:, 0]
    ink = "#18374c"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)
    fig.subplots_adjust(left=0.062, right=0.978, top=0.78, bottom=0.275, wspace=0.12)
    fig.text(
        0.06,
        0.90,
        "Thermal profiles   /   Seafloor age and depth",
        fontsize=19,
        color=ink,
        weight="bold",
    )
    for ax, key, title in zip(
        axes,
        ["Reconstructed_C", "HWR2_C", "Delta_C"],
        ["PhD reconstruction", "HWR-2", "HWR-2 minus reconstruction"],
    ):
        dif = key == "Delta_C"
        lim = 150 if dif else 1400
        im = ax.pcolormesh(
            age,
            depth,
            array(key),
            shading="auto",
            vmin=-lim if dif else 0,
            vmax=lim,
            cmap="RdBu_r" if dif else "inferno",
        )
        if dif:
            ax.contour(age, depth, array(key), levels=[0], colors=ink, linewidths=1)
        else:
            ax.plot(
                age,
                array("PhD_km" if key == "Reconstructed_C" else "HWR2_km")[0],
                color="#24e4f2",
                linewidth=2,
            )
        ax.set(
            title=title,
            xlabel="Seafloor age (Ma)",
            ylim=(140, 0),
            xlim=(42, 156),
            xticks=[50, 75, 100, 125, 150],
        )
        ax.title.set_color(ink)
        bar = fig.colorbar(
            im, cax=ax.inset_axes([0.03, -0.28, 0.94, 0.068]), orientation="horizontal"
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=9)
    axes[0].set_ylabel("Depth below seafloor (km)")
    fig.text(
        0.06,
        0.018,
        "Temperature in °C     •     Cyan   1,300 °C isotherm     •     Dark line   Equal temperature     •     HWR-2 held at 1,326 °C below 105 km",
        color=ink,
        fontsize=10,
    )
    fig.savefig(folder / "sections.png", dpi=165)
    plt.close(fig)


# %% Assemble the tetrahedra and verify all Gmsh material and boundary groups in UW3.
def assemble(folder, x, sh):
    g, mat, faces, labels, report = bases.combine(folder, x, sh)
    plates.write_mesh(
        folder / "mesh.msh",
        g.points,
        g.cells_dict[10],
        mat,
        faces,
        labels,
        walls=bases.exterior(sh),
    )
    return g, mat, faces, labels, report


def verify(folder, g, mat, faces, labels, report):
    _, top, curves, lines, *_ = bases.original()
    np.testing.assert_array_equal(g.points[: top.n_points], top.points)
    plates.verify_uw(
        folder / "mesh.msh", g, mat, faces, labels, top.regular_faces, lines, curves, report
    )


def export(folder, x, sh, g, mat, faces, labels, report):
    _, top, curves, lines, *_ = bases.original()
    top = top.regular_faces.copy()
    fields = plates.fields(g.points, top, lines[curves["Model1Margin"] == 1])
    fields["thickness"] = np.where(fields["cont"], 90.0, thickness(fields["age"]))
    interface = plates.assess(g, mat, fields, faces, labels, top, report, ocean_thickness=thickness)
    bases.describe(x, g.points, sh, interface, report)
    report.pop("previous_absolute_thickness_error_km_p50_p95_max")
    report.update(
        targets="HWR-2 oceanic 1300 C depth, Model 1 upper and incoming continental plates",
        previous_mesh=str(bases.output / "mesh.msh"),
        thermal_comparison="comparison.json",
        temperature_sampling="Mean nodal age and radial depth below local terrain per oceanic tetrahedron. Other regions are NaN.",
    )
    # Sample both laws on identical cells to avoid comparing different tessellations.
    ocean = mat == 2
    cells = g.cells_dict[10][ocean]
    age = fields["age"][cells].mean(1)
    depth = (fields["depth"] + fields["elev"])[cells].mean(1).clip(min=0)
    data = differences(age, depth)
    data["DepthBelowFloor_km"] = depth
    for key, value in data.items():
        a = np.full(g.n_cells, np.nan, np.float32)
        a[ocean] = value
        g.cell_data[key] = a
    plates.export(
        g,
        mat,
        fields,
        interface,
        folder,
        traces=(curves, report["features"]),
        ocean_thickness=thickness,
    )
    bases.check_exits(g, top, interface, report, ocean_thickness=thickness)
    print("Finished export", report["volume"], report["surface"], report["internal"])


def load_model():
    return bases.b.load_model(output / "mesh.msh")


# %% Linked spherical views of the same oceanic footprint.
def interactive(skin, folder):
    pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1720, 960), border=False)
    top = pv.read(bases.b.output / "terrain.vtp")
    curves = pv.read(bases.b.output / "boundaries.vtp")
    trench = curves.extract_cells(curves["Model1Margin"] == 1)
    center = top.points.mean(0)
    direction = center / np.linalg.norm(center)
    top.clear_data()
    trench.clear_data()
    for i, (field, title, limit) in enumerate(
        [
            ("Delta_km", "Thickness change (km)", 30),
            ("Delta_C", "Temperature change at 80 km (deg C)", 90),
        ]
    ):
        pl.subplot(0, i)
        pl.set_background("white")
        pl.add_mesh(top, color="#e5ebef", lighting=False)
        shell = skin.copy()
        shell.clear_data()
        shell.cell_data[field] = skin[field]
        pl.add_mesh(
            shell,
            scalars=field,
            clim=(-limit, limit),
            cmap="RdBu_r",
            lighting=False,
            scalar_bar_args=dict(title=title, color="#17374c", fmt="%.0f", n_labels=5),
        ).scale = [1.0002] * 3
        pl.add_mesh(trench, color="#163249", line_width=4, lighting=False).scale = [1.001] * 3
        pl.camera_position = [center + direction, center, (0, 0, 1)]
        pl.enable_parallel_projection()
        pl.camera.parallel_scale = 0.57
        pl.reset_camera_clipping_range()
    pl.link_views()
    pl.trame.export_html(folder / "view.html")
    pl.close()


# %% Cut both meshed bases with identical great-circle planes.
def transects(g, folder):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D

    old = pv.read(bases.output / "interfaces.vtp")
    new = pv.read(folder / "interfaces.vtp")
    curves = pv.read(bases.b.output / "boundaries.vtp")
    a, b = curves.lines.reshape(-1, 3)[curves["SundaTrench"] == 1, 1:].T
    fig, axes = plt.subplots(2, 1, figsize=(11.4, 6.9), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.87, top=0.83, hspace=0.4, bottom=0.15)
    ink = "#143249"
    fig.text(
        0.08,
        0.932,
        "Sumatra Model 1   /   Incoming plate sections",
        color=ink,
        fontsize=18,
        weight="bold",
    )

    def equator(lon):
        theta = np.radians(lon)
        return np.array([np.cos(theta), np.sin(theta), 0])

    lines = [("#314258", "--", "PhD base"), ("#00887a", "-", "HWR-2 base")]
    for ax, (label, v, u) in zip(
        axes,
        [
            ("Sumatra   /   Equator, west to east", equator(98), equator(188)),
            ("Java   /   112° E, south to north", equator(112), np.array([0.0, 0.0, 1.0])),
        ],
    ):
        normal = np.cross(v, u)
        h = curves.points @ normal
        (j,) = np.flatnonzero(h[a] * h[b] <= 0)
        point = curves.points[a[j]] + (curves.points[b[j]] - curves.points[a[j]]) * h[a[j]] / (
            h[a[j]] - h[b[j]]
        )
        origin = np.arctan2(point @ u, point @ v)

        def section(grid):
            cut = grid.slice(normal=normal, origin=(0, 0, 0))
            xyz = cut.points
            arc = R * (np.arctan2(xyz @ u, xyz @ v) - origin)
            depth = R * (1 - np.linalg.norm(xyz, axis=1))
            return cut, np.c_[arc, depth]

        cut, xy = section(g)
        triangles = cut.triangulate()
        np.testing.assert_array_equal(cut.points, triangles.points)
        cut = triangles
        mask = np.isfinite(cut["Delta_C"])
        col = PolyCollection(
            xy[cut.regular_faces[mask]],
            array=cut["Delta_C"][mask],
            cmap="RdBu_r",
            clim=(-150, 150),
            edgecolors="face",
            linewidth=0.2,
        )
        ax.add_collection(col)
        for model, (color, style, _) in zip((old, new), lines):
            cut, xy = section(model)
            seg = cut.lines.reshape(-1, 3)[cut["IncomingBase"] == 1, 1:]
            assert len(seg)
            ax.add_collection(LineCollection(xy[seg], colors=color, linewidths=2, linestyles=style))
        ax.set(
            xlim=(-1000, 10),
            ylim=(150, 0),
            ylabel="Depth below sea level (km)",
            xticks=np.arange(-1000, 1, 200),
        )
        ax.set_title(label, loc="left", color=ink, pad=7)
        ax.spines[["right", "top"]].set_visible(False)
    axes[1].set_xlabel("Distance from the trench (km)")
    fig.legend(
        handles=[Line2D([], [], color=c, ls=st, lw=2, label=n) for c, st, n in lines],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.985),
        frameon=False,
        ncol=2,
    )
    bar = fig.colorbar(col, cax=fig.add_axes([0.895, 0.17, 0.016, 0.63]))
    bar.set_label("Temperature change (°C)")
    fig.text(
        0.08,
        0.035,
        "Colours show HWR-2 minus the reconstructed PhD temperature inside the new oceanic volume. Both lines follow mesh faces.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(folder / "transects.png", dpi=170)
    plt.close(fig)


# %% Check saved thermal fields and use a separate output directory for HWR-2.
def publish(folder, report):
    plates.verify_export(folder, report)
    g = pv.read(folder / "volume.vtu")
    ocean = g["MaterialID"] == 2
    for key in ["Delta_km", "HWR2_C", "Reconstructed_C", "Delta_C", "HWR2_km", "PhD_km"]:
        assert np.array_equal(np.isfinite(g[key]), ocean), key
    np.testing.assert_allclose(g["TargetThickness_km"][ocean], g["HWR2_km"][ocean], atol=2e-5)
    np.testing.assert_allclose(g["HWR2_C"] - g["Reconstructed_C"], g["Delta_C"], atol=2e-4)
    np.testing.assert_allclose(g["HWR2_km"] - g["PhD_km"], g["Delta_km"], atol=2e-5)
    prev = json.loads((bases.output / "quality.json").read_text())
    assert prev["curve_labels"] == report["curve_labels"]
    old = prev["materials"]["OceanicLithosphere"]["volume_km3"]
    new = report["materials"]["OceanicLithosphere"]["volume_km3"]
    report["oceanic_volume_change_percent"] = 100 * (new / old - 1)
    (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    output.mkdir(exist_ok=True)
    for name in (
        "mesh.msh",
        "model1.vtu",
        "volume.vtu",
        "interfaces.vtp",
        "quality.json",
        "maps.png",
        "transects.png",
        "sections.png",
        "view.html",
        "profiles.vts",
        "ocean.vtp",
        "comparison.csv",
        "comparison.json",
    ):
        (folder / name).replace(output / name)


def run():
    x, sh = surfaces()
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        skin, profiles = comparison(x, sh, folder)
        maps(skin, folder)
        sections(profiles, folder)
        interactive(skin, folder)
        del skin, profiles
        for k in bases.regions:
            bases.fill(x, sh, k, folder / f"{k}.msh")
        result = assemble(folder, x, sh)
        verify(folder, *result)
        export(folder, x, sh, *result)
        transects(result[0], folder)
        publish(folder, result[-1])


# %%
if __name__ == "__main__":
    run()

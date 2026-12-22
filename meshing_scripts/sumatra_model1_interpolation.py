# %% Compare CRUST1.0 on the fixed Model 1 terrain.
# PYVISTA_OFF_SCREEN=true output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_interpolation.py
import json
from importlib.metadata import version

import numpy as np
import pyvista as pv
import stripy
from matplotlib.tri import Triangulation
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

if __package__:
    from . import sumatra_model1_crust as crust
else:
    import sumatra_model1_crust as crust

output = crust.output.parent / "model1_interpolation"
methods = ["SciPy_linear", "SciPy_cubic", "Stripy_linear", "Stripy_cubic", "Stripy_tension"]


# %% Use the existing nearest same-plate extension to avoid crossing the trench.
def predict(lon, lat, values, valid, query, withheld=None):
    train = valid.copy()
    keep_y = np.ones(valid.shape[0], bool)
    keep_x = np.ones(valid.shape[1], bool)
    if withheld is not None:
        axis, fold = withheld
        (keep_y, keep_x)[axis][fold::5] = False
        train &= keep_y[:, None] & keep_x[None, :]
    nearest = distance_transform_edt(~train, return_distances=False, return_indices=True)
    grid = values[tuple(nearest)]
    # A common three-degree halo puts all target points inside the triangulation.
    rows, cols = np.where(valid)
    window = np.s_[rows.min() - 3 : rows.max() + 4, cols.min() - 3 : cols.max() + 4]
    x, y, z = lon[window], lat[window], grid[window]
    take = np.ix_(keep_y[window[0]], keep_x[window[1]])
    x, y, z = x[take], y[take], z[take]
    qx, qy = query.T
    linear = RegularGridInterpolator((y[:, 0], x[0]), z)
    cubic = RectBivariateSpline(y[::-1, 0], x[0], z[::-1], s=0)
    results = [linear((qy, qx)), cubic.ev(qy, qx)]
    # Permute deterministically so the first three samples span a spherical triangle.
    order = np.random.default_rng(42).permutation(x.size)
    sphere = stripy.sTriangulation(np.deg2rad(x.ravel()[order]), np.deg2rad(y.ravel()[order]))
    data = z.ravel()[order].copy()
    # Hold the gradients fixed so only the tension differs between cubic fits.
    grad = np.vstack(sphere.gradient_xyz(data, nit=30))
    tension = sphere.get_spline_tension_factors(data, grad=grad)
    assert np.isfinite(grad).all() and np.isfinite(tension).all()
    for degree, sigma in [(1, None), (3, None), (3, tension)]:
        val, status = sphere.interpolate(
            np.deg2rad(qx), np.deg2rad(qy), data, order=degree, sigma=sigma, grad=grad
        )
        if np.any(status != 0) or not np.isfinite(val).all():
            raise ValueError(
                f"Interpolation failed or extrapolated: {np.unique(status,return_counts=True)}"
            )
        results.append(val)
    return np.stack(results)


# %% Recompute the extension in each fold so held-out samples cannot leak in.
def compare():
    output.mkdir(exist_ok=True)
    skin = pv.read(crust.output / "thickness.vtp")
    original = json.loads((crust.output / "quality.json").read_text())
    lon, lat, sed, rock = crust.crust1()
    report = {"versions": {p: version(p) for p in ("scipy", "stripy", "numpy", "pyvista")}}
    report["validation"] = (
        "Five folds by latitude and five by longitude. Each real source is withheld twice. Same-plate padding recomputed from training points."
    )
    parts = []
    for plate, name in crust.plates.items():
        idx, faces = np.unique(
            skin.regular_faces[skin.cell_data["PlateID"] == plate], return_inverse=True
        )
        part = pv.PolyData.from_regular_faces(skin.points[idx], faces.reshape(-1, 3))
        part.cell_data["PlateID"] = np.full(part.n_cells, plate)
        coords = crust.terrain.geographic(part.points)
        valid = (
            Triangulation(*coords.T, triangles=part.regular_faces.copy()).get_trifinder()(lon, lat)
            >= 0
        )
        assert valid.sum() == original[name]["source_cells"]
        report[name] = {"samples": int(valid.sum()), "triangles": part.n_cells}
        area = part.compute_cell_sizes(length=False, volume=False)["Area"]
        weights = np.bincount(part.regular_faces.ravel(), weights=np.repeat(area / 3, 3))
        for key, values in [("Crystalline", rock), ("SolidColumn", rock + sed)]:
            print(name, key, valid.sum(), flush=True)
            result = predict(lon, lat, values, valid, coords)
            nodes = predict(lon, lat, values, valid, np.c_[lon[valid], lat[valid]])
            np.testing.assert_allclose(
                nodes[:3], np.broadcast_to(values[valid], nodes[:3].shape), atol=0.002
            )
            np.testing.assert_allclose(result[0], skin[key + "_km"][idx], atol=1e-7)
            errors = []
            # Test each source twice, once with its latitude removed, once with
            # its longitude removed. No synthetic value remains at a test node.
            for axis in (0, 1):
                for fold in range(5):
                    test = valid & (np.indices(valid.shape)[axis] % 5 == fold)
                    xy = np.c_[lon[test], lat[test]]
                    errors.append(predict(lon, lat, values, valid, xy, (axis, fold)) - values[test])
            residual = np.hstack(errors)
            assert residual.shape == (len(methods), 2 * valid.sum())
            metrics = {}
            for method, v, e in zip(methods, result, residual):
                part.point_data[key + "_" + method + "_km"] = v
                delta = v - result[0]
                part.point_data[key + "_delta_" + method + "_km"] = delta
                metrics[method] = dict(
                    node_max_error_km=float(
                        abs(nodes[methods.index(method)] - values[valid]).max()
                    ),
                    mae_km=float(abs(e).mean()),
                    rmse_km=float(np.sqrt(np.mean(e**2))),
                    area_mean_abs_change_km=float(np.average(abs(delta), weights=weights)),
                    max_abs_change_km=float(abs(delta).max()),
                    range_km=[float(v.min()), float(v.max())],
                )
            report[name][key] = metrics
            print(metrics, flush=True)
        report[name]["negative_implied_sediment_vertices"] = {
            method: int(
                np.count_nonzero(
                    part["SolidColumn_" + method + "_km"] - part["Crystalline_" + method + "_km"]
                    < -1e-5
                )
            )
            for method in methods
        }
        parts.append(part)
    combined = pv.merge(parts, merge_points=False)
    combined.set_active_scalars("Crystalline_Stripy_cubic_km")
    combined.save(output / "comparison.vtp")
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


# %% Render the actual spherical surface from a common camera for every map.
def show():
    from matplotlib.figure import Figure
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    skin = pv.read(output / "comparison.vtp")
    terrain = pv.read(crust.hwr.bases.b.output / "terrain.vtp")
    boundaries = pv.read(crust.hwr.bases.b.output / "boundaries.vtp")
    trench = boundaries.extract_cells(boundaries["SundaTrench"] == 1)
    center = terrain.points.mean(0)
    eye = center / np.linalg.norm(center)
    report = json.loads((output / "metrics.json").read_text())
    ink = "#152f46"
    for field, title in [
        ("Crystalline", "Crystalline crust"),
        ("SolidColumn", "Crust including sediment"),
    ]:
        fig = Figure(figsize=(13, 10.5), facecolor="white")
        fig.text(
            0.045, 0.95, "Sumatra Model 1   /   " + title, fontsize=21, weight="bold", color=ink
        )
        fig.text(
            0.045,
            0.917,
            "CRUST1.0   •   Thickness in km   •   Black line marks the Sunda trench",
            fontsize=12,
            color=ink,
        )
        for row, (k, name) in enumerate(crust.plates.items()):
            part = skin.extract_cells(skin.cell_data["PlateID"] == k)
            lim = (5, 22) if k == 2 else (5, 42)
            bottom = 0.53 - 0.4 * row
            fig.text(
                0.035,
                bottom + 0.175,
                ["Incoming oceanic", "Upper plate"][row],
                rotation=90,
                ha="center",
                va="center",
                color=ink,
                weight="bold",
                fontsize=14,
            )
            for col, (key, label) in enumerate(
                [
                    ("SciPy_linear", "SciPy bilinear"),
                    ("Stripy_cubic", "stripy spherical cubic"),
                    ("delta_Stripy_cubic", "stripy − SciPy"),
                ]
            ):
                cmap = "RdBu_r" if col == 2 else "viridis"
                limits = (-2, 2) if col == 2 else lim
                ax = fig.add_axes([0.065 + 0.31 * col, bottom, 0.304, 0.316])
                view = pv.Plotter(off_screen=True, window_size=(940, 810))
                view.set_background("white")
                view.add_mesh(terrain, color="#e3e9ed", lighting=False)
                view.add_mesh(
                    part,
                    scalars=f"{field}_{key}_km",
                    lighting=False,
                    cmap=cmap,
                    clim=limits,
                    show_scalar_bar=False,
                ).position = (
                    eye * 0.0002
                )
                view.add_mesh(trench, color=ink, line_width=3, lighting=False).position = (
                    eye * 0.001
                )
                view.camera_position = [center + eye, center, (0, 0, 1)]
                view.enable_parallel_projection()
                view.camera.parallel_scale = 0.49
                view.reset_camera_clipping_range()
                ax.imshow(view.screenshot(return_img=True))
                view.close()
                ax.set_axis_off()
                if row == 0:
                    ax.set_title(label, color=ink, fontsize=14, weight="bold")
                cb = fig.colorbar(
                    ScalarMappable(norm=Normalize(*limits), cmap=cmap),
                    cax=ax.inset_axes([0.1, -0.015, 0.8, 0.035]),
                    orientation="horizontal",
                    extend="both",
                )
                cb.outline.set_visible(False)
                cb.ax.tick_params(length=0, labelsize=9)
        fig.text(
            0.065,
            0.061,
            "Withheld rows and columns   /   Mean absolute error (km)",
            fontsize=11,
            weight="bold",
            color=ink,
        )
        for i, name in enumerate(crust.plates.values()):
            line = "    •    ".join(
                f"{method.replace('_',' ')}  {report[name][field][method]['mae_km']:.2f}"
                for method in methods
            )
            fig.text(
                0.065,
                0.039 - i * 0.021,
                ["Oceanic", "Upper plate"][i],
                fontsize=10,
                color=ink,
                weight="bold",
            )
            fig.text(0.17, 0.039 - i * 0.021, line, fontsize=10, color=ink)
        fig.savefig(output / (field + ".png"), dpi=155)


if __name__ == "__main__":
    compare()
    show()

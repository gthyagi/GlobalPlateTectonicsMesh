# %% Compare stripy interpolation of CRUST1.0 on the fixed Model 1 terrain.
# PYVISTA_OFF_SCREEN=true output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_interpolation.py
import json
from importlib.metadata import version

import numpy as np
import pyvista as pv
from matplotlib.tri import Triangulation

if __package__:
    from . import sumatra_model1_crust as crust
else:
    import sumatra_model1_crust as crust

output = crust.output.parent / "model1_interpolation"
methods = ["Stripy_linear", "Stripy_cubic", "Stripy_tension"]


# %% Use the production stripy fit as the reference for both cubic variants.
def predict(lon, lat, values, valid, query, withheld=None):
    sphere, samples = crust.plate_grid(lon, lat, valid, withheld)
    data = values.flat[samples]
    grad = np.vstack(sphere.gradient_xyz(data, nit=30))
    tension = sphere.get_spline_tension_factors(data, grad=grad)
    assert np.isfinite(grad).all() and np.isfinite(tension).all()
    return np.stack(
        [
            crust.interpolate(sphere, data, query, order=1),
            crust.interpolate(sphere, data, query, order=3, grad=grad),
            crust.interpolate(sphere, data, query, order=3, grad=grad, sigma=tension),
        ]
    )


# %% Recompute the extension in each fold so held-out samples cannot leak in.
def compare():
    output.mkdir(exist_ok=True)
    skin = pv.read(crust.output / "thickness.vtp")
    original = json.loads((crust.output / "quality.json").read_text())
    lon, lat, sed, rock = crust.crust1()
    report = {"versions": {p: version(p) for p in ("stripy", "numpy", "pyvista")}}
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
            np.testing.assert_allclose(nodes[0], values[valid], atol=1e-7)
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
    combined.set_active_scalars("Crystalline_Stripy_linear_km")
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
            0.045,
            0.95,
            "Sumatra Model 1   /   stripy   /   " + title,
            fontsize=21,
            weight="bold",
            color=ink,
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
                    ("Stripy_linear", "Spherical linear"),
                    ("Stripy_cubic", "Spherical cubic"),
                    ("Stripy_tension", "Cubic with tension"),
                ]
            ):
                cmap = "viridis"
                limits = lim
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

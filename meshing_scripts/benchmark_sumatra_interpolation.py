"""Compare Model 1 raster methods on the existing boundary mesh.

Run with amr-dev Python from the repository root after Model 1 boundaries.
Use --plot-only to regenerate the maps from saved trials. GEBCO timings
exclude the common raster read. Age timings include reading and filling gaps.
Peak RSS includes inputs and the interpreter. Holdout RMSE measures recovery
of grid values after decimation, not independent geological accuracy.
"""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

if __package__:
    from . import sumatra_sampling as sampling
else:
    import sumatra_sampling as sampling

root = Path("output/gmsh5")
output = root / "model1_hybrid"
cache = output / "trials"
terrain = root / "model1_boundaries/terrain.vtp"
methods = ("stripy", "hybrid")
units = {"GEBCO": "m", "Terrain": "m", "Age": "Ma"}


def prepare():
    import pyvista as pv

    surface = pv.read(terrain)
    xyz = surface.points / np.linalg.norm(surface.points, axis=1)[:, None]
    a = surface.regular_faces.ravel()
    b = np.roll(surface.regular_faces, -1, axis=1).ravel()
    h = 6371 * np.linalg.norm(xyz[a] - xyz[b], axis=1)
    np.savez(
        cache / "sites.npz",
        ll=sampling.geographic(xyz),
        h=np.bincount(a, weights=h) / np.bincount(a),
    )


def worker(dataset, method, run):
    # Each process loads identical inputs, with no VTK renderer in its memory footprint.
    with np.load(cache / "sites.npz") as sites:
        ll, h = sites["ll"], sites["h"]
    reference = method == "stripy"
    if dataset != "Age":
        grid = sampling.Terrain(stripy_only=reference)
    start = perf_counter()
    if dataset == "Age":
        data = sampling.ocean_age(ll, stripy_only=reference)
    elif dataset == "Terrain":
        data = grid.heights(ll, h)
    else:
        data = grid.sample(ll)
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = peak / (1024**2 if sys.platform == "darwin" else 1024)
    stem = cache / f"{dataset}_{method}"
    if run == "0":
        np.save(stem, data)
    else:
        np.testing.assert_array_equal(np.load(stem.with_suffix(".npy")), data)
    print(json.dumps(dict(seconds=elapsed, peak_MiB=mib)))


def measure():
    prepare()
    for run in range(3):
        for name in units:
            for method in (methods[::-1] if run % 2 else methods):
                command = [sys.executable, __file__, "worker", name, method, str(run)]
                result = json.loads(subprocess.check_output(command, text=True))
                print(name, method, result, flush=True)
                (cache / f"{name}_{method}_{run}.json").write_text(json.dumps(result))


# %% Predict native observations omitted from a three-times coarser grid.
def holdout(ll, name):
    if name == "GEBCO":
        grid = sampling.Terrain()
        z = grid.z
        xy = (ll - grid.origin) / grid.step
    else:
        with h5py.File(sampling.age_file) as f:
            x, y, z = f["lon"][:], f["lat"][:], f["z"][:] / 100.0
        xy = (ll - [x[0], y[0]]) / (
            (np.array([x[-1], y[-1]]) - [x[0], y[0]]) / [len(x) - 1, len(y) - 1]
        )
    coarse = z[::3, ::3]
    points = np.unique(np.rint(xy).astype(int), axis=0)
    points = points[(points % 3 != 0).any(1)]
    i, j = points.T // 3
    # Exclude gaps and their immediate margins from accuracy scoring.
    truth = z[points[:, 1], points[:, 0]]
    valid = np.isfinite(truth)
    for u, v in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        valid &= np.isfinite(coarse[j + v, i + u])
    scores = {}
    for method, sample in zip(methods, [sampling.reference.raster, sampling.raster]):
        error = sample(coarse, points[valid] / 3) - truth[valid]
        scores[method] = dict(
            count=len(error),
            rmse=float(np.sqrt(np.mean(error**2))),
            mae=float(np.mean(abs(error))),
            p95_absolute=float(np.percentile(abs(error), 95)),
        )
    return scores


def roughness(surface):
    # Compare neighbouring face gradients in Earth-centred coordinates per km.
    xyz = surface.points / np.linalg.norm(surface.points, axis=1)[:, None] * 6371
    f = surface.regular_faces
    a, b, c = xyz[f].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    scale = np.sum(normal**2, axis=1)[:, None]
    u, v = np.cross(c - a, normal) / scale, np.cross(normal, b - a) / scale
    edges = np.sort(np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()], axis=1)
    keys = edges[:, 0].astype(np.int64) * len(xyz) + edges[:, 1]
    idx = keys.argsort()
    pair = np.flatnonzero(np.diff(keys[idx]) == 0)
    left, right = idx[pair] // 3, idx[pair + 1] // 3

    def rms(data, mask):
        a, b, c = data[f].T
        gradient = (b - a)[:, None] * u + (c - a)[:, None] * v
        jump = gradient[left] - gradient[right]
        if mask is not None:
            valid = mask[f].all(axis=1)
            jump = jump[valid[left] & valid[right]]
        return float(np.sqrt(np.mean(np.sum(jump**2, axis=1))))

    return rms


def report():
    import pyvista as pv

    ll = np.load(cache / "sites.npz")["ll"]
    scores = {name: holdout(ll, name) for name in ("GEBCO", "Age")}
    surface = pv.read(terrain)
    surface.clear_data()
    supported = age_support(ll)
    surface["Age_supported"] = supported
    rms = roughness(surface)
    results = {}
    for name, unit in units.items():
        stats = results[name] = {"unit": unit}
        for method in methods:
            stem = f"{name}_{method}"
            data = np.load(cache / f"{stem}.npy")
            surface[stem] = data
            runs = [json.loads((cache / f"{stem}_{run}.json").read_text()) for run in range(3)]
            stats[method] = dict(
                seconds=float(np.median([r["seconds"] for r in runs])),
                peak_MiB=max(r["peak_MiB"] for r in runs),
                rms_gradient_jump_per_km=rms(data, supported if name == "Age" else None),
                runs=runs,
            )
        diff = surface[f"{name}_hybrid"] - surface[f"{name}_stripy"]
        surface[f"{name}_delta"] = diff
        if name == "Age":
            stats["max_abs_with_imputed_corner"] = float(abs(diff[~supported]).max())
            diff = diff[supported]
            stats["supported_vertices"] = len(diff)
        stats["absolute_difference"] = dict(
            mean=float(abs(diff).mean()),
            p99=float(np.percentile(abs(diff), 99)),
            max=float(abs(diff).max()),
        )
    report = dict(vertices=len(ll), holdout=scores, benchmark=results)
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    surface.points *= (
        (1 + surface["Terrain_hybrid"] / 6371000) / np.linalg.norm(surface.points, axis=1)
    )[:, None]
    surface.save(output / "comparison.vtp")
    return surface


def age_support(ll):
    with h5py.File(sampling.age_file) as f:
        x, y, z = f["lon"][:], f["lat"][:], f["z"][:]
    i, j = np.searchsorted(x, ll[:, 0]) - 1, np.searchsorted(y, ll[:, 1]) - 1
    return (
        np.isfinite(z[j, i])
        & np.isfinite(z[j + 1, i])
        & np.isfinite(z[j, i + 1])
        & np.isfinite(z[j + 1, i + 1])
    )


def visualise(surface):
    import pyvista as pv

    from matplotlib.colors import LinearSegmentedColormap

    relief = LinearSegmentedColormap.from_list(
        "relief",
        [
            (0, "#09234e"),
            (0.38, "#156394"),
            (0.72, "#80ced8"),
            (8000 / 10500, "#d0ece7"),
            (0.765, "#5c9462"),
            (0.86, "#ceb977"),
            (1, "#79523f"),
        ],
    )
    plot = pv.Plotter(shape=(3, 3), window_size=(1890, 1845), off_screen=True, border=False)
    center = np.radians(104)
    direction = np.array([np.cos(center), np.sin(center), 0])
    for row, (name, label, limits, cap) in enumerate(
        [
            ("GEBCO", "GEBCO", (-8000, 2500), 10),
            ("Terrain", "Filtered terrain", (-8000, 2500), 6),
            ("Age", "Seafloor age", (0, 160), 0.1),
        ]
    ):
        mesh = surface
        if name == "Age":
            # Omit cells requiring imputed ages from the geological comparison.
            keep = surface["Age_supported"][surface.regular_faces].all(axis=1)
            mesh = surface.extract_cells(keep)
        for col, (method, title) in enumerate(
            zip((*methods, "delta"), ("Stripy", "Hybrid", "Hybrid minus stripy"))
        ):
            delta = col == 2
            plot.subplot(row, col)
            plot.set_background("#f2f5f8")
            plot.add_text(
                f"{label} ({units[name]})   /   {title}",
                position="upper_left",
                font_size=10,
                color="#17324a",
            )
            plot.add_mesh(
                mesh,
                scalars=f"{name}_{method}",
                cmap="RdBu_r" if delta else ("viridis" if row == 2 else relief),
                clim=(-cap, cap) if delta else limits,
                lighting=False,
                scalar_bar_args=dict(
                    # PyVista links scales by title across panels. Units are in the headers.
                    title=" " * (row * 3 + col + 1),
                    position_x=0.15,
                    position_y=0.025,
                    width=0.70,
                    height=0.09,
                    label_font_size=15,
                    title_font_size=15,
                    color="#17324a",
                    fmt="%.2g" if row == 2 and delta else "%.0f",
                    n_labels=5 if delta or row == 2 else 4,
                ),
            )
            plot.camera_position = [3 * direction, (0, 0, 0), (0, 0, 1)]
            plot.enable_parallel_projection()
            plot.camera.parallel_scale = 0.58
    plot.screenshot(output / "comparison.png")
    plot.close()


if __name__ == "__main__":
    cache.mkdir(exist_ok=True, parents=True)
    if sys.argv[1:2] == ["worker"]:
        worker(*sys.argv[2:])
    else:
        if "--plot-only" not in sys.argv:
            measure()
        visualise(report())

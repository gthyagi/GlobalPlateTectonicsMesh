"""Regular rasters use SciPy. Scattered geographic observations use stripy."""

from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

if __package__:
    from . import sumatra_stripy as reference
else:
    import sumatra_stripy as reference

Sphere = reference.Sphere


def raster(z, xy):
    """Bilinear sampling at fractional (column, row) indices in pixel-centre coordinates."""
    xy = np.asarray(xy)
    limit = np.array(z.shape[::-1]) - 1
    if not np.isfinite(xy).all() or (xy < -1e-7).any() or (xy > limit + 1e-7).any():
        raise ValueError("Query outside raster coverage")
    values = map_coordinates(z, np.clip(xy, 0, limit).T[::-1], order=1, output=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing raster samples")
    return values


def fill_missing(z, origin, step):
    """Use spherical nearest neighbours without triangulating a regular grid."""

    def xyz(i, j):
        lon, lat = np.radians(origin + np.column_stack((i, j)) * step).T
        return np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]

    missing = ~np.isfinite(z)
    if not missing.any():
        return
    j, i = np.where(~missing)
    if not len(j):
        raise ValueError("No valid raster samples")
    tree = cKDTree(xyz(i, j))
    rows, cols = np.where(missing)
    for start in range(0, len(rows), 100000):
        r, c = rows[start : start + 100000], cols[start : start + 100000]
        ids = tree.query(xyz(c, r))[1]
        z[r, c] = z[j[ids], i[ids]]


archive = Path.home() / "phd_tg/phd_b2023/model_shapes_3d/model_83_120_-18_25_rot/qgis_files"
source = Path("data/PlateTectonicsTools/GEBCO_2026/GEBCO_2026.nc")
age_file = archive / "age_data_73_143_-35_35.nc"


def perimeter():
    return np.loadtxt(archive / "rotated_box_coords.txt", delimiter=",").reshape(4, -1, 2)


def geographic(xyz):
    x, y, z = xyz.T
    return np.degrees(np.column_stack((np.arctan2(y, x), np.arctan2(z, np.hypot(x, y)))))


# %% Read only Model 1 and a one-degree buffer. Retain pixel-centre registration.
class Terrain:
    def __init__(self, *, stripy_only=False):
        self.interpolate = reference.raster if stripy_only else raster
        with h5py.File(source) as f:
            x, y = f["lon"][:], f["lat"][:]
            self.step = np.array([x[1] - x[0], y[1] - y[0]])
            np.testing.assert_allclose(self.step, 1 / 240)
            assert f["elevation"].attrs["units"] == b"m"
            corners = perimeter()[:, 0]
            start = np.floor(corners.min(0) - 1)
            stop = np.ceil(corners.max(0) + 1)
            l, r = np.searchsorted(x, [start[0], stop[0]])
            b, t = np.searchsorted(y, [start[1], stop[1]])
            self.origin = np.array([x[l], y[b]])
            self.z = f["elevation"][b:t, l:r]
        assert self.z.min() > -12000 and self.z.max() < 9000

    def sample(self, ll):
        return self.interpolate(self.z, (ll - self.origin) / self.step)

    def heights(self, ll, h):
        # Average the native pixels, then filter at a scale set by the local edge length.
        rows, cols = self.z.shape
        base = self.z.reshape(rows // 3, 3, cols // 3, 3).mean(axis=(1, 3), dtype=np.float32)
        xy = ((ll - self.origin) / self.step - 1) / 3
        levels = np.array([0, 1, 2, 4, 8])
        samples = []
        for sigma in levels:
            layer = gaussian_filter(base, sigma) if sigma else base
            samples.append(self.interpolate(layer, xy))
        s = np.clip(0.35 * h / (111.195 * 3 * self.step[0]), 0, levels[-1])
        k = np.searchsorted(levels, s, side="left").clip(1)
        w = (s - levels[k - 1]) / (levels[k] - levels[k - 1])
        i = np.arange(len(s))
        samples = np.asarray(samples)
        return (1 - w) * samples[k - 1, i] + w * samples[k, i]


def ocean_age(ll, *, stripy_only=False):
    with h5py.File(age_file) as f:
        x, y, z = f["lon"][:], f["lat"][:], f["z"][:] / 100.0
    origin = np.array([x[0], y[0]], dtype=float)
    step = np.array([x[-1], y[-1]]) - origin
    step /= [len(x) - 1, len(y) - 1]
    fill = reference.fill_missing if stripy_only else fill_missing
    interpolate = reference.raster if stripy_only else raster
    fill(z, origin, step)
    age = interpolate(z, (ll - origin) / step)
    assert np.isfinite(age).all() and age.min() >= 0
    return age

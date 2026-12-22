"""Stripy sampling for Model 1. Geographic coordinates are (longitude, latitude) in degrees."""

import numpy as np
import stripy


def raster(z, xy):
    """Sample a regular raster at fractional (column, row) indices.

    Every pixel interval has the same triangulation. Reuse its four linear
    basis functions to avoid triangulating millions of GEBCO pixels.
    """
    xy = np.asarray(xy)
    limit = np.array(z.shape[::-1]) - 1
    if not np.isfinite(xy).all() or (xy < -1e-7).any() or (xy > limit + 1e-7).any():
        raise ValueError("Query outside raster coverage")
    xy = np.clip(xy, 0, limit)
    ij = np.minimum(xy.astype(int), limit - 1)
    x, y = (xy - ij).T
    i, j = ij.T
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    cell = stripy.Triangulation(*corners.T)
    result = np.zeros(len(xy))
    for (dx, dy), basis in zip(corners.astype(int), np.eye(4)):
        weight, status = cell.interpolate_linear(x, y, basis)
        if np.any(status):
            raise ValueError("Stripy failed inside a raster cell")
        result += weight * z[j + dy, i + dx]
    if not np.isfinite(result).all():
        raise ValueError("Missing raster samples")
    return result


class Sphere:
    """Use a deterministic insertion order and retain the first of coincident sites."""

    def __init__(self, ll):
        if not np.isfinite(ll).all():
            raise ValueError("Non-finite geographic coordinates")
        # Merge roundoff duplicates where the archived rim meets the Slab2 grid.
        _, ids = np.unique(np.round(ll, 7), axis=0, return_index=True)
        if len(ids) < 3:
            raise ValueError("Stripy needs at least three distinct observations")
        self.ids = np.random.default_rng(42).permutation(ids)
        self.mesh = stripy.sTriangulation(*np.radians(ll[self.ids]).T, tree=True)

    def nearest(self, ll):
        # The unused angular distance can round outside arccos at coincident nodes.
        with np.errstate(invalid="ignore"):
            _, idx = self.mesh.nearest_vertices(*np.radians(ll).T)
        return self.ids[idx.ravel()]

    def linear(self, data, ll):
        if not len(ll):
            return np.empty(0)
        values, status = self.mesh.interpolate_linear(*np.radians(ll).T, data[self.ids])
        if np.any((status != 0) & (status != 1)):
            raise ValueError(f"Stripy failed with codes {np.unique(status)}")
        # Extend regional fields outside their convex hull by the closest observation.
        outside = status == 1
        if outside.any():
            values[outside] = data[self.nearest(ll[outside])]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite spherical field")
        return values


def fill_missing(z, origin, step):
    """Fill missing raster nodes in place from the closest valid sites."""
    missing = ~np.isfinite(z)
    if not missing.any():
        return
    j, i = np.where(~missing)
    sites = Sphere(origin + np.column_stack((i, j)) * step)
    rows, cols = np.where(missing)
    for block in np.array_split(np.arange(len(rows)), len(rows) // 100000 + 1):
        r, c = rows[block], cols[block]
        ids = sites.nearest(origin + np.column_stack((c, r)) * step)
        z[r, c] = z[j[ids], i[ids]]

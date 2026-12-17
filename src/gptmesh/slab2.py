"""Read Slab2 depth grids distributed as comma-separated XYZ files."""

import numpy as np


def read_depth_xyz(path):
    """Return finite (longitude, latitude, depth) rows with depth positive down in km."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    if rows.shape[1] != 3:
        raise ValueError("Expected longitude, latitude and signed depth in three columns")
    rows = rows[np.isfinite(rows).all(axis=1)]
    if not len(rows):
        raise ValueError("No finite Slab2 depth samples")
    rows[:, 2] *= -1
    return rows

"""Geographic coordinates on a spherical Earth."""

import numpy as np

EARTH_RADIUS_KM = 6371.0


def unit_xyz(samples):
    """Convert rows of (longitude degrees, latitude degrees, depth km) to Earth radii."""
    lon, lat, depth = np.asarray(samples, dtype=float).T
    lon, lat = np.radians(lon), np.radians(lat)
    radius = 1 - depth / EARTH_RADIUS_KM
    horizontal = radius * np.cos(lat)
    return np.column_stack((horizontal * np.cos(lon), horizontal * np.sin(lon),
                            radius * np.sin(lat)))

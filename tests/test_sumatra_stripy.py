"""Small synthetic fields exercise dataset sampling without UW3 or the archived grids."""

import numpy as np
import pytest

from meshing_scripts import sumatra_stripy as sampling


def test_raster_registration_and_linear_precision():
    y, x = np.indices((3, 5))
    z = 100 * y - 7 * x
    sites = np.c_[x.ravel(), y.ravel()]
    np.testing.assert_array_equal(sampling.raster(z, sites), z.ravel())
    xy = np.array([[0.125, 1.25], [3.9, 0.37], [2.05, 2.0]])
    np.testing.assert_allclose(sampling.raster(z, xy), xy @ [-7, 100], atol=2e-5)
    with pytest.raises(ValueError, match="outside"):
        sampling.raster(z, np.array([[4.01, 1.0]]))


def test_missing_nodes_use_observed_spherical_neighbours():
    z = np.array([[1.0, np.nan, np.nan, 2.0], [3.0, np.nan, np.nan, 4.0]])
    sampling.fill_missing(z, np.array([95.0, -2.0]), np.array([0.1, 0.2]))
    np.testing.assert_array_equal(z, [[1, 1, 2, 2], [3, 3, 4, 4]])


def test_boundary_precedence_and_exterior_extension():
    ll = np.array([[95.0, 0.0], [96.0, 0.0], [96.0, 1.0], [95.0, 1.0], [95.0 + 1e-12, 0.0]])
    data = np.array([0.0, 10.0, 20.0, 10.0, 90.0])
    sites = sampling.Sphere(ll)
    np.testing.assert_allclose(sites.linear(data, ll[:4]), data[:4], atol=1e-9)
    center, outside = sites.linear(data, np.array([[95.5, 0.5], [97.0, 0.1]]))
    assert 9.99 < center < 10.01
    assert outside == 10.0

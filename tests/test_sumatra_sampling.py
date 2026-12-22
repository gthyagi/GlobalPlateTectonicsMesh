"""Hybrid sampling checks without the local Model 1 archive."""

import numpy as np
import pytest

from meshing_scripts import sumatra_sampling as sampling


def test_bilinear_cross_term_and_registration():
    y, x = np.indices((4, 5))
    z = x * y - 3 * x + 4 * y
    xy = np.array([[0, 0], [1.5, 2.5], [4, 3], [2.75, 1.1]])
    u, v = xy.T
    np.testing.assert_allclose(sampling.raster(z, xy), u * v - 3 * u + 4 * v)
    with pytest.raises(ValueError, match="outside"):
        sampling.raster(z, np.array([[-0.1, 0]]))


def test_missing_samples_use_geographic_distance():
    # At 60 degrees north one degree east is closer than 0.75 degrees south.
    z = np.array([[3.0, np.nan], [np.nan, 4.0]])
    sampling.fill_missing(z, [100, 59.25], [1, 0.75])
    np.testing.assert_array_equal(z, [[3, 3], [4, 4]])
    with pytest.raises(ValueError, match="No valid"):
        sampling.fill_missing(np.full((3, 3), np.nan), [0, 0], 1)


def test_spherical_sampler_is_shared():
    assert sampling.Sphere is sampling.reference.Sphere

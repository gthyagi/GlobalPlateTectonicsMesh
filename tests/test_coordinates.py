import numpy as np

from gptmesh.coordinates import unit_xyz


def test_axes_and_depth():
    points = unit_xyz([[0, 0, 0], [90, 0, 637.1], [0, 90, 0]])
    np.testing.assert_allclose(points, np.diag([1, 0.9, 1]), atol=1e-14)


def test_longitude_wrap():
    points = unit_xyz([[-1, 20, 50], [359, 20, 50]])
    np.testing.assert_allclose(points[0], points[1])

"""Surface checks with no volume generation or external data dependency."""

import numpy as np
import pyvista as pv
from meshing_scripts import sumatra_model1_horizons as h


def test_cap_contact_and_release():
    z = np.linspace(0, 120, 12001)
    y = h.cap(z, 90.0, 18.0)
    np.testing.assert_array_equal(y[z <= 72], z[z <= 72])
    assert (y[z >= 108] == 90).all()
    assert np.all(y <= z)
    slope = np.gradient(y, 0.01)
    np.testing.assert_allclose(slope[[7200, 10800]], [1, 0], atol=0.001)


def test_angles_include_the_shared_seam():
    v = np.array([[1.0, 0, 0], [1, 1, 0], [1, 0, 1], [1.5, 0, -1]])
    mesh = pv.PolyData.from_regular_faces(v, np.array([[0, 1, 2], [1, 0, 3]]))
    mesh["TrenchOffset_km"] = [0.0, 0.0, 1.0, -1.0]
    measured = h.angles(mesh)
    assert measured["TrenchOffset_km"] == measured["all_edges"]
    np.testing.assert_allclose(measured["all_edges"]["maximum"], np.degrees(np.arctan(0.5)))


def test_preserve_linear_tip_slope():
    line = np.tile(np.arange(60.0), (20, 1))
    np.testing.assert_allclose(np.diff(h.extend(line, (2, 3)), axis=1), 1.0)

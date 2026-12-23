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


def test_paired_rim_fit_retains_shallow_nodes_and_spacing():
    # A single deeper observation belongs to the top and its paired base.
    lon, lat = np.meshgrid(np.linspace(100.0, 101.0, 21), np.linspace(-1.0, 1.0, 31))
    ll = np.stack((lon, lat), axis=-1)
    depth = np.broadcast_to(np.linspace(60, 300, 21), lon.shape)
    sheets = {
        key: h.xyz(ll, depth + offset)
        for key, offset in [("PlateTop", 0), ("PlateMoho", 8), ("PlateBase", 100)]
    }
    old = {k: v.copy() for k, v in sheets.items()}
    tip = old["PlateTop"][15, -1]
    direction = h.normal(tip - old["PlateTop"][15, -4])
    h.fit_termination(sheets, 0, (tip + 12 * direction)[None], old["PlateBase"][15, -1:])
    for key in sheets:
        np.testing.assert_array_equal(sheets[key][:, :16], old[key][:, :16])
    move = sheets["PlateTop"] - old["PlateTop"]
    np.testing.assert_allclose(move, sheets["PlateMoho"] - old["PlateMoho"], atol=1.0e-9)
    assert np.linalg.norm(move[15, -1]) >= 11.99
    assert np.linalg.norm(sheets["PlateBase"][15, -1] - old["PlateBase"][15, -1]) >= 11.99


def test_shallow_base_fit_tapers_on_both_sides():
    # A uniform 15 km correction in the observations should fade away on
    # either side of the join without introducing a step at the trench.
    d = np.broadcast_to(np.arange(-300.0, 306.0, 6.0), (31, 101))
    ll = np.stack(
        [100.0 + d / 111.0, np.broadcast_to(np.linspace(-1.0, 1.0, 31)[:, None], d.shape)], axis=-1
    )
    original = h.xyz(ll, np.full_like(d, 100.0))
    observed = h.xyz(ll, np.full_like(d, 115.0))[abs(d) < 100]
    updated = original.copy()
    h.fit_shallow_base(updated, d, observed)
    np.testing.assert_allclose(updated[abs(d) >= 258], original[abs(d) >= 258], atol=1e-9)
    z = h.R - np.linalg.norm(updated, axis=-1)
    np.testing.assert_allclose(z[:, 49:52], 115.0, atol=0.01)


def test_interior_fit_retains_join_and_recovers_deep_offset():
    d = np.broadcast_to(np.linspace(0.0, 380.0, 81), (45, 81))
    ll = np.stack(
        [100 + d / 111, np.broadcast_to(np.linspace(-1.0, 1.0, 45)[:, None], d.shape)], axis=-1
    )
    p = h.xyz(ll, d)
    before = p.copy()
    n = h.normal(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    cloud = (p - 3 * n).reshape(-1, 3)
    shift = h.fit_interior(p, cloud, 0, d, 85, top=True)
    np.testing.assert_array_equal(p[d <= 85], before[d <= 85])
    np.testing.assert_allclose(p[22, 55], before[22, 55] - 3 * n[22, 55], atol=0.01)
    np.testing.assert_allclose(shift, p - before)

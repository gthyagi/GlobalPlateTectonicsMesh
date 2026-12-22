"""Synthetic tests for the surface stage without a volume mesh or PhD archive."""

import numpy as np
import pyvista as pv
from meshing_scripts import sumatra_model1_surface_first as sf


def test_triangle_quality_matches_vtk():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.4, 0.0, 0.1]])
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    vtk = pv.PolyData.from_regular_faces(xyz, faces).cell_quality("scaled_jacobian")
    np.testing.assert_allclose(sf.quality(xyz, faces), vtk["scaled_jacobian"])
    assert sf.quality(xyz, faces)[1] < 0.2


def test_shared_faces_have_opposite_normals():
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    side = np.array([[1, 8], [8, 9]])
    a = sf.shell(faces, side, 1)
    b = sf.shell(faces, side, 8)
    np.testing.assert_array_equal(a[0], b[1, ::-1])
    np.testing.assert_array_equal(b[0], faces[1])


def test_crossing_detected_without_flagging_shared_edges():
    xyz = np.array(
        [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -1], [0.2, 0.2, 1], [0, 0, 1], [1, 1, 0]]
    )
    f = np.array([[0, 1, 2], [3, 4, 5], [1, 6, 2]])
    move = np.ones(len(xyz), bool)
    np.testing.assert_array_equal(sf.intersections(xyz, f, move), [0, 1])
    xyz[3, 2] = 0.5
    assert not len(sf.intersections(xyz, f, move))

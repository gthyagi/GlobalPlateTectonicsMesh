"""Model 1 quality and shared-contact invariants on small meshes."""

import numpy as np
import pytest
from meshing_scripts import _model1_adaptive as repair


@pytest.mark.parametrize("value", [0.2, 0.01, -1.0, np.nan, np.inf])
def test_strict_quality(value):
    good = [np.nextafter(0.2, 1.0)]
    repair.require_quality(good, good)
    for a, b in ((good, [value]), ([value], good)):
        with pytest.raises(RuntimeError, match="Rejected"):
            repair.require_quality(a, b)


def test_shared_edge_reference():
    old = np.array([[0.0, 0.0, 0.0], [2, 0, 0], [0, 1, 0], [0, -1, 0]])
    moved = old.copy()
    moved[1, 2] = 0.8
    x = np.vstack((moved, [1, 0, 0.4]))
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    split = np.array([[0, 4, 2], [4, 1, 2], [1, 4, 3], [4, 0, 3]])
    cells = np.array([[0, 4, 2, 3], [4, 1, 2, 3]])
    *_, ref = repair.compact(x, cells, split, {}, old, faces, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(ref[-1], [1, 0, 0])


def test_fill_checks_boundary_and_orientation():
    x = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    t = np.array([[0, 1, 2, 3]])
    f = repair.shell(t)
    assert repair.check_fill(x, f, (x, t)) is not None
    assert repair.check_fill(x, f, (x, t[:, [1, 0, 2, 3]])) is None
    assert repair.check_fill(x, f[:-1], (x, t)) is None
    assert repair.check_fill(x, f, (x + 0.001, t)) is None

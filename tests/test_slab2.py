import numpy as np
import pytest

from gptmesh.slab2 import read_depth_xyz


def test_depth_and_missing_samples(tmp_path):
    path = tmp_path / "depth.xyz"
    path.write_text("99,-1,-25\n100,-1,NaN\nNaN,-2,-10\n")
    np.testing.assert_array_equal(read_depth_xyz(path), [[99, -1, 25]])


@pytest.mark.parametrize("contents", ["99,-1,NaN", "99,-1"])
def test_invalid_grid(tmp_path, contents):
    path = tmp_path / "depth.xyz"
    path.write_text(contents)
    with pytest.raises(ValueError):
        read_depth_xyz(path)

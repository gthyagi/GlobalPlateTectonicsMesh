"""Run the documented scripts in isolated directories with synthetic inputs."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def run_example(directory, script, *args, check=True):
    return subprocess.run(
        [sys.executable, EXAMPLES / script, *args],
        cwd=directory, capture_output=True, text=True, check=check,
    )


def test_depth_and_missing_samples(tmp_path):
    path = tmp_path / "depth.xyz"
    path.write_text("99,-1,-25\n100,-1,NaN\nNaN,-2,-10\n")
    result = run_example(tmp_path, "01_read_slab2.py", path)
    assert "1 samples, depth 25.00 to 25.00 km" in result.stdout


@pytest.mark.parametrize("contents, message", [
    ("99,-1,NaN", "No finite Slab2 depth samples"),
    ("99,-1", "three columns"),
])
def test_invalid_grid(tmp_path, contents, message):
    path = tmp_path / "depth.xyz"
    path.write_text(contents)
    result = run_example(tmp_path, "01_read_slab2.py", path, check=False)
    assert result.returncode != 0
    assert message in result.stderr


def test_outside_sumatra(tmp_path):
    path = tmp_path / "depth.xyz"
    path.write_text("10,0,-1\n11,0,-2\n11,1,-3\n")
    result = run_example(tmp_path, "02_create_fault_surface.py", path, check=False)
    assert result.returncode == 2
    assert "Expected Sumatra samples" in result.stderr


def test_sumatra_surface(tmp_path):
    import underworld3 as uw

    samples = np.array([[99 + i / 10, -2 + j / 10, -(15 + i * i + j)]
                        for i in range(4) for j in range(4)])
    path = tmp_path / "depth.xyz"
    np.savetxt(path, np.vstack([samples, [110, 0, -50], [99, -1, np.nan]]), delimiter=",")
    run_example(tmp_path, "02_create_fault_surface.py", path)
    surface = uw.meshing.FaultSurface.from_vtk(str(tmp_path / "output/sumatra.vtk"))
    assert surface.n_points == len(samples)
    assert surface.n_triangles > 0
    xyz_km = surface.points * 6371.0
    lon, lat, depth = uw.coordinates.cartesian_to_geographic(
        *xyz_km.T, a=6371.0, b=6371.0
    )
    np.testing.assert_allclose(np.column_stack((lon, lat, -depth)), samples, atol=1e-8)


def test_regional_mesh(tmp_path):
    import meshio

    run_example(tmp_path, "03_regional_spherical_mesh.py")
    mesh = meshio.read(tmp_path / "output/regional.msh")
    cells = mesh.cells_dict["tetra"]
    assert len(cells) > 0
    vertices = mesh.points[cells]
    assert np.all(np.linalg.det(vertices[:, 1:] - vertices[:, :1]) > 0)
    radii = np.linalg.norm(mesh.points, axis=1)
    np.testing.assert_allclose([radii.min(), radii.max()], [1 - 150 / 6371, 1])

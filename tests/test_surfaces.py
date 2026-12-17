import underworld3 as uw

from gptmesh.surfaces import fault_surface


def test_curved_surface_round_trip(tmp_path):
    samples = [[99 + i / 10, -2 + j / 10, 15 + i * i + j]
               for i in range(4) for j in range(4)]
    patch = fault_surface("Patch", samples)
    assert patch.n_points == 16
    assert patch.n_triangles > 0
    path = str(tmp_path / "patch.vtk")
    patch.to_vtk(path)
    saved = uw.meshing.FaultSurface.from_vtk(path)
    assert saved.n_triangles == patch.n_triangles
    assert saved.n_points == patch.n_points

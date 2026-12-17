"""Execute the Python cells in isolation and verify the exported tetrahedral mesh."""

from itertools import combinations
from pathlib import Path

import h5py
import jupytext
from nbclient import NotebookClient
import numpy as np
import pytest
import pyvista as pv
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "meshing_scripts/embed_sumatra_slab2.py"
DEPTH = Path("data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/"
             "Slab2_TXT/sum_slab2_dep_02.23.18.xyz")


def regional_notebook():
    notebook = jupytext.read(SCRIPT, fmt="py:percent")
    settings = next(cell for cell in notebook.cells if "global_shell =" in cell.source)
    settings.source = settings.source.replace("global_shell = True", "global_shell = False")
    return notebook


def test_patch_embedding(tmp_path, monkeypatch):
    monkeypatch.delenv("PYVISTA_OFF_SCREEN", raising=False)
    notebook = regional_notebook()
    source = tmp_path / DEPTH
    source.parent.mkdir(parents=True)
    if (ROOT / DEPTH).exists():
        grid = np.loadtxt(ROOT / DEPTH, delimiter=",")
        x, y, _ = grid.T
        patch = grid[(100 <= x) & (x <= 101) & (-2 <= y) & (y <= -1)]
        np.savetxt(source, patch, delimiter=",")
    else:
        # A gently curved 21 by 21 patch for checkouts without the USGS data.
        x, y = np.meshgrid(np.arange(21) / 20, np.arange(21) / 20)
        grid = np.stack((100 + x, -2 + y, -35 - 35*x - 10*y**2), axis=-1)
        np.savetxt(source, grid.reshape(-1, 3), delimiter=",")

    # Exercise the whole notebook on a smaller regional domain.
    settings = next(cell for cell in notebook.cells if "shell_depth =" in cell.source)
    settings.source += """
shell_depth = 175
southwest, northeast = [99.5, -2.5], [101.5, -0.5]
far_size = 10.0
"""
    NotebookClient(notebook, timeout=480).execute(cwd=str(tmp_path))
    # Each plotting cell should return an interactive view to the kernel.
    widgets = [
        out for cell in notebook.cells for out in cell.get("outputs", [])
        if "application/vnd.jupyter.widget-view+json" in out.get("data", {})
    ]
    assert len(widgets) == 9
    states = notebook.metadata.widgets["application/vnd.jupyter.widget-state+json"]["state"]
    for widget in widgets:
        model = widget.data["application/vnd.jupyter.widget-view+json"]["model_id"]
        frame = states[model]["state"]
        assert states[frame["layout"].removeprefix("IPY_MODEL_")]["state"]["width"] == "100%"
        assert "aspect-ratio:" in frame["value"]
        assert 'width: calc(100%' in frame["value"]

    output = tmp_path / "output" / "sumatra_regional_0.25deg"
    assert (output / "section.png").read_bytes().startswith(b"\x89PNG")
    assert all(item.is_file() for item in output.iterdir())
    assert len(list(output.glob("*.html"))) == 8
    for page in output.glob("*.html"):
        assert "<html" in page.read_text().lower()
        assert page.with_suffix(".png").read_bytes().startswith(b"\x89PNG")

    volume = pv.read(output / "quality.vtu")
    slab = pv.read(output / "slab.vtk")
    grid = np.loadtxt(source, delimiter=",")
    grid = grid[np.isfinite(grid).all(axis=1)]
    quarter_degree = np.isclose(grid[:, :2] * 4, np.rint(grid[:, :2] * 4), rtol=0, atol=1e-7)
    lon, lat, z = grid[quarter_degree.all(axis=1)].T
    assert slab.n_points == len(z)
    assert (slab.n_points, slab.n_cells) == (25, 32)
    lon, lat = np.radians(lon), np.radians(lat)
    expected = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                                np.sin(lat))) * (1 + z[:, None] / 6371)
    np.testing.assert_allclose(slab.points, expected, rtol=0, atol=1e-12)
    radii = np.linalg.norm(volume.points, axis=1)
    np.testing.assert_allclose([radii.min(), radii.max()], [1 - 175/6371, 1])
    x, y, z = volume.points.T
    longitude = np.degrees(np.arctan2(y, x))
    np.testing.assert_allclose([longitude.min(), longitude.max()], [99.5, 101.5])
    with h5py.File(output / "quality.h5") as saved:
        # Native UW3 boundary labels also include edges and vertices.
        cones = saved["topology/cones"][:].ravel()
        exterior = 0
        for side in ("Upper", "Lower", "North", "South", "West", "East"):
            indices = next(iter(saved[f"labels/{side}"].values()))["indices"]
            count = np.count_nonzero(cones[indices[:].ravel()] == 3)
            assert count > 0
            exterior += count
        label = next(iter(saved["labels/Slab"].values()))
        assert label["indices"].size == slab.n_cells

    assert volume.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > 0
    distance, ids = cKDTree(volume.points).query(slab.points)
    assert distance.max() < 1e-12
    assert len(np.unique(ids)) == slab.n_points

    # Encode sorted vertex triples as integers to count shared faces.
    def keys(vertices):
        a, b, c = vertices.T
        return (a * volume.n_points + b) * volume.n_points + c

    tetra = np.sort(volume.cells_dict[pv.CellType.TETRA].astype(np.int64), axis=1)
    faces = np.concatenate([keys(tetra[:, cols]) for cols in combinations(range(4), 3)])
    faces.sort()
    # Every exterior triangle occurs once, every internal triangle twice.
    assert not np.any(faces[:-2] == faces[2:])
    assert faces.size - 2 * np.count_nonzero(faces[1:] == faces[:-1]) == exterior
    triangles = ids[slab.faces.reshape(-1, 4)[:, 1:]]
    targets = keys(np.sort(triangles, axis=1))
    assert np.unique(targets).size == slab.n_cells
    counts = np.searchsorted(faces, targets, "right") - np.searchsorted(faces, targets)
    assert np.all(counts == 2)


@pytest.mark.skipif(not (ROOT / DEPTH).exists(), reason="Needs the local Slab2 grid")
def test_full_regional_refinement(tmp_path):
    """Check the entire input and local refinement before the expensive cut."""
    source = tmp_path / DEPTH
    source.parent.mkdir(parents=True)
    source.symlink_to(ROOT / DEPTH)
    notebook = regional_notebook()
    cut = next(i for i, cell in enumerate(notebook.cells)
               if ".add_conforming_sheet(" in cell.source)
    notebook.cells = notebook.cells[:cut]
    NotebookClient(notebook, timeout=480).execute(cwd=str(tmp_path))

    output = tmp_path / "output/sumatra_regional_0.25deg"
    slab = pv.read(output / "slab.vtk")
    assert (slab.n_points, slab.n_cells, slab.n_open_edges) == (4601, 8672, 528)
    grid = pv.read(output / "refined.vtu")
    assert grid.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > 0
    depths = 6371 * (1 - np.linalg.norm(slab.points, axis=1))
    directions = slab.points / np.linalg.norm(slab.points, axis=1)[:, None]
    centres = grid.cell_centers().points
    trench = cKDTree(directions[depths <= 6])
    footprint = cKDTree(directions[depths < 128])
    near = np.isfinite(trench.query(centres, distance_upper_bound=20/6371)[0])
    far = np.isinf(footprint.query(centres, distance_upper_bound=500/6371)[0])
    tetra = grid.cells_dict[pv.CellType.TETRA]
    for mask, lower, upper in [(near, 4, 25), (far, 60, 220)]:
        assert mask.any()
        vertices = grid.points[tetra[mask]]
        lengths = [np.linalg.norm(vertices[:, i] - vertices[:, j], axis=1)
                   for i, j in combinations(range(4), 2)]
        assert lower < 6371 * np.median(lengths) < upper

    containing = grid.find_containing_cell(slab.points)
    assert np.all(containing >= 0)
    assert not list(output.glob("background*"))
    assert not (output / "embedded.h5").exists()
    assert not (output / "quality.h5").exists()


@pytest.mark.skipif(not (ROOT / DEPTH).exists(), reason="Needs the local Slab2 grid")
def test_sumatra_ribbon(tmp_path):
    """The complete 21 by 21 patch must remain inside the unsplit band."""
    source = tmp_path / DEPTH
    source.parent.mkdir(parents=True)
    source.symlink_to(ROOT / DEPTH)
    notebook = jupytext.read(SCRIPT, fmt="py:percent")
    end = next(i for i, cell in enumerate(notebook.cells) if "def sumatra_ribbon" in cell.source)
    notebook.cells = notebook.cells[:end+1]
    notebook.cells[-1].source += "\nribbon = sumatra_ribbon()"
    NotebookClient(notebook, timeout=240).execute(cwd=str(tmp_path))

    folder = tmp_path / "output/sumatra_ribbon_5km"
    volume = pv.read(folder / "mesh.vtu")
    zone = np.flatnonzero(volume["WeakZone"])
    band = np.flatnonzero(volume["Band"])
    assert volume["ScaledJacobian"].min() > 0
    assert len(band) == 22 * 22 * 12
    assert 0 < len(zone) < len(band) and np.isin(zone, band).all()
    assert pv.read(folder / "weak_zone.vtu").n_cells == len(zone)
    for view in ("ribbon", "section"):
        assert (folder / f"{view}.png").read_bytes().startswith(b"\x89PNG")
        assert "<html" in (folder / f"{view}.html").read_text().lower()

    with h5py.File(folder / "mesh.h5") as saved:
        for name, value, ids in [("Band", 71, band), ("WeakZone", 72, zone)]:
            np.testing.assert_array_equal(saved[f"labels/{name}/{value}/indices"][:].ravel(), ids)
        assert saved["labels/Slab/41/indices"].size == 798

    # The two corner faces excluded by UW3's split-ready label still exist.
    grid = np.loadtxt(source, delimiter=",")
    x, y, _ = grid.T
    patch = grid[(100 <= x) & (x <= 101) & (-2 <= y) & (y <= -1)]
    lon, lat, z = patch[np.lexsort((patch[:, 1], patch[:, 0]))].T
    lon, lat = np.radians(lon), np.radians(lat)
    points = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                              np.sin(lat))) * (1 + z[:, None] / 6371)
    distance, ids = cKDTree(volume.points).query(points)
    assert distance.max() < 1e-12
    tetra = volume.cells_dict[pv.CellType.TETRA][zone]
    on_sheet = np.isin(tetra, ids)
    faces = tetra[on_sheet.sum(axis=1) == 3]
    faces = np.sort(faces[np.isin(faces, ids)].reshape(-1, 3), axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    assert len(unique) == 800 and np.all(counts == 2)


@pytest.mark.skipif(not (ROOT / DEPTH).exists(), reason="Needs the local Slab2 grid")
@pytest.mark.parametrize("adaptive", [False, True])
def test_full_regional_ribbon(tmp_path, adaptive):
    """Check the regional ribbon and every shared mid-surface triangle."""
    source = tmp_path / DEPTH
    source.parent.mkdir(parents=True)
    source.symlink_to(ROOT / DEPTH)
    notebook = regional_notebook()
    settings = next(cell for cell in notebook.cells if "global_shell =" in cell.source)
    settings.source = settings.source.replace(
        'adaptive_ribbon = "--adaptive-ribbon" in sys.argv', f"adaptive_ribbon = {adaptive}"
    ).replace('regional_ribbon = "--regional-ribbon" in sys.argv or adaptive_ribbon',
              'regional_ribbon = True')
    end = next(i for i, cell in enumerate(notebook.cells) if 'info["n_slit_faces"]' in cell.source)
    notebook.cells = notebook.cells[:end+1]
    NotebookClient(notebook, timeout=480).execute(cwd=str(tmp_path))

    folder = tmp_path / "output/sumatra_regional_0.25deg_ribbon_5km"
    if adaptive:
        folder = folder / "adaptive"
    volume = pv.read(folder / "mesh.vtu")
    slab = pv.read(folder / "slab.vtk")
    assert (slab.n_points, slab.n_cells) == (4601, 8672)
    zone = np.flatnonzero(volume["WeakZone"])
    if adaptive:
        original = slab
        assert (folder / "06_refinement.html").is_file()
        slab = pv.read(folder / "refined_slab.vtk")
        parents = slab.cell_data["ParentFace"]
        np.testing.assert_array_equal(slab.points[:original.n_points], original.points)
        assert original.n_points < slab.n_points < 2 * original.n_points
        # Every child stays within the plane and bounds of its input face.
        a, b, c = original.points[original.regular_faces[parents]].transpose(1, 0, 2)
        basis = np.stack((b - a, c - a), axis=2)
        relative = slab.points[slab.regular_faces] - a[:, None, :]
        uv = relative @ np.linalg.pinv(basis).transpose(0, 2, 1)
        np.testing.assert_allclose(uv @ basis.transpose(0, 2, 1), relative, atol=1e-14)
        assert uv.min() >= -1e-11 and uv.sum(axis=2).max() <= 1 + 1e-11
        area = slab.compute_cell_sizes()["Area"]
        np.testing.assert_allclose(np.bincount(parents, weights=area),
                                   original.compute_cell_sizes()["Area"], rtol=1e-10, atol=0)
        assert volume["ScaledJacobian"][zone].min() >= 0.01
        a, b, c = original.points[original.regular_faces].transpose(1, 0, 2)
        expected = np.zeros_like(original.points)
        np.add.at(expected, original.regular_faces.ravel(), np.cross(b - a, c - a).repeat(3, axis=0))
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(slab["OffsetNormal"][:len(expected)], expected, atol=1e-12)
    assert len(zone) == pv.read(folder / "weak_zone.vtu").n_cells == 6 * slab.n_cells
    assert volume["ScaledJacobian"].min() > 0
    with h5py.File(folder / "mesh.h5") as saved:
        np.testing.assert_array_equal(saved["labels/WeakZone/72/indices"][:].ravel(), zone)
        assert saved["labels/Slab/41/indices"].size == slab.n_cells
        for side in ("Upper", "Lower", "North", "South", "West", "East"):
            assert next(iter(saved[f"labels/{side}"].values()))["indices"].size > 0

    distance, ids = cKDTree(volume.points).query(slab.points)
    assert distance.max() < 1e-12
    cells = volume.cells_dict[pv.CellType.TETRA][zone]
    faces = cells[np.isin(cells, ids).sum(axis=1) == 3]
    faces = np.sort(faces[np.isin(faces, ids)].reshape(-1, 3), axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    assert np.all(counts == 2)
    np.testing.assert_array_equal(unique, np.unique(np.sort(ids[slab.regular_faces], axis=1), axis=0))
    for view in ("ribbon", "section"):
        assert (folder / f"{view}.png").read_bytes().startswith(b"\x89PNG")
        assert "<html" in (folder / f"{view}.html").read_text().lower()


def test_ribbon_quality_repair(tmp_path):
    """Run the saved-mesh repair on a small regional grid and retain the input."""
    source = tmp_path / DEPTH
    source.parent.mkdir(parents=True)
    x, y = np.meshgrid(np.arange(5) / 4, np.arange(5) / 4)
    grid = np.stack((100 + x, -2 + y, -35 - 35*x - 10*y**2), axis=-1)
    np.savetxt(source, grid.reshape(-1, 3), delimiter=",")

    notebook = regional_notebook()
    settings = next(cell for cell in notebook.cells if "shell_depth =" in cell.source)
    settings.source += """
regional_ribbon = True
output = output.with_name(output.name + "_ribbon_5km")
output.mkdir()
shell_depth = 175
southwest, northeast = [99.5, -2.5], [101.5, -0.5]
far_size = 10.0
"""
    end = next(i for i, cell in enumerate(notebook.cells) if 'info["n_slit_faces"]' in cell.source)
    notebook.cells = notebook.cells[:end+1]
    notebook.cells[-1].source += "\nrepaired = repair_ribbon()\nsubdivided = repair_ribbon(subdivide=True)"
    notebook.cells[-1].source += "\nexterior = repair_ribbon(exterior=True)"
    notebook.cells[-1].source += "\nsteiner = repair_ribbon(steiner=True)"
    NotebookClient(notebook, timeout=480).execute(cwd=str(tmp_path))

    folder = tmp_path / "output/sumatra_regional_0.25deg_ribbon_5km"
    original = pv.read(folder / "mesh.vtu")
    repaired = pv.read(folder / "quality/mesh.vtu")
    assert original["WeakZone"].sum() == 6 * 32
    assert repaired["ScaledJacobian"].min() > 0
    assert (repaired["ScaledJacobian"] < 0.01).sum() <= (original["ScaledJacobian"] < 0.01).sum()
    with h5py.File(folder / "quality/mesh.h5") as saved:
        assert saved["labels/Slab/41/indices"].size == 32
        assert saved["labels/WeakZone/72/indices"].size == repaired["WeakZone"].sum()

    exterior = pv.read(folder / "exterior/mesh.vtu")
    assert exterior["ScaledJacobian"].min() > 0
    assert exterior["WeakZone"].sum() == repaired["WeakZone"].sum()
    assert (exterior["ScaledJacobian"] < 0.01).sum() <= (repaired["ScaledJacobian"] < 0.01).sum()

    subdivided = pv.read(folder / "subdivision/mesh.vtu")
    np.testing.assert_array_equal(subdivided.points, repaired.points)
    assert subdivided["ScaledJacobian"].min() > 0

    def exterior_cells(volume):
        outside = ~volume["WeakZone"].astype(bool)
        return np.sort(volume.cells_dict[pv.CellType.TETRA][outside], axis=1)

    np.testing.assert_array_equal(exterior_cells(subdivided), exterior_cells(repaired))
    with h5py.File(folder / "subdivision/mesh.h5") as saved:
        assert saved["labels/Slab/41/indices"].size == 32
        assert saved["labels/WeakZone/72/indices"].size == subdivided["WeakZone"].sum()

    steiner = pv.read(folder / "steiner/mesh.vtu")
    np.testing.assert_array_equal(steiner.points[:subdivided.n_points], subdivided.points)
    np.testing.assert_array_equal(exterior_cells(steiner), exterior_cells(subdivided))
    assert steiner["ScaledJacobian"].min() > 0
    old_q = np.sort(subdivided["ScaledJacobian"][subdivided["WeakZone"].astype(bool)])
    new_q = np.sort(steiner["ScaledJacobian"][steiner["WeakZone"].astype(bool)])
    low = new_q[new_q < 0.01]
    assert len(low) <= (old_q < 0.01).sum()
    assert np.all(low >= old_q[:len(low)] - 1e-12)
    assert len(np.unique(steiner.cells_dict[pv.CellType.TETRA])) == steiner.n_points
    with h5py.File(folder / "steiner/mesh.h5") as saved:
        assert saved["labels/Slab/41/indices"].size == 32
        assert saved["labels/WeakZone/72/indices"].size == steiner["WeakZone"].sum()

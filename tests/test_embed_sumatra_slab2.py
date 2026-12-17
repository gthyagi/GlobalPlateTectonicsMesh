"""Execute the Python cells in isolation and verify the exported tetrahedral mesh."""

from itertools import combinations
from pathlib import Path

import h5py
import jupytext
from nbclient import NotebookClient
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "meshing_scripts/embed_sumatra_slab2.py"
DEPTH = Path("data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/"
             "Slab2_TXT/sum_slab2_dep_02.23.18.xyz")


def test_slab_embedding(tmp_path, monkeypatch):
    monkeypatch.delenv("PYVISTA_OFF_SCREEN", raising=False)
    notebook = jupytext.read(SCRIPT, fmt="py:percent")
    source = tmp_path / DEPTH
    source.parent.mkdir(parents=True)
    if (ROOT / DEPTH).exists():
        source.symlink_to(ROOT / DEPTH)
    else:
        # A gently curved 21 by 21 patch for checkouts without the USGS data.
        x, y = np.meshgrid(np.arange(21) / 20, np.arange(21) / 20)
        grid = np.stack((100 + x, -2 + y, -55 - 35*x - 10*y**2), axis=-1)
        np.savetxt(source, grid.reshape(-1, 3), delimiter=",")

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

    output = tmp_path / "output" / "sumatra_slab2_mesh"
    assert (output / "section.png").read_bytes().startswith(b"\x89PNG")
    assert all(item.is_file() for item in output.iterdir())
    assert len(list(output.glob("*.html"))) == 8
    for page in output.glob("*.html"):
        assert "<html" in page.read_text().lower()
        assert page.with_suffix(".png").read_bytes().startswith(b"\x89PNG")

    volume = pv.read(output / "embedded.vtu")
    slab = pv.read(output / "slab.vtk")
    grid = np.loadtxt(source, delimiter=",")
    lon, lat, z = grid[np.isfinite(grid).all(axis=1)].T
    assert slab.n_points == len(z)
    if (ROOT / DEPTH).exists():
        assert (slab.n_points, slab.n_cells) == (115512, 228367)
    else:
        assert slab.n_cells == 800
    lon, lat = np.radians(lon), np.radians(lat)
    expected = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                                np.sin(lat))) * (1 + z[:, None] / 6371)
    np.testing.assert_allclose(slab.points, expected, rtol=0, atol=1e-12)
    radii = np.linalg.norm(volume.points, axis=1)
    np.testing.assert_allclose([radii.min(), radii.max()], [1 - 1000/6371, 1])
    x, y, z = volume.points.T
    longitude = np.degrees(np.arctan2(y, x))
    np.testing.assert_allclose([longitude.min(), longitude.max()], [87, 138])
    with h5py.File(output / "embedded.h5") as saved:
        exterior = 0
        for side in ("Upper", "Lower", "North", "South", "West", "East"):
            indices = next(iter(saved[f"labels/{side}"].values()))["indices"]
            assert indices.size > 0
            exterior += indices.size
        label = next(iter(saved["labels/Slab"].values()))
        assert label["indices"].size == slab.n_cells

    assert volume.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > 0
    distance, ids = cKDTree(volume.points).query(slab.points)
    assert distance.max() < 1e-12
    assert len(np.unique(ids)) == slab.n_points

    # Encode sorted vertex triples as integers to count millions of faces.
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

"""Execute the Python cells in isolation and verify the exported tetrahedral mesh."""

from collections import Counter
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

    NotebookClient(notebook, timeout=180).execute(cwd=str(tmp_path))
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
    assert (slab.n_points, slab.n_cells) == (441, 800)
    with h5py.File(output / "embedded.h5") as saved:
        label = next(iter(saved["labels/Slab"].values()))
        assert label["indices"].size == slab.n_cells

    tetra = volume.cells_dict[pv.CellType.TETRA]
    vertices = volume.points[tetra]
    assert np.all(np.linalg.det(vertices[:, 1:] - vertices[:, :1]) > 0)

    # File formats may renumber vertices. Compare the actual triangle connectivity.
    distance, ids = cKDTree(volume.points).query(slab.points)
    assert distance.max() < 1e-12
    assert len(np.unique(ids)) == slab.n_points
    faces = Counter(face for cell in np.sort(tetra) for face in combinations(cell, 3))
    triangles = ids[slab.faces.reshape(-1, 4)[:, 1:]]
    assert all(faces[tuple(sorted(t))] == 2 for t in triangles)

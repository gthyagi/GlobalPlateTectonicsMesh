# Global Plate Tectonics Mesh

[embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) tests
UW3's native `add_conforming_sheet()` with the full Sumatra Slab2 surface.
It builds a regional spherical mesh from 87°E, 16°S to 138°E, 31°N and
1,000 km deep. UW3 grades the mesh from 0.85 km target edges near the
shallowest samples to 110 km in the far field. The original slab triangles
are passed to UW3 unchanged.

**Full Sumatra mesh.** At `clearance=0.30`, UW3 closes the cavity on check 17
and embeds all 228,367 triangles as the internal `Slab` surface.
The mesh grows from 3,070,448 to 4,571,108 tetrahedra. Five cells in the
initial export have scaled Jacobians below 0.0001.

## Requirements

- UW3 built from [feature/slab2-fault-surfaces](https://github.com/gthyagi/underworld3/tree/feature/slab2-fault-surfaces) with NumPy, SciPy, h5py and PyVista with Trame.
- The [Sumatra depth grid](data/README.md), linked under `data/`.

## Run the Sumatra example

From the repository root, activate your UW3 environment and run the script.
Adjust the Pixi manifest path to match your UW3 checkout.

```sh
pixi shell --as-is -e amr-dev --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml
python meshing_scripts/embed_sumatra_slab2.py
```

In VS Code, select the UW3 kernel and use **Run Cell** to interact with
plots below each cell in the Jupyter Interactive Window. **Run Python File**
opens separate windows instead. Press **Q** to advance through those plots.

The script saves the input surface (`slab.vtk`), refined background
(`refined.vtu`) and plots in `output/sumatra_slab2_mesh/`. Only a successful
cut produces an embedded mesh (`embedded.h5` and `embedded.vtu`).
Coordinates are in Earth radii (6,371 km).

## Repair the five lowest-quality cells

After embedding, run `python meshing_scripts/repair_sumatra_mesh.py`.
It moves only interior vertices and saves `repaired.h5`, `repaired.vtu` and
`repair_quality.csv` beside the original files. All five reach a scaled
Jacobian of 0.0101. The new mesh minimum is 0.000132.

## Improve the remaining cells below 0.01

Run `python meshing_scripts/improve_sumatra_mesh.py` after the five-cell repair.
It saves `improved.h5`, `improved.vtu` and `quality_1011.csv` in the same folder.
Of 1,011 cells, 949 now exceed 0.01. The other 62 have all four vertices on
the fixed slab. Open `slab_locked.html` to see their locations.

## Retriangulate the last 62 cells

After smoothing, run `python meshing_scripts/retriangulate_sumatra.py`
or use a fresh UW3 kernel. UW3's `mesh.improve_mesh_quality()` changes
local connectivity while keeping all existing vertices and labelled faces.
The full run produced `quality.h5` and `quality.vtu` with 4,571,341 tetrahedra
and a minimum scaled Jacobian of 0.0100153.

## Inspect the cavity

With both input files saved, run `python meshing_scripts/diagnose_sumatra_cavity.py`
in the same environment (Python 3.12). This serial diagnostic uses private UW3
functions and writes PyVista views and CSV traces to
`output/sumatra_cavity/native/`. It records the last repair at each
clearance and stops before the volume refill.

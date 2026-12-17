# Global Plate Tectonics Mesh

[embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) tests
UW3's native `add_conforming_sheet()` with the full Sumatra Slab2 surface.
It builds a regional spherical mesh from 87°E, 16°S to 138°E, 31°N and
1,000 km deep. UW3 grades the mesh from 0.85 km target edges near the
shallowest samples to 110 km in the far field. The original slab triangles
are passed to UW3 unchanged.

**Current result.** The full background has 3,070,448 tetrahedra.
Median tetrahedron edges measure 1.69 km near the shallowest samples and
149 km in the far field. The 800-triangle test patch embeds successfully.
For the full slab, UW3 stops after 20 cavity growth rounds at both
`clearance=0.30` and `0.45`. The cutaway shows the input surface.

## Requirements

- UW3 built from [feature/slab2-fault-surfaces](https://github.com/gthyagi/underworld3/tree/feature/slab2-fault-surfaces) with NumPy, SciPy and PyVista with Trame.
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

## Inspect the cavity

With both input files saved, run `python meshing_scripts/diagnose_sumatra_cavity.py`
in the same environment (Python 3.12). This serial diagnostic uses private UW3
functions and writes PyVista views and CSV traces to `output/sumatra_cavity/`.
Continuing the stock repair passes on checks 23 and 21 at clearances 0.30
and 0.45. An experimental [smaller-sector repair](https://doi.org/10.1080/19942060.2016.1174888)
passes on checks 15 and 16. Neither test refills the cavity.

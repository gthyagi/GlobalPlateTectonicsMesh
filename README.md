# Global Plate Tectonics Mesh

[embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) tests
UW3's native `add_conforming_sheet()` with the full Sumatra Slab2 surface.
It builds a regional spherical mesh from 87°E, 16°S to 138°E, 31°N and
1,000 km deep. UW3's `adapt()` refines around samples up to 40 km deep
as a proxy for the trench.

**Current result** — The 800-triangle test patch embeds successfully.
With two local refinement levels the full sheet still reaches the domain
wall during remeshing. Orange points in `04_refined.html` mark samples
in boundary tetrahedra. The cutaway shows the input surface.

## Requirements

- UW3 with 3D mesh adaptation, NumPy, SciPy and PyVista with Trame.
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

# Global Plate Tectonics Mesh

[embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) embeds the
full Sumatra Slab2 surface in a regional Underworld3 (UW3) spherical shell.
The UW3 `RegionalSphericalBox` template has corners at 87°E, 16°S and
138°E, 31°N and extends 1,000 km deep. The script builds tetrahedra
around the slab and imports them into UW3 with six exterior boundaries
and the internal face label `Slab`.

**Geometry prototype.** The two radial layers produce elongated cells.
Refine the volume and check mesh quality before running a flow model.

## Requirements

- UW3 with NumPy, SciPy, meshio and PyVista with Trame.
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

Find the labelled mesh (`embedded.h5`), tetrahedra (`embedded.vtu`),
slab (`slab.vtk`) and interactive HTML views in `output/sumatra_slab2_mesh/`.
Mesh coordinates are in Earth radii (6,371 km).

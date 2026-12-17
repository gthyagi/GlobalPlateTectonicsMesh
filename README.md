# Global Plate Tectonics Mesh

[Embed a Slab2 surface in an Underworld3 mesh](meshing_scripts/embed_slab2.ipynb)
is a single Jupyter notebook. It uses the Sumatra depth grid to construct
a curved, open interface inside a regional tetrahedral mesh.

## Run the notebook

1. [Link the USGS Slab2 data](data/README.md) from the repository root.
2. Open the notebook in VS Code and select the Python kernel in the UW3
   checkout at `.pixi/envs/amr-dev/bin/python`. The terminal profile
   `uw3_activate` is local to this workspace. The notebook kernel is a
   separate selection.
3. Choose **Run All** in a fresh kernel. Run in serial from the repository
   root or the notebook directory. The last cell plots a cross-section.

Tested with Python 3.12 and UW3 commit `90be8a33`. The installed UW3
must provide `Mesh.add_conforming_sheet`. From another checkout you can
launch Jupyter in an existing UW3 Pixi environment by adjusting this path.

```sh
pixi shell --as-is --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml -e amr-dev
python -m jupyter lab meshing_scripts/embed_slab2.ipynb
```

## What the mesh represents

The notebook uses a 6,371 km sphere for both the geographical conversion
and the background mesh. This keeps the depth convention explicit. For an
ellipsoidal reference, change both the conversion and the mesh geometry.

The 1° × 1° patch has complete coverage. UW3 triangulates the 441 samples,
then `background.add_conforming_sheet(...)` inserts the 800 triangles as
internal faces labelled `Slab`. Each face has a tetrahedron on either side.
The interface has no thickness. The nodes remain connected and no slip law
is applied. Extending to the full slab requires respecting its outline,
gaps and proximity to the domain boundary.

## Outputs and validation

Rerunning replaces files in `output/slab2/`.

| File | Contents |
| --- | --- |
| `background.msh` | Spherical mesh before embedding |
| `embedded.h5` | PETSc mesh with the Slab label |
| `embedded.vtu` | Tetrahedral volume for viewing |
| `slab.vtk` | Original triangulated interface |
| `section.png` | Cross-section through the volume and interface |

In the activated terminal, run `python -m pytest -q` to execute the notebook
in a temporary directory. The test checks the saved label, tetrahedron
orientation and connectivity of every slab triangle. It uses a synthetic
patch when the local Slab2 file is unavailable.

The [legacy branch](https://github.com/gthyagi/GlobalPlateTectonicsMesh/tree/legacy)
preserves the earlier volumetric experiments.

# Global Plate Tectonics Mesh

[embed_sumatra_slab2_in_spherical_mesh.py](meshing_scripts/embed_sumatra_slab2_in_spherical_mesh.py) is a single Python script
organised into notebook-style code cells (`# %%`) and explanatory Markdown
cells (`# %% [markdown]`). It embeds a curved Sumatra slab interface in a
regional Underworld3 tetrahedral mesh.

## Run in VS Code

1. [Link the USGS Slab2 data](data/README.md) from the repository root.
2. Open the Python file with the Python and Jupyter extensions enabled.
   Select **Run Cell** above the first code cell. In the Interactive Window,
   select the UW3 kernel at `.pixi/envs/amr-dev/bin/python` in the UW3 checkout.
3. Run the remaining cells in order or choose **Run All Cells** in a fresh
   kernel. Start in the repository root or the `meshing_scripts/` directory.

## Run as a Python script

From the repository root in the local `uw3_activate` terminal, run
`python meshing_scripts/embed_sumatra_slab2_in_spherical_mesh.py`. The script saves the visualisations
without opening any windows. To activate Pixi manually, adjust the manifest
path for your UW3 checkout and run the following commands.

```sh
pixi shell --as-is --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml -e amr-dev
python meshing_scripts/embed_sumatra_slab2_in_spherical_mesh.py
```

Run in serial. Tested with Python 3.12 and UW3 commit `90be8a33`.
The installed UW3 must provide `Mesh.add_conforming_sheet`.

## Explore the mesh in 3D

UW3 converts the volume meshes with `vis.mesh_to_pv_mesh` and extracts the
embedded interface with `vis.labelled_facets_to_pv_mesh`. PyVista renders
these objects directly in memory.

Each stage includes a PyVista view. Drag to rotate, shift-drag to pan and
scroll to zoom. The script uses the Trame HTML exporter in `amr-dev`.
If your viewer blocks interactive frames, set `backend = "static"` in the
settings cell and rerun. Open any HTML file in `sumatra_slab2_spherical_mesh_output/`
in a browser for independent interaction.

| View | What to inspect |
| --- | --- |
| 01 Sumatra | Depth across the full slab and the location of the selected patch |
| 02 Samples | The 441 depth samples before triangulation |
| 03 Triangles | Connectivity and curvature of the input sheet |
| 04 Background | The original spherical volume mesh |
| 05 Cutaway | The input sheet in orange against the clipped tetrahedra |
| 06 Labelled faces | The actual UW3 `Slab` faces and their free perimeter |
| 07 Saved mesh | Two intersecting slices through the exported volume |
| 08 Section | The intersection of the labelled sheet with the central section |

## What the mesh represents

The script uses a 6,371 km sphere for both the geographical conversion
and the background mesh. This keeps the depth convention explicit. For an
ellipsoidal reference, change both the conversion and the mesh geometry.

The 1° × 1° patch has complete coverage. UW3 triangulates the 441 samples,
then `background.add_conforming_sheet(...)` inserts the 800 triangles as
internal faces labelled `Slab`. Each face has a tetrahedron on either side.
The interface has no thickness. The nodes remain connected and no slip law
is applied. Extending to the full slab requires respecting its outline,
gaps and proximity to the domain boundary.

## Outputs and validation

Rerunning replaces files in `sumatra_slab2_spherical_mesh_output/`.

| File | Contents |
| --- | --- |
| `01_*` through `08_*` | Eight interactive HTML scenes with matching PNG previews |
| `background.vtu` | Background mesh for external viewers |
| `background.msh` | Spherical mesh before embedding |
| `embedded.h5` | PETSc mesh with the Slab label |
| `embedded.vtu` | Tetrahedral volume for viewing |
| `slab.vtk` | Original triangulated interface |
| `section.png` | Cross-section through the volume and interface |

In the activated terminal, run `python -m pytest -q` to execute the Python cells via Jupytext
in a temporary directory. The test checks the saved label, tetrahedron
orientation and connectivity of every slab triangle. It uses a synthetic
patch when the local Slab2 file is unavailable.

The [legacy branch](https://github.com/gthyagi/GlobalPlateTectonicsMesh/tree/legacy)
preserves the earlier volumetric experiments.

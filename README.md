# Global Plate Tectonics Mesh

Build Underworld3 (UW3) meshes from geological datasets.

[embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) embeds a
curved patch of the Sumatra slab in a regional spherical mesh using USGS Slab2 data.

## Requirements

- A UW3 build with `Mesh.add_conforming_sheet`, NumPy and PyVista with Trame.
- The [Sumatra depth grid](data/README.md), linked under `data/`.

## Run the Sumatra example

From the repository root, activate your UW3 environment and run the script.
Adjust the Pixi manifest path to match your UW3 checkout.

```sh
pixi shell --as-is -e amr-dev --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml
python meshing_scripts/embed_sumatra_slab2.py
```

In VS Code, select the local UW3 kernel for **Run Cell**. Both **Run Cell**
and **Run Python File** open native PyVista windows. Press **Q** in the
plot to finish the cell or advance the script. HTML views are also saved
in `output/sumatra_slab2_mesh/`.

## Repository layout

- [data/](data/README.md) — dataset descriptions and setup
- [meshing_scripts/](meshing_scripts/) — Python scripts with notebook-style cells
- [tests/](tests/) — mesh validation tests
- `output/` — locally generated meshes and visualisations

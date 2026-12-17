# Global Plate Tectonics Mesh

[embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) embeds the entire
[Sumatra Slab2 grid](data/README.md) as an internal surface in a global mantle shell (3,480–6,371 km).
UW3 refines near the trench, smooths free interior vertices and reconnects
poor-quality tetrahedra while keeping the slab and outer boundaries fixed.

## Run

Use the [UW3 fault-surfaces branch](https://github.com/gthyagi/underworld3/tree/feature/slab2-fault-surfaces).
From this repository, adjust the checkout path if needed.

```sh
pixi shell --as-is -e amr-dev --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml
python meshing_scripts/embed_sumatra_slab2.py
```

In VS Code, use **Run Cell** with a fresh UW3 kernel for inline plots.
In a terminal, press **Q** to advance or set `PYVISTA_OFF_SCREEN=true` for batch runs.

## Output

Open `output/sumatra_global/quality.h5` in UW3 or `quality.vtu` in PyVista
or ParaView. Coordinates are in Earth radii (6,371 km).

Set `global_shell = False` in the settings cell for the regional mesh in
`output/sumatra_slab2_mesh/`.

For optional [cavity diagnostics](https://github.com/gthyagi/underworld3/blob/feature/slab2-fault-surfaces/scripts/sessions/diagnose_sumatra_cavity.py),
run the UW3 script here with `SUMATRA_MESH_DIR=output/sumatra_global`.

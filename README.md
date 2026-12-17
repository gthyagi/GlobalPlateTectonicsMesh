# Global Plate Tectonics Mesh

[embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) embeds the
[Sumatra Slab2 grid](data/README.md) as an internal surface in a global mantle shell (3,480–6,371 km).
For faster tests, the script samples the original 0.05° grid at 0.25° (4,601 points).
Set `spacing = 0.05` for full resolution. The test mesh uses coarser trench
refinement and UW3's `fixed_wall=True` to preserve the outer surface during embedding.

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

Open `output/sumatra_global_0.25deg/quality.h5` in UW3 or `quality.vtu` in PyVista
or ParaView. Coordinates are in Earth radii (6,371 km).

Set `global_shell = False` in the settings cell for the regional mesh in
`output/sumatra_regional_0.25deg/`.

For optional [cavity diagnostics](https://github.com/gthyagi/underworld3/blob/feature/slab2-fault-surfaces/scripts/sessions/diagnose_sumatra_cavity.py),
run the UW3 script here with `SUMATRA_MESH_DIR=output/sumatra_global_0.25deg`.

## 5 km ribbon test

Run `python meshing_scripts/embed_sumatra_slab2.py --ribbon` or execute the
setup cells through the optional ribbon cell and call `ribbon = sumatra_ribbon()`.
This uses a complete 0.05° patch (100–101°E, 2–1°S) and leaves the nodes unsplit.

Open `ribbon.html` and `section.html` in `output/sumatra_ribbon_5km/`.
Orange marks the candidate weak zone (`WeakZone`, 72). The full `Band` (71)
includes an extrapolated margin. No viscosity or slip law is assigned.

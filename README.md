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

## 5 km weak zone

Run `python meshing_scripts/embed_sumatra_slab2.py --regional-ribbon`.
In VS Code, set `regional_ribbon = True` in the settings and run through
**Full regional weak zone**. Restart the kernel after rebuilding UW3.

UW3's `place_fault_ribbon()` offsets the full 0.25° surface by ±2.5 km
along vertex normals. The unsplit zone follows the sampled outline with no
extra margin. `Slab` (41) labels the middle faces and `WeakZone` (72) labels
the cells. No rheology is assigned.

In `output/sumatra_regional_0.25deg_ribbon_5km/`, open `ribbon.html` for the
regional view or `section.html` for the orange zone and navy mid-surface.
Use `mesh.h5` in UW3 or `mesh.vtu` and `weak_zone.vtu` in PyVista.

Run `python meshing_scripts/embed_sumatra_slab2.py --repair-ribbon` on the saved
mesh, or call `repair_ribbon()` after the setup and repair cells. UW3 smooths
free vertices and tries local reconnections. The script checks labelled faces,
thickness and volumes, then leaves the repaired files in `quality/` alongside
the original files. Inspect `ScaledJacobian` before modelling. The 0.01 target
is best effort.

For a second pass, run `python meshing_scripts/embed_sumatra_slab2.py --subdivide-ribbon`
or call `repair_ribbon(subdivide=True)`. The script reads `quality/mesh.h5` and calls
UW3's `improve_ribbon_quality()` to reconnect adjacent prisms without moving
vertices. Results go in `subdivision/`. Use the `Slab` face label to
identify the interface. Some new tetrahedra have four vertices on the curved
sheet, so vertex membership alone is ambiguous.

To test interior Steiner points, run
`python meshing_scripts/embed_sumatra_slab2.py --steiner-ribbon` or call
`repair_ribbon(steiner=True)`. This reads `subdivision/mesh.h5` and writes
to `steiner/`. Original vertices and labelled faces stay fixed.

Recheck quality after changing `spacing`. With a 5 km ribbon, the unmodified
0.10° extrusion had 128 cells below 0.01 and the 0.05° extrusion had none.
These counts exclude the regional mesh surrounding the ribbon.

### Small patch

Run `python meshing_scripts/embed_sumatra_slab2.py --ribbon` or execute the
setup cells through the optional ribbon cell and call `ribbon = sumatra_ribbon()`.
This uses a complete 0.05° patch (100–101°E, 2–1°S) and leaves the nodes unsplit.

Open `ribbon.html` and `section.html` in `output/sumatra_ribbon_5km/`.
Orange marks the candidate weak zone (`WeakZone`, 72). The full `Band` (71)
includes an extrapolated margin. No viscosity or slip law is assigned.

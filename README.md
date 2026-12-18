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

For the full 0.25° regional model, run

```sh
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon --repair-ribbon
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon --exterior-ribbon
```

In VS Code, restart the UW3 kernel, set `adaptive_ribbon = True` and run through
**Full regional weak zone**. Then call `repair_ribbon()` followed by
`repair_ribbon(exterior=True)`.

For another resolution, append `--spacing 0.05` (or another multiple of 0.05°)
to all three commands. In VS Code, change `spacing` in the settings cell.
UW3's `ribbon_background()` selects sizing samples independently of the slab
triangles. `clearance="auto"` chooses the cavity clearance from edge length
and ribbon width, retrying a volume mismatch up to twice.

UW3's `place_fault_ribbon(refine_to=0.01)` splits shared edges where the
predicted scaled Jacobian is too low. New nodes stay on the original triangles.
The two layers extend ±2.5 km along unit normals. `Slab` (41) labels the
mid-surface, `WeakZone` (72) the cells and `WeakZone_skin` (72) the outer faces.
No rheology is assigned. Check the surrounding mesh separately.

In `output/sumatra_regional_0.25deg_ribbon_5km/adaptive/`, open
`06_refinement.html` for the added nodes, `ribbon.html` for the regional view
and `section.html` for a cross-section. Each triangle in `refined_slab.vtk`
has a `ParentFace` index into `slab.vtk`. The second pass saves the repaired
`mesh.h5` and `mesh.vtu` in `quality/`. The last pass uses
`improve_ribbon_exterior("WeakZone", 72)` to repair surrounding tetrahedra
while keeping the ribbon fixed. Open the final mesh and views in `exterior/`.
When changing `spacing`, rerun all three steps and check the count below 0.01.

### Unrefined comparison

Run the same script with these options in order. Each step keeps its input.

| Option | Operation | Output below the regional ribbon folder |
|---|---|---|
| `--regional-ribbon` | Extrude the sampled triangles | Root |
| `--repair-ribbon` | Smooth and reconnect tetrahedra | `quality/` |
| `--subdivide-ribbon` | Reconnect neighbouring prisms | `subdivision/` |
| `--steiner-ribbon` | Test interior points | `steiner/` |

Use the `Slab` face label to identify the interface after reconnection.
Vertex membership alone is ambiguous on the curved sheet.

### Small patch

Run `python meshing_scripts/embed_sumatra_slab2.py --ribbon` or execute the
setup cells through the optional ribbon cell and call `ribbon = sumatra_ribbon()`.
This uses a complete 0.05° patch (100–101°E, 2–1°S) and leaves the nodes unsplit.

Open `ribbon.html` and `section.html` in `output/sumatra_ribbon_5km/`.
Orange marks the candidate weak zone (`WeakZone`, 72). The full `Band` (71)
includes an extrapolated margin. No viscosity or slip law is assigned.

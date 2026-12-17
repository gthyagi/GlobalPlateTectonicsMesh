# Global Plate Tectonics Mesh

Embed the full Sumatra Slab2 surface in a regional Underworld3 mesh.
The final mesh contains 4,571,341 tetrahedra and 228,367 internal `Slab`
faces. Its minimum scaled Jacobian is 0.0100153.

## Run from the repository root

Use the [UW3 fault-surfaces branch](https://github.com/gthyagi/underworld3/tree/feature/slab2-fault-surfaces)
and the [Sumatra depth grid](data/README.md). Adjust the Pixi path for your checkout.

```sh
pixi shell --as-is -e amr-dev --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml
python meshing_scripts/embed_sumatra_slab2.py
python meshing_scripts/improve_sumatra_mesh.py
python meshing_scripts/retriangulate_sumatra.py
```

Run the scripts in order to embed the slab, smooth interior vertices and
retriangulate the remaining poor-quality cells. Smoothing assumes the
cell counts from this Sumatra run.

In VS Code, use **Run Cell** with the UW3 kernel for inline plots.
In a terminal, press **Q** to advance through plots.

## Output

Open `output/sumatra_slab2_mesh/quality.h5` in UW3 or `quality.vtu` in
PyVista or ParaView. Coordinates are in Earth radii (6,371 km).
Generated files are local and ignored by Git.

For optional cavity diagnostics, run `python diagnostics/diagnose_sumatra_cavity.py`
with Python 3.12. It reads `slab.vtk` and `refined.vtu` and writes plots
and CSV traces to `output/sumatra_cavity/native/`.

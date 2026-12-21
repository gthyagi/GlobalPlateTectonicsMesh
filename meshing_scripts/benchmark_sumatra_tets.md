# Sumatra regional tetrahedral benchmark

Start with `radial` for a small background mesh. Use `slab` to concentrate
resolution near the Slab2 samples, or `slab7` for roughly 10 km median edges
there. All three use Gmsh 5.0.0 Delaunay, the default optimiser with
`Mesh.OptimizeThreshold = 0.5`, then Netgen. No manual repair is involved.

Run from the repository root in the local UW3 amr-dev setup with the Gmsh 5
launcher and the Sumatra Slab2 XYZ file in PlateTectonicsTools.

```sh
OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 -u meshing_scripts/benchmark_sumatra_tets.py --build slab
```

Omit `--build slab` for the full comparison. Use `--verify-only` to regenerate
the graded winners from `results.csv`. Files go to `output/gmsh5/sumatra_tets/`.
Use the binary MSH 4.1 files for named UW3 boundaries and VTU for cell quality.
Coordinates are in Earth radii.

## Scope and results

The shell spans 96–102° E and 2° S–2° N, from the surface to 2,891 km depth.
The benchmark follows the geometry of UW3's two-corner RegionalSphericalBox
and calls Gmsh directly to control the 3D algorithm and optimisation order.
Slab2 guides sizing only. There are no internal geological faces or volumes.

| Delaunay mesh | Tetrahedra | Minimum volume SJ | Minimum exterior SJ | Median edge near Slab2 |
|---|---:|---:|---:|---:|
| radial | 26,067 | 0.264620 | 0.638875 | — |
| slab | 75,163 | 0.265396 | 0.616774 | 14.12 km |
| slab7, separate calibration | 140,552 | 0.218396 | 0.622037 | 10.06 km |

Near-slab statistics use edge midpoints within 10 km of a Slab2 sample.
The input target is a size guide. Individual edges can exceed it.

## Comparison design

- Run Delaunay (1) and HXT (10) on one thread. Disable automatic optimisation
  during generation. Compare raw, default, Netgen alone and default then
  Netgen. Check that both branches start with identical coordinates and cells.
- Use a uniform 20 km control. For graded meshes use 20, 50 and 120 km
  targets for the shallow, upper mantle and lower mantle regions. Test
  analytical radial ramps beginning at 100 and 660 km, UW3 point samples
  by depth and the same samples plus a 10 km Slab2 target. Test grading
  rates of 0.15 and 0.20.
- Measure each cell in PyVista. Require scaled Jacobian strictly above 0.2
  on every tetrahedron and exterior triangle. Record generation and optimisation
  times separately, excluding quality checks and file transfers.
- Repeat the best minimum SJ case per graded field. Verify the mesh digest,
  reload through UW3/PETSc and check the six walls, volume label, closed
  exterior, vertex usage and both quality minima.

| Passing meshes out of seven per generator | Delaunay | HXT |
|---|---:|---:|
| Raw | 0 | 0 |
| Default | 1 | 0 |
| Netgen | 4 | 5 |
| Default then Netgen | 6 | 7 |

The combined sequence missed the threshold for Delaunay with depth samples
at grading 0.20 (one cell at 0.197034). Always check the final mesh.
A separate exploratory HXT optimisation pass at quality 0.55 crashed on a
Delaunay mesh after earlier optimisation passes. The benchmark excludes that
extra pass.

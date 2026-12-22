# Global Plate Tectonics Mesh

Our goal is to embed an **entire tectonic plate** in a spherical Underworld3
(UW3) mantle mesh. We want to follow the plate from its surface boundaries
into the mantle and resolve how it interacts with neighbouring plates.

## Plate geometry and datasets

The [data guide](data/README.md) explains how to access the local
`PlateTectonicsTools` collection through `data/PlateTectonicsTools`.

| Mesh component | Available datasets | What they constrain |
| --- | --- | --- |
| Oceanic crust | Hasterok plate polygons, GEBCO 2026 and [CRUST1.0](https://igppweb.ucsd.edu/~gabi/crust1.html) | Place the sediment basement and Moho beneath the seafloor. |
| Lithosphere | `global_gprv.shp` and seafloor age `interp_age.3.2g.nc` | Delineate geological provinces. A cooling model can estimate oceanic lithosphere thickness from age. |
| Slabs | USGS Slab2 depth, dip, strike and thickness grids | Trace the subducted plate in 3D. Slab thickness and the width of the weak zone are separate quantities. |
| Upper plate | Hasterok `plates.shp`, `PB2002_plates.json`, Slab2 and CRUST1.0 | Limit the crustal column to the available plate thickness in the forearc. |
| Plate boundaries | `plate_boundaries.shp`, `PB2002_steps.json` and `trenches_usgs_2017.csv` | Locate trenches, ridges, transforms and collision zones to label and refine the mesh. |

The LITHO1.0 notebooks in `gmsh_workflows/PlateBoundaries/` use the external
`litho1pt0` package to query layer depths. The collection contains the notebooks
but no standalone Moho or lithosphere–asthenosphere boundary grids.

## Plate boundary approaches

Our primary approach is to embed an interface as a **finite-width weak zone**.
Its physical width can stay fixed as the mesh resolution changes.

| Approach | Representation in UW3 |
| --- | --- |
| Finite-width weak zone | `place_fault_ribbon()` labels a band of cells for distributed shear. |
| Conforming surface | `add_conforming_sheet()` creates shared faces. Weakening adjacent cells makes the zone width depend on cell size. |
| Split-node fault | `add_fault()` duplicates nodes so a slip law can allow relative motion across the interface. |

## Current scope

Model 1 uses [SciPy for regular grids and stripy for spherical observations](meshing_scripts/sumatra_sampling.py).
GEBCO, seafloor age and smoothed plate bases use bilinear interpolation.
Slab2 and CRUST1.0 use spherical triangulations. The [benchmark](meshing_scripts/benchmark_sumatra_interpolation.py)
compares both raster methods on the same terrain mesh.

The [surface-first Model 1 build](meshing_scripts/sumatra_model1_surface_first.py)
uses the labelled surfaces and crust profiles in `output/gmsh5/hybrid_build/`
as a starting point. It fits the slab to the archived paired samples, blends
the Moho and lithospheric base across the trench, and closes eight material
shells before Gmsh 5 fills them. The new mesh and PyVista comparisons are in
`output/gmsh5/model1_surface_first/model1_full/`. Check `comparison.png` for
surface smoothness and `errors.png` for departures from the source geometry.
The largest discrepancies occur near the regional edges and in the slab Moho.

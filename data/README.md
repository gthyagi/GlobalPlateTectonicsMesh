# Geological inputs for UW3 meshing

The [Sumatra script](../meshing_scripts/embed_sumatra_slab2.py) uses one
depth grid. Slab thickness is optional because the interface is a surface.

## Local data directory

`data/PlateTectonicsTools` is a local symbolic link to the existing
`PlateTectonicsTools` directory alongside this repository. Git ignores the
link and the datasets. Editing files through the link changes the originals.

On a fresh checkout with the same sibling layout, run this once from the
repository root. If your data is elsewhere, replace the first argument with
the absolute path to your collection.

```sh
ln -s ../../PlateTectonicsTools data/PlateTectonicsTools
```

## Sumatra script input

Use the March 2018 USGS Slab2 distribution. The script expects this
file relative to the project root.

```text
data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT/sum_slab2_dep_02.23.18.xyz
```

The XYZ columns are longitude and latitude in degrees and signed depth
in kilometres, negative below the surface. The script keeps all 115,512
finite samples at 0.05° spacing, spanning 91.55–133.10°E and 11.45°S–26.70°N.
Depths range from 3.15 to 673.28 km.

Only triangles within a single grid cell receive the `Slab` label. The
finite grid defines the edge. The rounded clip polygon would exclude 55
samples within 0.004° of its boundary.

## Other inputs

The table uses paths relative to `Slab2_AComprehe/Slab2Distribute_Mar2018/`.
See the distribution's README for model limits.

| Dataset | When to use it |
| --- | --- |
| `Slab2_TXT/*_slab2_dep_*.xyz` | Surface geometry for 27 regional models. Select the region and date from its filename. |
| `Slab2Clips/sum_slab2_clp_02.23.18.csv` | Compare the grid edge with the published outline. This particular file contains whitespace-separated longitude and latitude pairs despite the CSV extension. |
| `Slab2_TXT/` files with `_str_` and `_dip_` | Compare strike and dip with orientations computed from the triangulated surface. |
| `Slab2_TXT/` files with `_unc_` and `_thk_` | Depth uncertainty helps assess confidence in the geometry. Thickness is useful for future finite-thickness models. |
| `Slab2_CONTOURS/sum_slab2_dep_02.23.18_contours.in` | Compare reconstructed depths with the supplied depth contours. |
| `Slab2Supp/` | Supplementary nodes for overturned parts of Izu-Bonin, Kermadec, Manila and Solomon Islands. A single depth per longitude and latitude cannot describe these folds. These files need separate handling. |

## Other available geological inputs

Paths below are relative to `data/PlateTectonicsTools/`. These are optional sources for future
work. The XYZ reader does not accept grids, polygons or trench files.

| Location | Contents and potential use |
| --- | --- |
| `sum_surf_09.21_slab2_output/` | Alternate Sumatra release. Pair `sum_slab2_surf_dep_09-21.grd` with `sum_slab2_surf_clp_09-21.csv`. The clip is comma-separated. Keep grids and masks from the same release together. |
| `slab2/misc/trenches/trenches_usgs_2017.csv` | Trench points with longitude, latitude, azimuth, boundary and slab code. Select `sum` to compare the shallow edge with the Sumatra trench. |
| `tectonicplates/GeoJSON/` | Bird PB2002 plate lines in `PB2002_boundaries.json` and polygons in `PB2002_plates.json` for surface constraints and plate labels. |
| `global_tectonics/plates&provinces/shp/` | Alternative plate model with `plate_boundaries.shp`, `plates.shp`, `oc_boundaries.shp` and `global_gprv.shp` for plate, ocean–continent and geological province boundaries. Quote paths containing `&` in the shell. |

The `gmsh_workflows/` and `tetgen_tools/` folders contain earlier meshing
experiments. Neither is needed for the script.

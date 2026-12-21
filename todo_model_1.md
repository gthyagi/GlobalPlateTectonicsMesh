# Recreate Sumatra Model 1 in UW3

Reconstruct the regional spherical model from Chapter 3 of the PhD thesis
and [Capitanio et al. (2025), Fig. 1c](https://doi.org/10.1038/s41467-025-65824-7).
Use the original `model_shapes_3d/model_83_120_-18_25_rot/` files as a reference.

## Coupled surface and volume repair

After the northern margin run with `--review-volume`, run the repair from
the repository root with a C++17 compiler available.

```sh
PYVISTA_OFF_SCREEN=true VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 -u meshing_scripts/sumatra_model1_repair.py
```

The pilot identifies large movements. The second pass bisects long edges
in those areas, adjusts shared interfaces and reconnects tetrahedra within
each material. The original review files remain in `northern_margin/`.

Open `output/model_1/quality_repair/comparison.html` to inspect the result.
The 385,517 triangles and 2,559,906 tetrahedra have minimum scaled Jacobians
of 0.200505 and 0.200300. All 38 wedge edges pass. The longest deep segment
is 2.495 km. The UW3 checkpoint `quality_mesh.h5` retains all 42 labels.

**Geometry review remains open.** The quality candidate exceeds the 1 km
movement limit at 6,336 original surface vertices. The largest shift is
28.34 km and the largest deep-curve shift is 6.57 km. Inspect `quality.json`
and the displacement field in `surfaces.vtp` before mechanical modelling.

## Deep tip at 2.5 km

The fixed-surface run writes to `output/model_1/northern_margin/`. Open
`sumatra_model1_surfaces.zip` for the surface mesh, ordered curves, PyVista
views and validation reports. To rebuild the surfaces, run the command below.
Use `--review-volume` in place of `--surfaces-only` to also fill and optimise
all six regions with the surface vertices fixed. The review VTU retains
the material IDs and cell quality. Check `10_acceptance.json` before use.

```sh
PYVISTA_OFF_SCREEN=true ./output/gmsh5/uw3-gmsh5 -u meshing_scripts/sumatra_model1_gmsh5.py --surfaces-only
```

The script follows the deepest connected rim on each horizon until it reaches
a side wall or crosses 300 km depth. It bisects shared edges to a maximum spacing
of 2.5 km and rounds the corners within the existing 1 km displacement budget.
The 2.5 km spacing applies to the three deep curves. The surrounding surfaces
and volume interiors retain variable resolution.

## Northern continental margin

Cells 21, 23 and 25 of the PhD notebook `create_uw_surfaces.ipynb` assign a
90 km base inside the Indian polygon. The archived slab reaches about 127 km
in the same area. Reconstruct the two depths separately and smooth the Indian
mask on a 2 km grid. An 8 km Gaussian scale and double weight for the dipping
profiles in the overlap gave a narrower transition than the earlier joint fit.
These are reconstruction choices. A least-squares adjustment reduces the slope
change across the common edge. The Australian mask remains unchanged.

Compare `basal_section.png` at 21.6° N and rotate `base_comparison.html`.
The two additional VTK masks classify incoming-base triangle centres by
the archived polygons. They do not create new material volumes.

| Distance to labelled surface, north of 19° N within 30 km of the trench | Prior 95th percentile | Current 95th percentile |
|---|---:|---:|
| Incoming plate, 239 samples | 17.47 km | 11.02 km |
| Slab base, 734 samples | 17.78 km | 15.75 km |

The largest incoming and dipping vertex shifts were 11.74 and 8.56 km during
reconstruction. All 383,292 triangles passed with a minimum scaled Jacobian of
0.200266. The largest bend along the join fell from 12.35° to 3.65°.
The source depths still conflict, so this is a fitted geological surface.

The fixed-surface review contains 2,556,224 positive tetrahedra. Of these,
31,206 score at or below 0.2. The smallest scaled Jacobian is 0.000118.
The 38 narrowest wedges cannot reach 0.2 without changing their geometry.
Inspect `08_sections.html`, `08_failures.csv` and `08_wedges.csv` before
revising the volume mesh. Mechanical modelling remains on hold.

## Earlier shared lithospheric base

The PhD notebook saves the oceanic and dipping slab bases separately. Where
they overlap at different depths, fit one local plane to both point clouds
using a 12 km Gaussian scale and weights adjusted for sampling density.
Use the fit within 30 km of the trench and taper to the original geometry
at 75 km. The two material labels share one continuous edge chain.

Open `basal_section.png` and `base_comparison.html` for the eastern section.
The comparison uses `east_join_2p5km/` as the previous run. See
`join_quality.json` for distances to each labelled patch and the combined base.

| Measure | Previous | Blended |
|---|---:|---:|
| 95th percentile bend across 1,359 shared edges | 77.03° | 1.30° |
| Oceanic sample distance to its label, 95th percentile within 30 km | 13.07 km | 8.68 km |
| Slab sample distance to its label, 95th percentile within 30 km | 12.57 km | 7.55 km |

The fit trades exact sample agreement for continuity. The largest basal
vertex shift was 38.40 km during reconstruction. The largest sample errors
are now 24.16 km on the oceanic side and 20.54 km on the slab side in the
north. The 1 km limit applies to subsequent quality repair. All 383,438
surface triangles exceed 0.2. Volume validation remains open.

## Earlier eastern basal join

At 119.73° E, 11.51° S the archived base lies at 143.55 km depth, seaward
of the old join. Fitting the first row of slab profiles reduced the distance
from 17.44 km to 3.7 m. Basal vertices moved up to 22.36 km during reconstruction.
The trench, wall vertices and deep input geometry stayed fixed. All 385,703
triangles exceed 0.2 scaled Jacobian. Volume validation remains open.

Open `base_comparison.html` and `basal_section.png` to compare with
`java_tip_2p5km/`. The archived oceanic and slab bases overlap at different
depths. Prioritising the slab reduced its 95th percentile error within 65 km
from 15.38 to 0.39 km. The oceanic value rose from 0.01 to 17.61 km.

## Earlier deep Java termination

The archived 640 km contour in `sum_slab2_dep_02.23.18_contours.in` identifies
the deep limb. The final top samples and their paired variable-thickness base
coordinates define the rim. Five basal vertices moved by up to 28.06 km
before refinement. The input trench, slab top and Moho stayed fixed.

At 110.77° E, 6.52° S the distance to the archived sample fell from 17.64 km
to 8.2 m. Within 65 km the 95th percentile fell from 14.45 to 3.50 km.
Open `base_comparison.html` to compare with `java_base_2p5km/`. All 385,466
triangles exceed 0.2 scaled Jacobian. The volume mesh has yet to be rebuilt.

## Earlier shallow Java join

The slab base extends seaward of the surface trench. Fitting the shared basal
join between 102° E and 110° E reduced the error at 106.20° E, 9.28° S from
18.48 to 0.61 km. Within 65 km the 95th percentile fell from 16.22 to 0.36 km.
Open `base_comparison.html` to compare with `slab_base_2p5km/`.

The reconstruction moved basal points up to 18.93 km. Where the two archives
overlap, the join favours the slab. Oceanic LAB samples over 1 km increased
from 3,212 to 3,554 while slab-base samples over 1 km fell from 9,950 to 9,357.
All 385,392 surface triangles exceed 0.2 and all six shells close. The volume
mesh still needs rebuilding for this geometry.

## Earlier eastern wall correction

The PhD notebook clips each horizon independently. At the eastern wall, the old
reconstruction converted lateral offset into depth and capped the result at
694.72 km. The corrected profiles remove that cap. Open `base_comparison.html`
to inspect the change against the archived samples.

Across 79,315 base samples, the original worst error fell from 62.68 to 0.51 km.
The 95th percentile fell from 6.69 to 4.05 km. The maximum is now 18.48 km at
106.20° E, 9.28° S. Rebuilding the profiles moved corresponding input points by
up to 157.40 km on the base and 64.14 km on the Moho, including motion along the
surface. The 1 km local adjustment limit applies after reconstruction.

All 385,906 triangles exceed 0.2 scaled Jacobian, with no detected intersections.
All six shells close and match their trial fills. Before optimisation, 88,018 of
3,023,073 tetrahedra still score at or below 0.2.

## Earlier tip-only run

The following results describe `output/model_1/tip_2p5km/`.

| Deep curve | Largest turn before | Largest turn after | Longest edge after |
|---|---:|---:|---:|
| Slab top | 84.9° | 26.0° | 2.495 km |
| Moho | 86.6° | 26.0° | 2.500 km |
| Lithosphere base | 90.5° | 27.6° | 2.497 km |

Open `deep_tip/tip.html` to compare the original and rounded bend.
`06_interfaces.vtp` contains the complete surface network. All 388,725 triangles
pass the quality check. The trench and original outer vertices remain fixed.
The local repair retains the earlier depth cap and the 62.68 km maximum
discrepancy with the archived slab base.

**Volume validation is still open.** All six trial fills match the surface
triangles, with 91,539 of 3,024,971 tetrahedra at or below 0.2 before optimisation.
Improve the transition from the tip to the coarser mantle before mechanical tests.

## Implemented workflow

Run the notebook-style `meshing_scripts/sumatra_model1_gmsh5.py` from the repository root.
The local command uses the UW3 feature branch, serial Pixi `amr-dev`, the PETSc MMG executables
and Gmsh 5.0.0 with MSH 4.1. The SDK, launcher and PhD archive are local dependencies.

```sh
PYVISTA_OFF_SCREEN=true ./output/gmsh5/uw3-gmsh5 -u meshing_scripts/sumatra_model1_gmsh5.py
```

1. Build a four-corner UW3 regional spherical reference mesh from the archived rotated perimeter.
   Check both radii and the side walls. UW3 quality repair lifts the minimum from 0.17539 to 0.20247.
2. Extract the common trench from the two PhD plate polygons. Gmsh Frontal-Delaunay gives
   a higher median triangle score than Delaunay at the same minimum. Share all 1,359 trench edges.
3. Reconstruct the oceanic Moho and lithosphere base from age and the continental mask.
   Pair 79,606 slab profiles before clipping. Continue them into the incoming plate
   and form the upper plate base and megathrust. Record thickness blending separately.
4. Build one continuous sheet each for the crust top, crust bottom and lithosphere
   bottom. Split the shared footprint along the trench for the oceanic and slab
   labels. Keep the same vertex IDs across each join. Join five near-coincident pairs at the contact front
   and check edge incidence in all six material shells.
5. Compare edge lengths with layer thickness. Test MMGS with required rims.
   Independent patch remeshing left poor triangles, so refine the shared triangles together.
6. Swap diagonals within a patch, split incident faces together and fit vertices within
   the displacement limit. Check curve edges, shell closure and triangle intersections.
7. Generate the six fills with Gmsh from identical shared triangles. This rebuilds
   the interior of the regional domain. The stage 1 tetrahedra serve as a reference.
   Check face incidence and opposite winding, including across materials.
8. Compare Netgen and MMG3D on selected regions. MMG3D raised the slab crust failure
   count from 643 to 2,698. Retain the better fill, run UW3 smoothing and reconnection,
   then optimise adjacent material stars together. Keep the exterior and curves fixed.
9. Check PyVista scores against UW3. Compare both directions on reconstructed horizons
   and independently measure distances from archived UW2 samples to the final surfaces.
   Plot cross-sections and locate narrow material wedges using their actual tetrahedral fans.
10. Build the UW3 mesh in memory and verify the geological labels. Require finite scaled Jacobians
    strictly above 0.2 and enforce the 1 km limit. As a conservative additional check,
    withhold export if an archived sample lies more than 1 km from its horizon.

## Previous volume result before tip refinement

**Rejected for mechanical modelling.** The script stops at the quality check.
All 348,188 triangles pass with a minimum of 0.200078. Of 2,299,789 tetrahedra,
3,737 fail, down from 5,121 after Netgen and 4,381 after fixed-interface repair.
The minimum is 0.001051. Two cells are below 0.01.

| Region | Tetrahedra at or below 0.2 |
|---|---:|
| Oceanic crust | 0 |
| Oceanic mantle | 9 |
| Slab crust | 507 |
| Slab mantle | 1,540 |
| Overriding plate | 38 |
| Mantle | 1,643 |

The largest local vertex adjustment is 0.9999 km. The independent PhD comparison shows
a slab-base median error of 0.373 km, a 95th percentile of 6.69 km and a maximum of
62.68 km near 121.41° E, 7.84° S. See the corrected run above.

## Next experiments

- [ ] Investigate the 17.37 km discrepancy near 109.04° E, 6.15° S at 653 km depth.
- [x] Review the northern continental transition against the PhD material masks.
  Recheck the upper plate base and the oceanic age discontinuities before filling.
- [ ] Rebuild the contact front around 30 convex wedges below 8.13°.
  For a tetrahedron at an edge with angle θ, the scaled Jacobian cannot exceed
  √2 sin θ. Splitting the same narrow angle cannot meet the target.
- [ ] Regenerate affected regions and repeat the full quality, displacement and label checks.
  Verify an HDF5 round trip before using the mesh for mechanics.

## Continuous plate surfaces

Open `output/model_1/from_source/plate_surfaces/horizons.html` to inspect all three
refined sheets. Blue marks the incoming plate and orange marks the slab.
Each parent VTP contains both parts. Its `Subducted` cell array is 0 on the incoming
plate and 1 on the slab. Each separate VTP retains the parent’s global `NodeId` values.

| Parent | Incoming plate | Subducted part |
|---|---|---|
| CrustTop | OceanicCrustTop | SlabCrustTop |
| CrustBottom | OceanicCrustBottom | SlabCrustBottom |
| LithosphereBottom | OceanicLithosphereBottom | SlabLithosphereBottom |

The previous reports, PNGs, interactive HTML and reusable per-material caches are under
`output/model_1/from_source/`. Inspect `07_archive.json`, `08_wedges.csv`,
`08_failures.csv`, `08_sections.html`, `09_labels.json` and `10_acceptance.json`.
Run the local checks with the same launcher and
`-m pytest -q tests/test_model1_adaptive.py tests/test_model1_gmsh5.py`.

- [ ] Check the mantle regions above and below 660 km. The current mesh uses one mantle label.

## After geometry validation

- [ ] Reproduce the published viscoplastic formulation in the upper layer of the subducting plate.
- [ ] Compare it with a separate finite-width weak zone along the megathrust.

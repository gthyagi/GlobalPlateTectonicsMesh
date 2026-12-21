# Recreate Sumatra Model 1 in UW3

Reconstruct the regional spherical model from Chapter 3 of the PhD thesis
and [Capitanio et al. (2025), Fig. 1c](https://doi.org/10.1038/s41467-025-65824-7).
Use the original `model_shapes_3d/model_83_120_-18_25_rot/` files as a reference.

## Reconstruct the geometry

- [ ] Create `meshing_scripts/sumatra_model1.py` with notebook-style cells and interactive PyVista views at each stage.
- [ ] Verify the saved domain coordinates against Model 1. The boundary notebook currently uses Model 2 dimensions.
- [ ] Build a 37° × 43° spherical domain, rotated 16° clockwise and extending to 1,000 km depth.
- [ ] Trace the Sunda trench and the boundaries of the incoming and overriding plates. Clip both plates to the regional domain.
- [ ] Construct the oceanic lithosphere from seafloor age and delineate its upper crustal layer (up to 30 km).
- [ ] Use Slab2 depth and thickness to construct the slab surfaces. Join the slab and its crust continuously to the incoming plate.
- [ ] Construct the 90 km thick upper plate and identify its shared contact with the slab as the megathrust.

## Mesh and validate

- [ ] Test whether UW3 can embed the connected surfaces in a single conforming mesh with local refinement near interfaces.
- [ ] Label the plate and slab layers, upper plate, megathrust and mantle regions above and below 660 km.
- [ ] Compare the reconstructed surfaces and cross-sections with the original `qgis_files/` boundaries and `uw_surfaces/` point sets.
- [ ] Check for gaps, overlaps, disconnected regions, missing labels and poor-quality tetrahedra.

## After geometry validation

- [ ] Reproduce the published viscoplastic formulation in the upper layer of the subducting plate.
- [ ] Compare it with a separate finite-width weak zone along the megathrust.

# Indo-Australian plate in UW3

## Define the plate and its boundaries

- [ ] Compare the plate polygons and boundary lines in the [local datasets](data/README.md). Decide how to represent the Indian, Australian and Capricorn plates and the diffuse boundaries between them.
- [ ] Map the full plate perimeter. Identify subduction zones, spreading ridges, transform faults and continental collision zones.
- [ ] Match subduction segments to Slab2 grids and trench lines. Flag gaps, overlaps and changes in subduction polarity.

## Build the spherical mesh

- [ ] Create a coarse global shell and label the plate interior, neighbouring plates and each boundary segment.
- [ ] Use UW3 direct sizing to refine the plate margins and junctions while keeping the mantle interior coarse.
- [ ] Embed the available slab surfaces one at a time. Check that each addition preserves earlier surfaces and labels.
- [ ] Test finite-width weak zones where appropriate. Use the 5 km Sumatra case as a reference and check for overlaps at junctions.

## Validate the whole plate

- [ ] Compare the mesh with the source polygons, trenches and slab depths. Check continuity across longitude wraparound and at junctions.
- [ ] Verify boundary labels, slab geometry, weak-zone thickness and volume conservation. Check for inverted cells and report scaled Jacobians below 0.01.
- [ ] Repeat at finer resolution and record mesh size, runtime and peak memory.
- [ ] Run an isotropic Stokes baseline before testing how boundary rheology affects plate motion and stress.

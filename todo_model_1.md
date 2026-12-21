# Sumatra Model 1

Build a conforming regional spherical mesh from the PhD geometry in one
reproducible run. The previous mesh passed the quality tests, but some
surface vertices moved up to 28.34 km. Check geometry and quality together.

## Start with a small test

- [ ] Recreate the four-corner spherical domain and check it against the archived boundary samples.
- [ ] Choose a transect across the incoming plate, trench, overriding plate and dipping slab. Use the PhD material masks to resolve overlapping datasets and record any conflicting depths.
- [ ] Fit three continuous horizons across the oceanic plate and slab. Use the crustal top, Moho and lithospheric base. Derive the deep rim from the termination contours.
- [ ] Build the upper plate and mantle around those horizons. Define each shared interface and junction once, with stable labels for curves, surfaces and volumes.
- [ ] Check layer thickness, gaps, intersections and wedge angles before filling the volumes. Flag incompatible source geometry for review.

## Compare meshing methods

- [ ] Set local mesh size from thickness, curvature and the distance between nearby interfaces. Keep the mantle coarse.
- [ ] Compare Gmsh shared-volume tetrahedral meshing with a layered approach on the same test geometry. Check UW3 compatibility before adopting mixed cell types.
- [ ] Compare geometry error, minimum scaled Jacobian, cell count, runtime and manual edits. Test MMG adaptation only where the initial mesh falls short.

## Validate before scaling up

- [ ] Measure the fit to the PhD samples separately from movement during meshing. Reject repairs that move geological interfaces more than 1 km from the approved reconstruction.
- [ ] Require surface and volume scaled Jacobians strictly above 0.2, closed material shells and no intersections. Keep all three deep curves at 2.5 km spacing or finer.
- [ ] Reload the UW3 checkpoint and verify material membership, shared faces and geological labels. Inspect PyVista sections through the northern margin, central Sumatra and Java.
- [ ] Repeat at multiple resolutions and scale up to the full domain only when the same workflow passes without hand edits.

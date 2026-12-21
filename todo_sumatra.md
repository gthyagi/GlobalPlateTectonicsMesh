# Sumatra subduction zone in UW3

## First test — anisotropic weak zone

Keep the existing conforming Sumatra surface. Apply weakening to adjacent
mesh cells and leave the Slab2 geometry unchanged.

- [x] Embed the Slab2 surface as labelled `Slab` faces in regional and global meshes.
- [ ] Select adjacent cells with `mesh.cells_supporting("Slab")` and visualise them on both sides of the interface.
- [ ] Use local slab normals to orient the anisotropy. Define the viscosity contrast for shear parallel to the slab.
- [ ] Run a regional Stokes model with isotropic viscosity as a baseline. Compare velocity and shear stress after adding the anisotropic weak zone.
- [ ] Repeat at finer mesh resolution. The zone spans one cell on each side, so its physical width varies with cell size. Check how this affects plate coupling.
- [ ] Test the formulation in the global mantle convection model.

## Finite-width alternative

- [x] Test a 5 km unsplit ribbon on a complete Sumatra patch and visualise the weak-zone footprint and mesh in PyVista.
- [x] Embed the full 0.25° Sumatra slab in the regional mesh and verify the 5 km thickness at all 4,601 nodes.
- [x] Run UW3 quality repair on the 769 low-quality tetrahedra. Verify slab geometry, 5 km thickness, labels and volumes. The direct pass cleared 255 cells outside the ribbon.
- [x] Compare all six three-tetrahedron prism splits with joint subdivision of adjacent prisms. Joint subdivision reduced the ribbon count from 473 to 312 while preserving labelled faces and thickness.
- [x] Test interior Steiner points at 0.25°. Nine points reduced the ribbon count from 312 to 302 without worsening the lower end of the quality distribution. The 41 exterior cells were unchanged.
- [x] Compare 5 km ribbon extrusions from 0.25° through 0.05°. At native spacing all ribbon tetrahedra passed 0.01 before embedding.
- [x] Refine the 0.25° surface before extrusion. Adding 161 edge midpoints cleared all 473 ribbon failures while keeping the original Slab2 geometry and 5 km thickness.
- [x] Repair the surrounding regional mesh after adaptive extrusion. The count below 0.01 fell from 218 to 24 outside the ribbon.
- [x] Repair the 24 exterior tetrahedra between the shallow rim and upper boundary at 0.25°. All 220,367 cells passed 0.01 with the ribbon and boundary labels unchanged.
- [x] Repeat the regional workflow at 0.20°. All 289,073 tetrahedra passed 0.01, including 84,078 ribbon cells.
- [x] Repair the last exterior cell near 99.67°E, 3.67°S by reusing three interior vertices. Verified the original slab surface, 5 km thickness, boundary labels and checkpoint connectivity.
- [x] Test the full regional ribbon at 0.15° with `clearance=0.7`. The two repair passes reduced the count below 0.01 from 118 to 5 to 0 across 430,680 final tetrahedra.
- [x] Test the full regional ribbon at 0.10°. Use `clearance=0.9` in `place_fault_ribbon()` because 0.7 failed volume conservation. The count below 0.01 fell from 98 to 1 to 0 across 812,672 final tetrahedra.
- [x] Embed all 115,512 native 0.05° samples and 228,367 triangles in the regional mesh. All 1,370,202 ribbon cells passed before repair. General repair cleared 120 exterior failures, leaving 2,542,733 cells above 0.01.
  - The successful run used 0.10° background sizing samples and the full 0.05° points and triangles for extrusion.
  - The native background with clearance 0.9 and a second background with doubled target sizes and clearance 1.1 both failed volume conservation.
- [x] Automate background sizing and clearance in UW3. Rerun all five full regional meshes with `--adaptive-ribbon`. All passed on the first clearance choice, preserved the sampled slab, 5 km thickness and labels, and matched the manually tuned checkpoint datasets after repair.
- [ ] Once mesh quality is verified, assign rheology to `WeakZone` cells and compare the regional Stokes solution with an isotropic baseline.

## If explicit plate-interface slip becomes a priority

- [ ] Use the same Slab2 geometry to build a split-node fault and choose a slip law.
- [ ] Validate the velocity jump and traction balance on a simple fault, then repeat on the curved Sumatra interface.

## Gmsh benchmarks for the open Sumatra surface

Use the same regional boundaries and trench refinement for each run. Start
at 0.25° and repeat promising cases at 0.05°. Keep the slab at zero thickness.

- [ ] Record the current `amr-dev` Gmsh version and benchmark UW3 cavity filling with Delaunay (1).
- [ ] Create a separate Pixi environment for Gmsh 5. Verify parallel Delaunay (11) supports embedded surfaces and size fields. Log the algorithm actually used to catch fallbacks.
- [ ] Make the UW3 cavity mesher configurable. Compare Delaunay (1), HXT (10) and parallel Delaunay (11) at 1 and 8 threads where supported.
- [ ] Test one-pass embedding with `gmsh.model.mesh.embed()` and the same size field. Check facet recovery near the trench and open rim, and retry after a failed recovery.
- [ ] Optionally simplify smooth, deep slab regions. Set a geometric error tolerance first, preserve the outline and high-curvature regions, then repeat direct embedding.

For each run, record total and per-stage time (including quality repair and I/O),
peak memory, tetrahedron count, minimum scaled Jacobian and count below 0.01.
Check for inverted cells, volume conservation, boundary labels, two cells per
slab face and maximum deviation from the original Slab2 surface.

Review Gmsh GitLab issues [#3263](https://gitlab.onelab.info/gmsh/gmsh/-/issues/3263),
[#3422](https://gitlab.onelab.info/gmsh/gmsh/-/issues/3422),
[#3432](https://gitlab.onelab.info/gmsh/gmsh/-/issues/3432),
[#3483](https://gitlab.onelab.info/gmsh/gmsh/-/issues/3483),
[#3522](https://gitlab.onelab.info/gmsh/gmsh/-/issues/3522).

## Mesh quality repair

- [ ] Investigate why the minimum scaled Jacobian on the directly refined Sumatra mesh drops from 0.025110 to 0.019391 and then 0.010205 as `min_scaled_jacobian` increases from 0.025 to 0.05 and 0.1 in `improve_mesh_quality()`.

## Meeting preparation

- [x] Review upstream UW3 meshing features and identify what the Sumatra Slab2 workflow still needs.

The local presentation is in `output/ppt/UW3_Upstream_Meshing_Features_for_Slab2.pptx`. Git ignores generated outputs.

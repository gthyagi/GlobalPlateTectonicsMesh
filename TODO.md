# Slab interfaces in UW3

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

## If explicit plate-interface slip becomes a priority

- [ ] Use the same Slab2 geometry to build a split-node fault and choose a slip law.
- [ ] Validate the velocity jump and traction balance on a simple fault, then repeat on the curved Sumatra interface.

## Meeting preparation

- [x] Review upstream UW3 meshing features and identify what the Sumatra Slab2 workflow still needs.

The local presentation is in `output/ppt/UW3_Upstream_Meshing_Features_for_Slab2.pptx`. Git ignores generated outputs.

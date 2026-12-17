# Sumatra Slab2 TODO

## Next — regional solver tests

Use [embed_sumatra_slab2.py](meshing_scripts/embed_sumatra_slab2.py) with
`global_shell = False` and `spacing = 0.25`.

- [ ] Reload `output/sumatra_regional_0.25deg/quality.h5` in UW3 and verify all six exterior labels and 8,672 internal `Slab` faces.
- [ ] Run a baseline Stokes solve with continuous velocity across the slab. Record solver convergence and mass conservation.
- [ ] Choose a fault slip law and boundary conditions. Define the expected velocity jump for a simple test case.
- [ ] Apply the fault law using UW3 and compare normal and tangential velocities on both sides of the slab.

## Later — global and resolution tests

- [ ] Repeat the baseline and fault tests on the 0.25° global mesh.
- [ ] Compare 0.25° and 0.05° results near the trench and slab rim. Record runtime, peak memory and output size.

## Completed — mesh generation

- [x] Embed the Sumatra surface in regional and global spherical meshes at both resolutions.
- [x] Verify slab geometry, exterior labels and volume conservation after mesh repair.
- [x] Confirm that all four meshes have positive cell volumes and minimum scaled Jacobians above 0.01.

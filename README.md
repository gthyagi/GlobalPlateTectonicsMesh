# Global Plate Tectonics Mesh

Prepare Slab2 depth data as fault surfaces for Underworld3 (UW3). The first
example uses a small patch of the Sumatra slab. It generates two independent
objects in the same Earth-centred coordinate system.

- `output/sumatra.vtk` is an open, triangulated UW3 `FaultSurface`.
- `output/regional.msh` is a tetrahedral UW3 `RegionalSphericalBox`.

**The surface is not yet embedded in the mesh.** UW3's `BoxInternalPatch`
requires a planar rim. The next step is to evaluate distances and normals
on the regional mesh before testing refinement around a curved interface.
A conforming mesh will require a separate check that labelled volume faces
follow the slab.

## Run with the existing UW3 environment

Run these commands from the repository root. The `uw-python` launcher uses
Pixi's existing `amr-dev` environment and adds this checkout's `src/` to the
Python path. It does not install packages, rebuild UW3 or update the lockfile.
It expects UW3 at `../uw3_git_gthyagi_latest/underworld3`. To use another
checkout, export `UW3_ROOT` pointing to the directory containing its
`pixi.toml`. Tested with UW3 commit `90be8a33` and Python 3.12.

```sh
./uw-python -m pytest -q
./uw-python examples/03_regional_spherical_mesh.py
```

The tests and background mesh need no geological data. For the surface,
follow the [local data setup and dataset guide](data/README.md) to link
your existing PlateTectonicsTools directory, then run the commands below.

```sh
slab=data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT/sum_slab2_dep_02.23.18.xyz
./uw-python examples/01_read_slab2.py "$slab"
./uw-python examples/02_create_fault_surface.py "$slab"
```

The March 2018 file yields 115,512 finite rows. The 99–100°E, 2–1°S
window contains 441 points and produces 800 triangles. This deliberately
small window has continuous coverage. Triangulating the whole cloud could
bridge gaps or fill concave boundaries. Inspect the surface before using a
different region. Rerunning the examples replaces the corresponding outputs.

## Repository layout

- [src/gptmesh](src/gptmesh) contains the XYZ reader, coordinate conversion
  and UW3 surface construction.
- [examples](examples) contains the three runnable steps.
- [tests](tests) uses synthetic data, including a VTK round trip.
- [legacy](https://github.com/gthyagi/GlobalPlateTectonicsMesh/tree/legacy)
  preserves the original experiments and volumetric workflows. Generated
  files under `examples/output/` remain local and are separate from `output/`.

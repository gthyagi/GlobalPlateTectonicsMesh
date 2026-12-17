# Global Plate Tectonics Mesh

These scripts use Underworld3 (UW3) directly to create a Sumatra slab
surface and a regional mesh. Both use Earth-centred Cartesian coordinates
in units of Earth radii. There is no local Python package to install.

- `output/sumatra.vtk` is an open, triangulated UW3 `FaultSurface`.
- `output/regional.msh` is a tetrahedral UW3 `RegionalSphericalBox`.

**The surface is not yet embedded in the mesh.** UW3's `BoxInternalPatch`
requires a planar rim. The next step is to evaluate distances and normals
on the regional mesh before testing refinement around a curved interface.
A conforming mesh will require a separate check that labelled volume faces
follow the slab.

## Run with the existing UW3 environment

Open the repository root in VS Code on macOS and create a **new terminal**.
The local default terminal profile `uw3_activate` starts the existing UW3
Pixi environment. The prompt should show `(underworld3:amr-dev)`. Close
older terminals if they still use a different environment.

The local `.vscode/` settings and debug configuration are Git-ignored.
On another checkout or outside VS Code, start the same environment from
the repository root with the command below. Adjust the manifest path for
your UW3 checkout. This assumes UW3 is already built in `amr-dev`.

```sh
pixi shell --as-is --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml -e amr-dev
```

If VS Code remembers another interpreter, use **Python: Select Interpreter**
and choose `.pixi/envs/amr-dev/bin/python` inside the UW3 checkout.
The local **Run and Debug** configuration is also named `uw3_activate`.
Use the terminal commands below for scripts that take a dataset path.

Run the following in the activated terminal. Tested with UW3 commit
`90be8a33` and Python 3.12.

```sh
python -m pytest -q
python meshing_scripts/03_regional_spherical_mesh.py
```

The tests and background mesh need no geological data. For the surface,
follow the [local data setup and dataset guide](data/README.md) to link
your existing PlateTectonicsTools directory, then run the commands below.

```sh
slab=data/PlateTectonicsTools/Slab2_AComprehe/Slab2Distribute_Mar2018/Slab2_TXT/sum_slab2_dep_02.23.18.xyz
python meshing_scripts/01_read_slab2.py "$slab"
python meshing_scripts/02_create_fault_surface.py "$slab"
```

The March 2018 file yields 115,512 finite rows. The 99–100°E, 2–1°S
window contains 441 points and produces 800 triangles. This deliberately
small window has continuous coverage. Triangulating the whole cloud could
bridge gaps or fill concave boundaries. Inspect the surface before using a
different region. Rerunning the scripts replaces the corresponding outputs.

## How the scripts work

1. [Read Slab2](meshing_scripts/01_read_slab2.py) reports the valid sample count
   and depth range. The two data scripts share a small [NumPy reader](meshing_scripts/slab2_xyz.py)
   for the Slab2 XYZ format.
2. [Create the fault surface](meshing_scripts/02_create_fault_surface.py) passes
   longitude, latitude and positive-down depth to
   `uw.coordinates.geographic_to_cartesian`. Equal axes of 6,371 km select
   a sphere. Dividing the returned Cartesian coordinates by 6,371 matches
   the unit outer radius of the regional mesh. The script calls
   `uw.meshing.FaultSurface.triangulate()` and saves the open surface as VTK.
3. [Generate the background mesh](meshing_scripts/03_regional_spherical_mesh.py)
   calls `uw.meshing.RegionalSphericalBox` with tetrahedral elements over
   98–101°E, 3°S–0°, from the surface to 150 km depth.

## Validation

The [tests](tests/test_meshing_scripts.py) run the scripts in temporary directories.
They check missing and malformed data, the Sumatra window, and the coordinates
of the saved VTK surface using UW3's inverse conversion. They also use
`meshio` to check the Gmsh file for positive tetrahedron volumes and the
expected inner and outer radii.

The [legacy branch](https://github.com/gthyagi/GlobalPlateTectonicsMesh/tree/legacy)
preserves the original experiments and volumetric workflows. Generated
files under `examples/output/` remain local and separate from `output/`.

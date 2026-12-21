# Global Plate Tectonics Mesh

## The problem

Slab2 maps the curved surface of a subducting plate. To model how easily the
plates move past one another, we want to represent that surface as a **weak zone**
in a spherical Underworld3 (UW3) mantle mesh.

The challenge is greatest near the trench, where the slab approaches the outer
boundary. The mesh needs enough detail to follow the slab without moving the
boundary or creating distorted tetrahedra. Farther away, larger cells keep the
model affordable to run.

## How we represent the slab

Our main approach is a **finite-width weak zone**. UW3 builds a band of
tetrahedra on both sides of the slab. This lets us change the mesh resolution
while keeping the physical width of the zone fixed.

| Approach | How it works | When to use it |
| --- | --- | --- |
| Finite-width weak zone | `place_fault_ribbon()` labels cells around the slab as `WeakZone`. | Model shear distributed across a layer. |
| Conforming surface | `add_conforming_sheet()` embeds shared faces labelled `Slab`. | Preserve the interface geometry. Weakening adjacent cells gives a width that varies with cell size. |
| Split-node fault | `add_fault()` duplicates nodes along the interface. | Model an explicit velocity jump using a slip law. |

The Sumatra script generates and checks the mesh. It does not yet assign
viscosity or solve for plate motion. The next step is to compare plate coupling
with and without weakening.

## Datasets

The current model uses the **USGS Slab2 Sumatra depth grid**. We convert
longitude, latitude and depth to Cartesian coordinates and triangulate
neighbouring samples. The model sets the weak-zone width independently.

The [data guide](data/README.md) explains how to link the grid and lists
trench lines and plate boundary datasets for the planned
[Indo-Australian plate model](todo_indo_aus.md).

## Run the Sumatra model

Use the [UW3 fault-surfaces branch](https://github.com/gthyagi/underworld3/tree/feature/slab2-fault-surfaces).
From the repository root, activate the Pixi environment.

```sh
pixi shell --as-is -e amr-dev --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml
```

### Regional weak zone

Run these commands in order to build the ribbon, improve the mesh quality
and repair any remaining poor cells outside the ribbon.

```sh
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon --repair-ribbon
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon --exterior-ribbon
```

Under `output/`, open the run’s `adaptive/exterior/` folder. Use `mesh.h5`
in UW3 or `mesh.vtu` in PyVista. Open `section.html` to inspect the weak
zone in cross-section.

### Surface only

```sh
python meshing_scripts/embed_sumatra_slab2.py
```

The surface script defaults to a global shell. Set `global_shell = False`
for a regional mesh. Open `quality.vtu` to inspect the result.

See the [Sumatra checklist](todo_sumatra.md) for validation results and open questions.

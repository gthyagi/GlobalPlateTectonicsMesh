# Global Plate Tectonics Mesh

How can we embed a curved subduction interface as a **weak zone** in a spherical
Underworld3 (UW3) mesh while preserving the slab geometry and outer boundaries?

Slab2 describes a surface. To model reduced viscosity, we build a band of
tetrahedra around that surface and label it `WeakZone`. Assigning viscosity
is a separate step.

## Approaches

| Approach | How it represents the interface |
| --- | --- |
| **Finite-width weak zone** (primary) | A band of cells follows the slab at a prescribed width. |
| Conforming surface | Shared faces mark the slab. Weakening adjacent cells makes the width depend on mesh resolution. |
| Split-node fault | Duplicated nodes allow slip across the interface. |

## Run the Sumatra model

Set up the [USGS Slab2 Sumatra depth grid](data/README.md) and use the
[UW3 fault-surfaces branch](https://github.com/gthyagi/underworld3/tree/feature/slab2-fault-surfaces).
From the repository root, build and repair the weak zone.

```sh
pixi shell --as-is -e amr-dev --manifest-path ../uw3_git_gthyagi_latest/underworld3/pixi.toml
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon --repair-ribbon
python meshing_scripts/embed_sumatra_slab2.py --adaptive-ribbon --exterior-ribbon
```

Find the final mesh and interactive views in the run’s `adaptive/exterior/`
folder under `output/`.

[Sumatra tasks](todo_sumatra.md) · [Indo-Australian plate tasks](todo_indo_aus.md)

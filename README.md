# Global Plate Tectonics Mesh

Our goal is to embed an **entire tectonic plate** in a spherical Underworld3
(UW3) mantle mesh. We want to follow the plate from its surface boundaries
into the mantle and resolve how it interacts with neighbouring plates.

## Plate geometry

The [Indo-Australian plate model](todo_indo_aus.md) will bring together these
parts of the mesh.

| Component | What the mesh needs to capture |
| --- | --- |
| Oceanic lithosphere | Distinguish the oceanic crust from the lithospheric mantle beneath it. |
| Subducting plate | Follow the lithosphere through the trench into the mantle. The slab is the subducted part of that plate. |
| Upper plate | Represent the overriding plate separately and resolve its contact with the descending plate. |
| Plate boundaries | Trace subduction zones, spreading ridges, transform faults and collision zones around the plate. Preserve connections at junctions. |

Local refinement keeps narrow boundaries and thin layers well resolved while
allowing larger cells in the surrounding mantle.

## Plate boundary approaches

Our primary approach is to embed an interface as a **finite-width weak zone**.
Its physical width can stay fixed as the mesh resolution changes.

| Approach | Representation in UW3 |
| --- | --- |
| Finite-width weak zone | `place_fault_ribbon()` labels a band of cells for distributed shear. |
| Conforming surface | `add_conforming_sheet()` creates shared faces. Weakening adjacent cells makes the zone width depend on cell size. |
| Split-node fault | `add_fault()` duplicates nodes so a slip law can allow relative motion across the interface. |

## Datasets and current scope

**Sumatra is the first boundary test.** We use the USGS Slab2 Sumatra depth
grid to embed the subduction interface as a surface or a ribbon. The tests
verify geometry and mesh quality. The full plate volumes, rheology and plate
motion remain future work.

For the plate model, we will compare PB2002 plate polygons and boundary lines
with regional trench data. We still need to select constraints for crustal
and lithospheric thickness. See the [data guide](data/README.md) for available
datasets and local setup.

## Run the Sumatra test case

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

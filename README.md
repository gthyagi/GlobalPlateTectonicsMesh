# Global Plate Tectonics Mesh

Our goal is to embed an **entire tectonic plate** in a spherical Underworld3
(UW3) mantle mesh. We want to follow the plate from its surface boundaries
into the mantle and resolve how it interacts with neighbouring plates.

## Plate geometry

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

The meshing datasets are in `PlateTectonicsTools`, alongside this repository.
The local link `data/PlateTectonicsTools` points to that collection. See the
[data guide](data/README.md) for file locations and setup.

**Sumatra is the first boundary test.** We use the USGS Slab2 Sumatra depth
grid to embed the subduction interface as a surface or a ribbon. The tests
verify geometry and mesh quality. The full plate volumes, rheology and plate
motion remain future work.

For the plate model, we will compare PB2002 plate polygons and boundary lines
with regional trench data. We still need to select constraints for crustal
and lithospheric thickness.

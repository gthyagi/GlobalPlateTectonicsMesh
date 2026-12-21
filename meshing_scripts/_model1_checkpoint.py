"""Export Model 1 surfaces and lines indexed in the volume vertex numbering."""

import numpy as np
import h5py
from enum import Enum
import underworld3 as uw
from petsc4py import PETSc


def checkpoint(grid, path, faces, labels, curves):
    X = grid.points
    cells = grid.cells_dict[10]
    region = grid.cell_data["Material"]
    materials = [
        "OceanicCrust",
        "OceanicMantle",
        "SlabCrust",
        "SlabMantle",
        "OverridingPlate",
        "Mantle",
    ]
    R = 6371.0
    dm = PETSc.DMPlex().createFromCellList(
        3,
        np.ascontiguousarray(cells[:, [1, 0, 2, 3]], dtype=PETSc.IntType),
        np.ascontiguousarray(X / R),
        interpolate=True,
        comm=PETSc.COMM_WORLD,
    )

    v0, v1 = dm.getDepthStratum(0)
    assert v1 - v0 == len(X) and dm.getHeightStratum(0) == (0, len(cells))

    def label(name, value, points):
        if not dm.hasLabel(name):
            dm.createLabel(name)
        index = PETSc.IS().createGeneral(
            np.asarray(points, dtype=PETSc.IntType), comm=PETSc.COMM_SELF
        )
        dm.getLabel(name).setStratumIS(value, index)
        index.destroy()

    label("Elements", 99999, np.arange(len(cells)))
    for value, name in enumerate(materials, 1):
        points = np.flatnonzero(region == value)
        label("Material", value, points)

    def entities(f):
        return np.array(
            [dm.getFullJoin(row).item() for row in np.asarray(f + v0, dtype=PETSc.IntType)]
        )

    codes = dict(Lower=1, Upper=2, South=3, North=4, West=5, East=6)
    exterior = []
    for name, code in codes.items():
        f = entities(faces[labels[name]])
        label(name, code, f)
        dm.labelComplete(dm.getLabel(name))
        exterior.extend(f)
    label("All_Boundaries", 1001, exterior)
    contacts = [
        "OceanicMoho",
        "CrustJoin",
        "LithosphereJoin",
        "OceanicLAB",
        "SlabMoho",
        "Megathrust",
        "SlabCrustMantleContact",
        "SlabMantleContact",
        "UpperPlateBase",
    ]
    for code, name in enumerate(contacts, 11):
        codes[name] = code
        f = entities(faces[labels[name]])
        assert all(dm.getSupportSize(int(face)) == 2 for face in f)
        label(name, code, f)
    volumes = {name: np.flatnonzero(region == code) for code, name in enumerate(materials, 1)}
    volumes["OceanicLithosphere"] = volumes["OceanicMantle"]
    volumes["SlabLithosphere"] = volumes["SlabMantle"]
    objects = uw.meshing.label_geological_objects(
        dm,
        polylines=curves,
        surfaces={k: faces[m] for k, m in labels.items() if k not in codes},
        volumes=volumes,
    )
    model = uw.discretisation.Mesh(
        dm,
        degree=1,
        boundaries=Enum("boundaries", codes),
        coordinate_system_type=uw.coordinates.CoordinateSystemType.SPHERICAL,
    )
    # A rejected candidate may be checked in memory without writing a checkpoint.
    if path is None:
        sizes = {}
        for name, count in objects.items():
            sizes[name] = model.dm.getStratumSize(name, 1)
            assert sizes[name] == count and count > 0
        for name, code in codes.items():
            ids = model.dm.getStratumIS(name, code).getIndices().copy()
            lo, hi = model.dm.getDepthStratum(2)
            sizes[name] = int(np.count_nonzero((ids >= lo) & (ids < hi)))
            assert sizes[name] == labels[name].sum() > 0
        for code, name in enumerate(materials, 1):
            assert model.dm.getStratumSize("Material", code) == sizes[name]
        return sizes
    model.write(str(path), petsc_format=True)
    with h5py.File(path) as h:
        for name, count in objects.items():
            assert len(h[f"labels/{name}/1/indices"]) == count
        for name in contacts:
            assert len(h[f"labels/{name}/{codes[name]}/indices"]) == labels[name].sum()
        assert len(h["labels/All_Boundaries/1001/indices"]) == len(exterior)
    print("Verified", path)

"""Benchmark Gmsh 5 on the Sumatra spherical shell with UW3 and PyVista.

From the repo root use OMP_NUM_THREADS=1 ./output/gmsh5/uw3-gmsh5 -u
meshing_scripts/benchmark_sumatra_tets.py. Slab2 is a size guide only.
"""

import argparse
import csv
from enum import Enum
from functools import cache
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
import gmsh
import numpy as np
import pyvista as pv
import underworld3 as uw
from underworld3.meshing._sphere_surface import _generate_volume_on_convex_spheres
from underworld3.meshing._grading import _set_size_field

R = 6371.0


def points(lon, lat, depth):
    return np.column_stack(uw.coordinates.geographic_to_cartesian(lon, lat, depth, a=R, b=R)) / R


def layer(dx, depths):
    lon, lat, depth = np.meshgrid(
        np.linspace(96, 102, round(6 * 111 / dx) + 1),
        np.linspace(-2, 2, round(4 * 111 / dx) + 1),
        depths,
    )
    return points(lon.ravel(), lat.ravel(), depth.ravel())


plate = layer(20, [0, 25, 50, 75, 100])
mantle = layer(50, np.arange(150, 651, 50))


@cache
def slab_samples():
    """Load the optional Slab2 guide only for the fields that use it."""
    lon, lat, z = np.loadtxt(
        next(Path("data/PlateTectonicsTools").glob("Slab2*/**/sum_slab2_dep_02.23.18.xyz")),
        delimiter=",",
    ).T
    sel = (lon >= 96) & (lon <= 102) & (abs(lat) <= 2) & np.isfinite(z)
    return points(lon[sel], lat[sel], -z[sel])


m = gmsh.model
mesh = m.mesh
opt = gmsh.option.setNumber


# %% RegionalSphericalBox geometry in the same point, arc and wall order as UW3.
# Use Gmsh directly to set Algorithm3D and run optimisers before the UW3 import.
def start_shell(bounds=(96, 102, -2, 2), *, depth_km=R - 3480, corners=None):
    """Use UW3's geographic edges for an explicit SW, SE, NE, NW footprint."""
    if not 0 < depth_km < R:
        raise ValueError("Shell depth must lie between zero and the Earth radius in km.")
    if corners is not None:
        from underworld3.meshing.geographic import _geographic_edge_controls, _regional_corners

        corners = _regional_corners(*corners)
    gmsh.initialize([], readConfigFiles=False)
    opt("General.NumThreads", 1)
    opt("General.Verbosity", 5)
    opt("General.Terminal", 0)
    gmsh.logger.start()
    m.add("Sumatra")
    geo = m.geo
    geo.addPoint(0, 0, 0, tag=1)
    west, east, south, north = bounds
    if corners is None:
        directions = points(
            np.array([east, west, west, east]), np.array([north, north, south, south]), np.zeros(4)
        )
    else:
        directions = points(*corners.T, np.zeros(4))
    for i, r in enumerate([1, (R - depth_km) / R]):
        for j, v in enumerate(r * directions):
            geo.addPoint(*v, tag=2 + 4 * i + j)
    for i, r in enumerate([1, (R - depth_km) / R]):
        for j, (a, b) in enumerate([(1, 0), (0, 3), (3, 2), (2, 1)]):
            first, last, tag = 2 + 4 * i + a, 2 + 4 * i + b, 1 + 4 * i + j
            if corners is None:
                geo.addCircleArc(first, 1, last, tag=tag)
            else:
                controls = _geographic_edge_controls(corners[a], corners[b])
                geo.addBezier([first, *[geo.addPoint(*v) for v in r * controls], last], tag=tag)
        geo.addCurveLoop(list(range(1 + 4 * i, 5 + 4 * i)), tag=i + 1)
        geo.addSurfaceFilling([i + 1], tag=i + 1, sphereCenterTag=1)
    return directions


def close_shell(*, cavities=()):
    geo = m.geo
    for j, v in enumerate([2, 3, 5, 4]):
        geo.addLine(v, v + 4, tag=9 + j)
    for k, loop in enumerate(
        [[3, 12, -7, -11], [10, 5, -9, -1], [9, 6, -11, -2], [12, 8, -10, -4]], 3
    ):
        geo.addCurveLoop(loop, tag=k)
        geo.addSurfaceFilling([k], tag=k)
    geo.addSurfaceLoop([2, 4, 6, 3, 1, 5], tag=1)
    geo.addVolume([1, *cavities], tag=1)
    geo.synchronize()
    for tag, (face, name) in enumerate(
        [(2, "Lower"), (1, "Upper"), (3, "South"), (4, "North"), (6, "West"), (5, "East")], 1
    ):
        m.addPhysicalGroup(2, [face], tag, name=name)
    m.addPhysicalGroup(3, [1], 99999, name="Elements")


def radial_field(rate):
    d = "(6371*(1-Sqrt(x*x+y*y+z*z)))"
    expr = f"(20+Min(30,Max(0,{rate}*({d}-100)))+Min(70,Max(0,{rate}*({d}-660))))/6371"
    key = mesh.field.add("MathEval")
    mesh.field.setString(key, "F", expr)
    mesh.field.setAsBackgroundMesh(key)
    opt("Mesh.MeshSizeExtendFromBoundary", 0)
    opt("Mesh.MeshSizeFromPoints", 0)
    return key


def build(algo, field, rate):
    start_shell()
    close_shell()
    # Analytical ramps start at 100 and 660 km. Sampled fields use UW3 distance thresholds.
    if field == "uniform":
        opt("Mesh.MeshSizeMax", 20 / R)
        opt("Mesh.MeshSizeExtendFromBoundary", 0)
    elif field == "radial":
        radial_field(rate)
    else:
        pts = np.vstack([plate, mantle])
        sizes = np.repeat([20.0, 50.0], [len(plate), len(mantle)])
        if field in ("slab", "slab7"):
            slab = slab_samples()
            pts = np.vstack([pts, slab])
            sizes = np.r_[sizes, np.full(len(slab), 7.0 if field == "slab7" else 10.0)]
        _set_size_field(m.geo, pts, sizes / R, 120 / R, rate)
    generate(algo)


def generate(algo):
    opt("Mesh.Algorithm3D", algo)
    opt("Mesh.MshFileVersion", 4.1)
    # Disable automatic passes so the measured stages are independent of Gmsh defaults.
    opt("Mesh.Optimize", 0)
    opt("Mesh.OptimizeNetgen", 0)
    _generate_volume_on_convex_spheres()


OUT = Path("output/gmsh5/sumatra_tets")


def arrays():
    assert set(mesh.getElementTypes(3)) == {4}
    assert set(mesh.getElementTypes(2)) == {2}
    ids, c, _ = mesh.getNodes()
    xyz = c.reshape(-1, 3)
    inv = np.full(int(ids.max()) + 1, -1)
    inv[ids] = np.arange(len(ids))

    def elements(k, n):
        tags = mesh.getElementsByType(k)[1]
        t = inv[tags].reshape(-1, n)
        assert t.min() >= 0
        return t

    return xyz, elements(4, 4), elements(2, 3)


def quality(g):
    q = g.cell_quality("scaled_jacobian").cell_data["scaled_jacobian"]
    assert np.isfinite(q).all()
    return q


def measure(name, kind, alg, rate, stage, generation, extra):
    x, c, f = arrays()
    q = quality(pv.UnstructuredGrid({10: c}, x))
    surf = quality(pv.PolyData.from_regular_faces(x, f))
    log = "\n".join(gmsh.logger.get())
    assert "fallback" not in log.lower() and "Error:" not in log
    assert ("tBndRecovery" if alg == 10 else "3D refinement terminated") in log
    if "netgen" in stage:
        assert "Optimizing mesh (Netgen)" in log
    key = name + "_" + stage
    row = dict(
        case=key,
        field=kind,
        algorithm=alg,
        grading=rate,
        stage=stage,
        tets=len(q),
        failed=int((q <= 0.2).sum()),
        minimum=q.min(),
        p01=np.quantile(q, 0.01),
        median=np.median(q),
        surface_min=surf.min(),
        surface_failed=int((surf <= 0.2).sum()),
        generation_s=round(generation, 4),
        optimization_s=round(extra, 4),
        digest=hashlib.sha256(x.tobytes() + c.tobytes()).hexdigest(),
    )
    print(
        key,
        len(q),
        row["failed"],
        round(q.min(), 6),
        round(surf.min(), 5),
        round(generation + extra, 2),
    )
    if min(q.min(), surf.min()) > 0.2:
        opt("Mesh.Binary", 1)
        gmsh.write(str(OUT / (key + ".msh")))
    return row


# %% Rebuild from scratch for Netgen alone. Never optimise a manually edited mesh.
def trial(kind, alg, rate, branch):
    name = f"{kind}_{alg}_{rate}"
    start = perf_counter()
    try:
        build(alg, kind, rate)
        gen = perf_counter() - start
        extra = 0
        yield measure(name, kind, alg, rate, "raw", gen, 0)
        if branch == "combined":
            opt("Mesh.OptimizeThreshold", 0.5)
            start = perf_counter()
            mesh.optimize("")
            extra += perf_counter() - start
            yield measure(name, kind, alg, rate, "default", gen, extra)
        start = perf_counter()
        mesh.optimize("Netgen")
        extra += perf_counter() - start
        stage = "default_netgen" if branch == "combined" else "netgen"
        yield measure(name, kind, alg, rate, stage, gen, extra)
    finally:
        (OUT / (name + "_" + branch + ".log")).write_text("\n".join(gmsh.logger.get()))
        gmsh.logger.stop()
        gmsh.finalize()


def bench():
    with (OUT / "results.csv").open("w") as stream:
        writer = None
        for kind, rate in [
            ("points", 0.2),
            ("radial", 0.2),
            ("slab", 0.2),
            ("points", 0.15),
            ("radial", 0.15),
            ("slab", 0.15),
            ("uniform", 0.0),
        ]:
            for alg in [10, 1]:
                for branch in ["combined", "independent"]:
                    for row in trial(kind, alg, rate, branch):
                        if row["stage"] == "raw":
                            if branch == "independent":
                                assert row["digest"] == initial
                                continue
                            initial = row["digest"]
                        if not writer:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()


# %% Validate the mesh as UW3 sees it. Use a fresh file so no earlier PETSc conversion is reused.


class Walls(Enum):
    Lower = 1
    Upper = 2
    South = 3
    North = 4
    West = 5
    East = 6


def verify(row):
    key = row["case"]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "mesh.msh"
        copyfile(OUT / (key + ".msh"), path)
        model = uw.discretisation.Mesh(
            str(path),
            simplex=True,
            degree=1,
            qdegree=2,
            boundaries=Walls,
            coordinate_system_type=uw.coordinates.CoordinateSystemType.SPHERICAL,
            markVertices=True,
            useRegions=True,
            useMultipleTags=True,
        )
        model.vtk(str(path.with_suffix(".vtu")))
        grid = pv.read(path.with_suffix(".vtu"))
        assert np.all(grid.celltypes == 10)
        assert grid.n_cells == int(row["tets"])
        assert np.unique(grid.cells_dict[10]).size == grid.n_points
        dm = model.dm
        counts = {}
        first, last = dm.getHeightStratum(1)
        faces = []
        for wall in Walls:
            indices = dm.getStratumIS(wall.name, wall.value)
            ids = indices.getIndices().copy()
            selected = ids[(ids >= first) & (ids < last)]
            assert len(selected) > 0 and all(dm.getSupportSize(f) == 1 for f in selected)
            counts[wall.name] = len(selected)
            faces.extend(selected)
        skin = grid.extract_surface(algorithm="dataset_surface")
        assert len(set(faces)) == len(faces) == skin.n_cells
        assert skin.n_open_edges == 0
        # markVertices also puts vertices in the volume stratum.
        elements = dm.getStratumIS("Elements", 99999)
        cells = elements.getIndices().copy()
        lo, hi = dm.getHeightStratum(0)
        np.testing.assert_array_equal(
            np.sort(cells[(cells >= lo) & (cells < hi)]), np.arange(lo, hi)
        )
        q = quality(grid)
        sq = quality(skin)
        assert np.all(q > 0.2) and np.all(sq > 0.2)
        np.testing.assert_allclose(
            [q.min(), sq.min()], [float(row["minimum"]), float(row["surface_min"])], atol=1.0e-10
        )
        grid.cell_data["scaled_jacobian"] = q
        grid.save(OUT / (key + ".vtu"))
        edges = grid.extract_all_edges()
        xyz = edges.cell_centers().points
        depth = R * (1 - np.linalg.norm(xyz, axis=1))
        lengths = R * edges.compute_cell_sizes()["Length"]
        lengths_by_region = {}
        for lo, hi in [(-1, 100), (100, 660), (660, 3000)]:
            lengths_by_region[f"{max(0,lo)}-{min(2891,hi)}"] = float(
                np.median(lengths[(depth >= lo) & (depth < hi)])
            )
        if row["field"] in ("slab", "slab7"):
            from scipy.spatial import cKDTree

            near = cKDTree(slab_samples()).query(xyz)[0] * R <= 10.0
            lengths_by_region["near_slab"] = float(np.median(lengths[near]))
        result = dict(
            name=key,
            cells=grid.n_cells,
            surface_triangles=skin.n_cells,
            boundary_counts=counts,
            minimum=float(q.min()),
            surface_minimum=float(sq.min()),
            median_edge_km=lengths_by_region,
        )
        print(result)
        return result


def replay():
    """Regenerate one winner per graded sizing field before accepting the saved file."""
    with (OUT / "results.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len({r["case"] for r in rows}) == len(rows) == 56
    checked = []
    for field in ("radial", "points", "slab"):
        passing = [
            row
            for row in rows
            if row["field"] == field and int(row["failed"]) == 0 and int(row["surface_failed"]) == 0
        ]
        if not passing:
            raise RuntimeError(f"No passing mesh for {field}")
        winner = max(passing, key=lambda row: float(row["minimum"]))
        branch = "independent" if winner["stage"] == "netgen" else "combined"
        for row in trial(field, int(winner["algorithm"]), float(winner["grading"]), branch):
            if row["stage"] == winner["stage"]:
                if winner["digest"] != row["digest"]:
                    raise RuntimeError(f"Reproduction mismatch for {row['case']}")
                checked.append(verify(row))
    assert len(checked) == 3
    (OUT / "verified.json").write_text(json.dumps(checked, indent=2) + "\n")


def build_one(field):
    """Rebuild only the recommended Delaunay recipe and check the UW3 import."""
    final = list(trial(field, 1, 0.2, "combined"))[-1]
    if final["failed"] or final["surface_failed"]:
        raise RuntimeError("Generation failed the 0.2 threshold")
    result = verify(final)
    (OUT / (final["case"] + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    print(gmsh.__version__, uw.__file__)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only", action="store_true", help="Reproduce graded winners from results.csv"
    )
    mode.add_argument(
        "--build",
        choices=("radial", "slab", "slab7"),
        help="Build one mesh with depth sizing, or Slab2 targets of 10 or 7 km",
    )
    if gmsh.__version__ != "5.0.0" or uw.mpi.size != 1 or not __debug__:
        raise RuntimeError("Use the Gmsh 5.0.0 launcher on one MPI rank with assertions enabled.")
    args = parser.parse_args()
    if args.build:
        build_one(args.build)
    else:
        if not args.verify_only:
            bench()
        replay()

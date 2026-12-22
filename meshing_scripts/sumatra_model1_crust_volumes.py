# %% Sumatra Model 1 — conforming crustal volumes
# Run with the HWR-2 and CRUST1.0 outputs in place using the UW3 / Gmsh 5 launcher.
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import gmsh
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

try:
    import sumatra_model1_crust as crust
except ModuleNotFoundError:
    from meshing_scripts import sumatra_model1_crust as crust

hwr = crust.hwr
p = hwr.plates
R = crust.R
output = hwr.output.parent / "model1_crust_volumes"
names = {6: "OceanicCrust", 7: "UpperPlateCrust"}
mohos = {26: "OceanicMoho", 37: "UpperPlateMoho"}


def inputs():
    g = pv.read(hwr.output / "volume.vtu")
    layers = dict(np.load(crust.output / "layers.npz"))
    np.testing.assert_array_equal(layers.pop("points"), g.points)
    return g.points, g.cells_dict[10].astype(np.int32), g["MaterialID"].copy(), layers


# %% Select a connected set of tetrahedra on the crustal side of each Moho.
def partition(x, t, mat, layers, weight=0.23):
    depth = layers["depth"]
    m = mat.copy()
    for k, name in crust.plates.items():
        rows = np.flatnonzero(mat == k)
        c = t[rows]
        pair, _, _ = p.neighbours(c, np.empty((0, 3), int), len(x))
        d = layers[name][1] - depth
        score = d[c].mean(1) / np.maximum(0.1, np.ptp(depth[c], axis=1))
        pin = (depth[c] == 0).any(1)
        score[pin] = 10
        shell = p.cut(score, pair, weight)
        for i in range(20):
            cl = p.components(shell, pair)
            for side in (True, False):
                groups, n = np.unique(cl[shell == side], return_counts=True)
                print(k, i, side, len(groups), sorted(n)[-4:], flush=True)
                shell[np.isin(cl, groups[n < n.max()])] = not side
            for side in (False, True):
                bad = p.split_stars(c, pair, shell == side)
                if len(bad):
                    print("split", len(bad))
                    change = np.isin(c, bad).any(1) & (shell == side)
                    shell[change] = not side
                    break
            else:
                break
        else:
            raise RuntimeError("Crust partition did not converge")
        assert shell[pin].all()
        cl = p.components(shell, pair)
        assert all(len(np.unique(cl[shell == side])) == 1 for side in (True, False))
        m[rows[shell]] = k + 4
    return m


# %% Move interior nodes radially toward the requested depths. Pin all original surfaces.
quality = crust.terrain.shell.quality


def surfaces(x, t, m):
    pair, idx, _ = p.neighbours(t, np.empty((0, 3), int), len(x))
    faces, groups = p.shared(t, pair, idx, m)
    flip = groups[:, 0] < groups[:, 1]
    faces[flip] = faces[flip, ::-1]
    labels = 10 * groups.min(1) + groups.max(1)
    new = np.isin(labels, list(mohos))
    fixed = np.zeros(len(x), bool)
    fixed[faces[~new]] = True
    skin = pv.UnstructuredGrid({10: t}, x).extract_surface(algorithm="dataset_surface")
    fixed[skin["vtkOriginalPointIds"]] = True
    return faces[new], labels[new], fixed


def fit(x, t, layers, faces, codes, fixed):
    u = x / np.linalg.norm(x, axis=1)[:, None]
    delta = np.zeros(len(x))
    for k, name in crust.plates.items():
        ids = np.unique(faces[codes == 11 * k + 4])
        delta[ids] = layers["depth"][ids] - layers[name][1, ids]
        print(
            name,
            len(ids),
            "fixed",
            fixed[ids].sum(),
            "initial",
            np.percentile(abs(delta[ids]), [50, 95, 100]),
        )
    delta[fixed] = 0
    moving = delta != 0
    cells = t[moving[t].any(1)]
    print("affected", len(cells))
    # Use the UW3 corner-quality objective on all violating stars. Allow neighbouring
    # interior nodes to move radially so that the fitted interfaces can stay smooth.
    from underworld3.utilities.tetrahedral_smoothing import _loss
    from scipy.optimize import minimize

    step = delta.copy()
    relevant = cells
    on = moving
    y = x.copy()
    for iteration in range(4):
        y = x + u * (step[:, None] / R)
        q = quality(pv.UnstructuredGrid({10: relevant}, y))
        bad = relevant[q < 0.218]
        if not len(bad):
            break
        print("relax", iteration, len(bad), q.min(), flush=True)
        # Identify a compact problem using only currently active constraints.
        if iteration == 0:
            active = bad
        else:
            active = np.unique(np.vstack((active, bad)), axis=0)
        ids = np.unique(active)
        ids = ids[~fixed[ids]]
        lut = np.full(len(x), len(ids))
        lut[ids] = np.arange(len(ids))
        local = lut[active]
        scale = np.ones((len(ids), 1))
        orig = x[active] * R
        direction = u[ids]
        floor = np.full(len(active), 0.226)
        penalty = np.where(on[ids], 2.0e-6, 1.0e-6)

        def fun(s):
            loss, grad = _loss((s[:, None] * direction).ravel(), orig, scale, local, floor, 0.0)
            e = s - delta[ids]
            return (
                loss + 0.5 * np.sum(penalty * e * e),
                np.sum(grad.reshape(-1, 3) * direction, axis=1) + penalty * e,
            )

        step[ids] = minimize(
            fun,
            step[ids],
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 30, "maxcor": 4, "gtol": 1e-8},
        ).x
        moving = step != 0
        relevant = t[moving[t].any(1)]
    cells = relevant
    target = np.full(len(cells), 0.20005)
    y = x.copy()
    for j in range(18):
        y[moving] = x[moving] + u[moving] * step[moving, None] / R
        q = quality(pv.UnstructuredGrid({10: cells}, y))
        fq = quality(pv.PolyData.from_regular_faces(y, faces))
        bad = q <= target
        weak = fq <= 0.205
        print(j, q.min(), bad.sum(), fq.min(), weak.sum(), flush=True)
        if not (bad.any() or weak.any()):
            break
        ids = np.unique(np.r_[cells[bad].ravel(), faces[weak].ravel()])
        step[ids] *= 0.55
    assert q.min() > 0.2 and fq.min() > 0.2
    np.testing.assert_array_equal(x[fixed], y[fixed])
    return y


# %% Gmsh 5 discrete volumes reuse the exact line and surface entities of HWR-2.
def write(path, x, y, t, m, faces, codes):
    gmsh.initialize([], readConfigFiles=False)
    model = gmsh.model
    mesh = model.mesh
    try:
        gmsh.option.setNumber("General.Verbosity", 2)
        gmsh.open(str(hwr.output / "mesh.msh"))
        tags, coords, _ = mesh.getNodes()
        dist, ix = cKDTree(coords.reshape(-1, 3)).query(x)
        assert not dist.any() and len(np.unique(ix)) == len(tags)
        ids = tags[ix]
        changed = (x != y).any(1)
        mesh.setNodes(ids[changed], y[changed].ravel(), [])
        model.removePhysicalGroups([(3, i) for i in (72, 73, 75, 99999)])
        for k, name in crust.plates.items():
            parent = 70 + k
            child = parent + 4
            mesh.removeElements(3, parent)
            model.addDiscreteEntity(3, child)
            for i in (k, k + 4):
                mesh.addElementsByType(70 + i, 4, [], ids[t[m == i]].ravel())
            model.addPhysicalGroup(3, [parent, child], parent, name=p.materials[k])
            model.addPhysicalGroup(3, [parent], 80 + k, name=name + "LithosphericMantle")
            model.addPhysicalGroup(3, [child], child, name=names[k + 4])
        model.addPhysicalGroup(3, [72, 74, 76], 75, name="IncomingPlate")
        model.addPhysicalGroup(3, [71, 72, 73, 74, 76, 77], 99999, name="Elements")
        for code, name in mohos.items():
            model.addDiscreteEntity(2, code)
            mesh.addElementsByType(code, 2, [], ids[faces[codes == code]].ravel())
            model.addPhysicalGroup(2, [code], code, name=name)
        mesh.reclassifyNodes()
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def load_model():
    return hwr.bases.b.load_model(output / "mesh.msh")


def verify(
    path, y, t, m, faces, codes, *, extra_regions=None, extra_contacts=None, aggregate_contacts=None
):
    from underworld3.utilities.place_surface import _tet_vertices
    from underworld3.utilities._plex_topology import closure_points

    old = json.loads((hwr.output / "quality.json").read_text())
    model = hwr.bases.b.load_model(path, names=old["curve_labels"])
    dm = model.dm
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    dist, ix = cKDTree(y).query(xyz)
    assert not dist.any() and len(np.unique(ix)) == len(y)
    cells = ix[_tet_vertices(dm)].astype(np.int32)
    assert len(cells) == len(t)

    def check(a, b):
        a = np.sort(a, axis=1)
        b = np.sort(b, axis=1)
        np.testing.assert_array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)])

    for k, name in {
        1: "Mantle",
        2: "OceanicLithosphericMantle",
        3: "UpperPlateLithosphericMantle",
        4: "IncomingContinental",
        **names,
        **(extra_regions or {}),
    }.items():
        mask = model.cells_labelled(name)
        print(name, mask.sum(), flush=True)
        check(cells[mask], t[m == k])
        if k in [2, 3]:
            np.testing.assert_array_equal(
                model.cells_labelled(p.materials[k]), mask | model.cells_labelled(names[k + 4])
            )
    aggregate_contacts = aggregate_contacts or {}
    for tag, name in {**mohos, **(extra_contacts or {})}.items():
        a = dm.getStratumIS(name, tag).getIndices().copy()
        lo, hi = dm.getDepthStratum(2)
        a = a[(a >= lo) & (a < hi)]
        assert all(dm.getSupportSize(i) == 2 for i in a)
        check(
            ix[closure_points(dm, a, 0) - dm.getDepthStratum(0)[0]].reshape(-1, 3),
            faces[np.isin(codes, aggregate_contacts.get(tag, [tag]))],
        )
    _, top, curves, lines, *_ = hwr.bases.original()
    np.testing.assert_array_equal(top.points, y[: top.n_points])
    _, info = hwr.bases.b.network()
    lookup = {k: lines[curves["FeatureID"] == k] for k in np.unique(curves["FeatureID"])}
    report = {}
    hwr.bases.b.verify_curves(dm, xyz, np.argsort(ix)[top.regular_faces], y, lookup, info, report)
    assert report["curve_labels"] == old["curve_labels"]
    for name, tag in [(w.name, w.value) for w in crust.terrain.shell.Walls] + [
        (v, k) for k, v in p.interfaces.items()
    ]:
        a = dm.getStratumIS(name, tag).getIndices().copy()
        expected = old["labels"][name] if tag < 10 else old["interfaces"][name]["count"]
        assert ((a >= lo) & (a < hi)).sum() == expected
    return report


# %% Export the actual shared triangles and the mixed line/tetrahedron model.
def export(folder, x, y, t, mat, m, layers, faces, codes):
    g = pv.read(hwr.output / "model1.vtu")
    np.testing.assert_array_equal(g.cells_dict[10], t)
    np.testing.assert_array_equal(g.points, x)
    g.points = y.copy()
    solid = pv.UnstructuredGrid({10: t}, y)
    q = quality(solid)
    assert q.min() > 0.2
    vol = solid.compute_cell_sizes(length=False, area=False)["Volume"] * R**3
    assert vol.min() > 0
    report = dict(gmsh=gmsh.__version__, tetrahedra=len(t), minimum=float(q.min()), regions={})
    depth = layers["depth"] - R * (np.linalg.norm(y, axis=1) - np.linalg.norm(x, axis=1))
    g.cell_data["ParentID"] = g["MaterialID"].copy()
    g["MaterialID"][: len(t)] = m
    g["scaled_jacobian"][: len(t)] = q
    for k, name in {
        2: "OceanicLithosphericMantle",
        3: "UpperPlateLithosphericMantle",
        **names,
    }.items():
        sel = m == k
        skin = pv.UnstructuredGrid({10: t[sel]}, y).extract_surface(algorithm="dataset_surface")
        stats = crust.terrain.quality(skin)
        assert skin.n_open_edges == 0 and stats["minimum"] > 0.2
        report["regions"][name] = dict(
            count=int(sel.sum()),
            volume_km3=float(vol[sel].sum()),
            minimum=float(q[sel].min()),
            skin=stats,
        )
        g.cell_data[name] = np.r_[sel, np.zeros(g.n_cells - len(t))].astype(np.uint8)
    ocean = np.flatnonzero(mat == 2)
    z = depth[t[ocean]].mean(1).clip(min=0)
    for key, value in dict(DepthBelowFloor_km=z, **hwr.differences(g["Age_Ma"][ocean], z)).items():
        g[key][ocean] = value
    parts = []
    cover = np.zeros(g.n_cells, np.float32)
    for k, name in crust.plates.items():
        rows = np.flatnonzero(m == k + 4)
        cover[rows] = crust.positive_fraction((layers[name][0] - depth)[t[rows]])
        code = 11 * k + 4
        ids, index = np.unique(faces[codes == code], return_inverse=True)
        part = pv.PolyData.from_regular_faces(y[ids], index.reshape(-1, 3))
        part.cell_data["InterfaceID"] = np.full(part.n_cells, code)
        part.cell_data["scaled_jacobian"] = quality(part)
        part.point_data["DepthBelowSeaLevel_km"] = R * (1 - np.linalg.norm(part.points, axis=1))
        part.point_data["DepthBelowTerrain_km"] = depth[ids]
        part.point_data["MohoTarget_km"] = layers[name][1, ids]
        err = depth[ids] - layers[name][1, ids]
        part.point_data["Error_km"] = err
        report[name] = dict(
            moho=crust.terrain.quality(part),
            vertex_abs_error_km_p50_p95_max=np.percentile(abs(err), [50, 95, 100]).tolist(),
        )
        parts.append(part)
    pv.merge(parts, merge_points=False).save(folder / "moho.vtp")
    g.cell_data["SedimentFraction"] = cover
    g.cell_data["CrystallineFraction"] = g["OceanicCrust"] + g["UpperPlateCrust"] - cover
    g.set_active_scalars("MaterialID", preference="cell")
    print(report, flush=True)
    g.save(folder / "model1.vtu")
    return report


# %% Compare the first radial exit from each crust with the local geological target.
# A ray can intersect a folded contact more than once. Find the nearest face
# using the barycentric weights of the projected ray in each candidate triangle.
def rays(tri, starts):
    dirs = tri / np.linalg.norm(tri, axis=2)[:, :, None]
    mid = dirs.mean(1)
    rad = np.linalg.norm(dirs - mid[:, None], axis=2).max()
    ids = cKDTree(mid).query_ball_point(
        starts / np.linalg.norm(starts, axis=1)[:, None], rad * 1.01
    )
    i = np.repeat(np.arange(len(starts)), [len(row) for row in ids])
    b = np.linalg.solve(
        tri[np.concatenate(ids).astype(int)].transpose(0, 2, 1), starts[i, :, None]
    )[:, :, 0]
    valid = b.min(1) >= -1e-7
    result = np.full(len(starts), np.inf)
    np.minimum.at(
        result, i[valid], (1 - 1 / b[valid].sum(1)) * np.linalg.norm(starts[i[valid]], axis=1) * R
    )
    return result


def measure(folder, report):
    skin = pv.read(crust.output / "thickness.vtp")
    base = pv.read(hwr.output / "interfaces.vtp")
    moho = pv.read(folder / "moho.vtp")
    area = skin.compute_cell_sizes(length=False, volume=False)["Area"]
    rng = np.random.default_rng(2026)
    for k, name in crust.plates.items():
        sel = skin.cell_data["PlateID"] == k
        w = area[sel]
        sample = skin.regular_faces[sel][rng.choice(len(w), 4000, p=w / w.sum())]
        starts = skin.points[sample].mean(1)
        target = skin["SolidColumn_km"][sample].mean(1)

        def distance(surface, labels):
            mask = np.isin(surface["InterfaceID"], labels)
            return rays(surface.points[surface.regular_faces[mask]], starts)

        limit = distance(base, [12, 23, 24] if k == 2 else [13, 23, 34])
        assert np.isfinite(limit).all()
        actual = np.minimum(limit, distance(moho, [11 * k + 4]))
        err = abs(actual - np.minimum(target, limit))
        report[name].update(
            samples=len(sample),
            target_limited_by_plate=int((limit < target).sum()),
            thickness_km_p05_p50_p95=np.percentile(actual, [5, 50, 95]).tolist(),
            radial_abs_error_km_p50_p95_max=np.percentile(err, [50, 95, 100]).tolist(),
        )


# %% Slice the exported tetrahedra through Sumatra and Java, centred at the trench.
def show(folder):
    from matplotlib.figure import Figure
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    g = pv.read(folder / "model1.vtu")
    t = g.cells_dict[10]
    solid = pv.UnstructuredGrid({10: t}, g.points)
    solid.cell_data["material"] = np.asarray(g["MaterialID"][: len(t)]).copy()
    np.testing.assert_array_equal(g["scaled_jacobian"][: len(t)], quality(solid))
    for k, name in names.items():
        np.testing.assert_array_equal(g["MaterialID"] == k, g[name])
    curves = pv.read(hwr.bases.b.output / "boundaries.vtp")
    a, b = curves.lines.reshape(-1, 3)[curves["SundaTrench"] == 1, 1:].T
    assert g["SundaTrench"].sum() == len(a)
    ink = "#143249"
    fig = Figure(figsize=(13, 7.6), layout="constrained")
    colors = {1: "#e3edf0", 2: "#91b6c1", 3: "#91b6c1", 4: "#bcadce", 6: "#007990", 7: "#e08040"}
    fig.suptitle(
        "Sumatra Model 1   /   Crust in the HWR-2 mesh", color=ink, weight="bold", fontsize=18
    )

    def vector(lon):
        return np.array([np.cos(np.radians(lon)), np.sin(np.radians(lon)), 0])

    for i, (title, v, u) in enumerate(
        [
            ("Sumatra   /   Equator, west to east", vector(98), vector(188)),
            ("Java   /   112° E, south to north", vector(112), np.array([0, 0, 1])),
        ]
    ):
        ax = fig.add_subplot(2, 1, i + 1)
        normal = np.cross(v, u)
        offset = curves.points @ normal
        (j,) = np.flatnonzero(offset[a] * offset[b] <= 0)
        zero = curves.points[a[j]] + (curves.points[b[j]] - curves.points[a[j]]) * offset[a[j]] / (
            offset[a[j]] - offset[b[j]]
        )
        angle = np.arctan2(zero @ u, zero @ v)
        section = solid.slice(normal=normal, origin=(0, 0, 0)).triangulate()
        x = section.points
        planar = np.c_[R * (np.arctan2(x @ u, x @ v) - angle), R * (1 - np.linalg.norm(x, axis=1))]
        ax.add_collection(
            PolyCollection(
                planar[section.regular_faces],
                facecolors=[colors[k] for k in section["material"]],
                edgecolors=(0.09, 0.19, 0.26, 0.18),
                linewidth=0.28,
            )
        )
        ax.axvline(0, color=ink, ls=":", lw=1)
        ax.set(xlim=(-550, 550), ylim=(65, -6), ylabel="Depth (km)")
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_title(title, loc="left", color=ink, weight="bold")
        if not i:
            ax.legend(
                handles=[
                    Patch(color=colors[k], label=label)
                    for k, label in [
                        (6, "Oceanic crust"),
                        (7, "Upper-plate crust"),
                        (2, "Lithospheric mantle"),
                        (1, "Mantle"),
                    ]
                ],
                loc="lower right",
                ncol=4,
                framealpha=0.94,
            )
    ax.set_xlabel("Distance from the Sunda trench (km)")
    fig.savefig(folder / "crust.png", dpi=160)


# %% Publish only after the UW3 labels and exported elements pass validation.
def publish(folder, report):
    old = json.loads((hwr.output / "quality.json").read_text())
    for key in (
        "labels",
        "interfaces",
        "depth_below_sea_level_km",
        "coordinate_unit",
        "reference_radius_km",
    ):
        report[key] = old[key]
    report["material_ids"] = {
        **p.materials,
        2: "OceanicLithosphericMantle",
        3: "UpperPlateLithosphericMantle",
        **names,
    }
    report["crust_definition"] = (
        "GEBCO terrain to CRUST1.0 Moho, including sediments. Radial errors use targets limited by plate contacts."
    )
    (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    output.mkdir(exist_ok=True)
    for name in ["mesh.msh", "model1.vtu", "moho.vtp", "quality.json", "view.html", "crust.png"]:
        (folder / name).replace(output / name)


def run():
    x, t, mat, layers = inputs()
    m = partition(x, t, mat, layers)
    faces, codes, fixed = surfaces(x, t, m)
    y = fit(x, t, layers, faces, codes, fixed)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        write(folder / "mesh.msh", x, y, t, m, faces, codes)
        report = export(folder, x, y, t, mat, m, layers, faces, codes)
        measure(folder, report)
        show(folder)
        crust.interactive(folder)
        report.update(verify(folder / "mesh.msh", y, t, m, faces, codes))
        publish(folder, report)
    print(output)


if __name__ == "__main__":
    run()

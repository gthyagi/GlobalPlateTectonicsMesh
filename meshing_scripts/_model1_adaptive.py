"""Local sizing and conforming repair trials for the six Model 1 regions."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import gmsh
import meshio
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

CONTACTS = (
    "South",
    "East",
    "North",
    "West",
    "Upper",
    "Lower",
    "OceanicMoho",
    "CrustJoin",
    "LithosphereJoin",
    "OceanicLAB",
    "SlabMoho",
    "Megathrust",
    "SlabCrustMantleContact",
    "SlabMantleContact",
    "UpperPlateBase",
)
LAYERS = (
    ("OceanicCrustTop", "OceanicMoho"),
    ("OceanicMoho", "OceanicLAB"),
    ("SlabCrustTop", "SlabMoho"),
    ("SlabMoho", "SlabLithosphereBottom"),
    ("UpperPlateTop", "UpperPlateBottom"),
)


def patch(x, f):
    ids, local = np.unique(f, return_inverse=True)
    return pv.PolyData(x[ids], np.c_[np.full(len(f), 3), local.reshape(-1, 3)])


def measure(x, t, r, q, tri, pairs, labels, out, filename="interfaces.csv"):
    """Estimate separation using closest points on triangles in both directions."""
    bad = np.flatnonzero(q <= 0.2)
    if not len(bad):
        return None
    centers = x[t[bad]].mean(1)
    face = np.empty(len(bad), int)
    distance = np.empty(len(bad))
    for k in np.unique(r[bad]):
        m = r[bad] == k
        rows = np.flatnonzero((pairs == k).any(1))
        idx, p = patch(x, tri[rows]).find_closest_cell(centers[m], return_closest_point=True)
        face[m] = rows[idx]
        distance[m] = np.linalg.norm(centers[m] - p, axis=1)
    name = np.full(len(tri), "unknown", dtype="U32")
    for key in CONTACTS:
        name[labels[key]] = key
    lengths = np.linalg.norm(x[tri] - x[tri[:, [1, 2, 0]]], axis=2)
    spacing = np.full(len(tri), np.inf)
    opposite = np.full(len(tri), -1)
    for a, b in LAYERS:
        for u, v in ((a, b), (b, a)):
            i, j = np.flatnonzero(labels[u]), np.flatnonzero(labels[v])
            c = x[tri[i]].mean(1)
            idx, p = patch(x, tri[j]).find_closest_cell(c, return_closest_point=True)
            d = np.linalg.norm(c - p, axis=1)
            take = d < spacing[i]
            spacing[i[take]] = d[take]
            opposite[i[take]] = j[idx[take]]
    # Use the smaller target on each paired patch. Taper refinement near tips.
    h = lengths.mean(1)
    hot = np.unique(face)
    target = h.copy()
    for _ in range(2):
        hot = np.unique(np.r_[hot, opposite[hot][opposite[hot] >= 0]])
    target[hot] = np.minimum(h[hot], np.maximum(0.5 * h[hot], 1.4 * spacing[hot]))
    both = hot[opposite[hot] >= 0]
    np.minimum.at(target, opposite[both], target[both])
    size = np.full(len(x), np.inf)
    np.minimum.at(size, tri, target[:, None])
    rows = np.c_[
        bad, r[bad], q[bad], face, distance, lengths[face].max(1), spacing[face], target[face]
    ].astype(object)
    rows = np.column_stack((rows, name[face]))
    np.savetxt(
        out / filename,
        rows,
        delimiter=",",
        fmt="%d,%d,%.9g,%d,%.6g,%.6g,%.6g,%.6g,%s",
        header="Cell,Material,SJ,Face,DistanceKm,LongestKm,SeparationKm,TargetKm,NearestContact",
        comments="",
    )
    stats = {n: int((name[face] == n).sum()) for n in np.unique(name[face])}
    print(
        stats,
        "targeted faces",
        sum(target < h),
        "edge exceeds twice gap",
        sum(lengths[face].max(1) > 2 * spacing[face]),
    )
    return size, hot, spacing


def mmg(mode, x, f, t, out, name, h=None):
    """Run the PETSc installation's MMG tools in isolated working directories."""
    exe = Path(sys.prefix) / "opt/petsc/bin" / (mode + "_O3")
    with TemporaryDirectory() as wd:
        src, dst = Path(wd) / "in.mesh", Path(wd) / "out.meshb"
        with src.open("w") as fp:
            print("MeshVersionFormatted 2\nDimension 3\nVertices", len(x), sep="\n", file=fp)
            np.savetxt(fp, np.c_[x, np.zeros(len(x))], fmt="%.17g %.17g %.17g %d")
            print("Triangles", len(f), sep="\n", file=fp)
            np.savetxt(fp, np.c_[f + 1, np.ones(len(f))], fmt="%d")
            if t is None:
                e, count = np.unique(
                    np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                    axis=0,
                    return_counts=True,
                )
                edges = e[count != 2]
                if len(edges):
                    print("Edges", len(edges), sep="\n", file=fp)
                    np.savetxt(fp, np.c_[edges + 1, np.ones(len(edges))], fmt="%d")
                    print("RequiredEdges", len(edges), sep="\n", file=fp)
                    np.savetxt(fp, np.arange(1, len(edges) + 1), fmt="%d")
            else:
                print("RequiredTriangles", len(f), sep="\n", file=fp)
                np.savetxt(fp, np.arange(1, len(f) + 1), fmt="%d")
                print("Tetrahedra", len(t), sep="\n", file=fp)
                np.savetxt(fp, np.c_[t + 1, np.ones(len(t))], fmt="%d")
            print("End", file=fp)
        args = ["-optim", "-nosurf"]
        if h is not None:
            sol = src.with_suffix(".sol")
            with sol.open("w") as fp:
                print(
                    "MeshVersionFormatted 2\nDimension 3\nSolAtVertices",
                    len(x),
                    "1 1",
                    sep="\n",
                    file=fp,
                )
                np.savetxt(fp, h)
                print("End", file=fp)
            args = ["-sol", sol, "-hgrad", "1.3", "-hausd", "0.2", "-nosizreq"]
        proc = subprocess.run(
            [exe, "-in", src, "-out", dst, *args, "-v", "3"],
            capture_output=True,
            text=True,
            cwd=wd,
            timeout=120,
        )
        (out / (name + ".log")).write_text(proc.stdout + proc.stderr)
        if proc.returncode or not dst.exists():
            return None
        result = meshio.read(dst)
        return result.points, result.cells_dict["triangle" if t is None else "tetra"]


def propose(x, tri, labels, size, hot, out):
    """MMGS suggests local density. Project proposals onto existing edges."""
    suggested = set()
    stats = {}
    for key in CONTACTS[6:]:
        rows = hot[labels[key][hot]]
        if not len(rows):
            continue
        rows = np.flatnonzero(labels[key] & np.isin(tri, np.unique(tri[rows])).any(1))
        ids, inv = np.unique(tri[rows], return_inverse=True)
        f = inv.reshape(-1, 3)
        result = mmg("mmgs", x[ids], f, None, out, key, size[ids])
        if result is None:
            stats[key] = None
            continue
        y, g = result
        sj = patch(y, g).cell_quality("scaled_jacobian")["scaled_jacobian"]
        edges = np.unique(
            np.sort(tri[rows][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
        )
        lengths = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
        d = cKDTree(y).query(x[edges].mean(1))[0]
        near = (d < 0.25 * lengths) & (lengths > 1.25 * size[edges].mean(1))
        suggested.update(map(tuple, edges[near].tolist()))
        stats[key] = [len(f), len(g), float(sj.min()), int(near.sum())]
    (out / "mmgs.json").write_text(json.dumps(stats, indent=2))
    print("MMGS", stats)
    return suggested


def incidence(n, c):
    return csr_matrix(
        (np.ones(c.size, bool), (c.ravel(), np.repeat(np.arange(len(c)), c.shape[1]))),
        shape=(n, len(c)),
    )


def star(inc, i):
    return inc.indices[inc.indptr[i] : inc.indptr[i + 1]]


def shell(t):
    faces = t[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, idx, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    if count.max() > 2:
        raise ValueError("Non-manifold tetrahedra")
    return faces[idx[count == 1]]


def generate(p, f, h, method):
    gmsh.clear()
    gmsh.model.add("local")
    s = gmsh.model.addDiscreteEntity(2)
    mesh = gmsh.model.mesh
    mesh.addNodes(2, s, np.arange(1, len(p) + 1), p.ravel())
    mesh.addElementsByType(s, 2, [], (f + 1).ravel())
    loop = gmsh.model.geo.addSurfaceLoop([s])
    tag = gmsh.model.geo.addVolume([loop])
    gmsh.model.geo.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    mesh.generate(3)
    if method:
        mesh.optimize(method, niter=3)
    tags, coords, _ = mesh.getNodes()
    _, nodes = mesh.getElementsByType(4, tag)
    if len(nodes) == 0:
        return None
    inv = np.full(int(tags.max()) + 1, -1)
    inv[tags] = np.arange(len(tags))
    return coords.reshape(-1, 3), inv[nodes].reshape(-1, 4)


def check_fill(p, f, result):
    """Accept only exact shell correspondence and a positive, closed fill."""
    from underworld3.meshing.geological_repair import _scores

    if result is None:
        return None
    y, c = result
    if not len(c) or not np.isfinite(y).all():
        return None
    d, idx = cKDTree(y).query(p)
    if d.max() > 1e-8 or len(np.unique(idx)) != len(p):
        return None
    order = np.r_[idx, np.setdiff1d(np.unique(c), idx)]
    inv = np.full(len(y), -1)
    inv[order] = np.arange(len(order))
    c = inv[c]
    y = y[order]
    y[: len(p)] = p
    if not np.all(_scores(y, c) > 0):
        return None
    b = shell(c)
    if len(b) != len(f) or set(map(tuple, np.sort(b, axis=1))) != set(
        map(tuple, np.sort(f, axis=1))
    ):
        return None
    return y, c, _scores(y, c)


def cavities(x, t, r, q, tri, size, out, visited=None):
    """Test alternatives on full stars of free nodes, leaving the shell fixed."""
    inc = incidence(len(x), t)
    fixed = np.zeros(len(x), bool)
    fixed[tri] = True
    used = np.zeros(len(t), bool)
    seen = set()
    additions = []
    tags = []
    points = []
    count = len(x)
    trials = {}

    def rank(v):
        return (int((v <= 0.2).sum()), -float(v.min()))

    own = not gmsh.isInitialized()
    if not own:
        raise RuntimeError("Close the active Gmsh model before cavity trials")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for seed in np.argsort(q):
            if q[seed] > 0.2:
                break
            for vertex in t[seed]:
                if fixed[vertex] or vertex in seen:
                    continue
                seen.add(vertex)
                ids = star(inc, vertex)
                if used[ids].any() or np.ptp(r[ids]):
                    continue
                if visited is not None:
                    # Compaction renumbers vertices. Geometry preserves the local ordering.
                    key = (x[vertex].tobytes(), x[t[ids]].tobytes())
                    if key in visited:
                        continue
                    visited.add(key)
                f = shell(t[ids])
                nodes, inv = np.unique(f, return_inverse=True)
                if vertex in nodes:
                    continue
                p = x[nodes]
                b = inv.reshape(-1, 3)
                best = rank(q[ids])
                winner = None
                h = min(np.ptp(p, axis=0).max(), np.median(size[nodes]))
                for method in ("", "Relocate3D", "Netgen", "MMG3D"):
                    if method == "MMG3D" and len(seen) > 32:
                        continue
                    key = method or "Delaunay"
                    info = trials.setdefault(key, dict(attempted=0, valid=0, accepted=0, errors=0))
                    info["attempted"] += 1
                    try:
                        if method == "MMG3D":
                            orig = np.searchsorted(nodes, t[ids])
                            orig[t[ids] == vertex] = len(nodes)
                            result = mmg(
                                "mmg3d",
                                np.vstack([p, x[vertex]]),
                                b,
                                orig,
                                out,
                                "volume_" + str(vertex),
                            )
                        else:
                            result = generate(p, b, h, method)
                        checked = check_fill(p, b, result)
                    except Exception as exc:
                        info["errors"] += 1
                        info["example"] = str(exc)[:150]
                        continue
                    if checked is None:
                        continue
                    info["valid"] += 1
                    y, c, score = checked
                    if score.min() >= q[ids].min() and rank(score) < best:
                        best = rank(score)
                        winner = (key, y, c)
                        if best[0] == 0:
                            break
                if winner is None:
                    continue
                key, y, c = winner
                trials[key]["accepted"] += 1
                used[ids] = True
                extra = y[len(nodes) :]
                additions.append(np.r_[nodes, np.arange(count, count + len(extra))][c])
                tags.append(np.full(len(c), r[seed]))
                points.extend(extra)
                count += len(extra)

    finally:
        gmsh.finalize()
    print(trials)
    (out / "cavities.json").write_text(json.dumps(trials, indent=2))
    if points:
        x = np.vstack([x, points])
    return x, np.vstack([t[~used], *additions]), np.concatenate([r[~used], *tags])


def refine_contacts(x, t, r, q, tri, suggested, curves, out):
    """Split a shared edge once and rebuild both material fans before acceptance."""
    from underworld3.meshing.geological_repair import _children, _scores

    inc = incidence(len(x), t)
    faces = incidence(len(x), tri)
    protected = set(map(tuple, np.sort(np.vstack(list(curves.values())), axis=1).tolist()))
    used = np.zeros(len(t), bool)
    changed = np.zeros(len(tri), bool)
    extra = []
    blocks = []
    materials = []
    new_faces = []
    parents = []
    summary = dict(tested=0, surface_pass=0, accepted=0, gmsh_failed=0)
    seen = set()
    if gmsh.isInitialized():
        raise RuntimeError("Close Gmsh before refinement")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for seed in np.argsort(q):
            if q[seed] > 0.2:
                break
            if used[seed]:
                continue
            e = np.sort(t[seed])
            for a, b in e[np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])]:
                if (a, b) in seen or (a, b) not in suggested or (a, b) in protected:
                    continue
                seen.add((a, b))
                rows = np.intersect1d(star(faces, a), star(faces, b))
                if len(rows) != 2 or changed[rows].any():
                    continue
                fan = np.intersect1d(star(inc, a), star(inc, b))
                if len(np.unique(r[fan])) != 2:
                    continue
                # Expand by a face layer to allow internal diagonal swaps.
                pool = np.union1d(star(inc, a), star(inc, b))
                edge_faces = set(
                    map(
                        tuple,
                        np.sort(
                            t[fan][:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3),
                            axis=1,
                        ),
                    )
                )
                ids = np.array(
                    [
                        i
                        for i in pool
                        if any(
                            tuple(row) in edge_faces
                            for row in np.sort(
                                t[i][[[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], axis=1
                            )
                        )
                    ]
                )
                ids = ids[np.isin(r[ids], r[fan])]
                if used[ids].any():
                    continue
                summary["tested"] += 1
                nodes, inv = np.unique(t[ids], return_inverse=True)
                local = inv.reshape(-1, 4)
                edge = np.searchsorted(nodes, [a, b])
                y = np.vstack([x[nodes], (x[a] + x[b]) / 2])
                f, _ = _children(np.searchsorted(nodes, tri[rows]), edge, len(nodes))
                if patch(y, f).cell_quality("scaled_jacobian")["scaled_jacobian"].min() <= 0.2:
                    continue
                summary["surface_pass"] += 1
                pieces = []
                codes = []
                for k in np.unique(r[fan]):
                    sub = local[r[ids] == k]
                    split, _ = _children(sub, edge, len(nodes))
                    border = shell(split)
                    boundary, ind = np.unique(border, return_inverse=True)
                    p = y[boundary]
                    bf = ind.reshape(-1, 3)
                    try:
                        trial = check_fill(p, bf, generate(p, bf, np.ptp(p, axis=0).max(), ""))
                    except Exception:
                        summary["gmsh_failed"] += 1
                        trial = None
                    if trial is not None and len(trial[0]) == len(boundary):
                        split = boundary[trial[1]]
                    pieces.append(split)
                    codes.extend([k] * len(split))
                cells = np.vstack(pieces)
                v = _scores(y, cells)
                if v.min() < q[ids].min() or (v <= 0.2).sum() >= (q[ids] <= 0.2).sum():
                    continue
                mapping = np.r_[nodes, len(x) + len(extra)]
                extra.append(y[-1])
                blocks.append(mapping[cells])
                materials.extend(codes)
                new_faces.append(mapping[f])
                parents.extend(np.tile(rows, 2))
                used[ids] = True
                changed[rows] = True
                summary["accepted"] += 1
                break
    finally:
        gmsh.finalize()
    print("Joint refinement", summary)
    (out / "refinement.json").write_text(json.dumps(summary, indent=2))
    if extra:
        x = np.vstack([x, extra])
    return (
        x,
        np.vstack([t[~used], *blocks]),
        np.r_[r[~used], np.asarray(materials, dtype=r.dtype)],
        np.vstack([tri[~changed], *new_faces]),
        np.r_[np.flatnonzero(~changed), np.asarray(parents, int)],
    )


def compact(points, cells, tri, curves, original, old_faces, source):
    """Interpolate the displacement reference for new edge midpoints."""
    ref = points.copy()
    ref[: len(original)] = original
    added = np.unique(tri[tri >= len(original)])
    if len(added):
        incidence_table = incidence(len(points), tri)
        for v in added:
            parents = np.unique(source[star(incidence_table, v)])
            a, b = np.intersect1d(*old_faces[parents])
            np.testing.assert_allclose(points[v], (points[a] + points[b]) / 2, atol=1e-10, rtol=0)
            ref[v] = (original[a] + original[b]) / 2
    used = np.unique(cells)
    perm = np.full(len(points), -1)
    perm[used] = np.arange(len(used))
    assert (perm[tri] >= 0).all()
    curves = {key: perm[edges] for key, edges in curves.items()}
    assert all((edges >= 0).all() for edges in curves.values())
    return points[used], perm[cells], perm[tri], curves, ref[used]


def quality_failures(surface_scores, volume_scores):
    failures = {}
    for name, values in (("surface", surface_scores), ("volume", volume_scores)):
        values = np.asarray(values)
        if not values.size:
            raise ValueError(f"Missing {name} quality data")
        failures[name] = int(np.count_nonzero(~np.isfinite(values) | (values <= 0.2)))
    return failures


def require_quality(qs, qv):
    failed = quality_failures(qs, qv)
    if any(failed.values()):
        raise RuntimeError(
            f"Rejected mesh. Scaled Jacobian must exceed 0.2 everywhere. "
            f"Failing triangles {failed['surface']}, failing tetrahedra {failed['volume']}."
        )

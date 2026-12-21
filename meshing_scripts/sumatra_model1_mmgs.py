# %% [markdown]
# # Sumatra Model 1 — constrained MMGS trial on the top of the slab
# Run in the UW3 amr-dev kernel after sumatra_model1.py. This surface-only
# experiment reads the DMPlex checkpoint and leaves the volume mesh intact.

# %%
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
folder = root / "output/model_1"
out = folder / "mmgs"
out.mkdir(exist_ok=True)
petsc = Path(os.getenv("PETSC_DIR") or Path(sys.prefix) / "opt/petsc")
mmgs = next(
    p / "bin/mmgs_O3"
    for p in (petsc / os.getenv("PETSC_ARCH", ""), petsc, Path(sys.prefix) / "opt/petsc")
    if (p / "bin/mmgs_O3").is_file()
)

# %% Recover the original triangle vertices from the serial DMPlex cones.
# The checkpoint stores cells, vertices, faces and edges in contiguous blocks.
with h5py.File(folder / "conforming.h5") as h:

    def label(name, tag=1):
        return h[f"labels/{name}/{tag}/indices"][:].ravel().astype(int)

    sizes = h["topology/cones"][:].ravel()
    nc, nv, nf, ne = (int((sizes == n).sum()) for n in (4, 0, 3, 2))
    assert np.array_equal(h["topology/order"][:].ravel(), np.arange(len(sizes)))
    assert np.array_equal(sizes, np.repeat([4, 0, 3, 2], [nc, nv, nf, ne]))
    start = nc + nv
    topo = h["topology/cells"]
    edges = topo[4 * nc + 3 * nf :, 0].reshape(-1, 2).astype(int) - nc
    ids = label("SlabCrustTop")
    fe = topo[4 * nc : 4 * nc + 3 * nf, 0].reshape(-1, 3)[ids - start] - (start + nf)
    vertices = np.sort(edges[fe].reshape(-1, 6), axis=1)
    assert np.array_equal(vertices[:, ::2], vertices[:, 1::2])
    original, idx = np.unique(vertices[:, ::2], return_inverse=True)
    tri = idx.reshape(-1, 3)
    x = h["geometry/vertices"][:][original] * 6371.0
    refs = np.zeros(len(ids), int)
    contacts = {2: "Upper", 16: "Megathrust", 17: "SlabCrustMantleContact"}
    for tag, name in contacts.items():
        selected = np.isin(ids, label(name, tag))
        assert not refs[selected].any()
        refs[selected] = tag
    assert refs.all()
    assert np.array_equal(refs == 16, np.isin(ids, label("UpperPlateBottom")))
    assert np.array_equal(refs == 2, np.isin(ids, label("UpperPlate")))
    assert np.array_equal(np.sort(ids[refs == 16]), np.sort(label("Megathrust", 16)))
    curve_ids = {
        name: label(name) - (start + nf) for name in ("SundaTrench", "SlabEdge", "SlabTip")
    }
    local_ids = np.full(nv, -1)
    local_ids[original] = np.arange(len(x))
    curves = {name: local_ids[edges[np.intersect1d(e, fe)]] for name, e in curve_ids.items()}
    assert all(len(curves[k]) == len(e) for k, e in curve_ids.items())
    del edges, sizes


def surface(t):
    return pv.PolyData(x, np.c_[np.full(len(t), 3), t])


# Orient consistently before requesting edge flips.
tri = (
    surface(tri).compute_normals(split_vertices=False, consistent_normals=True).regular_faces.copy()
)
assert np.array_equal(np.sort(tri, axis=1), idx.reshape(-1, 3))


def edge_refs(t, r):
    result = {}
    for face, tag in zip(t, r):
        for a, b in zip(face, face[[1, 2, 0]]):
            result.setdefault((min(a, b), max(a, b)), []).append(int(tag))
    return {k: tuple(sorted(v)) for k, v in result.items()}


before = edge_refs(tri, refs)
assert max(map(len, before.values())) <= 2
protected = {e for e, v in before.items() if len(v) == 1 or v[0] != v[1]}
for curve in curves.values():
    protected.update(map(tuple, np.sort(curve, axis=1)))
print(len(x), len(tri), len(protected), {n: len(e) for n, e in curves.items()})


# %% Lock the full rim, named curves and all changes in contact labels.
def remesh(locked, name):
    with TemporaryDirectory() as work:
        src, dst = (Path(work) / name for name in ("source.mesh", "trial.mesh"))
        with src.open("w") as f:
            print("MeshVersionFormatted 2\nDimension 3\nVertices", len(x), sep="\n", file=f)
            np.savetxt(f, np.c_[x, np.zeros(len(x))], fmt="%.17g %.17g %.17g %d")
            print("Triangles", len(tri), sep="\n", file=f)
            np.savetxt(f, np.c_[tri + 1, refs], fmt="%d")
            print("RequiredTriangles", len(locked), sep="\n", file=f)
            np.savetxt(f, locked + 1, fmt="%d")
            print("Edges", len(protected), sep="\n", file=f)
            np.savetxt(f, np.c_[np.array(sorted(protected)) + 1, np.ones(len(protected))], fmt="%d")
            print("RequiredEdges", len(protected), sep="\n", file=f)
            np.savetxt(f, np.arange(1, len(protected) + 1), fmt="%d")
            print("End", file=f)
        run = subprocess.run(
            [mmgs, "-in", src, "-out", dst, "-optim", "-noinsert", "-nomove", "-v", "5"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (out / f"{name}.log").write_text(run.stdout)
        run.check_returncode()
        tokens = dst.read_text().split()
        i = tokens.index("Vertices")
        n = int(tokens[i + 1])
        coords = np.array(tokens[i + 2 : i + 2 + 4 * n], float).reshape(-1, 4)[:, :3]
        err, perm = cKDTree(x).query(coords)
        print("Vertex error (km)", err.max(), n)
        assert n == len(x) == len(np.unique(perm)) and err.max() < 1e-8
        i = tokens.index("Triangles")
        nt = int(tokens[i + 1])
        rows = np.array(tokens[i + 2 : i + 2 + 4 * nt], int).reshape(-1, 4)
        return perm[rows[:, :3] - 1], rows[:, 3]


def face_keys(t, r):
    return {(*sorted(face), int(tag)) for face, tag in zip(t, r)}


# The strict control freezes even the slab–mantle triangulation.
control, control_tags = remesh(np.arange(len(tri)), "strict")
assert face_keys(control, control_tags) == face_keys(tri, refs)
locked = np.flatnonzero(refs != 17)
trial, tags = remesh(locked, "mmgs")
assert face_keys(tri[locked], refs[locked]) == face_keys(trial[tags != 17], tags[tags != 17])
assert np.array_equal(np.sort(tags), np.sort(refs))
after = edge_refs(trial, tags)
assert all(after.get(e) == before[e] for e in protected)
print("Deleted edges", len(before.keys() - after.keys()))


# %% Accept only isolated two-triangle replacements from MMGS.
# The shortest segment between the two diagonals bounds the displacement
# over the entire patch. Split both patches into four triangles at its ends
# and pair corresponding points by barycentric coordinates.
def quality(t):
    return np.asarray(surface(t).cell_quality("scaled_jacobian")["scaled_jacobian"])


def flip_candidates():
    lookup = {tuple(sorted(face)): int(tag) for face, tag in zip(trial, tags)}
    pairs = {}
    for i, (a, b, c) in enumerate(tri):
        for v, w, u in ((a, b, c), (b, c, a), (c, a, b)):
            if (min(v, w), max(v, w)) not in after:
                pairs.setdefault((min(v, w), max(v, w)), []).append((i, v, w, u))
    patches = []
    for e, pair in pairs.items():
        (i, a, b, c), (j, v, w, d) = pair
        assert (a, b) == (w, v) and refs[i] == refs[j]
        if all(lookup.get(tuple(sorted(face))) == refs[i] for face in [(c, d, b), (d, c, a)]):
            patches.append((i, j, a, b, c, d))
    return np.array(patches).T


i, j, a, b, c, d = flip_candidates()
replace = np.stack((np.c_[c, d, b], np.c_[d, c, a]), axis=1)
old = np.c_[i, j]
A, B, C, D = x[a], x[b], x[c], x[d]
M = np.stack([B - A, C - D], axis=2)
mt = M.swapaxes(1, 2)
params = np.linalg.solve(mt @ M, mt @ (C - A)[:, :, None])
offset = np.linalg.norm((M @ params)[:, :, 0] - (C - A), axis=1)
convex = ((params > 0) & (params < 1)).all(axis=(1, 2))
q0 = quality(tri)
q1 = quality(replace.reshape(-1, 3)).reshape(-1, 2)
better = (q1.min(1) > q0[old].min(1) + 1e-10) & (q1.sum(1) >= q0[old].sum(1))
print("Candidates", len(i), np.percentile(offset, [0, 25, 50, 75, 95, 100]), better.sum())


def filtered(limit_km):
    keep = convex & better & (offset <= limit_km)
    changed = old[keep].ravel()
    assert len(np.unique(changed)) == len(changed)
    result = tri.copy()
    result[changed] = replace[keep].reshape(-1, 3)
    result_edges = edge_refs(result, refs)
    assert len(result_edges) == len(before)
    assert all(result_edges.get(e) == before[e] for e in protected)
    assert all(len(v) == 2 and v[0] == v[1] for e, v in result_edges.items() if e not in protected)
    print("Flips", keep.sum(), "largest change bound (m)", offset[keep].max(initial=0) * 1000)
    return result, keep


clean, keep = filtered(0.05)
changed = old[keep].ravel()
assert (refs[changed] == 17).all()
assert np.array_equal(clean[locked], tri[locked])
assert len(face_keys(clean, refs)) == len(tri)
assert np.array_equal(np.unique(clean), np.arange(len(x)))
assert quality(clean).min() >= q0.min()


# %% Keep overlapping labels on a single copy of each shared face.
def labelled(t):
    obj = surface(t)
    obj.point_data["ModelVertex"] = original
    obj.cell_data["Contact"] = refs
    obj.cell_data["SlabCrustTop"] = np.ones(len(t), np.uint8)
    for code, name in contacts.items():
        obj.cell_data[name] = (refs == code).astype(np.uint8)
    obj.cell_data["UpperPlateBottom"] = obj.cell_data["Megathrust"].copy()
    obj.cell_data["UpperPlate"] = obj.cell_data["Upper"].copy()
    obj.cell_data["Scaled Jacobian"] = quality(t)
    obj.cell_data["Patch bound (m)"] = np.zeros(len(t))
    return obj


source, candidate = labelled(tri), labelled(clean)
candidate.cell_data["Patch bound (m)"][changed] = np.repeat(offset[keep] * 1000, 2)
source.save(out / "original.vtp")
candidate.save(out / "candidate.vtp")
lines = pv.PolyData()
lines.points = x
segments = np.array(sorted(protected))
lines.lines = np.c_[np.full(len(segments), 2), segments]
lines.point_data["ModelVertex"] = original
for name, curve in curves.items():
    keys = set(map(tuple, np.sort(curve, axis=1)))
    lines.cell_data[name] = np.array([tuple(e) in keys for e in segments], np.uint8)
lines.save(out / "protected.vtp")
# Check the saved coordinates and every contact and polyline array.
for name, obj in [("original", source), ("candidate", candidate), ("protected", lines)]:
    saved = pv.read(out / f"{name}.vtp")
    np.testing.assert_array_equal(saved.points, x)
    np.testing.assert_array_equal(saved.faces, obj.faces)
    np.testing.assert_array_equal(saved.lines, obj.lines)
    for field in obj.cell_data:
        np.testing.assert_array_equal(saved.cell_data[field], obj.cell_data[field])
trench = lines.extract_cells(lines["SundaTrench"] == 1)


def summary(t):
    q = quality(t)
    return dict(
        triangles=len(q),
        minimum=float(q.min()),
        median=float(np.median(q)),
        p01=float(np.percentile(q, 1)),
        below_02=int((q < 0.2).sum()),
        below_05=int((q < 0.5).sum()),
    )


report = dict(
    original=summary(tri),
    strict=summary(control),
    raw=summary(trial),
    filtered=summary(clean),
    vertices=len(x),
    protected_edges=len(protected),
    curves={k: len(v) for k, v in curves.items()},
    contacts={name: int((refs == tag).sum()) for tag, name in contacts.items()},
    accepted_swaps=int(keep.sum()),
    max_bound_m=float(offset[keep].max() * 1000),
)
print(report)
(out / "quality.json").write_text(json.dumps(report, indent=2))


# %% Compare the same triangles in a linked PyVista view.
def show(plot, name):
    plot.link_views()
    plot.screenshot(out / f"{name}.png")
    html = out / f"{name}.html"
    plot.trame.export_html(html)
    if plot.notebook:
        from IPython.display import display
        from html import escape

        display(
            {
                "text/html": f'<iframe style="width:100%;aspect-ratio:1.8;border:0" srcdoc="{escape(html.read_text())}"></iframe>'
            },
            raw=True,
        )
    elif not plot.off_screen:
        plot.show()
    plot.close()


def compare(detail=False):
    plot = pv.Plotter(shape=(1, 2), window_size=(1600, 860), border=False)
    gain = q1.min(1) - q0[old].min(1)
    focus = old[keep][np.argmax(gain[keep]), 0]
    centre = x[tri[focus]].mean(0) if detail else x.mean(0)
    view = centre / np.linalg.norm(centre)
    if detail:
        a, b, c = x[tri[focus]]
        normal = np.cross(b - a, c - a)
        view = np.sign(normal @ view) * normal / np.linalg.norm(normal)
        scale = 2.7 * np.ptp(x[tri[focus]], axis=0).max()
    else:
        up = np.cross(view, np.cross([0, 0, 1], view))
        centre = centre + 630 * up
        scale = 2800
    for col, (obj, title) in enumerate([(source, "Original"), (candidate, "Filtered MMGS")]):
        plot.subplot(0, col)
        plot.set_background("#f6f8fa")
        if detail:
            sub = obj.extract_cells(
                np.linalg.norm(obj.cell_centers().points - centre, axis=1) < 0.75 * scale
            )
        else:
            sub = obj
        plot.add_mesh(
            sub,
            scalars="Scaled Jacobian",
            clim=(0, 1),
            cmap="RdYlBu",
            show_edges=detail,
            edge_color="#182633",
            lighting=False,
            show_scalar_bar=False,
        )
        if col == 0:
            plot.add_scalar_bar(
                "Triangle scaled Jacobian",
                color="#172c43",
                n_labels=4,
                fmt="%.2f",
                position_x=0.18,
                width=0.64,
                height=0.115,
                position_y=0.02,
            )
        if not detail:
            plot.add_mesh(trench, color="#151f30", line_width=3)
            if col:
                plot.add_mesh(
                    obj.extract_cells(changed),
                    color="#cf1076",
                    lighting=False,
                    show_edges=True,
                    edge_color="#cf1076",
                    line_width=2,
                )
        plot.add_text(title, position="upper_left", font_size=15, color="#172c43")
        if col and not detail:
            plot.add_text(
                f"{keep.sum()} swaps in magenta",
                position="lower_left",
                font_size=14,
                color="#ad125d",
            )
        plot.camera_position = [centre + view * 7000, centre, (0, 0, 1)]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = scale
        plot.reset_camera_clipping_range()
    show(plot, "detail" if detail else "surface")


compare()
compare(detail=True)

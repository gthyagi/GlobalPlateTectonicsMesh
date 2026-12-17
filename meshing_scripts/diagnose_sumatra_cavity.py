# %% Inspect the saved Sumatra background in a serial UW3 kernel (Python 3.12+).
from pathlib import Path
import inspect
import sys

import numpy as np
import pyvista as pv
from underworld3.utilities import place_surface as ps
from petsc4py import PETSc

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
source = root / "output/sumatra_slab2_mesh"
out = root / "output/sumatra_cavity"
out.mkdir(parents=True, exist_ok=True)
R = 6371.0

# %% Undo VTK's tetrahedron ordering and check that IDs survive the round trip.
grid = pv.read(source / "refined.vtu")
slab = pv.read(source / "slab.vtk")
xyz = grid.points.copy()
tet = grid.cells_dict[pv.CellType.TETRA].astype(PETSc.IntType)
tet[:, [0, 1]] = tet[:, [1, 0]]
dm = PETSc.DMPlex().createFromCellList(3, tet, xyz, interpolate=True, comm=PETSc.COMM_SELF)
cells = ps._tet_vertices(dm)
assert np.array_equal(ps._coords(dm)[:len(xyz)], xyz)
assert np.array_equal(np.sort(cells), np.sort(tet))
del grid, tet
shared = ps._shared_point_flags(dm).astype(bool)
wall = ps._true_wall_vertex_mask(dm, len(xyz))
h, _ = ps._vertex_h_3d(dm, cells, len(xyz))


# %% Test the smaller-sector strategy in Fig. 5 of doi:10.1080/19942060.2016.1174888.
# Kept tetrahedra around an edge form separate groups joined through faces.
# For six incident shell faces, extend the rule by retaining the largest group.
def smaller_sectors(edges, drop, grow):
    grow.fill(False)
    v0, _ = dm.getDepthStratum(0)
    c0, c1 = dm.getHeightStratum(0)
    for a, b in edges:
        star = dm.getTransitiveClosure(v0 + a, useCone=False)[0]
        incident = star[(star >= c0) & (star < c1)] - c0
        ring = incident[(cells[incident] == b).any(axis=1)]
        remaining = set(ring[~drop[ring]])
        groups = []
        while remaining:
            group = [remaining.pop()]
            for cell in group:
                opposite = set(cells[cell]) - {a, b}
                neighbours = {i for i in remaining if opposite.intersection(cells[i])}
                group.extend(sorted(neighbours))
                remaining -= neighbours
            groups.append(group)
        assert len(groups) >= 2
        largest = max(groups, key=len)
        for group in groups:
            if group is not largest:
                grow[group] = True


# %% Observe UW3's decisions without changing the mesher or its iteration limit.
def diagnose(clearance, initial=None):
    close = ps._closed_shell_3d
    lines, start = inspect.getsourcelines(close)
    # Both growth paths reach the held-cell check. Success exits just before it.
    growth = start + next(i for i, s in enumerate(lines) if "if (grow & held)" in s)
    finish = start + next(i for i, s in enumerate(lines) if "if not grow.any()" in s)
    history, defects, patches = [], [], {}
    state = {}
    mon = sys.monitoring
    tool = next(i for i in range(5, -1, -1) if mon.get_tool(i) is None)

    def returned(code, offset, value):
        if code is ps._pinched_shell_vertices.__code__:
            state["pins"] = value
        else:
            state["enclosed"] = int(value.sum())

    def observe(code, line):
        if line not in (growth, finish):
            return mon.DISABLE
        local = sys._getframe(1).f_locals
        grow, drop = local["grow"], local["drop"]
        if line == finish and grow.any():
            return
        state.update(drop=drop, victim=local["victim"])
        step = len(history) + 1
        edges = local["bad"]
        if step == 1:
            state["initial"] = (drop.copy(), local["victim"])
        if initial is not None and edges:
            # Only the experimental replay changes the proposed growth mask.
            smaller_sectors(edges, drop, grow)
        pins = state.pop("pins", [])
        added = np.count_nonzero(grow & ~drop)
        history.append((step, drop.sum(), added, len(edges), len(pins), state.pop("enclosed", 0)))
        print(clearance, *history[-1], flush=True)
        for a, b in edges:
            defects.append((step, a, b, local["edge_count"][a, b]))
        for a in pins:
            defects.append((step, a, a, 0))
        if step >= 20 and (pins or edges):
            ids = pins or np.unique(edges)
            faces = local["triples"]
            patches[step] = faces[np.isin(faces, ids).any(axis=1)]

    mon.use_tool_id(tool, "Sumatra shell trace")
    try:
        mon.register_callback(tool, mon.events.LINE, observe)
        mon.register_callback(tool, mon.events.PY_RETURN, returned)
        mon.set_local_events(tool, close.__code__, mon.events.LINE)
        for helper in (ps._pinched_shell_vertices, ps._enclosed_kept_cells):
            mon.set_local_events(tool, helper.__code__, mon.events.PY_RETURN)
        for attempt in range(5):
            try:
                if attempt == 0 and initial is not None:
                    close(dm, xyz, cells, initial[0].copy(), initial[1], set(), shared, "sheet")
                elif attempt == 0:
                    ps._carve_cavity_3d(dm, xyz, cells, slab.points, slab.regular_faces,
                                        clearance, set(), h, wall, shared)
                else:
                    # UW3 updates drop in place. Resume only the shell check in memory.
                    close(dm, xyz, cells, state["drop"], state["victim"], set(), shared, "sheet")
                break
            except RuntimeError as exc:
                if "20 growth rounds" not in str(exc) or attempt == 4:
                    raise
    finally:
        mon.set_local_events(tool, close.__code__, 0)
        for helper in (ps._pinched_shell_vertices, ps._enclosed_kept_cells):
            mon.set_local_events(tool, helper.__code__, 0)
        for event in (mon.events.LINE, mon.events.PY_RETURN):
            mon.register_callback(tool, event, None)
        mon.free_tool_id(tool)

    tag = f"{clearance:.2f}"
    if initial is not None:
        tag += "_smaller"
    np.savetxt(out / f"rounds_{tag}.csv", history, fmt="%d", delimiter=",",
               header="round,cavity_tets,added_tets,bad_edges,pinches,enclosed_tets", comments="")
    records = np.array(defects, dtype=int).reshape(-1, 4)
    positions = xyz[records[:, 1:3]].mean(axis=1)
    radius = np.linalg.norm(positions, axis=1)
    lon = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))
    lat = np.degrees(np.arcsin(positions[:, 2] / radius))
    np.savetxt(out / f"contacts_{tag}.csv", np.c_[records, lon, lat, R * (1 - radius)],
               fmt=["%d"] * 4 + ["%.6f"] * 3, delimiter=",", comments="",
               header="round,vertex_a,vertex_b,edge_faces,lon_deg,lat_deg,depth_km")
    return (records, positions, patches), state["initial"]


# %% Run both clearances independently. No tetrahedra are remeshed or saved.
runs = {}
for c in (0.30, 0.45):
    runs[c], initial = diagnose(c)
    print("Smaller sectors")
    diagnose(c, initial)
    del initial


# %% Save rotatable scenes and matching static previews.
ink = "#19354c"
red = "#df382d"
blue = "#1779a0"


def export(plot, name):
    plot.screenshot(out / f"{name}.png")
    plot.trame.export_html(out / f"{name}.html")
    if plot.notebook:
        plot.show(jupyter_backend="html")
    plot.close()


def orient(plot, centre, direction, scale):
    plot.set_background("#f5f8fa")
    plot.camera_position = [centre + direction * scale * 5, centre, (0, 0, 1)]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = scale
    plot.reset_camera_clipping_range()


# %% Compare early and late contacts on the original slab. North is up.
plot = pv.Plotter(off_screen=True, window_size=(1300, 1050))
plot.add_mesh(slab, color="#aec6d6", opacity=0.55, lighting=False)
records, positions, patches = runs[0.30]
early = records[:, 0] < 20
plot.add_points(positions[early], color=blue, point_size=5, render_points_as_spheres=True)
plot.add_text("Sumatra Slab2   /   Cavity contacts", position=(32, 972), font_size=21, color=ink)
plot.add_text("0.30    /    Rounds 1-19", position=(730, 884), font_size=16, color=blue)
direction = slab.points.mean(axis=0)
direction /= np.linalg.norm(direction)
orient(plot, np.array(slab.center), direction, 0.39)
for c, color, y in [(0.30, red, 823), (0.45, "#7126af", 762)]:
    events, points, _ = runs[c]
    late = points[events[:, 0] >= 20]
    if len(late):
        plot.add_points(late, color=color, point_size=22, render_points_as_spheres=True)
        last = events[:, 0].max()
        label = "Round 20" if last == 20 else f"Rounds 20-{last}"
        plot.add_text(f"{c:.2f}    /    {label}", position=(730, y), font_size=16, color=color)
        centre = late.mean(axis=0)
        lon = np.degrees(np.arctan2(centre[1], centre[0]))
        lat = np.degrees(np.arcsin(centre[2] / np.linalg.norm(centre)))
        east = np.cross([0, 0, 1], direction)
        plot.add_point_labels(np.array([centre + 0.042 * east]), [f"{lon:.1f} E   {lat:.1f} N"], text_color=color,
                              font_size=29, margin=16, shape=None, show_points=False,
                              always_visible=True)
export(plot, "overview")

# %% Show just the shell triangles at each round-20 contact.
# A pinch joins separate fans at a point. A bad edge joins four faces along a line.
def detail(clearance, index):
    events, positions, patches = runs[clearance]
    event = np.flatnonzero(events[:, 0] == 20)[index]
    _, a, b, count = events[event]
    centre = positions[event]
    faces = patches[20]
    faces = faces[(faces == a).any(axis=1) & (faces == b).any(axis=1)]
    ids, local = np.unique(faces.ravel(), return_inverse=True)
    points = (xyz[ids] - centre) * R
    skin = pv.PolyData.from_regular_faces(points, local.reshape(-1, 3))
    scale = np.linalg.norm(points, axis=1).max()
    view = centre / np.linalg.norm(centre)
    plot = pv.Plotter(off_screen=True, window_size=(1100, 840))
    # Classify fans after removing the common point from the connectivity test.
    colors = ["#408daf", "#de9e38", "#658656", "#9065ac"]
    remaining = set(range(len(faces)))
    group = 0
    while remaining:
        fan = [remaining.pop()]
        for face in fan:
            outer = set(faces[face]) - {a, b}
            adjacent = {i for i in remaining if outer.intersection(faces[i])}
            fan.extend(adjacent)
            remaining -= adjacent
        plot.add_mesh(skin.extract_cells(fan), color=colors[group % len(colors)],
                      opacity=0.65, show_edges=True, edge_color=ink, line_width=2, lighting=False)
        group += 1
    if a == b:
        title = "Pinched vertex"
        plot.add_mesh(pv.Sphere(radius=0.044 * scale), color=red)
    else:
        title = f"{count} faces sharing one edge"
        line = (xyz[[a, b]] - centre) * R
        plot.add_mesh(pv.Line(*line).tube(radius=0.023 * scale), color=red)
        axis = line[1] / np.linalg.norm(line[1])
        view -= axis * (view @ axis)
        view /= np.linalg.norm(view)
    lon = np.degrees(np.arctan2(centre[1], centre[0]))
    lat = np.degrees(np.arcsin(centre[2] / np.linalg.norm(centre)))
    depth = R * (1 - np.linalg.norm(centre))
    plot.add_text(f"{title}   /   Round 20   /   Clearance {clearance:.2f}",
                  color=ink, font_size=18)
    plot.add_text(f"{lon:.3f} E     {lat:.3f} N     {depth:.1f} km deep",
                  position="lower_left", color=ink, font_size=15)
    orient(plot, np.zeros(3), view, 1.18 * scale)
    export(plot, f"contact_{clearance:.2f}_{index + 1}")


for clearance, (events, _, _) in runs.items():
    for index in range(np.count_nonzero(events[:, 0] == 20)):
        detail(clearance, index)

# %% Sumatra Model 1 | independent horizon reconstruction, in kilometres
# From the repository root: ./output/gmsh5/uw3-gmsh5 meshing_scripts/sumatra_model1_horizons.py
import json
from pathlib import Path
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter, gaussian_filter1d

if __package__:
    from . import sumatra_sampling as sampling
else:
    import sumatra_sampling as sampling

out = Path("output/model1_horizons")
R = 6371.0
km = np.pi * R / 180 / np.sqrt(2)


def uv(ll):
    return (ll[..., 1] - ll[..., 0]), (ll[..., 1] + ll[..., 0]) * km


def lonlat(u, v):
    return np.stack([(v / km - u) / 2, (v / km + u) / 2], axis=-1)


def xyz(ll, z):
    lon, lat = np.radians(ll).transpose(2, 0, 1)
    return (R - z[..., None]) * np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def ramp(x):
    t = np.clip(x, 0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


def extend(a, sigma):
    # Continue the end slope for filtering instead of flattening the deep tip.
    pad = int(4 * sigma[1] + 1)
    sizes = [(0, 0)] * a.ndim
    sizes[1] = (pad, pad)
    b = np.pad(a, sizes, mode="reflect", reflect_type="odd")
    return gaussian_filter(b, sigma)[:, pad:-pad]


# %% Traverse the original 0.05 degree grid on southwest to northeast diagonals.
def profiles():
    archive = sampling.archive

    def load(name):
        path = archive.parents[2] / "slab2_data_mod/sum/sum_lld_files"
        return np.loadtxt(path / f"sum_{name}_lld.txt", delimiter=",")

    raw = load("top_layer")
    top = load("5up_top_layer")
    base = load("5up_bot_layer_var")
    assert raw.shape == base.shape == top.shape
    wall = set(map(tuple, sampling.perimeter().reshape(-1, 2)))
    trace = np.array(
        [p for p in np.loadtxt(archive / "oc_plate_bd.txt", delimiter=",") if tuple(p) not in wall]
    )
    a, b = uv(trace)
    u = np.arange(-2846, -1338) / 20
    # Extend beyond the sides only to support filtering before clipping.
    trench = np.interp(u, a, b) + km * np.maximum(a.min() - u, 0) + km * np.maximum(u - a.max(), 0)
    trench = gaussian_filter1d(trench, 4)
    r, v = uv(raw)
    groups = np.rint(r * 20).astype(int)
    order = np.lexsort((v, groups))
    rows = {groups[j[0]]: j for j in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1)}
    cols = []
    rim = []
    for strike, start in zip(u, trench):
        j = rows[int(np.clip(round(strike * 20), -2650, -1350))]
        # Follow only the connected Sunda limb. Across the eastern wall,
        # the archive also contains the return limb towards Banda.
        j = np.split(j, np.flatnonzero(np.diff(v[j]) > 12) + 1)[0]
        if strike < -127 and raw[j, 2].max() > 350:
            j = j[: raw[j, 2].argmax() + 1]
        cols.append(j)
        rim.append(v[j[-1]] - start)
    span = gaussian_filter1d(np.maximum(rim, 90), 5)
    # One common trench column for all three incoming horizons.
    sea = np.arange(-3300.0, 0.0, 6.0)
    fraction = np.linspace(0, 1, 181)
    x = span[:, None] * fraction
    field = np.empty((*x.shape, 6))
    for i, j in enumerate(cols):
        # Resample the paired top and bottom together, retaining their lateral offsets.
        vec = np.c_[top[j, 2], base[j] - top[j], top[j, :2] - raw[j, :2]]
        pos = trench[i] + x[i] + ramp((fraction - 0.70) / 0.30) * (rim[i] - span[i])
        field[i] = np.array([np.interp(pos, v[j], w) for w in vec.T]).T

    beyond = np.arange(4, 4200, 7)
    distance = np.c_[np.broadcast_to(sea, (len(u), len(sea))), x, span[:, None] + beyond]
    ll = lonlat(u[:, None], trench[:, None] + distance)
    # Keep the lateral correction of the archived 5 km uplift. Fade the
    # coordinate shift beyond the rim so the upper plate shares the same grid.
    offset = extend(field[..., 4:], (5, 4, 0)) * ramp(x / 90)[..., None]
    ll[:, len(sea) : len(sea) + len(fraction)] += offset
    ll[:, -len(beyond) :] += offset[:, -1:] * (1 - ramp(beyond / 150))[None, :, None]
    return ll, distance, field[..., :4], trace


# %% Independent plate fields. No mesh files are used.
def observations():
    if __package__:
        from . import sumatra_model1_crust as crust
    else:
        import sumatra_model1_crust as crust
    ll, d, f, trace = profiles()
    c = sampling.perimeter()[:, 0]
    loc = ll.reshape(-1, 2).clip(c.min(0) - 0.4, c.max(0) + 0.4)
    terrain = sampling.Terrain()
    relief = -terrain.heights(loc, np.full(len(loc), 8.0)) / 1000
    del terrain
    j = int(np.argmax(d[0] >= 0))
    inc = loc.reshape(ll.shape)[:, : j + 1].reshape(-1, 2)
    age = sampling.ocean_age(inc)
    lab = crust.hwr.thickness(age)
    continent = crust.hwr.plates.continental(inc)
    lab[continent] = 90.0
    lon, lat, sed, rock = crust.crust1()
    region = (
        (lon > c[:, 0].min() - 3)
        & (lon < c[:, 0].max() + 3)
        & (lat > c[:, 1].min() - 3)
        & (lat < c[:, 1].max() + 3)
    )
    sites = np.c_[lon[region], lat[region]]
    a, b = uv(trace)
    u, v = uv(sites)
    incoming = v < np.interp(u, a, b)

    def thickness(mask, q):
        sphere = sampling.Sphere(sites[mask])
        return sphere.linear((sed + rock)[region][mask], q)

    ocean = thickness(incoming, inc).reshape(len(ll), -1)
    upper = thickness(~incoming, loc.reshape(ll.shape)[:, j:].reshape(-1, 2)).reshape(len(ll), -1)
    return dict(
        ll=ll,
        d=d,
        f=f,
        relief=relief.reshape(d.shape),
        ocean=ocean,
        upper=upper,
        lab=lab.reshape(ocean.shape),
        continental=continent.reshape(ocean.shape),
        trace=trace,
    )


# %% Blend the intact horizons before assigning any geological labels.
def cap(height, target, w):
    """C1 minimum, exact contact until the start of the release band."""
    t = np.clip((height - target + w) / (2 * w), 0, 1)
    return np.where(height >= target + w, target, height - w * t * t)


def reconstruct(ll, d, f, relief, ocean, upper, lab, continental, trace):
    j = ocean.shape[1] - 1
    end = j + f.shape[1]
    x = d[:, j:end]
    # Restore near-uniform spacing through the offshore sampling change.
    # Smooth in km, not in column indices, across the change in sampling.
    uniform = np.arange(-3300, 5106, 3.0)
    reg = np.array([np.interp(uniform, row, z) for row, z in zip(d, relief)])
    reg = gaussian_filter(reg, (2, 3.5))
    terrain = np.array([np.interp(row, uniform, z) for row, z in zip(d, reg)])
    bed = terrain[:, j:end]
    # Reconstruct smooth thickness from same-plate CRUST1 profiles.
    crust = gaussian_filter(ocean, (6, 4))
    thick = gaussian_filter(lab, (7, 5))
    # Continue incoming thickness smoothly through the trench.
    for field in (thick, crust):
        field[:, -12:] = field[:, -12:] * (1 - ramp(1 + d[:, j - 11 : j + 1] / 65)) + field[
            :, j, None
        ] * ramp(1 + d[:, j - 11 : j + 1] / 65)
    # Filter the measured dip in three dimensions, including the lateral component.
    dz = extend(f[..., 0], (5, 4))
    vec = extend(f[..., 1:], (12, 9, 0))
    w = ramp(x / 90)
    slab = bed + w * np.logaddexp(0.0, dz - bed)
    top = np.c_[terrain[:, :j], slab]
    p = xyz(ll[:, :end], top)
    radial = p / (R - top[..., None])
    b = xyz(ll[:, j:end] + vec[..., :2], slab + vec[..., 2])
    offset = b - p[:, j:]
    mag = np.linalg.norm(offset, axis=-1)
    w = ramp(x / 175)
    labvec = offset * w[..., None] - (1 - w[..., None]) * thick[:, j, None, None] * radial[:, j:]
    mohovec = crust[:, j, None, None] * (
        (offset / mag[..., None]) * w[..., None] - (1 - w[..., None]) * radial[:, j:]
    )
    moho = p + np.concatenate([-crust[:, :j, None] * radial[:, :j], mohovec], axis=1)
    base = p + np.concatenate([-thick[:, :j, None] * radial[:, :j], labvec], axis=1)
    # The upper plate is bounded by the same slab top in the forearc.
    # Beyond a shallow termination continue the taper to the regional LAB.
    space = slab - bed
    tail = d[:, end:] - d[:, end - 1, None]
    slope = (space[:, -1, None] - space[:, -6, None]) / (x[:, -1, None] - x[:, -6, None])
    continuation = (
        space[:, -1, None] + slope * tail * (1 - ramp(tail / 125)) + 100 * ramp(tail / 220)
    )
    room = np.c_[space, continuation]
    plate = gaussian_filter(upper, (6, 4))
    h = cap(room, plate, np.minimum(plate * 0.4, 8))
    lith = cap(room, 90.0, 18.0)
    assert np.all((h >= 0) & (lith >= h - 1e-9))
    u = ll[:, j:]
    surfaces = dict(
        PlateTop=p,
        PlateMoho=moho,
        PlateBase=base,
        UpperTop=xyz(u, terrain[:, j:]),
        UpperMoho=xyz(u, terrain[:, j:] + h),
        UpperBase=xyz(u, terrain[:, j:] + lith),
    )
    return surfaces, j, h == room, lith == room


def walls(ll):
    c = sampling.perimeter()[:, 0]
    frame = np.array([c[1] - c[0], c[3] - c[0]])
    pos = (ll - c[0]) @ np.linalg.inv(frame)
    return np.concatenate([pos, 1 - pos], axis=-1)


def inside(p):
    ll = sampling.geographic(p.reshape(-1, 3))
    return (walls(ll).min(1) >= 0).reshape(p.shape[:-1])


def normal(p):
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


# %% Triangulate each open horizon only after fitting it as a whole.
def surface(p, fields):
    m, n = p.shape[:2]
    keep = inside(p)
    i, j = np.nonzero(keep[:-1, :-1] | keep[1:, :-1] | keep[:-1, 1:] | keep[1:, 1:])
    a = i * n + j
    b, c, e = a + 1, a + 1 + n, a + n
    v = p.reshape(-1, 3)
    short = np.linalg.norm(v[a] - v[c], axis=1) < np.linalg.norm(v[b] - v[e], axis=1)
    quad = np.c_[a, b, c, e]
    quad[~short] = quad[~short][:, [1, 2, 3, 0]]
    tri = quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    ids, idx = np.unique(tri, return_inverse=True)
    obj = pv.PolyData.from_regular_faces(v[ids], idx.reshape(-1, 3))
    obj["Depth_km"] = R - np.linalg.norm(obj.points, axis=1)
    for name, w in fields.items():
        obj.point_data[name] = w.ravel()[ids].astype(float)
    dist = walls(sampling.geographic(obj.points))
    for k in range(4):
        obj.point_data[f"side{k}"] = dist[:, k]
    for k in range(4):
        obj = obj.clip_scalar(scalars=f"side{k}", invert=False, value=0.0)
        del obj.point_data[f"side{k}"]
    return obj.triangulate()


def panels(s, a, j, h, l):
    d = a["d"]
    n = s["PlateTop"].shape[1]
    k = n - j
    for name, p in s.items():
        if name.startswith("Plate"):
            fields = dict(
                TrenchOffset_km=d[:, :n],
                Continental=np.pad(a["continental"], ((0, 0), (0, k - 1)), mode="edge"),
            )
            if name == "PlateTop":
                for label, mask in (("UpperCrustContact", h), ("UpperMantleContact", l)):
                    fields[label] = np.pad(mask[:, :k], ((0, 0), (j, 0)), mode="edge")
        else:
            fields = dict(TrenchOffset_km=d[:, j:])
            if name != "UpperTop":
                fields["Contact"] = (h if name == "UpperMoho" else l) & (np.arange(p.shape[1]) < k)
        yield name, surface(p, fields)


def stats(z):
    if not len(z):
        return dict(count=0)
    return dict(
        count=len(z),
        median=float(np.median(z)),
        p95=float(np.percentile(z, 95)),
        maximum=float(z.max()),
        over_15=int((z > 15).sum()),
    )


def angles(obj):
    f = obj.regular_faces
    v = obj.points
    a, b, c = v[f].transpose(1, 0, 2)
    norm = normal(np.cross(b - a, c - a))
    rev = int(((norm * a).sum(1) <= 0).sum())
    edge = np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=-1), axis=2).reshape(-1, 2)
    key = edge[:, 0] * len(v) + edge[:, 1]
    order = key.argsort()
    pos = np.flatnonzero(np.diff(key[order]) == 0)
    left, right = order[pos] // 3, order[pos + 1] // 3
    ang = np.degrees(np.arccos(np.clip((norm[left] * norm[right]).sum(1), -1, 1)))
    assert np.isfinite(ang).all()
    peak = np.zeros(len(f))
    for ids in (left, right):
        np.maximum.at(peak, ids, ang)
    obj.cell_data["MaxTurn_deg"] = peak
    if rev or np.any(key[order[2:]] == key[order[:-2]]):
        raise ValueError("Reversed or non-manifold faces")
    result = dict(all_edges=stats(ang), reversed=rev)
    for field in obj.point_data.keys():
        if field == "Depth_km":
            continue
        val = obj[field][f].mean(1)
        mask = val > (0 if field == "TrenchOffset_km" else 0.5)
        if field == "Continental":
            mask &= obj["TrenchOffset_km"][f].mean(1) < 0
        sel = mask[left] != mask[right]
        if field == "Continental":
            sel &= (obj["TrenchOffset_km"][f[left]].mean(1) < 0) & (
                obj["TrenchOffset_km"][f[right]].mean(1) < 0
            )
        if sel.any():
            result[field] = stats(ang[sel])
    return result


# %% Compare with the original 3D observations and inspect shared traces.
def fit(obj, name):
    file = (
        sampling.archive.parents[2] / "slab2_data_mod/sum/sum_lld_files" / f"sum_5up_{name}_lld.txt"
    )
    raw = np.loadtxt(file, delimiter=",")
    pos = xyz(raw[None, :, :2], raw[None, :, 2])[0]
    mask = inside(pos)
    p = pos[mask]
    _, nearest = obj.find_closest_cell(p, return_closest_point=True)
    dist = np.linalg.norm(nearest - p, axis=1)

    def summary(q):
        return dict(samples=len(q), p50_p95_max_km=np.percentile(q, [50, 95, 100]).tolist())

    return dict(
        all_samples=summary(dist),
        deep=summary(dist[raw[mask, 2] > 150]),
        worst=raw[mask][dist.argmax()].tolist(),
    )


def line(points, name):
    part = pv.lines_from_points(points)
    sides = walls(sampling.geographic(points))
    for k in range(4):
        part[f"side{k}"] = sides[:, k]
    for k in range(4):
        part = part.clip_scalar(scalars=f"side{k}", invert=False, value=0.0)
        del part.point_data[f"side{k}"]
    part = part.extract_surface(algorithm="dataset_surface")
    part.save(out / f"{name}.vtp")
    return part


def check(s, a, j, h, l):
    p = s["PlateTop"]
    plate = p[:, j:]
    k = plate.shape[1]
    report = {}
    for name, mask in (("UpperMoho", h), ("UpperBase", l)):
        contact = mask[:, :k] & inside(plate)
        gap = np.linalg.norm((s[name][:, :k] - plate)[contact], axis=1)
        assert len(gap) and gap.max() < 1e-8
        report[name + "_contact_max_gap_km"] = float(gap.max())
    np.testing.assert_array_equal(s["UpperTop"][:, 0], p[:, j])
    for first, last in [("PlateTop", "PlateMoho"), ("PlateMoho", "PlateBase")]:
        q = s[first]
        n = normal(np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0)))
        signed = ((q - s[last]) * n).sum(-1)[inside(q)]
        report[first + "_to_" + last + "_min_normal_spacing_km"] = float(signed.min())
        assert signed.min() > 0
    path = line(p[:, j], "SundaTrench")
    for name in ("PlateTop", "PlateMoho", "PlateBase"):
        line(s[name][:, -1], name + "Rim")
    path.points = normal(path.points) * R
    observations = xyz(a["trace"][None], np.zeros((1, len(a["trace"]))))[0]
    _, closest = path.find_closest_cell(observations, return_closest_point=True)
    report["trench_trace_distance_km_p50_p95_max"] = np.percentile(
        np.linalg.norm(observations - closest, axis=1), [50, 95, 100]
    ).tolist()
    # Measure the Earth surface through the trench as a separate join.
    g = surface(
        np.concatenate([p[:, j - 2 : j], s["UpperTop"][:, :3]], axis=1),
        dict(TrenchOffset_km=a["d"][:, j - 2 : j + 3]),
    )
    report["terrain_at_trench"] = angles(g)["TrenchOffset_km"]
    return report


def build(a):
    out.mkdir(parents=True, exist_ok=True)
    s, j, h, l = reconstruct(**a)
    report = dict(
        joins=check(s, a, j, h, l), surfaces={}, distances={}, units="km", angle_units="degrees"
    )
    report["curve_turns"] = edge_check(s, j)
    for name, obj in panels(s, a, j, h, l):
        result = angles(obj)
        print(name, result, flush=True)
        result["triangles"] = obj.n_cells
        report["surfaces"][name] = result
        if name in ["PlateTop", "PlateBase"]:
            report["distances"][name] = fit(
                obj, "top_layer" if name == "PlateTop" else "bot_layer_var"
            )
        obj.set_active_scalars("Depth_km")
        obj.save(out / f"{name}.vtp")
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    return report


# %% PyVista views of the actual triangles, with flat lighting.
names = ["PlateTop", "PlateMoho", "PlateBase", "UpperTop", "UpperMoho", "UpperBase"]
titles = [
    "Incoming plate and slab",
    "Continuous Moho",
    "Lithospheric base",
    "Upper plate terrain",
    "Upper plate Moho",
    "Upper plate base",
]
colors = ["#16799a", "#d75b19", "#543989", "#587959", "#b42b65", "#70613d"]
ink = "#122e46"


def gallery(interactive=False):
    view = pv.Plotter(
        shape=(2, 3), window_size=(2250, 1550), off_screen=not interactive, border=False
    )
    trace = pv.read(out / "SundaTrench.vtp")
    centre = xyz(np.array([[[104.0, 0.0]]]), np.array([[110.0]]))[0, 0]
    up = normal(centre)
    east = np.cross([0, 0, 1], up)
    for i, name in enumerate(names):
        view.subplot(*divmod(i, 3))
        view.set_background("#f3f6f7")
        obj = pv.read(out / f"{name}.vtp")
        view.add_mesh(obj, color=colors[i], smooth_shading=False, ambient=0.18, diffuse=0.84)
        if i < 3:
            rim = pv.read(out / f"{name}Rim.vtp")
            view.add_mesh(rim, color=ink, line_width=3)
        view.add_mesh(trace, color="#faac13", line_width=4)
        view.add_text(titles[i], position=(26, 702), font_size=14, color=ink)
        view.camera_position = [centre + 8000 * up + east * 3600 - [0, 0, 3800], centre, [0, 0, 1]]
        view.enable_parallel_projection()
        view.camera.parallel_scale = 3600
        view.reset_camera_clipping_range()
    if interactive:
        view.link_views()
        view.show()
    else:
        view.screenshot(out / "horizons.png")
        view.close()


def sections(a):
    # Draw the profile coordinates themselves. No curve fitting in the plots.
    s, j, _, _ = reconstruct(**a)
    plots = pv.Plotter(shape=(3, 2), window_size=(2260, 1740), off_screen=True, border=False)
    trench = a["ll"][:, j]
    for row, lat in enumerate([7.0, 0.0, -9.8]):
        i = np.argmin(abs(trench[:, 1] - lat))
        anchor = s["PlateTop"][i, j]
        vert = normal(anchor)
        transverse = normal(np.cross(vert, s["PlateTop"][i, j + 1] - anchor))
        right = np.cross(transverse, vert)
        for col in range(2):
            plots.subplot(row, col)
            plots.set_background("#f6f8fa")
            caption = f"{trench[i,0]:.2f}° E, {trench[i,1]:.2f}°   /   " + (
                "Full profile" if not col else "Trench detail"
            )
            plots.add_text(caption, position=(24, 535), color=ink, font_size=13)
            for idx in [5, 4, 3, 2, 1, 0]:
                points = s[names[idx]][i]
                # Orthographic projection onto the local vertical section.
                points = points - anchor
                q = np.c_[points @ right, points @ vert, np.full(len(points), (6 - idx) * 0.01)]
                plots.add_mesh(
                    pv.lines_from_points(q),
                    color=colors[idx],
                    line_width=4,
                    label=[
                        "Plate top",
                        "Moho",
                        "Plate base",
                        "Upper top",
                        "Upper Moho",
                        "Upper base",
                    ][idx],
                )
            scale, xc, yc = (158, 80, -78) if col else (520, 280, -315)
            bar = 50 if col else 200
            left = xc - scale * 1.82
            line_y = yc - scale * 0.86
            plots.add_mesh(
                pv.Line((left, line_y, 1), (left + bar, line_y, 1)), color=ink, line_width=5
            )
            plots.add_text(f"{bar} km", position=(40, 54), font_size=10, color=ink)
            if row == 0 and not col:
                plots.add_legend(
                    loc="center left",
                    size=(0.24, 0.34),
                    face="rectangle",
                    bcolor="#f6f8fa",
                    background_opacity=1,
                )
            plots.camera_position = [(xc, yc, 5000), (xc, yc, 0), (0, 1, 0)]
            plots.enable_parallel_projection()
            plots.camera.parallel_scale = scale
            plots.reset_camera_clipping_range()
    plots.screenshot(out / "profiles.png")
    plots.close()


# %% A closer view of the slab from below the overriding plate.
def slab_view():
    view = pv.Plotter(shape=(1, 3), window_size=(2250, 1120), off_screen=True, border=False)
    centre = xyz(np.array([[[105.0, 2.5]]]), np.array([[220.0]]))[0, 0]
    up = normal(centre)
    east = np.cross([0, 0, 1], up)
    for col, name in enumerate(names[:3]):
        view.subplot(0, col)
        view.set_background("#f4f7f9")
        g = pv.read(out / f"{name}.vtp")
        part = g.clip_scalar(scalars="TrenchOffset_km", value=-110, invert=False)
        view.add_mesh(part, color=colors[col], smooth_shading=False, ambient=0.16, diffuse=0.85)
        view.add_mesh(pv.read(out / f"{name}Rim.vtp"), color="#16344a", line_width=3)
        view.add_text(
            ["Slab top", "Slab Moho", "Slab base"][col],
            font_size=16,
            position=(30, 1040),
            color=ink,
        )
        view.camera_position = [centre + up * 7800 + east * 4500 + [0, 0, 3600], centre, [0, 0, 1]]
        view.enable_parallel_projection()
        view.camera.parallel_scale = 3200
        view.reset_camera_clipping_range()
    view.screenshot(out / "slab.png")
    view.close()


def edge_check(s, j):
    # The rim and trench are open curves, so inspect the turns between
    # successive segments in addition to the triangle-normal statistics.
    result = {}
    for name in names[:3]:
        for suffix, idx in [("trench", j), ("rim", -1)]:
            path = s[name][:, idx]
            keep = inside(path)
            directions = normal(np.diff(path, axis=0))
            dots = (directions[1:] * directions[:-1]).sum(1)
            angle = np.degrees(np.arccos(np.clip(dots, -1, 1)))
            result[name + "_" + suffix] = stats(angle[keep[1:-1] & keep[2:] & keep[:-2]])
    return result


def turns_view():
    report = json.loads((out / "validation.json").read_text())
    view = pv.Plotter(shape=(2, 3), window_size=(2250, 1680), off_screen=True, border=False)
    centre = xyz(np.array([[[104.0, 2.0]]]), np.array([[180.0]]))[0, 0]
    up = normal(centre)
    east = np.cross([0, 0, 1], up)
    for i, name in enumerate(names):
        view.subplot(*divmod(i, 3))
        view.set_background("#f4f7f9")
        obj = pv.read(out / f"{name}.vtp")
        # One common angular scale. Every value comes from stored face normals.
        view.add_mesh(
            obj,
            scalars="MaxTurn_deg",
            lighting=False,
            cmap="viridis",
            clim=(0, 5),
            above_color="#e74219",
            show_scalar_bar=False,
        )
        metrics = report["surfaces"][name]["all_edges"]
        view.add_text(titles[i], position=(24, 770), font_size=15, color=ink)
        view.add_text(
            f"95th percentile {metrics['p95']:.2f}°    /    Maximum {metrics['maximum']:.2f}°",
            position=(24, 718),
            font_size=11,
            color=ink,
        )
        view.add_scalar_bar(
            title="Face turn (degrees)" + " " * i,
            color=ink,
            position_x=0.15,
            position_y=0.035,
            width=0.70,
            height=0.075,
            n_labels=6,
            fmt="%.0f",
            above_label=">5",
            title_font_size=19,
            label_font_size=17,
        )
        view.camera_position = [centre + up * 9000 + east * 2700 + [0, 0, 2700], centre, [0, 0, 1]]
        view.enable_parallel_projection()
        view.camera.parallel_scale = 3920
        view.reset_camera_clipping_range()
    view.screenshot(out / "turns.png")
    view.close()


# %% Rebuild only the open surfaces. Use gallery(True) for linked live views.
if __name__ == "__main__":
    import sys

    if "--view" in sys.argv:
        gallery(True)
    else:
        inputs = observations()
        build(inputs)
        gallery()
        sections(inputs)
        slab_view()
        turns_view()

# %% [markdown]
# # Sumatra Model 1 — reduced mechanical check
# Run after sumatra_model1.py in the serial UW3 amr-dev kernel.
# Solve on a spherical hexahedral grid and test the interpolated field on
# every repaired tetrahedron. This does not solve the fine-grid equations.

# %%
import json
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv
import sympy as sp
import underworld3 as uw
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import RegularGridInterpolator

root = Path.cwd()
if root.name == "meshing_scripts":
    root = root.parent
folder = root / "output/model_1"
out = folder / "mechanics"
out.mkdir(exist_ok=True)
source = Path.home() / "phd_tg/phd_b2023/model_shapes_3d" / "model_83_120_-18_25_rot/qgis_files"
assert uw.mpi.size == 1
outline = np.loadtxt(source / "rotated_box_coords.txt", delimiter=",")
sw, se, ne, nw = outline.reshape(4, -1, 2)[:, 0]
basis = np.array([se - sw, nw - sw])
inverse = np.linalg.inv(basis)
np.testing.assert_allclose(sw + basis.sum(axis=0), ne, atol=2e-6)

# Chapter 3, supplementary tables 3.1 and 3.2. Subtract hydrostatic density.
R = 6371.0  # km
eta0 = 3.75e18
stress = (3350 - 3300) * 9.81 * R * 1000
speed = stress * R * 1000 / eta0 * 1000 * 365.25 * 86400  # mm/yr
yield_stress = 25e6 / stress


def geographic(x):
    lon = np.arctan2(x[:, 1], x[:, 0])
    lat = np.arctan2(x[:, 2], np.linalg.norm(x[:, :2], axis=1))
    return (np.rad2deg(np.c_[lon, lat]) - sw) @ inverse


def direction(uv):
    lon, lat = np.deg2rad(sw + uv @ basis).T
    return np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]


def crust_viscosity(eii):
    return np.clip(yield_stress / (2 * np.maximum(eii, 1e-30)), 1, 1000)


# %% Integrate the six repaired materials into radial layers by centroid.
fine = pv.read(folder / "conforming.vtu")
cells = fine.cells_dict[pv.CellType.TETRA]
x = fine.points / R
material = fine.cell_data["Material"]
assert set(np.unique(material)) == set(range(1, 7))
# The serial DMPlex numbers cells first, then vertices. Use completed
# boundary strata from the checkpoint to identify shared edges and corners.
wall_nodes = {}
with h5py.File(folder / "conforming.h5") as h:
    np.testing.assert_allclose(h["geometry/vertices"][:], x, atol=1e-13)
    for code in range(1, 7):
        ids = h[f"labels/Material/{code}/indices"][:].ravel()
        np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(material == code))
    for code, name in enumerate(("Lower", "Upper", "South", "North", "West", "East"), 1):
        ids = h[f"labels/{name}/{code}/indices"][:].ravel() - len(cells)
        wall_nodes[name] = np.zeros(len(x), dtype=bool)
        wall_nodes[name][ids[(ids >= 0) & (ids < len(x))]] = True
        assert wall_nodes[name].any()

volume = fine.compute_cell_sizes(length=False, area=False)["Volume"] / R**3
assert volume.min() > 0
nx, ny = 16, 18
depths = np.array([1000, 820, 660, 500, 350, 220, 140, 90, 60, 30, 0])
nz = len(depths) - 1
shape = (nx, ny, nz)
axes = (np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1), 1 - depths / R)


def local(xyz):
    return np.c_[geographic(xyz), np.linalg.norm(xyz, axis=1)]


def batches():
    for start in range(0, len(cells), 50000):
        yield slice(start, start + 50000)


weights = np.zeros((np.prod(shape), 7))
lower = np.zeros(len(cells), bool)
for b in batches():
    q = local(x[cells[b]].mean(axis=1))
    idx = np.ravel_multi_index(
        tuple(np.searchsorted(a, u) - 1 for a, u in zip(axes, q.T)), shape, mode="clip"
    )
    lower[b] = (material[b] == 6) & (q[:, 2] < 1 - 660 / R)
    np.add.at(weights, (idx, material[b] - 1 + lower[b]), volume[b])
np.testing.assert_allclose(weights.sum(), volume.sum())
assert weights.sum(axis=1).min() > 0
fractions = weights / weights.sum(axis=1, keepdims=True)

# %% Map the UW3 grid onto the original four-corner domain.
mesh = uw.meshing.StructuredQuadBox(elementRes=shape, qdegree=3)
field = uw.discretisation.MeshVariable
v = field("Velocity", mesh, 3, degree=1)
p = field("Pressure", mesh, 1, degree=0, continuous=False)
rho = field("Buoyancy", mesh, 1, degree=0, continuous=False)
eta = field("Viscosity", mesh, 1, degree=0, continuous=False)
node = tuple(np.rint(v.coords * shape).astype(int).T)
element = tuple(np.floor(p.coords * shape).astype(int).T)
order = np.ravel_multi_index(element, shape)
assert len(np.unique(order)) == len(weights)
f = fractions[order]
crust = f[:, 0] + f[:, 2]
base = 1000 * (f[:, 1] + f[:, 3] + f[:, 4]) + f[:, 5] + 30 * f[:, 6]
coords = mesh.X.coords.copy()
mesh.deform(direction(coords[:, :2]) * axes[2][np.rint(coords[:, 2] * nz).astype(int), None])

# %% Free slip on all walls. Only the excess weight drives motion.
s = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
s.constitutive_model = uw.constitutive_models.ViscousFlowModel
s.constitutive_model.Parameters.shear_viscosity_0 = eta.sym[0]
r = sp.Matrix([list(mesh.X)])
s.bodyforce = -rho.sym[0] * r / sp.sqrt(r.dot(r))
for wall in ("Left", "Right", "Front", "Back", "Top", "Bottom"):
    s.add_rotated_freeslip_bc(0, wall)
s.petsc_use_pressure_nullspace = True
s._rotated_use_lu = True
s.tolerance = 1e-7


# %% Update the viscoplastic crust from the strain at each cell centre.
def grid(values):
    result = np.empty(tuple(n + 1 for n in shape) + (3,))
    result[node] = values
    return result


corners = np.array(list(np.ndindex(2, 2, 2)))
ids = tuple(np.array(element)[:, :, None] + corners.T[:, None, :])
derivative = (2 * corners - 1).T / 4
J = derivative @ grid(mesh.X.coords)[ids]
assert np.linalg.det(J).min() > 0


def strain(grad):
    D = (grad + grad.swapaxes(1, 2)) / 2
    return np.sqrt(0.5 * np.sum(D**2, axis=(1, 2)))


viscosity = base + 1000 * crust
history = []
for step in range(25):
    rho.array[:, 0, 0] = f[:, :4].sum(1)
    eta.array[:, 0, 0] = viscosity
    s.solve(zero_init_guess=True)
    info = s._rotated_freeslip_info
    np.testing.assert_allclose(np.array(rho.array).ravel(), f[:, :4].sum(1))
    np.testing.assert_allclose(np.array(eta.array).ravel(), viscosity)
    reason = int(s.snes.getConvergedReason())
    assert reason > 0 and info["converged"] and info["rnorm"] < 1e-7 * info["ref"]
    velocity = grid(np.array(v.array)[:, 0, :])
    grad = np.linalg.solve(J, derivative @ velocity[ids])
    target = base + crust * crust_viscosity(strain(grad))
    change = float(np.max(abs(target / viscosity - 1)))
    history.append(
        dict(reason=reason, residual=float(info["rnorm"] / info["ref"]), viscosity_change=change)
    )
    print(step, history[-1])
    if change < 1e-3:
        break
    viscosity = target
else:
    raise RuntimeError("Crust viscosity has not converged")
np.savez(out / f"trial_{nx}.npz", velocity=velocity, history=json.dumps(history))

# %% Transfer Cartesian velocity and measure wall leakage before projection.
q = local(x)
u = RegularGridInterpolator(axes, velocity)(np.clip(q, [0, 0, axes[2][0]], 1))
radial = x / q[:, 2, None]
east = np.cross([0, 0, 1], radial)
coslat = np.linalg.norm(east, axis=1, keepdims=True)
east /= coslat
north = np.cross(radial, east)
walls = {}
for j, names in enumerate([("West", "East"), ("South", "North"), ("Lower", "Upper")]):
    normal = radial if j == 2 else inverse[0, j] * east / coslat + inverse[1, j] * north
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    for side, name in enumerate(names):
        mask = wall_nodes[name]
        assert np.max(abs(q[mask, j] - axes[j][-side])) < 1e-5
        walls[name] = (mask, normal[mask])


def leakage():
    return {name: float(np.max(abs((u[m] * n).sum(1))) * speed) for name, (m, n) in walls.items()}


report = dict(grid=shape, tetrahedra=len(cells), iterations=history, raw_max_normal_mm_yr=leakage())
# Project onto each wall's tangent plane and pin their intersections.
for m, n in walls.values():
    u[m] -= np.sum(u[m] * n, axis=1, keepdims=True) * n
u[sum(m.astype(int) for m, n in walls.values()) > 1] = 0
report["projected_max_normal_mm_yr"] = leakage()

# %% Recompute strain and stress with each tetrahedron's own material law.
eii = np.empty(len(cells))
div = np.empty_like(eii)
work = np.empty_like(eii)
for b in batches():
    t = cells[b]
    X, U = x[t], u[t]
    G = np.linalg.solve(X[:, 1:] - X[:, :1], U[:, 1:] - U[:, :1])
    div[b] = np.trace(G, axis1=1, axis2=2)
    eii[b] = strain(G)
    centre = X.mean(1)
    work[b] = -(U.mean(1) * centre).sum(1) / np.linalg.norm(centre, axis=1)
work[material > 4] = 0
mu = np.where(material == 6, 1.0, 1000.0)
mu[lower] = 30
plastic = np.isin(material, [1, 3])
mu[plastic] = crust_viscosity(eii[plastic])
top = walls["Upper"][0]
report.update(
    max_surface_mm_yr=float(np.linalg.norm(u[top], axis=1).max() * speed),
    rms_div_over_rms_strain=float(np.sqrt((volume @ div**2) / (volume @ (2 * eii**2)))),
    dissipation_over_input=float((volume @ (4 * mu * eii**2)) / (volume @ work)),
    yielding_crust_volume_fraction=float(
        volume[plastic & (mu < 1000)].sum() / volume[plastic].sum()
    ),
)
fine.point_data["Velocity (mm/yr)"] = u * speed
fine.point_data["Speed (mm/yr)"] = np.linalg.norm(u, axis=1) * speed
fine.cell_data["Stress II (MPa)"] = 2 * mu * eii * stress / 1e6
fine.cell_data["Strain rate II (1/s)"] = eii * stress / eta0
fine.cell_data["Divergence (1/s)"] = div * stress / eta0
fine.cell_data["Viscosity (Pa s)"] = mu * eta0
fine.save(out / "transferred.vtu")

# %% Inspect trench motion relative to the trend in thesis Fig. 3.5a.
# Use the original QGIS outline to avoid measuring zigzags along mesh edges.
# The western tip here may differ from point A in the thesis.
line = pv.read(folder / "trench.vtp")
ocean = np.loadtxt(source / "oc_plate_bd.txt", delimiter=",")
wall = set(map(tuple, outline))
start = next(i for i, pt in enumerate(ocean) if tuple(pt) not in wall)
path = R * direction((ocean[start:-1][::-1] - sw) @ inverse)
distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
d = np.arange(0, distance[-1], 10)
samples = np.column_stack([np.interp(d, distance, component) for component in path.T])
# Smooth only the tangent estimate over a 50 km standard deviation.
tangent = np.gradient(gaussian_filter1d(samples, 5, axis=0), axis=0)
normal = np.cross(samples, tangent)
normal /= np.linalg.norm(normal, axis=1, keepdims=True)
gap, nearest = cKDTree(fine.points[top]).query(samples)
advance = (normal * u[top][nearest]).sum(1) * speed
np.savetxt(
    out / f"trench_{nx}.csv",
    np.c_[d, advance],
    delimiter=",",
    header="km_from_west,advance_mm_yr",
    comments="",
)
report.update(
    profile_length_km=float(distance[-1]),
    max_sampling_gap_km=float(gap.max()),
    first_500_km_mean_mm_yr=float(advance[d < 500].mean()),
    fraction_advancing_500_to_4700_km=float((advance[(d >= 500) & (d <= 4700)] > 0).mean()),
)
print(report)
(out / f"checks_{nx}.json").write_text(json.dumps(report, indent=2))


# %% Inspect surface motion and a vertical section through central Sumatra.
def render(obj, scalar, title, view, up, limit, arrows=False):
    plot = pv.Plotter(window_size=(1280, 900))
    plot.set_background("#f6f8fa")
    plot.add_mesh(
        obj,
        scalars=scalar,
        cmap="inferno",
        clim=(0, limit),
        lighting=False,
        scalar_bar_args=dict(color="#203649", fmt="%.1f", position_x=0.18, width=0.64, n_labels=4),
    )
    if arrows:
        plot.add_mesh(line, color="cyan", line_width=4)
        # Sample uniformly in map coordinates, independent of local refinement.
        uv = np.mgrid[0.03:0.98:0.05, 0.03:0.98:0.05].reshape(2, -1).T
        ids = cKDTree(q[top, :2]).query(uv)[1]
        plot.add_arrows(
            fine.points[top][ids] * 1.001,
            u[top][ids] * speed,
            mag=240 / report["max_surface_mm_yr"],
            color="#f4f9ff",
            lighting=False,
        )
    plot.add_text(title, position="upper_left", font_size=16, color="#203649")
    plot.view_vector(view, viewup=up)
    plot.enable_parallel_projection()
    plot.reset_camera()
    plot.camera.zoom(0.95 if arrows else 1.1)
    plot.screenshot(out / f"{title.split()[0]}.png")
    html = out / f"{title.split()[0]}.html"
    plot.trame.export_html(html)
    if plot.notebook:
        from IPython.display import display
        from html import escape

        display(
            {
                "text/html": f'<iframe style="width:100%;aspect-ratio:1.42;border:0" srcdoc="{escape(html.read_text())}"></iframe>'
            },
            raw=True,
        )
    elif not plot.off_screen:
        plot.show()
    plot.close()


skin = fine.extract_surface(algorithm="dataset_surface")
surface = skin.extract_cells(np.all(top[skin["vtkOriginalPointIds"]][skin.regular_faces], axis=1))
render(
    surface,
    "Speed (mm/yr)",
    "Surface motion  |  reduced UW3 trial",
    radial.mean(0),
    (0, 0, 1),
    report["max_surface_mm_yr"],
    True,
)
centre = direction(np.array([[0.5, 0.5]]))[0]
axis = direction(np.array([[0.6, 0.5], [0.4, 0.5]]))
view = axis[0] - axis[1]
section = fine.slice(normal=view, origin=R * centre)
render(
    section,
    "Stress II (MPa)",
    "Stress on transferred field  |  scale capped at 100 MPa",
    view,
    centre,
    100,
)

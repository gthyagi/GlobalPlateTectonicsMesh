"""Integration checks for the full, local Model 1 run, including rejected candidates."""

import json
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[1] / "output/model_1/from_source"


def read(stage):
    if not (OUT / "07_joint.json").exists():
        pytest.skip("Run sumatra_model1_gmsh5.py with the archived Model 1 inputs first")
    return json.loads((OUT / (stage + ".json")).read_text())


def test_shells_and_displacement():
    assert read("01_domain")["reference"]["minimum"] > 0.2
    surface = read("06_surfaces")
    assert len(surface["shells"]) == 6
    assert all(s["open"] == s["nonmanifold"] == 0 for s in surface["shells"].values())
    joint = read("07_joint")
    assert joint["intersections"] == 0
    assert len(joint["horizons_km"]) == 6
    assert max(joint["horizons_km"].values()) <= 1
    assert max(joint["patches_km"].values(), default=0) <= 1
    assert joint["maximum_km"] <= 1
    assert joint["surface"]["minimum"] > 0.2
    counts = [step["failed"] for step in joint["history"]]
    assert counts == sorted(counts, reverse=True)


def test_label_counts_and_shared_geometry():
    labels = read("09_labels")
    pv = pytest.importorskip("pyvista")
    skin = pv.read(OUT / "07_interfaces.vtp")
    with np.load(OUT / "06_curves.npz") as curves:
        for name in curves.files:
            assert labels[name] == len(curves[name]) > 0
    for name in skin.cell_data.keys():
        if name != "scaled_jacobian":
            assert labels[name] == int(skin[name].sum()) > 0
    original = pv.read(OUT / "06_interfaces.vtp")
    np.testing.assert_array_equal(original.faces, skin.faces)
    for name in ("Lower", "Upper", "East", "West", "North", "South"):
        ids = np.unique(skin.regular_faces[skin[name].astype(bool)])
        np.testing.assert_array_equal(original.points[ids], skin.points[ids])
    assert np.min(skin.cell_quality("scaled_jacobian")["scaled_jacobian"]) > 0.2


def test_volume_report_and_rejection():
    result = read("08_volume")
    volume = result["volume"]
    assert volume["minimum"] > 0
    assert volume["failed"] == read("07_joint")["history"][-1]["failed"]
    for key in ("count", "failed"):
        assert volume[key] == sum(v[key] for v in result["materials"].values())
    if volume["failed"]:
        bad = np.loadtxt(OUT / "08_failures.csv", delimiter=",", skiprows=1, ndmin=2)
        assert len(bad) == volume["failed"]
        assert np.all((bad[:, 2] > 0) & (bad[:, 2] <= 0.2))
        assert result["accepted"] is False
        assert not (OUT / "model1.h5").exists()
        assert not (OUT / "model1.vtu").exists()


def test_independent_archive_and_acceptance():
    archive = read("07_archive")
    assert len(archive) == 6
    for row in archive.values():
        assert 0 <= row["median_km"] <= row["p95_km"] <= row["maximum_km"]
        assert (row["maximum_km"] > 1) == (row["over_1km"] > 0)
    decision = read("10_acceptance")
    assert decision["archive_max_km"] == max(row["maximum_km"] for row in archive.values())
    assert decision["labels"] == len(read("09_labels"))
    assert decision["failed_volume"] == read("08_volume")["volume"]["failed"]
    if decision["archive_max_km"] > 1 or decision["failed_volume"]:
        assert not decision["accepted"]


@pytest.mark.parametrize("name", ["CrustTop", "CrustBottom", "LithosphereBottom"])
def test_continuous_horizon(name):
    stats = read("07_plate_surfaces")[name]
    pv = pytest.importorskip("pyvista")
    directory = OUT / "plate_surfaces"
    parent = pv.read(directory / f"{name}.vtp")
    skin = pv.read(OUT / "07_interfaces.vtp")
    ids = parent.point_data["NodeId"]
    assert len(np.unique(ids)) == parent.n_points
    np.testing.assert_array_equal(parent.points, skin.points[ids])
    faces = ids[parent.regular_faces]
    np.testing.assert_array_equal(
        np.sort(faces), np.sort(skin.regular_faces[skin[name].astype(bool)])
    )
    assert stats["minimum"] > 0.2
    assert parent.n_cells == stats["count"] == stats["ocean"] + stats["slab"]
    assert parent.n_cells == read("09_labels")[name]
    sections = []
    for code, part in enumerate(("Oceanic", "Slab")):
        child = pv.read(directory / f"{part}{name}.vtp")
        node = child.point_data["NodeId"]
        np.testing.assert_array_equal(child.points, skin.points[node])
        np.testing.assert_array_equal(
            node[child.regular_faces], faces[parent.cell_data["Subducted"] == code]
        )
        sections.append(node)
    # The same global vertices and edges must span the whole join on both sides.
    shared = np.intersect1d(*sections)
    assert len(shared) == stats["shared_edges"] + 1
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    seam = edges[np.isin(edges, shared).all(axis=1)]
    unique, counts = np.unique(np.sort(seam, axis=1), axis=0, return_counts=True)
    assert len(unique) == stats["shared_edges"]
    assert (counts == 2).all()
    # Each interior edge must appear exactly once in each direction.
    assert len(np.unique(edges, axis=0)) == len(edges)


def test_archived_slab_base_correction():
    folder = OUT.parent / "slab_base_2p5km"
    if not (folder / "base_comparison.json").exists():
        pytest.skip("Generate both versions of the slab base first")
    pv = pytest.importorskip("pyvista")
    cloud = pv.read(folder / "base_residuals.vtp")
    before, after = cloud["BeforeKm"], cloud["AfterKm"]
    assert cloud.n_points == 79315
    assert before.max() > 60 and after[before.argmax()] < 1
    assert after.max() < 20
    assert np.percentile(after, 95) < np.percentile(before, 95)
    archive = json.loads((folder / "07_archive.json").read_text())
    assert after.max() == pytest.approx(archive["SlabLithosphereBottom"]["maximum_km"])
    with np.load(folder / "03_inputs.npz") as inputs:
        ids = np.unique(inputs["slab_faces"])
        depth = 6371 - np.linalg.norm(inputs["sl_b"][ids], axis=1)
        assert not np.isclose(depth, 694.720284, atol=1e-5, rtol=0).any()


@pytest.mark.parametrize(
    "reference,run,peak",
    [
        ("slab_base_2p5km", "java_base_2p5km", 18.4823),
        ("java_tip_2p5km", "east_join_2p5km", 17.4442),
    ],
)
def test_shallow_basal_join(reference, run, peak):
    previous = OUT.parent / reference
    folder = OUT.parent / run
    if not (folder / "base_comparison.json").exists():
        pytest.skip("Generate the shallow basal join and its reference run first")
    pv = pytest.importorskip("pyvista")
    cloud = pv.read(folder / "base_residuals.vtp")
    before, after = cloud["BeforeKm"], cloud["AfterKm"]
    i = before.argmax()
    assert cloud.n_points == 79315
    assert before[i] == pytest.approx(peak, abs=0.001)
    assert after[i] < 1 and after.max() < before.max()
    local = np.linalg.norm(cloud.points - cloud.points[i], axis=1) < 65
    assert np.percentile(after[local], 95) < 1
    assert np.percentile(after, 95) < np.percentile(before, 95)
    with np.load(previous / "03_inputs.npz") as old, np.load(folder / "03_inputs.npz") as new:
        for key in ("top", "sl_top", "sl_m", "trench_edges", "seam"):
            np.testing.assert_array_equal(new[key], old[key])
        seam = new["seam"]
        np.testing.assert_array_equal(new["oc_b"][seam], new["sl_b"][seam])
        for key in ("oc_b", "sl_b"):
            wall = old["outer"]
            np.testing.assert_array_equal(new[key][wall], old[key][wall])
        deep = np.linalg.norm(old["sl_b"], axis=1) < 6371 - 300
        np.testing.assert_array_equal(new["sl_b"][deep], old["sl_b"][deep])


def test_java_termination_contour():
    previous = OUT.parent / "java_base_2p5km"
    folder = OUT.parent / "java_tip_2p5km"
    if not (folder / "base_comparison.json").exists():
        pytest.skip("Generate the deep Java tip and its reference run first")
    pv = pytest.importorskip("pyvista")
    archive = pv.read(previous / "base_residuals.vtp")
    before = archive["AfterKm"]
    i = before.argmax()
    assert before[i] == pytest.approx(17.64065, abs=0.001)
    assert archive["DepthKm"][i] > 680
    skin = pv.read(folder / "06_interfaces.vtp")
    base = skin.extract_cells(skin["SlabLithosphereBottom"].astype(bool))
    _, closest = base.find_closest_cell(archive.points, return_closest_point=True)
    after = np.linalg.norm(archive.points - closest, axis=1)
    local = np.linalg.norm(archive.points - archive.points[i], axis=1) < 65
    assert after[i] < 1 and after.max() < before.max()
    assert np.percentile(after[local], 95) < 0.5 * np.percentile(before[local], 95)
    with np.load(previous / "03_inputs.npz") as old, np.load(folder / "03_inputs.npz") as new:
        for key in ("sl_top", "sl_m", "oc_b", "trench_edges", "slab_faces"):
            np.testing.assert_array_equal(new[key], old[key])
        changed = np.any(new["sl_b"] != old["sl_b"], axis=1)
        assert changed.any()
        assert np.all(6371 - np.linalg.norm(old["sl_b"][changed], axis=1) > 650)


def test_blended_lithosphere():
    folder = OUT.parent / "blended_lab_2p5km"
    if not (folder / "join_quality.json").exists():
        pytest.skip("Generate the shared lithosphere first")
    pv = pytest.importorskip("pyvista")
    scores = json.loads((folder / "join_quality.json").read_text())
    blended = scores["Blended"]
    assert blended["p95_deg"] < 2 and blended["maximum_deg"] < 15
    if "Before" in scores:
        for label in ("ocean", "slab"):
            prior = scores["Before"][label]
            assert blended[label]["samples"] == prior["samples"]
            assert blended[label]["label"]["p95_km"] < prior["label"]["p95_km"]
    skin = pv.read(folder / "06_interfaces.vtp")
    ocean, slab = [skin[key].astype(bool) for key in ("OceanicLAB", "SlabLithosphereBottom")]
    assert not (ocean & slab).any()
    np.testing.assert_array_equal(ocean | slab, skin["LithosphereBottom"].astype(bool))
    faces = skin.regular_faces
    shared = np.intersect1d(faces[ocean], faces[slab])
    with np.load(folder / "03_inputs.npz") as inputs:
        seam = inputs["seam"]
        np.testing.assert_array_equal(inputs["oc_b"][seam], inputs["sl_b"][seam])
        assert len(shared) == len(seam) == blended["edges"] + 1
        reference = OUT.parent / "east_join_2p5km/03_inputs.npz"
        if reference.exists():
            with np.load(reference) as old:
                for key in ("top", "sl_top", "sl_m", "oc_m", "trench_edges", "slab_faces"):
                    np.testing.assert_array_equal(inputs[key], old[key])
                deep = np.linalg.norm(old["sl_b"], axis=1) < 6371 - 300
                np.testing.assert_array_equal(inputs["sl_b"][deep], old["sl_b"][deep])


def test_fixed_surface_volume():
    folder = OUT.parent / "northern_margin"
    if not (folder / "10_acceptance.json").exists():
        pytest.skip("Generate the six-region review volume first")
    pv = pytest.importorskip("pyvista")
    volume = pv.read(folder / "review_volume.vtu")
    surface = pv.read(folder / "model1_surfaces.vtp")
    np.testing.assert_array_equal(volume.points[: surface.n_points], surface.points)
    assert set(np.unique(volume["Material"])) == set(range(1, 7))
    quality = volume.cell_quality("scaled_jacobian")["scaled_jacobian"]
    assert np.isfinite(quality).all() and quality.min() > 0
    assessment = json.loads((folder / "10_acceptance.json").read_text())
    assert assessment["failed_volume"] == np.count_nonzero(quality <= 0.2)
    assert assessment["failed_surface"] == 0
    if assessment["failed_volume"] or assessment["archive_max_km"] > 1:
        assert not assessment["accepted"]


def test_northern_material_transition():
    from zipfile import ZipFile

    folder = OUT.parent / "northern_margin"
    if not (folder / "sumatra_model1_surfaces.zip").exists():
        pytest.skip("Run the northern margin surface reconstruction first")
    pv = pytest.importorskip("pyvista")
    with ZipFile(folder / "sumatra_model1_surfaces.zip") as bundle:
        assert bundle.testzip() is None
        for name in ("model1_surfaces.vtp", "model1_curves.vtp", "06_curves.npz"):
            assert bundle.read(name) == (folder / name).read_bytes()
    skin = pv.read(folder / "model1_surfaces.vtp")
    curves = pv.read(folder / "model1_curves.vtp")
    np.testing.assert_array_equal(curves.points, skin.points)
    for key in ("IndianContinent", "AustralianContinent"):
        marked = skin[key].astype(bool)
        assert marked.any() and skin["OceanicLAB"][marked].all()
    assert not (skin["IndianContinent"] & skin["AustralianContinent"]).any()
    assert skin.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > 0.2
    scores = json.loads((folder / "join_quality.json").read_text())
    current = scores["Blended"]
    assert current["edges"] == 1359 and current["maximum_deg"] < 5
    if "Before" in scores:
        for side in ("ocean", "slab"):
            before = scores["Before"][side]
            assert before["northern_samples"] == current[side]["northern_samples"] > 0
            for metric in ("north_p95_km", "north_maximum_km"):
                assert current[side]["label"][metric] < before["label"][metric]
    reference = OUT.parent / "blended_lab_2p5km/03_inputs.npz"
    if reference.exists():
        with np.load(reference) as old, np.load(folder / "03_inputs.npz") as new:
            for key in ("sl_top", "sl_m", "oc_m", "seam", "trench_edges"):
                np.testing.assert_array_equal(old[key], new[key])
            deep = np.linalg.norm(old["sl_b"], axis=1) < 6371 - 300
            np.testing.assert_array_equal(old["sl_b"][deep], new["sl_b"][deep])
            np.testing.assert_array_equal(new["oc_b"][new["seam"]], new["sl_b"][new["seam"]])


@pytest.mark.parametrize(
    "run",
    [
        "tip_2p5km",
        "slab_base_2p5km",
        "java_base_2p5km",
        "java_tip_2p5km",
        "east_join_2p5km",
        "blended_lab_2p5km",
        "northern_margin",
    ],
)
def test_deep_tip_resolution_and_geometry(run):
    folder = OUT.parent / run
    if not (folder / "06_tip.json").exists():
        pytest.skip("Generate the deep-tip surfaces first")
    pv = pytest.importorskip("pyvista")
    report = json.loads((folder / "06_tip.json").read_text())
    checks = json.loads((folder / "06_surfaces.json").read_text())
    assert report["maximum_move_km"] <= 1
    assert checks["intersections"] == 0
    assert max(checks["sampled_errors_km"].values()) <= 1
    assert all(r["open"] == r["nonmanifold"] == 0 for r in checks["shells"].values())
    surface = pv.read(folder / "06_interfaces.vtp")
    assert surface.cell_quality("scaled_jacobian")["scaled_jacobian"].min() > 0.2
    assert surface["DisplacementKm"].max() <= 1
    faces = surface.regular_faces
    with np.load(folder / "06_curves.npz") as curves:
        for key, label in [
            ("SlabEdge", "SlabCrustTop"),
            ("MohoEdge", "SlabMoho"),
            ("SlabTip", "SlabLithosphereBottom"),
        ]:
            edges = curves["Deep" + key]
            np.testing.assert_array_equal(edges[:-1, 1], edges[1:, 0])
            ab = np.diff(surface.points[edges], axis=1)[:, 0]
            lengths = np.linalg.norm(ab, axis=1)
            assert lengths.min() > 0 and lengths.max() <= 2.5
            tangents = ab / lengths[:, None]
            assert (tangents[:-1] * tangents[1:]).sum(1).min() > np.cos(np.radians(30))
            horizon = faces[surface[label].astype(bool)]
            sides = np.sort(horizon[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
            unique, counts = np.unique(sides, axis=0, return_counts=True)
            assert set(map(tuple, np.sort(edges, axis=1))) <= set(map(tuple, unique[counts == 1]))


def test_repaired_complex():
    import pyvista as pv
    import h5py

    folder = OUT.parent / "quality_repair"
    if not (folder / "quality.json").exists():
        pytest.skip("Run sumatra_model1_repair.py first")
    source = OUT.parent / "northern_margin"
    report = json.loads((folder / "quality.json").read_text())
    assert report["before"]["narrow_wedges"] == 38
    assert report["before"]["volume"]["failed"] == 31206
    assert report["locked_wedges"] == report["intersections"] == 0
    surface = pv.read(folder / "surfaces.vtp")
    volume = pv.read(folder / "volume.vtu")
    for mesh in (surface, volume):
        q = mesh.cell_quality("scaled_jacobian").cell_data["scaled_jacobian"]
        assert np.all(np.isfinite(q) & (q > 0.2))
    np.testing.assert_array_equal(surface.points, volume.points[:surface.n_points])
    assert np.bincount(volume.cells_dict[10].ravel(), minlength=volume.n_points).min() > 0
    assert set(volume.cell_data["Material"]) == set(range(1, 7))
    old = pv.read(source / "model1_surfaces.vtp")
    parent = surface["ParentFace"]
    assert np.bincount(parent, minlength=old.n_cells).min() > 0
    for key, values in old.cell_data.items():
        if key != "scaled_jacobian":
            np.testing.assert_array_equal(surface.cell_data[key], values[parent])
    with np.load(folder / "curves.npz") as curves, np.load(source / "06_curves.npz") as ref:
        for name in ref:
            np.testing.assert_array_equal(curves[name], ref[name])
            if name.startswith("Deep"):
                a, b = curves[name].T
                assert np.linalg.norm(surface.points[a] - surface.points[b], axis=1).max() <= 2.5
    names = json.loads((source / "09_labels.json").read_text())
    with h5py.File(folder / "quality_mesh.h5") as h:
        assert set(names).issubset(h["labels"].keys())
    rows = np.loadtxt(folder / "wedges.csv", delimiter=",", skiprows=1)
    limit = np.degrees(np.arcsin(0.2 / np.sqrt(2)))
    assert rows.shape == (38, 5)
    assert np.all((rows[:, 3] < limit) & (rows[:, 4] > limit))

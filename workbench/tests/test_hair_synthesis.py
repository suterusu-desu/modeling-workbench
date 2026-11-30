"""Known curved locks on a triangulated scalp for damp-bundle and root contract regressions."""

import json

import numpy as np
import pytest

from workbench.hair_author.export import RADIUS_UM, optical_palette
from workbench.hair_author.synthesis import Budget, assemble, guide_bindings
from workbench.shape_rig import read_glb
from workbench.strand_binding import GROUPS, rooted, transport
from workbench.strand_lss import MATERIAL
from workbench.strand_lss import export as write_lss
from workbench.strand_validate import accessor


def fixture():
    axis = np.linspace(-0.07, 0.07, 15)
    xy = np.array([[x, y] for x in axis for y in axis])
    v = np.column_stack((xy, np.zeros(len(xy)))).astype("f4")
    tri = []
    for i in range(14):
        for j in range(14):
            a = i * 15 + j
            tri.extend([[a, a + 15, a + 16], [a, a + 16, a + 1]])
    tri = np.asarray(tri, "i4")
    uv = (xy[tri] / 0.14 + 0.5).astype("f4")
    rest = {"xyz": v, "triangles": tri, "uv": uv}
    s = np.linspace(0, 1, 20)
    locks = []
    for i in range(3):
        p = np.column_stack(
            [
                0.018 * np.sin(s * np.pi * 1.35) + (i - 1) * 0.032,
                -0.047 + 0.095 * s,
                0.013 * np.sin(s * np.pi * 0.9) + 0.006 * s,
            ]
        )
        locks.append(
            {
                "lock_id": i,
                "role": "main",
                "points_m": p.tolist(),
                "width_mm": (16 + 8 * np.sin(np.pi * s)).tolist(),
                "thickness_mm": (4 + np.sin(np.pi * s)).tolist(),
                "twist_rad": (0.14 * s).tolist(),
            }
        )
    img = np.ones((32, 32), "f4") * 0.85
    field = np.zeros((32, 32, 3), "f4")
    field[:, :, 0] = -1
    field[:, :, 2] = 0.75
    ridge = np.array([[x, 0.0, 0.001] for x in axis])
    return rest, locks, np.array([0.0, 0.0, -0.06]), img, field, ridge


@pytest.fixture(scope="module")
def authored():
    args = fixture()
    budget = Budget(underfill=205, main=820, front=77, back=65, guides=170, points=24)
    return args, assemble(*args, budget=budget)


def test_four_physical_layers_taper_and_exact_roots(authored):
    (rest, *_), hair = authored
    assert np.array_equal(
        np.bincount(np.concatenate([hair[k + "_layer"] for k in GROUPS[:-1]])),
        [205, 820, 77, 65],
    )
    for k in GROUPS:
        p = hair[k]
        r = hair[k + "_radius"]
        lo, hi = RADIUS_UM[k]
        assert r[:, 0].min() >= lo * 1e-6 - 1e-10 and r[:, 0].max() <= hi * 1e-6 + 1e-10
        assert np.all(np.diff(r, axis=1) <= 0)
        assert np.all((r[:, -1] >= 4e-6 - 1e-11) & (r[:, -1] <= 8e-6 + 1e-11))
        h, b = hair[k + "_host"], hair[k + "_bind"]
        np.testing.assert_allclose(
            p[:, 0], rooted(rest["xyz"], rest["triangles"], h, b), atol=1e-7
        )
        rot = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], "f4")
        posed = rest["xyz"] @ rot
        np.testing.assert_allclose(
            transport(p, h, b, rest["xyz"], posed, rest["triangles"]),
            p @ rot,
            atol=1e-7,
        )
    assert len(np.unique(hair["HairMain"][:, 0], axis=0)) == len(hair["HairMain"])
    escapes = hair["HairMain_flyaway"]
    assert 0.03 <= escapes.sum() / sum(len(hair[n]) for n in GROUPS[:-1]) <= 0.06
    np.testing.assert_array_equal(hair["HairMain_escape_m"] > 0, escapes)
    assert np.all(
        (hair["HairMain_escape_m"][escapes] >= 0.005)
        & (hair["HairMain_escape_m"][escapes] <= 0.020)
    )
    family = hair["HairMain_micro_wisp"]
    lanes = np.column_stack((hair["HairMain_lock"], family))
    counts = np.unique(lanes[family >= 0], axis=0, return_counts=True)[1]
    assert len(counts) and np.all((counts >= 2) & (counts <= 3))
    assert np.any(escapes & (family < 0))


def test_children_sample_measured_sections_and_simulate_inside_own_bundle(authored):
    (_, locks, *_), hair = authored
    g = guide_bindings(hair)
    p = hair["HairMain"]
    lid = hair["HairMain_lock"]
    for lock in locks:
        i = lock["lock_id"]
        ix = lid == i
        assert 3 <= len(np.unique(hair["HairMain_subclump"][ix])) <= 8
        middle = p[ix, 12]
        # Distinct cross sections retain the measured +/-12 mm lateral width.
        assert 0.005 < np.ptp(middle[:, 0]) < 0.032
        for family in np.unique(hair["HairMain_subclump"][ix]):
            damp = p[
                ix & (hair["HairMain_subclump"] == family) & ~hair["HairMain_flyaway"]
            ]
            transverse = []
            for station in (12, 22):
                tangent = np.mean(damp[:, station + 1] - damp[:, station - 1], axis=0)
                tangent /= np.linalg.norm(tangent)
                delta = damp[:, station] - np.median(damp[:, station], axis=0)
                # Feathered tips terminate at different arclengths on a curved
                # ribbon. Remove its local quadratic centerline before measuring
                # the dispersion perpendicular to that ribbon.
                along = delta @ tangent
                design = np.polynomial.polynomial.polyvander(along, 2)
                centerline = design @ np.linalg.lstsq(design, delta, rcond=None)[0]
                transverse.append(
                    np.quantile(np.linalg.norm(delta - centerline, axis=1), 0.8)
                )
            assert transverse[1] < transverse[0] * 0.5
    for name in GROUPS[:-1]:
        ids = g[name + "_guides"]
        w = g[name + "_guide_weights"]
        np.testing.assert_allclose(w.sum(1), 1, atol=2e-7)
        assert (w >= 0).all() and np.isfinite(w).all()
        for key in ("_layer", "_lock", "_subclump"):
            assert np.all(hair["Guides" + key][ids] == hair[name + key][:, None])
        # A rigid guide translation must carry its children exactly that distance.
        delta = np.broadcast_to([0.003, -0.002, 0.001], (len(ids), 3, 3))
        np.testing.assert_allclose(
            np.einsum("ni,nij->nj", w, delta),
            np.broadcast_to(delta[0, 0], (len(ids), 3)),
            atol=1e-8,
        )


def test_short_follicles_and_underfill_stop_at_photographed_hairline(tmp_path):
    from workbench.hair_author.synthesis import Follicles, sample_uv, short_layer
    from workbench.strand_clearance import Probe

    rest, locks, _, texture, flow, part = fixture()
    texture[:16] = 0
    rng = np.random.default_rng(111)
    f = Follicles(rest, texture, flow, part, 8000, rng)
    data = short_layer(0, 500, f, part, locks, Probe(tmp_path), 24, rng)
    assert np.all(sample_uv(texture, data["_uv"]) > 0.01)
    uv = data[""][:, :, :2] / 0.14 + 0.5
    outside = sample_uv(texture, uv.reshape(-1, 2)).reshape(500, -1) < 0.025
    # The sparse halo on the bare side is confined to the random 0.5–2.5 mm tip fringe.
    outermost_low_density_y = (0.5 - 15.03 / 31.0) * 0.14
    assert outside.any()
    assert data[""][:, :, 1][outside].max() < outermost_low_density_y + 0.0028


def test_contact_trim_recovers_missing_guide_from_the_same_physical_family(authored):
    from workbench.hair_author.synthesis import family_keys, repair_sparse_guides

    _, source = authored
    data = dict(source)
    gkeys = family_keys(data, "Guides")
    key = gkeys[gkeys[:, 0] == 1][0]
    family = np.flatnonzero(np.all(gkeys == key, axis=1))
    keep = np.ones(len(gkeys), dtype=bool)
    keep[family[1:]] = False
    for name in data:
        if name.startswith("Guides"):
            data[name] = data[name][keep]
    assert repair_sparse_guides(data) == 2
    new = family_keys(data, "Guides")
    assert np.count_nonzero(np.all(new == key, axis=1)) == 3
    assert guide_bindings(data)["HairMain_guides"].shape == (len(data["HairMain"]), 3)
    np.testing.assert_equal(data["Guides_layer"][-2:], [1, 1])


def test_source_to_posed_native_clearance(tmp_path, authored):
    from workbench.strand_clearance import finish_candidate, qualify

    (rest, *_), data = authored
    np.savez(tmp_path / "bound.npz", **data)
    p = rest["xyz"]
    turn = np.array([[0.84, -0.54, 0], [0.54, 0.84, 0], [0, 0, 1]], "f4")
    speech = p.copy()
    speech[:, 2] += np.exp(-np.sum((p[:, :2] / 0.035) ** 2, axis=1)) * 0.002
    poses = {"neutral": p, "head-turn-35": p @ turn, "speech-frame": speech}
    proof = qualify(tmp_path, rest, poses, repair=True)
    if proof["passed"]:
        (tmp_path / "clearance-candidate.npz").replace(tmp_path / "bound.npz")
    else:
        finish_candidate(tmp_path, rest, poses, maximum_trim_fraction=0.045)
    final = qualify(tmp_path, rest, poses)
    assert final["passed"]
    for name in GROUPS:
        for pose in poses:
            assert final["groups"][name]["final"][pose]["affected_strands"] == 0


@pytest.mark.parametrize("portable_guides", [False, True])
def test_binary_optical_partition_and_exact_custom_weights(
    tmp_path, authored, portable_guides
):
    (rest, *_), data = authored
    np.savez(tmp_path / "bound.npz", **data)
    g = guide_bindings(data)
    b = {n: (g[n + "_guides"], g[n + "_guide_weights"]) for n in GROUPS[:-1]}
    mat, mi = optical_palette(
        data,
        {
            **MATERIAL,
            "longitudinalRoughness": 0.21,
            "azimuthalRoughness": 0.255,
            "melanin": 0.98,
            "melaninRedness": 0.0,
        },
    )
    m = write_lss(
        tmp_path,
        rest,
        {
            "dnaSHA256": "fixture",
            "lod": [{}],
            "collisionCapsules": [{}],
            "simulation": {"substeps": 4},
        },
        bindings=b,
        materials=mat,
        material_ids=mi,
        portable_guides=portable_guides,
    )
    guides = tmp_path / "rtxcr" / "Guides.gltf"
    assert guides.exists() == portable_guides
    if portable_guides:
        assert m["rtxcrGuides"] == guides.relative_to(tmp_path).as_posix()
        assert json.loads(guides.read_text())["meshes"][0]["name"] == "Guides"
    doc, blob = read_glb(tmp_path / "groom.glb")
    assert len(doc["materials"]) == 6
    for mesh in doc["meshes"][:-1]:
        n = mesh["name"]
        k = data[n].shape[1]
        portable = json.loads((tmp_path / "rtxcr" / (n + ".gltf")).read_text())
        assert portable["materials"] == doc["materials"]
        for prim in mesh["primitives"]:
            a = prim["attributes"]
            ids = (
                accessor(doc, blob, a["_STRAND"]).reshape(-1, k)[:, 0]
                - m["groups"][n]["firstStrand"]
            )
            assert np.all(mi[n][ids] == prim["material"])
            np.testing.assert_array_equal(
                accessor(doc, blob, a["_GUIDE_WEIGHTS"]).reshape(-1, k, 3)[:, 0],
                b[n][1][ids],
            )
            np.testing.assert_array_equal(
                accessor(doc, blob, a["_GUIDES"]).reshape(-1, k, 3)[:, 0], b[n][0][ids]
            )
            np.testing.assert_array_equal(
                accessor(doc, blob, a["_LAYER"]).reshape(-1, k)[:, 0],
                data[n + "_layer"][ids],
            )


def test_qualified_export_rejects_independently_stale_inputs(tmp_path):
    from workbench.hair_author.export import qualified_inputs
    from workbench.hair_author.synthesis import sha

    files = [
        "bound.npz",
        "guide-bindings.npz",
        "native-poses.npz",
        "head.dna",
        "locks.json",
        "appearance-calibration.json",
    ]
    for n in files:
        (tmp_path / n).write_text(n)

    def save(name, doc):
        (tmp_path / name).write_text(json.dumps(doc))

    save("clearance.json", {"passed": True})
    cfg = {"dnaSHA256": sha(tmp_path / "head.dna")}
    spec = {
        key: str(tmp_path / file)
        for key, file in (
            ("groom_contract", "contract.json"),
            ("dna", "head.dna"),
            ("native_poses", "native-poses.npz"),
        )
    }
    save("case.json", spec)
    save("contract.json", cfg)
    save(
        "synthesis.json",
        {
            "sources": {n: sha(tmp_path / n) for n in files[-2:]},
            "bound_sha256": sha(tmp_path / "bound.npz"),
            "guide_bindings_sha256": sha(tmp_path / "guide-bindings.npz"),
            "clearance_sha256": sha(tmp_path / "clearance.json"),
            "native_poses_sha256": sha(tmp_path / "native-poses.npz"),
            "dna_sha256": cfg["dnaSHA256"],
        },
    )
    assert qualified_inputs(tmp_path)[2] == cfg
    for n in files + ["clearance.json"]:
        f = tmp_path / n
        previous = f.read_bytes()
        f.write_bytes(previous + b" changed")
        with pytest.raises(ValueError):
            qualified_inputs(tmp_path)
        f.write_bytes(previous)
    save("contract.json", {"dnaSHA256": "other"})
    with pytest.raises(ValueError, match="DNA differ"):
        qualified_inputs(tmp_path)
    spec.pop("groom_contract")
    save("case.json", spec)
    with pytest.raises(ValueError, match="collision contract"):
        qualified_inputs(tmp_path)


def test_calibrated_base_with_small_neutral_optical_variants(authored):
    _, data = authored
    calibrated = {
        **MATERIAL,
        "baseColor": [0.0243, 0.0208, 0.0208],
        "melanin": 0.98,
        "melaninRedness": 0.0,
        "longitudinalRoughness": 0.21,
        "azimuthalRoughness": 0.255,
    }
    palette, ids = optical_palette(data, calibrated)
    assert palette[0][1] == calibrated
    for _, variant in palette[1:-1]:
        color = np.array(variant["baseColor"]) / calibrated["baseColor"]
        np.testing.assert_allclose(color, color[0], atol=1e-6)
        assert 0.85 < color[0] < 1.13
        assert abs(variant["melanin"] - calibrated["melanin"]) < 0.012
        assert variant["melaninRedness"] == 0
    for group in GROUPS[:-1]:
        np.testing.assert_array_equal(
            ids[group] == len(palette) - 1, data[group + "_silver"]
        )


def test_synthesis_fingerprints_revision_named_face_labels(tmp_path):
    from workbench.hair_author.geometry import FIT_VIEWS
    from workbench.hair_author.synthesis import sha, source_fingerprint

    name = "face-labels.afa3.npy"
    (tmp_path / "refs").mkdir()
    for view in FIT_VIEWS:
        for suffix in ("mask.png", "orientation.npy", "confidence.npy"):
            (tmp_path / "refs" / f"{view}_{suffix}").touch()
    (tmp_path / "cameras.json").touch()
    for filename in (
        "locks.json",
        "hairline_density.png",
        "parting.json",
        "scalp-flow-uv.npy",
        "geometry.npz",
        "appearance-calibration.json",
        "refinement-report.json",
        name,
    ):
        (tmp_path / filename).write_bytes(filename.encode())
    f = source_fingerprint(tmp_path, {"face_labels": name})
    assert f[name] == sha(tmp_path / name)
    assert "face-labels.npy" not in f
    with pytest.raises(ValueError, match="this authoring folder"):
        source_fingerprint(tmp_path, {"face_labels": "../face-labels.npy"})


def test_photo_boundary_biases_dense_core_inside_the_seen_hair():
    from workbench.hair_author.bundle_paths import BundleSupport

    guide = BundleSupport.__new__(BundleSupport)
    matrix = np.array([[1000.0, 0, 0, 32], [0, 1000.0, 0, 32]])
    camera = {"projection": matrix, "toward_camera": [0, 0, 1]}
    _, x = np.mgrid[:65, :65]
    signed = (x - 32) * 0.001
    guide.views = [
        (
            camera,
            matrix[:, :3],
            1000.0,
            signed,
            np.ones_like(signed),
            np.zeros_like(signed),
            [0, 0, 65, 65],
            np.zeros_like(signed),
        )
    ]
    p = np.column_stack((np.zeros(10), np.linspace(-0.01, 0.01, 10), np.zeros(10)))
    lateral = np.broadcast_to([1.0, 0, 0], p.shape)
    radial = np.broadcast_to([0.0, 0, 1], p.shape)
    delta, edge = guide.interior(
        p, lateral, radial, np.full(10, 0.010), np.full(10, 0.002)
    )
    assert np.all(delta[:, 0] > 0.007) and np.all(edge > 0.95)
    np.testing.assert_allclose(delta[:, 1:], 0)
    p[:, 2] = -0.005
    hidden, _ = guide.interior(
        p, lateral, radial, np.full(10, 0.01), np.full(10, 0.002)
    )
    np.testing.assert_allclose(hidden, 0)


def test_source_cross_sections_keep_actual_carrier_diameter_in_metres():
    from workbench.hair_author.bundle_paths import BundleSupport
    from workbench.hair_author.envelopes import directions

    y = np.linspace(0, 0.09, 36)
    ring = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    tube = np.stack(
        np.broadcast_arrays(
            0.006 + 0.002 * np.cos(ring)[None],
            y[:, None],
            0.006 + 0.0015 * np.sin(ring)[None],
        ),
        axis=-1,
    )
    corners = np.arange(tube.shape[0] * tube.shape[1]).reshape(tube.shape[:2])
    a, b, c, d = (
        corners[:-1],
        corners[1:],
        np.roll(corners[1:], -1, axis=1),
        np.roll(corners[:-1], -1, axis=1),
    )
    faces = np.concatenate(
        (
            np.stack((a, b, c), axis=-1).reshape(-1, 3),
            np.stack((a, c, d), axis=-1).reshape(-1, 3),
        )
    )
    triangles = tube.reshape(-1, 3)[faces]
    guide = BundleSupport.__new__(BundleSupport)
    guide.patches = {3: (triangles.mean(1), triangles)}
    guide.views = []
    p = np.column_stack(
        (np.zeros(20), np.linspace(0.001, 0.089, 20), np.full(20, 0.006))
    )
    lock = {
        "lock_id": 3,
        "role": "main",
        "points_m": p,
        "twist_rad": np.zeros(20),
        "width_mm": np.full(20, 50.0),
        "thickness_mm": np.full(20, 15.0),
    }
    tracks, _, _ = guide.sections(
        lock, np.array([0.0, 0.045, -0.06]), np.array([[-0.8, 0], [0, 0.3], [0.8, 0]])
    )
    lateral, radial = directions(p, np.array([0.0, 0.045, -0.06]))
    xyz = (
        p[:, None]
        + tracks[:, :, 0, None] * lateral[:, None]
        + tracks[:, :, 1, None] * radial[:, None]
    )
    middle = xyz[5:-4]
    assert middle[:, :, 0].min() >= 0.004 and middle[:, :, 0].max() <= 0.008
    assert np.max(np.ptp(middle[:, :, 0], axis=1)) < 0.0041


def test_crossing_between_seated_stations_routes_around_raised_fold(tmp_path):
    from workbench.hair_author.synthesis import seat_native_profiles
    from workbench.strand_clearance import Probe, check

    floor = np.array(
        [[-0.04, -0.03, 0], [0.04, -0.03, 0], [0.04, 0.03, 0], [-0.04, 0.03, 0]]
    )
    # A closed 2-mm-wide ridge represents a pinna. Both chord endpoints start
    # outside the ridge, while its centre passes entirely through it.
    base = np.array(
        [[-0.001, -0.02, 0], [0.001, -0.02, 0], [0.001, 0.02, 0], [-0.001, 0.02, 0]]
    )
    xyz = np.vstack((floor, base, base + [0, 0, 0.012])).astype("f4")
    sides = [[0, 1, 2], [0, 2, 3], [8, 9, 10], [8, 10, 11]]
    for i in range(4):
        a, b = 4 + i, 4 + (i + 1) % 4
        sides.extend(([a, b, b + 4], [a, b + 4, a + 4]))
    tri = np.array(sides, "i4")
    p = np.array(
        [
            [
                [-0.036, 0, 0],
                [-0.026, 0, 0.004],
                [-0.014, 0, 0.004],
                [0.014, 0, 0.004],
                [0.024, 0, 0.004],
                [0.032, 0, 0.004],
            ]
        ],
        "f4",
    )
    rad = np.linspace(40e-6, 2e-6, 6, dtype="f4")[None]
    host = np.array([1], "u4")
    probe = Probe(tmp_path)
    assert check(probe, p, rad, host, xyz, tri)[0].any()
    data = {}
    for g in ("HairMain", "Guides"):
        data[g] = p.copy()
        data[g + "_radius"] = rad
        data[g + "_host"] = host
        data[g + "_layer"] = np.ones(1, "u1")
    seat_native_profiles(
        data, {"xyz": xyz, "triangles": tri}, probe, np.array([0, 0, -0.15])
    )
    np.testing.assert_array_equal(data["HairMain"][:, 0], p[:, 0])
    assert not check(probe, data["HairMain"], rad, host, xyz, tri)[0].any()

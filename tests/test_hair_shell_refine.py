"""Analytic solids and known ordered 3D shafts, all in metres. No external assets."""

import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from workbench import cli, strand_binding
from workbench.hair_author.hair_refine_4view import VIEWS, Layout, Splatter, refine
from workbench.hair_author.hair_shell import Solid, certify, from_shell
from workbench.mesh_untangle import MeshData
from workbench.strand_binding import GROUPS, rooted


def slab(xs, ys, roof, floor, width=lambda y: 1):
    x, y = np.meshgrid(xs, ys, indexing="ij")
    x = x * width(y)
    n, m = x.shape
    surface = np.stack(np.broadcast_arrays(x, y, roof(x, y)), axis=-1).reshape(-1, 3)
    bottom = surface.copy()
    bottom[:, 2] = floor
    top = []
    side = []
    for i in range(n - 1):
        for j in range(m - 1):
            a = i * m + j
            top.extend(((a, a + m, a + m + 1), (a, a + m + 1, a + 1)))
    ids = np.arange(n * m).reshape(n, m)
    rim = np.r_[ids[:, 0], ids[-1, 1:], ids[-2::-1, -1], ids[0, -2:0:-1]]
    for a, b in zip(rim, np.roll(rim, -1), strict=True):
        side.extend(((a, a + n * m, b + n * m), (a, b + n * m, b)))
    faces = np.vstack((top, np.array(top)[:, ::-1] + n * m, side))
    return MeshData("Solid", np.vstack((surface, bottom)).astype("f4"), faces)


def scalp():
    # Cranial cap, lateral ear obstacles and a lower neck. All included in clearance.
    head = slab(
        np.linspace(-0.05, 0.05, 7),
        np.linspace(-0.04, 0.04, 7),
        lambda x, y: 0 * x,
        -0.022,
    )
    ear = slab([0.051, 0.058], [-0.012, 0.012], lambda x, y: 0 * x + 0.006, -0.015)
    neck = slab([-0.023, 0.023], [0.041, 0.054], lambda x, y: 0 * x - 0.012, -0.045)
    parts = [head, ear, neck]
    xyz = np.vstack([p.vertices for p in parts])
    faces = np.vstack(
        [p.faces + sum(len(m.vertices) for m in parts[:i]) for i, p in enumerate(parts)]
    )
    tri = xyz[faces]
    mask = (tri[:, :, 2] == 0).all(1) & (tri.mean(1)[:, 1] > -0.031)
    return {
        "xyz": xyz,
        "triangles": faces,
        "uv": (tri[:, :, :2] / 0.2 + 0.5).astype("f4"),
        "scalp_mask": mask,
    }


def parted():
    def roof(x, y):
        return 0.021 - 0.010 * np.exp(-((x / 0.012) ** 2)) - 1.7 * x * x

    return slab(
        np.linspace(-0.045, 0.045, 19), np.linspace(-0.034, 0.035, 9), roof, -0.004
    )


def compact_config(counts):
    return {
        "dnaSHA256": "0" * 64,
        "lod": [{"fraction": 1}],
        "simulation": {"substeps": 4},
        "collisionCapsules": [
            {"joint": "head", "a": [0, 0, 0], "b": [0, 0.01, 0], "radius_m": 0.005}
        ],
        "physicalLayers": [
            {"id": i, "name": n, "mesh": n, "curves": counts[i]}
            for i, n in enumerate(GROUPS[:-1])
        ],
    }


def test_parted_shell_and_native_round_trip(tmp_path):
    rest, shell = scalp(), parted()
    counts = (128, 9, 9, 16)
    src = tmp_path / "rest.npz"
    np.savez(src, **rest)
    layer = tmp_path / "layer.npz"
    np.savez(layer, xyz=shell.vertices, triangles=shell.faces)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(compact_config(counts)))
    dest = tmp_path / "arm"
    args = cli.parser().parse_args(
        [
            "hair-from-shell",
            str(src),
            str(config),
            str(dest),
            str(layer),
            "--counts",
            *map(str, counts),
            "--resolution",
            "44",
            "--points",
            "16",
        ]
    )
    result = cli.execute(args)
    assert result["validation"]["passed"]
    shell_solid = Solid(shell)
    with np.load(dest / "bound.npz") as data:
        for n in GROUPS:
            p = data[n]
            assert rest["scalp_mask"][data[n + "_host"]].all()
            assert shell_solid.contains(p[:, 0]).all()
            np.testing.assert_array_equal(
                p[:, 0],
                rooted(
                    rest["xyz"], rest["triangles"], data[n + "_host"], data[n + "_bind"]
                ).astype("f4"),
            )
            assert result["validation"]["groups"][n]["maxRestRootErrorMm"] == 0.0
        p = data["HairMain"]
        for sign in (-1, 1):
            roots = p[:, 0, 0] * sign
            selected = (roots > 0.005) & (roots < 0.027) & (abs(p[:, 0, 1]) < 0.021)
            # Measure hidden shafts entirely below 70% of the local sculpted roof at mid-arc.
            mid = p[:, 8]
            roof = (
                0.021
                - 0.010 * np.exp(-((mid[:, 0] / 0.012) ** 2))
                - 1.7 * mid[:, 0] ** 2
            )
            hidden = selected & (mid[:, 2] < 0.70 * roof)
            assert hidden.sum() >= 3
            assert np.median(sign * (p[hidden, 8, 0] - p[hidden, 0, 0])) > 0.003
    report = json.loads((dest / "authoring.json").read_text())
    assert report["layers"][0]["part_vertices"] > 0
    assert all(s["affected_strands"] == 0 for s in report["clearance"].values())


def test_ponytail_neck_convergence():
    rest = scalp()
    centres = rest["xyz"][rest["triangles"]].mean(1)
    rest["scalp_mask"] &= centres[:, 1] < -0.012
    shell = slab(
        np.linspace(-0.042, 0.042, 11),
        np.linspace(-0.032, 0.084, 21),
        lambda x, y: 0.026 - 0.13 * (y + 0.032) - 0.8 * x * x,
        -0.003,
        lambda y: 1 - 0.73 * np.clip((y - 0.003) / 0.047, 0, 1),
    )
    data, _ = from_shell(rest, [shell], counts=(80, 5, 5, 12), resolution=48, points=20)
    p = data["HairMain"]
    through = p[:, -1, 1] > 0.051
    assert through.sum() >= 5
    # Same follicles followed to the neck, not two unrelated cross sections.
    assert np.mean(abs(p[through, -1, 0])) < 0.85 * np.mean(abs(p[through, 0, 0]))


def known_strands(rest):
    rng = np.random.default_rng(75)
    groups = {}
    for n, count in zip(GROUPS, (22, 4, 4, 5), strict=True):
        t = np.linspace(0, 1, 16)[None, :]
        base = rng.uniform([-0.033, -0.028], [0.033, 0.029], (count, 2))
        side = np.where(base[:, 0:1] < 0, -1, 1)
        x = base[:, 0:1] + side * (0.005 * t + 0.012 * t * t)
        y = base[:, 1:2] + (0.009 + base[:, 0:1] * 0.2) * t * t
        z = (0.023 + 0.006 * rng.random((count, 1))) * t + 0.004 * np.sin(np.pi * t)
        groups[n] = np.stack((x, y, z), axis=2).astype("f4")
    return strand_binding.bind_groups(groups, rest)[0]


def observations(data, rest):
    head = Solid(MeshData("Head", rest["xyz"], rest["triangles"]))
    layout = Layout(data)
    views = {}
    for name, toward in zip(
        VIEWS, ([0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0]), strict=True
    ):
        u = np.cross([0, 0, 1], toward)
        camera = {
            "projection": np.c_[np.vstack((u, [0, 0, -1])) * 650, [39, 33]].tolist(),
            "toward_camera": toward,
        }
        alpha, axial, _ = Splatter(camera, (44, 80), head).forward(
            layout.xyz, layout.ends
        )
        views[name] = {
            "camera": camera,
            "alpha": alpha,
            "axial": axial,
            "confidence": np.ones_like(alpha),
        }
    return views


def errors(data, truth):
    a, b = [
        np.concatenate([g[n][:, 1:].reshape(-1, 3) for n in GROUPS[:-1]])
        for g in (data, truth)
    ]
    return np.mean(np.linalg.norm(a - b, axis=1)), 0.5 * (
        cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()
    )


def test_four_views_recover_length_and_bend():
    rest = scalp()
    truth = known_strands(rest)
    initial = dict(truth)
    t = np.linspace(0, 1, 16)[:, None]
    for n in GROUPS:
        p = truth[n]
        initial[n] = (
            p[:, 0:1] + 0.84 * (p - p[:, 0:1]) + t**2 * [0.004, -0.004, 0]
        ).astype("f4")
    views = observations(truth, rest)
    fit, report = refine(initial, rest, views, iterations=36, seconds=60, grid_size=3)
    before, after = [errors(g, truth) for g in (initial, fit)]
    assert np.all(np.array(after) < 0.86 * np.array(before)), (before, after)
    start, end = report["initial"], report["final"]
    for term in ("silhouette", "orientation", "coverage"):
        assert sum(v[term] for v in end["views"].values()) < sum(
            v[term] for v in start["views"].values()
        )
    for n in GROUPS:
        np.testing.assert_array_equal(fit[n][:, 0], truth[n][:, 0])
    assert report["root_max_mm"] == 0
    assert all(
        s["affected_strands"] == 0 for s in certify(fit, rest, repair=False).values()
    )


def test_crown_requires_spiral_handedness():
    from workbench.hair_author.hair_shell import crown_centres

    x, y = np.mgrid[-0.03:0.0301:0.001, -0.03:0.0301:0.001]
    xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    angle = np.arctan2(xyz[:, 1], xyz[:, 0]) + 0.57
    axis = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(angle))))
    eligible = np.ones(len(xyz), dtype=bool)
    seeds = crown_centres(xyz, axis, eligible, 0.002)
    assert len(seeds) and np.max(np.linalg.norm(xyz[seeds], axis=1)) < 0.009
    assert not len(
        crown_centres(xyz, np.broadcast_to([1.0, 0, 0], xyz.shape), eligible, 0.002)
    )


@pytest.mark.parametrize("physical_width", [False, True])
def test_occluded_orientation_and_raster_adjoint(physical_width):
    rest = scalp()
    head = Solid(MeshData("Head", rest["xyz"], rest["triangles"]))
    camera = {
        "projection": [[800, 0, 0, 20.3], [0, 0, -800, 41.4]],
        "toward_camera": [0, -1, 0],
    }
    raster = Splatter(camera, (48, 48), head)
    # Crossing fibres. A horizontal front shaft covers a vertical back shaft.
    xyz = np.array(
        [
            [-0.015, -0.01, 0.025],
            [0.015, -0.01, 0.025],
            [0.0, 0.01, 0.010],
            [0.0, 0.01, 0.0413],
        ]
    )
    ends = np.array([0, 2])
    if physical_width:
        raster.diameter = np.array([0.18, 0.17, 0.12, 0.1])
    alpha, axis, state = raster.forward(xyz, ends)
    assert axis[21, 20, 0] > 0.99
    swapped = xyz.copy()
    swapped[:, 1] *= -1
    assert raster.forward(swapped, ends)[1][21, 20, 0] < -0.99
    buried = xyz.copy()
    buried[:, 2] = -0.005
    assert not raster.forward(buried, ends)[0].any()
    rng = np.random.default_rng(180)
    da = rng.normal(size=alpha.shape)
    do = rng.normal(size=axis.shape) * (alpha > 0.05)[..., None]
    delta = rng.normal(size=xyz.shape) * 0.0002
    # Stay inside a single quadrature cell for this directional derivative.
    xyz[1, 0] += 0.00016
    alpha, axis, state = raster.forward(xyz, ends)
    actual = np.sum(raster.backward(state, alpha, axis, da, do) * delta)

    def value(points):
        a, o, _ = raster.forward(points, ends)
        return np.sum(a * da) + np.sum(o * do)

    eps = 1e-4
    finite = (value(xyz + eps * delta) - value(xyz - eps * delta)) / (2 * eps)
    assert actual == pytest.approx(finite, abs=1e-6, rel=1e-4)


@pytest.mark.parametrize(
    "obstacle", [[0, 0, -0.01], [0.055, 0, 0.001], [0, 0.048, -0.02]]
)
def test_analytic_clearance_rejects_skull_ear_and_neck(obstacle):
    rest = scalp()
    # This intentionally remote domain cannot supply native collision evidence.
    rest.update(exterior_xyz=rest["xyz"] + 1, exterior_triangles=rest["triangles"])
    data = known_strands(rest)
    data["Guides"][0, -1] = obstacle
    with pytest.raises(ValueError, match="swept clearance"):
        certify(data, rest, repair=False)


def test_four_view_cli_uses_fields_and_commits_validated_output(tmp_path):
    from PIL import Image

    rest = scalp()
    groom = known_strands(rest)
    np.savez(tmp_path / "rest.npz", **rest)
    np.savez(tmp_path / "bound.npz", **groom)
    config = compact_config([len(groom[n]) for n in GROUPS])
    (tmp_path / "config.json").write_text(json.dumps(config))
    spec = {}
    for name, view in observations(groom, rest).items():
        Image.fromarray(np.rint(255 * view["alpha"]).astype("u1")).save(
            tmp_path / (name + ".png")
        )
        angle = 0.5 * np.arctan2(view["axial"][..., 1], view["axial"][..., 0])
        np.savez(tmp_path / (name + ".npz"), angle=angle, confidence=view["confidence"])
        spec[name] = {
            "camera": view["camera"],
            "alpha": name + ".png",
            "field": name + ".npz",
        }
    # One raw RGB view takes the repository's Gabor path.
    spec["front"].pop("field")
    spec["front"].update(rgb="front.png", head_width_px=65)
    (tmp_path / "views.json").write_text(json.dumps(spec))
    args = cli.parser().parse_args(
        [
            "hair-refine-4view",
            str(tmp_path / "rest.npz"),
            str(tmp_path / "config.json"),
            str(tmp_path / "fit"),
            str(tmp_path / "bound.npz"),
            str(tmp_path / "views.json"),
            "--iterations",
            "2",
            "--seconds",
            "10",
        ]
    )
    assert cli.execute(args)["validation"]["passed"]
    receipt = json.loads((tmp_path / "fit/authoring.json").read_text())
    assert set(receipt["final"]["views"]) == set(VIEWS)
    assert receipt["root_max_mm"] == 0.0
    from workbench import strand_validate

    portable = tmp_path / "fit/rtxcr/HairMain.gltf"
    doc = json.loads(portable.read_text())
    assert doc["asset"]["extras"]["dnaSHA256"] == config["dnaSHA256"]
    doc["asset"]["extras"]["dnaSHA256"] = "1" * 64
    portable.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="RTXCR head provenance mismatch"):
        strand_validate.validate(tmp_path / "fit", rest)

    with pytest.raises(ValueError, match="new groom output directory"):
        cli.execute(args)


def test_overlapping_shells_retain_independent_guide_families():
    rest, bang = scalp(), parted()
    back = MeshData(
        "Fall", bang.vertices * np.array([0.8, 1, 1.45]) + [0, 0.013, 0], bang.faces
    )
    data, receipt = from_shell(
        rest, [bang, back], counts=(64, 8, 8, 12), resolution=38, points=16
    )
    assert len(receipt["layers"]) == 2
    for n in GROUPS[:-1]:
        layer = data[n + "_layer"]
        assert set(layer) == {0, 1}
        assert np.all(data["Guides_layer"][data[n + "_guides"]] == layer[:, None])
        for i, mesh in enumerate((bang, back)):
            assert Solid(mesh).contains(data[n][layer == i].reshape(-1, 3)).all()


def test_calibrated_sculpt_registration_handles_recentered_studio_export():
    from workbench.hair_author.clay_cage import register

    target = np.array(list(np.ndindex(2, 2, 2)), dtype=float) * [0.06, 0.08, 0.1]
    source = target * 12 + [2.0, -4.0, 3.0]
    cameras, masks = {}, {}
    for name, screen in (("front", 0), ("left", 1)):
        matrix = np.eye(3)[[screen, 2]] * 1000
        cameras[name] = {"projection": np.c_[matrix, [10, 10]]}
        xy = target @ matrix.T + 10
        mask = np.zeros((128, 128), dtype=bool)
        right, bottom = np.rint(xy.max(0)).astype(int)
        mask[10 : bottom + 1, 10 : right + 1] = True
        masks[name] = mask
    fitted, receipt = register(source, cameras, masks)
    np.testing.assert_allclose(fitted, target, atol=1e-6)
    assert receipt["scale"] == pytest.approx(1 / 12, abs=1e-6)


def test_front_and_nape_follow_native_head_basis():
    from workbench.hair_author.hair_shell import blue_roots

    rng = np.random.default_rng(141)
    pool = rng.random((300, 7))
    for name, front in (("BabyHairFront", True), ("BabyHairBack", False)):
        ids = blue_roots(pool, 20, 1, name, rng, anterior=(1, 0, 0))
        assert np.all((pool[ids, 0] >= np.median(pool[:, 0])) == front)


def test_carved_sculpt_becomes_closed_volume():
    pytest.importorskip("skimage")
    from workbench.hair_author.clay_cage import close_hair_volume
    from workbench.hair_author.hair_shell import audited_solid

    bust = slab(
        np.linspace(-0.025, 0.025, 6),
        np.linspace(-0.025, 0.025, 6),
        lambda x, y: 0 * x + 0.025,
        -0.025,
    )
    v, f, receipt = close_hair_volume(
        bust.vertices, bust.faces, bust.vertices[:, 2] > 0, 0.002
    )
    mesh = audited_solid(MeshData("Sculpt", v, f))
    assert mesh.contains(np.array([[0, 0, 0.012], [0, 0, -0.020]])).tolist() == [
        True,
        False,
    ]
    assert receipt["retained_voxels"] > 0


def test_closed_domain_is_optional_but_requires_both_arrays():
    from workbench.hair_author.hair_shell import domain_head

    rest = scalp()
    rest["exterior_xyz"] = rest["xyz"] + 1
    with pytest.raises(ValueError, match="both exterior"):
        domain_head(rest)
    rest["exterior_triangles"] = rest["triangles"]
    solid = domain_head(rest)
    assert solid.contains(np.array([[1, 1, 0.99], [0, 0, -0.01]])).tolist() == [
        True,
        False,
    ]


def test_resampled_chord_stops_before_concave_exit():
    from workbench.hair_author.hair_shell import stop_at_shell_exit

    mesh = parted()
    solid = Solid(mesh)
    endpoints = np.array([[-0.02, 0, 0.016], [0.02, 0, 0.016]], dtype="f4")
    assert solid.contains(endpoints).all()
    curve = endpoints[None].copy()
    assert stop_at_shell_exit(curve, solid) == 1
    assert not strand_binding.contacts(curve, mesh.vertices, mesh.faces).any()
    np.testing.assert_array_equal(curve[0, 0], endpoints[0])
    assert curve[0, 0, 0] < curve[0, 1, 0] < 0


@pytest.mark.parametrize("force_grazing", [False, True])
def test_curved_lock_survives_grazing_the_outer_surface(force_grazing):
    from workbench.hair_author.hair_shell import FlowVolume, trace

    # A circular lock swept through a quarter turn. Its roof is low enough for
    # the launch normal to hit it within the first few millimetres.
    theta = np.linspace(0, 1.25, 50)
    sections = np.array(
        [(0.080, -0.003), (0.092, -0.003), (0.092, 0.007), (0.080, 0.007)]
    )
    vertices = np.stack(
        [
            np.c_[r * np.cos(theta), r * np.sin(theta), np.full(len(theta), z)]
            for r, z in sections
        ],
        axis=1,
    ).reshape(-1, 3)
    faces = []
    for i in range(len(theta) - 1):
        for j in range(4):
            a, b = i * 4 + j, i * 4 + (j + 1) % 4
            faces.extend(((a, a + 4, b + 4), (a, b + 4, b)))
    last = 4 * (len(theta) - 1)
    faces.extend(
        ((0, 1, 2), (0, 2, 3), (last, last + 2, last + 1), (last, last + 3, last + 2))
    )
    shell = Solid(MeshData("Curved lock", vertices, np.asarray(faces)))
    scalp_mesh = slab([-0.1, 0.1], [-0.1, 0.1], lambda x, y: 0 * x, -0.02)
    head = Solid(scalp_mesh)
    roots = np.array([[0.086 * np.cos(0.03), 0.086 * np.sin(0.03), 0]])
    flow = FlowVolume(shell, head, roots, 80)
    if force_grazing:
        # Isolate transport from field estimation using the known sculpt tangent
        # with an outward component that would cross the roof without projection.
        xyz = (
            flow.origin
            + np.moveaxis(np.indices(flow.field.shape[:3]), 0, -1) * flow.pitch
        )
        angle = np.arctan2(xyz[..., 1], xyz[..., 0])
        flow.field = np.stack(
            (-np.sin(angle), np.cos(angle), np.full_like(angle, 0.45)), axis=-1
        )
    p = trace(
        flow,
        head,
        np.c_[roots, [[0, 0, 1]], [[1]]],
        32,
        np.random.default_rng(33),
        "Guides",
    )[0]
    angles = np.arctan2(p[:, 1], p[:, 0])
    # Infer longitudinal progress from the known arc parameter, so backtracking
    # or motion around the lock cross section cannot inflate the scored length.
    target = (theta[-1] - angles[0]) * 0.086
    assert (angles[-1] - angles[0]) * 0.086 > 0.8 * target
    directions = np.diff(p, axis=0)
    mid = (angles[:-1] + angles[1:]) * 0.5
    tangents = np.c_[-np.sin(mid), np.cos(mid), np.zeros_like(mid)]
    moving = (angles[:-1] > 0.12) & (angles[:-1] < theta[-1] - 0.08)
    cosine = np.sum(directions * tangents, axis=1) / np.maximum(
        np.linalg.norm(directions, axis=1), 1e-12
    )
    assert np.degrees(np.arccos(cosine[moving].clip(-1, 1))).mean() < 15
    assert shell.contains(p).all()


def test_projected_native_step_preserves_unaffected_fibres_and_roots():
    from workbench.hair_author.hair_refine_4view import project_native_step
    from workbench.hair_author.hair_shell import clearance_probe, collision_mesh

    rest = scalp()
    data = known_strands(rest)
    original = data["HairMain"]
    proposed = original.copy()
    proposed[1:, -1, 2] += 0.004
    proposed[0, -1, 2] = -0.002
    expected = proposed.copy()
    count = project_native_step(
        proposed,
        original,
        data["HairMain_radius"],
        data["HairMain_host"],
        collision_mesh(rest),
        clearance_probe(),
    )
    assert count == 1
    np.testing.assert_array_equal(proposed[1:], expected[1:])
    np.testing.assert_array_equal(proposed[:, 0], original[:, 0])
    data["HairMain"] = proposed
    certify(data, rest, repair=False)


def test_margin_completion_covers_missing_native_hairline():
    pytest.importorskip("skimage")
    from workbench.hair_author.hair_shell import complete_scalp_margin

    rest = scalp()
    cam = {
        "projection": [[1000, 0, 0, 64], [0, 1000, 0, 64]],
        "toward_camera": [0, 0, 1],
    }
    mask = np.zeros((128, 128), bool)
    mask[48:80, 24:103] = True
    observations = {"overhead": {"camera": cam, "alpha": mask}}
    shell = slab([-0.025, 0.025], [-0.025, 0.025], lambda x, y: 0 * x + 0.01, -0.004)
    _, receipt = complete_scalp_margin(shell, rest, observations, 0.0015)
    assert receipt["before"]["overhead"]["exposed_percent"] > 20
    assert receipt["after"]["overhead"]["exposed_percent"] <= 2
    assert receipt["completed_faces"] > 0


def test_fixed_station_resampling_preserves_a_tip_across_a_concave_fold():
    from workbench.hair_author.hair_shell import sample_lock_paths

    shell = Solid(parted())
    x = np.linspace(-0.02, 0.02, 121)
    surface_x = np.linspace(-0.045, 0.045, 19)
    surface_z = 0.021 - 0.010 * np.exp(-((surface_x / 0.012) ** 2)) - 1.7 * surface_x**2
    roof = np.interp(x, surface_x, surface_z) - 0.000025
    dense = np.stack((x, x * 0, roof), axis=-1)[None]
    assert not strand_binding.contacts(dense, shell.v, shell.t).any()
    from workbench.hair_author.edits import resample

    assert strand_binding.contacts(resample(dense[0], 12)[None], shell.v, shell.t).any()
    sampled = sample_lock_paths(dense, 12, shell)
    np.testing.assert_array_equal(sampled[:, [0, -1]], dense[:, [0, -1]].astype("f4"))
    assert not strand_binding.contacts(sampled, shell.v, shell.t).any()


def test_registered_length_reference_uses_local_arc_and_excludes_intercurve_gaps():
    from workbench.hair_author.hair_shell import LockLengths

    x = np.r_[np.arange(5), np.arange(10, 15)]
    roots = np.c_[x, x * 0, x * 0]
    tips = roots.astype(float)
    tips[:, 2] = np.where(x < 5, 0.06, 0.12)
    ref = LockLengths(np.stack((roots, tips), axis=1).reshape(-1, 3), np.full(10, 2))
    np.testing.assert_allclose(ref.at(roots[[0, -1]]), [0.06, 0.12])


def test_visible_gabor_axes_steer_crown_field_without_sign_cancellation():
    from workbench.hair_author.hair_shell import fused_tangents

    shell = Solid(parted())
    xyz = np.array([[0.0, 0, 0.011]])
    norm = np.array([[0.0, 0, 1.0]])
    cam = {"projection": [[800, 0, 0, 30], [0, 800, 0, 30]], "toward_camera": [0, 0, 1]}
    angle = np.pi / 4
    target = {
        "camera": cam,
        "alpha": np.ones((60, 60)),
        "confidence": np.ones((60, 60)),
        "axial": np.broadcast_to([np.cos(2 * angle), np.sin(2 * angle)], (60, 60, 2)),
    }
    anchor = np.array([[1.0, 0, 0]])
    fused = fused_tangents(xyz, norm, anchor, {"top": target}, [-1, 0, 0], shell)[0]
    assert np.dot(fused, [np.cos(angle), np.sin(angle), 0]) > 0.97
    hidden = dict(target, confidence=np.zeros((60, 60)))
    np.testing.assert_allclose(
        fused_tangents(xyz, norm, anchor, {"top": hidden}, [-1, 0, 0], shell), anchor
    )


def test_direct_guide_fit_reduces_known_independent_bends():
    from workbench.hair_author.hair_refine_4view import refine_guides

    rest = scalp()
    data = known_strands(rest)
    guides = {
        key.replace("HairMain", "Guides"): v.copy()
        for key, v in data.items()
        if key.startswith("HairMain")
    }
    p = guides["Guides"]
    p[:, 0] = rooted(
        rest["xyz"], rest["triangles"], guides["Guides_host"], guides["Guides_bind"]
    )
    truth = p.copy()
    t = np.linspace(0, 1, p.shape[1])
    truth[:, :, 0] += np.sign(p[:, :1, 1]) * 0.006 * t**2
    views = observations(data, rest)
    mesh = Solid(MeshData("Head", rest["xyz"], rest["triangles"]))
    ends = (np.arange(len(p))[:, None] * len(t) + np.arange(len(t) - 1)).ravel()
    for view in views.values():
        view["alpha"], view["axial"], _ = Splatter(
            view["camera"], view["alpha"].shape, mesh
        ).forward(truth.reshape(-1, 3), ends)
    result, report = refine_guides(guides, rest, views, iterations=24, seconds=40)
    assert report["best_loss"] < report["history"][0]["loss"]
    assert np.linalg.norm(result["Guides"] - truth) < np.linalg.norm(p - truth)
    np.testing.assert_array_equal(result["Guides"][:, :2], p[:, :2])


def test_layered_nodes_evaluate_and_react_to_clump_controls(tmp_path):
    from workbench.blender import executable
    from workbench.strand_blender import synthesize_guides
    from workbench.trials import run_native

    try:
        executable()
    except ValueError:
        pytest.skip("Blender is unavailable")
    rest = scalp()
    rest["anterior"] = np.array([0, -1.0, 0])
    data = known_strands(rest)
    guides = {key: v for key, v in data.items() if key.startswith("Guides")}
    np.savez(tmp_path / "rest.npz", **rest)
    synthesize_guides(tmp_path, tmp_path / "rest.npz", guides, counts=(64, 32, 6, 6))
    with np.load(tmp_path / "groups.npz") as f:
        assert f["HairMain"].shape == (96, 16, 3)
        assert f["HairMain_layer"].sum() == 32
        assert np.all(
            (f["HairMain_radius"][:, 0] >= 59.99e-6)
            & (f["HairMain_radius"][:, 0] <= 65.01e-6)
        )
        assert np.all(
            (f["HairMain_radius"][:, -1] >= 17.99e-6)
            & (f["HairMain_radius"][:, -1] <= 24.01e-6)
        )
        assert len(f["BabyHairFront"]) == len(f["BabyHairBack"]) == 6
    # Check the dependency graph after reopening and disabling the clump field.
    expr = """
import bpy, numpy as np
main=next(o for o in bpy.context.scene.objects if o.modifiers and o.type=="CURVES")
roots=next(o for o in bpy.context.scene.objects if o.type=="MESH" and o.data.attributes.get("strength"))
def positions():
    bpy.context.view_layer.update()
    curves=main.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    p=np.empty(len(curves.points)*3,"f4")
    curves.position_data.foreach_get("vector",p)
    return p.reshape(-1,16,3)
before=positions()
roots.data.attributes["strength"].data.foreach_set("value",np.zeros(len(roots.data.vertices),"f4"))
roots.data.update()
after=positions()
assert np.array_equal(before[:,0],after[:,0])
assert np.linalg.norm(before[:,6:12]-after[:,6:12],axis=2).max()>0.0001
"""
    run_native(tmp_path / "editable-strands.blend", expr, threads=2, timeout=60)


def test_visible_guide_direction_gradient_and_axial_sign():
    from types import SimpleNamespace

    from workbench.hair_author.hair_refine_4view import projected_guide_direction

    matrix = np.eye(2, 4)
    view = {
        "alpha": np.ones((12, 12)),
        "confidence": np.ones((12, 12)),
        "axial": np.broadcast_to((1.0, 0.0), (12, 12, 2)),
    }
    cam = SimpleNamespace(
        matrix=matrix,
        camera={"projection": matrix},
        shape=(12, 12),
        toward=np.array([0.0, 0.0, 1.0]),
        head_z=np.zeros(144),
        depth_band=0.01,
    )
    p = np.array([[[1.0, 1.0, 1.0], [3.0, 2.0, 1.0], [5.0, 5.0, 1.0]]])
    cost, grad = projected_guide_direction(p, cam, view)
    assert 0 < cost < 1
    assert projected_guide_direction(p[:, ::-1], cam, view)[0] == pytest.approx(cost)
    delta = np.zeros_like(p)
    delta[0, 1, 0] = 1e-5
    plus = projected_guide_direction(p + delta, cam, view)[0]
    minus = projected_guide_direction(p - delta, cam, view)[0]
    assert (plus - minus) / 2e-5 == pytest.approx(grad[0, 1, 0], abs=1e-7)
    cam.head_z[:] = 2.0
    cost, grad = projected_guide_direction(p, cam, view)
    assert cost == 0
    assert not grad.any()


def test_optical_underfill_redistributes_only_its_fixed_follicle_budget():
    from workbench.strand_blender import plant_guide_layers, underfill_density

    rest = scalp()
    rest["anterior"] = np.array([0.0, -1.0, 0.0])
    strands = known_strands(rest)
    guides = strands["Guides"]
    camera = {
        "toward_camera": [0, 0, 1],
        "projection": [[800, 0, 0, 50], [0, 800, 0, 45]],
    }
    target = np.ones((90, 100))
    matte = target.copy()
    matte[:, :42] = 0
    density = underfill_density(
        rest, {"top": {"camera": camera, "alpha": target}}, {"top": matte}
    )
    counts = (150, 600, 8, 8)
    uniform = plant_guide_layers(rest, guides, counts=counts)
    adapted = plant_guide_layers(rest, guides, counts=counts, density=density)
    under = uniform["underfill"]
    np.testing.assert_array_equal(adapted["roots"][~under], uniform["roots"][~under])
    assert (
        np.mean(adapted["roots"][under, 0] < -0.008)
        > np.mean(uniform["roots"][under, 0] < -0.008) + 0.20
    )


def test_matched_contours_preserve_guides_and_reject_another_native_binding():
    from workbench.hair_author.hair_refine_4view import fit_measured_contours

    rest = scalp()
    data = known_strands(rest)
    guides = {k: v.copy() for k, v in data.items() if k.startswith("Guides")}
    guides["Guides"][:, 0] = rooted(
        rest["xyz"], rest["triangles"], guides["Guides_host"], guides["Guides_bind"]
    )
    views = observations(data, rest)
    mattes = {}
    for name, v in views.items():
        matte = np.zeros_like(v["alpha"])
        matte[8:-8, 8:-8] = 1
        v["alpha"] = mattes[name] = matte
    result, receipt = fit_measured_contours(guides, rest, views, mattes)
    np.testing.assert_array_equal(result["Guides"], guides["Guides"])
    assert receipt["max_station_shift_mm"] == 0
    guides["Guides"][:, 0, 0] += 0.01
    with pytest.raises(ValueError, match="binding"):
        fit_measured_contours(guides, rest, views, mattes)


def test_pixel_replant_keeps_other_layers_and_stays_inside_native_cap():
    from workbench.strand_binding import Surface
    from workbench.strand_blender import plant_guide_layers, replant_exposed_underfill

    rest = scalp()
    rest["anterior"] = np.array([0.0, -1.0, 0.0])
    g = known_strands(rest)["Guides"]
    planted = plant_guide_layers(rest, g, counts=(80, 150, 4, 4))
    cam = {"toward_camera": [0, 0, 1], "projection": [[800, 0, 0, 50], [0, 800, 0, 45]]}
    opacity = np.ones((90, 100))
    opacity[15:45, 24:46] = 0
    obs = [(cam, opacity, np.ones_like(opacity, bool), [0, 0, 100, 90])]
    edited, count = replant_exposed_underfill(rest, planted, obs)
    moved = np.any(planted["roots"] != edited["roots"], axis=1)
    assert count == moved.sum() == 50
    assert np.all(planted["underfill"][moved])
    assert not np.shares_memory(planted["roots"], edited["roots"])
    hosts, _, _ = Surface(rest["xyz"], rest["triangles"]).nearest(
        edited["roots"][moved]
    )
    assert rest["scalp_mask"][hosts].all()
    np.testing.assert_array_equal(edited["guides"], planted["guides"])
    expanded, added = replant_exposed_underfill(rest, planted, obs, extra=12)
    assert added == 12
    for key in ("roots", "micro", "child_group", "wave_axis", "wave_phase"):
        np.testing.assert_array_equal(expanded[key][:-12], planted[key])
    assert expanded["underfill"][-12:].all()
    assert len(expanded["guides"]) == len(g)
    fringe, count = replant_exposed_underfill(rest, planted, obs, feather_front=True)
    changed = np.linalg.norm(fringe["fringe_launch"], axis=1) > 0
    assert changed.sum() == count == 2
    assert np.all(planted["render_group"][changed] == 1)
    np.testing.assert_allclose(
        np.linalg.norm(fringe["fringe_launch"][changed], axis=1), 1, atol=1e-6
    )
    np.testing.assert_array_equal(fringe["roots"][~changed], planted["roots"][~changed])

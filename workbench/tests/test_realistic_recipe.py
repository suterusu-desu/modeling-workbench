import asyncio
import json

import numpy as np
import pytest
from PIL import Image

from workbench.metahuman import pipeline
from workbench.metahuman.bound_hair import material
from workbench.metahuman.cage_groom import fiber_vertices
from workbench.metahuman.hair_trial import gate
from workbench.metahuman.strand_export import surface_bindings


def test_shear_follows_deformed_edges_and_retains_normal_distance():
    xyz = np.array([[0.0, 0, 0], [2.0, 0, 0], [1, 3.0, 0]])
    hosts = np.array([[0, 1, 2]])
    bary = np.array([[0.2, 0.3]])
    offsets = np.array([[[0.1, 0.4, 0.007]]])
    actual = fiber_vertices(xyz, hosts, bary, offsets, affine=True)
    np.testing.assert_allclose(actual, [[[1.3, 2.1, 0.007]]])
    packed = surface_bindings(np.array([7]), bary, actual, np.eye(3)[None])
    assert packed.dtype.itemsize == 24
    assert packed[0, 0]["triangle"] == 7
    np.testing.assert_allclose(packed["offset"], actual)


def test_underhair_changes_no_border_gradient_or_outside_texels(tmp_path):
    floor = tmp_path / "floor"
    root = tmp_path / "trial"
    for directory in (floor / "lookdev", root / "lookdev", root / "appearance"):
        directory.mkdir(parents=True)
    image = np.full((36, 36, 4), 150, np.uint8)
    image[12:24, 12:24, :3] = [82, 65, 50]
    image[..., 3] = np.arange(36)
    for channel in ("albedo", "normal"):
        Image.fromarray(image).save(floor / "lookdev" / (channel + ".png"))
    w = np.zeros((36, 36), "f4")
    w[8:-8, 8:-8] = 1
    w[15:19, 15:19] = 0.001  # This internal island disappears at 8-bit precision.
    counts = material(floor, root, w)
    for channel, row in counts.items():
        result = np.array(Image.open(root / "lookdev" / (channel + ".png")))
        protected = np.ones_like(w, bool)
        protected[9:-9, 9:-9] = False
        protected[14:20, 14:20] = True
        assert row["outside_mask"] == row["boundary"] == 0 and row["changed"] > 0
        assert np.array_equal(image[protected], result[protected])
        assert np.array_equal(image[:, :, 3], result[:, :, 3])


def test_hair_review_holds_one_regressed_view(tmp_path):
    from PIL import Image

    floor, root = tmp_path / "a", tmp_path / "b"
    for path in (
        floor / "filter-probe/cage.png",
        floor / "portraits/B/neutral/beard-front.png",
        root / "portraits/B/neutral/beard-front.png",
    ):
        path.parent.mkdir(parents=True)
        Image.fromarray(np.uint8(np.indices((20, 20)).sum(0) % 2 * 200)).save(path)
    (root / "appearance").mkdir()
    (root / "appearance/groom.json").write_text(
        json.dumps({"max_brow_loft_mm": 0.6, "material_changes": {}})
    )
    views = {
        "left-profile": {
            "direct": {"L1": 0.031, "SSIM": 0.9},
            "baseline": {"L1": 0.03, "SSIM": 0.9},
            "cage_repeat": {"L1": 0, "SSIM": 1},
        }
    }
    report = gate(
        root, floor, views, {"whisker_macro_regions": {"mustache": [0, 0, 20, 20]}}
    )
    assert (
        report["status"].startswith("Hold")
        and "left-profile" in report["observations"][0]
    )


def test_default_routes_cli_and_mcp_to_canonical(tmp_path, monkeypatch):
    import sys

    from workbench import cli, mcp_server, workspace

    workspace.init(tmp_path)
    (tmp_path / "case.json").write_text('{"character":"sample"}')
    calls = []

    def record(project, case):
        calls.append(case["character"])
        return {"route": "canonical"}

    monkeypatch.setattr(pipeline, "canonical", record)
    monkeypatch.setattr(
        sys, "argv", ["workbench", "metahuman-canonical", str(tmp_path), "case.json"]
    )
    cli.main()
    tool = mcp_server.build(tmp_path)
    asyncio.run(tool.call_tool("metahuman_canonical", {"specification": "case.json"}))
    assert calls == ["sample", "sample"]


def test_canonical_refuses_unmeasured_case_before_ue(tmp_path):
    with pytest.raises(ValueError, match="autopsy"):
        pipeline.canonical(tmp_path, {})


def test_fresh_recipe_orders_fitted_bake_before_render(tmp_path, monkeypatch):
    from workbench.metahuman import recipe
    from workbench.metahuman.direct_transfer import digest

    folder = tmp_path / "seed"
    folder.mkdir()
    (folder / "head.dna").write_bytes(b"locked")
    case = {
        "autopsy": {"front_crop": [1, 1, 3, 3]},
        "feature_fit": {"measured": True},
        "output": "out",
        "dna_name": "head.dna",
        "ue": {},
    }
    events = []

    def seed(project, case, operate):
        events.append("seed")
        return dict(
            case,
            portrait_baseline="seed",
            approved_dna_sha256=digest(folder / "head.dna"),
        )

    monkeypatch.setattr(recipe, "seed", seed)
    monkeypatch.setattr(
        recipe, "editor_action", lambda project, root, ue, stage: events.append(stage)
    )
    monkeypatch.setattr(
        pipeline, "operate", lambda project, case, stage: events.append(stage)
    )
    pipeline.canonical(tmp_path, case)
    assert events == [
        "seed",
        "inspect",
        "local-plan",
        "sculpt",
        "local-bake",
        "proof",
        "reel",
        "publish",
    ]


def test_missing_visible_portrait_sample_uses_calibrated_donor_triangle():
    from scipy.spatial import cKDTree

    from workbench.metahuman.local_parity import camera_transfer, scene

    xyz = np.array([[0.0, -1, -1], [0.0, 1, -1], [0.0, 0, 1]])
    faces = np.tile([0, 1, 2], (6, 1))
    uv = np.array([[0.0, 0], [1.0, 0], [0.5, 1.0]])
    n = np.tile([1.0, 0, 0], (3, 1))
    src, _s = scene(xyz, faces)
    pos = xyz + [0.006, 0, 0]
    dst, _d = scene(pos, faces)
    donor_maps = [
        np.broadcast_to(c, (2, 2, 3)).astype("u1")
        for c in ([91, 73, 65], [128, 128, 255], [0, 152, 0])
    ]
    donor = (xyz, faces, uv, n, donor_maps, src)
    output = [np.zeros((1, 1, 4), "u1") for _ in donor_maps]
    visible = np.zeros((1, 1), "u1")
    camera_transfer(
        donor,
        (pos, faces, uv[faces], n, dst),
        (np.array([[0.006, 0, 0]]), np.array([0]), np.array([[0.25, 0.25, 0.5]])),
        output,
        np.array([0]),
        np.ones(1),
        visible,
        nearest=(cKDTree(xyz[faces].mean(1)), 0.01),
    )
    assert output[0][0, 0].tolist() == [91, 73, 65, 255]
    assert output[2][0, 0].tolist() == [152, 152, 152, 255]


def test_editor_reuses_matching_export_and_refuses_changed_identity(
    tmp_path, monkeypatch
):
    import subprocess

    from workbench.metahuman.recipe import editor_action

    root = tmp_path / "run"
    root.mkdir()
    engine = tmp_path / "engine"
    version = engine / "Engine/Build/Build.version"
    version.parent.mkdir(parents=True)
    version.write_text('{"MajorVersion":5,"MinorVersion":8}')
    (tmp_path / "test.uproject").write_text("{}")
    identity = tmp_path / "Content/Face/Identity.uasset"
    identity.parent.mkdir(parents=True)
    identity.write_bytes(b"identity")
    package = root / "ue-dcc-export/Character/head.dna"
    package.parent.mkdir(parents=True)
    package.write_bytes(b"dna")
    calls = []

    def engine_run(command, env, check, timeout):
        calls.append(command)
        assert env["WORKBENCH_REQUEST_4K"] == "1" and env["WORKBENCH_STAGE"] == "export"
        (root / "export-ue.json").write_text(json.dumps({"packages": [str(package)]}))

    monkeypatch.setattr(subprocess, "run", engine_run)
    settings = {
        "identity": "/Game/Face/Identity",
        "character": "/Game/Face/Character",
        "project": "test.uproject",
        "engine": str(engine),
    }
    assert editor_action(tmp_path, root, settings, "export") == editor_action(
        tmp_path, root, settings, "export"
    )
    assert len(calls) == 1
    identity.write_bytes(b"new identity")
    with pytest.raises(ValueError, match="provenance"):
        editor_action(tmp_path, root, settings, "export")

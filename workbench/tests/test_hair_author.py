"""Private-art-free dimensional, occlusion and camera isolation regressions."""

import numpy as np
import pytest

from workbench.cli import parser
from workbench.hair_author.fitting import optimize
from workbench.hair_author.geometry import FIT_VIEWS, HOLDOUT_VIEWS
from workbench.hair_author.projection import Mesh, PhotoField, project
from workbench.hair_author.review import loft, studio_camera


@pytest.fixture
def plane():
    return Mesh(
        np.array(
            [[0.0, -0.04, -0.04], [0, 0.04, -0.04], [0, 0.04, 0.04], [0, -0.04, 0.04]]
        ),
        np.array([[0, 1, 2], [0, 2, 3]]),
    )


def test_zbuffer_matches_native_pixel(plane):
    cam = {
        "size": [81, 81],
        "projection": [[0, 1000, 0, 40], [0, 0, -1000, 40]],
        "toward_camera": [1, 0, 0],
    }
    np.testing.assert_array_equal(project(cam, [[0.01, 0, 0.02]]), [[40, 20]])
    ids, z = plane.raster(cam, (38, 18, 43, 23))
    assert (ids >= 0).all()
    np.testing.assert_allclose(z, 0, atol=1e-6)


def test_visibility_and_protected_flow_fit(plane):
    cam = studio_camera(plane.xyz, [1, 0, 0], 128)
    ones = np.ones((128, 128), "f4")
    field = PhotoField(cam, ones, ones * 0, ones, plane, plane)
    points = np.column_stack(
        [
            np.full(20, 0.002),
            np.linspace(-0.035, 0.035, 20),
            np.linspace(-0.014, 0.014, 20),
        ]
    )
    _, w, _, _ = field.sample(points)
    assert np.max(w) > 0
    _, w, _, _ = field.sample(points - [0.04, 0, 0])
    assert w.max() == 0
    new, before, after = optimize(points, [0, 0, -0.12], [field], 40)
    np.testing.assert_array_equal(new[:11], points[:11])
    assert after <= before
    assert np.max(np.linalg.norm(new - points, axis=1)) < 0.007


def test_measured_profile_diameter_and_caps():
    x = np.linspace(0.01, 0.09, 20)
    lock = {
        "lock_id": 4,
        "points_m": np.column_stack((x, np.zeros(20), np.ones(20) * 0.1)),
        "width_mm": np.full(20, 10.0),
        "thickness_mm": np.full(20, 2.0),
        "twist_rad": np.zeros(20),
    }
    m, labels = loft([lock], np.zeros(3))
    assert np.ptp(m.xyz[:, 1]) == pytest.approx(0.01)
    assert np.ptp(m.xyz[:, 2]) == pytest.approx(0.002, abs=1e-8)
    assert len(labels) == len(m.tri) and set(labels) == {4}


def test_training_inputs_and_cli():
    assert set(FIT_VIEWS) == {"face", "left", "right", "back"}
    assert set(FIT_VIEWS).isdisjoint(HOLDOUT_VIEWS)
    args = parser().parse_args(
        ["hair", "edit", "project", "--operation", '{"op":"prune","lock_id":5}']
    )
    assert args.operation == {"op": "prune", "lock_id": 5}


def test_finite_loft_crossings_are_repaired_independently(plane, tmp_path):
    import shutil

    from workbench.hair_author.envelopes import constrain
    from workbench.strand_clearance import Probe

    if not (shutil.which("g++") or shutil.which("clang++")):
        pytest.skip("Local C++17 compiler required for analytic clearance")
    # Root seats on the plane and the low wire leaves it at a shallow angle.
    y = np.linspace(-0.024, 0.024, 16)
    p = np.column_stack((np.linspace(0, 0.003, 16), y, np.zeros(16)))
    lock = {
        "lock_id": 1,
        "points_m": p.tolist(),
        "width_mm": [10.0] * 16,
        "thickness_mm": [3.0] * 16,
        "twist_rad": [0.0] * 16,
    }
    result = constrain([lock], np.array([-0.012, 0, -0.055]), plane, Probe(tmp_path))
    assert result["crossings_raw"] > 0
    assert result["crossings_after"] == result["interior_vertices"] == 0
    assert lock["width_mm"] == [10.0] * 16
    np.testing.assert_array_equal(p, lock["points_m"])


def test_mcp_project_boundary_and_stage_surface(tmp_path):
    import asyncio

    from workbench.hair_author.pipeline import run
    from workbench.mcp_server import build
    from workbench.workspace import init

    root = tmp_path / "character"
    init(root)
    outside = tmp_path / "case.json"
    outside.write_text("{}")
    mcp = build(root)
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {
        "hair_ingest",
        "hair_edit",
        "hair_decompose",
        "hair_fit",
        "hair_inspect",
    } <= names
    with pytest.raises(ValueError, match="private exports"):
        run(root, "ingest", str(outside))


def test_fit_without_heldout_files_and_idempotent_rerun(tmp_path, plane):
    import json
    import shutil

    from PIL import Image

    from workbench.hair_author.fitting import fit
    from workbench.strand_binding import rooted

    if not (shutil.which("g++") or shutil.which("clang++")):
        pytest.skip("Local C++17 compiler required for analytic clearance")
    folder = tmp_path / "guide"
    refs = folder / "refs"
    refs.mkdir(parents=True)
    xyz = plane.xyz
    face = plane.tri
    hair = xyz + np.array([0.004, 0, 0])
    np.savez(
        folder / "geometry.npz", xyz=xyz, triangles=face, hair_xyz=hair, hair_tri=face
    )
    bind = np.array([[0.17, 0.18, 0.0]])
    root = rooted(xyz, face, np.array([0]), bind)[0]
    p = root + np.linspace(0, 1, 20)[:, None] * [0.009, 0.059, 0.016]
    lock = {
        "lock_id": 0,
        "role": "main",
        "points_m": p.tolist(),
        "_HOST": 0,
        "_BIND": bind[0].tolist(),
        "rgba": [0.2, 0.4, 0.7, 1],
        "width_mm": [3.0] * 20,
        "thickness_mm": [0.7] * 20,
        "twist_rad": [0.0] * 20,
    }
    np.save(folder / "face-labels.npy", np.zeros(len(face), dtype=int))
    (folder / "locks.json").write_text(
        json.dumps({"locks": [lock], "face_labels": "face-labels.npy"})
    )
    camera = studio_camera(hair, [1, 0, 0], 80)
    (folder / "cameras.json").write_text(json.dumps(dict.fromkeys(FIT_VIEWS, camera)))
    for name in FIT_VIEWS:
        a = np.ones((80, 80), dtype="f4")
        Image.fromarray(np.uint8(a * 255)).save(refs / (name + "_mask.png"))
        np.save(refs / (name + "_orientation.npy"), a * 0)
        np.save(refs / (name + "_confidence.npy"), a)
    first = fit(folder)
    assert first["clearance"]["centreline_crossings"] == 0
    assert first["macro_profile_clearance"]["crossings_after"] == 0
    assert first["output_revision"] == fit(folder)["output_revision"]
    assert not set(first["training_views"]).intersection(HOLDOUT_VIEWS)


def test_uv_atlas_projects_to_original_skin_and_flow_frame(plane):
    from workbench.hair_author.density import atlas

    uv = (plane.xyz[:, 1:] + 0.04) / 0.08
    good, face, xyz, n, j = atlas(plane, uv[plane.tri], 16)
    assert good.all() and len(xyz) == 256
    np.testing.assert_allclose(n, np.tile([1, 0, 0], (256, 1)), atol=1e-6)
    assert xyz[0, 1] < 0 and xyz[0, 2] > 0
    tangent = np.tile([0, 1.0, 0], (256, 1))
    duv = np.einsum("nij,nj->ni", j[face], tangent)
    np.testing.assert_allclose(duv, np.tile([12.5, 0], (256, 1)), atol=3e-6)


def test_camera_crop_preserves_native_pixel_center():
    from workbench.hair_author.photography import frame_for_photo

    cam = {
        "projection": [[0, 600, 0, 400], [0, 0, -600, 220]],
        "head_window": {"box": [341, 40, 479, 200]},
    }
    box, target, width = frame_for_photo(cam)
    assert box == [330, 40, 490, 200]
    np.testing.assert_allclose(project(cam, target), [410, 120])
    assert width == pytest.approx(160 / 600)


def test_shareable_uses_local_metadata_free_webp(tmp_path):
    import base64
    import io
    import re

    from PIL import Image

    from workbench.hair_author.gallery import publish_gallery

    picture = Image.new("RGB", (8, 9), (51, 103, 80))
    picture.save(tmp_path / "thumb.png")
    publish_gallery(tmp_path, [("Measured", [("Corner", "thumb.png")])], "Fiber test")
    page = (tmp_path / "review-shareable.html").read_text()
    assert str(tmp_path) not in page and "thumb.png" not in page and "<dialog>" in page
    data = re.search(r'data:image/webp;base64,([^"]+)', page)[1]
    reopened = Image.open(io.BytesIO(base64.b64decode(data)))
    np.testing.assert_array_equal(reopened, picture)
    assert not reopened.getexif()
    assert 'src="thumb.png"' in (tmp_path / "review.html").read_text()


def test_phase_two_entry_points_have_approved_case_default():
    from workbench.hair_author.pipeline import DEFAULT_CASE, PHASE_TWO

    for op in PHASE_TWO:
        args = parser().parse_args(["hair", op, "example"])
        assert args.hair_stage == op and args.case == DEFAULT_CASE


def test_section_fit_preserves_wire_and_both_ends():
    from workbench.hair_author.coverage import section_options

    lock = {
        "points_m": [[0, 0, i / 100] for i in range(8)],
        "width_mm": [10] * 8,
        "thickness_mm": [3] * 8,
    }
    for option, penalty in section_options(lock):
        assert option["points_m"] == lock["points_m"]
        np.testing.assert_allclose(np.asarray(option["width_mm"])[[0, -1]], [10, 10])
        np.testing.assert_allclose(np.asarray(option["thickness_mm"])[[0, -1]], [3, 3])
        assert penalty >= 0


def test_profile_union_does_not_double_credit_hidden_sections():
    from workbench.hair_author.coverage import Occupancy

    view = Occupancy.__new__(Occupancy)
    view.count = np.array([[0, 1, 0]])
    view.vote = np.array([[1.0, 1.0, -1.0]])
    assert view.score(np.array([0, 1])) == 1
    assert view.score(np.array([1, 2])) == -1


def test_silhouette_exception_requires_exact_revision_and_clear_wires(tmp_path):
    import json

    from workbench.hair_author.pipeline import authorized_guides

    proof = {
        "qualified": False,
        "frozen_revision": "a",
        "prerequisites": {"clearance": True},
        "heldout": {"rear": {"iou_delta": -0.003, "orientation_delta_deg": -1}},
    }
    assert not authorized_guides(tmp_path, proof)
    (tmp_path / "guide-acceptance.json").write_text(
        json.dumps({"revision": "a", "accepted_silhouette_deltas": {"rear": -0.003}})
    )
    assert authorized_guides(tmp_path, proof)
    assert not authorized_guides(tmp_path, dict(proof, frozen_revision="b"))
    assert not authorized_guides(
        tmp_path, dict(proof, prerequisites={"clearance": False})
    )
    proof["heldout"]["rear"]["orientation_delta_deg"] = 1
    assert not authorized_guides(tmp_path, proof)

import numpy as np
import pytest

from workbench.metahuman.cage_groom import fiber_vertices
from workbench.metahuman.dna_bake import fair


def test_fiber_root_tracks_a_stretching_surface_without_elongating_tip():
    rest = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    hosts = np.array([[0, 1, 2]])
    bary = np.array([[0.25, 0.4]])
    offset = np.array([[[0.0, 0, 0], [0.003, 0.001, 0.002]]])
    posed = rest.copy()
    posed[1] = [0, 3, 0]
    posed[2] = [-0.5, 0, 0]
    pts = fiber_vertices(posed, hosts, bary, offset)[0]
    np.testing.assert_allclose(pts[0], [-0.2, 0.75, 0])
    np.testing.assert_allclose(pts[1] - pts[0], [-0.001, 0.003, 0.002])


def test_sculpt_fairing_is_translation_invariant():
    field = np.tile([0.001, 0.003, -0.002], (4, 1))
    np.testing.assert_allclose(fair(field, np.array([[0, 1, 2], [2, 1, 3]]), 5), field)


def test_native_review_requires_the_registered_rig(tmp_path):
    from workbench.metahuman.canonical_review import publish
    import json

    (tmp_path / "rig-verification").mkdir()
    for file, data in [
        ("native-replay", {"dna_sha256": "first"}),
        ("movies", {}),
        ("rig-verification/evaluation", {"sha256": "other"}),
        ("bake", {"dna_sha256": "first"}),
        ("native-optics", {"sha256": "first"}),
        ("groom", {}),
        ("poses/poses", {"contacts": {"40": {}}}),
    ]:
        path = tmp_path / (file + ".json")
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different rig revisions"):
        publish(tmp_path, "Test", tmp_path / "head.dna")


def test_standalone_replay_rejects_changed_facial_outputs(tmp_path, monkeypatch):
    import hashlib
    import json
    from workbench.metahuman import replay

    class IndependentRuntime:
        version = "test runtime"
        names = ["blink"]

        def __init__(self, bindings, dna):
            pass

        def evaluate(self, inputs):
            return [np.array([inputs["blink"] + i], dtype="<f4") for i in range(4)]

    monkeypatch.setattr(replay, "Runtime", IndependentRuntime)
    dna = tmp_path / "head.dna"
    dna.write_bytes(b"test")
    sequence = [[0.0], [0.5], [1.0]]
    np.savez(tmp_path / "performance.npz", names=["blink"], controls=sequence)
    arrays = np.array([[s[0] + i for i in range(4)] for s in sequence], dtype="<f4")
    receipt = {
        "dna_sha256": hashlib.sha256(dna.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(arrays.tobytes()).hexdigest(),
    }
    (tmp_path / "performance.json").write_text(json.dumps(receipt))
    assert replay.verify(None, dna, tmp_path)["frames"] == 3
    np.savez(tmp_path / "performance.npz", names=["blink"], controls=sequence[::-1])
    with pytest.raises(ValueError, match="native outputs differ"):
        replay.verify(None, dna, tmp_path)


def test_gaze_correction_resolves_sub_degree_yaw():
    from types import SimpleNamespace
    from workbench.metahuman.dna_bake import straight
    from workbench.metahuman.performance import eye_axis

    rng = np.random.default_rng(17)
    shell = rng.normal(size=(500, 3))
    shell /= np.linalg.norm(shell, axis=1)[:, None]
    points = np.vstack([shell, [1, 0.0008, -0.0007]])
    uv = np.ones((len(points), 2))
    uv[-1] = 0.5
    surface = SimpleNamespace(faces=[np.arange(len(points))], uv=uv)
    corrected = straight(points, surface)
    assert np.max(abs(eye_axis(corrected, surface))) < 0.015
    np.testing.assert_allclose(points.mean(0), corrected.mean(0), atol=1e-9)


def test_excluded_whisker_footprint_keeps_neighboring_donor_skin(tmp_path):
    from PIL import Image
    from workbench.metahuman.identity_material import pigment

    cage = np.full((512, 512, 4), [190, 155, 135, 255], "u1")
    mask = np.zeros((512, 512), "u1")
    mask[148:364, 148:364] = 255
    cage[mask > 0, :3] = 17
    Image.fromarray(cage).save(tmp_path / "cage.png")
    Image.fromarray(mask).save(tmp_path / "excluded.png")
    Image.new("RGBA", (512, 512), (132, 76, 48, 255)).save(tmp_path / "clean.png")
    pigment(
        tmp_path / "cage.png",
        tmp_path / "clean.png",
        tmp_path / "excluded.png",
        tmp_path / "skin.png",
        [1, 1, 1],
    )
    data = np.asarray(Image.open(tmp_path / "skin.png"))
    np.testing.assert_allclose(data[256, 256, :3], [190, 155, 135], atol=2)


def test_aperture_uses_native_pixels_and_preserves_subpixel_edges():
    from workbench.metahuman.identity_review import margins

    im = np.full((96, 64, 3), 190, "u1")
    im[24:60] = 35
    a, b = margins(im, 32, [(18, 31, -1), (54, 67, 1)])
    assert b - a == pytest.approx(36, abs=0.02)

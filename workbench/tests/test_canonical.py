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

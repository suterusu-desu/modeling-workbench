"""Rigid framing, measured bounds, and hash-bound landmark corrections."""

import cv2
import numpy as np
import pytest
from PIL import Image

from workbench.tripo_workflow import normalize
from workbench.tripo_workflow.landmarks import detect, extent, matte


def test_rigid_fit_recovers_known_transform_and_independent_eye_height():
    # The two source photographs are known renderings of one flat unit target;
    # its pupil does not participate in the fit below.
    pts = {
        "crown": [110.0, 28.0],
        "pupils": [110.0, 106.0],
        "ear_bottom": [177.0, 155.0],
        "chin": [110.0, 199.0],
        "neck_cut": [110.0, 226.0],
    }

    def row(scale, offset):
        p = {n: (np.asarray(v) * scale + offset).tolist() for n, v in pts.items()}
        b = np.rint(np.array([38, 28, 182, 226]) * scale + np.tile(offset, 2)).tolist()
        return None, b, p, {}, "test"

    data = {"front": row(1.0, [0, 0]), "left": row(1.65, [-22.0, 16.0])}
    matrices, fit = normalize.framing(data, 1254, True, excluded="pupils")
    assert matrices["front"][0, 0] / matrices["left"][0, 0] == pytest.approx(1.65)
    assert "pupils" not in fit["left"]["fit_features"]
    scores = [matrices[n] @ [*r[2]["pupils"], 1] for n, r in data.items()]
    assert scores[0][1] == pytest.approx(scores[1][1], abs=1e-9)


def test_no_counterfeit_rear_landmarks_or_stale_corrections():
    p = {"crown": [50, 9], "neck_cut": [50, 95]}
    entry = {
        "raw_sha256": "abc",
        "reason": "Visible left ear lobe",
        "points": {"ear_bottom_left": [30, 60]},
    }
    corrected, _ = normalize.corrected(p, entry, "abc", "back", (100, 100))
    assert corrected["ear_bottom"] == [30, 60]
    assert not set(corrected) & {"pupils", "lip_seam", "chin"}
    for change, pattern in [
        ({"raw_sha256": "DEF"}, "match native"),
        ({"points": {"pupils": [50, 40]}}, "rear photograph"),
        ({"points": {"ear_top": [200.0, 33.0]}}, "outside"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            normalize.corrected(p, dict(entry, **change), "abc", "back", (100, 100))


def test_silhouette_measurement_is_from_actual_pixels_and_includes_disjoint_parts():
    rgb = np.full((180, 280, 3), 193, np.uint8)
    cv2.rectangle(rgb, (52, 33), (124, 158), (88, 107, 65), -1)
    cv2.rectangle(rgb, (145, 110), (174, 144), (22, 34, 91), -1)
    fixed, mask = matte(rgb, multiple=True)
    assert extent(mask) == [52, 33, 174, 158]
    assert np.all(fixed[0, 0] == 204)
    np.testing.assert_array_equal(fixed[55, 68], rgb[55, 68])
    assert "pupils" not in detect(rgb, mask, "back")


def test_generic_prop_normalization_preserves_visible_parts_and_native_source(
    tmp_path, monkeypatch
):
    folder = tmp_path / "prop"
    folder.mkdir()
    inputs = {}
    for name, (w, h) in zip(
        ("front", "left", "back", "right"),
        ((660, 350), (160, 350), (660, 350), (160, 350)),
        strict=True,
    ):
        raw = np.full((1024, 1024, 3), 201, np.uint8)
        x, y = 95, 208
        cv2.rectangle(raw, (x, y), (x + w, y + h), (70, 81, 157), -1)
        cv2.rectangle(
            raw, (x + w + 12, y + h - 52), (x + w + 35, y + h - 3), (41, 76, 110), -1
        )
        path = folder / (name + ".png")
        Image.fromarray(raw).save(path)
        inputs[name] = path
    monkeypatch.setattr(normalize, "raw_inputs", lambda root, slot: inputs)
    monkeypatch.setattr(normalize, "pack", lambda root, slot: folder)
    res = normalize.normalize_pack(tmp_path, "prop")
    assert res["schema"] == "workbench.object-normalization/1"
    assert res["foreground_height_drift_fraction"] < 0.005
    for name, r in res["views"].items():
        assert set(r["before"]) == {"top", "bottom", "left", "right"}
        assert r["source_pixels_per_output_pixel"] > 0
        assert r["canvas_size"] == [1024, 1024]
        im = np.asarray(Image.open(folder / "normalized" / (name + ".png")))
        assert (im[0] == 204).all()
    assert (folder / "landmark-ruler.png").is_file()


def test_native_neck_plane_bounds_face_scale_without_inventing_anatomy():
    p = {
        "crown": [30, 10],
        "pupils": [30, 50],
        "nose_base": [30, 66],
        "lip_seam": [30, 73],
        "chin": [30, 84],
        "neck_cut": [30, 100],
    }
    q = {key: [x, 10 + 0.9 * (y - 10)] for key, (x, y) in p.items()}
    q["neck_cut"] = [30, 100]
    states = {
        "front": (None, [0, 10, 60, 100], p, {}, "a"),
        "left": (None, [0, 10, 60, 100], q, {}, "b"),
    }
    limits = {
        "left": {
            "minimum_native_y": 95,
            "basis": "Visible native inferior laryngeal boundary.",
        }
    }
    m, detail = normalize.framing(states, 1254, True, neck_limits=limits)
    assert m["left"][0, 0] > m["front"][0, 0]
    assert detail["left"]["neck_limit_active"]
    assert detail["left"]["applied_crop_y_native"] == pytest.approx(95)
    assert detail["front"]["applied_crop_y_native"] == pytest.approx(100)
    with pytest.raises(ValueError, match="anatomical neck"):
        normalize.framing(
            states,
            1254,
            True,
            neck_limits={"left": {"minimum_native_y": 28, "basis": "bad"}},
        )


def test_visible_landmark_cannot_be_placed_in_empty_backdrop():
    mask = np.zeros((120, 120), bool)
    mask[12:115, 31:89] = True
    p = {"crown": [61, 12], "neck_cut": [61, 114]}
    correction = {
        "raw_sha256": "raw",
        "reason": "Measured on native image",
        "points": {"chin": [3, 70]},
    }
    with pytest.raises(ValueError, match="native backdrop"):
        normalize.corrected(p, correction, "raw", "front", mask.shape, mask)

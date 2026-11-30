import numpy as np
import pytest
from PIL import Image

from workbench.concept_lock import register_detail
from workbench.metahuman.scan_fit import markers
from workbench.metahuman.scan_input import metric_frame
from workbench.metahuman.skin_detail import match_hidden_skin, pore_maps


def test_metric_capture_maps_chin_to_origin_and_face_to_x():
    registration = dict(crown=[2, 3, 4], chin=[2, 3, 2], front=[0, -1, 0], up=[0, 0, 1])
    frame = metric_frame(registration, 0.24)
    np.testing.assert_allclose(frame @ [2, 3, 2, 1], [0, 0, 0, 1])
    np.testing.assert_allclose(frame @ [2, 3, 4, 1], [0, 0, 0.24, 1])
    np.testing.assert_allclose(frame[:3, :3] @ [0, -1, 0], [0.12, 0, 0])
    with pytest.raises(ValueError):
        metric_frame(dict(registration, front=[0, 0, 1]), 0.24)


def test_tracking_export_keeps_neighboring_curves_separate():
    text = '("upper", (DensePoints=((X=10,Y=20),(X=12,Y=22)),State=())),("lower", (DensePoints=((X=10,Y=25)),State=()))'
    got = markers(text)
    np.testing.assert_equal(got["upper"], [[10, 20], [12, 22]])
    np.testing.assert_equal(got["lower"], [[10, 25]])


def test_native_pores_reject_dc_and_preserve_local_relief():
    a = np.empty((64, 64, 3), "u1")
    a[:] = [145, 120, 253]
    neutral, cavity = pore_maps(a, 2)
    np.testing.assert_allclose(
        neutral, np.broadcast_to([128, 128, 255], a.shape), atol=1
    )
    assert cavity.min() == 255
    a[30, 30, 0] += 30
    fine, cavity = pore_maps(a, 2)
    assert fine[30, 30, 0] > 140 and cavity.min() < 255
    assert np.array_equal(fine[0], neutral[0])


def test_photographic_similarity_retains_pixels_and_rejects_backdrop(tmp_path):
    data = np.zeros((64, 64, 4), "u1")
    data[12:52, 12:52] = [147, 111, 75, 255]
    pairs = [(xy, xy) for xy in ([0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9])]
    result, confidence = register_detail(tmp_path, Image.fromarray(data), pairs)
    np.testing.assert_equal(result[32, 32], data[32, 32, :3])
    assert confidence[0, 0] == 0 and confidence[32, 32] == 1


def test_hidden_lining_matches_neighbors_without_copying_unobserved_black(tmp_path):
    native = np.full((128, 128, 3), [104, 82, 61], dtype="u1")
    donor = np.full((128, 128, 4), [178, 136, 110, 255], dtype="u1")
    donor[46:72, 46:72] = 0
    Image.fromarray(native).save(tmp_path / "native.png")
    Image.fromarray(donor).save(tmp_path / "donor.png")
    out = tmp_path / "fallback.png"
    match_hidden_skin(tmp_path / "native.png", tmp_path / "donor.png", out)
    result = np.asarray(Image.open(out))
    np.testing.assert_allclose(result[58, 58], [178, 136, 110], atol=1)


def test_registration_rejects_large_photo_camera_change(tmp_path):
    xy = np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.6], [0.4, 0.85]])
    pairs = list(zip(xy, (xy - 0.5) * 1.35 + 0.5))
    with pytest.raises(ValueError, match="camera change"):
        register_detail(tmp_path, Image.new("RGBA", (64, 64)), pairs)
    assert not (tmp_path / "aligned.png").exists()


def test_scan_pass_cannot_write_inside_locked_comparison(tmp_path):
    import json
    from workbench.metahuman.scan_pipeline import run

    floor = tmp_path / "approved"
    stage = floor / "trial"
    stage.mkdir(parents=True)
    spec = stage / "pass.json"
    spec.write_text(json.dumps({"floor": str(floor)}))
    with pytest.raises(ValueError, match="isolated folders"):
        run(tmp_path, spec.relative_to(tmp_path), "review")

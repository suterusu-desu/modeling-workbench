import numpy as np
import pytest

from workbench.metahuman.contour_consistency import minimax
from workbench.metahuman.crown_dome import falloff
from workbench.metahuman.photo_beard import length_mm
from workbench.metahuman.portrait_overlays import dual, ghost, jaw_measure, occupancy
from workbench.metahuman.upper_face_camera import fit_camera


def test_fixed_camera_refuses_even_one_lower_face_mark():
    points = {
        468: [-0.03, 0, 0],
        473: [0.03, 0, 0],
        2: [0, -0.02, -0.05],
        152: [0, 0, -0.13],
    }
    with pytest.raises(ValueError, match="iris and nasal"):
        fit_camera({}, points, {k: [0, 0] for k in points})


def test_c2_dome_protects_vertices_and_support_derivatives():
    z = np.array([-0.2, 0.0, 0.05, 0.1, 0.2])
    w, derivative = falloff(z, 0, 0.1)
    np.testing.assert_array_equal(w[[0, 1, 3, 4]], [0, 0, 1, 1])
    np.testing.assert_array_equal(derivative[[0, 1, 3, 4]], [0, 0, 0, 0])
    assert w[2] == pytest.approx(0.5)


def test_plate_channels_preserve_native_disagreement():
    a = np.full((7, 7, 3), 16, np.uint8)
    b = np.full_like(a, 60)
    np.testing.assert_array_equal(ghost(a, b), np.full_like(a, 38))
    m = np.zeros(a.shape[:2], bool)
    n = m.copy()
    m[1:4, 1:4] = True
    n[3:6, 3:6] = True
    for img, missing, extra, shared in [
        (dual(a, m, n), [255, 0, 0], [0, 255, 255], [255, 255, 255]),
        (
            occupancy(a, m.astype(float), n.astype(float), np.ones_like(m)),
            [255, 0, 0],
            [255, 0, 255],
            [0, 255, 0],
        ),
    ]:
        assert img[1, 1].tolist() == missing
        assert img[5, 5].tolist() == extra
        assert img[3, 3].tolist() == shared
        assert img[0, 0].tolist() == [16] * 3


def test_jaw_notch_and_field_lengths():
    y = np.arange(120.0)
    smooth = np.c_[10 - 0.001 * (y - 60) ** 2, y]
    assert jaw_measure(smooth, [1, 0])["pass_gate"]
    notched = smooth.copy()
    notched[:, 0] -= 8 * np.exp(-(((y - 60) / 5) ** 2))
    assert not jaw_measure(notched, [1, 0])["pass_gate"]
    assert np.allclose(length_mm(np.array([0, 0.25, 0.5, 1.0])), [0, 3, 4.5, 7.5])


def test_photographic_inconsistency_bound_is_independent_of_head_geometry():
    cam = {"projection": [[1, 0, 0, 0], [0, 1, 0, 0]]}
    same = {"a": cam, "b": cam}
    row = minimax(same, {"a": [10, 20], "b": [20, 20]})
    assert row["lower_bound_px"] == pytest.approx(5)
    assert row["best_max_px"] == pytest.approx(5)

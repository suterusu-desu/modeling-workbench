import numpy as np
import pytest

from workbench.metahuman.face_rebind import curved_shaft
from workbench.concept_lock import pigment_detail
from workbench.metahuman.scan_domains import neck_coordinates
from workbench.tripo_workflow.head_trials import screen_frame


def test_registration_recovers_uniform_scale_with_fixed_roll():
    source = np.array([[20, 6], [14, 2], [23, 19]], float)
    target = 1.27 * source + [16, -8]
    np.testing.assert_allclose(
        screen_frame(source, target), [[1.27, 0, 16], [0, 1.27, -8]]
    )
    with pytest.raises(ValueError, match="Coincident"):
        screen_frame(source[:1], target[:1])
    with pytest.raises(ValueError, match="Implausible"):
        screen_frame(source, target * 5)


def test_bezier_shafts_keep_bound_root_and_tapered_length():
    line = np.array([[[0, 0, 0], [0, 0, 1], [0, 1, 2], [0, 2, 2]]], dtype="f4")
    out = curved_shaft(line, 0.8)
    np.testing.assert_array_equal(out[:, 0], line[:, 0])
    np.testing.assert_allclose(out[:, -1], 0.8 * line[:, -1])
    assert out.shape == (1, 13, 3)
    assert np.all(np.diff(out[0, :, 1:3], axis=0) >= -1e-6)


def test_pigment_preserves_small_freckle_without_a_displaced_optical_edge():
    rgb = np.full((30, 40, 3), 80, "f4")
    rgb[:, 20:] = 160
    rgb[15, 10] -= 4
    detail = pigment_detail(rgb)
    assert abs(detail[:, 18:23]).max() < 0.001
    assert np.all(detail[15, 10] < -3)


def test_neck_samples_same_azimuth_with_continuous_bounded_latitude():
    neck = np.array([[0.04, 0, -0.004], [0.08, 0, -0.015], [0, 0.16, -0.09]])
    direction, z = neck_coordinates(neck, np.zeros(2), -0.004, 0.009)
    np.testing.assert_allclose(direction, [[1, 0], [1, 0], [0, 1]])
    assert z[0] == -0.004 and np.all(np.diff(z) < 0) and z.min() >= -0.013

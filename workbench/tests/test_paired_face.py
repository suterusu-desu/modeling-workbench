import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("embreex")
from workbench.metahuman.paired_follicles import correspondence, visible_length
from workbench.metahuman.paired_review import director_mask


def test_material_observations_do_not_change_outside_the_hull():
    hull = np.array([[0, 0], [8, 0], [0, 8]])
    samples = np.array([[2, 1], [12, 12]])
    np.testing.assert_allclose(
        correspondence(samples, hull, hull + [3, 4]), [[5, 5], [12, 12]]
    )


def test_length_follows_measured_shaft_axis():
    pigment = np.zeros((32, 32), "f4")
    pigment[16, 7:25] = 0.8
    theta = np.zeros_like(pigment)
    horizontal = visible_length(pigment, theta, 1000)
    vertical = visible_length(pigment, theta + np.pi / 2, 1000)
    assert horizontal[16, 16] > 5 * vertical[16, 16]
    assert np.count_nonzero(horizontal[pigment == 0]) == 0


def test_extra_strands_on_observable_neck_still_count():
    rgb = np.array([[[181, 127, 96], [181, 127, 96], [48, 49, 51]]], "u1")
    foreground = np.array([[True, False, True]])
    np.testing.assert_equal(
        director_mask(rgb, foreground, np.zeros((1, 3))), [[True, False, False]]
    )

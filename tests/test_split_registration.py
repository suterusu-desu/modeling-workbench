import numpy as np
import pytest

from workbench.hair_author.split_registration import uniform_camera


def test_camera_recovers_uniform_scale_and_offset():
    marks = np.array([[540, 664], [817, 663], [681, 984], [680, 892]])
    expected = marks * 0.93 + [44, 50]
    scale, shift = uniform_camera(marks, expected)
    assert scale == pytest.approx(0.93)
    np.testing.assert_allclose(shift, [44, 50])


def test_camera_rejects_coincident_anchors():
    with pytest.raises(ValueError):
        uniform_camera(np.ones((4, 2)), np.ones((4, 2)))


def test_upper_margin_shadow_follows_rigid_head_and_lid_motion():
    from workbench.metahuman.portrait_polish import posed_lid_shadow

    stable = np.array(
        [[0, 0, 0.18], [-0.01, 0.02, 0.18], [0.01, 0.02, 0.2], [-0.02, -0.02, 0.19]]
    )
    rim = np.array([[0.08, -0.012, 0.131], [0.08, 0, 0.132], [0.08, 0.012, 0.131]])
    head = np.vstack((stable, rim))
    eyes = np.array(
        [
            [0.09, 0, 0.1315],
            [0.09, 0, 0.125],
            [0.06, -0.005, 0.128],
            [0.06, 0.005, 0.128],
        ]
    )
    expected = posed_lid_shadow(eyes, head, head, rim)
    assert expected[0] > 0.75 and expected[1] == 0
    rotation = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]])
    np.testing.assert_allclose(
        posed_lid_shadow(eyes @ rotation + 1, head, head @ rotation + 1, rim),
        expected,
        atol=1e-9,
    )
    closed = head.copy()
    closed[-3:, 2] -= 0.005
    assert posed_lid_shadow(eyes, head, closed, rim)[1] > expected[1]

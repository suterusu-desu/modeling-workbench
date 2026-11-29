from types import SimpleNamespace

import numpy as np

from workbench.hair_author.photo_flow import apply_photo_flow, source_vectors


def test_bend_follows_observed_opposed_tangents_and_seats_the_endpoints():
    scale = 1400
    camera = {
        "projection": [[scale, 0, 0, 6], [0, scale, 0, 32]],
        "toward_camera": [0, 0, 1],
    }
    theta = np.tile(np.linspace(0.60, -0.60, 64), (64, 1))
    fields = (
        camera,
        np.array([[1.0, 0, 0], [0, 1.0, 0]]),
        [0, 0, 64, 64],
        np.full((64, 64), -0.02),
        np.zeros((64, 64)),
        np.tile([0.0, 0, 1.0], (64, 64, 1)),
        np.stack([np.cos(2 * theta), np.sin(2 * theta)], axis=-1),
    )
    t = np.linspace(0, 0.035, 24)
    curves = np.array(
        [
            np.column_stack([t, np.full_like(t, k * 0.0002), np.zeros_like(t)])
            for k in range(3)
        ]
    )
    lock = {
        "points_m": curves[0],
        "role": "main",
        "width_mm": [10] * 24,
        "thickness_mm": [5] * 24,
    }
    support = SimpleNamespace(photo_flow=[fields])
    result = apply_photo_flow(curves, curves[:, 0], lock, support)
    np.testing.assert_array_equal(result[:, [0, -1]], curves[:, [0, -1]])
    assert 0.0001 < np.max(result[:, 7:17, 1] - curves[:, 7:17, 1]) <= 0.00121
    np.testing.assert_array_equal(curves[:, 0, 1], np.array([0.0, 0.0002, 0.0004]))
    invisible = list(fields)
    invisible[4] = np.full((64, 64), 0.25)
    correction, confidence = source_vectors(
        curves, np.broadcast_to([1.0, 0, 0.0], curves.shape), [invisible]
    )
    assert np.max(confidence) < 1e-9
    assert np.max(abs(correction)) < 1e-8

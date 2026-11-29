"""Synthetic section and clearance regressions for editable curve authoring."""

import numpy as np

from workbench.strand_blender import Scalp, polar_dirs, shell_samples


def plane(x):
    v = np.array(
        [[x, -0.10, -0.16], [x, 0.10, -0.16], [x, 0.10, 0.16], [x, -0.10, 0.16]], "f4"
    )
    t = np.array([[0, 1, 2], [0, 2, 3]], "i4")
    return v, t


def test_volume_sections_reject_the_opposite_side_of_open_neck():
    direction = np.array([[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        shell_samples(*plane(0.07), np.zeros(3), direction), [0.07], atol=1e-6
    )
    assert np.isnan(shell_samples(*plane(-0.07), np.zeros(3), direction)).all()


def test_nape_clearance_does_not_pull_tips_down_the_neck():
    from workbench.skin_transfer import EmbreeScene, TriangleMesh

    scalp = Scalp.__new__(Scalp)
    scalp.origin = np.array([0.0, 0.0, 0.145])
    scalp.scene = EmbreeScene()
    scalp._skull = TriangleMesh(scalp.scene, *plane(0.07))
    curve = np.array(
        [
            [
                [0.070, 0, 0.085],
                [0.069, 0, 0.07],
                [0.068, 0, 0.06],
                [0.067, 0, 0.046],
                [0.069, 0, 0.038],
            ]
        ]
    )
    cleared = scalp.clear_shafts(curve, 0.0004)
    np.testing.assert_array_equal(cleared[:, 0], curve[:, 0])
    np.testing.assert_allclose(cleared[:, :, 2], curve[:, :, 2], atol=1e-8)
    assert np.min(cleared[:, 1:, 0]) >= 0.07039


def test_nape_tip_stops_at_calibrated_silhouette_without_flat_ends():
    scalp = Scalp.__new__(Scalp)
    scalp.origin = np.array([0.0, 0.0, 0.145])
    scalp.photo_specs = [
        {
            "depth": [-1, 0, 0],
            "right": [0, -1, 0],
            "origin": [0, 0, 0.14],
            "pivot": [80, 30],
            "metres_per_pixel": [0.001, 0.001],
        }
    ]
    scalp.nape = np.array([[0, 130], [160, 130]])
    strand = np.c_[np.full(16, -0.06), np.zeros(16), np.linspace(0.14, -0.01, 16)]
    group = np.repeat(strand[None], 10, axis=0)
    clipped = scalp.trim_nape(group.copy(), np.random.default_rng(34))
    np.testing.assert_array_equal(clipped[:, 0], group[:, 0])
    assert np.all((clipped[:, -1, 2] > 0.0329) & (clipped[:, -1, 2] < 0.0441))
    assert np.ptp(clipped[:, -1, 2]) > 0.006
    assert np.all(np.linalg.norm(np.diff(clipped, axis=1), axis=2) > 0.001)


def test_polar_frame_axes_and_broadcast():
    direction = polar_dirs(
        np.array([0, np.pi / 2])[:, None], np.array([0, np.pi / 2])[None, :]
    )
    np.testing.assert_allclose(direction[:, 0], [[0, 0, 1], [0, 0, 1]], atol=1e-8)
    np.testing.assert_allclose(direction[:, 1], [[1, 0, 0], [0, 1, 0]], atol=1e-8)

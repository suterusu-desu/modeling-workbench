import numpy as np

from workbench.fitting.orbital_support import (
    stationary_rigid,
    stationary_matches,
    ordered_height,
)
from workbench.lash_transfer import clean_coordinates, upper_skin_origins


def test_stationary_rigid_recovers_known_motion_with_independent_outliers():
    rng = np.random.default_rng(19)
    closed = rng.normal(size=(60, 3))
    angle = 0.14
    a, b = np.cos(angle), np.sin(angle)
    rotation = np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]])
    translation = np.array([0.43, -0.14, 0.28])
    neutral = closed @ rotation.T + translation
    neutral[1:4] += 3
    holdout = np.arange(60) % 5 == 0
    R, t, training, residual = stationary_rigid(
        neutral, closed, tolerance=0.001, holdout=holdout
    )
    np.testing.assert_allclose(R, rotation, atol=1.0e-10)
    np.testing.assert_allclose(t, translation, atol=1.0e-10)
    assert not training[holdout].any()
    assert not training[1:4].any()
    assert residual[holdout].max() < 1.0e-10


def test_stationary_texture_control_and_known_translation():
    rng = np.random.default_rng(3)
    a = rng.uniform(30, 220, (90, 90, 3))
    mask = np.ones(a.shape[:2], bool)
    for shift in [(0, 0), (2, -3)]:
        b = np.roll(a, shift, axis=(0, 1))
        matches = stationary_matches(a, b, mask, radius=5, search=6, stride=10)
        assert len(matches) >= 25
        np.testing.assert_array_equal(
            matches[:, 2:4] - matches[:, :2], np.tile(shift, (len(matches), 1))
        )


def test_masked_skin_transfer_has_a_clean_donor_and_preserves_other_pixels():
    x = np.arange(13.0)
    mask = np.zeros((13, 13), bool)
    mask[5:8, 3:10] = True
    chart = dict(x=x, z=x, mask=mask)
    sample = np.array([[4.0, -3.0, 6.0], [0.0, -3.0, 3.0], [18.0, -3.0, 3.0]])
    clean, affected = clean_coordinates(chart, sample)
    assert affected.tolist() == [True, False, False]
    assert clean[0, 2] < 5
    np.testing.assert_array_equal(sample[1:], clean[1:])
    moved = upper_skin_origins(
        sample, [dict(x=x, upper=np.full(13, 8.0), margin=np.full(13, 6.0), span=10)]
    )
    assert moved[0, 2] >= 8
    np.testing.assert_array_equal(sample[-1], moved[-1])


def test_ordered_height_retains_area_when_height_target_crosses_edge():
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 1.0], [1.2, 0.0, 1.0]])
    q = p.copy()
    q[2, 2] = -4.0
    t = np.array([[0, 1, 2], [1, 3, 2]])
    corrected = ordered_height(p, q, t, np.array([False, False, True, True]), {})
    assert corrected[2, 2] > 0.0
    np.testing.assert_array_equal(corrected[:2], p[:2])


def test_globe_roll_reproduces_endpoints_and_keeps_the_material_radius():
    from workbench.blink_motion import rolled_surface

    neutral = np.array([[1.0, -1.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 0.0, 3.0]])
    closed = np.array([[1.0, 0.0, -1.0], [-1.0, 0.0, -1.0], [0.0, 0.0, 3.0]])
    sides = {"L": neutral[:, 0] > 0, "R": neutral[:, 0] < 0}
    pivots = {"L": (1, 0, 0), "R": (-1, 0, 0)}
    poses = rolled_surface(neutral, closed, [0, 0.5, 1], np.ones(3), sides, pivots)
    np.testing.assert_array_equal(poses[[0, 2]], [neutral, closed])
    np.testing.assert_allclose(poses[1, :2, 1:], -np.sqrt(0.5))
    np.testing.assert_array_equal(poses[1, 2], neutral[2])


def test_lash_root_intervals_survive_shaft_width_measurement():
    from workbench.lash_geometry import build

    x = np.arange(21) * 0.001
    z = np.arange(10) * 0.001
    traces = [np.c_[np.full(6, x[i]), np.zeros(6), z[3:9][::-1]] for i in (4, 10, 16)]
    deeper = np.full((len(z), len(x)), np.nan)
    for i in (4, 10, 16):
        deeper[:, i - 1 : i + 2] = 0.001
    chart = dict(
        x=x,
        z=z,
        deeper=deeper,
        trace=np.vstack(traces),
        lengths=[6] * 3,
        color=np.full((len(z), len(x), 3), 55.0),
    )
    upper = np.c_[x, np.zeros(len(x)), np.full(len(x), z[8])]
    skin = np.vstack((upper, upper - [0, 0, 0.01]))
    faces = np.array([[i, i + 1, i + len(x)] for i in range(len(x) - 1)])
    result = build(chart, np.arange(len(x)), skin, skin, faces, (0, 0, 0))
    hosts = result["hosts"][::72]
    blend = result["fraction"][::72]
    roots = skin[hosts[:, 0], 0] * (1 - blend) + skin[hosts[:, 1], 0] * blend
    np.testing.assert_allclose(roots, x[[4, 10, 16]])


def test_overlap_depth_separation_preserves_the_frontal_chart():
    from workbench.blink_motion import _depth_separation

    parked = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    crossing = parked.copy()
    crossing[:, 1] = [-0.2, 0.4, 0.1]
    dy = _depth_separation(crossing, parked, 0.02)
    np.testing.assert_allclose(dy, 0.22)
    assert (crossing[:, 1] + dy > 0).all()

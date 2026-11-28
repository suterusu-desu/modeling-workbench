import numpy as np

from workbench.facial_hair import boundary_coverage
from workbench.fitting.anchored_blink import cage_midpoint


def test_midpoint_uses_donor_aperture_and_preserves_seated_margin():
    axis = np.linspace(0, 1, 5)
    lower = np.column_stack([axis, np.zeros(5), np.zeros(5)])
    upper = lower.copy()
    upper[:, 2] = [0, 0.5, 1, 0.5, 0]
    points = np.concatenate([lower, upper]).astype(np.float32)
    chart = {"x": axis, "z": axis, "xyz": np.zeros((5, 5, 3))}
    sections = [(0, 4, 4), (2, 2, 4), (4, 4, 4)]
    result = cage_midpoint(
        points,
        {"L": {"lower": np.arange(5), "upper": np.arange(5, 10)}},
        {"L": chart},
        {"L": sections},
    )
    np.testing.assert_array_equal(result[:5], points[:5])
    np.testing.assert_array_equal(result[[5, 9]], points[[5, 9]])
    np.testing.assert_allclose(result[7], [0.5, 0, 0.5])
    assert np.isfinite(result).all()


def test_boundary_coverage_welds_uv_splits_and_keeps_unselected_hair():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0], [0.5, 0.5, 0]]
    )
    faces = np.array([[4, 0, 1], [4, 1, 2], [5, 2, 3], [5, 3, 0]])
    eligible = np.array([True, True, True, False, True, True])
    coverage = boundary_coverage(points, faces, eligible, 0.6)
    np.testing.assert_array_equal(coverage, [0, 0, 0, 1, 1, 1])

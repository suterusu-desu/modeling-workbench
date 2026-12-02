"""Regression controls for native shaft ownership and camera-derived orientation."""

import numpy as np
import pytest

from workbench.hair_engine.canopy_assembly import overlay
from workbench.hair_engine.photographic_canopy import sample_curve, triangulate
from workbench.hair_engine.crest_strands import reconstruct
from workbench.hair_engine.strand_orientation_fit import (
    angle_constraints,
    follow_targets,
)


def test_region_collision_keeps_the_whole_winning_shaft():
    stock = np.zeros((3, 5, 3), "f4")
    front, ear = stock[[1, 2]].copy(), stock[[2]].copy()
    front[:, 2:, 0] = 1
    ear[:, 3:, 1] = 2
    points, owners, _ = overlay(
        "wet",
        stock,
        [
            {"wet_rows": np.array([1, 2]), "wet_points": front},
            {"wet_rows": np.array([2]), "wet_points": ear},
        ],
    )
    np.testing.assert_array_equal(owners, [0, 1, 2])
    np.testing.assert_array_equal(points[1], front[0])
    np.testing.assert_array_equal(points[2], ear[0])
    assert not stock.any()


def test_displaced_root_and_duplicate_index_are_rejected():
    stock = np.zeros((2, 4, 3), "f4")
    p = stock[[1]].copy()
    p[:, 0, 2] = 1.0e-9
    with pytest.raises(ValueError, match="follicle"):
        overlay("wet", stock, [{"wet_rows": np.array([1]), "wet_points": p}])
    with pytest.raises(ValueError, match="index"):
        overlay("wet", stock, [{"wet_rows": np.array([1, 1]), "wet_points": stock}])


def test_two_cameras_recover_synthetic_physical_stations():
    cams = {
        "front": {"projection": [[0, 2, 0, 18], [0, 0, -2, 16]]},
        "side": {"projection": [[2, 0, 0, 4], [0, 0, -2, 16]]},
    }
    x = np.array([[1.0, 3.0, 4.0], [3.0, 4.0, 6.0], [5.0, 5.0, 8.0]])
    observations = {}
    for name, cam in cams.items():
        mat = np.asarray(cam["projection"])
        observations[name] = x @ mat[:, :3].T + mat[:, 3]
    stations = np.column_stack((observations["front"], observations["side"][:, 0]))
    np.testing.assert_allclose(reconstruct(stations, *cams.values()), x)
    np.testing.assert_allclose(triangulate(cams, observations)[40], x[1], atol=1e-8)
    with pytest.raises(ValueError, match="different"):
        triangulate(cams, {"front": observations["front"]})
    with pytest.raises(ValueError, match="distinct"):
        sample_curve(np.zeros((2, 3)), [0, 1])


def test_visibility_weighted_plane_fit_retains_unobserved_vectors_and_root():
    d = np.array([[[1.0, 1.0, 0.0], [0.0, 0.1, 1.0]]])
    n = np.broadcast_to([1.0, 0, 0], d.shape)
    w = np.array([[1.0, 0.0]])
    solved = angle_constraints(d, [n], [w], 8.0)
    assert abs(solved[0, 0, 0]) < 0.2
    np.testing.assert_allclose(
        np.linalg.norm(solved, axis=-1), np.linalg.norm(d, axis=-1)
    )
    np.testing.assert_allclose(solved[0, 1], d[0, 1])
    path = np.random.default_rng(33).normal(size=(3, 10, 3))
    np.testing.assert_allclose(
        follow_targets(path, np.diff(path, axis=1)), 0, atol=1e-12
    )
    shift = follow_targets(path, 0.8 * np.diff(path, axis=1))
    np.testing.assert_array_equal(shift[:, :3], np.zeros_like(shift[:, :3]))


def test_photographic_lock_requires_a_donor_arriving_in_its_direction():
    from workbench.hair_engine.visible_strands import open_join

    donor = np.zeros((16, 3))
    donor[:, 0] = np.linspace(0, 0.030, 16)
    shoulder = np.zeros((11, 3))
    shoulder[:, 0] = np.linspace(0.012, 0.032, 11)
    routed = open_join(donor, 4, shoulder, np.array([0, 0, 1]))
    assert routed is not None and len(routed) == len(shoulder)
    assert np.all(np.diff(routed[:, 0]) > 0)
    assert open_join(donor, 4, shoulder[::-1], np.array([0, 0, 1])) is None


def test_curvature_control_has_a_physical_corridor_and_fixed_tips():
    from workbench.hair_engine.shaft_fairing import fair, joint_turns

    curve = np.zeros((1, 11, 3))
    curve[0, :, 0] = np.linspace(0, 0.05, 11)
    curve[0, 6, 1] = 0.008
    tuned = fair(curve, 0.0024, np.deg2rad(35))
    np.testing.assert_array_equal(tuned[:, :3], curve[:, :3])
    np.testing.assert_array_equal(tuned[:, -1], curve[:, -1])
    assert np.linalg.norm(tuned - curve, axis=-1).max() <= 0.0024 + 1e-12
    assert joint_turns(tuned).max() < joint_turns(curve).max()

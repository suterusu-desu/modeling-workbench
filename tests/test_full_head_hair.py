"""Regression witnesses for volume fitting, independent follicles and swept scalp binding."""

import numpy as np
import pytest

pytest.importorskip("warp")

from workbench.hair_engine.full_motion import guide_array, verify_batch
from workbench.hair_engine.full_review import crossing_depth
from workbench.hair_engine.hierarchy import (
    clump_factor,
    deepest_shafts,
    families,
    recess_sublocks,
)
from workbench.hair_engine.scalp import FlowVolume
from workbench.hair_engine.surface import Surface
from workbench.hair_engine.volume import (
    displacement,
    envelope_field,
    outer_envelopes,
    smooth_field,
)


def test_tip_attraction_does_not_move_follicles_and_has_no_midshaft_reversal():
    s = np.linspace(0, 1, 63)
    strengths = np.array([0.90, 0.93, 0.96])
    amount = clump_factor(s, strengths)
    np.testing.assert_array_equal(amount[:, 0], 0)
    np.testing.assert_allclose(amount[:, -1], strengths)
    assert np.all(np.diff(amount, axis=1) > 0)
    roots = np.array([[0.0, 1, 0], [0.03, 1, 0], [-0.02, 1, 0]])
    tip = np.array([0.0, 0.4, 0])
    path = roots[:, None] + amount[..., None] * (tip - roots)[:, None]
    np.testing.assert_array_equal(path[:, 0], roots)
    assert np.ptp(path[:, 0, 0]) > 10 * np.ptp(path[:, -1, 0])


def test_follicle_families_have_exact_budgets_and_cannot_cross_the_part():
    rng = np.random.default_rng(29)
    roots = rng.normal(size=(980, 3))
    bank = (roots[:, 1] > 0.4).astype(int)
    ma, me, macro, meso = families(roots, bank, nmacro=10, nmeso=36)
    assert len(np.unique(ma)) == 10 and len(np.unique(me)) == 36
    np.testing.assert_array_equal(bank[ma[macro]], bank)
    np.testing.assert_array_equal(bank[me[meso]], bank)
    np.testing.assert_array_equal(macro[me[meso]], macro)
    assert np.bincount(macro[me]).min() >= 3
    with pytest.raises(ValueError, match="part banks"):
        families(roots, np.zeros(len(roots), int), 10, 36)


def test_nested_guide_subdivision_keeps_every_seated_shaft_and_radius():
    curves = np.array(
        [[[0.0, 0, 0], [0.04, 0.02, 0], [0.061, 0.05, 0.013], [0.065, 0.04, 0.021]]],
        dtype="f4",
    )
    data = {"Bed": curves, "Bed_radius": np.array([[4e-5, 3e-5, 1e-5, 2e-6]], "f4")}
    for suffix in ("", "_radius"):
        dense = guide_array(data, [("Bed", 0)], suffix, 7)
        np.testing.assert_array_equal(dense[:, ::2], data["Bed" + suffix])
    with pytest.raises(ValueError, match="subdivision"):
        guide_array(data, [("Bed", 0)], "", 6)


def test_3d_deformation_is_bounded_and_does_not_fold_at_lattice_edges():
    origin = np.zeros(3)
    points = np.array([[0.05, 0.05, 0.05], [0.06, 0.05, 0.05], [0.04, 0.06, 0.05]])
    field = smooth_field(
        points,
        np.array([[2.0, 0, 0], [-2.0, 3.0, 0], [0, -1.0, 1.0]]),
        origin,
        (12, 12, 12),
        0.01,
    )
    bound = sum(
        np.linalg.norm(np.diff(field, axis=i), axis=-1).max() / 0.01 for i in range(3)
    )
    assert 0 < bound <= 0.75 + 1e-8
    assert (
        np.linalg.norm(displacement(field, np.array([[0.0, 0.0, 0.0]]), origin, 0.01))
        < 0.0001
    )


def test_outer_hull_excludes_enclosed_lock_holes_and_pushes_real_excess_inward():
    cam = {"projection": [[100, 0, 0, 32], [0, 100, 0, 32]]}
    y, x = np.mgrid[:65, :65]
    mass = (x - 32) ** 2 + (y - 32) ** 2 < 24**2
    ring = mass & ((x - 32) ** 2 + (y - 32) ** 2 > 12**2)
    env = outer_envelopes(
        {"front": cam},
        {"front": (np.zeros_like(mass), None)},
        {"front": (None, ring)},
        1,
    )
    assert env["front"][0][32, 32] == 0
    coarse = np.array(
        [[0.28, 0.0, 0], [0.285, 0.002, 0], [0.279, -0.001, 0], [0, 0, 0]]
    )
    origin = np.array([-0.03, -0.03, -0.03])
    f, metrics = envelope_field(
        coarse, {"front": cam}, env, 1, origin, (40, 10, 10), 0.01
    )
    delta = displacement(f, coarse, origin, 0.01)
    assert metrics["front"] > 2 and delta[0, 0] < 0
    np.testing.assert_allclose(delta[-1], 0, atol=1e-8)


def test_shell_collar_preserves_independent_roots_and_limits_floating_tips():
    from scipy.spatial import cKDTree

    volume = object.__new__(FlowVolume)
    volume.center = np.zeros(3)
    volume.valid_directions = np.array([[1.0, 0.0, 0.0]])
    volume.valid_tree = cKDTree(volume.valid_directions)
    volume.margin = np.zeros((2, 2))
    volume.sample = lambda table, d: np.full(d.shape[:-1], -1.0)
    points = np.array([[[0.0, 0.1, 0.0], [0.0, 0.1, 0.0], [0.0, 0.1, 0.0]]])
    constrained = volume.collar(points, 0.001, np.array([0.0, 0.5, 1.0]))
    np.testing.assert_array_equal(constrained[:, 0], points[:, 0])
    np.testing.assert_allclose(np.linalg.norm(constrained, axis=-1), 0.1)
    assert np.linalg.norm(constrained[0, -1] - [0.1, 0, 0]) <= 0.0011


def test_pose_root_measurement_is_independent_of_authored_first_control_point():
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    mesh = Surface(xyz, [[0, 1, 2]])
    curves = np.array(
        [[[0.201, 0.3, 0], [0.201, 0.32, 0.002], [0.201, 0.34, 0.004]]], dtype="f4"
    )

    class EmptySweep:
        def query(self, vertices, triangles, paths, radii):
            return np.zeros((len(paths), paths.shape[1] - 1), bool)

    _, _, _, error = verify_batch(
        EmptySweep(), mesh, curves, np.zeros((1, 3)), [0], np.array([[0.2, 0.3, 0]])
    )
    assert error[0] == pytest.approx(0.001, abs=1e-7)


def test_crossing_requires_both_finite_spans_and_retains_physical_depth_order():
    a = np.array([[0, 0, 0]] * 3)
    b = np.array([[1, 0, 0]] * 3)
    c = np.array([[0.5, -1, 0.02], [1.8, -1, -0.04], [0.5, -1, -0.03]])
    d = c + [0, 2, 0]
    crossing, depth = crossing_depth(a, b, c, d, np.array([0, 0, 1]))
    np.testing.assert_array_equal(crossing, [True, False, True])
    np.testing.assert_allclose(depth[crossing], [-0.02, 0.03])


def test_lock_ridges_stay_on_the_shell_while_siblings_recede_above_the_scalp():
    class Shell:
        center = np.zeros(3)
        skin = "skin"
        relief = "relief"

        def sample(self, table, radial):
            return (
                np.full(radial.shape[:-1], 0.09)
                if table == self.skin
                else radial[..., 1]
            )

    s = np.linspace(0, 1, 31)
    phi = np.linspace(-0.5, 0.5, 6)
    axes = np.column_stack((np.cos(phi), np.sin(phi), phi * 0))
    paths = axes[:, None] * (0.1 + 0.01 * s[:, None])
    shifted = recess_sublocks(Shell(), paths, np.repeat([0, 1], 3), s)
    np.testing.assert_array_equal(shifted[:, 0], paths[:, 0])
    np.testing.assert_allclose(shifted[[2, 5]], paths[[2, 5]])
    retreat = np.linalg.norm(paths[:, -1] - shifted[:, -1], axis=1)
    np.testing.assert_allclose(retreat[[0, 3]], 0.009)
    assert (np.linalg.norm(shifted, axis=-1) > 0.09).all()


def test_undercoat_reallocation_preserves_outer_fibres_and_singleton_locks():
    radii = np.array([0.08, 0.09, 0.1, 0.11, 0.07, 0.14])
    pts = np.zeros((len(radii), 5, 3))
    pts[:, :, 0] = radii[:, None]
    families = np.array([0, 0, 0, 0, 1, 2])
    keep = deepest_shafts(pts, families, np.zeros(3), 2)
    np.testing.assert_array_equal(keep, [False, False, True, True, True, True])
    with pytest.raises(ValueError, match="entire wet lock"):
        deepest_shafts(pts, families, np.zeros(3), 4)

"""Synthetic controls for binding four physical anatomical layers."""

import numpy as np

from workbench.hair_engine.layered_review import crown
from workbench.hair_engine.layered_trial import GROUPS, physical_guides


def test_part_bank_samples_the_continuous_curve_between_artist_controls():
    from workbench.hair_engine.ribbon_rig import part_sites

    controls = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.09, 0.0]])
    sites = part_sites(controls, 24, np.random.default_rng(22))
    along = sites[:, 0] + sites[:, 1]
    assert np.all(np.diff(along) > 0)
    assert np.max(np.diff(along)) < 0.008
    assert len(np.unique(sites, axis=0)) == 24


def test_card_rail_rotation_preserves_strip_elevation_and_rigid_pose():
    from workbench.hair_engine.card_clearance import move_rails

    head = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tri = np.array([[0, 1, 2]])
    pts = np.random.default_rng(6).random((2, 5, 3, 3))
    host = np.zeros((2, 3), int)
    bary = np.full((2, 3, 3), 1 / 3)
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = move_rails(pts, host, bary, tri, head, head @ rotation + 1)
    np.testing.assert_allclose(moved, pts @ rotation + 1)


def test_simulation_guide_is_a_qualified_fibre_from_its_own_layer_and_lock():
    data = {}
    for i, group in enumerate(GROUPS):
        points = np.zeros((9, 5, 3), "f4")
        points[:, :, 0] = np.arange(9)[:, None]
        points[:, :, 1] = i
        points[:, :, 2] = np.linspace(0, 0.17, 5)
        data[group] = points
        for key, array in {
            "radius": np.full((9, 5), 0.000045, "f4"),
            "host": np.arange(9),
            "bind": np.zeros((9, 3), "f4"),
            "uv": np.zeros((9, 2), "f4"),
            "optical": np.zeros(9, "u4"),
            "lock": np.repeat([0, 1, 2], [1, 3, 5]),
        }.items():
            data[group + "_" + key] = array
    physical_guides(data)
    for g, group in enumerate(GROUPS):
        gids = data[group + "_ids"]
        active = data[group + "_weights"] > 0
        labels = data["Guides_family"][gids]
        assert np.all(labels[..., 0][active] == g)
        assert np.all((labels[..., 1] == data[group + "_lock"][:, None])[active])
        owners = data["Guides_family"][:, 0] == g
        np.testing.assert_array_equal(
            data["Guides"][owners], data[group][data["Guides_owner"][owners]]
        )


def test_crown_statistic_ignores_single_wisps_and_uses_supported_columns():
    mask = np.zeros((80, 130), bool)
    mask[23:60, 20:110] = True
    mask[4:23, 51] = True
    assert crown(mask) == 23
    assert crown(np.zeros_like(mask)) is None


def test_oblique_section_measures_real_bundle_despite_axially_staggered_roots():
    from workbench.hair_engine.lock_sections import section_at

    rng = np.random.default_rng(19)
    n = 5000
    xy = rng.uniform([-0.0015, -0.0005], [0.0015, 0.0005], (n, 2))
    offsets = rng.uniform(-0.028, 0.028, n)
    arc = np.broadcast_to(np.linspace(0.0, 0.15, 19), (n, 19))
    paths = np.broadcast_to(np.c_[xy, offsets][:, None], (n, 19, 3)).copy()
    paths[..., 2] += arc
    width, depth, equal_arc_radius, crossed = section_at(paths, arc, 0.5)
    assert abs(width - 2.7) < 0.06
    assert abs(depth - 0.9) < 0.04
    assert equal_arc_radius > 12
    assert crossed == 1

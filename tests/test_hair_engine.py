"""Synthetic controls for the two-patch scalp authoring and interchange boundary."""

import numpy as np
import pytest
from workbench.hair_engine.heat import field, distribution
from workbench.hair_engine.guides import allocate
from workbench.hair_engine.collision import hero_contacts, segment_distance
from workbench.hair_engine.review import compare


def test_heat_field_has_metric_units_and_does_not_bridge_disconnected_skin():
    x, y = np.meshgrid(np.arange(12) * 0.001, np.arange(8) * 0.001)
    v = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    idx = np.arange(len(v)).reshape(x.shape)[:-1, :-1].ravel()
    t = np.vstack(
        (
            np.stack((idx, idx + 1, idx + 13), axis=1),
            np.stack((idx, idx + 13, idx + 12), axis=1),
        )
    )
    phi, flow = field(
        np.vstack((v, v + [0, 0, 1])), np.vstack((t, t + len(v))), np.arange(8) * 12
    )
    assert np.isinf(phi[len(v) :]).all()
    np.testing.assert_allclose(phi[: len(v)].reshape(x.shape)[4], x[4], atol=3.0e-5)
    assert np.median(flow[: len(t), 0]) > 0.99


def test_signed_hairline_distributions_overlap_without_terminal_edge_wires():
    distance = np.linspace(-0.005, 0.025, 301)
    p = distribution(distance)
    np.testing.assert_allclose(p.sum(1), 1)
    assert not p[distance < 0.005, 2].any()
    assert np.all(p[distance < 0, 0] == 1)
    assert np.any((p[:, 0] > 0) & (p[:, 1] > 0)) and np.any(
        (p[:, 1] > 0) & (p[:, 2] > 0)
    )
    assert abs(np.diff(p, axis=0)).max() < 0.026


def test_allocation_keeps_subribbons_and_tiny_layers_with_coincident_roots():
    rng = np.random.default_rng(7)
    data = {"Main": rng.normal(size=(42, 3, 3)), "Baby": np.zeros((1, 3, 3))}
    data["Main_lock"] = np.repeat([1, 2, 3], [2, 10, 30])
    data["Baby_lock"] = np.array([2])
    chosen, mapping = allocate(data, ("Main", "Baby"), 12)
    assert len(chosen) == len(set(chosen)) == 12
    for name, (idx, w) in mapping.items():
        for i in range(len(idx)):
            assert np.isclose(w[i].sum(), 1)
            assert all(
                chosen[j][0] == name
                and data[name + "_lock"][chosen[j][1]] == data[name + "_lock"][i]
                for j in idx[i][w[i] > 0]
            )
    with pytest.raises(ValueError, match="budget"):
        allocate(data, ("Main", "Baby"), 3)


def test_segment_clearance_includes_skew_and_parallel_capsules():
    a, b, c, d = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0.25], [0, 1, 0.25]], float)
    assert segment_distance(a, b, c, d) == pytest.approx(0.25)
    assert segment_distance(a, b, a + [0, 2, 0], b + [0, 2, 0]) == pytest.approx(2)
    p = np.array([[a, b], [c, d]])
    assert len(hero_contacts(p, np.full((2, 2), 0.10))) == 0
    assert hero_contacts(p, np.full((2, 2), 0.13)).tolist() == [[0, 1]]


def test_matte_coverage_counts_missing_hair_and_reports_spill_separately():
    ref = np.array([[1, 1, 0], [1, 1, 0]], bool)
    alpha = np.array([[0.9, 0.51, 1], [0, 0.5, 0]])
    q = compare(ref, alpha)
    assert q["recall"] == 0.75 and q["false_positive_pixels"] == 1
    assert q["iou"] == 0.6 and q["mean_opacity_over_photo_hair"] == pytest.approx(
        0.4775
    )


def test_hidden_far_side_of_clay_cannot_drive_a_lock():
    pytest.importorskip("warp")
    from workbench.hair_engine.sections import normal_cuts
    from workbench.hair_engine.surface import Surface

    p = np.array([[-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0]])
    t = np.array([[0, 1, 2], [1, 3, 2]])
    camera = {"projection": [[1, 0, 0, 0], [0, 1, 0, 0]], "toward_camera": [0, 0, 1]}
    with pytest.raises(ValueError, match="far side"):
        normal_cuts(
            Surface(p - [0, 0, 0.02], t),
            Surface(p, t),
            camera,
            np.column_stack((np.linspace(-0.5, 0.5, 49), np.zeros(49))),
        )


def test_mixed_sampling_in_legacy_guides_preserves_follicles_and_tip_radius():
    from workbench.hair_engine.guides import copy_selected

    data = {
        "Baby": np.array([[[0, 0, 0], [0.0, 0.001, 0]]]),
        "Baby_radius": np.array([[0.00002, 0.000001]]),
        "Baby_host": np.array([9]),
        "Baby_bind": np.array([[0.2, 0.3, 0]]),
    }
    copy_selected(data, [("Baby", 0)], 5)
    np.testing.assert_allclose(data["Guides"][0, [0, -1]], data["Baby"][0])
    np.testing.assert_allclose(
        data["Guides_radius"][0, [0, -1]], data["Baby_radius"][0]
    )
    np.testing.assert_array_equal(data["Guides_host"], [9])


def test_interlayer_clearance_finds_a_hero_inside_an_undercoat_segment():
    from workbench.hair_engine.collision import interlayer_contacts

    p = np.array([[[-0.001, 0, 0], [0.001, 0, 0]]])
    q = np.array(
        [
            [[0, -0.002, 0.00005], [0, 0.002, 0.00005]],
            [[0, -0.002, 0.002], [0, 0.002, 0.002]],
        ]
    )
    hits = interlayer_contacts(p, np.full((1, 2), 0.00003), q, np.full((2, 2), 0.00003))
    assert hits.tolist() == [[0, 0]]

"""Synthetic controls for the two-patch scalp authoring and interchange boundary."""

import numpy as np
import pytest
from workbench.hair_engine.heat import field, distribution
from workbench.hair_engine.guides import allocate
from workbench.hair_engine.collision import hero_contacts, segment_distance
from workbench.hair_engine.review import compare


def test_taper_uses_physical_length_and_survives_widening_native_tip():
    from workbench.hair_engine.ribbon import tapered_axis

    s = np.linspace(0, 1, 68) ** 1.4
    for raw in (1 + s, 2 + 0.8 * np.sin(s * 18)):
        fitted = tapered_axis(s, raw)
        assert np.all(np.diff(fitted[s >= 0.60]) <= 0)
        assert fitted[-1] < 0.005 * np.interp(0.60, s, fitted)
        assert fitted[0] > 0.45 * max(fitted)


def test_transported_sections_keep_orientation_despite_reversed_cut_normals():
    from workbench.hair_engine.ribbon import frames

    t = np.linspace(0, 1, 64)
    c = np.column_stack((t, 0.1 * np.sin(3 * t), 0.2 * t**2))
    up = np.tile([0.0, 0.0, 1.0], (len(c), 1))
    up[22:30] *= -1
    left, normal = frames(c, up)
    assert np.min(np.sum(left[1:] * left[:-1], axis=1)) > 0.99
    np.testing.assert_allclose((normal * left).sum(1), 0, atol=1.0e-8)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1)


def test_visible_share_uses_camera_sample_mass_and_excludes_uncovered_pixels():
    from workbench.hair_engine.comparison import visible

    ids = np.array([[[0.1, 0.6, 0.2], [0.1, 0, 0]], [[0, 0.2, 0.3], [1, 0, 0]]])
    m = np.array([[True, True], [True, False]])
    row = visible(ids, m)
    assert row["visible_canopy_share"] == pytest.approx(1.3 / 1.5)
    assert row["largest_missing_component_px"] == 1
    assert row["hair_recall"] == pytest.approx(2 / 3)


def test_nape_trace_ends_at_the_photographed_edge_inside_each_seed_window():
    from workbench.hair_engine.image_flow import nape_traces

    h, w = 120, 90
    y, x = np.mgrid[:h, :w]
    edge = 86 + np.rint(6 * np.sin(x / 6))
    mask = (y < edge) & (x > 6) & (x < 85)
    im = np.where(mask[:, :, None], (18, 21, 24), (151, 174, 189)).astype("u1")
    traces = nape_traces(im, mask, (12, 20, 78, 105), 8, 49)
    assert len(traces) >= 7
    for path in traces:
        tx, ty = np.rint(path[-1]).astype(int)
        assert mask[ty, tx] and not mask[ty + 1, tx]
        assert np.all(np.diff(np.array(path)[:, 1]) > 0)


def test_steep_root_bridge_keeps_attachment_tangent_and_rounds_first_bend():
    pytest.importorskip("warp")
    from workbench.hair_engine.fibres import round_emergence
    from workbench.strand_binding import unit

    t = np.linspace(0, 0.028, 49)
    curve = np.stack((t, 0 * t, 0.7 * t), axis=1)[None]
    curve[:, 1] = [0.00018, 0, 0]
    original = curve.copy()
    rounded = round_emergence(curve)
    np.testing.assert_array_equal(rounded[:, 0], original[:, 0])
    np.testing.assert_array_equal(rounded[:, 9:], original[:, 9:])
    tang = unit(np.diff(rounded, axis=1))
    np.testing.assert_allclose(tang[0, 0], [1, 0, 0], atol=1.0e-8)
    assert (
        np.rad2deg(np.arccos((tang[0, :9] * tang[0, 1:10]).sum(1).clip(-1, 1))).max()
        < 20
    )


def test_damp_sublocks_stay_in_the_ellipse_without_parallel_lanes():
    from workbench.hair_engine.ribbon import flock

    rng = np.random.default_rng(23)
    u = np.linspace(-0.99, 0.99, 120)
    v = 0.5 * np.sqrt(1 - u * u)
    f = np.broadcast_to(np.linspace(0, 1, 49), (len(u), 49))
    sub, x, y = flock(u, v, f, rng)
    np.testing.assert_allclose(x[:, 0], u)
    np.testing.assert_allclose(y[:, 0], v)
    assert np.hypot(x, y).max() <= 1 + 1.0e-10
    assert len(np.unique(sub)) == 3
    assert np.std(x[:, 22] - x[:, 8]) > 0.04


def test_filament_classes_keep_dark_fibres_inside_a_glancing_lock():
    pytest.importorskip("warp")
    from workbench.hair_engine.optics import filament_classes

    samples = np.zeros((36, 49, 3))
    samples[:, :, 0] = np.arange(36)[:, None]
    samples[:, :, 1] = np.arange(49)[None, :]
    cam = {"projection": [[1, 0, 0, 0], [0, 1, 0, 0]]}
    signal = np.broadcast_to(np.arange(36, dtype=float), (49, 36))
    classes = filament_classes(samples, cam, signal, np.zeros(36, int), {0: 3})
    assert set(classes) == {1, 2, 3}
    assert classes[0] == 1 and classes[-1] == 3
    assert np.all(np.diff(classes) >= 0)


def test_undercoat_budget_preserves_the_nearest_witness_and_singleton_roots():
    from workbench.hair_engine.guides import redundant_undercoat

    p = np.zeros((5, 6, 3))
    p[:, :, 0] = np.array([0, 1.0e-7, 0.1, 0.2, 0.2])[:, None]
    keep = redundant_undercoat(p, [0, 0, 0, 0, 1], [0, 0, 0, 1, 1], 1)
    assert keep.sum() == 4 and keep[:2].sum() == 1 and np.all(keep[2:])
    with pytest.raises(ValueError, match="insufficient"):
        redundant_undercoat(p, np.arange(5), np.ones(5), 1)


def test_optical_fit_carries_reflectance_and_coat_to_the_portable_lobe(tmp_path):
    pytest.importorskip("warp")
    import json
    from workbench.hair_engine.exchange import palette

    swatch = tmp_path / "swatch.json"
    base = [0.012, 0.01, 0.009]
    swatch.write_text(
        json.dumps(
            {"NV_materials_hair": {"baseColor": base, "diffuseReflectionTint": base}}
        )
    )
    cfg = {
        "optical_calibration": swatch,
        "optical_fit": {
            "Damp lock": {"reflectance_gain": 0.5, "roughness": 0.2, "coat": 0.4}
        },
    }
    row = next(r for r in palette(cfg) if r["name"] == "Damp lock")
    np.testing.assert_allclose(row["nv"]["baseColor"], np.array(base) * 0.90 * 0.5)
    assert row["nv"]["longitudinalRoughness"] == pytest.approx(0.16)
    cfg["optical_fit"]["Damp lock"]["reflectance_gain"] = -1
    with pytest.raises(ValueError, match="physical material range"):
        palette(cfg)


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
            photographic_tip=True,
            seated_hairline=True,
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

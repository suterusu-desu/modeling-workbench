"""Locked optical material mass, stable IDs, and segment/crop intersection regression tests."""

import numpy as np
import pytest

from workbench.hair_engine.wetness import assign, projected_protection, shoulder_order


def test_each_family_preserves_classes_and_frozen_rows_under_permutation():
    ids = np.array([51, 9, 33, 14, 6, 13])
    classes = np.array([3, 1, 2, 1, 2, 3])
    families = np.array([0, 0, 0, 1, 1, 1])
    ranks = np.array([0.0, 0.0, 1.0, 0.4, 0.2, 0.1])
    freeze = np.array([True, False, False, False, False, False])
    r = assign(classes, families, ranks, freeze, ids)
    assert r[0] == 3
    for f in np.unique(families):
        np.testing.assert_array_equal(
            np.sort(r[families == f]), np.sort(classes[families == f])
        )
    p = np.array([4, 1, 5, 0, 2, 3])
    rr = assign(classes[p], families[p], ranks[p], freeze[p], ids[p])
    np.testing.assert_array_equal(rr[np.argsort(p)], r)


def test_shaft_spans_protected_crop_and_radius_widens_coverage():
    m = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    camera = {"projection": m, "pixel_scale_per_m": 1}
    p = np.array(
        [
            [[-2, 3, 0], [6, 3, 0]],
            [[-2, 9.5, 0], [6, 9.5, 0]],
            [[-2, 4.5, 0], [6, 4.5, 0]],
        ],
        "f4",
    )
    radius = np.array([[0.1, 0.1], [0.2, 0.2], [0.6, 0.6]], "f4")
    assert projected_protection(p, radius, camera, [1, 2, 4, 4], 0).tolist() == [
        True,
        False,
        True,
    ]


def test_duplicate_stable_ids_are_rejected_before_inverse_ranking():
    p = np.broadcast_to(np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]]), (2, 2, 3))
    with pytest.raises(ValueError, match="unique"):
        shoulder_order(p, np.zeros(2, int), [0, 0, 0], [1, 1])


def test_photo_rail_can_only_claim_wet_inventory_in_its_own_family():
    from workbench.hair_engine.wetness import rail_assignment

    classes = np.array([1, 3, 2, 2, 2, 4])
    families = np.array([2, 2, 2, 3, 3, 3])
    rank = np.array([0.1, 0.3, 0.2, 3.5, 0.4, 1.5])
    ids = np.arange(6)
    rail = np.array([True, False, True, False, False, False])
    result = rail_assignment(classes, families, rank, rail, ids)
    assert result.tolist() == [2, 1, 3, 4, 2, 2]
    np.testing.assert_array_equal(result[3:], assign(classes, families, rank)[3:])
    with pytest.raises(ValueError, match="ownership"):
        rail_assignment(classes, families, rank, rail[:-1], ids)


def test_directional_glint_gate_distinguishes_parallel_from_crossings():
    pytest.importorskip("cv2")
    from workbench.hair_engine.native_glint import directional_matches, luminous_ridges

    y, x = np.mgrid[:56, :56]
    mask = (x > 5) & (x < 50) & (y > 5) & (y < 50)

    def features(distance):
        return luminous_ridges(28 + 65 * np.exp(-(distance**2) / (2 * 1.5**2)), mask, 6)

    reference = features(x - 24)
    parallel = features(x - 26)
    crossing = features(y - 24)
    assert len(reference[0]) >= 30
    assert directional_matches(reference, parallel)[0].mean() > 0.95
    assert not directional_matches(reference, crossing)[0].any()


def test_packet_lineage_survives_fairing_but_not_a_new_owner(tmp_path):
    import json

    from workbench.hair_engine.packet_lineage import lineage
    from workbench.trials import fingerprint

    points = np.zeros((3, 3, 3), "f4")
    original = tmp_path / "packet.npz"
    replacement = tmp_path / "temple.npz"
    fairing = tmp_path / "fairing.npz"

    def write(path, rows, heights):
        xyz = points[rows].copy()
        xyz[:, 1:, 2] = np.asarray(heights)[:, None]
        np.savez(path, G_rows=rows, G_points=xyz)
        points[rows] = xyz

    write(original, [0, 1], [2.0, 3.0])
    write(replacement, [1], [4.0])
    write(fairing, [0, 1], [2.1, 4.1])
    assembly = tmp_path / "assembly.json"
    assembly.write_text(
        json.dumps(
            {
                "regions": [
                    {"path": str(p), "sha256": fingerprint(p)}
                    for p in (original, replacement, fairing)
                ]
            }
        )
    )
    assert lineage("G", points, original, assembly, [fairing]).tolist() == [
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="reconstruct"):
        lineage("G", points + 0.01, original, assembly, [fairing])

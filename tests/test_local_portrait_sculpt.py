"""Metric boundaries of a native lower-face and contour-groom trial."""

import numpy as np

from workbench.hair_author.contour_locks import fair_crown, ribbon_side, seat_nape
from workbench.hair_author.projection import Mesh
from workbench.metahuman.vermilion_border import root_margin


def test_lip_profile_counts_an_interior_gap_at_either_profile_orientation():
    from workbench.metahuman.native_frame import profile_gaps

    skin = np.array(
        [[0, 1, 1, 0, 1, 0], [1, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=bool
    )
    assert profile_gaps(skin) == profile_gaps(skin[:, ::-1]) == 3


def test_vermilion_margin_uses_roots_and_includes_corner_endpoints():
    upper = np.array([[0, -0.02, 0], [0, 0, 0.005], [0, 0.02, 0]])
    lower = upper * [1, 1, -1]
    roots = np.array([[0.001, 0.0204, 0], [0.001, 0, 0.00531], [0.002, 0, 0]])
    np.testing.assert_allclose(
        root_margin(roots, upper, lower), [0.40, 0.31, -4.85071], atol=0.0001
    )
    assert root_margin(roots + np.array([0.01, 0, 0]), upper, lower)[2] < 0


def test_nape_seats_free_ends_without_moving_roots():
    verts = [
        [-0.04, -0.06, 0],
        [-0.04, 0.06, 0],
        [-0.04, 0.06, 0.18],
        [-0.04, -0.06, 0.18],
    ]
    mesh = Mesh(verts, [[0, 1, 2], [0, 2, 3]])
    line = np.array(
        [[[-0.080, 0, 0.10], [-0.085, 0, 0.063], [-0.095, 0, 0.040]]], dtype=float
    )
    root = line[0, 0].copy()
    seat_nape(
        line,
        mesh,
        np.array([[0.0, -0.06, 0.09], [0.0, -0.07, 0.145]]),
        np.array([0.0, 0.5, 1.0]),
    )
    np.testing.assert_array_equal(line[0, 0], root)
    assert -0.048 < line[0, -1, 0] < -0.04


def test_ribbon_frame_keeps_orientation_across_a_radial_inflection():
    u = np.linspace(-1, 1, 29)
    points = np.stack([1 + 0.10 * u, 0.02 * u**2, 0.04 * u**3], axis=-1)[None]
    side = ribbon_side(points, np.zeros(3))
    assert np.all(np.sum(side[:, 1:] * side[:, :-1], axis=-1) > 0)


def test_crown_fairing_removes_backtracking_only_on_the_near_profile():
    camera = {
        "projection": [[1000, 0, 0, 0], [0, 0, 1000, 0]],
        "toward_camera": [0, -1, 0],
    }
    u = np.linspace(0, 1, 28)
    x = (170 - 130 * u + 34 * np.sin(4 * np.pi * u) * np.sin(np.pi * u)) / 1000
    shape = np.column_stack((x, np.full_like(u, -0.08), 0.15 + 0.20 * u))
    guides = np.stack((shape, shape * [1, -1, 1]))
    before = guides.copy()
    assert fair_crown(guides, camera, [0, 140, 240, 355]) == [0]
    np.testing.assert_allclose(guides[0, [0, -1]], before[0, [0, -1]])
    np.testing.assert_array_equal(guides[:, :, 1], before[:, :, 1])
    np.testing.assert_array_equal(guides[1], before[1])
    assert np.any(np.diff(before[0, :, 0]) > 0)
    assert np.all(np.diff(guides[0, :, 0]) < 0)


def test_swept_probe_distinguishes_lip_from_host_follicle(tmp_path):
    from workbench.strand_clearance import Probe

    face = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype="f4")
    tri = np.array([[0, 1, 2]])
    shaft = np.array([[[0, 0, 0.00002], [0, 0, 0.0002]]])
    radius = np.array([[0.00004, 0.00002]])
    probe = Probe(tmp_path)
    assert not probe.query(face, tri, shaft, radius).any()
    assert probe.query(face, tri, shaft, radius, seated=False).all()

"""Synthetic metric surface and cross-section checks for lock extraction."""

import numpy as np

from workbench.hair_author.lock_graph import surface_graph, watershed
from workbench.hair_author.lock_profiles import contour, cross_sections, face_partition


def curved_patch():
    z, x = np.mgrid[0:23, 0:15]
    v = np.column_stack(
        [x.ravel() * 0.002, (0.004 * np.sin(z * 0.16)).ravel(), z.ravel() * 0.003]
    )
    a = (z[:-1, :-1] * x.shape[1] + x[:-1, :-1]).ravel()
    t = np.vstack(
        (np.column_stack((a, a + 1, a + 16)), np.column_stack((a, a + 16, a + 15)))
    )
    return v, t


def test_watershed_face_coverage_is_deterministic():
    v, t = curved_patch()
    mesh = surface_graph(v, t, v[-15:], cell=0.001)
    for guided in (False, True):
        first = watershed(mesh, [], 6, guided)
        labels = face_partition(mesh, v, t, first)
        assert set(labels) == set(range(6))
        assert len(labels) == len(t)
        assert np.array_equal(first, watershed(mesh, [], 6, guided))


def test_sections_intersect_source_triangle_edges():
    v, t = curved_patch()
    q = contour(v[t], v[t, 2], 0.028)
    assert np.allclose(q[:, 2], 0.028)
    assert np.isclose(np.ptp(q[:, 0]), 0.028)
    ctr, clouds = cross_sections(v, t, v[:, 2])
    assert len(ctr) == len(clouds) == 20
    assert np.ptp(ctr[:, 1]) > 0.004
    assert np.all(np.diff(ctr[:, 2]) > 0)


def test_photo_wisp_tracks_curved_line_to_tip_and_excludes_horizontal_brow():
    import cv2

    from workbench.hair_author.wisps import image_paths

    y, x = np.indices((480, 420))
    rgb = np.full((480, 420, 3), [190, 137, 107], np.uint8)
    cap = (y < 115) | ((x < 70) & (y < 345))
    rgb[cap] = [32, 32, 32]
    rows = np.arange(95, 271)
    hair = np.c_[100 + np.rint(16 * np.sin((rows - 95) / 80)), rows].astype(np.int32)
    cv2.polylines(rgb, [hair], False, (23, 22, 21), 2)
    cv2.line(rgb, (255, 180), (295, 180), (25, 22, 19), 5)
    curves = image_paths(rgb, cap, np.ones_like(cap), 400)
    assert len(curves) == 1
    assert np.linalg.norm(curves[0][-1] - hair[-1]) < 7
    assert curves[0][:, 0].max() < 130


def test_profile_reconstructs_measured_twisted_ellipse_half_axes():
    from workbench.hair_author.envelopes import directions
    from workbench.hair_author.lock_profiles import profile_axes

    p = np.column_stack((np.full(20, 0.04), np.zeros(20), np.linspace(0.08, 0.16, 20)))
    lateral, depth = directions(p, np.zeros(3))
    t = np.arange(128) * 2 * np.pi / 128
    angle = np.linspace(0.15, 0.65, 20)
    sections = []
    for point, lat, deep, phi in zip(p, lateral, depth, angle):
        major = np.cos(phi) * lat + np.sin(phi) * deep
        minor = -np.sin(phi) * lat + np.cos(phi) * deep
        sections.append(
            point
            + 0.006 * np.cos(t)[:, None] * major
            + 0.002 * np.sin(t)[:, None] * minor
        )
    profile = profile_axes(p, sections, np.zeros(3), 0.002)
    assert np.allclose(profile[:, 0], 12, atol=0.12)
    assert np.allclose(profile[:, 1], 4, atol=0.05)
    assert np.allclose(np.abs(np.cos(profile[:, 2] - angle)), 1)


def test_photo_trace_error_measures_segments_and_observed_tip_separately():
    from workbench.hair_author.wisps import trace_error

    receipt = trace_error([[5, 2], [13, 4]], [[0, 0], [10, 0]], [11, 0])
    assert np.isclose(receipt["median_px"], 3.5)
    assert receipt["max_px"] == 5.0
    assert receipt["worst_observation_px"] == [13.0, 4.0]
    assert receipt["tip_error_px"] == 1.0


def test_contours_preserve_empty_space_between_disjoint_solid_tips():
    from workbench.hair_author.section_occupancy import sections

    t = np.arange(32) * np.pi / 16
    rings = []
    for x in (-0.014, 0.014):
        bottom = np.column_stack(
            (x + 0.002 * np.cos(t), 0.001 * np.sin(t), np.full(32, -0.01))
        )
        top = bottom.copy()
        top[:, 2] = 0.01
        for i in range(32):
            k = (i + 1) % 32
            rings.extend(((bottom[i], bottom[k], top[k]), (bottom[i], top[k], top[i])))
    e = np.eye(3)
    cuts = sections(np.array(rings), np.zeros(3), e[2], e[0], e[1], 0.0001)
    assert len(cuts) == 2
    assert np.allclose(sorted(x[0][0] for x in cuts), [-0.014, 0.014], atol=0.00001)
    for _, diameter, _, _ in cuts:
        assert np.allclose(diameter, [4, 2], atol=0.08)

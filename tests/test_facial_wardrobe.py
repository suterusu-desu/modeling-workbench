import numpy as np
import pytest

from workbench.hair_import.facial_check import transported_curves
from workbench.hair_import.facial_review import sparse_length
from workbench.hair_import.facial_studio import native_camera
from workbench.hair_import.facial_trim import (
    brow_trim,
    brush_field,
    cut_strands,
    vermilion_roots,
)


def camera():
    return {
        "projection": [[10.0, 0, 0, 5], [0, 10.0, 0, 7]],
        "toward_camera": [0.0, 0, 1.0],
        "size": [30, 30],
        "pixel_scale_per_m": 10.0,
    }


def test_native_sheet_camera_inverts_the_documented_uniform_framing():
    cam = camera()
    cell = native_camera(cam, {"uniform_scale": 2, "translation_xy": [3, 1]}, 15)
    xyz = np.array([1.5, 0.5, 2.0, 1.0])
    assert np.allclose(
        np.asarray(cell["projection"]) @ xyz,
        (np.asarray(cam["projection"]) @ xyz - [3, 1]) / 2,
    )
    assert cell["toward_camera"] == cam["toward_camera"] and cell["size"] == [15, 15]


def test_feathered_root_mask_and_interpolated_native_tip():
    field = brush_field([(6, 12, 4), (17, 12, 4)], 25)
    assert field[12, 10] > 0.99 and 0 < field[16, 10] < 0.5 and field[21, 10] == 0
    xyz = np.asarray([[0, 0, 0], [0, 0, 0.001], [0, 0, 0.003], [0, 0, 0.008]], "f4")
    n, p, r = cut_strands(np.array([4]), xyz, np.ones(4) * 0.005, xyz[:, 2], [0], [4.0])
    assert n.tolist() == [4] and np.array_equal(p[:3], xyz[:3])
    assert p[-1, 2] == pytest.approx(0.004) and r[-1] == 0 and r[0] > 0


def test_vermilion_excludes_only_roots_and_brow_filter_only_touches_outer_tail():
    cam = camera()
    edge = np.array([[0, 0, 0], [1, 0, 0]])
    inner = edge + [0, 0.5, 0]
    assert vermilion_roots(
        np.array([[0.5, 0.2, 0], [0.5, -0.1, 0], [1.2, 0.2, 0]]), cam, edge, inner
    ).tolist() == [True, False, False]
    points = np.array(
        [
            [[0.8, -0.4, 0], [0.9, -0.4, 0]],
            [[0.2, -0.3, 0], [0.2, -0.3, 0]],
            [[0.8, 0.2, 0], [0.8, 0.1, 0]],
        ]
    )
    assert brow_trim(
        points,
        cam,
        edge,
        {"outer_fraction": 0.5, "root_margin_px": 1, "tip_margin_px": 2},
    ).tolist() == [False, True, True]


def test_curved_artist_shaft_follows_triangle_with_its_unmodified_signed_offset():
    triangle = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    xyz = np.array([[0.2, 0.3, -0.001], [0.2, 0.3, 0.007], [0.21, 0.3, 0.011]])
    rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    shift = np.array([0.1, 0.3, 0.2])
    p = transported_curves(
        xyz, [3], triangle, triangle @ rot + shift, [[0.5, 0.2, 0.3]], [[0, 0, -0.001]]
    )
    assert np.allclose(p, xyz @ rot + shift)


def test_low_coverage_span_counts_consecutive_stations_only():
    ticks = np.arange(0, 28, 4)
    assert sparse_length(ticks, np.array([0.1, 0.0, 0.0, 0.05, 0.03, 0.06, 0.08])) == 8
    assert sparse_length(ticks, np.full(7, 0.1)) == 0

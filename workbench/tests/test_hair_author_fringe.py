"""Regression tests for photographic face-framing recovery and cubic clearance."""

import numpy as np
import pytest

from workbench.hair_author.edits import spline_samples
from workbench.hair_author.fringe import (
    _best_trace,
    _clear_visible_surface,
    _trace_separation,
)
from workbench.hair_author.projection import project


def test_depth_clearance_keeps_native_raster_xy_and_follicle():
    y, _ = np.indices((80, 100))
    surface = 0.012 * np.exp(-(((y - 37) / 6) ** 2))
    camera = {
        "projection": [[1000, 0, 0, 0], [0, 1000, 0, 0]],
        "toward_camera": [0.0, 0.0, 1.0],
    }
    yy = np.linspace(5, 72, 12)
    line = np.column_stack([np.full(len(yy), 0.030), yy * 0.001, np.zeros(len(yy))])
    lock = {"points_m": line.tolist()}
    _clear_visible_surface(lock, camera, surface, (0, 0, 100, 80))
    fitted = np.asarray(lock["points_m"])
    np.testing.assert_array_equal(line[0], fitted[0])
    np.testing.assert_allclose(
        project(camera, fitted), project(camera, line), atol=1e-9
    )
    cubic = spline_samples(lock, steps=12)
    z_ref = np.interp(cubic[:, 1] * 1000, np.arange(len(surface)), surface[:, 30])
    assert np.min(cubic[1:, 2] - z_ref[1:]) > 0.0
    assert np.max(fitted[:, 2]) < 0.025


def test_fringe_uses_distinct_bilateral_trace_next_to_existing_guide():
    y, x = np.indices((160, 160))
    known = np.column_stack([np.full(100, 90), np.arange(20, 120)])
    line = 70 + 3 * np.sin(y / 24)
    signal = 2.2 * np.exp(-(((x - line) / 1.9) ** 2)) + 2.4 * np.exp(
        -(((x - 90) / 2) ** 2)
    )
    traced = _best_trace(signal, np.ones_like(y, bool), y < 48, [known], known, 1)
    assert traced is not None
    assert traced[-1, 1] > 97
    assert np.max(abs(traced[:, 0] - (70 + 3 * np.sin(traced[:, 1] / 24)))) < 1.1
    assert _trace_separation(traced, known) > 15


def test_duplicate_comparison_uses_only_shared_rows():
    a = [[60, 2], [40, 22]]
    b = [[50, 12], [40, 22]]
    assert _trace_separation(a, b) == pytest.approx(0.0)
    assert _trace_separation(a, [[13, 30], [20, 60]]) is None

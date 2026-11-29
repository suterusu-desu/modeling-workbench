"""Gate 2 regressions for intrinsic fairing, reference separation, and frozen input seals."""

import numpy as np
import pytest

from workbench.hair_author.refinement import (
    bends,
    fair,
    frozen_report,
    improvement,
    stage,
)


def test_hairpin_repair_keeps_endpoints_and_a_broad_s_wave():
    u = np.linspace(0, 1, 24)
    x = np.column_stack(
        (0.11 * u, 0.014 * np.sin(2 * np.pi * u), 0.02 * np.sin(np.pi * u))
    )
    x[12] = x[10] - [0.001, 0, 0]
    assert bends(x)[0].max() > 130
    y, _, _ = fair(x)
    angles, forward = bends(y)
    np.testing.assert_equal(y[[0, -1]], x[[0, -1]])
    assert angles.max() < 65 and forward.min() > 0
    assert y[:12, 1].max() > 0.01 and y[12:, 1].min() < -0.01


def test_holdout_requires_independent_directional_and_mask_wins():
    base = {"front-left": {"iou": 0.5, "orientation_deg": 20}}
    new = {"front-left": {"iou": 0.53, "orientation_deg": 20}}
    assert not improvement(base, new)["front-left"]["improved"]
    new["front-left"]["orientation_deg"] = 19.99
    assert improvement(base, new)["front-left"]["improved"]
    new["front-left"]["iou"] = 0.50
    assert not improvement(base, new)["front-left"]["improved"]


def test_stage_rejects_writing_into_approved_baseline(tmp_path):
    for bad_output in (tmp_path, tmp_path / "child"):
        with pytest.raises(ValueError, match="separate"):
            stage(bad_output, tmp_path)


def test_frozen_holdout_cannot_rescore_an_edited_wire(tmp_path):
    (tmp_path / "locks.json").write_text("changed")
    with pytest.raises(ValueError, match="Frozen guides"):
        frozen_report(tmp_path, tmp_path, {"frozen_sha256": "0" * 64})


def test_connected_shell_needs_persistent_distinct_relief_crests():
    from types import SimpleNamespace

    from workbench.hair_author.refinement import ridge_tracks

    lateral, distance = np.meshgrid(
        np.linspace(-0.025, 0.025, 51), np.linspace(0, 0.08, 49)
    )
    relief = 0.003 * (
        np.exp(-(((lateral - 0.012) / 0.003) ** 2))
        + np.exp(-(((lateral + 0.012) / 0.003) ** 2))
    )

    def graph(z):
        points = np.column_stack((lateral.ravel(), distance.ravel(), z.ravel()))
        return SimpleNamespace(
            points=points,
            distance=distance.ravel(),
            cell=0.0025,
            origin=np.array([0, 0.04, -0.2]),
        )

    idx = np.arange(lateral.size)
    resolved = ridge_tracks(idx, graph(relief))
    assert len(resolved) == 2
    assert not ridge_tracks(idx, graph(np.zeros_like(relief)))

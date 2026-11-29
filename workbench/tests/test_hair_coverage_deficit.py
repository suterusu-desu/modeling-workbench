"""Projected physical coverage and directional overlap regression tests."""

from types import SimpleNamespace

import numpy as np
import pytest

from workbench.hair_author.coverage_deficit import CoverageView, _attractors
from workbench.hair_author.projection import Mesh


def test_projected_diameter_and_occlusion_use_same_world_scale():
    xyz = np.array(
        [[-0.025, -0.025, 0], [0.025, -0.025, 0], [0.025, 0.025, 0], [-0.025, 0.025, 0]]
    )
    head = Mesh(xyz, [[0, 1, 2], [0, 2, 3]])
    view = CoverageView(head, xyz, [[1, 0, 0], [0, 1, 0]], [0, 0, 1])
    p = np.array([[[-0.012, 0.0, 0.001], [0.012, 0.0, 0.001]]])
    r = np.array([[0.00004, 0.00004]])
    view.deposit(p, r, samples=40)
    assert view.mass.sum() == pytest.approx(
        (0.024 * view.scale) * (0.00008 * view.scale), rel=1e-5
    )
    p[:, :, 2] = -0.001
    old = view.mass.copy()
    view.deposit(p, r, samples=40)
    np.testing.assert_array_equal(view.mass, old)


def test_crown_shaft_directions_approach_surrounding_optical_deficit():
    xs = np.arange(-0.045, 0.047, 0.002)
    x, y = np.meshgrid(xs, xs)
    p = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    fol = SimpleNamespace(
        p=p, n=np.tile([0, 0, 1], (len(p), 1)), density=np.ones(len(p))
    )
    dist = np.linalg.norm(p, axis=1)
    demand = np.exp(-0.5 * (dist / 0.007) ** 2)
    towards, gain = _attractors(fol, demand)
    near = (dist > 0.012) & (dist < 0.017)
    dot = (towards[near] * (-p[near] / dist[near, None])).sum(1)
    assert np.median(dot) > 0.90
    assert np.median(gain[near]) > 0.70
    assert np.max(abs(towards[:, 2])) == 0.0

"""Numerical boundaries used by photo-driven portrait strands."""

import numpy as np
import pytest
from workbench.hair_author.geom_raycast import orbit
from workbench.metahuman.finalist_bristles import bristles
from workbench.metahuman.portrait_materials import register_pair


def test_camera_orbit_has_opencv_forward_and_exact_extrinsics():
    for az in range(0, 360, 20):
        eye, r, e = orbit(np.zeros(3), 1.32, 30, az)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose((e @ [*eye, 1])[:3], 0, atol=1e-12)
        np.testing.assert_allclose((e @ [0, 0, 0, 1])[:3], [0, 0, 1.32], atol=1e-12)


@pytest.mark.parametrize(
    "kind,limits",
    [
        ("Moustache", (3.5, 7)),
        ("Goatee", (3.5, 7.5)),
        ("JawStubble", (1.5, 4)),
        ("Sideburns", (4, 12)),
    ],
)
def test_photo_driven_bristles_retain_lengths_and_tips(kind, limits):
    rng = np.random.default_rng(44)
    p = rng.uniform(-0.02, 0.02, (100, 3))
    n = np.tile([1.0, 0.0, 0.0], (len(p), 1))
    line, r = bristles(p, n, kind, rng, np.zeros_like(n))
    length = np.linalg.norm(np.diff(line, axis=1), axis=2).sum(1) * 1000
    assert length.min() >= limits[0] - 1e-4 and length.max() <= limits[1] + 1e-4
    np.testing.assert_allclose(r[:, -1] / r[:, 0], 0.4, atol=1e-6)
    np.testing.assert_allclose(line[:, 0], p, atol=1e-8)


def test_shared_photo_frame_is_measured_with_heldout_features():
    rng = np.random.default_rng(82)
    im = rng.integers(0, 256, (360, 360, 3), dtype="u1")
    affine, receipt = register_pair(im, im.copy())
    np.testing.assert_allclose(affine, np.eye(2, 3), atol=1e-6)
    assert receipt["held_out_median_px"] < 0.01 and receipt["held_out"] >= 10

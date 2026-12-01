"""Regressions at the camera, physical bristle and LSS interchange boundaries."""

import numpy as np
import pytest

from workbench.hair_author.cameras import axes
from workbench.hair_author.finalist_camera import calibrated
from workbench.hair_author.finalist_fit import arc_factor
from workbench.hair_author.finalist_locks import triangulate
from workbench.hair_author.projection import project
from workbench.metahuman.finalist_bristles import bristles
from workbench.metahuman.finalist_pigment import surface_correction
from workbench.strand_lss import LineAsset


def camera(yaw, pitch=0, scale=3800):
    frame, toward = axes(yaw, pitch)
    return {
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "pixel_scale_per_m": scale,
        "toward_camera": toward.tolist(),
        "projection": np.c_[frame * scale, [626, 900]].tolist(),
    }


def test_facial_registration_recovers_camera_and_held_out_points():
    rng = np.random.default_rng(327)
    p = rng.uniform(-0.1, 0.1, (22, 3))
    actual = camera(17, 4, 3550)
    solved = calibrated(camera(37, 2), p[:12], project(actual, p[:12]))
    np.testing.assert_allclose(
        project(solved, p[12:]), project(actual, p[12:]), atol=1.0e-6
    )
    cams = {v: camera(a) for v, a in [("front", 0), ("right", -90)]}
    np.testing.assert_allclose(
        triangulate(cams, {v: project(c, p) for v, c in cams.items()}), p, atol=1.0e-9
    )


def test_root_pinning_and_coarse_downward_facial_fibres():
    roots = np.c_[np.zeros(64), np.linspace(-0.026, 0.026, 64), np.zeros(64)]
    normals = np.tile([1.0, 0.0, 0.0], (len(roots), 1))
    for name in ("Moustache", "Goatee", "JawStubble"):
        p, r = bristles(roots, normals, name, np.random.default_rng(47))
        np.testing.assert_allclose(p[:, 0], roots, atol=1e-8)
        assert (p[:, -1, 2] < p[:, 0, 2]).all()
        assert (np.diff(r, axis=1) < 0).all()
        assert r[:, 0].min() >= 45e-6 and r[:, 0].max() <= 55e-6
        assert (arc_factor(p)[:, 0] == 0).all()
        if name == "Moustache":
            ends = p[:, -1] - p[:, 0]
            lateral = abs(roots[:, 1]) > 0.008
            assert (ends[lateral, 1] * roots[lateral, 1] > 0).all()


def test_signed_donor_face_indices_serialize_as_uint32_and_reject_negative():
    p = np.zeros((1, 3, 3), "f4")
    data = {
        "Guides": p,
        "Guides_radius": np.array([[5, 3, 1]], "f4") * 1e-5,
        "Guides_uv": np.array([[0.0, 1.0]], "f4"),
        "Guides_bind": np.array([[0.2, 0.4, 0]], "f4"),
        "Guides_host": np.array([17], dtype="i4"),
    }

    def export():
        asset = LineAsset()
        asset.group("Guides", data, None, portable=False, first_strand=0)
        return asset

    asset = export()
    host = asset.doc["meshes"][0]["primitives"][0]["attributes"]["_HOST"]
    assert asset.doc["accessors"][host]["componentType"] == 5125
    data["Guides_host"][0] = -1
    with pytest.raises(ValueError, match="unsigned"):
        export()


def test_screen_space_pigment_repair_removes_a_step_inside_the_mask():
    y, x = np.mgrid[:120, :160]
    base = np.stack([140 + x * 0.1, 98 + x * 0.08, 77 + y * 0.05], axis=2).astype("f4")
    damage = (x >= 62) & (x < 77) & (y > 43) & (y < 79)
    damaged = base.copy()
    damaged[damage] -= 17
    mask = np.zeros(damage.shape, "u1")
    mask[30:92, 46:90] = 255
    correction = surface_correction(damaged, base, mask, 1.0)
    np.testing.assert_array_equal(correction[mask == 0], 0)
    assert np.abs((damaged + correction - base)[damage]).mean() < 1.0

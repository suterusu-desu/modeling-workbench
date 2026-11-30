import json

import numpy as np

from workbench.hair_author.coverage_deficit import scalp_interior
from workbench.hair_author.fields import gabor_field
from workbench.hair_author.geometry import FIT_VIEWS, fit_views
from workbench.hair_author.scan_carve import largest_component, shell_glb
from workbench.hair_author.scan_registration import icp
from workbench.shape_rig import read_glb
from workbench.strand_lss import yup
from workbench.strand_validate import accessor


def test_ellipsoid_rigid_alignment_on_held_out_samples():
    rng = np.random.default_rng(91)
    n = rng.normal(size=(6000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    axes = np.array([0.085, 0.06, 0.12])
    outside = n * axes
    normal = n / axes
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    shift = np.array([0.005, -0.008, 0.003])
    s, r, t = icp(
        outside[::2],
        normal[::2],
        outside - shift,
        normal,
        np.ones(3000),
        allow_scale=False,
    )
    assert s == 1
    np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-8)
    np.testing.assert_allclose(
        (outside[1::2] - shift) @ r.T + t, outside[1::2], atol=0.00001
    )


def test_shell_glb_retains_metric_frame_and_topology(tmp_path):
    v = np.array([[0, 0, 0.1], [0.1, 0, 0.2], [0, 0.1, 0.2], [0, 0, 0.3]], dtype="f4")
    tri = np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6]])
    kept, n = largest_component(tri)
    assert n == 1
    f = tmp_path / "shell.glb"
    shell_glb(f, v, kept)
    d, b = read_glb(f)
    pr = d["meshes"][0]["primitives"][0]
    np.testing.assert_array_equal(accessor(d, b, pr["attributes"]["POSITION"]), yup(v))
    np.testing.assert_array_equal(accessor(d, b, pr["indices"]), kept.ravel())


def test_gabor_recovers_axial_flow_and_ignores_outside():
    x = np.indices((96, 96))[1]
    rgb = np.repeat(
        (100 + 60 * np.cos(x * 2 * np.pi / 5)).astype("u1")[:, :, None], 3, axis=2
    )
    mask = np.zeros(x.shape, bool)
    mask[8:-8, 8:-8] = True
    angle, confidence = gabor_field(rgb, mask, 1000)
    assert np.median(abs(np.cos(angle[mask]))) < 0.05
    assert np.median(confidence[mask]) > 0.2
    assert not confidence[~mask].any()


def test_canopy_bridges_small_supported_gap_and_shadows_only_interior():
    valid = np.ones((128, 128), bool)
    support = np.zeros_like(valid, dtype="f4")
    support[15:110, 20:100] = 1
    density = support.copy()
    density[20:100, 56:58] = 0
    support[32:43, 87:99] = 0
    density[32:43, 87:99] = 0
    canopy, shadow = scalp_interior(density, support, valid)
    assert canopy[61, 57] > 0.9 and shadow[61, 57] > 0.9
    assert not shadow[support == 0].any() and not canopy[support == 0].any()
    assert not shadow[15:18].any()


def test_occluded_trace_never_joins_disconnected_depth_samples():
    from workbench.hair_author.wisps import lift

    camera = {
        "projection": [[0, 1000, 0, 0], [0, 0, -1000, 0]],
        "toward_camera": [1, 0, 0],
    }
    depth = np.full((20, 20), 0.05)
    depth[8:12, :] = np.nan
    path = np.array([[6, y] for y in range(1, 19)], float)
    _, pixels, _ = lift(path, (0, 0, 20, 20), (camera, None, None, None), depth, [])
    assert np.max(np.diff(pixels[:, 1])) == 1
    assert pixels[-1, 1] < 8 or pixels[0, 1] >= 12


def test_scan_stage_rejects_an_edited_guide_revision(tmp_path):
    import pytest
    from workbench.hair_author.scan_fields import run_stage

    (tmp_path / "locks.json").write_text("{}")
    (tmp_path / "guide-measurement.json").write_text(
        json.dumps({"locks_sha256": "old", "geometry": {}})
    )
    with pytest.raises(ValueError, match="Scan guides"):
        run_stage(tmp_path, "synthesize", {})


def test_photo_ray_certificate_distinguishes_skin_layers_from_an_interior_point():
    from workbench.hair_author.projection import Mesh
    from workbench.hair_author.scan_guides import exterior_witness

    # Two oriented parallel skin surfaces. The middle sample is enclosed
    # along the photographic ray. Its outward query must hit the front plane.
    v = np.array(
        [
            [0, -1, -1],
            [0, 1, -1],
            [0, 0, 1],
            [-0.1, -1, -1],
            [-0.1, 1, -1],
            [-0.1, 0, 1],
        ]
    )
    mesh = Mesh(v, [[0, 1, 2], [3, 5, 4]])
    direction = np.array([[1.0, 0, 0]])
    points = np.array([[[0.02, 0, 0], [-0.05, 0, 0]]])
    signed = exterior_witness(mesh, direction)(points, np.array([[-0.004, -0.05]]))
    np.testing.assert_array_equal(signed, [[0.004, -0.05]])


def test_six_fit_photos_do_not_change_legacy_holdouts(tmp_path):
    assert fit_views(tmp_path) == FIT_VIEWS
    six = (*FIT_VIEWS, "front-left", "front-right")
    (tmp_path / "case.json").write_text(json.dumps(dict(training_views=six)))
    assert fit_views(tmp_path) == six

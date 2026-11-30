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


def test_moderate_photo_support_does_not_cut_circular_shadow_holes():
    from workbench.hair_author.coverage_deficit import follicle_transition

    support = np.ones((128, 128), dtype="f4")
    density = support.copy()
    support[62:65, 62:65] = 0.62
    density[62:65, 62:65] = 0.39
    support[:, :16] = density[:, :16] = 0
    valid = np.ones_like(support, dtype=bool)
    density = follicle_transition(density, support, valid)
    _, shadow = scalp_interior(density, support, valid)
    assert shadow[63, 63] > 0.35
    assert not shadow[:, :18].any()
    assert not density[:, :16].any()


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


def test_surface_coat_crosses_the_rear_chart_seam_without_a_radius_step():
    from types import SimpleNamespace
    from workbench.hair_author.surface_coat import SurfaceCoat

    az, phi = np.meshgrid(np.linspace(-np.pi, np.pi, 250), np.linspace(0, np.pi, 110))
    xyz = np.stack(
        [np.sin(phi) * np.cos(az), np.sin(phi) * np.sin(az), np.cos(phi)], axis=-1
    )
    coat = SurfaceCoat(
        0.1 * xyz.reshape(-1, 3),
        np.zeros(3),
        [dict(role="main", lock_id=0, points_m=0.1 * xyz[15:85, 1])],
        SimpleNamespace(photo_flow=[]),
        resolution=50,
    )
    sides = np.array([[-1, 1e-6, 0], [-1, -1e-6, 0]])
    np.testing.assert_allclose(coat.sample(coat.radius, sides), 0.1, atol=1e-6)
    assert np.isfinite(coat.flow).all()


def test_damp_wisps_share_local_leaders_without_crossing_families():
    from workbench.hair_author.surface_coat import capillary_groups

    rng = np.random.default_rng(71)
    paths = rng.normal(size=(600, 12, 3)).cumsum(axis=1)
    family = np.arange(600) % 3
    leader, wet, fly = capillary_groups(paths, family, 45, rng)
    np.testing.assert_array_equal(family[leader], family)
    _, counts = np.unique(leader[fly], return_counts=True)
    assert fly.sum() == 45
    assert counts.max() <= 12 and counts.max() >= 5
    assert wet[fly].all()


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


def test_review_camera_recovers_three_quarter_yaw_from_the_face():
    from workbench.hair_author.cameras import axes
    from workbench.hair_author.portrait_cameras import fit

    source = {
        "lip_seam": [0.09, 0, 0.055],
        "nose_base": [0.104, 0, 0.083],
        "pupil_left": [0.073, -0.031, 0.12],
        "pupil_right": [0.073, 0.031, 0.12],
        "ear_top_right": [-0.025, 0.081, 0.13],
        "ear_bottom_right": [-0.012, 0.080, 0.078],
    }
    direction, _ = axes(22, 3)
    marks = {n: 3900 * (direction @ p) + [602, 1110] for n, p in source.items()}
    curves = {
        k: np.asarray([source[n]])
        for k, n in (
            ("crv_nostril_r", "nose_base"),
            ("crv_nostril_l", "nose_base"),
            ("pt_lip_upper_inner_m", "lip_seam"),
            ("crv_iris_r", "pupil_left"),
            ("crv_iris_l", "pupil_right"),
        )
    }
    curves["crv_ear_outer_helix_l"] = np.array(
        [source["ear_top_right"], source["ear_bottom_right"]]
    )
    curves["ear_outer_helix_r"] = curves["crv_ear_outer_helix_l"] * [1, -1, 1]
    baseline = dict(
        yaw_deg=45,
        pitch_deg=0,
        pixel_scale_per_m=4000,
        projection=np.c_[axes(45, 0)[0] * 4000, [650, 1170]],
    )
    camera, checks = fit(baseline, "front-left", marks, curves)
    assert abs(camera["yaw_deg"] - 22) < 0.01
    assert max(checks["after_px"]) < 0.02


def test_shell_control_uses_the_same_camera_and_occludes_hair_behind_skin(tmp_path):
    from PIL import Image
    from workbench.hair_author.scan_review import shell_control

    def square(depth, right):
        return np.array(
            [
                [depth, -0.4, -0.4],
                [depth, right, -0.4],
                [depth, right, 4.4],
                [depth, -0.4, 4.4],
            ],
            "f4",
        )

    tri = [[0, 1, 2], [0, 2, 3]]
    np.savez(
        tmp_path / "geometry.npz",
        hair_xyz=square(0, 4.4),
        hair_tri=tri,
        xyz=square(0.2, 1.4),
        triangles=tri,
    )
    camera = dict(
        projection=[[0, 1, 0, 0], [0, 0, 1, 0]], toward_camera=[1, 0, 0], size=[6, 6]
    )
    (tmp_path / "portrait-cameras.json").write_text(json.dumps({"face": camera}))
    (tmp_path / "refs").mkdir()
    (tmp_path / "overcast").mkdir()
    mask = np.zeros((6, 6), "u1")
    mask[:5, 2:5] = 255
    Image.fromarray(mask).save(tmp_path / "refs/face_mask.png")
    film = Image.new("RGBA", (6, 6))
    film.putalpha(Image.fromarray(mask))
    film.save(tmp_path / "overcast/front-alpha.png")
    assert set(shell_control(tmp_path, {"face"})["front"].values()) == {1.0}

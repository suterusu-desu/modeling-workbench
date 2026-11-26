import numpy as np
import pytest
from workbench.fitting import bake, motion_paths
from workbench.fitting.gradient_transfer import transfer
from workbench.fitting.surface_guides import tension, displacement, fit_examples
from workbench.facs_guides import lock_cranium


def patch():
    x, y = np.meshgrid(np.arange(5.0), np.arange(4.0))
    p = np.column_stack((x.ravel(), y.ravel(), (0.1 * x * y).ravel()))
    i = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
    return p, np.vstack(
        (np.column_stack((i, i + 1, i + 5)), np.column_stack((i + 1, i + 6, i + 5)))
    )


def test_poisson_transfer_preserves_identity_on_rotated_scaled_rest():
    p, tri = patch()
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    d = np.stack((0.06 * p[:, 2], np.zeros(len(p)), 0.2 * np.sin(p[:, 0])), axis=1)
    (actual,) = transfer(p, 2 * p @ R.T + 2, tri, [d])
    np.testing.assert_allclose(actual, 2 * d @ R.T, atol=1e-8)


def test_strain_is_material_and_translation_invariant():
    p, tri = patch()
    p[:, 2] = 0
    result = tension(p, p * [0.8, 1.2, 1] + 9, tri)
    np.testing.assert_allclose(
        result["compression_stretch"], np.full((len(p), 2), 0.2), atol=1e-9
    )
    a, b = result["edges"].T
    np.testing.assert_allclose(
        result["rest_lengths"], np.linalg.norm(p[b] - p[a], axis=1)
    )


def test_trimmed_stationary_bias_does_not_create_a_smile():
    p, tri = patch()
    mask = (p[:, 1] > 1).astype(float)
    move = np.zeros_like(p)
    move[:, 0] = 0.14 * mask
    pose = p + move + [0.3, -0.25, 0.6]
    pose[0] += [7, 4, 5]
    delta, info = displacement(
        p, tri, np.arange(len(p)), p, pose, mask == 0, mask, 1e-5
    )
    np.testing.assert_allclose(info["stationary_drift"], [0.3, -0.25, 0.6])
    np.testing.assert_allclose(delta[mask == 0], 0)
    assert np.min(delta[mask > 0, 0]) > 0.12
    assert np.max(abs(delta[:, 1:])) < 1e-9


def test_example_update_preserves_unobserved_controls():
    p, tri = patch()
    basis = np.zeros((3, len(p), 3))
    basis[2, :, 0] = np.sin(p[:, 1])
    observed = p.copy()
    observed[:, 2] += 0.25 * np.sin(p[:, 0])
    new = fit_examples(p, tri, basis, [[1, 1, 0]], [observed], 0.02)
    np.testing.assert_allclose(new[0], new[1])
    np.testing.assert_allclose(basis[2], new[2])
    assert np.linalg.norm(p + new[0] + new[1] - observed) < 0.04 * np.linalg.norm(
        observed - p
    )


def test_attachment_rotates_with_host_and_baked_endpoints():
    rest = np.array([[0.0, -1.0, 0.0], [1.0, -1.0, 0.0]])
    end = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, -1.0]])
    phases = np.linspace(0, 1, 9)
    axis = [1.0, 0.0, 0.0]
    poses = motion_paths.path_positions(
        rest, end, np.repeat(phases[:, None], 2, axis=1), pivot=[0, 0, 0], axis=axis
    )["positions"]
    tuft = rest * 1.1
    cards = np.array(
        [
            motion_paths.hinge_carry(
                tuft, rest, pose, [0, 0, 0], axis, host_index=[0, 1]
            )["positions"]
            for pose in poses
        ]
    )
    np.testing.assert_allclose(
        np.linalg.norm(cards - poses, axis=2),
        np.repeat(np.linalg.norm(tuft - rest, axis=1)[None, :], len(poses), axis=0),
    )
    out = bake.bake_shapes(
        {"lid": (rest, poses)}, phases, tolerance=0.035, max_shapes=2
    )
    assert out["within_tolerance"]
    for s, expected in [(0, rest), (1, end)]:
        np.testing.assert_allclose(
            bake.evaluate(rest, out["shapes"]["lid"], s, out["drivers"]),
            expected,
            atol=1e-12,
        )


def test_fixed_scale_registration_rejects_rescaled_skull():
    rng = np.random.default_rng(3)
    p = rng.normal(size=(200, 3)) * [1, 1.5, 0.7]
    matrix, error = lock_cranium(p + 2, p, p[:9] + 2, p[:9], 0.001)
    assert error < 1e-8
    np.testing.assert_allclose(matrix[:3, 3], -2, atol=1e-8)
    with pytest.raises(ValueError, match="tolerance"):
        lock_cranium(1.3 * p, p, 1.3 * p[:9], p[:9], 0.01)


def test_wrinkle_atlas_transports_only_compressed_peak_detail(tmp_path):
    from PIL import Image
    from workbench.fitting.surface_guides import bake_tension_atlas

    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    t = np.array([[0, 1, 2], [0, 2, 3]])
    flat = np.zeros((24, 24, 3), np.float32)
    flat[:, :, 2] = 1
    raised = flat.copy()
    raised[:, :, 0] = 0.2
    base = np.full_like(flat, 0.3)
    peak = base + 0.025
    result = bake_tension_atlas(
        tmp_path,
        p,
        p * [0.80, 1.0, 1.0],
        t,
        p[t, :2],
        (flat, raised),
        (base, peak),
        size=24,
    )
    assert result["surface_vertices"] == 4
    assert np.asarray(Image.open(tmp_path / "compression-normal.png"))[10, 10, 0] > 145
    assert np.asarray(Image.open(tmp_path / "compression-color.png"))[10, 10, 0] > 140
    assert np.asarray(Image.open(tmp_path / "stretch-color.png"))[10, 10, 0] == 128
    metadata = np.load(tmp_path / "rest-edges.npz")
    np.testing.assert_allclose(metadata["compression_stretch"][:, 0], 0.2)


def test_teeth_that_move_nonrigidly_fail_the_measured_audit():
    from workbench.fitting.face_checks import run_face_audit

    p = np.array(
        [[0.0, -0.6, -0.1], [0.15, -0.5, -0.1], [-0.1, -0.7, -0.12], [0.04, -0.5, -0.2]]
    )
    poses = []
    for a in np.linspace(0, 0.3, 5):
        c, s = np.cos(a), np.sin(a)
        poses.append(p @ np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]]))

    def audit(seq):
        return run_face_audit(
            ["jawOpen"],
            seq,
            np.zeros(3),
            [np.full(4, v) for v in [0, 0.1, 0.2, 0.3, 0.4]],
            [0.0],
            [0.0],
            1.0,
            ["jawOpen"],
        )

    assert audit(poses)["passed"]
    poses[-1][2, 0] += 0.09
    assert not audit(poses)["checks"]["jaw_rigid_residual"]["passed"]


def test_expression_overlay_rejects_replaced_neutral(tmp_path):
    import json
    from hashlib import sha256
    from workbench.cage_review import expression_overlay

    scene = tmp_path / "seamless.blend"
    scene.write_bytes(b"replacement pose scene")
    settings = tmp_path / "registration.json"
    settings.write_text(json.dumps({
        "fit_directory": str(tmp_path),
        "clean_scene_sha256": sha256(b"accepted neutral scene").hexdigest(),
    }))
    with pytest.raises(ValueError, match="approved neutral"):
        expression_overlay(tmp_path, tmp_path / "cage.glb", settings, tmp_path / "pose.npz")

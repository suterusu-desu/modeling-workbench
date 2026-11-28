import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from workbench.video_motion import (
    stationary_transform,
    dense_flow,
    sample_flow,
    phase_frames,
)
from workbench.video_parity import (
    calibrate,
    orthographic,
    margin_error,
    fit_illumination,
)
from workbench.fitting.motion_paths import lift_orthographic, roll_on_globe
from workbench.motion import schedule


def test_stationary_support_ignores_moving_brow_and_shoulders():
    rng = np.random.default_rng(19)
    rest = rng.integers(0, 256, (160, 180), dtype=np.uint8)
    transform = np.array([[1, 0, 1.4], [0, 1, -0.8]])
    moved = cv2.warpAffine(rest, transform, (180, 160))
    moved[45:75, 40:140] = 0
    moved[135:] = 0
    alignment, error = stationary_transform(
        rest, moved, [(10, 10, 155, 40), (20, 85, 155, 125)]
    )
    np.testing.assert_allclose(alignment[:, 2], [-1.4, 0.8], atol=0.16)
    assert error < 0.13


def test_subpixel_flow_and_lift_recover_independent_axes():
    raw = np.random.default_rng(4).integers(0, 256, (100, 100), dtype=np.uint8)
    moved = cv2.warpAffine(raw, np.float32([[1, 0, 1.5], [0, 1, 2.25]]), (100, 100))
    field = dense_flow(raw, moved)
    np.testing.assert_allclose(
        sample_flow(field, [[50.5, 40.3]])[0], [1.5, 2.25], atol=0.18
    )
    result = lift_orthographic([[1, 3]], [[2, 5]], vertical_weight=(3, 1))
    np.testing.assert_allclose(result, [[1, 2, 3.5]])


def test_closure_stations_and_280_ms_playback_ignore_recorded_hold():
    aperture = [10, 8, 7.5, 5, 2.5, 0, 0, 0, 0, 8, 10]
    _, indices = phase_frames(
        aperture, np.ones(len(aperture)), [0, 0.25, 0.5, 0.75, 1], 5
    )
    assert indices.tolist() == [0, 2, 3, 4, 5]
    indices = schedule(
        np.linspace(0, 1, 33), fps=200, close=0.08, hold=0.035, reopen=0.165, rest=0
    )
    assert len(indices) == 56 and indices[16:23] == [32] * 7
    assert indices[0] == indices[-1] == 0


def test_stationary_camera_native_crop_and_known_margin_translation():
    points = np.array([[0, 0, 0], [1, 0, 1], [2, 0.5, 0]], float)
    xz = points[:, [0, 2]] * [1, -1]
    camera = calibrate(xz, xz * 10 + [20, 30])
    assert camera["scale"] == pytest.approx(10)
    assert orthographic(10, [20, 30], 0, [5, 10, 20])["center"] == pytest.approx(
        [-0.5, 0, 1]
    )
    delta = margin_error(
        points, [0, 1, 2], camera, np.array([20, 30, 40]), np.array([31, 21, 31])
    )
    assert delta["mae_px"] == pytest.approx(1)


def test_radial_transport_preserves_clearance_at_globe_apex():
    p = np.array([[0, -1.0, 0]])
    out = roll_on_globe(p, np.array([[0.1, -0.80, 0.2]]), np.zeros(3), 1.0, 0.0)
    assert np.linalg.norm(out) == pytest.approx(1.0)
    assert out[0, [0, 2]].tolist() == [0.1, 0.2]


def test_environment_calibration_preserves_a_matching_control():
    rng = np.random.default_rng(9)
    a = rng.integers(1, 180, (20, 20, 3), dtype="u1")
    b = np.flip(a, 0)
    fit = fit_illumination(a, a, b, [[0, 0, 4, 4], [8, 8, 13, 13], [13, 0, 18, 2]])
    assert fit["environment"] == pytest.approx(1, abs=1e-5)
    assert fit["key_scale"] < 1e-5


def test_material_tracking_supports_an_opening_or_lateral_expression():
    from workbench.video_motion import material_progress

    rng = np.random.default_rng(3)
    gray = rng.integers(0, 255, (96, 96), dtype=np.uint8)
    frames = [
        cv2.warpAffine(gray, np.float32([[1, 0, x], [0, 1, -x / 2]]), (96, 96))
        for x in range(5)
    ]
    remaining, tracks = material_progress(frames, [[32, 30], [44, 40]], 4)
    assert remaining[-1] == pytest.approx(0)
    assert remaining[0] == pytest.approx(np.sqrt(20), abs=0.3)
    np.testing.assert_allclose(tracks[-1] - tracks[0], [[4, -2], [4, -2]], atol=0.35)


def test_smooth_brow_transport_reproduces_rigid_translation():
    from workbench.facial_hair import translation_binding

    x, z = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    skin = np.c_[x.ravel(), np.zeros(x.size), z.ravel()]
    hair = np.array([[0.1, -0.2, 0.1], [0.1, -0.2, 0.3]])
    bind = translation_binding(
        hair, skin, np.ones(2, bool), np.ones(len(skin), bool), 0.3
    )
    moved = skin + [1, 2, 3]
    result = (
        np.einsum("ij,ijk->ik", bind["weights"], moved[bind["hosts"]]) + bind["offsets"]
    )
    np.testing.assert_allclose(result, hair + [1, 2, 3], atol=1e-6)


def test_signed_skin_depth_preserves_root_clearance_through_pose():
    from workbench.facial_hair import conform_translation

    skin = np.array([[-1.0, 0, 0], [1, 0, 0], [0, 0, 2]])
    hair = np.array([[0, -0.1, 0.5]])
    poses = np.stack([skin, skin + [0, 0.2, 0]])
    binding = dict(
        eligible=np.array([True]),
        hosts=np.array([[0, 1, 2]]),
        weights=np.array([[0.375, 0.375, 0.25]]),
        offsets=np.array([[0, -0.1, 0]]),
    )
    ids, offset = conform_translation(hair, poses, np.array([[0, 1, 2]]), binding)
    assert ids.tolist() == [0]
    np.testing.assert_allclose(offset, 0, atol=2.0e-7)


def test_phase_measurement_rejects_duplicate_stations():
    with pytest.raises(ValueError, match="distinct"):
        phase_frames([4, 3, 2, 1, 0], np.ones(5), [0, 0.5, 0.5, 1], 4)


def test_bridge_is_fixed_even_if_prior_has_drift():
    from workbench.fitting.anchored_blink import anchor_bridge

    x = np.array([-3.0, -2.0, 0.0, 2.0, 3.0])
    neutral = np.column_stack([x, x * 0, x * 0])
    prior = np.stack([neutral, neutral + [0, 0.1, 0]])
    trial = np.stack([neutral, neutral + [0, 0.4, 0.2]])
    rows = {"L": {"lower": [3, 4]}, "R": {"lower": [0, 1]}}
    result = anchor_bridge(prior, trial, rows, np.array([[0, 0, -1], [0, 0, 1]]))
    np.testing.assert_array_equal(result[:, 2], np.stack([neutral[2]] * 2))
    np.testing.assert_allclose(result[:, [0, 4]], trial[:, [0, 4]])


def test_movie_uses_filmed_reopening_after_contact(tmp_path):
    import av
    from PIL import Image
    from workbench.motion import encode

    a = tmp_path / "close.png"
    b = tmp_path / "open.png"
    Image.new("RGB", (32, 32), (200, 0, 0)).save(a)
    Image.new("RGB", (32, 32), (0, 200, 0)).save(b)
    path = tmp_path / "cycle.mp4"
    encode(
        {"Ref": [a, a]},
        [0, 1],
        path,
        fps=20,
        labels=False,
        close=0.1,
        hold=0.05,
        reopen=0.15,
        rest=0,
        reopening={"Ref": [b, b]},
    )
    with av.open(str(path)) as video:
        pixels = [
            frame.to_ndarray(format="rgb24")[16, 16] for frame in video.decode(video=0)
        ]
    assert len(pixels) == 6
    assert pixels[2][0] > 180 and pixels[4][1] > 180

import numpy as np
from PIL import Image

from workbench.metahuman.local_parity import (
    autopsy,
    camera_transfer,
    observed_skin_depth,
    scene,
    seam,
    visible_from_portraits,
)


def test_neutral_visibility_uses_both_oblique_cameras():
    # Frontal rays hit the rectangle. Both edge points can see around a side;
    # the central point stays hidden from all three cameras.
    points = [[1, -2, -1], [1, 2, -1], [1, 2, 1], [1, -2, 1]]
    accel, _mesh = scene(points, [[0, 1, 2], [0, 2, 3]])
    samples = np.array([[0, 0, 0], [0, -1.8, 0], [0, 1.8, 0], [1.1, 0, 0]])
    np.testing.assert_array_equal(
        visible_from_portraits(accel, samples), [False, True, True, True]
    )


def test_excluded_hair_hole_cannot_pull_lip_toward_back_of_skull():
    full = np.array([0.114, 0.115, 0.116])
    skin = np.array([0.113, -0.057, np.nan])
    np.testing.assert_allclose(observed_skin_depth(skin, full), [0.113, 0.115, 0.116])


def test_portrait_transfer_keeps_neutral_visible_color_and_hidden_lining():
    xyz = np.array([[0.0, -1, -1], [0.0, 1, -1], [0.0, 0, 1]])
    tri = np.array([[0, 1, 2]])
    uv = np.array([[0.0, 0], [1, 0], [0.5, 1]])
    normal = np.tile([1.0, 0, 0], (3, 1))
    accel, _mesh = scene(xyz, tri)
    textures = [
        np.broadcast_to(v, (2, 2, 3)).astype("u1")
        for v in ([100, 70, 60], [128, 128, 255], [0, 150, 0])
    ]
    donor = (xyz, tri, uv, normal, textures, accel)
    target = (xyz, tri, uv[tri], normal, accel)
    points = np.array([[0.0, 0, 0], [-0.01, 0, 0]])
    bary = np.tile([0.25, 0.25, 0.5], (2, 1))
    block = [np.full((1, 2, 4), 255, "u1") for _ in textures]
    for layer in block:
        layer[0, 0, 3] = 0
    visible = np.zeros((1, 2), "u1")
    camera_transfer(
        donor,
        target,
        (points, np.array([0, 0]), bary),
        block,
        np.arange(2),
        np.ones(2),
        visible,
    )
    np.testing.assert_array_equal(visible, [[255, 0]])
    np.testing.assert_array_equal(block[0][0, 0], [100, 70, 60, 255])
    np.testing.assert_array_equal(block[2][0, 0], [150, 150, 150, 255])
    assert all(layer[0, 1, 3] == 0 for layer in block)


def test_subpixel_seam_height():
    yy, xx = np.indices((24, 36))
    center = 10 + 0.04 * xx
    signal = 200 - 140 * np.exp(-0.5 * ((yy - center) / 1.5) ** 2)
    curve = seam(Image.fromarray(signal.astype("u1")), (3, 4, 32, 17))
    np.testing.assert_allclose(curve, center[0, 3:32], atol=0.07)


def test_autopsy_keeps_absolute_channels_and_camera_grid(tmp_path):
    target = tmp_path / "target"
    baseline = tmp_path / "baseline"
    for root, arm, rgb in (
        (target, "source", [100, 120, 255]),
        (target, "B", [80, 200, 255]),
        (baseline, "B", [100, 120, 255]),
    ):
        folder = root / "portraits" / arm / "neutral"
        folder.mkdir(parents=True)
        Image.new("RGB", (8, 4), tuple(rgb)).save(folder / "front.png")
    autopsy(
        target,
        baseline,
        {
            "front_crop": (0, 0, 8, 4),
            "facial_regions": {},
            "protected_regions": {},
            "whiskers": {},
        },
    )
    split = np.asarray(Image.open(target / "autopsy/split.png"))
    np.testing.assert_array_equal(split[1, 3], [100, 120, 255])
    np.testing.assert_array_equal(split[1, 4], [80, 200, 255])
    np.testing.assert_array_equal(
        np.asarray(Image.open(target / "autopsy/diff-4x.png"))[0, 0], [80, 255, 0]
    )

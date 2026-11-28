import numpy as np
import pytest

from workbench.fitting.motion_paths import roll_on_globe
from workbench.facial_hair import boundary_coverage
from workbench.facs_guides import wrap_target


def test_radial_transport_preserves_clearance_at_globe_apex():
    p = np.array([[0, -1.0, 0]])
    out = roll_on_globe(p, np.array([[0.1, -0.80, 0.2]]), np.zeros(3), 1.0, 0.0)
    assert np.linalg.norm(out) == pytest.approx(1.0)
    assert out[0, [0, 2]].tolist() == [0.1, 0.2]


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


def test_boundary_coverage_welds_uv_splits_and_keeps_unselected_hair():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0], [0.5, 0.5, 0]]
    )
    faces = np.array([[4, 0, 1], [4, 1, 2], [5, 2, 3], [5, 3, 0]])
    eligible = np.array([True, True, True, False, True, True])
    coverage = boundary_coverage(points, faces, eligible, 0.6)
    np.testing.assert_array_equal(coverage, [0, 0, 0, 1, 1, 1])


def test_generated_depth_bias_does_not_move_an_accepted_neutral_or_its_cranium():
    x, z = np.meshgrid(np.linspace(-0.084, 0.084, 15), np.linspace(-0.12, 0.12, 19))
    points = np.column_stack((x.ravel(), -0.093 + 0.09 * x.ravel() ** 2, z.ravel()))
    ids = np.array([95, 96, 97, 98, 99, 100])
    cell = 0.004
    window = [-0.1, 0.1, -0.14, 0.14]
    v, u = np.indices((70, 50))
    moving = (u - 25) ** 2 + (v - 25) ** 2 < 28
    rest = np.full(u.shape, -0.08)
    pose = rest + 0.014
    pose[moving] -= 0.006
    kwargs = dict(
        rest_maps=[rest],
        accepted_depth=rest,
        stationary=~moving,
        window=window,
        cell=cell,
        knot_spacing=0.012,
        accuracy=0.0001,
        placement_error=0.0,
    )
    delta, _ = wrap_target(
        points, points, ids, points[ids], "smile", pose_maps=[pose], **kwargs
    )
    active = np.argmin(np.linalg.norm(points[:, [0, 2]] - [0.006, -0.04], axis=1))
    assert delta[active, 1] < -0.001
    assert np.all(delta[points[:, 2] > 0.10] == 0)
    flat, _ = wrap_target(
        points, points, ids, points[ids], "smile", pose_maps=[rest + 0.014], **kwargs
    )
    np.testing.assert_allclose(flat, 0, atol=1e-8)


def test_material_disk_recovers_folded_skin_across_different_tessellations():
    from scipy.spatial import Delaunay
    from workbench.ear_chart import boundary_loops
    from workbench.ear_chart import transfer

    def folded_patch(n, lift):
        # The pinna folds back over its base in the lateral profile.
        u, v = np.meshgrid(np.linspace(-0.06, 0.06, n), np.linspace(-0.06, 0.06, n))
        material = np.column_stack((u.ravel(), v.ravel()))
        tri = Delaunay(material).simplices
        pitch = 0.023 * np.exp(-((u / 0.010) ** 2) - (v / 0.018) ** 2)
        x = 0.09 + pitch + lift
        y = u + 0.85 * pitch
        return np.column_stack((x.ravel(), y.ravel(), v.ravel())), tri

    a, f = folded_patch(55, 0)
    b, g = folded_patch(85, 0.003)
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    stations = np.column_stack((0.034 * np.cos(angles), 0.036 * np.sin(angles)))
    pairs = np.stack((stations, stations), axis=1)
    ids, target, rim, _ = transfer(a, f, b, g, 1, pairs, boundary_loops)
    inside = np.setdiff1d(np.arange(len(ids)), rim)
    error = np.linalg.norm(target - (a[ids] + [0.003, 0, 0]), axis=1)
    assert np.quantile(error[inside], 0.95) < 0.0025

import numpy as np

from workbench.cage_fit import rim_coordinates
from workbench.facs_guides import wrap_target


def test_aperture_curves_share_canthi_and_preserve_upper_lower_order():
    contour = np.array([[-2, 0], [-1, 1], [1, 1], [2, 0], [1, -1], [-1, -1]])
    rest = np.column_stack((contour[:, 0], np.zeros(6), contour[:, 1]))
    loop = np.roll(np.arange(6)[::-1], 2)
    top = np.array([[-4, 2], [0, 3], [5, 2]])
    bottom = np.array([[-4, 2], [0, 1], [5, 2]])
    ids, points = rim_coordinates(loop, rest, [top, bottom])
    by_id = dict(zip(ids, points))
    np.testing.assert_allclose(by_id[0], top[0])
    np.testing.assert_allclose(by_id[3], top[-1])
    assert by_id[1][1] > by_id[5][1]
    assert by_id[2][1] > by_id[4][1]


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
    from workbench.cage_fit import boundary_loops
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

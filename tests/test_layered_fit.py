import numpy as np

from workbench.facial_hair import bind_points, split_luminance
from workbench.sheet_contact import separate
from workbench.skin_detail import subdivide
from workbench.closed_endpoint import trace_seam


def test_hair_binding_transports_signed_offsets_under_rotation():
    p = np.array([[i, j, 0.0] for i in range(3) for j in range(3)])
    f = np.array(
        [[a, a + 3, a + 1] for a in (0, 1, 3, 4)]
        + [[a + 3, a + 4, a + 1] for a in (0, 1, 3, 4)]
    )
    hair = np.array([[0.35, 0.21, 0.15], [1.53, 1.28, -0.12]])
    host, coef = bind_points(hair, p, f)
    rot = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    a, b, c = (p @ rot.T)[host].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    actual = (
        a
        + coef[:, 0, None] * (b - a)
        + coef[:, 1, None] * (c - a)
        + coef[:, 2, None] * n
    )
    np.testing.assert_allclose(actual, hair @ rot.T, atol=1e-12)
    assert 22 < split_luminance([20, 22, 174, 178]) < 174


def test_conforming_jaw_detail_splits_shared_edges_and_preserves_area():
    p = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    t = np.array([[0, 1, 2], [0, 2, 3]])
    points, f, owners, edges = subdivide(p, t, [True, False])
    assert len(edges) == 3 and len(f) == 6
    area = (
        np.cross(points[f[:, 1]] - points[f[:, 0]], points[f[:, 2]] - points[f[:, 0]])[
            :, 2
        ]
        / 2
    )
    np.testing.assert_allclose(np.bincount(owners, weights=area), [0.5, 0.5])
    diagonal = 4 + np.flatnonzero(np.all(edges == [0, 2], axis=1))[0]
    assert diagonal in f[owners == 0] and diagonal in f[owners == 1]


def test_separating_axis_resolves_crossing_without_moving_disjoint_tissue():
    a = np.array([[-1.0, -1.0, 0], [1.0, -1.0, 0], [0.0, 1.0, 0]])
    b = np.array([[-0.1, 0, -0.1], [0.1, 0, 0.1], [0.1, 0, -0.1]])
    move = separate(a, b, 1e-6)
    assert 0 < np.linalg.norm(move) < 0.2
    np.testing.assert_array_equal(separate(a + 2 * move, b, 1e-6), np.zeros(3))


def test_measured_closed_lashline_follows_a_sloped_dark_feature():
    x = np.linspace(0, 1, 64)
    z = np.linspace(-1, 1, 64)
    row = np.arange(len(x)) // 8 + 23
    color = np.full((64, 64, 3), 170.0)
    color[row, np.arange(64)] = 25.0
    curves = [np.c_[x, np.full(64, 0.4)], np.c_[x, np.full(64, -0.1)]]
    np.testing.assert_allclose(trace_seam((x, z, color), curves), z[row])


def test_brow_ownership_excludes_the_upper_lid_on_each_side():
    from workbench.facial_hair import brow_ownership

    landmarks = np.zeros((68, 3))
    apertures = {}
    for name, start, shift in (("R", 17, -2.0), ("L", 22, 2.0)):
        x = np.linspace(shift - 0.5, shift + 0.5, 5)
        landmarks[start : start + 5, 0] = x
        landmarks[start : start + 5, 2] = 0.8
        apertures[name] = [np.c_[x, np.full(5, 0.2)], np.c_[x, np.zeros(5)]]
    points = np.array(
        [[-2.0, 0, 0.19], [-2.0, 0, 0.72], [2.0, 0, 0.25], [2.0, 0, 0.71]]
    )
    np.testing.assert_array_equal(
        brow_ownership(points, landmarks, apertures), [False, True, False, True]
    )


def test_closed_depth_chart_preserves_a_stationary_reference():
    from workbench.orbital_warp import transport

    x, z = np.meshgrid(np.linspace(-2, 2, 45), np.linspace(-2, 2, 45))
    points = np.c_[x.ravel(), np.zeros(x.size), z.ravel()]
    grid = np.arange(x.size).reshape(x.shape)
    a, b, c, d = [
        v.ravel() for v in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1])
    ]
    triangles = np.vstack((np.c_[a, b, c], np.c_[c, d, a]))
    upper, lower = grid[24, 16:29], grid[20, 16:29]
    line = np.c_[points[upper, 0], np.zeros(len(upper))]
    fixed = points[:, 0] < -0.4
    out, w, _ = transport(
        points,
        triangles,
        points,
        triangles,
        {"L": line},
        {"L": {"upper": upper.tolist(), "lower": lower.tolist()}},
        fixed,
        grid=40,
    )
    np.testing.assert_array_equal(out[fixed], points[fixed])
    assert not w[fixed].any()
    assert np.linalg.norm(out[upper[-3]] - out[lower[-3]]) < np.linalg.norm(
        points[upper[-3]] - points[lower[-3]]
    )


def test_registered_residual_translates_core_and_respects_protected_vertices():
    from workbench.orbital_warp import registered_depth_residual

    x, z = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
    surface = np.c_[x.ravel(), 0.03 * x.ravel(), z.ravel()]
    target = surface + np.array([0.0, 0.01, 0.0])
    grid = np.arange(x.size).reshape(x.shape)
    a, b, c, d = [
        v.ravel() for v in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1])
    ]
    triangles = np.vstack((np.c_[a, b, c], np.c_[c, d, a]))
    core = abs(surface[:, 0]) <= 0.5
    protected = surface[:, 0] < 0
    out = registered_depth_residual(
        surface,
        triangles,
        np.ones(len(triangles), bool),
        target,
        triangles,
        core,
        protected,
    )
    np.testing.assert_allclose(out[12], target[12], atol=1e-6)
    np.testing.assert_array_equal(out[protected], surface[protected])


def test_native_optical_clearance_includes_buried_lining():
    import subprocess
    from pathlib import Path
    from workbench.blender import executable

    expr = """
import sys,numpy as np
sys.path.insert(0,sys.argv[-1])
from workbench.contact_fit import clear_posterior_rows
p=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])
faces=np.array([[0,1,2],[1,3,2]])
obstacle=np.array([[-1,.8,-1],[2,.8,-1],[2,.8,1],[-1,.8,1]])
opt=[(obstacle,np.array([[0,1,2],[0,2,3]]))]
q,a=clear_posterior_rows(p,faces,[[0,1],[2,3]],opt)
assert a['contact_history'][0]>0 and a['contact_history'][-1]==0
assert np.array_equal(q[:2],p[:2]) and np.all((q[2:,1]>0)&(q[2:,1]<.8))
"""
    proc = subprocess.run(
        [
            executable(),
            "-b",
            "--factory-startup",
            "-t",
            "1",
            "--python-exit-code",
            "7",
            "--python-expr",
            expr,
            "--",
            str(Path(__file__).resolve().parents[1]),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mismatched_margin_stations_keep_a_positive_piecewise_clearance():
    from workbench.fitting.lid_orientation import crease_rows

    upper = np.array([0.0, 0.17, 0.49, 0.66, 1.0])
    lower = np.array([0.0, 0.31, 0.46, 0.83, 1.0])
    x = np.r_[upper, lower]
    points = np.c_[x, np.zeros(len(x)), np.zeros(len(x))]
    rows = {"upper": np.arange(5), "lower": np.arange(5, 10)}
    knots = np.linspace(0, 1, 120)
    z = 0.2 * np.sin(2 * np.pi * knots)
    u, l = crease_rows(points, rows, np.c_[knots, z], 100.0)
    union = np.unique(x)
    clear = np.interp(union, upper, u) - np.interp(union, lower, l)
    assert (clear[1:-1] > 0).all()
    np.testing.assert_allclose(clear[[0, -1]], 0.0, atol=1e-10)


def test_frontal_chart_limits_inversion_and_preserves_depth_target():
    from workbench.fitting.lid_orientation import retain_front_chart

    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 0, 1]])
    goal = rest.copy()
    goal[2] = [0, 0.8, -0.3]
    actual = retain_front_chart(
        rest, goal, np.array([[0, 1, 2]]), np.array([True, True, False])
    )
    assert actual[2, 2] > 0 and actual[2, 1] == 0.8
    np.testing.assert_array_equal(actual[:2], rest[:2])


def test_scleral_fit_leaves_the_wet_cap_and_iris_in_place():
    from workbench.fitting.ocular_surface import scleral_target

    p = np.array(
        [
            [0.0, 0, 0],
            [0.4, 0, 0.1],
            [1.0, 0, 0],
            [3.0, 0, 0],
            [3.1, 0, 0],
            [3.0, 0, 0.1],
        ]
    )
    cornea = np.array([[-1.0, 0, -1.0], [1.0, 0, 1.0]])
    goal = p.copy()
    goal[:, 1] -= 1
    out = scleral_target(p, np.array([[3, 4, 5]]), cornea, goal)
    np.testing.assert_array_equal(out[:3], p[:3])
    np.testing.assert_array_equal(out[3:], goal[3:])


def test_foreground_contour_uses_a_depth_jump_to_find_the_face_edge():
    from workbench.layered_skin import fit_foreground_contour

    front = np.array([[0.0, 0, 0], [1, 0, 0], [1, 0, 2], [0, 0, 2]])
    background = front.copy()
    background[:, 1] = 5
    background[:2, 2] = -2
    source = np.vstack((front, background))
    f = np.array([[0, 1, 2], [0, 2, 3]])
    scan = np.vstack((f, f + 4))
    probe = np.array([[0.2, 0, -0.15], [0.8, 0, -0.15], [0.5, 0, 0.3]])
    out = fit_foreground_contour(
        probe,
        np.array([[0, 1, 2]]),
        np.ones(3, bool),
        source,
        scan,
        view_axis=1,
        lift_axis=2,
        pitch=0.025,
    )
    assert out[:2, 2].min() >= -1e-6
    np.testing.assert_array_equal(out[:, :2], probe[:, :2])

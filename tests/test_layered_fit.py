import numpy as np

from workbench.facial_hair import bind_points, split_luminance
from workbench.sheet_contact import separate
from workbench.skin_detail import subdivide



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

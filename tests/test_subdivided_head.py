import numpy as np
import pytest

from workbench.head_subdivision import QuadSubdivision, subdivide_skin
from workbench.face_rig import ICT, SHAPES
from workbench.skin_gate import REGIONS, passed, require_geometry


def test_catmull_clark_moves_boundary_corners_and_commutes_with_expression():
    q = np.array([[0, 1, 2, 3]])
    p = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], dtype=float)
    s = QuadSubdivision(q, 4)
    out = s.apply(p)
    np.testing.assert_allclose(out[0], [0.25, 0.25, 0])
    np.testing.assert_allclose(out[-1], [1, 1, 0])
    d = p.copy() * 0.2
    d[1, 2] = 0.3
    np.testing.assert_allclose(s.apply(p + d) - out, s.apply(d), atol=1e-12)


def test_ict_subdivision_transports_all_keys_and_keeps_udim_seams():
    with np.load(ICT / "light.npz") as a:
        data = dict(a)
    pos = data["basis"]
    new, parts, jac = subdivide_skin(
        data, pos, np.broadcast_to(np.eye(3), (len(pos), 3, 3)), SHAPES
    )
    assert new["skin_faces"] == 44576
    np.testing.assert_allclose(parts, new["basis"])
    count = 4 * 44576
    uv = new["uv"][new["texcoords"][:count]].reshape(-1, 4, 2)
    assert np.max(np.ptp(uv[:, :, 0], axis=1)) < 1
    assert np.any(uv[:, :, 0] > 1)
    original = data["corners"][: 11144 * 4]
    _, reps, idx = np.unique(
        pos[original], axis=0, return_index=True, return_inverse=True
    )
    stencil = QuadSubdivision(idx.reshape(-1, 4), len(reps))
    for shape in SHAPES:
        old = np.zeros_like(pos)
        old[data[shape + "_idx"]] = data[shape]
        after = np.zeros_like(parts)
        after[new[shape + "_idx"]] = new[shape]
        np.testing.assert_allclose(
            after[len(pos) :], stencil.apply(old[original[reps]]), atol=1e-8
        )


def test_exterior_acceptance_requires_complete_measured_regions_in_both_directions():
    view = {key: dict(samples=10, p95_mm=0.35, max_mm=0.8) for key in REGIONS}
    measurement = dict(
        mask_version="visible-outer-skin-v1",
        status="awaiting visual review",
        skin_quads=44576,
        intersecting_exterior_triangles=0,
        fitted_to_master=view,
        master_to_fitted=view.copy(),
    )
    require_geometry(measurement)
    for key in ("p95_mm", "max_mm"):
        altered = {
            **view,
            "outer eyelids": {
                **view["outer eyelids"],
                key: view["outer eyelids"][key] + 0.001,
            },
        }
        assert not passed((view, altered))
    with pytest.raises(ValueError):
        require_geometry({**measurement, "intersecting_exterior_triangles": 1})


def test_native_quad_triangulation_catches_fold_crossing(tmp_path):
    import subprocess
    from pathlib import Path
    from workbench import blender

    try:
        exe = blender.executable()
    except ValueError:
        pytest.skip("Blender is unavailable")
    script = tmp_path / "fold.py"
    script.write_text(
        """import sys
sys.path.insert(0, sys.argv[-1])
import numpy as np
from workbench.contact_fit import contacts

# A tilted square intersects the nonplanar quad on its native 0--2 diagonal.
# Treating that quad as a polygon in BVHTree picks a different surface.
points = np.array([[0,0,0],[1,0,0],[1,1,1],[0,1,0],
                   [.49,.49,.46],[.51,.49,.46],[.51,.51,.50],[.49,.51,.50]])
quads = np.arange(8).reshape(2,4)
assert len(contacts(points, quads)) > 0
points[4:, 2] += 1
assert len(contacts(points, quads)) == 0
"""
    )
    subprocess.run(
        [
            exe,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "-t",
            "1",
            "--python-exit-code",
            "7",
            "-P",
            str(script),
            "--",
            str(Path(__file__).resolve().parents[1]),
        ],
        timeout=30,
        check=True,
        capture_output=True,
    )

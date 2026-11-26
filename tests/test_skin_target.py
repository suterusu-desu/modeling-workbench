import pytest
import numpy as np

from workbench.skin_target import envelope
from workbench.skin_transfer import EmbreeScene, TriangleMesh, unit


def test_skin_envelope_selects_continuous_layer_behind_thin_projecting_strip():
    # Two front-facing quads. The narrow strip is four millimetres closer.
    xyz = np.array(
        [
            [-0.03, 0, -0.03],
            [0.03, 0, -0.03],
            [0.03, 0, 0.03],
            [-0.03, 0, 0.03],
            [-0.0007, -0.004, -0.015],
            [0.0007, -0.004, -0.015],
            [0.0007, -0.004, 0.015],
            [-0.0007, -0.004, 0.015],
        ],
        dtype="f4",
    )
    tri = np.array([[0, 1, 2], [2, 3, 0], [4, 5, 6], [6, 7, 4]], dtype="i4")
    scene = EmbreeScene()
    mesh = TriangleMesh(scene, xyz, tri)
    t = xyz[tri]
    normal = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    pitch = 0.0004
    x, z = np.meshgrid(np.arange(-30, 31) * pitch, np.arange(-30, 31) * pitch)
    grid = np.stack([x, np.full_like(x, -0.02), z], axis=-1)
    depth, supported, total = envelope(scene, normal, grid, [0, 1, 0], x.shape, pitch)
    assert mesh is not None and supported == total == x.size
    np.testing.assert_allclose(depth, 0.02, atol=0.00002)


def test_solid_opening_removes_thin_projection_without_lifting_neck():
    from workbench.skin_volume import opened_surface

    def block(lo, hi):
        points = np.array(
            [
                [lo[0], lo[1], lo[2]],
                [hi[0], lo[1], lo[2]],
                [hi[0], hi[1], lo[2]],
                [lo[0], hi[1], lo[2]],
                [lo[0], lo[1], hi[2]],
                [hi[0], lo[1], hi[2]],
                [hi[0], hi[1], hi[2]],
                [lo[0], hi[1], hi[2]],
            ]
        )
        faces = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
            ]
        )
        return points, faces

    body, base = block([-0.012, 0, -0.012], [0.012, 0.018, 0.012])
    strip, extra = block([-0.0006, -0.004, -0.001], [0.0006, 0.0003, 0.001])
    raw = np.vstack((body, strip, [[0, 0.018, 0]])).astype("f4")
    faces = np.vstack((base, extra + 8)).astype("i4")
    t = raw[faces]
    norm = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    scene = EmbreeScene()
    mesh = TriangleMesh(scene, raw, faces)
    # Only the narrow protrusion is in the marked region.
    roi = np.zeros(len(raw))
    roi[8:16] = 1
    result = opened_surface(raw, roi, scene, norm, 1)
    assert mesh is not None
    assert np.min(result[8:16, 1]) > -0.0015
    np.testing.assert_array_equal(result[roi == 0], raw[roi == 0])


def test_visible_area_percentile_is_independent_of_duplicate_surface_samples():
    from workbench.surface_visibility import weighted_percentile

    # A very densely tessellated bristle occupies just one percent of the skin.
    d = np.r_[np.full(100, 0.15), np.full(1000, 3.0)]
    w = np.r_[np.full(100, 0.99 / 100), np.full(1000, 0.01 / 1000)]
    assert weighted_percentile(d, w, 0.95) == pytest.approx(0.15)


def test_orbital_chart_recovers_front_skin_depth_and_pins_posterior_lining():
    from workbench.orbital_chart import fair_orbits

    x, z = np.meshgrid(np.linspace(-0.05, 0.05, 101), np.linspace(-0.04, 0.04, 81))
    flat = np.column_stack((x.ravel(), np.full(x.size, -0.08), z.ravel()))
    grid = np.arange(len(flat)).reshape(x.shape)
    quads = np.stack(
        (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), -1
    ).reshape(-1, 4)
    faces = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])).astype("i4")
    landmarks = np.zeros((68, 3))
    landmarks[36, 0], landmarks[45, 0] = -0.045, 0.045
    raised = flat.copy()
    raised[np.abs(flat[:, 2]) < 0.003, 1] -= 0.004
    lining = np.zeros(len(quads), dtype=bool)
    lining[len(quads) // 2 + 59] = True
    result = fair_orbits(
        raised, flat, quads, flat.astype("f4"), faces, landmarks, {}, lining
    )
    np.testing.assert_array_equal(result[quads[lining]], raised[quads[lining]])
    center = np.argmin(np.linalg.norm(flat[:, [0, 2]], axis=1))
    assert abs(result[center, 1] - flat[center, 1]) < 0.0001
    np.testing.assert_array_equal(result[0], raised[0])

import numpy as np

from workbench.metahuman.locked_skin_detail import pigment_band
from workbench.metahuman.portrait_overlays import jaw_measure
from workbench.metahuman.scan_domains import ear_samples
from workbench.metahuman.static_head_audit import camera, visible_jaw_edge


def test_pinna_support_uses_observed_curves_even_with_missing_endpoints():
    curve = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
    marks = {"crv_ear_inner_helix_l": curve, "pt_ear_lobule_connection_l": np.array([])}
    np.testing.assert_array_equal(ear_samples(marks), curve)


def test_oblique_far_mandible_is_on_exposed_skin_boundary():
    mask = np.zeros((80, 60), dtype=bool)
    mask[:, 10:42] = True
    for left, x in ((True, 10), (False, 41)):
        edge = visible_jaw_edge(mask, 21, 70, left)
        assert np.all(edge[:, 0] == x)
        np.testing.assert_array_equal(edge[:, 1], np.arange(22, 69))


def test_pigment_detail_preserves_zero_contrast_and_dark_freckle_sign():
    image = np.full((41, 41, 3), 120, dtype=np.uint8)
    np.testing.assert_allclose(pigment_band(image), 0, atol=0.00001)
    image[20, 20] = 70
    assert pigment_band(image)[20, 20] < -0.4


def test_convex_chin_remains_convex_through_horizontal_tangent():
    angle = np.linspace(0.1, 2.1, 161)
    arc = np.stack((50 * np.cos(angle), 50 * np.sin(angle)), axis=1)
    for points in (arc, arc[::-1]):
        assert jaw_measure(points, [1, 0], resolution_px=1.0)["pass_gate"]


def test_seed_camera_maps_optical_axis_to_pixel_center():
    center = np.array([0.08, -0.03, 0.14])
    for angle in (0, 90, -90, 180, 45, -45):
        cam = camera(angle, center, 0.28, 472)
        np.testing.assert_allclose(
            np.array(cam["projection"]) @ [*center, 1], [235.5, 235.5]
        )

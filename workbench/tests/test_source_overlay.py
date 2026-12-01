import cv2
import numpy as np

from workbench.tripo_workflow.profile_evidence import trace_error
from workbench.tripo_workflow.source_overlay import (
    correspond,
    locked_edit,
    overlay_images,
    profile_alignment,
    release_checks,
)


def test_pixel_lock_has_no_outside_bleed():
    a = np.full((64, 64, 3), 183, dtype="u1")
    b = np.full_like(a, 91)
    q = locked_edit(a, b, [[[16, 16], [46, 16], [46, 46], [16, 46]]], 7)
    assert np.array_equal(q[31, 31], a[31, 31])
    assert np.all(q[:16] == b[:16])
    assert np.all(q[:, 47:] == b[:, 47:])
    assert b[16, 16, 0] < q[16, 16, 0] < a[16, 16, 0]


def test_visible_motion_and_occlusion_are_distinct():
    a = np.random.default_rng(42).integers(5, 246, (96, 96, 3), dtype="u1")
    b = np.roll(a, (3, -4), axis=(0, 1))
    assert correspond(a, b, [(45, 40)])[0]["distance_px"] == 5
    assert correspond(a, a, [(45, 40)])[0]["distance_px"] == 0
    b[:] = 100
    assert correspond(a, b, [(45, 40)])[0]["distance_px"] is None


def test_reflected_registration_keeps_chin_independent():
    width = 160
    left = {"eye": [20, 40], "nose": [9, 50], "lip": [18, 60], "chin": [20, 75]}
    right = {k: [width - 1 - x + 2, y + 1] for k, (x, y) in left.items()}
    right["chin"][1] += 7
    _, residual = profile_alignment(left, right, width, ("eye", "nose", "lip"))
    assert abs(residual["chin"] - 7) < 1e-8


def test_profile_error_is_measured_on_the_actual_image():
    image = np.full((180, 180, 3), 204, "u1")
    cv2.rectangle(image, (40, 40), (140, 160), (176, 125, 103), -1)
    assert trace_error(image, [[37, 90], [36, 110]])["max_px"] == 4
    maps = overlay_images(image, image)
    assert not maps["diff-4x"].any()
    assert np.array_equal(maps["contours"][:, :, 0], maps["contours"][:, :, 1])


def test_threshold_is_strict_and_unobservable_features_hold_the_gate():
    from workbench.tripo_workflow.source_overlay import FACE_VIEWS

    records = {
        view: {
            "unverified_features": [],
            "stations": {"lip": [{"distance_px": 1}]},
            "skin_patches": {"cheek": {"periodic_peak_energy": 0}},
        }
        for view in FACE_VIEWS
    }
    profiles = {
        "views": {side: {"candidate_skin": {"max_px": 1}} for side in ("left", "right")}
    }
    records["right"]["unverified_features"] = ["ear"]
    profiles["views"]["left"]["candidate_skin"]["max_px"] = 2
    checks = release_checks(records, profiles)
    assert not checks["native_measurement_passed"]
    assert len(checks["measurement_holds"]) == 2

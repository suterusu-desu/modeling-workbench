import cv2
import numpy as np

from workbench.tripo_workflow.hero_front import (
    frontal_stations,
    pupil_centers,
    skin_retouch,
)


def test_pupil_height_uses_visible_pigment_in_partially_covered_iris():
    image = np.full((85, 150, 3), 166, dtype=np.uint8)
    marks = np.zeros((478, 2))
    for i, x in ((468, 42), (473, 106)):
        marks[i] = [x, 42]
        marks[i + 1] = [x - 16, 42]
        marks[i + 3] = [x + 16, 42]
        cv2.circle(image, (x, 39), 4, (8, 8, 8), -1)
        image[37, x] = 220
    np.testing.assert_allclose(
        pupil_centers(image, marks), [[42, 39], [106, 39]], atol=0.1
    )


def test_skin_touchup_stays_inside_hand_traced_skin():
    original = np.full((48, 48, 3), 80, dtype=np.uint8)
    revised = np.full_like(original, 120)
    polygon = [[10, 10], [10, 39], [39, 39], [39, 10]]
    result, weights = skin_retouch(original, revised, [polygon], 6)
    assert np.array_equal(result[weights == 0], original[weights == 0])
    assert np.all(result[25, 25] == 120)
    assert np.all((result[11, 25] > 80) & (result[11, 25] < 120))


def test_front_stations_use_both_outer_ears_and_anatomical_chin():
    mask = np.zeros((160, 160), dtype=bool)
    mask[10:128, 35:125] = True
    mask[54:94, 24:36] = True
    mask[52:91, 124:136] = True
    mask[125:, 54:106] = True
    marks = np.zeros((478, 2))
    marks[152] = [80, 125]
    marks[172], marks[397] = [39, 100], [121, 101]
    result = frontal_stations(mask, marks, np.array([[59.0, 66.0], [101.0, 66.0]]))
    assert result["eye_to_crown_over_eye_to_chin"] == 56 / 59
    assert result["screen_left_right_height_delta_px"] == {
        "pupil": 0,
        "ear_top": 2,
        "ear_bottom": 3,
        "jaw_angle": 1,
    }
    assert result["neck_bottom_span_x"] == [54, 105]

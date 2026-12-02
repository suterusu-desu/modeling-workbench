import numpy as np

from workbench.tripo_workflow.portrait_frame import frame_rows, neck_matte


def test_crop_fits_stations_and_translates_closed_lips_as_one_patch():
    stations = {
        key: [80, y]
        for key, y in {
            "crown": 10,
            "brow": 45,
            "pupils": 60,
            "nose_base": 80,
            "chin": 120,
        }.items()
    }
    rows, scale, cap, _ = frame_rows(
        160, stations, (90, 101), crown=15, pupils=70, chin=145, chin_drop=3, lip_drop=1
    )
    assert np.all(np.diff(rows) > 0)
    np.testing.assert_allclose(rows[[10, 60, 120]], [15, 70, 145])
    source = np.arange(160)
    uniform = (source - 60) * scale + 70
    np.testing.assert_allclose(rows[45:81], uniform[45:81])
    np.testing.assert_allclose(rows[90:102], uniform[90:102] + scale)
    np.testing.assert_allclose(rows[5:20], uniform[5:20] + cap * scale)


def test_taper_protects_face_and_seats_a_narrower_neck_at_cut():
    mask = np.zeros((160, 160), bool)
    mask[:, 30:131] = True
    guide = np.zeros_like(mask)
    guide[:, 32:129] = True
    guide[115:145, 36:125] = True
    marks = np.zeros((478, 2))
    marks[[13, 14]] = [80, 85]
    ys = np.arange(90, 125, 5)
    left = [34, 40, 48, 56, 64, 73, 80]
    marks[[172, 136, 150, 149, 176, 148, 152]] = np.column_stack([left, ys])
    marks[[397, 365, 379, 378, 400, 377, 152]] = np.column_stack(
        [160 - np.array(left), ys]
    )
    marks[[58, 288]] = [[30, 75], [130, 75]]
    alpha = neck_matte(mask, guide, marks, 150, 0.8)
    assert np.all(alpha[:85] == 1)
    for y in (120, 135, 150):
        span = np.ptp(np.flatnonzero(alpha[y] > 0.5))
        assert 0.77 < span / (marks[397, 0] - marks[172, 0]) < 0.83

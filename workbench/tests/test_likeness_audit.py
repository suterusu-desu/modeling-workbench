import numpy as np
import pytest

from workbench.likeness_audit.features import similarity
from workbench.likeness_audit.metrics import hair_metrics, line_distance


def test_face_alignment_keeps_scale_rotation_and_translation():
    xy = np.array([[1.0, 1], [5, 2], [3, 4], [2, 6], [4, 6]])
    a = np.array([[0, -2], [2, 0]])
    obs = xy @ a + [10, 17]
    affine = similarity(xy, obs)
    np.testing.assert_allclose(xy @ affine[:, :2].T + affine[:, 2], obs, atol=1e-8)


def test_bald_patch_is_counted_in_reference_hair_even_when_candidate_matte_omits_it():
    y, x = np.indices((180, 180))
    texture = (28 + 22 * np.cos(x * 0.8)).astype("u1")
    photo = np.repeat(texture[:, :, None], 3, axis=2)
    reference = np.zeros(x.shape, bool)
    reference[8:-8, 8:-8] = True
    cand = reference.copy()
    cand[60:120, 65:115] = False
    image = photo.copy()
    image[reference & ~cand] = [170, 116, 87]
    row = hair_metrics(photo, image, reference, cand, 160)
    assert row["exposed_scalp_fraction"] > 0.10
    assert row["iou"] == pytest.approx(cand.sum() / reference.sum())
    assert line_distance([[0, 0], [5, 0]], [[0, 2], [5, 2]])["median_px"] == 2

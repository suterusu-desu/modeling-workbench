"""Hair direction, camera coordinates and fit/validation isolation tests."""

import numpy as np
import pytest

from workbench.hair_author import cameras, fields


@pytest.mark.parametrize("angle", [0.0, np.pi / 4, np.pi / 2])
def test_axial_tangent_tracks_native_image_stripes(angle):
    y, x = np.indices((110, 110))
    distance = -np.sin(angle) * x + np.cos(angle) * y
    luminance = np.uint8(90 + 60 * np.cos(distance * 0.7))
    rgb = np.repeat(luminance[:, :, None], 3, axis=2)
    mask = np.ones_like(luminance, dtype=bool)
    mask[:4] = False
    direction, confidence = fields.orientation_field(rgb, mask, 80)
    angular_error = (
        np.abs(
            np.arctan2(np.sin(2 * (direction - angle)), np.cos(2 * (direction - angle)))
        )
        * 0.5
    )
    assert np.quantile(angular_error[15:-15, 15:-15], 0.95) < np.deg2rad(1)
    assert np.median(confidence[15:-15, 15:-15]) > 0.9
    assert not np.any(confidence[~mask])


@pytest.mark.parametrize("yaw", [-135, -90, 0, 45, 90, 180])
def test_native_image_coordinates(yaw):
    mat, toward = cameras.axes(yaw)
    camera = {"projection": np.column_stack([mat * 1000, [500, 400]]).tolist()}
    xyz = np.column_stack([np.zeros(3), np.zeros(3), [0, 0.05, 0.1]])
    assert np.allclose(cameras.project(xyz, camera)[:, 1], [400, 350, 300])
    assert np.allclose(mat @ toward, 0)
    assert np.allclose(np.cross(mat[0], mat[1]), -toward)


def test_validation_never_reads_photos_before_training_fit(tmp_path):
    with pytest.raises(ValueError, match="Fit and freeze"):
        fields.validation_fields(tmp_path)

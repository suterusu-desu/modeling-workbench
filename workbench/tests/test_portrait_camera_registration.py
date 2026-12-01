import numpy as np
import pytest

from workbench.hair_author.split_registration import through_rigid_registration


def test_registration_preserves_native_pixels_and_view_axis():
    camera = dict(projection=[[3, 0, 0, 52], [0, -3, 0, 89]], toward_camera=[0, 0, 1])
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    translation = np.array([0.6, -1.4, 0.9])
    points = np.array([[1, -3, 2], [0.2, 4, 3], [-5, 1, 0]])
    moved = points @ rotation + translation
    result = through_rigid_registration(camera, rotation, translation)
    np.testing.assert_allclose(
        np.c_[points, np.ones(3)] @ np.array(result["projection"]).T,
        np.c_[moved, np.ones(3)] @ np.array(camera["projection"]).T,
    )
    np.testing.assert_allclose(
        result["toward_camera"] @ rotation, camera["toward_camera"]
    )
    with pytest.raises(ValueError, match="rigid"):
        through_rigid_registration(camera, rotation * 1.1, translation)

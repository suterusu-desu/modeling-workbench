import numpy as np

from workbench.likeness_audit.audit import photographed_face_control
from workbench.metahuman.photo_material import remap_control
from workbench.strand_ue import library_path


def test_known_face_control_does_not_replace_frozen_hair():
    shape = (96, 96)
    face = np.full((*shape, 3), 144, "u1")
    surround = np.full_like(face, 12)
    marks = np.tile([[10, 10], [85, 10], [85, 85], [10, 85]], (117, 1))
    hair = np.zeros(shape, bool)
    hair[20:50, 20:70] = True
    result = photographed_face_control(face, marks, hair, surround)
    assert (result[33, 42] == 12).all()
    assert (result[66, 60] == 144).all()
    assert (result[0, 0] == 12).all()


def test_camera_warp_preserves_native_pixel_grid_at_identity():
    points = np.array([[3, 3], [17, 8], [10, 18], [27, 23]])
    x, y = remap_control((31, 33), points, points)
    iy, ix = np.indices((31, 33))
    np.testing.assert_array_equal(x, ix)
    np.testing.assert_array_equal(y, iy)


def test_groom_family_is_explicit_and_existing_hair_route_still_works():
    assert (
        library_path("Hair_S")
        == "/MetaHumanCharacter/Optional/Grooms/GroomAssets/Hair/Hair_S/Hair_S"
    )
    assert library_path("Peachfuzz_M_Thin", "Peachfuzz").endswith(
        "/Peachfuzz/Peachfuzz_M_Thin/Peachfuzz_M_Thin"
    )

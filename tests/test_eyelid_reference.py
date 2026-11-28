import numpy as np

from workbench.eyelid_reference import transfer


def test_open_globe_lower_lid_and_canthi_remain_exact():
    photo = np.full((40, 30, 3), 90, dtype=np.uint8)
    lid = np.full_like(photo, 160)
    samples = [(3, 20, 20, 20), (15, 10, 22, 15), (27, 20, 20, 20)]
    result = transfer(photo, lid, samples, closure=0.5, height=10, corner_feather=4)
    assert np.all(result[15, 15] == 160)
    assert np.array_equal(result[17:, 15], photo[17:, 15])
    assert np.array_equal(result[:, [3, 27]], photo[:, [3, 27]])
    assert np.array_equal(result[:5], photo[:5])

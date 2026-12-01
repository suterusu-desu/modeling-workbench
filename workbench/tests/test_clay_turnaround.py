import numpy as np
import pytest

from workbench.hair_author.clay_turnaround import frame_offsets


def test_offsets_use_only_supported_stations():
    source = np.zeros((140, 140), bool)
    source[25:100, 48:89] = True
    shifted = np.roll(source, (4, -3), axis=(0, 1))
    assert frame_offsets(source, shifted) == {
        "left_px": -3,
        "right_px": -3,
        "crown_px": 4,
    }
    with pytest.raises(ValueError, match="common silhouette"):
        frame_offsets(source, np.zeros_like(source))

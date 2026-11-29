"""Image-only optics measurement regressions for the physical hair swatch."""

import numpy as np

from workbench.hair_author.appearance import candidate_inputs, cost, features


def test_source_background_never_biases_measured_hair_color():
    y, x = np.mgrid[:64, :64]
    mask = (x > 8) & (x < 55) & (y > 9) & (y < 57)
    base = np.uint8(20 + 80 * (np.sin(0.5 * x + 0.2 * y) ** 6))
    image = np.stack((base + 3, base, base), axis=-1)
    stats = features(image, mask)
    image[~mask] = [255, 220, 120]
    assert features(image, mask) == stats
    assert stats["core_red_minus_blue_levels"] == 3
    assert stats["highlight_full_width_px_p50"] > 0
    assert 0 < stats["highlight_half_prominence_fraction"] < 1
    assert cost(stats, stats) == 0


def test_both_hair_models_share_finite_direct_color_targets():
    v = candidate_inputs({"core_srgb": [42, 38, 39]})
    assert {x["model"] for x in v[2:]} == {"HUANG", "CHIANG"}
    assert all(min(x["linear_reflectance"]) > 0 for x in v[2:])
    assert v[0]["melanin"] == v[1]["melanin"] == 0.82

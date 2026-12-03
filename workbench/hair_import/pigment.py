"""One neutral daylight pigment for the native strand shader and its card approximation."""

import numpy as np

MELANIN = 0.93
REDNESS = 0.075
ROUGHNESS = 0.24
RADIAL = 0.31
COAT = 0.12


def card_srgb(melanin=MELANIN, redness=REDNESS, radial=RADIAL):
    """Invert Chiang's reflectance-to-absorption fit for a surface-card base colour."""
    if not all(np.isfinite(x) and 0 <= x <= 1 for x in (melanin, redness, radial)):
        raise ValueError("Hair pigment and radial roughness must be in [0,1]")
    if melanin == 1:
        return (0, 0, 0)
    concentration = -np.log1p(-melanin)
    sigma = concentration * (
        (1 - redness) * np.array([0.506, 0.841, 1.653])
        + redness * np.array([0.343, 0.733, 1.924])
    )
    optical_path = np.polyval([0.245, 5.574, -10.73, 2.532, -0.215, 5.969], radial)
    linear = np.exp(-optical_path * np.sqrt(sigma))
    srgb = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    return tuple(int(x) for x in np.rint(255 * srgb))

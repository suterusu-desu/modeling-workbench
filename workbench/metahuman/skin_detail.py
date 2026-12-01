"""Separate native tangent-space pore relief from the lower-frequency head shape."""

from pathlib import Path

import numpy as np


def pore_maps(normals, radius_px):
    """Return a tangent slope residual and a short-range concavity signal.

    PNG input uses the native DCC tangent convention. Image rows increase down.
    A constant normal or constant planar slope contributes no micro-relief.
    """
    import cv2

    if radius_px <= 0 or normals.ndim != 3 or normals.shape[-1] < 3:
        raise ValueError("Expected a tangent normal image and positive filter radius")
    n = normals[:, :, :3].astype("f4") / 127.5 - 1
    slope = n[:, :, :2] / np.maximum(n[:, :, 2:], 0.25)
    slope -= cv2.GaussianBlur(slope, (0, 0), radius_px)
    # A depression has converging outward normals. Convert top-origin rows to UV v.
    divergence = np.gradient(slope[:, :, 0], axis=1) - np.gradient(
        slope[:, :, 1], axis=0
    )
    cavity = 1 - np.clip(-divergence, 0, 0.35)
    residual = np.dstack((slope, np.ones_like(cavity)))
    residual /= np.linalg.norm(residual, axis=2, keepdims=True)
    return np.rint(127.5 * (residual + 1)).astype("u1"), np.rint(255 * cavity).astype(
        "u1"
    )


def prepare(normal_path, output, *, full_native=False):
    from PIL import Image

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(normal_path) as im:
        rgb = np.asarray(im.convert("RGB"))
    # Use a fixed fraction of the native face UV extent across DCC export resolutions.
    micro, cavity = pore_maps(rgb, max(0.75, rgb.shape[1] / 1024))
    Image.fromarray(rgb if full_native else micro).save(output / "native-pores.png")
    Image.fromarray(cavity).save(output / "pore-cavity.png")


def match_hidden_skin(native_path, scan_path, output):
    """Match the native hidden lining to nearby measured scan pigmentation in linear light."""
    import cv2
    from PIL import Image

    from scipy.ndimage import distance_transform_edt

    native = np.asarray(Image.open(native_path).convert("RGB"))
    scan = np.asarray(Image.open(scan_path).convert("RGBA"))
    linear = lambda a: np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    small = (512, 512)
    observed = (
        cv2.resize(scan[:, :, :3], small, interpolation=cv2.INTER_AREA).astype("f4")
        / 255
    )
    base = cv2.resize(native, small, interpolation=cv2.INTER_AREA).astype("f4") / 255
    valid = (
        (cv2.resize(scan[:, :, 3], small, interpolation=cv2.INTER_AREA) > 245)
        & (base.min(2) > 0.07)
        & (observed.min(2) > 0.10)
    )
    if not np.any(valid):
        raise ValueError("Missing skin samples for hidden material registration")
    log_ratio = np.log(
        np.maximum(linear(observed), 0.005) / np.maximum(linear(base), 0.005)
    )
    nearest = distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    field = np.empty_like(log_ratio)
    for ch in range(3):
        channel = np.clip(
            log_ratio[:, :, ch], *np.quantile(log_ratio[valid, ch], [0.02, 0.98])
        )
        field[:, :, ch] = cv2.GaussianBlur(
            cv2.medianBlur(channel[tuple(nearest)].astype("f4"), 5), (0, 0), 4
        )
    gain = np.exp(cv2.resize(field, native.shape[1::-1], interpolation=cv2.INTER_CUBIC))
    result = np.maximum(linear(native.astype("f4") / 255) * gain, 0)
    srgb = np.where(
        result <= 0.0031308, 12.92 * result, 1.055 * result ** (1 / 2.4) - 0.055
    )
    Image.fromarray(np.rint(np.clip(srgb, 0, 1) * 255).astype("u1")).save(output)

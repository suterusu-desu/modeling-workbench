"""Image-space tangents for combing within measured lock corridors."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def comb(pixels, angles, confidence, bias):
    """Follow measured unoriented tangents with the direction of growth fixed at the root."""
    out = pixels.copy()
    prev = np.asarray(bias)
    h, w = angles.shape
    for j in range(1, pixels.shape[1]):
        c = out[:, j - 1]
        x, y = np.rint(c).astype(int).T
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        theta = angles[y, x]
        direction = np.column_stack((np.cos(theta), np.sin(theta)))
        planned = pixels[:, j] - pixels[:, j - 1]
        size = np.linalg.norm(planned, axis=1, keepdims=True)
        preferred = 0.65 * prev + 0.35 * planned / np.maximum(size, 1e-12)
        direction *= np.where((preferred * direction).sum(1) < 0, -1, 1)[:, None]
        mix = 0.68 * confidence[y, x, None]
        d = (1 - mix) * preferred + mix * direction
        prev = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.0e-12)
        out[:, j] = c + prev * size
    return out


def feather_tips(paths, photo, mask, width_px):
    """Comb the exposed tips toward nearby photographed lock centers in each transverse row."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(float)
    density = mask * np.maximum(0.0, 1 - gray / 150.0) ** 3
    # First moment of a Gaussian-windowed distribution gives a continuous
    # convergence field across locks, including subpixel feathered edges.
    mass = gaussian_filter1d(density, width_px, axis=1)
    momentum = gaussian_filter1d(density * np.arange(gray.shape[1]), width_px, axis=1)
    centers = momentum / np.maximum(mass, 1.0e-9)
    x, y = np.rint(paths).astype(int).transpose(2, 0, 1)
    x = x.clip(0, gray.shape[1] - 1)
    y = y.clip(0, gray.shape[0] - 1)
    weight = np.clip((np.linspace(0, 1, paths.shape[1]) - 0.70) / 0.26, 0, 1)
    weight = weight**2 * (3 - 2 * weight)
    drift = np.where(mass[y, x] > 0.007, centers[y, x] - x, 0)
    paths[:, :, 0] += (
        np.clip(gaussian_filter1d(drift, 1.0, axis=1), -2 * width_px, 2 * width_px)
        * weight
    )
    return paths


def orientation_field(rgb, mask, head_width):
    """Axial hair tangent (native x-right/y-down radians), multiscale structure tensor."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    sw = np.zeros(grey.shape, "f4")
    cx = sw.copy()
    sy = sw.copy()
    for frac in (0.0018, 0.004, 0.009):
        s = max(0.58, frac * head_width)
        smooth = cv2.GaussianBlur(grey, (0, 0), s)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) * s
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) * s
        xx, yy, xy = [
            cv2.GaussianBlur(t, (0, 0), 2 * s) for t in (gx * gx, gy * gy, gx * gy)
        ]
        xx_yy = xx - yy
        xy2 = 2 * xy
        anis = np.hypot(xx_yy, xy2)
        strength = xx + yy
        reliable = anis / (strength + 1e-9)
        local = np.clip(strength / max(np.quantile(strength[mask], 0.58), 1e-8), 0, 1)
        w = reliable * local
        cx -= w * xx_yy / (anis + 1e-9)
        sy -= w * xy2 / (anis + 1e-9)
        sw += w
    orient = (0.5 * np.arctan2(sy, cx)) % np.pi
    confidence = np.hypot(sy, cx) / 3
    return np.where(mask, orient, 0).astype("f4"), np.where(mask, confidence, 0).astype(
        "f4"
    )

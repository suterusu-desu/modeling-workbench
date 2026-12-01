"""Recover ordered lock centrelines from labelled sculpt crests and the native camera depth."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from ..strand_binding import unit
from .projection import Mesh


def ruler(root, view):
    root = Path(root)
    im = Image.open(root / "qa" / (view + "-v2-clay.png")).convert("RGB")
    im.thumbnail((627, 627))
    draw = ImageDraw.Draw(im)
    for i in range(0, 626, 50):
        draw.line((i, 0, i, 627), fill=(151, 173, 175))
        draw.line((0, i, 627, i), fill=(151, 173, 175))
        draw.text((i + 2, 3), str(i), fill="black")
        draw.text((1, i + 2), str(i), fill="black")
    im.save(root / "qa" / (view + "-trace-ruler.png"))


def recover(source, cameras, xyz, triangles, skin, peaks, flow, confidence):
    mesh = Mesh(xyz, triangles)
    bank = cKDTree(peaks)
    surface = cKDTree(skin)
    guides = []
    for view, paths in source["views"].items():
        cam = cameras[view]
        matrix = np.array(cam["projection"])
        toward = np.array(cam["toward_camera"])
        _, depth = mesh.raster(cam, (0, 0, *cam["size"]))
        for path in paths:
            xy = np.asarray(path) * source["pixel_scale"]
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            u = np.linspace(0, 1, 28)
            xy = PchipInterpolator(arc / arc[-1], xy)(u)
            x, y = np.rint(xy).astype(int).clip(0, np.array(cam["size"]) - 1).T
            z = depth[y, x].copy()
            valid = np.isfinite(z)
            if valid.sum() < 12:
                raise ValueError(
                    f"Visible lock has only {valid.sum()} samples in {view}: {path[0]}"
                )
            z = np.interp(u, u[valid], z[valid])
            z = gaussian_filter1d(
                median_filter(z, size=5, mode="nearest"), 1.4, mode="nearest"
            )
            plane = (xy - matrix[:, 3]) @ np.linalg.pinv(matrix[:, :3]).T
            curve = plane + (z - plane @ toward)[:, None] * toward
            dist, ix = bank.query(curve)
            crest = peaks[ix] - curve
            curve += 0.42 * gaussian_filter1d(
                crest * np.exp(-((dist[:, None] / 0.008) ** 2)), 1.15, axis=0
            )
            _, ix = surface.query(curve)
            axis = flow[ix].copy()
            direction = unit(np.gradient(curve, axis=0))
            axis *= np.where((axis * direction).sum(1) > 0, 1, -1)[:, None]
            step = np.linalg.norm(np.gradient(curve, axis=0), axis=1)
            delta = np.cumsum(
                (axis - direction) * step[:, None] * confidence[ix, None], axis=0
            )
            curve += 0.24 * (delta - u[:, None] * delta[-1])
            guides.append(gaussian_filter1d(curve, 0.85, axis=0, mode="nearest"))
    return np.array(guides)

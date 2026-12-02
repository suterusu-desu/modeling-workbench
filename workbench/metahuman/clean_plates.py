"""Trace and measure the editable head against direct photographs without refitting cameras."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from ..tripo_workflow import packs
from ..tripo_workflow.bakeoff import plate
from ..tripo_workflow.landmarks import matte
from .portrait_overlays import publish
from .photo_beard import VIEWS

CHAINS = {
    "outer-jaw-left": [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152],
    "outer-jaw-right": [356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152],
    "brow-left": [70, 63, 105, 66, 107],
    "brow-right": [336, 296, 334, 293, 300],
    "upper-lid-left": [33, 246, 161, 160, 159, 158, 157, 173, 133],
    "upper-lid-right": [362, 398, 384, 385, 386, 387, 388, 466, 263],
    "lower-lid-left": [33, 7, 163, 144, 145, 153, 154, 155, 133],
    "lower-lid-right": [362, 382, 381, 380, 374, 373, 390, 249, 263],
    "nose": [98, 97, 2, 326, 327],
    "nasal-bridge": [168, 6, 197, 195, 5],
    "upper-lip": [61, 40, 37, 0, 267, 270, 291],
    "mouth-seam": [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
    "lower-lip": [61, 91, 181, 17, 405, 321, 291],
}
MACROS = (
    "eyes-and-brows",
    "mouth-and-chin",
    "lips-and-stubble",
    "outer-jaw-left",
    "outer-jaw-right",
)


def resample(p, step=1.0):
    p = np.asarray(p, dtype=float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] < 1:
        raise ValueError("Degenerate outline")
    a = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(a, s, k) for k in p.T], axis=1)


def trace(image, path, radius):
    """Follow the normal image gradient near an independently observed contour."""
    p = resample(path, 2.0)
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f4")
    g = cv2.GaussianBlur(g, (0, 0), 1.6)
    grad = [
        cv2.Sobel(g, -1, int(axis == 0), int(axis == 1), ksize=3) / 8 for axis in (0, 1)
    ]
    t = np.gradient(gaussian_filter1d(p, 2, axis=0, mode="nearest"), axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    n /= np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
    offsets = np.arange(-radius, radius + 1)
    q = p[:, None] + n[:, None] * offsets[None, :, None]
    dx, dy = [
        map_coordinates(k, q[..., ::-1].transpose(2, 0, 1), order=1, mode="nearest")
        for k in grad
    ]
    score = np.minimum(18, abs(dx * n[:, 0, None] + dy * n[:, 1, None])) - 0.10 * abs(
        offsets
    )
    change = abs(offsets[:, None] - offsets)
    penalty = 0.8 * change + 0.25 * change**2
    parents = np.zeros(score.shape, "i2")
    best = score[0]
    for i in range(1, len(score)):
        choices = best[:, None] - penalty
        parents[i] = choices.argmax(0)
        best = choices.max(0) + score[i]
    route = [int(best.argmax())]
    for layer in parents[:0:-1]:
        route.append(layer[route[-1]])
    return q[np.arange(len(q)), route[::-1]]


def compare_curves(photo, model):
    a, b = resample(photo), resample(model)
    error = np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]]
    return dict(p95_px=float(np.percentile(error, 95)), max_px=float(error.max()))


def observed(root, review, stage):
    root, review = Path(root), Path(review)
    d = root / ("photography-" + stage)
    photos = Path(packs.read(review / "crown-case.json")["photos"])
    fixed = packs.read(review / "landmark-observations.json")
    manual = packs.read(review / "native-traces.json")
    det = packs.read(d / "detected.json")
    dest = review / ("base-plates" if stage == "inspect" else stage + "-plates")
    data = {}
    handles = packs.read(d / "handle-pixels.json")
    base = packs.read(root / "photography-inspect/handle-pixels.json")
    for v in VIEWS:
        ref = np.asarray(Image.open(photos / (v + ".png")).convert("RGB"))
        rgb, alpha = plate(d / (v + ".png"))
        result = np.asarray(rgb.convert("RGB"))
        masks = [
            matte(ref)[1],
            np.asarray(Image.open(d / (v + ".png")).convert("RGBA"))[:, :, 3] > 127,
        ]
        curves = {}
        for who, image, fm in (
            ("photo", ref, fixed[v].get("ref")),
            ("render", result, det[v]),
        ):
            seeds = (
                {k: np.array(fm)[ids] for k, ids in CHAINS.items()}
                if fm is not None and v.startswith("front")
                else {}
            )
            for name, points in manual[v][who].items():
                pts = np.array(points, float)
                if stage != "inspect" and who == "render":
                    from scipy.interpolate import RBFInterpolator

                    start = np.array(base[v])
                    move = np.array(handles[v]) - start
                    pts += RBFInterpolator(
                        start, move, kernel="thin_plate_spline", smoothing=16
                    )(pts)
                seeds[name] = pts
            curves[who] = {
                key: trace(image, path, 6 if fm is not None and key in CHAINS else 9)
                for key, path in seeds.items()
            }
        # Reference defines every native crop. Profile views expose only their near eye and ear.
        eye = np.concatenate(
            [a for k, a in curves["photo"].items() if "lid" in k or "brow" in k]
        )
        lips = curves["photo"]["mouth-seam"]
        jaw = np.concatenate(
            [a for k, a in curves["photo"].items() if "outer-jaw" in k]
        )

        def box(points, pad):
            lo = np.floor(np.min(points, 0) - pad).astype(int).clip(0, 1253)
            hi = np.ceil(np.max(points, 0) + pad).astype(int).clip(1, 1254)
            return [*lo.tolist(), *hi.tolist()]

        boxes = {
            "eyes-and-brows": box(eye, 36),
            "mouth-and-chin": box(
                np.vstack([lips, jaw[jaw[:, 1] > lips[:, 1].mean()]]), 24
            ),
            "lips-and-stubble": box(lips, 72),
        }
        boxes.update(
            {
                k: box(a, 20)
                for k, a in curves["photo"].items()
                if k.startswith("outer-jaw")
            }
        )
        smooth = publish(dest, v, ref, result, *masks, curves, boxes)
        diff = {
            k: compare_curves(a, curves["render"][k])
            for k, a in curves["photo"].items()
            if k in curves["render"]
        }
        # Score the top arc from each image's independent silhouette. The front
        # photo's inpaint remains visible in the plate but is owner-excluded.
        if v != "front":
            from .crown_audit import dome

            y = np.where(masks[0])[0].min()
            a = dome(masks[0], y + 0.18 * ref.shape[0])
            b = dome(masks[1], ref.shape[0])
            ok = np.isfinite(a) & np.isfinite(b)
            diff["crown"] = compare_curves(
                np.c_[np.where(ok)[0], a[ok]], np.c_[np.where(ok)[0], b[ok]]
            )
        data[v] = dict(
            features=diff,
            jaw_smoothness=smooth,
            boxes=boxes,
            traces={
                side: {k: a[::3].round(2).tolist() for k, a in row.items()}
                for side, row in curves.items()
            },
        )
    packs.write(dest / "contours.json", data)
    return data

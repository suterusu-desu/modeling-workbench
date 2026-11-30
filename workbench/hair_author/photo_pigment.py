"""Fit a static per-shaft absorption distribution using two matched Cycles reflectance plates."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from .photo_visibility import ownership
from .projection import Mesh
from ..strand_binding import GROUPS
from ..likeness_audit.audit import VIEWS, read, save


def gray(path):
    return np.array(Image.open(path).convert("L"), dtype=np.float32)


def calibrate(case, folder, base_plates, bright_plates, gain=12.0):
    case = read(case)
    folder = Path(folder)
    base_plates, bright_plates = map(Path, (base_plates, bright_plates))
    cameras = read(case["cameras"])
    refs = Path(case["pack"]) / "normalized"
    base = Path(case["baseline_hair"])
    with np.load(folder / "geometry.npz") as g:
        mesh = Mesh(g["xyz"], g["triangles"])
    with np.load(folder / "bound.npz") as f:
        data = dict(f)
    q = np.concatenate([data[k] for k in GROUPS[:-1]])
    r = np.concatenate([data[k + "_radius"] for k in GROUPS[:-1]])
    n = len(q)
    s = np.zeros(n)
    w = np.zeros(n)
    family = []
    for name, file in VIEWS.items():
        key = "face" if name == "front" else name
        cam = cameras[key]
        ref = gray(refs / (name + ".png"))
        mask = gray(base / "refs" / (key + "_mask.png")) > 127
        plate = gray(base_plates / (file + ".png"))
        control = gray(bright_plates / (file + ".png"))
        delta = control - plate
        depth = mesh.raster(cam, (0, 0, *ref.shape[::-1]))[1]
        owner = ownership(q, r, cam, depth)
        use = (
            (owner >= 0)
            & mask
            & (delta > 12)
            & (gray_alpha(base_plates / (file + "-alpha.png")) > 0.9)
        )
        # Remove broad illumination discrepancies. Only the fibre-scale residual
        # and a small robust mean bias inform a single, view-independent pigment.
        residual = ref - plate
        large = cv2.GaussianBlur(residual, (0, 0), 9)
        target = residual - large + np.clip(large, -7, 4)
        id = owner[use]
        ratio = np.clip(target[use] / delta[use], -0.85, 1.05)
        s += np.bincount(id, ratio, minlength=n)
        w += np.bincount(id, minlength=n)
        family.append(
            dict(
                view=name,
                sampled_pixels=int(use.sum()),
                control_median_gain=float(np.median(delta[use])),
            )
        )
    response = s / np.maximum(w, 1)
    seen = w >= 5
    # Footprints narrower than a native pixel contain several fibres. Undo
    # mixing only by calibrating the population's spread; keep dark pigmentation
    # as the median and reserve light cortex for the upper measured tail.
    weights = np.quantile(response[seen], [0.12, 0.50, 0.90])
    centered = response - weights[1]
    plus = np.maximum(centered, 0) / max(weights[2] - weights[1], 0.05)
    minus = np.minimum(centered, 0) / max(weights[1] - weights[0], 0.05)
    logfactor = np.clip(plus**1.45 * 1.55 + minus * 0.97 - 0.40, -2.4, np.log(gain))
    factor = np.exp(logfactor)
    factor[~seen] = 0.65
    off = 0
    for k in GROUPS[:-1]:
        nn = len(data[k])
        data[k + "_pigment"] = np.asarray(factor[off : off + nn], "f4")
        off += nn
    np.savez(folder / "bound.npz", **data)
    look = read(folder / "appearance-calibration.json")
    look["reflectance_palette"] = [0.12, 0.25, 0.45, 0.7, 1.1, 2.0, 3.8, 6.8, 10.5]
    save(folder / "appearance-calibration.json", look)
    save(
        folder / "pigment-fit.json",
        dict(
            paired_reflectance_gain=gain,
            views=family,
            observed_curves=int(seen.sum()),
            total_curves=n,
            pigment_percentiles=np.quantile(
                factor, [0, 0.1, 0.5, 0.9, 0.99, 1]
            ).tolist(),
            method="One cortex reflectance per shaft fitted from local photographic contrast and fixed-camera Cycles response. Broad illumination is removed.",
        ),
    )
    from .synthesis import sha

    cert = read(folder / "synthesis.json")
    cert["sources"]["appearance-calibration.json"] = sha(
        folder / "appearance-calibration.json"
    )
    cert["bound_sha256"] = sha(folder / "bound.npz")
    cert["sources"]["pigment-fit.json"] = sha(folder / "pigment-fit.json")
    save(folder / "synthesis.json", cert)


def gray_alpha(path):
    return np.asarray(Image.open(path).getchannel("A"), dtype="f4") / 255


def match_control(source, candidate):
    """Keep optics fixed for a geometric section trial on the same follicles."""
    from .synthesis import sha

    source, candidate = Path(source), Path(candidate)
    if source.resolve() == candidate.resolve():
        raise ValueError("A geometric trial requires a distinct control")
    with (
        np.load(source / "bound.npz") as old,
        np.load(source / "native-admission.npz") as old_ids,
        np.load(candidate / "bound.npz") as current,
        np.load(candidate / "native-admission.npz") as ids,
    ):
        data = dict(current)
        matched = {}
        for k in GROUPS[:-1]:
            _, a, b = np.intersect1d(
                old_ids[k], ids[k], assume_unique=True, return_indices=True
            )
            if not np.array_equal(
                old[k + "_host"][a], data[k + "_host"][b]
            ) or not np.array_equal(old[k + "_bind"][a], data[k + "_bind"][b]):
                raise ValueError(
                    "Follicle locations changed across the optical control"
                )
            data[k + "_pigment"][b] = old[k + "_pigment"][a]
            matched[k] = len(a)
    np.savez(candidate / "bound.npz", **data)
    receipt = candidate / "matched-optics.json"
    save(receipt, dict(control_bound_sha256=sha(source / "bound.npz"), matched=matched))
    cert = read(candidate / "synthesis.json")
    cert["bound_sha256"] = sha(candidate / "bound.npz")
    cert["sources"][receipt.name] = sha(receipt)
    save(candidate / "synthesis.json", cert)

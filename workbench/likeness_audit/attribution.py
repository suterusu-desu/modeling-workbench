"""Counterfactual image substitutions locate likeness errors; never qualify a render."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from .audit import FRONTAL, VIEWS, read, save
from .features import Measurements, rgb
from ..metahuman.photo_material import remap_control


def compare(case, audit):
    case = read(case)
    audit = Path(audit)
    model = Measurements()
    refs = Path(case["pack"]) / "normalized"
    pics = Path(case["images"])
    original = rgb(case["original"])
    marks = np.load(audit / "landmarks.npz")
    origin = model.identity(original, marks["original_native"])
    report = {}
    try:
        for view in FRONTAL:
            im = rgb(pics / (VIEWS[view] + ".png"))
            photo = rgb(refs / (view + ".png"))
            src = marks[view + "_photo"]
            dest = marks[view + "_render"]
            h, w = im.shape[:2]
            mapping = remap_control((h, w), dest[:468], src[:468])
            donor = cv2.remap(photo, *mapping, cv2.INTER_LINEAR)
            hull = np.zeros((h, w), "u1")
            cv2.fillConvexPoly(
                hull, cv2.convexHull(dest[:468].round().astype("i4")), 255
            )
            key = "face" if view == "front" else view
            mask = np.array(
                Image.open(
                    Path(case["baseline_hair"]) / "refs" / (key + "_mask.png")
                ).convert("L")
            )
            hair = cv2.remap(mask, *mapping, cv2.INTER_LINEAR)
            yy = np.arange(h)[:, None]
            lower = (hull * (yy > dest[2, 1])).astype("u1")
            upper = (hull * (yy <= dest[2, 1])).astype("u1")
            results = {}
            for name, g, src_im in (
                ("render", hull * 0, im),
                ("hair", hair, donor),
                ("lower_face", lower, donor),
                ("upper_face", upper, donor),
                ("exposed_face", hull, donor),
                ("whole_registered_ref", hull * 0 + 255, donor),
            ):
                weight = cv2.GaussianBlur(g, (0, 0), 2)[..., None] / 255
                mixed = np.rint(weight * src_im + (1 - weight) * im).astype("u1")
                results[name] = float(origin @ model.identity(mixed, dest))
            report[view] = results
        save(audit / "attribution.json", report)
    finally:
        model.close()
    return report

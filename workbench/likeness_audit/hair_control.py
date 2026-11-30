"""Attribute full-portrait identity error with reciprocal photographic hair replacements."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from .audit import FRONTAL, VIEWS, read, save
from .features import Measurements, rgb
from .metrics import REGIONS


def measure(case, images, folder):
    case = read(case)
    images = Path(images)
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    ref = Path(case["pack"]) / "normalized"
    graphs = Measurements()
    try:

        def score(im):
            landmarks = graphs.landmarks(im)
            if landmarks is None:
                raise ValueError("Missing face landmarks for layer control")
            return graphs.identity(im, landmarks)

        origin = score(rgb(case["original"]))
        res = {}
        for view in FRONTAL:
            name = VIEWS[view]
            source = rgb(ref / (view + ".png"))
            actual = rgb(images / (name + ".png"))
            key = "face" if view == "front" else view
            m = (
                np.array(
                    Image.open(
                        Path(case["baseline_hair"]) / "refs" / (key + "_mask.png")
                    ).convert("L"),
                    "f4",
                )
                / 255
            )
            alpha = (
                np.array(
                    Image.open(images / (name + "-alpha.png")).getchannel("A"), "f4"
                )
                / 255
            )
            weight = cv2.GaussianBlur(np.maximum(m, alpha), (0, 0), 1.2)[:, :, None]

            def mix(a, b, mask=weight):
                return np.rint(a * mask + b * (1 - mask)).clip(0, 255).astype("u1")

            ideal = mix(source, actual)
            reciprocal = mix(actual, source)
            Image.fromarray(ideal).save(folder / (view + "-source-hair-control.png"))
            res[view] = dict(
                source=float(score(source) @ origin),
                render=float(score(actual) @ origin),
                photographic_hair_on_render=float(score(ideal) @ origin),
                rendered_hair_on_photo=float(score(reciprocal) @ origin),
            )
            marks = graphs.landmarks(source)
            areas = {}
            for label, indices in REGIONS.items():
                hull = cv2.convexHull(np.rint(marks[indices]).astype("i4"))
                inside = np.zeros(m.shape, "u1")
                cv2.fillConvexPoly(inside, hull, 1)
                patch = cv2.GaussianBlur(inside.astype("f4"), (0, 0), 3)[:, :, None] * (
                    1 - weight
                )
                areas[label] = float(score(mix(source, actual, patch)) @ origin)
            res[view]["photographic_region_on_render"] = areas
        save(
            folder / "identity-layer-control.json",
            dict(
                views=res,
                method="Reciprocal diagnostic composites over the union of source and rendered hair mattes. Regional controls insert the photographed exposed feature in the same camera pixels, retaining the rest of the rendered head.",
            ),
        )
    finally:
        graphs.close()
    return res

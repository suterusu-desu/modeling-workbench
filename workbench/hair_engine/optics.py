"""Assign constant physical optical classes from photographed lock and filament contrast."""

from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from .registration import photo_mask
from .surface import project


def lock_classes(cfg, cams, sections):
    values = {}
    for index, patch in cfg["patches"].items():
        photo, mask = photo_mask(Path(cfg["haired"]) / (patch["view"] + ".png"))
        luma = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        scores = {}
        for i in range(len(patch["paths"])):
            prefix = f"{index}{i}_"
            crest = sections[prefix + "c"]
            span = sections[prefix + "e1"] * sections[prefix + "a"][:, None]
            for lane, u in enumerate((-0.61, -0.06, 0.57)):
                corridor = np.zeros_like(luma)
                xy = project(cams[patch["view"]], crest + u * span)
                cv2.polylines(corridor, [np.rint(xy).astype("i4")], False, 1, 2)
                samples = luma[(corridor > 0) & mask]
                # Local glints vary across the crest, including adjacent
                # sub-locks. Sample the outer body without introducing a decal.
                score = (
                    float(
                        np.percentile(samples, 88) - 0.35 * np.percentile(samples, 25)
                    )
                    if len(samples)
                    else 0.0
                )
                scores[(0 if index == "A" else 1000) + 10 * i + lane] = score
        edges = np.quantile(list(scores.values()), [0.44, 0.78])
        values.update(
            {k: 1 + int(np.searchsorted(edges, v)) for k, v in scores.items()}
        )
    return values


def glint_field(photo):
    luma = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype("f4")
    return luma - cv2.GaussianBlur(luma, (0, 0), 2.1)


def filament_classes(paths, cam, glints, families, nominal):
    """Nest fine, bright packets inside a dark lock instead of brightening a whole lane."""
    xy = project(cam, paths[:, 12:-4:3])
    contrast = map_coordinates(
        glints, [xy[:, :, 1], xy[:, :, 0]], order=1, mode="nearest"
    )
    score = np.percentile(contrast, 80, axis=1)
    material = np.empty(len(paths), "i4")
    for family in np.unique(families):
        ids = np.flatnonzero(families == family)
        rank = ids[np.argsort(score[ids], kind="stable")]
        dark, bright = {1: (0.70, 0.08), 2: (0.22, 0.19), 3: (0.12, 0.54)}[
            nominal[int(family)]
        ]
        material[rank] = 2
        material[rank[: int(dark * len(rank))]] = 1
        material[rank[round((1 - bright) * len(rank)) :]] = 3
    return material

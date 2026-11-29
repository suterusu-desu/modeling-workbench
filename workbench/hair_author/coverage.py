"""Fit smooth transverse section extents to training silhouettes and the scanned volume."""

import copy

import numpy as np
from PIL import Image

from .envelopes import loft
from .geometry import FIT_VIEWS
from .projection import Mesh, project, read_json


class Occupancy:
    """Count the union of overlapping profiles without crediting an occluded addition."""

    def __init__(self, folder, name, cam, hair, head):
        # Use one measured target grid per view. Full-body references already have
        # small head crops; only the large face portrait needs subsampling here.
        low, high = np.percentile(project(cam, hair.xyz), [0, 100], axis=0)
        scale = min(1.0, 360 / max(high - low))
        self.cam = {
            **cam,
            "projection": (np.asarray(cam["projection"]) * scale).tolist(),
        }
        shape = np.maximum(np.rint(np.asarray(cam["size"]) * scale).astype(int), 1)
        self.lo = np.maximum(np.floor(low * scale).astype(int) - 12, 0)
        self.hi = np.minimum(np.ceil(high * scale).astype(int) + 13, shape)
        box = (*self.lo, *self.hi)
        with Image.open(folder / "refs" / (name + "_mask.png")) as image:
            photo = (
                np.asarray(
                    image.convert("L")
                    .resize(tuple(shape), Image.Resampling.BOX)
                    .crop(box)
                )
                >= 128
            )
        ids, z = hair.raster(self.cam, box)
        _, self.head_z = head.raster(self.cam, box)
        scan = (ids >= 0) & (z >= self.head_z)
        # Pixel vote of +1 means both references need coverage there, -1
        # means neither does. Weight views equally irrespective of portrait size.
        self.vote = (
            0.55 * (2 * photo.astype(float) - 1) + 0.45 * (2 * scan.astype(float) - 1)
        ) / max(1, (photo | scan).sum())
        self.count = np.zeros(photo.shape, dtype=np.int16)

    def footprint(self, mesh):
        uv = project(self.cam, mesh.xyz)
        lo = np.maximum(np.floor(uv.min(0)).astype(int) - 1, self.lo)
        hi = np.minimum(np.ceil(uv.max(0)).astype(int) + 2, self.hi)
        if (hi <= lo).any():
            return np.array([], dtype=np.int64)
        ids, z = mesh.raster(self.cam, (*lo, *hi))
        x, y = lo - self.lo
        h, w = ids.shape
        a, b = np.where((ids >= 0) & (z >= self.head_z[y : y + h, x : x + w]))
        return (a + y) * self.count.shape[1] + b + x

    def score(self, ids):
        visible = ids[self.count.ravel()[ids] == 0]
        return float(self.vote.ravel()[visible].sum())


def section_options(lock):
    """Bounded smooth corrections; preserve measured widths, root and tapered tip."""
    width, depth = (np.asarray(lock[key]) for key in ("width_mm", "thickness_mm"))
    u = np.linspace(0, 1, len(width))
    arch = np.sin(np.pi * u)
    yield lock, 0.0
    for envelope in (arch, arch * (1 - u), arch * u):
        for delta in (-0.30, 0.35, 0.70):
            candidate = dict(lock)
            w = 1 + delta * envelope
            d = 1 + delta * envelope * 0.48
            candidate["width_mm"] = (width * w).tolist()
            candidate["thickness_mm"] = (depth * d).tolist()
            yield candidate, float(np.mean((w - 1) ** 2 + (d - 1) ** 2))


def cover(folder, doc, geometry):
    """Coordinate descent over actual visible union; no validation cameras or masks."""
    doc = copy.deepcopy(doc)
    locks = doc["locks"]
    head = Mesh(geometry["xyz"], geometry["triangles"])
    hair = Mesh(geometry["hair_xyz"], geometry["hair_tri"])
    cameras = read_json(folder / "cameras.json")
    views = [Occupancy(folder, n, cameras[n], hair, head) for n in FIT_VIEWS]
    origin = doc["profile_frame"]["origin_m"]

    def footprints(lock):
        tube, _ = loft([lock], origin)
        return [v.footprint(tube) for v in views]

    occupied = [footprints(lock) for lock in locks]
    for footprints_by_view in occupied:
        for v, ids in zip(views, footprints_by_view, strict=True):
            v.count.ravel()[ids] += 1
    before = [float(v.vote[v.count > 0].sum()) for v in views]
    changes = []
    # Largest visible envelopes first, with source-id tie breaking.
    order = sorted(
        range(len(locks)),
        key=lambda j: (-sum(map(len, occupied[j])), locks[j]["lock_id"]),
    )
    for j in order:
        lock = locks[j]
        if lock["role"] == "hero_wisp":
            continue
        initial = occupied[j]
        for v, ids in zip(views, initial, strict=True):
            v.count.ravel()[ids] -= 1
        best_ids = initial
        best_score = sum(v.score(ids) for v, ids in zip(views, initial, strict=True))
        original_score = best_score
        winner = lock
        for cand, variation in section_options(lock):
            if cand is lock:
                continue
            projected = footprints(cand)
            score = sum(v.score(ids) for v, ids in zip(views, projected, strict=True))
            penalty = (
                variation
                * sum(
                    np.abs(v.vote.ravel()[ids]).sum()
                    for v, ids in zip(views, projected, strict=True)
                )
                * 0.12
            )
            if score - penalty > best_score + 1e-9:
                best_ids, best_score, winner = projected, score - penalty, cand
        if winner is not lock:
            for key in ("width_mm", "thickness_mm"):
                winner.setdefault("measured_" + key, lock[key])
            locks[j] = winner
            changes.append(
                {
                    "lock_id": lock["lock_id"],
                    "training_gain": best_score - original_score,
                }
            )
        for v, ids in zip(views, best_ids, strict=True):
            v.count.ravel()[ids] += 1
    return doc, {
        "views": list(FIT_VIEWS),
        "target": "registered scan and training photo silhouette union",
        "before": before,
        "after": [float(v.vote[v.count > 0].sum()) for v in views],
        "sections": changes,
    }

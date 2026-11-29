"""Orthographic, occlusion-aware measurements in the original photo pixel grid."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ..skin_transfer import EmbreeScene, TriangleMesh, cast
from ..strand_binding import unit


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def project(camera, points):
    matrix = np.asarray(camera["projection"])
    return np.asarray(points) @ matrix[:, :3].T + matrix[:, 3]


class Mesh:
    def __init__(self, xyz, triangles):
        self.xyz = np.asarray(xyz, dtype="f4")
        self.tri = np.asarray(triangles, dtype="i4")
        self.scene = EmbreeScene()
        self.handle = TriangleMesh(self.scene, self.xyz, self.tri)

    def raster(self, camera, box):
        x0, y0, x1, y1 = box
        py, px = np.mgrid[y0:y1, x0:x1]
        matrix = np.asarray(camera["projection"])
        toward = unit(np.asarray(camera["toward_camera"]))
        xy = np.column_stack((px.ravel(), py.ravel()))
        plane = (xy - matrix[:, 3]) @ np.linalg.pinv(matrix[:, :3]).T
        far = np.max(self.xyz @ toward) + 0.3
        origins = plane + (far - plane @ toward)[:, None] * toward
        directions = np.broadcast_to(-toward, origins.shape)
        ids, _, dist = cast(self.scene, origins, directions)
        return ids.reshape(px.shape), np.where(ids >= 0, far - dist, -np.inf).reshape(
            px.shape
        )


def crop_box(camera, points, margin=0.16):
    uv = project(camera, points)
    lo, hi = uv.min(0), uv.max(0)
    padding = np.maximum((hi - lo) * margin, 4)
    return (
        *np.maximum(np.floor(lo - padding).astype(int), 0),
        *np.minimum(np.ceil(hi + padding + 1).astype(int), camera["size"]),
    )


class PhotoField:
    """Segment samples, scored only on the visible side of the registered volume."""

    def __init__(self, camera, mask, orientation, confidence, hair, head):
        self.camera = camera
        self.box = crop_box(camera, hair.xyz)
        x0, y0, x1, y1 = self.box
        self.mask = np.asarray(mask, dtype=bool)[y0:y1, x0:x1]
        theta = orientation[y0:y1, x0:x1]
        self.conf = np.nan_to_num(confidence[y0:y1, x0:x1]).clip(0, 1)
        self.cos = np.nan_to_num(np.cos(2 * theta))
        self.sin = np.nan_to_num(np.sin(2 * theta))
        self.outside = distance_transform_edt(~self.mask)
        self.hair_ids, self.hair_depth = hair.raster(camera, self.box)
        self.head_ids, self.head_depth = head.raster(camera, self.box)
        self.visible_depth = np.maximum(self.hair_depth, self.head_depth)
        self.photo_scale = np.mean(
            np.linalg.norm(np.asarray(camera["projection"])[:, :3], axis=1)
        )
        self.toward = unit(np.asarray(camera["toward_camera"]))

    def sample(self, points):
        # Three sub-segment samples capture silhouette excursions between stations.
        starts = points[..., :-1, :]
        steps = np.diff(points, axis=-2)
        fraction = np.array([0.17, 0.5, 0.83])[:, None]
        mids = starts[..., None, :] + steps[..., None, :] * fraction
        xy = project(self.camera, mids) - self.box[:2]
        delta = steps @ np.asarray(self.camera["projection"])[:, :3].T
        angle = np.arctan2(delta[..., 1], delta[..., 0])[..., None]
        shape = xy.shape[:-1]

        def lookup(arr):
            return map_coordinates(
                arr, xy.reshape(-1, 2).T[::-1], order=1, mode="nearest", prefilter=False
            ).reshape(shape)

        h, w = self.mask.shape
        xi = np.clip(np.rint(xy[..., 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(xy[..., 1]).astype(int), 0, h - 1)
        # Centerlines run inside a lock, so allow the measured relief of the overlying hair.
        depth = mids @ self.toward
        visible = (depth >= self.hair_depth[yi, xi] - 0.012) & (
            depth >= self.head_depth[yi, xi] - 0.001
        )
        weight = (
            visible
            * lookup(self.conf)
            * self.mask[yi, xi]
            * (np.linalg.norm(delta, axis=-1)[..., None] >= 0.35)
        )
        c, s = lookup(self.cos), lookup(self.sin)
        dot = (c * np.cos(2 * angle) + s * np.sin(2 * angle)) / np.maximum(
            np.hypot(c, s), 1e-6
        )
        angle_error = 0.5 * np.arccos(dot.clip(-1, 1))
        overflow = np.hypot(
            xy[..., 0] - xy[..., 0].clip(0, w - 1),
            xy[..., 1] - xy[..., 1].clip(0, h - 1),
        )
        return (
            angle_error,
            weight,
            (lookup(self.outside) + overflow) / self.photo_scale,
            visible,
        )


def load_field(folder, name, camera, hair, head):
    from PIL import Image

    base = Path(folder) / "refs"
    mask = np.asarray(Image.open(base / (name + "_mask.png")).convert("L")) >= 128
    theta = np.load(base / (name + "_orientation.npy"))
    confidence = np.load(base / (name + "_confidence.npy"))
    if (
        mask.shape != theta.shape
        or mask.shape != confidence.shape
        or list(mask.shape[::-1]) != list(camera["size"])
    ):
        raise ValueError(f"{name}: field and camera pixel grids differ")
    return PhotoField(camera, mask, theta, confidence, hair, head)

"""Repair photographed pigment defects inside traced, visible native skin texels."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..hair_author.projection import Mesh
from ..skin_transfer import cast
from ..tripo_workflow import packs


def repair(root):
    root = Path(root)
    request = packs.read(root / "pigment-traces.json")
    cfg = packs.read(root / "case.json")
    cam = packs.read(root / "studio-cameras.json")[request["view"]]
    with np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as surface:
        mesh = Mesh(surface["xyz"], surface["triangles"])
        uv = surface["uv"]
    base = Path(cfg["previous"]) / "lookdev" / "skin-albedo.png"
    im = np.asarray(Image.open(base).convert("RGB"))
    h, w = im.shape[:2]
    size = 4
    mask = np.zeros(tuple(np.array(cam["size"])[::-1] * size), "u1")
    for line in request["strokes"]:
        cv2.polylines(
            mask,
            [np.rint(np.array(line) * size).astype("i4")],
            False,
            255,
            round(request["width_px"] * size),
            cv2.LINE_8,
        )
    xy = np.argwhere(mask > 0)[:, ::-1] / size
    proj = np.array(cam["projection"])
    toward = np.array(cam["toward_camera"])
    plane = (xy - proj[:, 3]) @ np.linalg.pinv(proj[:, :3]).T
    origin = plane + (0.7 - plane @ toward)[:, None] * toward
    ids, b, _ = cast(mesh.scene, origin, np.broadcast_to(-toward, origin.shape))
    if (ids < 0).any():
        raise ValueError("Pigment repair crosses the skin silhouette")
    xy = np.einsum("ij,ijk->ik", b, uv[ids])
    x, y = (
        np.rint(xy[:, 0] * (w - 1)).astype(int),
        np.rint((1 - xy[:, 1]) * (h - 1)).astype(int),
    )
    mask = np.zeros((h, w), "u1")
    mask[y, x] = 255
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    x, y, ww, hh = cv2.boundingRect(mask)
    pad = 36
    ys = slice(max(0, y - pad), min(h, y + hh + pad))
    xs = slice(max(0, x - pad), min(w, x + ww + pad))
    region = im[ys, xs]
    local = mask[ys, xs]
    restored = cv2.inpaint(region, local, 5, cv2.INPAINT_TELEA).astype(float)
    donor = region.astype("f4") - cv2.GaussianBlur(region.astype("f4"), (0, 0), 2.2)
    restored += np.roll(donor, (-17, 13), axis=(0, 1))
    weight = np.minimum(cv2.distanceTransform(local, cv2.DIST_L2, 5) / 3, 1)[:, :, None]
    out = im.copy()
    out[ys, xs] = np.clip(
        np.rint(region * (1 - weight) + restored * weight), 0, 255
    ).astype("u1")
    dest = root / "lookdev/skin-albedo.png"
    repaired = Image.fromarray(out)
    with Image.open(base) as original:
        if "A" in original.getbands():
            repaired.putalpha(original.getchannel("A"))
    repaired.save(dest)
    Image.fromarray(mask).save(root / "lookdev/bridge-repair-mask.png")
    packs.write(
        root / "lookdev/bridge-repair.json",
        {
            "source_sha256": packs.sha(base),
            "output_sha256": packs.sha(dest),
            "changed_texels": int(np.count_nonzero(np.any(im != out, axis=2))),
            "outside_mask_changed": int(
                np.count_nonzero(np.any(im[mask == 0] != out[mask == 0], axis=1))
            ),
            "mechanism": "Paired pigment marks visible in the emission pass; local inpainting with adjacent measured pore grain",
        },
    )

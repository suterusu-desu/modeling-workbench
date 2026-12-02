"""Inspect anatomical guides, fixed-camera native beauty, hair coverage and colour error."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint
from .registration import photo_mask
from .review import strip
from .surface import project
from .volume import head_mesh, sources


def guide_plates(root, *, archive=None, out=None):
    """Project continuously authored 3D curves; hide samples behind the real LOD0 head."""
    cfg, cameras = sources(root)
    head, _ = head_mesh(cfg)
    archive = archive or root / "layer-guides.npz"
    with np.load(archive) as data:
        curves, layers = data["meso"], data["layer"]
    out = out or root / "guide-plates"
    out.mkdir(exist_ok=True, parents=True)
    by_view = {}
    votes = np.zeros(curves.shape[:2], "u1")
    colors = ((144, 140, 91), (118, 199, 100), (85, 165, 255), (220, 175, 215))
    for view, cam in cameras.items():
        photo, mask = photo_mask(Path(cfg["haired"]) / (view + ".png"))
        w, h = cam["size"]
        y, x = np.mgrid[:h, :w]
        faces, _, feet = head.image_points(cam, np.column_stack((x.ravel(), y.ravel())))
        axis = np.asarray(cam["toward_camera"])
        z = np.where(faces >= 0, feet @ axis, -np.inf).reshape(h, w)
        im = np.full((h, w, 3), 32, "u1")
        im[faces.reshape(h, w) >= 0] = (70, 66, 64)
        xy = project(cam, curves).round().astype(int)
        depth = curves @ axis
        inside = (
            (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
        )
        valid = inside & (
            depth >= z[xy[..., 1].clip(0, h - 1), xy[..., 0].clip(0, w - 1)] - 0.0001
        )
        # Ignore negative evidence from the far side when the native head intervenes.
        span = cv2.distanceTransform(
            (~mask).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        residual = span[xy[..., 1].clip(0, h - 1), xy[..., 0].clip(0, w - 1)]
        far = (valid & (residual / cam["pixel_scale_per_m"] > 0.012)) | ~inside
        votes += far
        by_view[view] = {
            "visible_knots": int(valid.sum()),
            "outside_by_12mm_or_more": int(far.sum()),
            "outside_px_p95": float(np.percentile(residual[valid], 95)),
        }
        for j in np.argsort(depth.mean(1)):
            # Every run of visible knots is a separate polyline.
            edges = np.flatnonzero(np.diff(np.r_[False, valid[j], False]))
            paths = [
                xy[j, a:b].astype("i4") for a, b in edges.reshape(-1, 2) if b - a > 1
            ]
            cv2.polylines(im, paths, False, colors[layers[j]], 1, cv2.LINE_AA)
        contours, _ = cv2.findContours(
            mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(im, contours, -1, (215, 215, 215), 1, cv2.LINE_AA)
        strip(
            out / (view + ".png"),
            [("Target", photo), ("3D guides and target silhouette", im)],
        )

    json_file(
        out / "silhouette-support.json",
        {
            "guide_sha256": fingerprint(archive),
            "per_view": by_view,
            "knots_in_disagreement_with_at_least_two_views": int((votes >= 2).sum()),
            "total_knots": votes.size,
            "margin_mm": 12,
        },
    )


def crown(mask):
    """Median top ordinate across columns in the middle third of visible lock mass."""
    if not np.any(mask):
        return None
    occupied = np.where(mask.any(0))[0]
    center = occupied[len(occupied) // 3 : 2 * len(occupied) // 3]
    return float(np.median(np.argmax(mask[:, center], axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["guides"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    guide_plates(args.root)


if __name__ == "__main__":
    main()

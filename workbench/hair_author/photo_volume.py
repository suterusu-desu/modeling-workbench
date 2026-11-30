"""Six-view support volume in metric space, allowing hair hidden behind the visible head."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .projection import Mesh
from ..likeness_audit.audit import VIEWS, read, save


def build(case, out, step=0.0015):
    import torch

    case = read(case) if not isinstance(case, dict) else case
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the six-view support volume")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(case["baseline_hair"])
    cameras = read(case.get("cameras", base / "portrait-cameras.json"))
    neutral = np.load(case["neutral"])["head"]
    with np.load(base / "geometry.npz") as old:
        native = Mesh(neutral, old["triangles"])
        shell = old["hair_xyz"]
    # The scanned shell supplies depth and a loose working extent. Every side
    # of that box is expanded before testing the actual six photographic masks.
    lo = shell.min(0) - [0.043, 0.052, 0.068]
    hi = shell.max(0) + [0.055, 0.052, 0.034]
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    coords = [
        torch.arange(int(s), device="cuda") * step + float(a) for s, a in zip(shape, lo)
    ]
    device = lambda q: torch.as_tensor(q, device="cuda", dtype=torch.float32)
    fields = []
    info = {}
    for name in VIEWS:
        key = "face" if name == "front" else name
        cam = cameras[key]
        mask = (
            np.array(Image.open(base / "refs" / (key + "_mask.png")).convert("L")) > 127
        )
        h, w = mask.shape
        scale = cam["pixel_scale_per_m"]
        sdf = cv2.distanceTransform(
            mask.astype("u1"), cv2.DIST_L2, 5
        ) - cv2.distanceTransform((~mask).astype("u1"), cv2.DIST_L2, 5)
        dep = native.raster(cam, (0, 0, w, h))[1].astype("f4")
        fields.append(
            (
                device(cam["projection"]),
                device(cam["toward_camera"]),
                device(sdf),
                device(dep),
                scale,
            )
        )
        info[name] = (mask, cam)
    slabs = []
    votes = []
    for xpart in coords[0].split(12):
        x, y, z = torch.meshgrid(xpart, coords[1], coords[2], indexing="ij")
        xyz = torch.stack((x, y, z), dim=-1).reshape(-1, 3)
        count = torch.zeros(len(xyz), dtype=torch.uint8, device="cuda")
        signed = torch.full((len(xyz),), 1000.0, device="cuda")
        for mat, axis, sdf, dep, scale in fields:
            uv = xyz @ mat[:, :3].T + mat[:, 3]
            px, py = uv.round().long().T
            inside = (px >= 0) & (py >= 0) & (px < sdf.shape[1]) & (py < sdf.shape[0])
            px = px.clamp(0, sdf.shape[1] - 1)
            py = py.clamp(0, sdf.shape[0] - 1)
            far = xyz @ axis
            margin = dep[py, px] - far
            admissible = torch.maximum(sdf[py, px] / scale, margin)
            admissible = torch.where(inside, admissible, -1)
            signed = torch.minimum(signed, admissible)
            count += (sdf[py, px] >= 0) & (far >= dep[py, px] - 0.0008) & inside
        slabs.append(signed.reshape(x.shape).cpu().numpy())
        votes.append(count.reshape(x.shape).cpu().numpy())
    field = np.concatenate(slabs)
    visible = np.concatenate(votes)
    ijk = np.array(np.nonzero((field >= -step * 0.88) & (visible >= 1))).T
    points = (lo + ijk * step).astype("f4")
    report = {}
    maps = {}
    for (view, (target, cam)), (_, axis, _, dep, scale) in zip(info.items(), fields):
        direction = axis.cpu().numpy()
        z = dep.cpu().numpy()
        p = np.array(cam["projection"])
        xy = (points @ p[:, :3].T + p[:, 3]).round().astype(int)
        px, py = xy.T
        valid = (px >= 0) & (py >= 0) & (px < target.shape[1]) & (py < target.shape[0])
        sel = np.flatnonzero(valid)
        dot = points @ direction
        sel = sel[dot[sel] >= z[py[sel], px[sel]] - 0.0009]
        depth = np.full(target.shape, -np.inf, "f4")
        np.maximum.at(depth, (py[sel], px[sel]), dot[sel])
        pix = int(np.ceil(step * 0.88 * scale)) + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * pix + 1, 2 * pix + 1)
        )
        depth = cv2.dilate(depth, kernel)
        hit = np.isfinite(depth) & (depth > -1)
        maps[view] = np.where(hit, depth, np.nan).astype("f4")
        report[view] = dict(
            target_pixels=int(target.sum()),
            relaxed_exact_support_fraction=float((target & hit).sum() / target.sum()),
            pixel_tolerance=pix,
        )
        overlay = np.full((*target.shape, 3), 204, "u1")
        overlay[target] = [194, 63, 42]
        overlay[target & hit] = [42, 92, 91]
        Image.fromarray(overlay).save(out / (view + "-support.png"))
    np.savez_compressed(
        out / "photo-volume.npz",
        origin=lo,
        step=step,
        signed=field.astype("f2"),
        visible=visible,
        **maps,
    )
    save(
        out / "photo-volume.json",
        dict(
            device=torch.cuda.get_device_name(),
            shape=shape.tolist(),
            voxel_m=step,
            views=report,
            interpretation="Coverage of relaxed six-view support with zero intentional overshoot. Positive projected spill is permitted by IoU and is not bounded by this diagnostic.",
        ),
    )
    return report

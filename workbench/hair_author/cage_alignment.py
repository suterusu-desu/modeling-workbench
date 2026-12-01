"""Check whether a common similarity can improve the carved shell in fixed cameras."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ..tripo_workflow import packs
from .projection import Mesh


def probe(root, floor):
    root, floor = Path(root), Path(floor)
    folder = root / "cage/carved"
    cams = packs.read(folder / "cameras.json")
    names = ["front", "left", "right", "front-left", "back"]
    scale = 0.16
    refs = [
        np.asarray(Image.open(folder / "refs" / (n + "_mask.png")).resize((201, 201)))
        > 127
        for n in names
    ]
    with np.load(folder / "geometry.npz") as f:
        v = f["hair_xyz"]
        t = f["hair_tri"]
    mesh = Mesh(v, t)
    with np.load(floor / "lookdev/surface.npz") as f:
        head = Mesh(f["xyz"], f["triangles"])
    camera = []
    depths = []
    for n in names:
        cam = dict(cams[n])
        cam["projection"] = (np.array(cam["projection"]) * scale).tolist()
        camera.append(cam)
        depths.append(head.raster(cam, (0, 0, 201, 201))[1])
    center = np.median(v, 0)
    cache = {}

    def iou(params):
        key = tuple(np.round(params, 5))
        if key in cache:
            return cache[key]
        rot = Rotation.from_rotvec(np.radians(params[4:])).as_matrix()
        s = 1 + params[3] / 100
        shift = params[:3] / 1000 + center - s * rot @ center
        scores = []
        for cam, target, depth in zip(camera, refs, depths, strict=True):
            mat = np.array(cam["projection"])
            direction = np.array(cam["toward_camera"])
            virtual = dict(
                cam,
                projection=np.c_[s * mat[:, :3] @ rot, mat[:, 3] + mat[:, :3] @ shift],
                toward_camera=direction @ rot,
            )
            ids, z = mesh.raster(virtual, (0, 0, 201, 201))
            seen = (ids >= 0) & (s * z + direction @ shift >= depth - 0.0002)
            scores.append(float(np.sum(target & seen) / np.sum(target | seen)))
        cache[key] = np.array(scores)
        return cache[key]

    control = np.array(
        [packs.read(root / "measurements.json")[n]["v1"]["iou"] for n in names]
    )
    baseline = iou(np.zeros(7))

    def loss(q):
        scores = iou(q)
        return -np.mean(scores) - 0.5 * np.min(scores - control)

    result = minimize(
        loss,
        np.zeros(7),
        method="Powell",
        bounds=[(-6, 6)] * 3 + [(-9, 4)] + [(-5, 5)] * 3,
        options={"maxiter": 3, "maxfev": 280, "xtol": 0.22, "ftol": 0.0008},
    )
    best = iou(result.x)
    packs.write(
        root / "rigid-sensitivity.json",
        {
            "views": names,
            "baseline": baseline.tolist(),
            "trial": best.tolist(),
            "translation_mm": result.x[:3].tolist(),
            "scale_change_percent": float(result.x[3]),
            "rotation_degrees": result.x[4:].tolist(),
            "samples": len(cache),
            "grid": 201,
            "comparison": "Local pose and uniform scale search, in unchanged cameras",
        },
    )

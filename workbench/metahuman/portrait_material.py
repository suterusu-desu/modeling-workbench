"""Broad diffuse corrections from matched rendered skin and original photographs."""

import json

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..concept_lock import axes, samples
from ..skin_transfer import EmbreeScene, TriangleMesh, cast
from ..workspace import local


def calibrate(project, appearance, recipe):
    limits = recipe["gain_limits"]
    if not (0 < limits[0] <= 1 <= limits[1]) or recipe["radius_px"] <= 0:
        raise ValueError(
            "Set positive gain bounds around unity and a positive metering radius"
        )
    base = local(project, recipe["base"])
    if base.resolve() == (appearance / "albedo.png").resolve():
        raise ValueError("Preserve the uncalibrated atlas for repeatable metering")
    with np.load(appearance / "surface.npz") as archive:
        xyz, normals, triangles, uv = (
            archive[k] for k in ("xyz", "normals", "triangles", "uv")
        )
    sums = np.zeros_like(xyz)
    weights = np.zeros(len(xyz))
    stats = {}
    for name, view in recipe["views"].items():

        def pixels(key):
            return np.array(
                Image.open(local(project, view[key])).convert("RGB"), dtype="f4"
            )

        target, rendered = pixels("original"), pixels("rendered")
        if rendered.shape != target.shape:
            raise ValueError("Skin metering requires matched camera crops")
        h, w = target.shape[:2]
        mask = np.zeros((h, w), "u1")
        for region in view["skin"]:
            cv2.fillPoly(mask, [np.asarray(region, "i4")], 1)
        # Low-pass normalized log residuals keep individual pores, whiskers, moving
        # wrinkles and UV detail out of this lighting estimate.
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), recipe["radius_px"])
        mass = blur(mask.astype("f4"))
        residual = np.log((target + 6) / (rendered + 6)).clip(-0.65, 0.65)
        residual = blur(residual * mask[:, :, None]) / np.maximum(
            mass[:, :, None], 1e-5
        )
        c = np.load(appearance / name / "camera.npy")
        frame = axes(c[-1])
        coord = (xyz - c[:3]) @ frame.T / c[3]
        q = coord[:, :2] + 0.5
        depth = np.load(appearance / name / "depth.npy")
        ix = np.clip((q * len(depth)).astype(int), 0, len(depth) - 1)
        visible = np.abs((3 - coord[:, 2]) * c[3] - depth[ix[:, 1], ix[:, 0]]) < 0.0018
        weight = np.maximum(0, normals @ frame[2]) ** 3 * samples(mass, q) * visible
        sums += weight[:, None] * samples(residual, q)
        weights += weight
        stats[name] = int(mask.sum())
    # Diffuse the numerator and support together over adjacent skin vertices.
    # Subpixel visibility gaps must not stamp triangle edges into the pigment.
    edges = np.vstack(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
    )
    a, b = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0).T
    count = np.maximum(np.bincount(a, minlength=len(xyz)), 1)
    for _ in range(4):
        total = np.zeros_like(sums)
        np.add.at(total, a, sums[b])
        sums = 0.5 * (sums + total / count[:, None])
        weights = 0.5 * (
            weights + np.bincount(a, weights[b], minlength=len(xyz)) / count
        )
    gain = np.exp(sums / np.maximum(weights[:, None], 0.20) * recipe["response"]).clip(
        *recipe["gain_limits"]
    )

    # Interpolate the continuous surface field across UV seams, with gutter padding.
    resolution = 1024
    y, x = np.mgrid[:resolution, :resolution]
    origin = np.c_[
        (x.ravel() + 0.5) / resolution,
        1 - (y.ravel() + 0.5) / resolution,
        np.ones(x.size),
    ]
    atlas = np.c_[uv.reshape(-1, 2), np.zeros(uv.size // 2)].astype("f4")
    scene = EmbreeScene()
    geometry = TriangleMesh(
        scene, atlas, np.arange(len(atlas), dtype="i4").reshape(-1, 3)
    )
    ids, bary, _ = cast(scene, origin, np.broadcast_to([0, 0, -1], origin.shape))
    del geometry  # Keep the Embree geometry alive through the cast.
    hit = ids >= 0
    field = np.ones((x.size, 3), "f4")
    field[hit] = np.einsum("ij,ijk->ik", bary[hit], gain[triangles[ids[hit]]])
    field = field.reshape(resolution, resolution, 3)
    dist, nearest = distance_transform_edt(~hit.reshape(x.shape), return_indices=True)
    pad = (dist > 0) & (dist <= 3)
    field[pad] = field[nearest[0][pad], nearest[1][pad]]
    color = np.array(Image.open(base).convert("RGBA"))
    for i in range(3):
        smooth = cv2.resize(
            field[:, :, i], color.shape[1::-1], interpolation=cv2.INTER_LINEAR
        )
        color[:, :, i] = np.clip(color[:, :, i] * smooth, 0, 255)
    Image.fromarray(color).save(appearance / "albedo.png")
    result = {
        "metered_pixels": stats,
        "gain_limits": recipe["gain_limits"],
        "source_atlas": str(base),
    }
    (appearance / "render-calibration.json").write_text(json.dumps(result, indent=2))
    return result

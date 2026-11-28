"""Recover a diffuse base frequency from the cage and retain clean-skin detail on LOD0."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def pigment(scan_path, clean_path, excluded_path, output, gain):
    """Normalized low-pass of measured cage pigment, excluding fused hairs and UV voids."""
    with Image.open(scan_path) as image:
        cage = np.asarray(image.convert("RGBA"))
    with Image.open(clean_path) as image:
        clean = np.array(image.convert("RGBA"))
    if clean.shape != cage.shape:
        raise ValueError("Cage and clean pigment must share a UV layout")
    h, w = clean.shape[:2]

    def small(a):
        return cv2.resize(a, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(
            "f4"
        )

    excluded = np.asarray(Image.open(excluded_path).convert("L"))
    valid = (cage[:, :, 3].astype("f4") / 255) * (1 - excluded.astype("f4") / 255)

    # Work at two spatial scales, with normalized convolution across UV boundaries.
    def field(rgb, mask, sigma):
        support = cv2.GaussianBlur(small(mask), (0, 0), sigma)
        weighted = np.stack([small(rgb[:, :, c] * mask) for c in range(3)], axis=-1)
        values = cv2.GaussianBlur(weighted, (0, 0), sigma)
        return values / np.maximum(support[:, :, None], 1e-5), support

    cage_low, support = field(cage[:, :, :3], valid, 6)
    clean_low, _ = field(clean[:, :, :3], clean[:, :, 3].astype("f4") / 255, 4)
    # Interpolate the same cage field through hair holes. Switching to the
    # darker concept capture in low-support texels produces a visible contour.
    hole = (support < 0.12).astype("u1")
    for c in range(3):
        cage_low[:, :, c] = cv2.inpaint(
            cage_low[:, :, c].copy(), hole, 4, cv2.INPAINT_NS
        )
    cage_low = cv2.GaussianBlur(cage_low, (0, 0), 1.8)
    # Replacement at diffuse frequencies removes shading in the concept capture.
    # Retain the signed high-frequency detail from the shaved texture.
    for channel in range(3):
        difference = cage_low[:, :, channel] * gain[channel] - clean_low[:, :, channel]
        delta = cv2.resize(difference, (w, h), interpolation=cv2.INTER_CUBIC)
        clean[:, :, channel] = np.clip(
            clean[:, :, channel].astype("f4") + delta, 0, 255
        )
    Image.fromarray(clean).save(output)


def roots(data, head):
    a, b, c = head[data["hosts"]].transpose(1, 0, 2)
    u, v = data["bary"].T
    return a + u[:, None] * (b - a) + v[:, None] * (c - a)


def groom(scan_path, photographed_path, head, output):
    """Fill gaps from measured cage follicles; retain the outer radius taper and attachment."""
    with np.load(scan_path) as f:
        scan = dict(f)
    with np.load(photographed_path) as f:
        photo = dict(f)
    # Both sets use the same LOD0 triangle indices. Keep photographed beard shafts.
    photo = {k: v[photo["kind"] == 1] for k, v in photo.items()}
    xyz = roots(scan, head)
    distances = cKDTree(roots(photo, head)).query(xyz)[0]
    # Space additional source roots on the physical head. Prefer roots far
    # from an existing photographed shaft, retaining full sideburn coverage.
    candidates = np.flatnonzero((scan["kind"] != 0) & (distances > 0.00070))
    tree = cKDTree(xyz[candidates])
    free = np.ones(len(candidates), bool)
    pick = scan["kind"] == 0
    for i in np.argsort(-distances[candidates], kind="stable"):
        if free[i]:
            pick[candidates[i]] = True
            free[tree.query_ball_point(xyz[candidates[i]], 0.00052)] = False
    groom = {k: np.concatenate([v[pick], photo[k]]) for k, v in scan.items()}
    brow = groom["kind"] == 0
    # Preserve individual silver fibers and compress warm reflected skin in shaft colors.
    level = groom["color"] @ [0.2126, 0.7152, 0.0722]
    groom["color"] = np.clip(level[:, None] * [0.52, 0.49, 0.47], 0, 1).astype("f4")
    rings = groom["coeff"][brow].reshape(-1, 3, 3, 3)
    center = rings.mean(2, keepdims=True)
    groom["coeff"][brow] = (center + 1.14 * (rings - center)).reshape(-1, 9, 3)
    np.savez_compressed(output, **groom)
    return {
        "brow": int(brow.sum()),
        "beard": int((~brow).sum()),
        "additional_cage_beard": int((pick & (scan["kind"] == 1)).sum()),
    }


def scalp_pigment(albedo, surface, recipe):
    """Feather measured hairline contours in the front and profile studio cameras."""
    pixels = np.array(Image.open(albedo).convert("RGBA"))
    with np.load(surface) as data:
        points = data["xyz"] - recipe["center_m"]
        scale = recipe["pixels"] / recipe["width_m"]
        y = recipe["pixels"] / 2 - points[:, 2] * scale
        masks = []
        for axis, sign, name in ((1, 1, "front"), (0, -1, "profile")):
            x = recipe["pixels"] / 2 + sign * points[:, axis] * scale
            xs, ys = np.asarray(recipe[name]).T
            masks.append(
                np.clip((np.interp(x, xs, ys) - y) / recipe["feather_px"] + 0.5, 0, 1)
            )
        front = np.clip(data["normals"][:, 0], 0, 1) ** 2
        weight = masks[0] * front + masks[1] * (1 - front)
        uv = data["uv"].copy()
        uv[:, :, 1] = 1 - uv[:, :, 1]
        canvas = np.zeros((1024, 1024), "f4")
        for tri, value in zip(
            np.rint(uv * 1023).astype("i4"), weight[data["triangles"]].mean(1)
        ):
            if value:
                cv2.fillConvexPoly(canvas, tri, float(value))
    matte = cv2.resize(cv2.GaussianBlur(canvas, (0, 0), 3), pixels.shape[1::-1])
    for channel, gain in enumerate(recipe["rgb_gain"]):
        pixels[:, :, channel] = np.clip(
            pixels[:, :, channel] * (1 + matte * (gain - 1)), 0, 255
        )
    Image.fromarray(pixels).save(albedo)


def iris(source, output, gain):
    """Adjust only the stroma, retaining the pupil, limbus and sclera."""
    pixels = np.array(Image.open(source).convert("RGB"))
    h, w = pixels.shape[:2]
    y, x = np.ogrid[:h, :w]
    radius = np.hypot((x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5)
    weight = np.clip((0.162 - radius) / 0.018, 0, 1) * np.clip(
        (radius - 0.039) / 0.012, 0, 1
    )
    for c in range(3):
        pixels[:, :, c] = np.clip(
            pixels[:, :, c] * (1 + weight * (gain[c] - 1)), 0, 255
        )
    Image.fromarray(pixels).save(output)


def prepare(root, previous, output, gain, iris_gain, scalp=None):
    root, previous, output = map(Path, (root, previous, output))
    output.mkdir(exist_ok=True, parents=True)
    pigment(
        root / "lookdev/albedo.png",
        previous / "albedo.png",
        root / "lookdev/skin-hair-mask.png",
        output / "albedo.png",
        gain,
    )
    if scalp:
        scalp_pigment(output / "albedo.png", previous / "surface.npz", scalp)
    for name in ("eyeLeft.png", "eyeRight.png"):
        iris(root / "lookdev" / name, output / name, iris_gain)
    with np.load(root / "poses/neutral.npz") as f:
        counts = groom(
            root / "groom.npz", previous / "groom.npz", f["head"], output / "groom.npz"
        )
    (output / "groom.json").write_text(
        json.dumps(
            {"brow_fibers": counts["brow"], "beard_fibers": counts["beard"]}, indent=2
        )
    )
    (output / "material.json").write_text(
        json.dumps(
            dict(
                roughness=[0.52, 0.62],
                specular_ior_level=0.19,
                cornea_on_globe=True,
                normal_strength=0.62,
                cavity_strength=0.055,
                subsurface_weight=0.085,
                diffuse_gain=gain,
                iris_gain=iris_gain,
                scalp=scalp,
                groom=counts,
            ),
            indent=2,
        )
    )

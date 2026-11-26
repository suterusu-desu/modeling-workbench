"""Build source-only skin envelopes before fitting. All coordinates stay in scan space."""

import numpy as np
from scipy import ndimage as ndi

from .skin_transfer import cast, EmbreeScene, TriangleMesh, unit


def fade(distance):
    t = np.clip(distance, 0, 1)
    return t * t * (3 - 2 * t)


def envelope(scene, normals, origins, inward, shape, pitch):
    """Select consistently oriented returns against a continuous depth estimate.

    All depths are distances inward from the exterior. Thin anterior protrusions
    produce isolated minima. The grey closing removes those minima while
    retaining the underlying large-scale section of the scan.
    """
    origins = origins.reshape(-1, 3)
    inward = np.broadcast_to(inward, origins.shape).copy()
    hit, _, depth = cast(scene, origins, inward)
    valid = hit >= 0
    if not valid.any():
        raise ValueError("No scan support in skin chart")
    wall = depth.reshape(shape).astype(float)
    missing = ~valid.reshape(shape)
    wall[missing] = wall[
        tuple(
            ndi.distance_transform_edt(
                missing, return_distances=False, return_indices=True
            )[:, missing]
        )
    ]
    # A bristle may lean over another bristle. A skin-height estimate must span
    # several bristles. Circular support avoids square imprints in the result.
    y, x = np.ogrid[-7:8, -7:8]
    disk = x * x + y * y <= 49
    coarse = ndi.grey_closing(wall, footprint=disk)
    coarse = ndi.gaussian_filter(coarse, 2.3)
    xyz = (origins + inward * coarse.reshape(-1, 1)).reshape(*shape, 3)
    normal = unit(np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))).reshape(
        -1, 3
    )
    normal *= np.where(np.sum(normal * inward, axis=1) > 0, -1, 1)[:, None]
    reference = coarse.ravel()
    best = np.full(len(origins), np.inf)
    selected = reference.copy()
    supported = np.zeros(len(origins), bool)
    ids = np.flatnonzero(valid)
    t = depth[ids].copy()
    first = t.copy()
    h = hit[ids]
    for _ in range(10):
        same = np.einsum("ij,ij->i", normal[ids], normals[h]) > 0.35
        delta = np.abs(t - reference[ids])
        take = same & (delta < best[ids]) & (delta < 3.2 * pitch)
        dest = ids[take]
        selected[dest], best[dest], supported[dest] = t[take], delta[take], True
        advanced = t + pitch * 0.075
        h, _, extra = cast(
            scene, origins[ids] + inward[ids] * advanced[:, None], inward[ids]
        )
        keep = h >= 0
        keep[keep] &= advanced[keep] + extra[keep] - first[keep] < 32 * pitch
        if not keep.any():
            break
        ids, first, t, h = ids[keep], first[keep], advanced[keep] + extra[keep], h[keep]
    # Fill absent/conflicting returns from the adjacent accepted skin residual.
    support = supported.reshape(shape).astype(float)
    w = ndi.gaussian_filter(support, 2.0)
    residual = (selected - reference).reshape(shape)
    interpolated = ndi.gaussian_filter(residual, 2.0) / np.maximum(w, 1e-8)
    height = coarse + interpolated
    for _ in range(3):
        for rate in (0.48, -0.50):
            height += rate * ndi.laplace(height, mode="nearest") * 0.25
    return height, int(supported.sum()), int(valid.sum())


def filtered_skin(points, faces, landmarks, config):
    p = points.astype(float)
    out = p.copy()
    lm = landmarks
    scale = np.linalg.norm(lm[45] - lm[36]) / 0.092
    pitch = 0.00036 * scale
    scene = EmbreeScene()
    _geometry = TriangleMesh(scene, points, faces)
    tris = p[faces]
    normals = unit(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]))
    report = {}
    curves = config["apertures"]
    front = np.array([0.0, 1.0, 0.0])
    gx = np.arange(lm[36, 0] - 0.012 * scale, lm[45, 0] + 0.012 * scale, pitch)
    gz = np.arange(lm[33, 2] - 0.012 * scale, max(lm[17:27, 2]) + 0.012 * scale, pitch)
    xx, zz = np.meshgrid(gx, gz)
    start = p[:, 1].min() - 0.01
    grid = np.stack((xx, np.full_like(xx, start), zz), axis=-1)
    depth, ok, total = envelope(scene, normals, grid, front, xx.shape, pitch)
    x, y, z = p.T
    mask = np.zeros(len(p))
    for u, l in curves.values():
        u, l = np.asarray(u), np.asarray(l)
        hi = np.interp(x, u[:, 0], u[:, 1])
        lo = np.interp(x, l[:, 0], l[:, 1])
        lateral = fade((x - u[0, 0] + 0.008 * scale) / (0.006 * scale)) * fade(
            (u[-1, 0] + 0.008 * scale - x) / (0.006 * scale)
        )
        mask = np.maximum(
            mask,
            lateral
            * fade((z - lo + 0.006 * scale) / (0.003 * scale))
            * fade((hi + 0.027 * scale - z) / (0.007 * scale)),
        )
    # Follow the measured brow itself, including its medial end and tail.
    # A rectangle above the eye misses the posterior sweep at the temple.
    brow = np.zeros(len(x))
    for chain in (lm[17:22], lm[22:27]):
        for a, b in zip(chain[:-1], chain[1:]):
            ab = b - a
            t = np.clip(((p - a) * ab).sum(1) / np.dot(ab, ab), 0, 1)
            dist = np.linalg.norm((p - a) - t[:, None] * ab, axis=1)
            brow = np.maximum(brow, fade((0.010 * scale - dist) / (0.005 * scale)))
    nose = np.sqrt(
        ((x - lm[33, 0]) / (0.020 * scale)) ** 2
        + ((z - lm[33, 2]) / (0.010 * scale)) ** 2
    )
    mask = np.maximum(mask, fade((1.25 - nose) / 0.35))
    mask *= fade((lm[27, 1] + 0.026 * scale - y) / (0.009 * scale))
    mask = np.maximum(mask, brow)
    target = start + ndi.map_coordinates(
        depth, [(z - gz[0]) / pitch, (x - gx[0]) / pitch], order=1, mode="nearest"
    )
    # Affect only the facial envelope. Keep the far orbital wall and cranium.
    mask *= fade((0.014 * scale - (y - target)) / (0.003 * scale))
    out[:, 1] += mask * (target - y)
    report["lash_brow_ala"] = [ok, total, int((mask > 0.5).sum())]
    # A volumetric opening follows the submental skin around its return onto
    # the neck. A radial height field can see two distinct sheets there.
    tissue = mask * fade((nose - 0.9) / 0.35)
    if config.get("beard_fringe"):
        beard = (
            fade((lm[33, 2] + 0.002 * scale - z) / (0.008 * scale))
            * fade((z - lm[8, 2] + 0.023 * scale) / (0.008 * scale))
            * fade((lm[8, 1] + 0.088 * scale - y) / (0.020 * scale))
        )
        lipcenter = (lm[51] + lm[57]) / 2
        lip = np.hypot(
            (x - lipcenter[0]) / (0.5 * (lm[54, 0] - lm[48, 0])),
            (z - lipcenter[2]) / (0.58 * (lm[51, 2] - lm[57, 2])),
        )
        beard *= fade((lip - 0.95) / 0.28)
        tissue = np.maximum(tissue, beard)
        report["beard_fringe_vertices"] = int((beard > 0.5).sum())
    from .skin_volume import opened_surface

    opened = opened_surface(p, tissue, scene, normals, scale)
    # The ordered frontal ray field closes holes at the rim. The solid filter
    # additionally retracts subpixel bristles remaining between sampled rays.
    face_support = mask > 0
    out[face_support, 1] = np.maximum(out[face_support, 1], opened[face_support, 1])
    out[~face_support] = opened[~face_support]
    return out.astype("f4"), report

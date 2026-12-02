"""Keep unregistered ear relief out of photo detail and extend observed bare neck skin."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..shape_rig import read_glb
from ..skin_transfer import cast, lookup, scanned_surface
from .groom import smooth
from .local_parity import scene


def neck_coordinates(points, center, upper, span):
    """Extend donor latitude continuously onto the widening native neck."""
    radial = points[:, :2] - center
    radial /= np.maximum(1e-8, np.linalg.norm(radial, axis=1, keepdims=True))
    depth = np.maximum(0, upper - points[:, 2])
    z = np.maximum(upper, points[:, 2]) - span * np.tanh(depth / span)
    return radial, z


def ear_samples(marks):
    """Collect observed pinna points, including scans with untracked marker endpoints."""
    samples = [
        marks[k].reshape(-1, 3)
        for k in marks
        if ("ear_" in k and "helix" in k) or k.startswith("pt_ear_lobule")
    ]
    if not any(len(s) for s in samples):
        raise ValueError("No registered pinna samples in the scan")
    return np.concatenate(samples)


def apply(root):
    root = Path(root)
    cfg = json.loads((root / "input/export.json").read_text())
    doc, blob = read_glb(cfg["source"])
    (node,) = [n["name"] for n in doc["nodes"] if "mesh" in n]
    del doc, blob
    verts, _, faces, st, textures = scanned_surface(
        dict(path=cfg["source"], mesh=node, scale=1, translation=[0, 0, 0])
    )
    transform = np.asarray(cfg["frame"], "f4")
    verts = verts @ transform[:3, :3].T + transform[:3, 3]
    donor, donor_mesh = scene(verts, faces)
    # Find the native scan's bare neck cross section above the photographed collar.
    height = cfg["height_m"]
    upper, span = -0.015 * height, 0.035 * height
    ring = verts[abs(verts[:, 2] - (upper - span)) < 0.006 * height, :2]
    if len(ring) < 20:
        raise ValueError("No observed inferior neck ring")
    center = np.percentile(ring, [2, 98], axis=0).mean(0)
    with np.load(root / "lookdev/surface.npz") as s:
        xyz, tri, uv = (s[k] for k in ("xyz", "triangles", "uv"))
    with np.load(root / "scan-landmarks.npz") as marks:
        ears = ear_samples(marks)
    support = cKDTree(ears)
    # Only rasterize UV charts which can intersect the softly feathered domains.
    fade = 0.055 * height
    choose = np.flatnonzero(
        ((support.query(xyz)[0] < 0.16 * height) | (xyz[:, 2] < upper + fade))[tri].any(
            1
        )
    )
    flat = uv[choose].reshape(-1, 2)
    atlas, atlas_mesh = scene(
        np.c_[flat, np.zeros(len(flat))], np.arange(len(flat)).reshape(-1, 3)
    )
    path = root / "lookdev/skin-albedo.png"
    image = np.array(Image.open(path).convert("RGBA"))
    original = np.array(
        Image.open(root / "lookdev/albedo-observed.png").convert("RGBA")
    )
    n = len(image)
    ear_count = neck_count = 0
    for row in range(0, n, 32):
        yy, xx = np.mgrid[row : min(n, row + 32), :n]
        origin = np.c_[
            (xx.ravel() + 0.5) / n, 1 - (yy.ravel() + 0.5) / n, np.ones(xx.size)
        ]
        ids, b, _ = cast(atlas, origin, np.broadcast_to([0, 0, -1], origin.shape))
        valid = ids >= 0
        if not valid.any():
            continue
        p = np.einsum("ij,ijk->ik", b[valid], xyz[tri[choose[ids[valid]]]])
        y, x = yy.ravel()[valid], xx.ravel()[valid]
        # Two independent ear outlines in a photograph cannot share a global facial warp.
        # Retain the camera-registered bare scan in the whole pinna and its attachment.
        w = smooth((0.145 * height - support.query(p)[0]) / (0.045 * height))
        ear_count += np.count_nonzero(w)
        base = image[y, x].astype("f4")
        base += w[:, None] * (original[y, x] - base)
        low = p[:, 2] < upper + fade
        if low.any():
            direction, z = neck_coordinates(p[low], center, upper, span)
            start = np.c_[center + height * direction, z]
            ids, bc, _ = cast(donor, start, np.c_[-direction, np.zeros(len(z))])
            if (ids < 0).any():
                raise ValueError("Neck extension missed observed scan skin")
            uv_donor = np.einsum("ij,ijk->ik", bc, st[faces[ids]])
            rgb = lookup(textures[0], uv_donor)
            t = smooth((upper + fade - p[low, 2]) / fade)[:, None]
            base[low] += t * (np.c_[rgb, np.full(len(rgb), 255)] - base[low])
            neck_count += len(rgb)
        image[y, x] = np.rint(base).clip(0, 255).astype("u1")
    Image.fromarray(image).save(path)
    # Exterior misses take their nearest fully observed bare texel. The shader
    # reserves the separate wet-mucosa material for the inside of the lip seal.
    from scipy.ndimage import distance_transform_edt

    missing = image[:, :, 3] < 250
    if np.all(missing):
        raise ValueError("No observed skin pigment in the baked atlas")
    nearest = distance_transform_edt(
        missing, return_distances=False, return_indices=True
    )
    Image.fromarray(image[tuple(nearest)][:, :, :3]).save(
        root / "lookdev/observed-skin-fill.png"
    )
    (root / "lookdev/skin-domains.json").write_text(
        json.dumps(
            dict(
                pinna_source="registered bare scan",
                ear_texels=int(ear_count),
                neck_texels=int(neck_count),
                neck_source="adjacent bare scan ring extended by polar angle",
                neck_latitude_m=[upper - span, upper],
                scan_sha256=cfg["sha256"],
            ),
            indent=2,
        )
    )

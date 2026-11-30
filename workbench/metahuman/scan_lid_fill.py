"""Fill mobile lid UVs from the same scan's adjacent, exposed supratarsal skin."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..shape_rig import read_glb
from ..skin_transfer import cast, lookup, scanned_surface
from .groom import smooth
from .local_parity import scene


def fill(root):
    root = Path(root)
    cam = json.loads((root / "input/export.json").read_text())
    doc, blob = read_glb(cam["source"])
    (node,) = [n["name"] for n in doc["nodes"] if "mesh" in n]
    del doc, blob
    xyz, _, faces, st, textures = scanned_surface(
        {"path": cam["source"], "mesh": node, "scale": 1, "translation": [0, 0, 0]}
    )
    transform = np.asarray(cam["frame"], "f4")
    source, source_geo = scene(xyz @ transform[:3, :3].T + transform[:3, 3], faces)
    with np.load(root / "lookdev/surface.npz") as surf:
        tri, uv = surf["triangles"], surf["uv"]
    neutral = np.load(root / "poses/neutral.npz")
    closed = np.load(root / "poses/blink.npz")
    curves = np.load(root / "scan-landmarks.npz")
    head_tree, head_geometry = scene(neutral["head"], tri)
    gate = np.zeros_like(neutral["head"][:, 0])
    delta = np.linalg.norm(closed["head"] - neutral["head"], axis=1)
    for side in ("eyeLeft", "eyeRight"):
        c = neutral[side].mean(0)
        r = np.ptp(neutral[side][:, 1]) / 2
        q = (neutral["head"] - c) / r
        gate = np.maximum(
            gate,
            smooth((2.04 - abs(q[:, 1])) / 0.38)
            * smooth((q[:, 0] + 0.70) / 0.50)
            * smooth((q[:, 2] + 0.20) / 0.36)
            * smooth((1.58 - q[:, 2]) / 0.35)
            * smooth((delta - 0.0005) / 0.0015),
        )
    rgb = np.asarray(Image.open(root / "photography/albedo.png").convert("RGBA")).copy()
    n = len(rgb)
    # Rasterize only UV triangles with moving upper-lid support. The untouched
    # atlas stays byte-identical beyond their antialiased support.
    chosen = np.flatnonzero(np.max(gate[tri], axis=1) > 0)
    flat = uv[chosen].reshape(-1, 2)
    vertex = np.c_[flat, np.zeros(len(flat))]
    atlas, chart = scene(vertex, np.arange(len(flat)).reshape(-1, 3))
    bbox = np.clip(np.r_[flat.min(0), flat.max(0)], 0, 1)
    xa, xb = int(bbox[0] * n), min(n, int(bbox[2] * n) + 2)
    ya, yb = max(0, int((1 - bbox[3]) * n) - 1), min(n, int((1 - bbox[1]) * n) + 2)
    mask = np.zeros(rgb.shape[:2], "u1")
    for row in range(ya, yb, 32):
        yy, xx = np.mgrid[row : min(row + 32, yb), xa:xb]
        origin = np.c_[
            (xx.ravel() + 0.5) / n, 1 - (yy.ravel() + 0.5) / n, np.ones(xx.size)
        ]
        ids, bc, _ = cast(atlas, origin, np.tile([0, 0, -1], (xx.size, 1)))
        valid = ids >= 0
        if not valid.any():
            continue
        f = tri[chosen[ids[valid]]]
        weights = bc[valid]
        rest = np.einsum("ij,ijk->ik", weights, neutral["head"][f])
        shut = np.einsum("ij,ijk->ik", weights, closed["head"][f])
        influence = np.sum(weights * gate[f], axis=1)
        a, b, c = neutral["head"][f].transpose(1, 0, 2)
        sn = np.cross(b - a, c - a)
        sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
        support = np.zeros(len(rest))
        for ang in (0, 45, -45):
            direction = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang)), 0])
            blocked, _, _ = cast(
                head_tree,
                rest + direction * 0.00001,
                np.broadcast_to(direction, rest.shape),
            )
            support = np.maximum(support, np.where(blocked < 0, sn @ direction, 0))
        source_z = np.zeros(len(rest))
        exposed = np.zeros(len(rest))
        for side in ("l", "r"):
            curve = curves["crv_eyelid_upper_" + side]
            curve = curve[np.argsort(curve[:, 1])]
            pick = np.sign(rest[:, 1]) == np.sign(np.mean(curve[:, 1]))
            upper = np.interp(rest[pick, 1], curve[:, 1], curve[:, 2])
            exposed[pick] = smooth((rest[pick, 2] - upper - 0.00065) / 0.0017)
            # Redistribute the narrow observed band between the seam and crease.
            offset = np.clip((shut[pick, 2] - upper) * 0.40 + 0.0065, 0.0026, 0.010)
            source_z[pick] = upper + offset
        rays = np.c_[np.full(len(rest), 0.40), rest[:, 1], source_z]
        ids, bary, _ = cast(source, rays, np.tile([-1, 0, 0], (len(rays), 1)))
        hits = ids >= 0
        coord = np.einsum("ij,ijk->ik", bary[hits], st[faces[ids[hits]]])
        observed = lookup(textures[0], coord)
        # Isolated dark lash pixels can straddle the donor band's outer corner.
        # Reject only negative outliers against its own nearby skin samples.
        neighborhood = [observed]
        for dz in (-0.00055, 0.00055):
            probe = rays[hits].copy()
            probe[:, 2] += dz
            near, nb, _ = cast(source, probe, np.tile([-1, 0, 0], (len(probe), 1)))
            ok = near >= 0
            sample = observed.copy()
            sample[ok] = lookup(
                textures[0], np.einsum("ij,ijk->ik", nb[ok], st[faces[near[ok]]])
            )
            neighborhood.append(sample)
        typical = np.median(neighborhood, axis=0)
        observed = np.where(
            (observed.mean(1) + 14 < typical.mean(1))[:, None], typical, observed
        )
        # A nearest-surface bake can import dark iris or lash texels onto a
        # visible crease. Use the donor's actual front ray on exposed skin.
        original_rays = rays[hits].copy()
        original_rays[:, 2] = rest[hits, 2]
        face, bc, _ = cast(
            source, original_rays, np.tile([-1, 0, 0], (len(original_rays), 1))
        )
        valid_front = face >= 0
        q = np.einsum("ij,ijk->ik", bc[valid_front], st[faces[face[valid_front]]])
        direct = lookup(textures[0], q)
        share = (
            smooth((support[hits][valid_front] - 0.04) / 0.55)
            * exposed[hits][valid_front]
        )[:, None]
        observed[valid_front] = direct * share + observed[valid_front] * (1 - share)
        y, x = yy.ravel()[valid][hits], xx.ravel()[valid][hits]
        w = influence[hits, None]
        rgb[y, x, :3] = np.rint((1 - w) * rgb[y, x, :3] + w * observed).astype("u1")
        rgb[y, x, 3] = np.maximum(rgb[y, x, 3], np.rint(255 * w[:, 0]).astype("u1"))
        mask[y, x] = np.rint(255 * w[:, 0]).astype("u1")
    Image.fromarray(rgb).save(root / "lookdev/skin-albedo.png")
    Image.fromarray(mask).save(root / "lookdev/lid-extension.png")

"""Distribute additional rim follicles against the previous groom and the original photograph."""

from pathlib import Path

import cv2
import numpy as np

from ..hair_author.projection import project
from ..strand_binding import unit
from ..tripo_workflow import packs
from .finalist_bristles import band, contour_height
from .vermilion_border import root_margin


def redistribute(root, original, children, lips):
    cfg = packs.read(root / "case.json")
    cam = packs.read(root / "studio-cameras.json")["front"]
    photo = cv2.imread(
        str(Path(cfg["pack"]) / "normalized/front.png"), cv2.IMREAD_GRAYSCALE
    )
    gray = cv2.GaussianBlur(photo, (0, 0), 2.3).astype(float)
    skin = np.maximum(
        1,
        cv2.dilate(
            cv2.GaussianBlur(photo, (0, 0), 7.0),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (47, 47)),
        ),
    )
    mouth = np.vstack(lips)
    width = np.ptp(mouth[:, 1]) / 2
    mid = (mouth[:, 1].min() + mouth[:, 1].max()) / 2
    rng = np.random.default_rng(63251)
    final = {}
    for kind in ("Moustache", "Goatee", "JawStubble"):
        base = original[kind]
        extra = children[kind]
        p, rad, host, bind = extra
        roots = p[:, 0]
        xy = (
            project(cam, roots).round().astype(int).clip(0, np.asarray(cam["size"]) - 1)
        )
        col, row = xy.T
        support = band((1 - gray[row, col] / skin[row, col] - 0.03) / 0.34)
        lateral = abs(roots[:, 1] - mid) / width
        line, radius, ids, bc = base
        # Preserve the original optical spacing, while uncoupling individual exits
        # from the parallel comb direction along the rim.
        live = np.ones(len(line), bool)
        if kind in ("Goatee", "JawStubble"):
            direction = unit(line[:, -1] - line[:, 0])
            side = unit(np.cross(direction, [1.0, 0.0, 0.0]))
            t = np.linspace(0, 1, line.shape[1])[None, :, None]
            length = np.linalg.norm(line[:, -1] - line[:, 0], axis=1)
            curl = rng.uniform(-0.54, 0.54, (len(line), 1, 1)) * np.sin(np.pi * t)
            lean = rng.uniform(-0.48, 0.48, (len(line), 1, 1)) * t
            line = line + side[:, None] * (curl + lean) * length[:, None, None]
        if kind == "Moustache":
            border = root_margin(roots, *lips)
            below = (contour_height(lips[0], roots[:, 1]) - roots[:, 2]) / width
            weights = (0.08 + 0.92 * support) * np.exp(-(((border - 1.25) / 2.2) ** 2))
            weights *= band((1.17 - lateral) / 0.19) * band((0.095 - below) / 0.08)
            # Thin unsupported upper corners so the top follows the photographed arch.
            px = (
                project(cam, line[:, 0])
                .round()
                .astype(int)
                .clip(0, np.asarray(cam["size"]) - 1)
            )
            shade = gray[px[:, 1], px[:, 0]] / skin[px[:, 1], px[:, 0]]
            live = rng.random(len(line)) < (0.70 + 0.30 * band((1 - shade) / 0.38))
            budget = 620
        elif kind == "Goatee":
            old_z = line[:, 0, 2]
            edge = np.quantile(old_z, 0.33)
            low_roots = roots[:, 2] < edge
            distance = contour_height(lips[1], roots[:, 1]) - roots[:, 2]
            patch = np.exp(
                -((lateral / 0.36) ** 2) - ((distance - 0.0048) / 0.0030) ** 2
            )
            middle = (old_z > edge + 0.005) & (old_z < np.quantile(old_z, 0.69))
            live[middle] = rng.random(middle.sum()) < 0.64
            # Add one measured rim population for a 2x result, plus short soul-patch infill.
            weights = low_roots * (0.20 + 0.8 * support)
            rim = np.flatnonzero(weights > 0)
            chosen = rim[
                np.argsort(rng.exponential(size=len(rim)) / weights[rim])[
                    : int((old_z <= edge).sum())
                ]
            ]
            eligible = np.flatnonzero((patch > 0.23) & (support > 0.09))
            patch_ids = eligible[
                np.argsort(
                    rng.exponential(size=len(eligible))
                    / (patch[eligible] * support[eligible])
                )[:550]
            ]
            take = np.unique(np.r_[chosen, patch_ids])
            budget = None
        else:
            weights = support * band((1.8 - lateral) / 0.56)
            budget = 520
        if budget is not None:
            pool = np.flatnonzero(weights > 0.002)
            take = pool[
                np.argsort(rng.exponential(size=len(pool)) / weights[pool])[:budget]
            ]
        final[kind] = tuple(
            np.concatenate([a[live], b[take]]).astype(a.dtype)
            for a, b in zip((line, radius, ids, bc), extra, strict=True)
        )
    if cfg.get("soul_patch_photo"):
        patch = photo_patch(root, cfg, final["Goatee"][0][:, 0], cam, gray, skin, rng)
        final["Goatee"] = tuple(
            np.concatenate([a, b]) for a, b in zip(final["Goatee"], patch, strict=True)
        )
    return final


def photo_patch(root, cfg, roots, cam, gray, skin, rng):
    """Seat the visibly dark follicles just below the registered lower lip."""
    from scipy.spatial import cKDTree
    from ..likeness_audit.surface import bindings
    from ..hair_author.projection import Mesh
    from .bound_hair import spaced_stubble
    from .finalist_bristles import bristles

    with np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as data:
        mesh = Mesh(data["xyz"], data["triangles"])
    mark = cfg["soul_patch_photo"]
    poly = np.asarray(mark["outline_px"], dtype="i4")
    mask = np.zeros(gray.shape, dtype="u1")
    cv2.fillPoly(mask, [poly], 1)
    y, x = np.where(mask)
    xy = np.column_stack((x, y)) + rng.uniform(-0.48, 0.48, (len(x), 2))
    weights = np.clip(1 - gray[y, x] / skin[y, x], 0, 1) ** 1.4
    weights *= band(cv2.distanceTransform(mask, cv2.DIST_L2, 5)[y, x] / 4)
    xy += np.asarray(mark["lip_alignment_px"])
    host, bc = bindings(mesh, cam, xy)
    live = host >= 0
    host, bc, weights = host[live], bc[live], weights[live]
    faces = mesh.xyz[mesh.tri[host]]
    base = np.einsum("ij,ijk->ik", bc, faces)
    norm = unit(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]))
    pts, rr = bristles(
        base, norm, "Goatee", rng, np.zeros_like(base), polish=True, lower_face=True
    )
    pts = base[:, None] + (pts - base[:, None]) * rng.uniform(
        0.56, 0.86, (len(base), 1, 1)
    )
    existing = cKDTree(roots).query(base)[0]
    ids = spaced_stubble(
        base,
        pts[:, -1],
        (existing > 0.00017) & (weights > 0.02),
        rng,
        spacing=0.00021,
        cap=9,
        support=weights,
    )
    return (
        pts[ids].astype("f4"),
        rr[ids],
        host[ids],
        np.c_[bc[ids, 1:], np.zeros(len(ids))].astype("f4"),
    )

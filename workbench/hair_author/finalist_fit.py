"""Fit the existing artist shafts to the registered shell and measured photographic contours."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix, eye, vstack
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

from ..strand_binding import GROUPS
from ..tripo_workflow import packs
from .projection import project


def contour(mask):
    mask = cv2.GaussianBlur(mask.astype("f4"), (0, 0), 4) > 0.48
    loops, _ = cv2.findContours(
        mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    loop = max(loops, key=cv2.contourArea)[:, 0].astype(float)
    tangent = np.roll(loop, -8, axis=0) - np.roll(loop, 8, axis=0)
    tangent /= np.maximum(1, np.linalg.norm(tangent, axis=1, keepdims=True))
    return loop[::4], tangent[::4]


def match_outline(source, target):
    """Use both directions and compatible local orientation across the part and side curtains."""
    a, na = contour(source)
    b, nb = contour(target)
    aa = np.c_[a, na * 32]
    bb = np.c_[b, nb * 32]
    j = cKDTree(bb).query(aa)[1]
    i = cKDTree(aa).query(bb)[1]
    return np.vstack((a, a[i])), np.vstack((b[j], b))


def basis(tree, p, k=6):
    d, idx = tree.query(p, k=k, workers=4)
    w = np.exp(-((d / (0.008 + d[:, :1])) ** 2))
    return idx, w / np.maximum(w.sum(axis=1, keepdims=True), 1e-20)


def photo_fit(root, points, controls, plates):
    """Orthographic residuals constrain a smooth 3D shaft displacement, in metres."""
    src = Path(packs.read(root / "case.json")["bakeoff"])
    cams = packs.read(root / "studio-cameras.json")
    tree = cKDTree(controls)
    n = len(controls)
    values = []
    mats = []
    for view in ("front", "left", "right", "front-left", "back"):
        cam = cams[view]
        old = (
            np.asarray(Image.open(plates / (view + "-matte.png")).getchannel("A"))
            >= 128
        )
        ref = (
            np.asarray(
                Image.open(src / "cage/carved/refs" / (view + "_mask.png")).convert("L")
            )
            > 127
        )
        a, b = match_outline(old, ref)
        pix = project(cam, points)
        # Associate each contour with its foremost observed shaft at that pixel.
        dist, idx = cKDTree(pix).query(a, k=24)
        depth = points[idx] @ cam["toward_camera"]
        depth[dist > dist[:, :1] + 3] = -np.inf
        q = points[idx[np.arange(len(idx)), depth.argmax(1)]]
        keep = (dist[:, 0] < 12) & (np.linalg.norm(b - a, axis=1) < 135)
        c, w = basis(tree, q[keep])
        matrix = np.array(cam["projection"])[:, :3] / cam["pixel_scale_per_m"]
        delta = (b - a)[keep] / cam["pixel_scale_per_m"]
        for u in range(2):
            coords = (c[:, :, None] * 3 + np.arange(3)).reshape(len(c), -1)
            rows = np.broadcast_to(np.arange(len(c))[:, None], coords.shape)
            mats.append(
                coo_matrix(
                    (
                        (w[:, :, None] * matrix[u]).ravel(),
                        (rows.ravel(), coords.ravel()),
                    ),
                    shape=(len(c), n * 3),
                )
            )
            values.append(delta[:, u])
    near = tree.query(controls, k=8)[1][:, 1:]
    a = np.repeat(np.arange(n), near.shape[1])
    b = near.ravel()
    rows = np.arange(len(a))
    from scipy.sparse import kron

    lap = coo_matrix(
        (np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[rows, rows], np.r_[a, b])),
        shape=(len(a), n),
    )
    smooth = kron(lap, eye(3)) * 0.49
    reg = eye(n * 3) * 0.18
    result = lsqr(
        vstack([*mats, smooth, reg]).tocsr(),
        np.r_[np.concatenate(values), np.zeros(smooth.shape[0] + reg.shape[0])],
        atol=1e-7,
        btol=1e-7,
        iter_lim=280,
    )[0].reshape(-1, 3)
    return tree, result


def arc_factor(p):
    length = np.c_[
        np.zeros(len(p)), np.linalg.norm(np.diff(p, axis=1), axis=2).cumsum(1)
    ]
    w = np.clip(length / 0.014, 0, 1)
    return (w * w * (3 - 2 * w))[:, :, None]


def fit(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    src = Path(cfg["bakeoff"])
    if (
        packs.sha(src / "artist/seated.npz") != cfg["artist_sha"]
        or packs.sha(src / "cage/carved/hair-volume-v2.glb") != cfg["cage_sha"]
    ):
        raise ValueError("Signed artist groom or fitted shell changed")
    with np.load(src / "artist/seated.npz") as f:
        data = dict(f)
    with np.load(src / "cage/carved/geometry.npz") as s:
        tree = cKDTree(s["hair_xyz"][::5])
        shell = tree.data
    sample = data["HairMain"][::4]
    surface = np.concatenate(
        [sample[:, 1:], (sample[:, 1:] + sample[:, :-1]) * 0.5], axis=1
    ).reshape(-1, 3)
    _, idx = np.unique(
        np.floor(surface / 0.009).astype("i4"), axis=0, return_index=True
    )
    grid, move = photo_fit(
        root,
        surface,
        surface[idx],
        root / "control/studio",
    )
    for name in GROUPS[:-1]:
        lines = data[name]
        for chunk in np.array_split(lines, max(1, len(lines) // 1800)):
            flat = chunk.reshape(-1, 3)
            i, w = basis(grid, flat)
            delta = np.einsum("ij,ijk->ik", w, move[i])
            d, j = tree.query(flat, k=6)
            close = shell[j].mean(1) - flat
            delta += 0.33 * close * np.clip(1 - d[:, :1] / 0.020, 0, 1)
            limit = 0.024
            delta *= np.minimum(
                1,
                limit / np.maximum(1e-10, np.linalg.norm(delta, axis=1, keepdims=True)),
            )
            chunk += arc_factor(chunk) * delta.reshape(chunk.shape)
    dst = root / "artist"
    dst.mkdir(exist_ok=True)
    np.savez(dst / "fitted.npz", **data)
    packs.write(
        dst / "photo-fit.json",
        {
            "grid_nodes": len(move),
            "max_field_mm": float(np.linalg.norm(move, axis=1).max() * 1000),
            "root_weight": 0,
        },
    )

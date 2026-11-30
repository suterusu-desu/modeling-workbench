"""Measure rigid-fit sensitivity and photo-visible bare skin on untouched input scans."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .fields import save_json
from .projection import Mesh, project
from .scan_carve import VIEWS, raster_small
from .scan_registration import icp, scan, supports


def audit(folder):
    folder = Path(folder)
    r = json.loads((folder / "registration.json").read_text())
    cams = json.loads((folder / "cameras.json").read_text())
    v, n, t = scan(r["bare"], r["frame"])
    src, sn, st = scan(r["haired"], r["frame"])
    R = np.array(r["rotation"])
    T = np.array(r["translation_m"])
    s = r["unit_scale"]
    donor = (src @ R.T * s + T).astype("f4")
    mesh = Mesh(donor, st)
    # Use only bare support that actually sees bare donor skin in at least
    # one non-grazing view. Ears covered by a lock are not skin witnesses.
    with np.load(Path(r["floor"]) / "scan-landmarks.npz") as lm:
        zones = supports(v, n, lm)
    rng = np.random.default_rng(1739)
    eligible = []
    names = []
    for name, mask in zones.items():
        ids = rng.permutation(np.flatnonzero(mask))[:16000]
        eligible.extend(ids)
        names.extend([name] * len(ids))
    eligible = np.array(eligible)
    names = np.array(names)
    tree = cKDTree(donor)
    _, near = tree.query(v[eligible], workers=8)
    p = donor[near]
    normals = sn[near] @ R.T
    exposed = np.zeros(len(eligible), bool)
    for name in VIEWS:
        cam = cams[name]
        d = np.array(cam["toward_camera"])
        mask = np.array(Image.open(folder / "refs" / (name + "_mask.png"))) > 0
        pix = (
            np.rint(project(cam, p)).astype(int).clip(0, np.array(mask.shape[::-1]) - 1)
        )
        _, depth = raster_small(mesh, cam, 0.5)
        xy = (
            np.rint(project(cam, p) * 0.5)
            .astype(int)
            .clip(0, np.array(depth.shape[::-1]) - 1)
        )
        exposed |= (
            ~mask[pix[:, 1], pix[:, 0]]
            & (normals @ d > 0.6)
            & (abs(depth[xy[:, 1], xy[:, 0]] - p @ d) < 0.001)
        )
    eligible = eligible[exposed]
    names = names[exposed]
    train = np.arange(len(names)) % 2 == 0
    i = eligible[~train]
    groups = names[~train]
    result = {}
    for method in ("same-scan-control", "joint-fit", "face-priority", "face-only"):
        if method in ("face-priority", "face-only"):
            active = train & (
                np.isin(names, ["cheeks", "nose"]) if method == "face-only" else True
            )
            w = np.where(np.isin(names[active], ["nose", "cheeks"]), 1, 0.125)
            size, rot, shift = icp(
                v[eligible[active]], n[eligible[active]], src[::2], sn[::2], w
            )
        else:
            size, rot, shift = s, R, T
        if method == "same-scan-control":
            # Positive control uses the identical bare scan in a translated frame.
            # Apply known inverse rigid transform and recover it independently.
            a = v - [0.004, -0.002, 0.003]
            nn = n
            size, rot, shift = icp(
                v[eligible[train]],
                n[eligible[train]],
                a[::2],
                nn[::2],
                np.ones(train.sum()),
                allow_scale=False,
            )
            test = cKDTree(a)
        else:
            a = src
            nn = sn
            test = tree
        if method == "same-scan-control":
            _, q = test.query((v[i] - shift) @ rot / size, workers=8)
        else:
            native_q = (v[i] - shift) @ rot / size
            _, q = test.query(native_q @ R.T * s + T, workers=8)
        residual = (
            abs(((a[q] @ rot.T * size + shift - v[i]) * (nn[q] @ rot.T)).sum(1)) * 1000
        )
        result[method] = {"scale": float(size), "by_region": {}}
        for label, keep in [(k, groups == k) for k in zones] + [
            ("exposed-face", np.isin(groups, ["nose", "cheeks"]))
        ]:
            result[method]["by_region"][label] = dict(
                samples=int(keep.sum()),
                p50_mm=float(np.median(residual[keep])),
                p95_mm=float(np.quantile(residual[keep], 0.95)),
            )
    save_json(folder / "exposed-skin-audit.json", result)
    return result

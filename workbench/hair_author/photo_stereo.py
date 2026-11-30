"""Test whether native photograph pairs contain triangulable exterior lock landmarks."""

from pathlib import Path
from itertools import combinations
import cv2
import numpy as np
from PIL import Image

from ..likeness_audit.audit import VIEWS, read, save


def feature_matches(desc_a, desc_b, ratio):
    if any(d is None or len(d) < 2 for d in (desc_a, desc_b)):
        return np.empty((0, 2), dtype=int)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def hits(a, b):
        return {
            m.queryIdx: m.trainIdx
            for m, n in matcher.knnMatch(a, b, k=2)
            if m.distance < ratio * n.distance
        }

    left = hits(desc_a, desc_b)
    right = hits(desc_b, desc_a)
    return np.array(
        [(i, j) for i, j in left.items() if right.get(j) == i], dtype=int
    ).reshape(-1, 2)


def inspect(case, folder):
    case = read(case)
    folder = Path(folder)
    base = Path(case["baseline_hair"])
    cams = read(case["cameras"])
    sift = cv2.SIFT_create(nfeatures=7200, contrastThreshold=0.018)
    views = {}
    for view in VIEWS:
        key = "face" if view == "front" else view
        cam = cams[key]
        rgb = np.asarray(
            Image.open(Path(case["pack"]) / "normalized" / (view + ".png")).convert(
                "RGB"
            )
        )
        mask = np.asarray(Image.open(base / "refs" / (key + "_mask.png")).convert("L"))
        features, desc = sift.detectAndCompute(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask
        )
        views[view] = (rgb, np.array([k.pt for k in features]), desc, cam, mask)
    vol = np.load(folder / "photo-volume.npz")
    lo = vol["origin"]
    hi = lo + vol["step"] * np.array(vol["signed"].shape)
    stats = {}
    witness = []
    for a, b in combinations(VIEWS, 2):
        _, p, des, P, _ = views[a]
        _, q, deq, Q, _ = views[b]
        ray = np.dot(P["toward_camera"], Q["toward_camera"])
        if ray < 0.24 or ray > 0.994:
            continue
        pair = feature_matches(des, deq, 0.74)
        if not len(pair):
            stats[a + "__" + b] = dict(
                mutual=0, in_volume_within_2px=0, occupied_64px_cells=0
            )
            continue
        A = np.asarray(P["projection"])
        C = np.asarray(Q["projection"])
        mat = np.vstack((A[:, :3], C[:, :3]))
        dst = np.column_stack((p[pair[:, 0]] - A[:, 3], q[pair[:, 1]] - C[:, 3]))
        xyz = dst @ np.linalg.pinv(mat).T
        residual = ((xyz @ mat.T - dst).reshape(-1, 2, 2) ** 2).sum(2) ** 0.5
        ok = (residual.max(1) <= 2.0) & (xyz >= lo).all(1) & (xyz <= hi).all(1)
        pts = p[pair[ok, 0]]
        cells = len(np.unique((pts // 64).astype(int), axis=0))
        stats[a + "__" + b] = dict(
            mutual=len(pair),
            in_volume_within_2px=int(ok.sum()),
            occupied_64px_cells=cells,
            median_ray_residual_px=float(np.median(residual.max(1))),
        )
        for row, point in zip(np.flatnonzero(ok), xyz[ok]):
            witness.append(
                dict(
                    first=a,
                    second=b,
                    a=p[pair[row, 0]].tolist(),
                    b=q[pair[row, 1]].tolist(),
                    xyz_m=point.tolist(),
                )
            )
    save(
        folder / "stereo-correspondence.json",
        dict(
            native_grid=list(views["front"][0].shape[:2]),
            pairs=stats,
            witnesses=witness,
            qualification="Mutual SIFT ratio 0.74, native reprojection within 2 px in both views and intersection inside the working hair volume bounds. Repeated strand patterns may still produce false positives.",
        ),
    )
    return stats

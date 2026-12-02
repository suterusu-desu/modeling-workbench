"""Measure a single similarity of the source clay against a released photographic pack."""

from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ..shape_rig import read_glb
from ..strand_validate import accessor
from ..trials import fingerprint
from ..strand_lss import json_file
from .surface import Surface


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def case(root):
    c = read(Path(root) / "case.json")
    f = Path(c["face"])
    if (
        fingerprint(Path(c["floor"]) / "veteran_head.dna") != c["dna_sha256"]
        or read(f / "facial-hair/groom.json")["head"]["dnaSHA256"] != c["dna_sha256"]
    ):
        raise ValueError("The signed face package and LOD0 must share a DNA identity")
    if (
        read(Path(c["haired"]) / "epipolar-audit.json")["source_sha256"]
        != c["roll_sha256"]
    ):
        raise ValueError("Haired reference release changed")
    from .image_flow import nape_traces

    for spec in c["patches"].values():
        if "secondary_trace" in spec:
            trace = spec["secondary_trace"]
            photo, mask = photo_mask(Path(c["haired"]) / (spec["view"] + ".png"))
            derived = nape_traces(
                photo, mask, trace["box"], trace["spacing_px"], trace["overlap_px"]
            )
            first = spec["secondary_from"]
            recorded = spec["paths"][first:]
            if first > len(spec["paths"]) or (recorded and recorded != derived):
                raise ValueError(
                    "Photographed nape paths differ from the recorded source or sampling settings"
                )
            spec["paths"] = spec["paths"][:first] + derived
    return c


def photo_mask(path):
    im = cv2.imread(str(path))
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    dark = (lab[:, :, 0] < 125) & (lab[:, :, 1] < 145) & (lab[:, :, 2] < 148)
    # Separate the contiguous locks from brows, eyes and whiskers. Fine gaps
    # survive in the returned matte; the closed image only labels components.
    solid = cv2.morphologyEx(dark.astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
    core = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    region = np.uint8(ids == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    for _ in range(24):
        region = cv2.dilate(region, np.ones((3, 3), "u1")) & solid
    return im, dark & region.astype(bool)


def clay_arrays(src):
    doc, blob = read_glb(Path(src))
    if (
        len(doc["meshes"]) != 1
        or len(doc["meshes"][0]["primitives"]) != 1
        or any(
            k in doc["nodes"][0] for k in ("matrix", "rotation", "translation", "scale")
        )
    ):
        raise ValueError("Expected one applied, native triangle clay surface")
    pr = doc["meshes"][0]["primitives"][0]
    pos = accessor(doc, blob, pr["attributes"]["POSITION"])
    return np.column_stack((pos[:, 0], -pos[:, 2], pos[:, 1])), accessor(
        doc, blob, pr["indices"]
    ).reshape(-1, 3)


def head_frame(old, new):
    # The referenced cages share native LOD0 vertex IDs. Use only cranial
    # and lateral skull support; islands at the mouth and eyes are movable.
    ids = np.flatnonzero(
        (old[:, 2] > np.percentile(old[:, 2], 89))
        | ((abs(old[:, 1]) > 0.055) & (old[:, 2] > 0.075))
    )
    ref = old[ids]
    dst = new[ids]
    a, b = ref - ref.mean(0), dst - dst.mean(0)
    u, s, v = np.linalg.svd(a.T @ b)
    rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
    scale = np.sum((a @ rot) * b) / np.sum(a * a)
    return rot, scale, dst.mean(0) - scale * ref.mean(0) @ rot


def surfaces(root):
    root = Path(root)
    cfg = case(root)
    xyz, tri = clay_arrays(cfg["cage"])
    r = read(root / "registration.json")
    matrix = np.array(r["matrix"])
    clay = Surface(xyz @ matrix[:3, :3].T + matrix[:3, 3], tri)
    base = Path(cfg["floor"])
    with (
        np.load(base / "poses/neutral.npz") as g,
        np.load(base / "lookdev/surface.npz") as s,
    ):
        return Surface(g["head"], s["triangles"]), clay, s["uv"]


def register(root):
    root = Path(root)
    cfg = case(root)
    cams = read(cfg["camera_file"])
    photos = Path(cfg["haired"])
    v, tri = clay_arrays(cfg["cage"])
    with (
        np.load(cfg["old_surface"]) as z,
        np.load(Path(cfg["floor"]) / "poses/neutral.npz") as g,
    ):
        if not np.array_equal(z["hair_xyz"], v) or not np.array_equal(
            z["hair_tri"], tri
        ):
            raise ValueError("Registration donor does not describe this native GLB")
        rot, scale, offset = head_frame(z["xyz"], g["head"])
    initial = v @ rot * scale + offset
    center = initial.mean(0)
    samples = initial[:: max(1, len(v) // 32000)] - center
    # Quantile support avoids allowing a single flyaway to determine scale.
    directions = np.stack(
        (np.cos(np.arange(20) * np.pi / 10), np.sin(np.arange(20) * np.pi / 10)), 1
    )
    axes = []
    goals = []
    dest = root / "registration"
    dest.mkdir(exist_ok=True)
    released = read(photos / "epipolar-audit.json")
    for view, cam in cams.items():
        file = photos / (view + ".png")
        if fingerprint(file) != released["views"][view]["sha256"]:
            raise ValueError("Stale photo: " + view)
        _, mask = photo_mask(file)
        cv2.imwrite(str(dest / (view + "-target.png")), np.uint8(mask) * 255)
        xy = np.argwhere(mask)[:, ::-1]
        mat = np.array(cam["projection"])
        axes.extend(directions @ mat[:, :3])
        goals.extend(
            np.quantile(xy[::4] @ directions.T, 0.992, axis=0)
            - directions @ (mat[:, :3] @ center + mat[:, 3])
        )
    axes, goals = np.array(axes), np.array(goals)

    def transformed(pts, x):
        return Rotation.from_rotvec(x[:3]).apply(pts) * np.exp(x[3]) + x[4:]

    q = np.zeros(7)
    for _ in range(9):
        dots = transformed(samples, q) @ axes.T
        idx = np.abs(dots - np.quantile(dots, 0.992, axis=0)).argmin(0)

        def residual(x):
            return np.r_[
                np.einsum("ij,ij->i", transformed(samples[idx], x), axes) - goals,
                x[:3] * 45,
                x[3] * 35,
                x[4:] * 550,
            ]

        q = least_squares(
            residual,
            q,
            loss="soft_l1",
            f_scale=4,
            bounds=(
                [-0.18] * 3 + [-0.22] + [-0.030] * 3,
                [0.18] * 3 + [0.22] + [0.030] * 3,
            ),
        ).x
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(q[:3]).as_matrix() @ rot.T * (scale * np.exp(q[3]))
    m[:3, 3] = transformed(offset - center, q) + center
    record = dict(
        matrix=m.tolist(),
        old_to_new_head_scale=float(scale),
        photo_similarity=q.tolist(),
        source_sha256=fingerprint(cfg["cage"]),
        views={},
    )
    json_file(root / "registration.json", record)
    head, clay, _ = surfaces(root)
    for view, cam in cams.items():
        im, mask = photo_mask(photos / (view + ".png"))
        h, w = mask.shape
        yy, xx = np.indices((h, w))
        grid = np.column_stack((xx.ravel(), yy.ravel()))
        hid, _, hp = head.image_points(cam, grid)
        cid, _, cp = clay.image_points(cam, grid)
        axis = np.array(cam["toward_camera"])
        seen = ((cid >= 0) & ((hid < 0) | (((cp - hp) @ axis) > 0))).reshape(h, w)
        normal = clay.normal[cid]
        dots = np.abs(normal @ axis)
        shade = np.uint8(
            80
            + 135
            * np.clip(
                dots * 0.58 + normal[:, 2] * 0.28 - normal[:, 1] * 0.12 + 0.12, 0, 1
            )
        ).reshape(h, w)
        relief = np.full_like(im, 202)
        relief[seen] = shade[seen, None]
        cv2.imwrite(str(dest / (view + "-clay.png")), relief)
        cv2.imwrite(str(dest / (view + "-visible.png")), np.uint8(seen) * 255)
        overlay = im.copy()
        for layer, color in [(mask, (35, 55, 240)), (seen, (255, 210, 0))]:
            loops = cv2.findContours(
                layer.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            cv2.drawContours(overlay, loops, -1, color, 1)
        cv2.imwrite(str(dest / (view + "-overlay.png")), overlay)
        cv2.imwrite(
            str(dest / (view + "-diff.png")),
            np.uint8(np.stack((seen & ~mask, seen & mask, mask & ~seen), 2)) * 255,
        )
        record["views"][view] = {
            "silhouette_iou": float((seen & mask).sum() / (seen | mask).sum())
        }
    json_file(root / "registration.json", record)

"""Seed coarse, tapered LSS bristles on native facial landmarks and test the moving vermilion."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..hair_author.projection import project
from ..strand_binding import rooted, transport, triangle_feet, unit
from ..strand_clearance import Probe, check
from ..tripo_workflow import packs
from .bound_hair import spaced_stubble


def band(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def contour_height(curve, y):
    seq = curve[np.argsort(curve[:, 1])]
    return np.interp(y, seq[:, 1], seq[:, 2])


def bristles(roots, n, kind, rng):
    side = np.tanh(roots[:, 1] / 0.005)
    length = {
        "Moustache": (0.0015, 0.0038),
        "Goatee": (0.0015, 0.0039),
        "JawStubble": (0.00070, 0.0026),
        "Brows": (0.003, 0.0063),
    }[kind]
    dirs = np.tile([-0.42, 0.0, -1.0], (len(n), 1))
    if kind == "Moustache":
        dirs = np.c_[np.zeros(len(n)), 0.75 * side, -np.ones(len(n))]
    elif kind == "Brows":
        dirs = np.c_[
            np.full(len(n), -0.20),
            side,
            0.23 - 0.32 * np.minimum(abs(roots[:, 1]) / 0.07, 1),
        ]
    dirs += rng.normal(0, 0.085, dirs.shape)
    tangent = unit(dirs - (dirs * n).sum(1)[:, None] * n)
    t = np.linspace(0, 1, 10)[None, :, None]
    lift = 0.26 if kind == "Brows" else 0.41
    curve = roots[:, None] + rng.uniform(*length, (len(n), 1, 1)) * (
        t * tangent[:, None] + lift * (t - 0.29 * t * t) * n[:, None]
    )
    radius = (
        rng.uniform(28e-6, 46e-6, len(n))
        if kind == "Brows"
        else rng.uniform(45e-6, 55e-6, len(n))
    )
    return curve.astype("f4"), (
        radius[:, None] * (1 - 0.97 * t[0, :, 0]) ** 0.8
    ).astype("f4")


def seed(floor, src):
    g = np.load(floor / "lookdev/surface.npz")
    mesh, tri = g["xyz"], g["triangles"]
    lm = np.load(floor / "scan-landmarks.npz")
    mouth = np.stack([lm["pt_mouth_corner_" + s][0] for s in "rl"])
    scale = np.ptp(mouth[:, 1]) / 2
    mid = mouth.mean(0)
    lips = [
        np.concatenate([lm["crv_lip_" + part + "_outer_" + side] for side in "lr"])
        for part in ("upper", "lower")
    ]
    forehead = {}
    for side in "lr":
        forehead[side] = [lm["crv_brow_" + p + "_" + side] for p in ("upper", "lower")]
    rng = np.random.default_rng(695)
    faces = mesh[tri]
    area = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals = unit(area)
    centers = faces.mean(1)
    weight = (
        np.linalg.norm(area, axis=1)
        * (centers[:, 0] > mid[0] - 4 * scale)
        * (centers[:, 2] < max(c[:, 2].max() for c in forehead["l"]) + 0.006)
        * (centers[:, 2] > mid[2] - 2.15 * scale)
    )
    host = rng.choice(len(tri), 680000, p=weight / weight.sum())
    bc = rng.dirichlet([1, 1, 1], size=len(host))
    p = np.einsum("ij,ijk->ik", bc, faces[host])
    x, y, z = p.T
    lateral = abs(y - mid[1]) / scale
    above = (z - contour_height(lips[0], y)) / scale
    lower = (contour_height(lips[1], y) - z) / scale
    front = band((x - mid[0] + 0.9 * scale) / (0.75 * scale))
    nose_z = np.mean([lm["crv_nostril_" + s + "_loop"][:, 2].mean() for s in "lr"])
    nose = band((nose_z + 0.0015 - z) / 0.004)
    top = band((above - 0.04) / 0.12) * np.exp(-(((above - 0.23) / 0.32) ** 2)) * nose
    moust = (
        front
        * top
        * band((1.18 - lateral) / 0.28)
        * (0.38 + 0.62 * band(lateral / 0.24))
    )
    jawline = mid[2] + scale * (-1.34 + 0.24 * lateral + 0.19 * lateral**2)
    zrel = (z - jawline) / scale
    jaw = np.exp(-0.5 * ((zrel - 0.14) / 0.48) ** 2) * band(
        (mid[2] + scale * (0.68 + 0.30 * lateral) - z) / (0.3 * scale)
    )
    jaw *= band((x - (mid[0] - 3.2 * scale)) / (0.90 * scale)) * band(
        (z - (mid[2] - 2.05 * scale)) / (0.42 * scale)
    )
    jaw *= band((normals[host, 0] + 0.45) / 0.47)
    soul = np.exp(-((lateral / 0.47) ** 2) - ((lower - 0.22) / 0.24) ** 2)
    goatee = (
        front
        * band(lower / 0.13)
        * np.maximum(soul, jaw * np.exp(-((lateral / 1.15) ** 4)))
    )
    jaw *= band((lateral - 0.62) / 0.52)
    brow = np.zeros(len(p))
    for up, lo in forehead.values():
        yl, yh = np.quantile(np.concatenate([up[:, 1], lo[:, 1]]), [0.025, 0.975])
        topz = contour_height(up, y)
        botz = contour_height(lo, y)
        brow = np.maximum(
            brow,
            band((y - yl) / 0.005)
            * band((yh - y) / 0.005)
            * band((z - botz - 0.0006) / 0.0022)
            * band((topz + 0.0008 - z) / 0.002),
        )
    brow *= band((normals[host, 0] - 0.16) / 0.4)
    # Use the original portrait as a broad density guide only. Geometry supplies every direction.
    cams = packs.read(src / "cage/carved/cameras.json")
    density = np.zeros(len(p))
    votes = density.copy()
    for v in ("front", "left", "right"):
        im = cv2.imread(
            str(src / "photo-pack/normalized" / (v + ".png")), cv2.IMREAD_GRAYSCALE
        )
        avg = cv2.GaussianBlur(im, (0, 0), 3).astype(float)
        pixel = (
            project(cams[v], p)
            .round()
            .astype(int)
            .clip(0, np.array(im.shape[::-1]) - 1)
        )
        wt = np.maximum(0, normals[host] @ cams[v]["toward_camera"]) ** 4
        density += wt * np.clip((150 - avg[pixel[:, 1], pixel[:, 0]]) / 90, 0, 1)
        votes += wt
    pigment = 0.37 + 0.63 * density / np.maximum(0.01, votes)
    groups = {}
    for k, w, count in [
        ("Moustache", moust, 2550),
        ("Goatee", goatee, 4100),
        ("JawStubble", jaw, 6800),
        ("Brows", brow, 1530),
    ]:
        strength = w * (pigment if k != "Brows" else 0.65 + 0.35 * pigment)
        ids = np.flatnonzero(strength > 0.001)
        # Weighted sampling without replacement, followed by minimum follicle spacing.
        order = ids[
            np.argsort(rng.exponential(size=len(ids)) / strength[ids])[: count * 3]
        ]
        line, r = bristles(p[order], normals[host[order]], k, rng)
        keep = spaced_stubble(
            line[:, 0],
            line[:, -1],
            np.ones(len(order), bool),
            rng,
            spacing=0.00029 if k == "Brows" else 0.00034,
            cap=8,
            support=strength[order],
        )[:count]
        ids = order[keep]
        groups[k] = (
            line[keep],
            r[keep],
            host[ids],
            np.c_[bc[ids, 1:], np.zeros(len(ids))],
        )
    return groups, lips


def build(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    dst = root / "facial-hair"
    dst.mkdir(exist_ok=True)
    groups, lips = seed(floor, Path(cfg["bakeoff"]))
    with np.load(floor / "lookdev/surface.npz") as mesh:
        v, t = mesh["xyz"], mesh["triangles"]
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    contours = []
    for c in lips:
        ids = probe.query(v, t, c[:, None])[:, 0]
        _, b = triangle_feet(c, v[t[ids]])
        contours.append((ids, b))
    poses = {
        name: np.load(floor / "poses" / (name + ".npz"))["head"]
        for name in ("neutral", "blink", "speech", "jaw-open", "head-turn-35")
    }
    packed = {}
    report = {}
    for name, (p, r, h, b) in groups.items():
        keep = np.ones(len(p), bool)
        measure = {}
        for pose, posed in poses.items():
            moved = transport(p, h, b, v, posed, t)
            bad, _ = check(probe, moved, r, h, posed, t)
            on_lip = np.zeros(len(p), bool)
            if name != "Brows":
                # Undo rigid head orientation for the projected vermilion test.
                fixed = (v[:, 2] > 0.15) & (v[:, 0] < 0.03)
                u, _, vt = np.linalg.svd(
                    (posed[fixed] - posed[fixed].mean(0)).T
                    @ (v[fixed] - v[fixed].mean(0))
                )
                rot = u @ vt
                a, low = [
                    np.einsum("ij,ijk->ik", bar, posed[t[ii]]) @ rot
                    for ii, bar in contours
                ]
                pts = moved @ rot
                y, z = pts[:, :, 1], pts[:, :, 2]
                middle = (y >= min(a[:, 1].min(), low[:, 1].min()) - 0.0007) & (
                    y <= max(a[:, 1].max(), low[:, 1].max()) + 0.0007
                )
                on_lip = (
                    middle
                    & (z >= contour_height(low, y) - 0.0007)
                    & (z <= contour_height(a, y) + 0.0007)
                ).any(1)
            keep &= ~(bad.any(1) | on_lip)
            measure[pose] = (
                bad.any(1),
                on_lip,
                np.linalg.norm(moved[:, 0] - rooted(posed, t, h, b), axis=1),
            )
        for key, value in zip(
            ("", "_radius", "_host", "_bind"), (p, r, h, b), strict=True
        ):
            packed[name + key] = value[keep].astype("i4" if key == "_host" else "f4")
        report[name] = {
            "seeded": len(p),
            "retained": int(keep.sum()),
            "poses": {
                pose: {
                    "contacts": int(a[keep].sum()),
                    "vermilion_hits": int(l[keep].sum()),
                    "detached": int((d[keep] > 1e-6).sum()),
                }
                for pose, (a, l, d) in measure.items()
            },
        }
    np.savez_compressed(dst / "attachment.npz", **packed)
    packs.write(dst / "verification.json", report)
    from ..strand_lss import MATERIAL, LineAsset

    material = {
        **MATERIAL,
        "melanin": 0.98,
        "melaninRedness": 0.0,
        "baseColor": [0.014, 0.016, 0.018],
    }
    out = LineAsset([("Cool charcoal bristles", material)])
    uv = np.load(floor / "lookdev/surface.npz")["uv"]
    for k in groups:
        b = packed[k + "_bind"]
        h = packed[k + "_host"]
        packed[k + "_uv"] = np.einsum(
            "ij,ijk->ik", np.c_[1 - b[:, :2].sum(1), b[:, :2]], uv[h]
        )
        out.group(
            k,
            packed,
            None,
            portable=True,
            first_strand=0,
            material_ids=np.zeros(len(b), "i4"),
        )
    out.save(dst / "facial-hair.glb")
    from .finalist_pigment import shadow

    shadow(root)

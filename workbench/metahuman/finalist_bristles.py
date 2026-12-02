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


def projected_shaft_hits(pts, upper, lower, *, dense):
    if dense:
        quarter = np.arange(4)[None, None, :, None] / 4
        samples = pts[:, :-1, None] + quarter * np.diff(pts, axis=1)[:, :, None]
        pts = np.concatenate((samples.reshape(len(pts), -1, 3), pts[:, -1:]), axis=1)
    y, z = pts[:, :, 1], pts[:, :, 2]
    middle = (y >= min(upper[:, 1].min(), lower[:, 1].min()) - 0.0007) & (
        y <= max(upper[:, 1].max(), lower[:, 1].max()) + 0.0007
    )
    return (
        middle
        & (z >= contour_height(lower, y) - 0.0007)
        & (z <= contour_height(upper, y) + 0.0007)
    ).any(1)


def bristles(roots, n, kind, rng, field=None, *, polish=False, lower_face=False):
    side = np.tanh(roots[:, 1] / 0.005)
    length = {
        "Moustache": (0.0015, 0.0038),
        "Goatee": (0.0015, 0.0039),
        "JawStubble": (0.00070, 0.0026),
        "Brows": (0.003, 0.0063),
        "Sideburns": (0.004, 0.012),
    }[kind]
    if field is not None:
        length = {
            "Moustache": (0.0035, 0.007),
            "Goatee": (0.0035, 0.0075),
            "JawStubble": (0.0015, 0.004),
        }.get(kind, length)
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
    if field is not None and kind != "Brows":
        from .portrait_follicles import clumped_direction

        field = field * np.where((field * tangent).sum(1) >= 0, 1.0, -1.0)[:, None]
        tangent = clumped_direction(roots, n, unit(tangent + 0.7 * field), rng)
    t = np.linspace(0, 1, 10)[None, :, None]
    lift = 0.26 if kind == "Brows" else 0.41
    curve = roots[:, None] + rng.uniform(*length, (len(n), 1, 1)) * (
        t * tangent[:, None] + lift * (t - 0.29 * t * t) * n[:, None]
    )
    curled = lower_face and kind in ("Goatee", "JawStubble")
    if len(roots) and (curled or (polish and kind == "Moustache")):
        # Neighbouring shafts share the lean of a tiny tuft but separate at their tips.
        from scipy.spatial import cKDTree

        centers = rng.choice(len(roots), max(1, len(roots) // 21), replace=False)
        _, nearest = cKDTree(roots[centers]).query(roots)
        bend = rng.uniform(-0.70, 0.70, len(centers))[nearest]
        bend += rng.normal(0, 0.31, len(roots))
        across = unit(np.cross(n, tangent))
        run = np.linalg.norm(curve[:, -1] - roots, axis=1)
        if curled:
            # Divergent entry angles braid adjacent tufts. Bow up out of skin before returning.
            entry = rng.uniform(-0.85, 0.85, len(centers))[nearest]
            phase = np.sin(np.pi * t)
            curve += (run * entry)[:, None, None] * across[:, None] * phase * 0.47
            curve += (
                (run * rng.uniform(0.10, 0.27, len(run)))[:, None, None]
                * n[:, None]
                * phase
            )
        curve += t**1.55 * (run * bend)[:, None, None] * across[:, None]
    if field is not None:
        extent = np.linalg.norm(np.diff(curve, axis=1), axis=2).sum(1)
        curve = (
            roots[:, None]
            + (curve - roots[:, None])
            * (np.clip(extent, *length) / extent)[:, None, None]
        )
    radius = (
        rng.uniform(28e-6, 46e-6, len(n))
        if kind == "Brows"
        else rng.uniform(45e-6, 55e-6, len(n))
    )
    if polish and kind == "Moustache":
        radius *= 1.16
    return curve.astype("f4"), (
        radius[:, None]
        * (
            (1 - 0.60 * t[0, :, 0])
            if field is not None and kind != "Brows"
            else (1 - 0.97 * t[0, :, 0]) ** 0.8
        )
    ).astype("f4")


def seed(floor, src, portrait=None, *, polish=False, lower_face=False):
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
    if lower_face:
        turn = band((lateral - 0.66) / 0.62)
        arch = 0.23 - 0.49 * turn
        upper_edge = np.exp(-0.5 * ((above - arch) / (0.14 + 0.07 * turn)) ** 2)
        moust = (
            front
            * nose
            * upper_edge
            * band((1.39 - lateral) / 0.30)
            * (0.60 + 0.40 * band(lateral / 0.24))
            * band((normals[host, 0] - 0.05) / 0.36)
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
    cams = {} if portrait else packs.read(src / "cage/carved/cameras.json")
    density = np.zeros(len(p))
    votes = density.copy()
    for v in ("front", "left", "right") if cams else ():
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
    pigment = density / np.maximum(0.01, votes)
    field = None
    sideburn = np.zeros(len(p))
    if portrait:
        from .portrait_follicles import support
        from ..hair_author.projection import Mesh

        surface = Mesh(mesh, tri)
        pigment, field = support(portrait, p, normals[host], surface)
        jaw *= band((0.55 - zrel) / 0.4)
        for side in "lr":
            helix = lm["crv_ear_inner_helix_" + side]
            bottom, top = np.min(helix[:, 2]) - 0.013, np.max(helix[:, 2]) + 0.019
            ahead = helix[:, 0].max() + 0.006 + 0.004 * (z - top) / (top - bottom)
            sideburn = np.maximum(
                sideburn,
                np.exp(-(((x - ahead) / 0.011) ** 2))
                * band((z - bottom) / 0.014)
                * band((top - z) / 0.011)
                * (y * helix[:, 1].mean() > 0)
                * band((abs(y) - 0.046) / 0.015),
            )
        brow *= 0.56 + 0.44 * band((abs(y) - 0.012) / 0.012)
    bridge = np.zeros(len(p))
    if polish:
        cfg = packs.read(portrait / "case.json")
        trace = cfg["jaw_trace"]
        cam = packs.read(portrait / "studio-cameras.json")[trace["view"]]
        pixels = project(cam, p)
        path = np.asarray(trace["pixels"])
        px = cam["pixel_scale_per_m"]
        along, height = pixels.T
        above_line = (np.interp(along, *path.T) - height) / px
        bridge = (
            np.exp(-0.5 * (above_line / 0.0038) ** 2)
            * band((along - path[0, 0]) / (0.009 * px))
            * band((path[-1, 0] - along) / (0.009 * px))
            * band((normals[host] @ cam["toward_camera"] - 0.27) / 0.52)
        )
        goatee *= 1 + 2.3 * soul
        # Rear-jaw follicles feather towards the sideburn within its own width.
        ear = lm["crv_ear_inner_helix_r"]
        below_ear = band((ear[:, 2].min() - z + 0.002) / 0.016)
        jaw = np.maximum(jaw, 0.60 * sideburn * below_ear)
        moust *= 0.84 + 0.16 * np.sin(y / 0.0013 + z / 0.0021) * np.cos(z / 0.0018)
    if lower_face:
        anterior = (abs(y - mid[1]) < 0.72 * scale) & (x > mid[0] - 0.7 * scale)
        chin_z = np.quantile(z[anterior], 0.014)
        rim = np.exp(-0.5 * ((z - chin_z - 0.002 - lateral**2 * 0.004) / 0.0058) ** 2)
        underside = band((x - mid[0] + 1.72 * scale) / (0.78 * scale))
        goatee = (
            np.maximum(0.94 * soul * front, 2.1 * rim * underside)
            * np.exp(-((lateral / 1.18) ** 4))
            * band(lower / 0.066)
        )
    groups = {}
    for k, w, count in [
        ("Moustache", moust, 3550 if portrait else 2550),
        ("Goatee", goatee, 9400 if lower_face else 4900 if portrait else 4100),
        ("JawStubble", jaw, 6800),
        ("Brows", brow, 1530),
        *([("Sideburns", sideburn, 2700)] if portrait else []),
    ]:
        if lower_face and k not in ("Moustache", "Goatee", "JawStubble"):
            continue
        strength = w * (pigment if k != "Brows" else 0.65 + 0.35 * pigment)
        if lower_face and k in ("Moustache", "Goatee"):
            strength = w * (0.35 + 0.65 * pigment)
        if polish and k == "JawStubble":
            strength = np.maximum(strength, 0.56 * bridge)
        if polish and k == "Goatee":
            strength = np.maximum(strength, 0.66 * soul * front * band(lower / 0.14))
        ids = np.flatnonzero(strength > 0.001)
        # Weighted sampling without replacement, followed by minimum follicle spacing.
        order = ids[
            np.argsort(rng.exponential(size=len(ids)) / strength[ids])[: count * 3]
        ]
        line, r = bristles(
            p[order],
            normals[host[order]],
            k,
            rng,
            None if field is None else field[order],
            polish=polish,
            lower_face=lower_face,
        )
        keep = spaced_stubble(
            line[:, 0],
            line[:, -1],
            np.ones(len(order), bool),
            rng,
            spacing=0.00023
            if lower_face and k == "Goatee"
            else 0.00029
            if k == "Brows"
            else 0.00034,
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
    if portrait and not lower_face:
        from .photo_fibers import lid_fibers

        lash = lid_fibers(
            floor,
            surface,
            packs.read(portrait / "studio-cameras.json")["front"],
            lm,
            rng,
            dense_upper=polish,
        )
        p, r, h, b = (np.concatenate(col) for col in zip(*lash.values(), strict=True))
        groups["Eyelashes"] = (p, r, h, np.c_[b, np.zeros(len(b))])
    return groups, lips


def build(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    dst = root / "facial-hair"
    dst.mkdir(exist_ok=True)
    portrait = root if (root / "fields/registration.json").is_file() else None
    carry_face = cfg.get("rebind_previous") or cfg.get("transfer_facial_groups")
    if carry_face:
        from ..hair_author.portrait_rebind import facial_groups

        lower_face = cfg.get("lower_face_polish", False)
        keep_groups = (
            ("Brows", "Sideburns", "Eyelashes", "Moustache", "Goatee", "JawStubble")
            if lower_face
            else ()
        )
        groups, lips = facial_groups(root, preserve=keep_groups)
        if lower_face:
            fresh, lips = seed(
                floor, Path(cfg["bakeoff"]), portrait, polish=True, lower_face=True
            )
            from .beard_distribution import redistribute

            groups.update(redistribute(root, groups, fresh, lips))
    else:
        groups, lips = seed(
            floor,
            Path(cfg["bakeoff"]),
            portrait,
            polish=cfg.get("polish_profile") == "damp-sweep",
        )
    if portrait and not carry_face:
        from .optical_fibers import budget

        budget(root, groups, np.random.default_rng(767))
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
            globe = np.zeros_like(bad)
            if name == "Eyelashes":
                from .photo_fibers import globe_hits

                with (
                    np.load(floor / "pose-topology.npz") as topology,
                    np.load(floor / "poses" / (pose + ".npz")) as archive,
                ):
                    for role in ("eyeLeft", "eyeRight"):
                        globe |= globe_hits(
                            probe, archive[role], topology[role], moved, r
                        )
                bad |= globe
            on_lip = np.zeros(len(p), bool)
            margins = np.full(len(p), np.inf)
            overhang = np.zeros(len(p), bool)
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
                if cfg.get("lower_face_polish"):
                    from .vermilion_border import root_margin

                    margins = root_margin(pts[:, 0], a, low)
                    overhang = root_margin(pts[:, -1], a, low) < 0
                    on_lip = margins < 0.3
                else:
                    on_lip = projected_shaft_hits(pts, a, low, dense=bool(portrait))
            keep &= ~(bad.any(1) | on_lip)
            measure[pose] = (
                bad.any(1),
                on_lip,
                np.linalg.norm(moved[:, 0] - rooted(posed, t, h, b), axis=1),
                globe.any(1),
                margins,
                overhang,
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
                    **(
                        {
                            "minimum_root_margin_mm": float(margin[keep].min()),
                            "vermilion_root_violations": int(l[keep].sum()),
                            "projected_tip_overhang": int(over[keep].sum()),
                        }
                        if cfg.get("lower_face_polish")
                        and name != "Brows"
                        and keep.any()
                        else {}
                    ),
                    **(
                        {"globe_contacts": int(eye[keep].sum())}
                        if name == "Eyelashes"
                        else {}
                    ),
                }
                for pose, (a, l, d, eye, margin, over) in measure.items()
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
    offset = 0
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
            portable=not bool(portrait),
            first_strand=offset,
            rigid_to_host=bool(portrait),
            material_ids=np.zeros(len(b), "i4"),
        )
        offset += len(h)
    out.save(dst / "facial-hair.glb")
    if portrait:
        from .facial_interchange import verify

        verify(root)
    from .finalist_pigment import shadow

    shadow(root)
    if cfg.get("lower_face_polish"):
        from .vermilion_border import verify as verify_lips

        verify_lips(root)

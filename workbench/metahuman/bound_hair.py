"""Transfer scan-supported facial fibers onto an approved LOD0 surface."""

import json

import cv2
import numpy as np
from PIL import Image

from ..concept_lock import ANGLES, axes, register_view
from ..skin_transfer import cast, unit
from ..workspace import local
from .groom import smooth
from .local_parity import scene


def polygon_field(polygons, points):
    field = np.zeros((512, 512), np.uint8)
    for polygon in polygons:
        cv2.fillPoly(field, [np.asarray(polygon, np.int32)], 1)
    x, y = np.clip(np.rint(points).astype(int), 0, 511).T
    return field[y, x].astype(bool)


def material(floor, root, weight):
    """Keep a one-texel Dirichlet boundary and diffuse only the negative root pigment residual."""
    encoded = np.rint(np.clip(weight, 0, 1) * 255).astype("u1")
    weight = encoded.astype("f4") / 255
    support = encoded > 0
    interior = cv2.erode(support.astype("u1"), np.ones((3, 3), "u1"))
    distance = cv2.distanceTransform(interior, cv2.DIST_L2, 5)
    alpha = weight * smooth(distance / 4)
    border = support & (interior == 0)
    changed = {}
    for name in ("albedo", "normal"):
        image = np.array(Image.open(floor / "lookdev" / (name + ".png")))
        # Crop processing to the hair islands. The locked alpha/other channels
        # bypass filtering, as does each RGB texel outside measured support.
        original = image[:, :, :3].copy()
        if name == "albedo":
            luma = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            # Normalized, local skin neighbors retain the subject's actual warmth.
            neighbors = np.maximum(0.015, (1 - weight) ** 4)
            ambient = cv2.GaussianBlur(luma * neighbors, (0, 0), 9) / cv2.GaussianBlur(
                neighbors, (0, 0), 9
            )
            lift = np.minimum(np.maximum(ambient - luma, 0), 16) * 0.65
            mapped = original + lift[:, :, None]
        else:
            n = original.astype("f4") / 127.5 - 1
            # Low-pass skin curvature plus fine pore slopes from adjacent skin.
            broad = cv2.GaussianBlur(n, (0, 0), 5)
            broad[:, :, :2] *= 0.28
            fine = np.clip(n - cv2.GaussianBlur(n, (0, 0), 0.9), -0.045, 0.045)
            broad[:, :, 2] = np.maximum(broad[:, :, 2], 0.9)
            mapped = (unit(broad + fine) + 1) * 127.5
        image[:, :, :3] = np.clip(
            np.rint(original + (mapped - original) * alpha[:, :, None]), 0, 255
        ).astype("u1")
        altered = np.any(image[:, :, :3] != original, axis=2)
        changed[name] = {
            "outside_mask": int((altered & ~support).sum()),
            "boundary": int((altered & border).sum()),
            "boundary_texels": int(border.sum()),
            "changed": int(altered.sum()),
        }
        if (altered & (~support | border)).any():
            raise ValueError("Under-hair processing crossed its boundary")
        Image.fromarray(image).save(root / "lookdev" / (name + ".png"))
    Image.fromarray(encoded).save(root / "appearance/hair-footprint.png")
    return changed


def photo_samples(project, spec, root, positions, normals):
    from shutil import copyfile

    case_file = local(project, spec["photo_registration"])
    registration = json.loads(case_file.read_text())
    origins = positions - np.asarray(registration["center"])
    refs = registration["groom_references"]
    frames = [axes(ANGLES[view] + registration.get("yaw_offset", 0)) for view in refs]
    views = np.argmax(normals @ np.stack([v[2] for v in frames]).T, axis=1)
    vectors = np.zeros_like(positions)
    pigment = np.zeros_like(positions)
    for i, ((view, input_view), frame) in enumerate(
        zip(refs.items(), frames, strict=True)
    ):
        folder = root / "appearance" / view
        folder.mkdir(exist_ok=True)
        copyfile(case_file.parent / view / "silhouette.png", folder / "silhouette.png")
        with Image.open(local(project, input_view["image"])) as photo:
            image, _ = register_view(
                folder,
                photo,
                input_view["alignment"],
                output="reference.png",
                labels=np.ones((photo.height, photo.width), "u1"),
            )
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f4")
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        angle = (
            0.5
            * np.arctan2(
                cv2.GaussianBlur(2 * gx * gy, (0, 0), 2),
                cv2.GaussianBlur(gx * gx - gy * gy, (0, 0), 2),
            )
            + np.pi / 2
        )
        use = views == i
        xy = (origins[use] @ frame[:2].T / registration["width"] + 0.5) * len(
            gray
        ) - 0.5
        x, y = np.clip(np.rint(xy).astype(int), 0, len(gray) - 1).T
        a = angle[y, x]
        v = np.cos(a)[:, None] * frame[0] + np.sin(a)[:, None] * frame[1]
        n = normals[use]
        vectors[use] = unit(
            v
            - (v * n).sum(1)[:, None]
            * frame[2]
            / np.maximum(0.2, n @ frame[2])[:, None]
        )
        pigment[use] = cv2.erode(image, np.ones((3, 3), "u1"))[y, x] / 255
    return vectors, pigment


def optical_support(floor, spec, starts, ends, normals, brow, lip):
    """Estimate missing dark shaft coverage along each shaft in registered cage views."""
    score = np.zeros(len(starts))
    mass = np.zeros(len(starts))
    iris = np.load(floor.parent / "poses/neutral.npz")
    cameras = [
        (
            key,
            np.asarray(spec["camera_center"]),
            spec["camera_width"],
            angle,
            np.ones(len(brow), bool),
            1,
        )
        for key, angle in (("front", 0), ("three-quarter", 45), ("left-profile", 90))
    ]
    cameras += [
        ("beard-front", lip - [0, 0, 0.007], 0.097, 0, ~brow, 7),
        ("eye-front", iris["eyeLeft"].mean(0), 0.046, 0, brow, 4),
        ("eye-right", iris["eyeRight"].mean(0), 0.046, 0, brow, 4),
    ]
    for key, center, width, yaw, region, detail in cameras:
        folder = floor / "portraits"
        source = (
            floor / "filter-probe/cage.png"
            if key == "beard-front"
            else folder / "source/neutral" / (key + ".png")
        )
        target = folder / "B/neutral" / (key + ".png")
        a, b = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in (source, target)]
        if a is None or b is None or a.shape != b.shape:
            raise ValueError(f"Missing matched neutral cameras for {key}")
        basis = axes(yaw)
        # Darker cage samples support an absorbing shaft. Project the full shaft,
        # including its tapered tip, to avoid adding dark strokes to adjacent skin.
        residual = cv2.GaussianBlur(b.astype("f4") - a, (0, 0), 0.75)
        for t in (0.15, 0.45, 0.75):
            p = starts * (1 - t) + ends * t
            xy = ((p - center) @ basis[:2].T / width + 0.5) * len(a) - 0.5
            x, y = np.rint(xy).astype(int).T
            valid = region & (x >= 0) & (y >= 0) & (x < a.shape[1]) & (y < a.shape[0])
            idx = np.flatnonzero(valid)
            w = detail * np.maximum(0, normals[idx] @ basis[2]) ** 4
            score[idx] += w * residual[y[idx], x[idx]]
            mass[idx] += w
    return np.divide(score, mass, out=np.zeros_like(score), where=mass > 0)


def macro_tangents(floor, pos, normal, direction, upper, lip):
    """Follow the resolved scan whisker on the front of the upper lip."""
    gray = cv2.imread(
        str(floor / "filter-probe/cage.png"), cv2.IMREAD_GRAYSCALE
    ).astype("f4")
    x, y = (
        np.rint(
            ((pos - lip + [0, 0, 0.007]) @ axes(0)[:2].T / 0.097 + 0.5) * len(gray)
            - 0.5
        )
        .astype(int)
        .T
    )
    select = np.flatnonzero(
        upper
        & (normal[:, 0] > 0.45)
        & (x >= 0)
        & (y >= 0)
        & (x < len(gray))
        & (y < len(gray))
    )
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    a = (
        0.5
        * np.arctan2(
            cv2.GaussianBlur(2 * gx * gy, (0, 0), 2),
            cv2.GaussianBlur(gx * gx - gy * gy, (0, 0), 2),
        )
        + np.pi / 2
    )
    angles = a[y[select], x[select]]
    n = normal[select]
    v = np.c_[np.zeros(len(n)), np.cos(angles), -np.sin(angles)]
    v[:, 0] = -(v * n).sum(1) / n[:, 0]
    v = unit(v) * np.where((v * direction[select]).sum(1) >= 0, 1, -1)[:, None]
    direction[select] = unit(0.15 * direction[select] + v)
    return direction


def build(project, case):
    root = local(project, case["output"])
    floor = local(project, case["groom_floor"])
    spec = case["facial_hair"]
    surface = np.load(root / "rest.npz")
    xyz, tri, uv = surface["xyz"], surface["triangles"], surface["uv"]
    with Image.open(root / "lookdev/scan-hair.png") as im:
        relief = np.asarray(im.getchannel("R"))
    h, w = relief.shape
    ys, xs = np.nonzero(relief > 8)
    vertices = uv.reshape(-1, 2)
    atlas, _mesh = scene(
        np.c_[vertices, np.zeros(len(vertices))],
        np.arange(len(vertices)).reshape(-1, 3),
    )
    origins = np.c_[(xs + 0.5) / w, 1 - (ys + 0.5) / h, np.ones(len(xs))]
    face, bary, _ = cast(atlas, origins, np.broadcast_to([0, 0, -1], origins.shape))
    hit = face >= 0
    ys, xs, face, bary = [a[hit] for a in (ys, xs, face, bary)]
    points = np.einsum("ij,ijk->ik", bary, xyz[tri[face]])
    offset = (points - np.asarray(spec["camera_center"])) / spec["camera_width"] * 512
    front = offset @ axes(0)[:2].T + 255.5
    profile = offset @ axes(90)[:2].T + 255.5
    brow_xy = front.copy()
    brow_xy[:, 0] = np.minimum(front[:, 0], 511 - front[:, 0])
    brow = polygon_field([spec["brow_support"]], brow_xy) & (points[:, 0] > 0.06)
    beard = polygon_field([spec["profile_support"]], profile) & (
        polygon_field(spec["front_support"], front) | (np.abs(points[:, 1]) > 0.052)
    )
    on = brow | beard
    ys, xs, face, bary, points, brow = [
        a[on] for a in (ys, xs, face, bary, points, brow)
    ]
    albedo = np.asarray(Image.open(floor / "lookdev/albedo.png"))[:, :, :3]
    gray = cv2.cvtColor(albedo, cv2.COLOR_RGB2GRAY)
    value = gray[ys, xs]
    strength = smooth((relief[ys, xs].astype(float) - 8) / 145) * smooth(
        (192.0 - value) / 44
    )
    weight = np.zeros((h, w), "f4")
    weight[ys, xs] = strength
    changes = material(floor, root, weight * spec.get("material_strength", 1))
    normal = unit(
        np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
    )
    # Account for UV stretch when converting measured skin area to root density.
    area = np.linalg.norm(
        np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]]),
        axis=1,
    )
    ab, ac = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    texel_area = area / np.maximum(
        abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) * w * h, 1e-10
    )
    density = spec.get("density", 1.0)
    lip = np.median(json.loads((root / "anatomy.json").read_text())["lips"], axis=0)
    mustache = (points[:, 2] > lip[2]) & (abs(points[:, 1] - lip[1]) < 0.043) & ~brow
    rate = np.where(brow, 5.5, np.where(mustache, 5.0, 2.3)) * density
    likelihood = strength * (0.25 + 0.75 * smooth((165.0 - value) / 70))
    rng = np.random.default_rng(81244)
    chosen = rng.random(len(xs)) < np.minimum(
        1, np.where(mustache, 12.0, 4.0) * rate * texel_area[face] * 1e6 * likelihood
    )
    hosts = tri[face[chosen]]
    bar = bary[chosen, 1:]
    pos = points[chosen]
    is_brow = brow[chosen]
    upper = mustache[chosen]
    n = normal[face[chosen]]
    flow, photo_color = photo_samples(project, spec, root, pos, n)
    sign = np.sign(pos[:, 1] - lip[1])
    preferred = np.c_[
        np.zeros(len(pos)),
        np.where(is_brow, 1, np.where(upper, 0.7, 0.12)) * sign,
        np.where(is_brow, 0, -1),
    ]
    preferred = unit(preferred - n * (preferred * n).sum(1)[:, None])
    flow *= np.where((flow * preferred).sum(1) >= 0, 1, -1)[:, None]
    direction = unit(preferred + flow * np.where(is_brow, 0.25, 1.5)[:, None])
    direction = macro_tangents(floor, pos, n, direction, upper, lip)
    across = unit(np.cross(direction, n))
    reference = np.load(local(project, spec["fiber_reference"]))
    base_rings = reference["coeff"][reference["kind"] == 0, :3]
    radii = np.linalg.norm(base_rings - base_rings.mean(1, keepdims=True), axis=2).mean(
        1
    )
    radius = rng.choice(radii, len(pos)) * np.where(is_brow, 1.0, 0.90)
    length = rng.uniform(0.0014, 0.0033, len(pos)) * np.where(
        is_brow, 1.3, np.where(upper, 1.1, 0.81)
    )
    # Keep shaft tips inside the measured footprint, including the outer brow taper.
    from scipy.spatial import cKDTree

    field = cKDTree(points[strength > 0.3])
    for _ in range(4):
        miss = field.query(pos + direction * length[:, None])[0] > 0.0006
        length[miss] *= 0.67
    loft = np.where(
        is_brow, np.minimum(0.00054, length * 0.10), np.minimum(0.00085, length * 0.25)
    )
    demand = optical_support(
        floor,
        spec,
        pos,
        pos + direction * length[:, None] + n * loft[:, None],
        n,
        is_brow,
        lip,
    )
    # Fine fibers share the high-contrast shadow of a thick scanned whisker.
    # Concentrate shafts in the deficit while leaving lit ridge pixels exposed.
    keep = rng.random(len(pos)) < np.where(
        upper, np.clip((demand - 9) / 50, 0, 1) ** 2, np.clip((demand + 1) / 64, 0, 1)
    )
    face_ids = face[chosen][keep]
    (
        pos,
        n,
        hosts,
        bar,
        radius,
        length,
        direction,
        loft,
        across,
        photo_color,
        is_brow,
        upper,
    ) = [
        a[keep]
        for a in (
            pos,
            n,
            hosts,
            bar,
            radius,
            length,
            direction,
            loft,
            across,
            photo_color,
            is_brow,
            upper,
        )
    ]
    e = xyz[hosts[:, 1]] - xyz[hosts[:, 0]]
    f = xyz[hosts[:, 2]] - xyz[hosts[:, 0]]
    basis = np.stack([e, f, n], axis=2)
    centers = []
    rings = []
    for t in (0, 0.5, 1):
        center = (
            length[:, None] * direction * t
            + n * (0.000025 + loft * (t + 0.24 * np.sin(np.pi * t)))[:, None]
        )
        centers.append(center)
        for phi in (0, 2 * np.pi / 3, 4 * np.pi / 3):
            rings.append(
                center
                + (np.cos(phi) * across + np.sin(phi) * n)
                * (radius * (1 - 0.95 * t))[:, None]
            )
    coeff = np.linalg.solve(basis, np.stack(rings, axis=2)).transpose(0, 2, 1)
    control = np.linalg.solve(basis, np.stack(centers, axis=2)).transpose(0, 2, 1)
    tint = photo_color @ np.array([0.2126, 0.7152, 0.0722])
    tint = np.clip(tint * 0.44, 0.045, 0.32)
    color = tint[:, None] * np.array([1.06, 1, 0.96])
    silver = (rng.random(len(pos)) < 0.029) & ~is_brow
    color[silver] = np.clip(photo_color[silver] * 0.64 + 0.13, 0.23, 0.55)
    target = root / "appearance"
    np.savez_compressed(
        target / "groom.npz",
        hosts=hosts,
        bary=bar,
        coeff=coeff.astype("f4"),
        kind=(~is_brow).astype("u1"),
        color=color.astype("f4"),
        affine=np.array(True),
    )
    np.savez_compressed(
        target / "attachment.npz",
        triangle=face_ids,
        vertices=hosts,
        barycentric=bar,
        center_efn=control.astype("f4"),
        radius_m=radius[:, None] * [1, 0.525, 0.05],
        color_srgb=color,
    )
    settings = json.loads((floor / "appearance/material.json").read_text())
    settings["bound_groom"] = True
    (target / "material.json").write_text(json.dumps(settings))
    receipt = {
        "brows": int(is_brow.sum()),
        "mustache": int(upper.sum()),
        "total": len(pos),
        "max_brow_loft_mm": float(
            (loft[is_brow] + radius[is_brow] + 0.000025).max() * 1000
        ),
        "root_radius_um": np.percentile(radius[is_brow] * 1e6, [5, 50, 95]).tolist(),
        "mask_texels": int(
            np.count_nonzero(np.asarray(Image.open(target / "hair-footprint.png")))
        ),
        "material_changes": changes,
    }
    (target / "groom.json").write_text(json.dumps(receipt, indent=2))
    from ..trials import run_native

    run_native(
        None,
        "from workbench.metahuman.strand_export import export;export(*sys.argv[-3:])",
        [case["bindings"], root / case["dna_name"], root],
        timeout=90,
    )
    return receipt

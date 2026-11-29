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


def material(floor, root, weight, relief_weight=None):
    """Keep a one-texel Dirichlet boundary and diffuse only the negative root pigment residual."""
    changed = {}
    for name, field in (
        ("albedo", weight),
        ("normal", weight if relief_weight is None else relief_weight),
    ):
        encoded = np.rint(np.clip(field, 0, 1) * 255).astype("u1")
        support = encoded > 0
        interior = cv2.erode(support.astype("u1"), np.ones((3, 3), "u1"))
        distance = cv2.distanceTransform(interior, cv2.DIST_L2, 5)
        # A scan shaft has a bright center and steep normal flanks. Preserve the
        # first texel exactly, then reach full attenuation inside thin shafts.
        feather = 1.5 if name == "normal" and relief_weight is not None else 4
        alpha = (encoded.astype("f4") / 255) * smooth(distance / feather)
        border = support & (interior == 0)
        if name == "albedo":
            Image.fromarray(encoded).save(root / "appearance/pigment-footprint.png")
        image = np.array(Image.open(floor / "lookdev" / (name + ".png")))
        # Crop processing to the hair islands. The locked alpha/other channels
        # bypass filtering, as does each RGB texel outside measured support.
        original = image[:, :, :3].copy()
        if name == "albedo":
            luma = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            # Normalized, local skin neighbors retain the subject's actual warmth.
            neighbors = np.maximum(0.015, (1 - encoded.astype("f4") / 255) ** 4)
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
    pigment = np.asarray(Image.open(root / "appearance/pigment-footprint.png"))
    Image.fromarray(np.maximum(encoded, pigment)).save(
        root / "appearance/hair-footprint.png"
    )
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
    """Follow resolved scan shafts in the calibrated frontal beard macro."""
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


def spaced_stubble(pos, ends, candidates, rng, *, spacing=0.00040, cap=5, support=None):
    """Greedy blue-noise thinning with a hard local root and shaft density limit."""
    from scipy.spatial import cKDTree

    ids = np.flatnonzero(candidates)
    if not len(ids):
        return ids
    roots = pos[ids]
    shaft_centers = (roots + ends[ids]) * 0.5
    tree = cKDTree(roots)
    nearby = tree.query_ball_point(roots, 0.0008)
    adjacent = tree.query_ball_point(roots, spacing)
    shafts = cKDTree(shaft_centers).query_ball_point(shaft_centers, 0.00020)
    blocked = np.zeros(len(ids), bool)
    counts = np.zeros(len(ids), np.int32)
    chosen = []
    order = (
        rng.permutation(len(ids))
        if support is None
        else np.argsort(rng.exponential(size=len(ids)) / np.maximum(support[ids], 1e-6))
    )
    for i in order:
        neighborhood = nearby[i]
        if blocked[i] or np.any(counts[neighborhood] >= cap):
            continue
        chosen.append(i)
        blocked[adjacent[i]] = True
        blocked[shafts[i]] = True
        counts[neighborhood] += 1
    return ids[chosen]


def bind_vermilion(surface, lip, trace):
    """Bind the traced exterior upper border from the locked beard camera to LOD0."""
    knots = np.asarray(trace, dtype=float)
    if (
        knots.ndim != 2
        or knots.shape[1] != 2
        or len(knots) < 3
        or not np.all(np.diff(knots[:, 0]) > 0)
        or not np.isfinite(knots).all()
    ):
        raise ValueError(
            "Use an ordered upper vermilion contour in native beard-front pixels"
        )
    x = np.linspace(knots[0, 0], knots[-1, 0], int(2 * np.ptp(knots[:, 0])) + 1)
    uv = np.stack([x, np.interp(x, knots[:, 0], knots[:, 1])], axis=1)
    center = lip - [0, 0, 0.007]
    origins = center + ((uv + 0.5) / 512 - 0.5) @ axes(0)[:2] * 0.097 + [0.25, 0, 0]
    scene3d, _mesh = scene(surface["xyz"], surface["triangles"])
    faces, bary, _ = cast(scene3d, origins, np.broadcast_to([-1, 0, 0], origins.shape))
    if (faces < 0).any():
        raise ValueError("Upper lip contour leaves the head")
    return surface["triangles"][faces], bary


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
    polish = "upper_vermilion_px" in spec
    normal_weight = None
    if polish:
        from .direct_transfer import digest

        previous = local(project, spec["previous_groom"])
        if (
            previous == root
            or previous.parent != root.parent
            or digest(previous / case["dna_name"]) != case["approved_dna_sha256"]
            or digest(previous / "rest.npz") != digest(floor / "rest.npz")
        ):
            raise ValueError(
                "The previous brow and footprint require the same locked rest surface"
            )
        with Image.open(previous / "appearance/hair-footprint.png") as image:
            previous_support = np.asarray(image) > 0
        if previous_support.shape != weight.shape:
            raise ValueError("The previous footprint uses a different UV layout")
        normal_weight = np.zeros_like(weight)
        normal_weight[ys, xs] = smooth((relief[ys, xs].astype(float) - 8) / 32)
        # The signed footprint bounds both channels. Only the magnitude of the
        # normal attenuation is independent of pigment inside this perimeter.
        normal_weight *= previous_support
        weight *= previous_support
    changes = material(
        floor, root, weight * spec.get("material_strength", 1), normal_weight
    )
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
    if polish:
        mustache = polygon_field([spec["mustache_support"]], front[on]) & ~brow
    rate = np.where(brow, 5.5, np.where(mustache, 5.0, 2.3)) * density
    likelihood = strength * (0.25 + 0.75 * smooth((165.0 - value) / 70))
    rng = np.random.default_rng(81244)
    chosen = rng.random(len(xs)) < np.minimum(
        1,
        (4.0 if polish else np.where(mustache, 12.0, 4.0))
        * rate
        * texel_area[face]
        * 1e6
        * likelihood,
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
    direction = macro_tangents(
        floor, pos, n, direction, ~is_brow if polish else upper, lip
    )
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
    if polish:
        radius[~is_brow] = np.clip(radius[~is_brow] * 0.70, 0.000028, 0.000042)
        length[upper] *= 0.85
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
    if polish:
        # Leave light islands between individual shafts, also in the soul patch and chin.
        # Positive optical residual identifies dark cage shafts absent in the floor.
        # Grow into those deficits first, before nearby better-lit roots fill the disk.
        probability = np.clip(0.17 + demand / 48, 0.03, 1.0)
        accept = rng.random(len(pos)) < probability
        selected = spaced_stubble(
            pos,
            pos + length[:, None] * direction,
            accept & ~is_brow,
            rng,
            spacing=0.00034,
            cap=8,
            support=probability,
        )
        keep = np.zeros(len(pos), bool)
        keep[selected] = True
    else:
        keep = rng.random(len(pos)) < np.where(
            upper,
            np.clip((demand - 9) / 50, 0, 1) ** 2,
            np.clip((demand + 1) / 64, 0, 1),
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
    if polish:
        # Retain the approved brow records, including pigment, width and affine offsets.
        with np.load(previous / "appearance/groom.npz") as old:
            take = old["kind"] == 0
        for filename in ("groom.npz", "attachment.npz"):
            with (
                np.load(previous / "appearance" / filename) as old,
                np.load(target / filename) as new,
            ):
                combined = {
                    k: np.concatenate((old[k][take], new[k])) if new[k].ndim else new[k]
                    for k in new.files
                }
            np.savez_compressed(target / filename, **combined)
        lip_hosts, lip_bary = bind_vermilion(surface, lip, spec["upper_vermilion_px"])
        from PIL import ImageDraw

        with Image.open(floor / "portraits/B/neutral/beard-front.png") as preview:
            guide = preview.convert("RGB")
        ImageDraw.Draw(guide).line(
            [tuple(p) for p in spec["upper_vermilion_px"]], fill=(64, 220, 180), width=1
        )
        guide.save(target / "upper-vermilion-guide.png")
        np.savez_compressed(
            target / "vermilion.npz",
            hosts=lip_hosts,
            bary=lip_bary,
            mustache=np.r_[np.zeros(take.sum(), bool), upper],
        )
    settings = json.loads((floor / "appearance/material.json").read_text())
    settings["bound_groom"] = True
    (target / "material.json").write_text(json.dumps(settings))
    if polish:
        prior = json.loads((previous / "appearance/groom.json").read_text())
        brow_count = int(take.sum())
        brow_loft = prior["max_brow_loft_mm"]
        brow_radii = prior["root_radius_um"]
    else:
        brow_count = int(is_brow.sum())
        brow_loft = float((loft[is_brow] + radius[is_brow] + 0.000025).max() * 1000)
        brow_radii = np.percentile(radius[is_brow] * 1e6, [5, 50, 95]).tolist()
    receipt = {
        "brows": brow_count,
        "mustache": int(upper.sum()),
        "total": int((~is_brow).sum()) + brow_count,
        "max_brow_loft_mm": brow_loft,
        "root_radius_um": brow_radii,
        "mask_texels": int(
            np.count_nonzero(np.asarray(Image.open(target / "hair-footprint.png")))
        ),
        "material_changes": changes,
    }
    from ..trials import run_native

    if polish:
        run_native(
            None,
            "from workbench.metahuman.vermilion import fit;fit(*sys.argv[-3:])",
            [case["bindings"], root / case["dna_name"], root],
            threads=6,
            timeout=300,
        )
        clearance = json.loads((target / "vermilion.json").read_text())
        with (
            np.load(target / "attachment.npz") as final,
            np.load(target / "groom.npz") as groom,
        ):
            beard = groom["kind"] == 1
            triangles = xyz[final["vertices"][beard]]
            bary = final["barycentric"][beard]
            pos = triangles[:, 0] + np.einsum(
                "ni,nij->nj", bary, triangles[:, 1:] - triangles[:, :1]
            )
            radius = final["radius_m"][beard, 0]
            tree = cKDTree(pos)
        receipt.update(
            total=receipt["total"] - clearance["culled_roots"],
            mustache=clearance["retained"],
            clearance=clearance,
            beard_radius_um=[float(radius.min() * 1e6), float(radius.max() * 1e6)],
            min_beard_root_spacing_mm=float(tree.query(pos, k=2)[0][:, 1].min() * 1000),
            max_local_roots=int(max(map(len, tree.query_ball_point(pos, 0.0008)))),
        )
    (target / "groom.json").write_text(json.dumps(receipt, indent=2))

    run_native(
        None,
        "from workbench.metahuman.strand_export import export;export(*sys.argv[-3:])",
        [case["bindings"], root / case["dna_name"], root],
        timeout=90,
    )
    return receipt

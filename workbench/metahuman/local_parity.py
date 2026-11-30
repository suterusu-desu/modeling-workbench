"""Measured, localized rest fitting and neutral-visibility masks for direct cage materials."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from ..concept_lock import axes
from ..skin_transfer import EmbreeScene, TriangleMesh, cast
from .groom import smooth


def scene(points, faces):
    accel = EmbreeScene()
    mesh = TriangleMesh(
        accel,
        np.ascontiguousarray(points, dtype="f4"),
        np.ascontiguousarray(faces, dtype="i4"),
    )
    return accel, mesh


def depth(tree, xyz):
    origins = xyz.copy()
    origins[:, 0] = 1.0
    ids, _, d = cast(tree, origins, np.broadcast_to([-1, 0, 0], origins.shape))
    return np.where(ids >= 0, 1.0 - d, np.nan)


def observed_skin_depth(observed, frontmost, max_recess_m=0.006):
    """Discard back-wall hits through holes in the feature-excluded donor mesh."""
    return np.where(
        np.isfinite(observed) & (frontmost - observed < max_recess_m),
        observed,
        frontmost,
    )


def seam(image, box):
    x0, y0, x1, y1 = box
    gray = cv2.GaussianBlur(np.array(image.convert("L"), "f4"), (0, 0), 0.8)
    signal = gray[y0:y1, x0:x1]
    cols = np.arange(signal.shape[1])
    rows = np.clip(signal.argmin(0), 1, len(signal) - 2)
    a, b, c = (signal[rows + i, cols] for i in (-1, 0, 1))
    return (
        y0 + rows + np.clip((a - c) / np.maximum(2 * (a - 2 * b + c), 1e-5), -0.5, 0.5)
    )


def fit(root, baseline, archive, recipe):

    surface = np.load(root / "rest.npz")
    neutral = np.load(baseline / "poses/neutral.npz")
    xyz, tri = neutral["head"], surface["triangles"]
    with np.load(archive) as g:
        frame = np.array(json.loads((root / "input/export.json").read_text())["frame"])
        ref, _refmesh = scene(
            g["source"] @ frame[:3, :3].T + frame[:3, 3], g["observed"]
        )
    skin, _skinmesh = scene(xyz, tri)
    x, y, z = xyz.T
    front = depth(skin, xyz)
    target = depth(ref, xyz)
    offset = np.nan_to_num(target - x)
    fold = np.zeros_like(xyz)
    # An upper crease may roll under itself in the neutral topology. A first-hit
    # depth correction alone leaves a slit at its rear wall. Relax the vertical
    # mesh coordinates along connected edges before sampling the donor envelope.
    from scipy.sparse import coo_matrix

    edges = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    edges = np.concatenate([edges, edges[:, ::-1]])
    i, j = edges.T
    conductance = 1 / np.maximum(np.linalg.norm(xyz[i] - xyz[j], axis=1), 0.0001)
    laplace = coo_matrix(
        (
            conductance / np.bincount(i, weights=conductance, minlength=len(xyz))[i],
            (i, j),
        ),
        shape=(len(xyz), len(xyz)),
    ).tocsr()
    for side in ("eyeLeft", "eyeRight"):
        eye = neutral[side]
        center = eye.mean(0)
        radius = np.ptp(eye[:, 1]) / 2
        u, v, h = ((xyz - center) / radius).T
        # Fade above the mobile margin and below the brow hairs. Use the
        # frontmost cage sample, with a spherical floor at the anterior globe.
        w = (
            smooth((h - 0.27) / 0.16)
            * smooth((0.94 - h) / 0.19)
            * smooth((1.36 - abs(v)) / 0.28)
            * smooth((u - 0.15) / 0.32)
        )
        globe = center[0] + radius * np.sqrt(np.maximum(0, 1 - v * v - h * h)) + 0.00045
        exposed_sheet = smooth((0.006 - np.nan_to_num(front - x, nan=0.02)) / 0.0015)
        # Protect the full measured brow strip, including its inferior hair tips.
        brows = json.loads((root / "anatomy.json").read_text())["brows"]
        brow = np.asarray(
            min(brows, key=lambda line: abs(np.mean(line, axis=0)[1] - center[1]))
        )
        order = np.argsort(brow[:, 1])
        brow_height = np.interp(y, brow[order, 1], brow[order, 2])
        below_brow = smooth((brow_height - z - 0.006) / 0.002)
        influence = w * exposed_sheet * (abs(offset) < 0.007) * below_brow
        height = z.copy()
        for _ in range(48):
            height += 0.65 * influence * (laplace @ height - height)
        proposed = xyz.copy()
        proposed[:, 2] = height
        dx = np.nan_to_num(depth(ref, proposed) - x)
        floor = np.minimum(0, globe - x)
        fold[:, 0] += influence * np.maximum(np.clip(dx, -0.006, 0.006), floor)
        fold[:, 2] += height - z
    box = recipe["mouth_seam_box"]
    photos = [
        Image.open(baseline / f"portraits/{name}/neutral/front.png")
        for name in ("source", "B")
    ]
    curves = [seam(photo, box) for photo in photos]
    scale = recipe["camera_width_m"] / photos[0].width
    mid = (photos[0].width - 1) / 2
    yz = (np.arange(box[0], box[2]) - mid) * scale
    dz = np.interp(y, yz, gaussian_filter1d((curves[1] - curves[0]) * scale, 3))
    resting = recipe["camera_center_z"] - np.interp(y, yz, curves[1] - mid) * scale
    before_corners, after_corners = np.array(recipe["mouth_corners_px"], float)
    width = (after_corners[1] - after_corners[0]) / (
        before_corners[1] - before_corners[0]
    )
    mouth = (
        smooth((0.045 - abs(y)) / 0.014)
        * smooth((0.022 - abs(z - resting)) / 0.012)
        * smooth((x - 0.060) / 0.027)
    )
    delta = fold.copy()

    def seal_influence(height, lateral):
        measured_height = (
            recipe["camera_center_z"] - np.interp(lateral, yz, curves[1] - mid) * scale
        )
        # Lower vermilion border is already in place; lift the seam and lining,
        # leaving the furrow under the lower lip at its measured height.
        return smooth((height - measured_height + 0.011) / 0.0075)

    delta[:, 2] += dz * mouth * seal_influence(z, y)
    delta[:, 1] += mouth * (
        (width - 1) * (y - (before_corners.mean() - mid) * scale)
        + (after_corners.mean() - before_corners.mean()) * scale
    )
    # Lift the dry vermilion and inner lining together. Estimate fullness as a
    # smooth depth field in the frontal plane, so adjacent lips and back-facing
    # rim vertices share the same warp as the visible exterior.
    from scipy.interpolate import RegularGridInterpolator

    ym = np.linspace(yz.min() - 0.014, yz.max() + 0.014, 151)
    zm = np.linspace(np.min(resting) - 0.018, np.max(resting) + 0.018, 77)
    gy, gz = np.meshgrid(ym, zm)
    grid = np.c_[np.ones(gy.size), gy.ravel(), gz.ravel()]
    goal = grid.copy()
    goal[:, 2] += seal_influence(grid[:, 2], grid[:, 1]) * np.interp(
        goal[:, 1], yz, gaussian_filter1d((curves[1] - curves[0]) * scale, 3)
    )
    goal[:, 1] = (
        width * (grid[:, 1] - (before_corners.mean() - mid) * scale)
        + (after_corners.mean() - mid) * scale
    )
    from ..skin_transfer import scanned_surface

    guide = json.loads((root / "lookdev/source-registration.json").read_text())
    full_xyz, _, full_faces, _, _ = scanned_surface(guide)
    full, _fullmesh = scene(full_xyz @ frame[:3, :3].T + frame[:3, 3], full_faces)
    observed = depth(ref, goal)
    frontmost = depth(full, goal)
    # A ray through excluded whiskers may hit the back wall of the skull.
    # Keep the anatomical depth where measured; use the intact donor for holes.
    donor_depth = observed_skin_depth(observed, frontmost)
    relief = np.clip(
        np.nan_to_num(donor_depth - depth(skin, grid)), -0.003, 0.003
    ).reshape(gy.shape)
    relief = cv2.GaussianBlur(relief, (0, 0), 2.5)
    sampler = RegularGridInterpolator(
        (zm, ym), relief, bounds_error=False, fill_value=0
    )
    labial = mouth * smooth((0.011 - abs(z - resting)) / 0.005)
    delta[:, 0] += labial * sampler(np.c_[z, y])
    np.savez_compressed(root / "rest-fit.npz", delta=delta, fold=fold)
    report = {
        "center_seam_offset_mm": float(
            np.median(1000 * (curves[1] - curves[0]) * scale)
        ),
        "width_ratio": float(width),
        "changed_vertices": int(np.any(delta != 0, axis=1).sum()),
        "fold_vertices": int(np.any(fold != 0, axis=1).sum()),
        "max_fold_mm": float(abs(fold).max() * 1000),
    }
    (root / "rest-fit.json").write_text(json.dumps(report, indent=2))
    marks = json.loads((root / "inspect-ue.json").read_text())["landmarks"]
    reg = json.loads((root / "lookdev/registration.json").read_text())
    rot = np.array(reg["rotation"])
    handles = 0.01 * np.array(marks)[:, [1, 0, 2]] @ rot + reg["translation"]
    edits = []
    for i in recipe["crease_handles"]:
        p = handles[i]
        # Compare the visible fold to the donor in registered portrait space.
        dx = float(
            np.clip((depth(ref, p[None]) - depth(skin, p[None]))[0], -0.0035, 0.0035)
        )
        if not np.isfinite(dx):
            raise ValueError("Crease handle outside registered head")
        move = np.array([dx, 0, 0]) @ rot.T * 100
        edits.append(
            {"index": i, "delta": move[[1, 0, 2]].tolist(), "depth_mm": 1000 * dx}
        )
    (root / "lid-sculpt.json").write_text(json.dumps(edits, indent=2))
    return report


def iris_samples(portrait, circle):
    from .identity_review import rgb, stroma

    pixels = rgb(portrait)
    cx, cy, r = circle
    y, x = np.indices(pixels.shape[:2])
    radius = np.hypot(x - cx, y - cy) / r
    # Exclude the upper lid and catchlight from the radial material samples.
    limbus = (radius > 0.88) & (radius < 0.94) & (y > cy + 0.1 * r) & (y < cy + 0.6 * r)
    return np.stack([stroma(pixels, circle), np.median(pixels[limbus], axis=0)])


def match_eyes(root, baseline, measurements):
    from .identity_review import rgb

    results = {}
    for key, camera in (("eyeLeft", "eye-front"), ("eyeRight", "eye-right")):
        samples = []
        for label, arm in (("cage", "source"), ("current", "B")):
            circle = measurements["image_limbus_circles"][label][camera]
            samples.append(
                iris_samples(baseline / f"portraits/{arm}/neutral/{camera}.png", circle)
            )
        ratios = np.clip(samples[0] / samples[1], 0.72, 1.14)
        image = rgb(baseline / "appearance" / (key + ".png"))
        h, w = image.shape[:2]
        y, x = np.ogrid[:h, :w]
        radius = np.hypot((x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5)
        st = smooth((radius - 0.039) / 0.012) * smooth((0.15 - radius) / 0.012)
        ring = np.exp(-0.5 * ((radius - 0.141) / 0.006) ** 2)
        gain = 1 + (ratios[0] - 1) * st[..., None]
        gain = gain * (1 - ring[..., None]) + ratios[1] * ring[..., None]
        Image.fromarray(np.clip(np.rint(image * gain), 0, 255).astype("u1")).save(
            root / "appearance" / (key + ".png")
        )
        results[key] = ratios.tolist()
    return results


def autopsy(root, baseline, spec, fit=None, circles=None):
    """Compare native, registered pixels at a common fixed exposure and difference scale."""
    source = np.array(
        Image.open(root / "portraits/source/neutral/front.png").convert("RGB")
    )
    old = np.array(
        Image.open(baseline / "portraits/B/neutral/front.png").convert("RGB")
    )
    new = np.array(Image.open(root / "portraits/B/neutral/front.png").convert("RGB"))
    if source.shape != new.shape or new.shape != old.shape:
        raise ValueError("Autopsy requires identical camera grids")
    split = new.copy()
    split[:, : new.shape[1] // 2] = source[:, : new.shape[1] // 2]
    folder = root / "autopsy"
    folder.mkdir(exist_ok=True)
    before, after = [np.abs(x.astype("i2") - source) for x in (old, new)]
    for key, im in (
        ("cage", source),
        ("direct", new),
        ("split", split),
        ("diff-4x", np.minimum(255, 4 * after)),
        ("previous-diff-4x", np.minimum(255, 4 * before)),
    ):
        Image.fromarray(im.astype("u1")).crop(spec["front_crop"]).save(
            folder / (key + ".png")
        )
    report = {"regions": {}, "protected": {}, "whiskers": {}}
    for name, polygon in spec["facial_regions"].items():
        mask = cv2.fillPoly(
            np.zeros(source.shape[:2], "u1"), [np.array(polygon, "i4")], 1
        ).astype(bool)
        report["regions"][name] = {
            label: {
                "mean_abs_rgb": float(error[mask].mean()),
                "p95_abs_rgb": float(np.percentile(error[mask].mean(1), 95)),
                "fraction_within_8_levels": float((error[mask].mean(1) <= 8).mean()),
            }
            for label, error in (("previous", before), ("current", after))
        }
    for group in ("protected_regions", "whiskers"):
        for name, (x0, y0, x1, y1) in spec[group].items():
            if group == "protected_regions":
                delta = new[y0:y1, x0:x1].astype("i2") - old[y0:y1, x0:x1]
                report["protected"][name] = {
                    "mean_abs_rgb": float(abs(delta).mean()),
                    "p99": float(np.percentile(abs(delta), 99)),
                }
            else:
                values = {}
                for label, im in (
                    ("cage", source),
                    ("previous", old),
                    ("current", new),
                ):
                    crop = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[y0:y1, x0:x1].astype(
                        "f4"
                    )
                    values[label] = float(
                        np.std(crop - cv2.GaussianBlur(crop, (0, 0), 1.5))
                    )
                report["whiskers"][name] = values
    if fit:
        target, previous, current = [
            seam(Image.fromarray(im), fit["mouth_seam_box"])
            for im in (source, old, new)
        ]
        mm_per_px = 1000 * fit["camera_width_m"] / source.shape[1]
        report["seam_median_absolute_mm"] = {
            k: float(np.median(np.abs(line - target)) * mm_per_px)
            for k, line in (("previous", previous), ("current", current))
        }
        untouched = ~np.asarray(Image.open(root / "lookdev/fit-domain.png")).astype(
            bool
        )
        report["protected_uv_texels"] = int(untouched.sum())
        visible = np.asarray(Image.open(root / "lookdev/visible-neutral.png")) == 255
        donor = np.asarray(Image.open(root / "lookdev/lid-donor-coverage.png")) == 255
        protected_from_fill = ~untouched & visible & donor
        alpha = np.asarray(Image.open(root / "lookdev/albedo.png"))[:, :, 3]
        report["visible_edit_texels_checked"] = int(protected_from_fill.sum())
        report["visible_edit_texels_with_native_alpha"] = int(
            np.count_nonzero(protected_from_fill & (alpha < 255))
        )
        report["changed_outside_fit"] = {}
        for channel in ("albedo", "roughness", "normal"):
            path = Path("lookdev") / (channel + ".png")
            changes = np.any(
                np.asarray(Image.open(baseline / path))
                != np.asarray(Image.open(root / path)),
                axis=2,
            )
            report["changed_outside_fit"][channel] = int(
                np.count_nonzero(untouched & changes)
            )
    if circles:
        report["rendered_iris"] = {}
        for cam in ("eye-front", "eye-right"):
            result = {}
            for key, parent, layer, recipe in (
                ("cage", root, "source", "cage"),
                ("previous", baseline, "B", "current"),
                ("current", root, "B", "current"),
            ):
                sample = iris_samples(
                    parent / f"portraits/{layer}/neutral/{cam}.png",
                    circles[recipe][cam],
                )
                result[key] = {
                    "stroma_mean_rgb": sample[0].tolist(),
                    "limbus_median_rgb": sample[1].tolist(),
                }
            report["rendered_iris"][cam] = result
    (folder / "measurements.json").write_text(json.dumps(report, indent=2))
    return report


def restrict_bake(root, baseline):
    domain = np.asarray(Image.open(root / "lookdev/fit-domain.png")) != 0
    for name in ("albedo", "normal", "roughness"):
        path = Path("lookdev") / (name + ".png")
        original = np.array(Image.open(baseline / path))
        amended = np.asarray(Image.open(root / path))
        original[domain] = amended[domain]
        Image.fromarray(original).save(root / path)


def visible_from_portraits(accel, points, angles=(0, 45, -45)):
    """A texel seen by any neutral portrait camera must retain direct cage PBR."""
    visible = np.zeros(len(points), bool)
    for yaw in angles:
        direction = axes(yaw)[2]
        blocked, _, _ = cast(
            accel,
            points + direction * 0.000003,
            np.broadcast_to(direction, points.shape),
        )
        visible |= blocked < 0
    return visible


def filter_check(folder, regions, previous):
    paths = {
        arm: folder / (arm + ".png")
        for arm in ("cage", "direct", "nearest", "cage-pigment", "direct-pigment")
    }
    paths["previous"] = previous
    rows = {name: {} for name in regions}
    for arm, path in paths.items():
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(path)
        for name, (x0, y0, x1, y1) in regions.items():
            crop = im[y0:y1, x0:x1].astype("f4")
            rows[name][arm] = float(np.std(crop - cv2.GaussianBlur(crop, (0, 0), 1.5)))
    (folder / "contrast.json").write_text(json.dumps(rows, indent=2))
    return rows


def tangent_basis(points, uv, normal, flip_v=False):
    from ..skin_transfer import unit

    ab, ac = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    du, dv = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    sign = np.where(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0] >= 0, 1.0, -1.0)[:, None]
    tangent = sign * (ab * dv[:, 1, None] - ac * du[:, 1, None])
    tangent = unit(tangent - normal * (normal * tangent).sum(1)[:, None])
    bitangent = np.cross(normal, tangent) * sign * (-1 if flip_v else 1)
    return tangent, bitangent


def camera_transfer(
    donor,
    target,
    weights,
    block,
    pixel_ids,
    blend,
    valid,
    donor_relief=None,
    angles=(0, 45, -45),
    nearest=None,
):
    """Follow the same portrait rays on both meshes and transport intrinsic pore normals."""
    from ..skin_transfer import lookup, unit

    xyz, tri, uv, normals, skin = target
    verts, faces, st, sn, textures, accel = donor
    points, target_faces, bary = weights
    face_points = xyz[tri[target_faces]]
    target_n = unit(np.einsum("ij,ijk->ik", bary, normals[tri[target_faces]]))
    target_t, target_b = tangent_basis(face_points, uv[target_faces], target_n)
    # A positive projected face area is required for a front-side sample.
    geom = unit(
        np.cross(
            face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0]
        )
    )
    best = np.zeros(len(points))
    seen = np.zeros(len(points), bool)
    colors = np.zeros((len(points), 3, 3))

    def sample(ix, corners, bary):
        source_uv = st[corners]
        coords = np.einsum("ij,ijk->ik", bary, source_uv)
        colors[ix, 0] = lookup(textures[0], coords)
        colors[ix, 2] = lookup(textures[2], coords)[:, 1:2]
        donor_n = unit(np.einsum("ij,ijk->ik", bary, sn[corners]))
        donor_t, donor_b = tangent_basis(
            verts[corners], source_uv, donor_n, flip_v=True
        )
        # Transport fine donor relief into the receiver's tangent plane; its
        # registered rest shape already supplies the large-scale hood normal.
        n = target_n[ix]
        t = unit(donor_t - n * (n * donor_t).sum(1)[:, None])
        orientation = np.sign((np.cross(donor_n, donor_t) * donor_b).sum(1))[:, None]
        bitangent = orientation * np.cross(n, t)
        detail = lookup(textures[1], coords) / 127.5 - 1
        world = unit(
            t * detail[:, 0:1] + bitangent * detail[:, 1:2] + n * detail[:, 2:3]
        )
        if donor_relief is not None:
            # Across the exposed vermilion the smooth cage normal is observed
            # as well as its fine detail. Transfer both, fading out where the
            # folded interior tangent plane faces away from the donor.
            observed_world = unit(
                donor_t * detail[:, 0:1]
                + donor_b * detail[:, 1:2]
                + donor_n * detail[:, 2:3]
            )
            agreement = smooth(((donor_n * n).sum(1) - 0.15) / 0.35)
            share = (donor_relief[ix] * agreement)[:, None]
            world = unit((1 - share) * world + share * observed_world)
        colors[ix, 1] = 127.5 * (
            1
            + np.c_[
                (world * target_t[ix]).sum(1),
                (world * target_b[ix]).sum(1),
                (world * n).sum(1),
            ]
        )

    for angle in angles:
        cardinal = np.isscalar(angle)
        direction = axes(angle)[2] if cardinal else unit(np.asarray(angle,dtype="f4"))
        rays = np.broadcast_to(direction, points.shape)
        barrier, _, _ = cast(skin, points + direction * 0.000003, rays)
        facing = geom @ direction
        exposed = (barrier < 0) & (facing > 0)
        seen |= exposed
        ids, b, d = cast(accel, points + 0.30 * direction, -rays)
        score = facing * (1 if cardinal and angle == 0 else 0.75)
        take = (ids >= 0) & exposed & (score > best) & (abs(d - 0.30) < 0.004)
        if not take.any():
            continue
        ix = np.flatnonzero(take)
        best[ix] = score[ix]
        sample(ix, faces[ids[ix]], b[ix])
    if nearest is not None:
        from ..skin_transfer import nearest_triangle

        tree, reach = nearest
        ix = np.flatnonzero(best == 0)
        if len(ix):
            ids, weights = nearest_triangle(points[ix], verts, faces, tree)
            corners = faces[ids]
            foot = np.einsum("ij,ijk->ik", weights, verts[corners])
            if np.any(np.linalg.norm(foot - points[ix], axis=1) > reach):
                raise ValueError(
                    "Exposed skin exceeds the calibrated cage projection reach"
                )
            sample(ix, corners, weights)
            best[ix] = 1
            seen[ix] = True
    receiving = best > 0
    for channel, atlas in enumerate(block):
        dest = atlas.reshape(-1, 4)
        ids = pixel_ids[receiving]
        gain = blend[receiving, None]
        dest[ids, :3] = np.rint(
            (1 - gain) * dest[ids, :3] + gain * colors[receiving, channel]
        ).clip(0, 255)
        dest[ids, 3] = np.maximum(dest[ids, 3], np.rint(255 * gain[:, 0]))
        # UVs hidden in the neutral head use native lining, including the
        # occluded lip seal that becomes visible during dialogue.
        hidden = pixel_ids[~seen]
        dest[hidden, 3] = np.rint(dest[hidden, 3] * (1 - blend[~seen]))
    valid.flat[pixel_ids[seen]] = 255
    return seen


def visibility(root, *, strict=False):
    with np.load(root / "rest.npz") as data:
        surface = {k: data[k] for k in data.files}
    xyz, tri, uv = surface["xyz"], surface["triangles"], surface["uv"]
    skin, _sm = scene(xyz, tri)
    flat = uv.reshape(-1, 2)
    atlas, _am = scene(
        np.c_[flat, np.zeros(len(flat))], np.arange(len(flat)).reshape(-1, 3)
    )
    with np.load(root / "poses/neutral.npz") as pose:
        centers = [pose[k].mean(0) for k in ("eyeLeft", "eyeRight")]
    lip = np.median(
        np.array(json.loads((root / "anatomy.json").read_text())["lips"]), axis=0
    )
    from ..skin_transfer import scanned_surface, unit

    guide = json.loads((root / "lookdev/source-registration.json").read_text())
    verts, sn, faces, st, textures = scanned_surface(guide)
    frame = np.asarray(json.loads((root / "input/export.json").read_text())["frame"])
    verts = verts @ frame[:3, :3].T + frame[:3, 3]
    sn = unit(sn @ frame[:3, :3].T)
    donor_scene, _donor_mesh = scene(verts, faces)
    donor = (verts, faces, st, sn, textures, donor_scene)
    if strict:
        from scipy.spatial import cKDTree

        reach = json.loads((root / "lookdev/registration.json").read_text())["reach_m"]
        nearest = (cKDTree(verts[faces].mean(axis=1)), reach)
    recovered = 0
    channels = ("albedo", "normal", "roughness")
    maps = [
        np.array(Image.open(root / "lookdev" / (name + ".png")).convert("RGBA"))
        for name in channels
    ]
    size = 4096
    image = np.zeros((size, size), "u1")
    surface_normals = surface["normals"]
    field = np.load(root / "rest-fit.npz")["delta"]
    domain = np.zeros_like(image)
    unseen_lid = np.zeros_like(image)
    lid_weight = np.zeros_like(image)
    changed = np.any(field[tri] != 0, axis=(1, 2))
    for row in range(0, size, 32):
        yy, xx = np.mgrid[row : row + 32, :size]
        origins = np.column_stack(
            ((xx.ravel() + 0.5) / size, 1 - (yy.ravel() + 0.5) / size, np.ones(xx.size))
        )
        faces, bc, _ = cast(atlas, origins, np.broadcast_to([0, 0, -1], origins.shape))
        hit = np.flatnonzero(faces >= 0)
        ids = faces[hit]
        domain[row : row + 32].flat[hit[changed[ids]]] = 255
        pts = np.einsum("ij,ijk->ik", bc[hit], xyz[tri[ids]])
        region = (
            (abs(pts[:, 1] - lip[1]) < 0.045)
            & (abs(pts[:, 2] - lip[2]) < 0.02)
            & (pts[:, 0] > 0.065)
        )
        for c in centers:
            region |= (np.linalg.norm(pts - c, axis=1) < 0.034) & (
                pts[:, 0] > c[0] - 0.004
            )
        if strict:
            # Cover the full ear fill footprint, including interpolation at its boundary.
            ear = (
                np.hypot((pts[:, 0] + 0.002) / 0.013, (pts[:, 2] - 0.103) / 0.020)
                < 1.55
            ) & (abs(pts[:, 1]) > 0.056)
            region |= ear
        if not region.any():
            continue
        local_ids = hit[region]
        points = pts[region]
        lip_band = smooth((0.032 - abs(points[:, 1] - lip[1])) / 0.004) * smooth(
            (
                np.where(points[:, 2] < lip[2], 0.0145, 0.010)
                - abs(points[:, 2] - lip[2])
            )
            / 0.003
        )
        strength = lip_band
        for c in centers:
            relative = points - c
            # The lateral canthus turns behind the globe centre and falls
            # below its equator. Include the fold's posterior tip in both poses.
            corner = smooth((abs(relative[:, 1]) - 0.011) / 0.004)
            hood = (
                smooth((0.0195 - abs(relative[:, 1])) / 0.003)
                * smooth((0.010 - relative[:, 2]) / 0.004)
                * smooth((relative[:, 2] + 0.0005 + 0.004 * corner) / 0.002)
                * smooth((relative[:, 0] + 0.0005 + 0.004 * corner) / 0.002)
            )
            strength = np.maximum(strength, hood)
        use = strength > 0
        output = image[row : row + 32]
        if use.any():
            domain[row : row + 32].flat[local_ids[use]] = 255
            seen = camera_transfer(
                donor,
                (xyz, tri, uv, surface_normals, skin),
                (points[use], faces[local_ids[use]], bc[local_ids[use]]),
                [m[row : row + 32] for m in maps],
                local_ids[use],
                strength[use],
                output,
                donor_relief=(lip_band[use] > 0).astype(float),
            )
            lid = use & (lip_band == 0)
            lid_weight[row : row + 32].flat[local_ids[lid]] = np.rint(
                255 * strength[lid]
            )
            missing = (~seen) & (lip_band[use] == 0)
            unseen_lid[row : row + 32].flat[local_ids[use][missing]] = 255
        if (~use).any():
            output.flat[local_ids[~use][visible_from_portraits(skin, points[~use])]] = (
                255
            )
        if strict:
            seen_all = visible_from_portraits(
                skin, points, angles=(0, 45, -45, 90, -90)
            )
            visible_ids = local_ids[seen_all]
            output.flat[visible_ids] = 255
            unseen_lid[row : row + 32].flat[visible_ids] = 0
            domain[row : row + 32].flat[visible_ids] = 255
            missing = seen_all & np.logical_or.reduce(
                [m[row : row + 32, :, 3].flat[local_ids] < 255 for m in maps]
            )
            if missing.any():
                ix = local_ids[missing]
                recovered += len(ix)
                camera_transfer(
                    donor,
                    (xyz, tri, uv, surface_normals, skin),
                    (points[missing], faces[ix], bc[ix]),
                    [m[row : row + 32] for m in maps],
                    ix,
                    np.ones(len(ix)),
                    output,
                    angles=(0, 45, -45, 90, -90),
                    nearest=nearest,
                )
                if any(np.any(m[row : row + 32, :, 3].flat[ix] < 255) for m in maps):
                    raise ValueError(
                        "A visible fill texel lacks an observed cage sample"
                    )
    # Hidden upper-lid UVs can sit beside an entirely different island. Extend
    # measured pigment and intrinsic pore relief from the nearest visible lid
    # skin in the same connected island; wet vermilion keeps the native lining.
    from scipy.ndimage import distance_transform_edt, find_objects, label

    labels, _count = label(lid_weight > 0)
    resolved = np.zeros_like(image)
    for index, section in enumerate(find_objects(labels), 1):
        if section is None:
            continue
        island = labels[section] == index
        missing = island & (unseen_lid[section] > 0)
        support = island & (image[section] > 0) & (maps[0][section][:, :, 3] > 240)
        if not missing.any() or not support.any():
            continue
        nearest = distance_transform_edt(
            ~support, return_distances=False, return_indices=True
        )
        y, x = np.nonzero(missing)
        sy, sx = nearest[:, y, x]
        weight = lid_weight[section][y, x, None] / 255
        for m in maps:
            patch = m[section]
            patch[y, x, :3] = np.rint(
                (1 - weight) * patch[y, x, :3] + weight * patch[sy, sx, :3]
            )
            patch[y, x, 3] = np.maximum(patch[y, x, 3], lid_weight[section][y, x])
        resolved[section][missing] = lid_weight[section][missing]
    Image.fromarray(np.maximum(image, resolved)).save(
        root / "lookdev/lid-donor-coverage.png"
    )
    for name, m in zip(channels, maps, strict=True):
        Image.fromarray(m).save(root / "lookdev" / (name + ".png"))
    # Guard the texture filtering footprint at silhouette and UV boundaries.
    Image.fromarray(cv2.dilate(image, np.ones((5, 5), "u1"))).save(
        root / "lookdev/visible-neutral.png"
    )
    Image.fromarray(cv2.dilate(domain, np.ones((5, 5), "u1"))).save(
        root / "lookdev/fit-domain.png"
    )
    return {
        "visible_feature_texels": int(np.count_nonzero(image)),
        "direct_reprojected_visible_texels": recovered,
        "profile_visibility": strict,
    }

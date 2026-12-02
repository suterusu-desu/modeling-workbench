"""Fit a single continuous deformation of a registered triangle shell in fixed cameras."""

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..hair_author.scan_carve import shell_glb
from ..strand_lss import json_file
from ..trials import fingerprint
from .registration import clay_arrays, photo_mask, read
from .surface import Surface, project


def sources(root):
    cfg = read(Path(root) / "case.json")
    face, floor = Path(cfg["face"]), Path(cfg["floor"])
    release = read(Path(cfg["haired"]) / "epipolar-audit.json")
    native = fingerprint(floor / cfg.get("dna_file", "veteran_head.dna"))
    if (
        native != cfg["dna_sha256"]
        or read(face / "facial-hair/groom.json")["head"]["dnaSHA256"] != native
    ):
        raise ValueError("Facial groom and native rest do not match the locked DNA")
    if (
        release["source_sha256"] != cfg["roll_sha256"]
        or fingerprint(release["source_sheet"]) != cfg["roll_sha256"]
    ):
        raise ValueError("Haired roll changed")
    cameras = read(cfg["camera_file"])
    if set(cameras) != {"front", "left", "right", "back", "front-left", "front-right"}:
        raise ValueError("Six locked cameras are required")
    for view in cameras:
        if (
            fingerprint(Path(cfg["haired"]) / (view + ".png"))
            != release["views"][view]["sha256"]
        ):
            raise ValueError("Photographic slice changed: " + view)
    return cfg, cameras


def head_mesh(cfg):
    with (
        np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as uv,
        np.load(Path(cfg["floor"]) / "poses/neutral.npz") as rest,
    ):
        return Surface(rest["head"], uv["triangles"]), uv["uv"]


def cluster(xyz, tri, pitch):
    """Vertex clustering is used for fit iterations only. Final deformation uses every native vertex."""
    bins = np.rint(xyz / pitch).astype("i4")
    shape = np.ptp(bins, axis=0).astype("i8") + 1
    key = np.ravel_multi_index((bins - bins.min(0)).T, shape)
    _, labels = np.unique(key, return_inverse=True)
    count = np.bincount(labels)
    v = np.column_stack([np.bincount(labels, weights=x) / count for x in xyz.T])
    t = labels[tri]
    keep = (t[:, 0] != t[:, 1]) & (t[:, 0] != t[:, 2]) & (t[:, 1] != t[:, 2])
    return v, t[keep].astype("i4")


def raster(surface, cam, stride):
    w, h = cam["size"]
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    ids, _, hit = surface.image_points(cam, np.column_stack((xx.ravel(), yy.ravel())))
    return ids.reshape(yy.shape) >= 0, hit.reshape(*yy.shape, 3)


def visible(shell, cam, stride, head_image):
    valid, pts = raster(shell, cam, stride)
    hv, hp = head_image
    return valid & (~hv | (((pts - hp) @ cam["toward_camera"]) > 0)), pts, valid


def solid(mask, radius):
    x = cv2.GaussianBlur(mask.astype("f4"), (0, 0), radius) > 0.48
    return np.uint8(x)


def boundary(mask):
    return (mask > 0) & (cv2.erode(mask, np.ones((3, 3), "u1")) == 0)


def contour_pairs(current, target, pts, scale):
    a, b = (
        np.argwhere(boundary(solid(current, 2))),
        np.argwhere(boundary(solid(target, 2))),
    )
    if not len(a) or not len(b):
        raise ValueError("Missing shell contour in a fitted view")
    # Use real first-hit points beside a smoothed outline (also at the hair/skin interface).
    indices = ndimage.distance_transform_edt(
        ~current, return_distances=False, return_indices=True
    )
    aa = a[::2]
    q = b[cKDTree(b).query(aa)[1]]
    bb = b[::2]
    src = np.concatenate((aa, a[cKDTree(a).query(bb)[1]]))
    dst = np.concatenate((q, bb))
    skin_pixels = indices[:, src[:, 0], src[:, 1]].T
    return pts[tuple(skin_pixels.T)], (dst - src)[:, ::-1] * scale


def smooth_field(points, delta, origin, shape, pitch):
    """Solve the regularized 3D vector displacement from shared orthographic constraints."""
    mass = np.zeros(shape)
    numerator = np.zeros((*shape, 3))
    loc = np.clip(
        np.rint((points - origin) / pitch).astype(int), 0, np.array(shape) - 1
    )
    np.add.at(mass, tuple(loc.T), 1)
    np.add.at(numerator, tuple(loc.T), delta)
    weight = ndimage.gaussian_filter(mass, 1.65, mode="constant")
    summed = ndimage.gaussian_filter(numerator, (1.65, 1.65, 1.65, 0), mode="constant")
    field = summed / (weight[..., None] + 0.035)
    # One-to-one local steps. A displacement whose Lipschitz constant is < 1
    # cannot fold the input, including between lattice samples.
    slopes = [
        np.max(np.linalg.norm(np.diff(field, axis=i), axis=-1)) / pitch
        for i in range(3)
    ]
    return field * min(1.0, 0.75 / max(sum(slopes), 1e-10))


def displacement(field, xyz, origin, pitch):
    coord = ((xyz - origin) / pitch).T
    return np.column_stack(
        [
            ndimage.map_coordinates(field[..., i], coord, order=1, mode="nearest")
            for i in range(3)
        ]
    )


def overlap(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def outer_envelopes(cameras, heads, photos, stride):
    result = {}
    for name in cameras:
        # Wholly enclosed gaps belong to lock separation and should never
        # compress the crown. Only the boundary against the background constrains it.
        union = photos[name][1][::stride, ::stride] | heads[name][0]
        mass = ndimage.binary_fill_holes(solid(union, 2) > 0)
        dist, near = ndimage.distance_transform_edt(~mass, return_indices=True)
        result[name] = (dist, near)
    return result


def crown_compatibility(coarse, cameras, envelopes, photos, stride):
    """Minimum jointly attainable crown error in the locked cameras, at a declared voxel precision."""
    spacing = 0.002
    lo = coarse.min(0) - 0.025
    hi = coarse.max(0) + 0.025
    lo[2] = np.quantile(coarse[:, 2], 0.78)
    axes = [np.arange(a, b, spacing) for a, b in zip(lo, hi, strict=True)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    outside = np.zeros(len(grid))
    vertical = {}
    for name, cam in cameras.items():
        dist = envelopes[name][0]
        xy = project(cam, grid)
        x, y = np.clip(
            np.rint(xy / stride).astype(int), (0, 0), np.array(dist.shape[::-1]) - 1
        ).T
        outside = np.maximum(outside, dist[y, x] * stride)
        vertical[name] = xy[:, 1]
    top = {k: int(np.nonzero(solid(p[1], 1.5))[0].min()) for k, p in photos.items()}
    trials = []
    for slack in range(0, 43, 2):
        inside = outside <= slack
        if not inside.any():
            continue
        miss = {k: float(max(0, y[inside].min() - top[k])) for k, y in vertical.items()}
        trials.append({"slack_px": slack, "unreachable_crown_px": miss})
        if max(miss.values()) <= slack:
            break
    if not trials:
        raise ValueError("The registered cameras have no common crown volume")
    return {
        "voxel_spacing_mm": spacing * 1000,
        "photo_crown_y": top,
        "trials": trials,
        "joint_crown_tolerance_px": trials[-1]["slack_px"],
    }


def fair_crown(coarse, topo, origin, shape, pitch):
    """Fair relief on the physical upper vault, with unchanged lower locks."""
    mesh = Surface(coarse, topo)
    step = 0.0025
    x, y = [
        np.arange(a - step, b + step, step)
        for a, b in zip(coarse.min(0)[:2], coarse.max(0)[:2], strict=True)
    ]
    xx, yy = np.meshgrid(x, y, indexing="ij")
    src = np.column_stack(
        (xx.ravel(), yy.ravel(), np.full(xx.size, coarse[:, 2].max() + 0.04))
    )
    ids, _, hit = mesh.query(src, [0, 0, -1])
    valid = (ids >= 0).reshape(xx.shape)
    height = hit[:, 2].reshape(xx.shape)
    mass = ndimage.gaussian_filter(valid.astype(float), 4)
    fair = ndimage.gaussian_filter(np.where(valid, height, 0), 4) / np.maximum(
        0.001, mass
    )
    upper = coarse[:, 2].max() - 0.045
    active = valid & (height > upper) & (mass > 0.9)
    delta = np.zeros((active.sum(), 3))
    delta[:, 2] = (fair[active] - height[active]) * np.clip(
        (height[active] - upper) / 0.018, 0, 1
    )
    return smooth_field(hit.reshape(*xx.shape, 3)[active], delta, origin, shape, pitch)


def envelope_field(
    coarse, cameras, envelopes, stride, origin, shape, pitch, tolerance=2
):
    """Project excessive clay into the shared six-view visual hull in 3D."""
    weights = np.zeros(len(coarse))
    delta = np.zeros_like(coarse, dtype=float)
    worst = {}
    for name, cam in cameras.items():
        dist, near = envelopes[name]
        xy = project(cam, coarse) / stride
        x, y = np.clip(
            np.rint(xy).astype(int), (0, 0), np.array(dist.shape[::-1]) - 1
        ).T
        excess = dist[y, x] * stride
        worst[name] = float(excess.max())
        # Give separated silhouette wisps a two-pixel tolerance at native scale.
        w = np.maximum(0, excess - tolerance)
        towards = near[:, y, x][::-1].T - np.column_stack((x, y))
        corr = towards * stride @ np.linalg.pinv(np.asarray(cam["projection"])[:, :3]).T
        delta += corr * (w / np.maximum(excess, 1e-8))[:, None] * w[:, None] ** 2
        weights += w**2
    active = weights > 0
    delta[active] /= weights[active, None]
    # Preserve interior support with zero-displacement samples, rather than
    # translating an entire lock because just its tip overshoots the envelope.
    field = smooth_field(coarse, delta, origin, shape, pitch)
    return field, worst


def fit_shell(root, iterations=65):
    root = Path(root)
    cfg, cameras = sources(root)
    head, _ = head_mesh(cfg)
    rigid = read(cfg["rigid_registration"])
    if rigid["source_sha256"] != fingerprint(cfg["cage"]):
        raise ValueError("Rigid registration belongs to a different shell")
    native, tri = clay_arrays(cfg["cage"])
    matrix = np.array(rigid["matrix"])
    native = np.asarray(native @ matrix[:3, :3].T + matrix[:3, 3], "f4")
    coarse, topo = cluster(native, tri, 0.0020)
    output = root / "volume"
    output.mkdir(exist_ok=True)
    photos = {v: photo_mask(Path(cfg["haired"]) / (v + ".png")) for v in cameras}
    stride = 2
    head_views = {v: raster(head, cm, stride) for v, cm in cameras.items()}
    pitch = 0.008
    origin = native.min(0) - 2 * pitch
    shape = tuple(np.ceil((native.max(0) - origin) / pitch).astype(int) + 4)
    start = coarse.copy()
    fields, scores = [], []
    best, best_step = -1, 0
    for step in range(iterations + 1):
        shell = Surface(coarse, topo)
        pos, vectors, ious = [], [], []
        for v, cm in cameras.items():
            mask, pts, hit = visible(shell, cm, stride, head_views[v])
            target = photos[v][1][::stride, ::stride]
            ious.append(overlap(mask, target))
            p, d = contour_pairs(mask, target, pts, stride)
            lift = d @ np.linalg.pinv(np.array(cm["projection"])[:, :3]).T
            size = np.linalg.norm(lift, axis=1)
            pos.extend(p)
            vectors.extend(
                lift * np.minimum(1, 0.009 / np.maximum(size, 1e-9))[:, None]
            )
            # A projected outline can also be a depth transition where the scalp
            # occludes an intact piece of clay. A screen-plane correction alone
            # cannot expose that surface. Use the measured native head depth.
            hv, hp = head_views[v]
            direction = np.asarray(cm["toward_camera"])
            depth = (pts - hp) @ direction
            problem = hv & hit & (mask != target) & (abs(depth) < 0.012)
            y, x = np.nonzero(problem)
            y, x = y[::6], x[::6]
            if len(y):
                physical = pts[y, x]
                sign = np.where(target[y, x], 1.0, -1.0)
                pos.extend(physical)
                vectors.extend(
                    np.clip(sign * 0.001 - depth[y, x], -0.008, 0.008)[:, None]
                    * direction
                )
        score = float(np.mean(ious))
        scores.append(ious)
        if score > best:
            best, best_step = score, step
        if step == iterations or step - best_step >= 12:
            break
        f = smooth_field(np.array(pos), np.array(vectors), origin, shape, pitch)
        coarse += displacement(f, coarse, origin, pitch)
        fields.append(f)
    fields = fields[:best_step]
    coarse = start
    for f in fields:
        coarse += displacement(f, coarse, origin, pitch)
    exterior = []
    envelopes = outer_envelopes(cameras, head_views, photos, stride)
    compatibility = crown_compatibility(coarse, cameras, envelopes, photos, stride)
    for _ in range(3):
        f = fair_crown(coarse, topo, origin, shape, pitch)
        coarse += displacement(f, coarse, origin, pitch)
        fields.append(f)
    for i in range(19):
        f, err = envelope_field(
            coarse,
            cameras,
            envelopes,
            stride,
            origin,
            shape,
            pitch,
            compatibility["joint_crown_tolerance_px"],
        )
        exterior.append(err)
        if i < 18:
            coarse += displacement(f, coarse, origin, pitch)
            fields.append(f)
    np.savez_compressed(
        output / "deformation.npz",
        fields=fields,
        origin=origin,
        pitch=pitch,
        matrix=matrix,
    )
    head_views = {v: raster(head, cm, 1) for v, cm in cameras.items()}
    result = {}
    for stage in ("rigid", "fitted"):
        if stage == "fitted":
            for start in range(0, len(native), 100000):
                xyz = native[start : start + 100000].copy()
                for f in fields:
                    xyz += displacement(f, xyz, origin, pitch)
                native[start : start + len(xyz)] = xyz
            shell_glb(output / "fitted.glb", native, tri)
        shell = Surface(native, tri)
        result[stage] = {}
        for v, cm in cameras.items():
            mask, _, _ = visible(shell, cm, 1, head_views[v])
            im, target = photos[v]
            cv2.imwrite(str(output / (v + "-target.png")), target.astype("u1") * 255)
            cv2.imwrite(
                str(output / (v + "-" + stage + ".png")), mask.astype("u1") * 255
            )
            overlay = im.copy()
            for layer, color in ((target, (40, 50, 245)), (mask, (245, 220, 0))):
                overlay[boundary(solid(layer, 1.1))] = color
            cv2.imwrite(str(output / (v + "-" + stage + "-overlay.png")), overlay)
            result[stage][v] = overlap(mask, target)
        del shell
    result.update(
        source_sha256=rigid["source_sha256"],
        fitted_sha256=fingerprint(output / "fitted.glb"),
        triangles=len(tri),
        steps=len(fields),
        contour_steps=best_step,
        exterior_max_px=exterior,
        crown_compatibility=compatibility,
        coarse_iou_history=scores,
        head_sha256=cfg["dna_sha256"],
        cameras_sha256=fingerprint(cfg["camera_file"]),
    )
    json_file(output / "fit.json", result)
    return result

"""Orthographic material guides and visibility-tested projection onto an existing UV set."""

import json
from pathlib import Path

import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


ANGLES = {
    "front": 0,
    "left-three-quarter": 45,
    "right-three-quarter": -45,
    "left-profile": 90,
    "right-profile": -90,
}


def export_object(obj, path):
    """Freeze the evaluated world-space positions and per-corner UVs without editing the mesh."""
    import bpy

    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        mat = np.array(evaluated.matrix_world)
        xyz = np.array([v.co[:] for v in mesh.vertices]) @ mat[:3, :3].T + mat[:3, 3]
        normals = unit(
            np.array([v.normal[:] for v in mesh.vertices]) @ np.linalg.inv(mat[:3, :3])
        )
        tris = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype="i4")
        loops = np.array([t.loops[:] for t in mesh.loop_triangles])
        uv = np.array([v.uv[:] for v in mesh.uv_layers.active.data])[loops]
        np.savez_compressed(
            path,
            xyz=xyz.astype("f4"),
            normals=normals.astype("f4"),
            triangles=tris,
            uv=uv.astype("f4"),
        )
    finally:
        evaluated.to_mesh_clear()


def freeze(scene, config, out):
    from .workspace import local
    from .trials import run_native

    if "dna" in config:
        run_native(
            None,
            "from workbench.metahuman.canonical import export_neutral_surface;export_neutral_surface(*sys.argv[-4:])",
            [
                config["bindings"],
                local(scene, config["dna"]),
                local(scene, config["pose"]),
                out,
            ],
        )
    else:
        run_native(
            local(scene, config["blend"]),
            "import bpy;from workbench.concept_lock import export_object;export_object(bpy.data.objects[sys.argv[-2]],sys.argv[-1])",
            [config["object"], out],
        )


def axes(angle):
    a = np.deg2rad(angle)
    return np.array(
        [[-np.sin(a), np.cos(a), 0], [0, 0, -1], [np.cos(a), np.sin(a), 0]], "f4"
    )


def raster(surface, angle, center, width, size):
    from .skin_transfer import EmbreeScene, TriangleMesh, cast

    xyz, tri = surface["xyz"], surface["triangles"]
    scene = EmbreeScene()
    _geometry = TriangleMesh(scene, xyz, tri)
    frame = axes(angle)
    y, x = np.mgrid[:size, :size].astype("f4")
    xy = np.stack([(x + 0.5) / size - 0.5, (y + 0.5) / size - 0.5], axis=-1)
    start = center + width * (xy @ frame[:2] + 3 * frame[2])
    origin = start.reshape(-1, 3)
    idx, bc, t = cast(scene, origin, np.broadcast_to(-frame[2], origin.shape))
    return idx, bc, t


def save_rgb(path, array):
    from PIL import Image

    Image.fromarray(np.clip(np.rint(array), 0, 255).astype("uint8")).save(path)


def guides(mesh, albedo, out, center, width, size, yaw_offset=0, *, angles=None):
    from PIL import Image
    from .skin_transfer import lookup

    with np.load(mesh) as archive:
        geo = dict(archive)
    color = np.array(Image.open(albedo).convert("RGB"))
    for name, angle in (angles if angles is not None else ANGLES).items():
        angle += yaw_offset
        folder = out / name
        folder.mkdir(exist_ok=True, parents=True)
        idx, bc, t = raster(geo, angle, np.array(center, "f4"), width, size)
        hit = idx >= 0
        ids = idx[hit]
        weights = bc[hit]
        normal = unit(
            np.einsum("ij,ijk->ik", weights, geo["normals"][geo["triangles"][ids]])
        )
        uv = np.einsum("ij,ijk->ik", weights, geo["uv"][ids])
        uv[:, 1] = 1 - uv[:, 1]
        n = normal @ axes(angle).T
        dist = t.reshape(size, size)
        np.save(folder / "depth.npy", np.where(hit.reshape(size, size), dist, np.inf))
        np.save(folder / "camera.npy", np.r_[center, width, angle])
        for label, values in [
            (
                "clay",
                (115 + 115 * np.maximum(0, n @ unit(np.array([-0.25, -0.44, 0.86]))))[
                    :, None
                ],
            ),
            (
                "depth",
                (255 * (1 - (t[hit] - t[hit].min()) / max(1e-8, np.ptp(t[hit]))))[
                    :, None
                ]
                if hit.any()
                else np.empty((0, 1)),
            ),
            ("normal", (n * np.array([1, -1, 1]) + 1) * 127.5),
            ("albedo", lookup(color, uv)),
        ]:
            pixels = np.full((size * size, 3), 128, "u1")
            pixels[hit] = np.clip(values, 0, 255)
            save_rgb(folder / (label + ".png"), pixels.reshape(size, size, 3))
        Image.fromarray(hit.reshape(size, size)).save(folder / "silhouette.png")


def run(project, specification, stage):
    from .workspace import local

    project = Path(project).resolve()
    spec = json.loads(local(project, specification).read_text(encoding="utf-8-sig"))
    root = local(project, spec["output"])
    root.mkdir(exist_ok=True, parents=True)
    if local(project, spec["albedo"]) == root / "albedo.png":
        raise ValueError("Use a separate destination for the projected albedo")
    if not np.isfinite(spec["width"]) or spec["width"] <= 0:
        raise ValueError("Orthographic width must be positive")
    mesh = root / "surface.npz"
    if stage == "guides":
        freeze(project, spec, mesh)
        guides(
            mesh,
            local(project, spec["albedo"]),
            root,
            spec["center"],
            spec["width"],
            spec.get("guide_size", 1024),
            spec.get("yaw_offset", 0),
        )
    elif stage == "requests":
        return requests(project, spec, root)
    elif stage == "project":
        project_views(project, spec, root)
    elif stage == "check":
        record = continuity(project, spec, root)
        return {
            "stage": stage,
            "passed": record["current_pass"],
            "receipt": str(root / "continuity.json"),
        }
    else:
        raise ValueError("Choose guides, requests, project or check")
    return {"output": str(root), "stage": stage}


def register_view(folder, image, pairs, *, output="aligned.png", labels=None):
    """Map guided anatomical and silhouette correspondences back to the orthographic grid."""
    import cv2
    from scipy.interpolate import RBFInterpolator
    from PIL import Image

    clay = np.asarray(Image.open(folder / "silhouette.png").convert("L")) > 0
    size = clay.shape[0]
    source = np.asarray(image.convert("RGB"))
    h, w = source.shape[:2]
    if h != w:
        raise ValueError("Expected square concept capture")
    target, donor = np.asarray(pairs, float).transpose(1, 0, 2)
    # Fit measured material landmarks; sample the silhouette at corresponding heights.
    # Neutral gray capture backgrounds are required for automatic contour support.
    chroma = np.ptp(source.astype("i2"), axis=2)
    if "A" in image.getbands() and image.getextrema()[-1][0] < 128:
        mask = (np.asarray(image.getchannel("A")) > 127).astype("u1")
    elif np.quantile(chroma, 0.9) < 16:
        border = np.median(source[: max(1, h // 100)].reshape(-1, 3), axis=0)
        mask = (np.max(np.abs(source - border), axis=2) > 12).astype("u1")
    else:
        mask = (chroma > 16).astype("u1")
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError("Cannot locate the generated subject")
    mask[:] = 0
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], 0, 1, -1)
    key = np.argsort(target[:, 1])
    yy, ids = np.unique(target[key, 1], return_index=True)
    along = donor[key[ids], 1]
    extra = []
    for y in np.linspace(0.04, 0.99, 32):
        sy = np.interp(y, yy, along)
        a = np.flatnonzero(clay[min(size - 1, round(y * size))])
        b = np.flatnonzero(mask[min(h - 1, round(sy * h))])
        if len(a) > 8 and len(b) > 8:
            extra.extend([([a[i] / size, y], [b[i] / w, sy]) for i in [0, -1]])
    if extra:
        a, b = np.array(extra).transpose(1, 0, 2)
        target = np.vstack([target, a])
        donor = np.vstack([donor, b])
    warp = RBFInterpolator(
        target, donor - target, kernel="thin_plate_spline", smoothing=1e-6
    )
    # Interpolate the smooth displacement field, keeping the pigment at capture resolution.
    grid = np.linspace(0, 1, 129)
    g = np.stack(np.meshgrid(grid, grid), axis=2)
    displacement = warp(g.reshape(-1, 2)).reshape(g.shape)
    # Sampling with absolute x/y maps avoids a half-texel shift at the viewport border.
    n = max(size, w)
    grid = (np.arange(n, dtype="f4") + 0.5) / n
    query = np.stack(np.meshgrid(grid, grid), axis=2)
    delta = cv2.remap(displacement.astype("f4"), query * 128, None, cv2.INTER_LINEAR)
    coords = ((query + delta) * [w, h] - 0.5).astype("f4")
    registered = cv2.remap(
        source, coords, None, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    )
    valid = cv2.remap(mask, coords, None, cv2.INTER_NEAREST)
    if labels is None:
        target_mask = cv2.resize(
            clay.astype("u1"), (n, n), interpolation=cv2.INTER_NEAREST
        )
        overlap = lambda a: float(
            np.count_nonzero(a & target_mask)
            / max(1, np.count_nonzero(a | target_mask))
        )
        before = cv2.resize(mask, (n, n), interpolation=cv2.INTER_NEAREST)
        registration = {
            "capture_size": n,
            "landmarks": len(pairs),
            "raw_silhouette_iou": overlap(before),
            "aligned_silhouette_iou": overlap(valid),
        }
        (folder / "registration.json").write_text(json.dumps(registration, indent=2))
        Image.fromarray(np.dstack([registered, 255 * (valid & target_mask)])).save(
            folder / "camera-locked.png"
        )
    # Discard donor background before visibility weighting. Captured eyes can be gray.
    if np.quantile(chroma, 0.9) >= 16 and "A" not in image.getbands():
        valid &= (np.ptp(registered.astype("i2"), axis=2) > 12).astype("u1")
    Image.fromarray(registered).save(folder / output)
    if labels is not None:
        return registered, cv2.remap(labels, coords, None, cv2.INTER_NEAREST)
    confidence = np.clip(cv2.distanceTransform(valid, cv2.DIST_L2, 3) / 9, 0, 1)
    return registered.astype("f4"), confidence


def samples(array, xy):
    """Clamped bilinear interpolation at normalized, top-origin pixel centers."""
    h, w = array.shape[:2]
    pixel = np.clip(xy * [w, h] - 0.5, 0, [w - 1.001, h - 1.001])
    lower = pixel.astype("i4")
    u, v = (pixel - lower).T
    x, y = lower.T
    if array.ndim == 3:
        u = u[:, None]
        v = v[:, None]
    return (1 - v) * (array[y, x] * (1 - u) + array[y, x + 1] * u) + v * (
        array[y + 1, x] * (1 - u) + array[y + 1, x + 1] * u
    )


def register_detail(folder, image, pairs):
    """Bound fine-pigment transfer to a single, non-folding similarity transform."""
    import cv2
    from PIL import Image

    target, donor = np.array(pairs, dtype="f4").transpose(1, 0, 2)
    transform, inliers = cv2.estimateAffinePartial2D(
        np.ascontiguousarray(target), np.ascontiguousarray(donor),
        method=cv2.RANSAC, ransacReprojThreshold=0.025,
    )
    if transform is None or inliers.sum() < 3:
        raise ValueError("Insufficient stationary photo landmarks")
    scale = np.linalg.norm(transform[0, :2])
    if not 0.90 <= scale <= 1.10 or abs(transform[1, 0]) > 0.08:
        raise ValueError("Photographic detail would require an unqualified camera change")
    rgba = np.asarray(image.convert("RGBA"))
    h, w = rgba.shape[:2]
    if h != w:
        raise ValueError("Photographic detail requires a square registered plate")
    transform[:, 2] *= w
    aligned = cv2.warpAffine(rgba, transform, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    Image.fromarray(aligned).save(folder / "aligned.png")
    valid = cv2.distanceTransform((aligned[:, :, 3] > 250).astype("u1"), cv2.DIST_L2, 3)
    (folder / "registration.json").write_text(json.dumps(
        {"method": "similarity", "scale": scale, "inliers": int(inliers.sum()), "landmarks": len(pairs)}
    ))
    return aligned[:, :, :3].astype("f4"), np.clip(valid / 9, 0, 1)


def pigment_detail(rgb):
    """Retain pore-scale variation within a surface without printing its silhouette."""
    import cv2

    rgb = np.ascontiguousarray(rgb, dtype="f4")
    within = cv2.bilateralFilter(rgb, 9, sigmaColor=12, sigmaSpace=2.2)
    return rgb - within


def project_views(project, spec, root):
    import cv2
    from PIL import Image
    from .workspace import local
    from .skin_transfer import cast, EmbreeScene, TriangleMesh

    views = spec["views"]
    if not 1 <= len(views) <= 4 or not set(views) <= ANGLES.keys() | {"back"}:
        raise ValueError("Use one to four named guide views")
    with np.load(root / "surface.npz") as data:
        geo = dict(data)
    size = spec.get("size", 4096)
    base = np.asarray(
        Image.open(local(project, spec["albedo"])).convert("RGBA").resize((size, size))
    ).copy()
    dest = base.copy()
    field = []
    p = spec.get("normal_power", 3)
    detail_only = spec.get("photographic_detail_only", False)
    if p <= 0:
        raise ValueError("normal_power must be positive")
    for name, path in views.items():
        folder = root / name
        register = register_detail if detail_only else register_view
        registered, valid = register(
            folder, Image.open(local(project, path)), spec["alignment"][name]
        )
        # Separate diffuse tone, mottling, and pore-scale pigment before view fusion.
        mid = cv2.GaussianBlur(registered, (0, 0), 2.2)
        low = cv2.GaussianBlur(mid, (0, 0), 18)
        depth = np.load(folder / "depth.npy")
        if detail_only:
            # Do not sample across skin/air or skin/skin depth jumps.
            finite = np.isfinite(depth)
            surface_depth = np.where(finite, depth, 0).astype("f4")
            kernel = np.ones((3, 3), "u1")
            spread = cv2.dilate(surface_depth, kernel) - cv2.erode(surface_depth, kernel)
            stable = (finite & (spread < 0.0025)).astype("u1")
            feather = np.clip(cv2.distanceTransform(stable, cv2.DIST_L2, 3) / 5, 0, 1)
            valid *= cv2.resize(feather, valid.shape[::-1])
            if (folder / "detail-mask.png").is_file():
                keep = Image.open(folder / "detail-mask.png").convert("L").resize(valid.shape[::-1])
                valid *= np.asarray(keep, dtype="f4") / 255
        cam = np.load(folder / "camera.npy")
        field.append(
            (
                axes(cam[-1]),
                cam[:3],
                cam[3],
                depth,
                valid,
                low,
                mid - low,
                pigment_detail(registered) if detail_only and spec.get("edge_aware_pigment") else registered - mid,
            )
        )
    atlas = geo["uv"].reshape(-1, 2)
    atlas = np.c_[atlas, np.zeros(len(atlas), "f4")].astype("f4")
    uvscene = EmbreeScene()
    _uvgeom = TriangleMesh(
        uvscene, atlas, np.arange(len(atlas), dtype="i4").reshape(-1, 3)
    )
    seen = 0
    domain = np.zeros((size, size), "u1")
    weights_out = np.zeros_like(domain)
    for y in range(0, size, 32):
        Y, X = np.mgrid[y : min(size, y + 32), :size]
        xy = np.c_[(X.ravel() + 0.5) / size, 1 - (Y.ravel() + 0.5) / size]
        ray = np.c_[xy, np.ones(len(xy))]
        idx, bc, _ = cast(uvscene, ray, np.broadcast_to([0, 0, -1], ray.shape))
        hit = idx >= 0
        if not hit.any():
            continue
        tri = geo["triangles"][idx[hit]]

        def interp(values):
            return np.einsum("ij,ijk->ik", bc[hit], values[tri])

        xyz = interp(geo["xyz"])
        normal = unit(interp(geo["normals"]))
        sums = np.zeros((len(xyz), 3, 3), "f4")
        weights = np.zeros((len(xyz), 3), "f4")
        for frame, c, w, depth, valid, lo, mid, hi in field:
            pos = (xyz - c) @ frame.T / w
            q = pos[:, :2] + 0.5
            inside = ((q >= 0) & (q < 1)).all(1)
            pixel = np.clip((q * len(depth)).astype("i4"), 0, len(depth) - 1)
            distance = abs((3 - pos[:, 2]) * w - depth[pixel[:, 1], pixel[:, 0]])
            visibility = (
                np.clip(2 - distance / (2.5 * w / len(depth)), 0, 1)
                * inside
                * samples(valid, q)
            )
            cosine = np.maximum(0, normal @ frame[2])
            for j, (band, power) in enumerate([(lo, p), (mid, p + 2), (hi, p + 8)]):
                weight = visibility * cosine**power
                sums[:, j] += samples(band, q) * weight[:, None]
                weights[:, j] += weight
        mix = np.clip((weights[:, 2] if detail_only else weights[:, 0]) / 0.18, 0, 1)
        mix = mix * mix * (3 - 2 * mix)
        fused = (sums / np.maximum(weights[:, :, None], 1e-10)).sum(1)
        tone = np.asarray(spec.get("diffuse_gain", [1, 1, 1]))
        prior = base[Y.ravel()[hit], X.ravel()[hit], :3] * np.asarray(
            spec.get("unseen_gain", [1, 1, 1])
        )
        rgb = prior * (1 - mix[:, None]) + fused * tone * mix[:, None]
        rows, cols = Y.ravel()[hit], X.ravel()[hit]
        if detail_only:
            # Retain the direct bake's illumination, coverage and low frequencies.
            # Limit optical edges before adding pigment detail to a different surface.
            detail = sums[:, 2] / np.maximum(weights[:, 2:3], 1e-10)
            rgb = prior + mix[:, None] * np.clip(detail, -14, 14)
        dest[rows, cols, :3] = np.clip(rgb, 0, 255).astype("u1")
        if not detail_only:
            dest[rows, cols, 3] = np.maximum(dest[rows, cols, 3], 255 * mix).astype("u1")
        domain[rows, cols] = 1
        weights_out[rows, cols] = (255 * mix).astype("u1")
        seen += int((mix > 0.5).sum())
    # Extend valid colors into the bilinear footprint just outside each UV chart.
    from scipy.ndimage import distance_transform_edt

    d, ij = distance_transform_edt(domain == 0, return_indices=True)
    pad = (d > 0) & (d <= 8)
    dest[pad] = dest[ij[0][pad], ij[1][pad]]
    Image.fromarray(dest).save(root / "albedo.png")
    Image.fromarray(weights_out).save(root / "coverage.png")
    (root / "projection.json").write_text(
        json.dumps(
            {
                "size": size,
                "views": list(views),
                "normal_power": p,
                "photographic_detail_only": detail_only,
                "edge_aware_pigment": bool(detail_only and spec.get("edge_aware_pigment")),
                "covered_texels": seen,
                "surface_texels": int(domain.sum()),
            },
            indent=2,
        )
    )


def seam_check(
    image, regions, boundary=None, min_length=6, reference=None, support=None
):
    """Detect coherent abrupt changes in CIELAB after subtracting the wider skin gradient."""
    import cv2

    lab = cv2.cvtColor(image.astype("f4") / 255, cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(lab, (0, 0), 1)
    h, w = image.shape[:2]
    coords = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=2).astype("f4")
    if boundary is None:
        gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1)
        theta = 0.5 * np.arctan2(2 * (gx * gy).sum(2), (gx * gx - gy * gy).sum(2))
        axis = np.stack([np.cos(theta), np.sin(theta)], 2)
        band = np.ones((h, w), bool)
    else:
        b = cv2.GaussianBlur(boundary.astype("f4"), (0, 0), 1)
        axis = unit(
            np.stack(
                [cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)], 2
            )
        )
        footprint = (b > 0.5).astype("u1")
        band = cv2.morphologyEx(
            footprint, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")
        ).astype(bool)

    def difference(offset):
        return cv2.remap(
            lab, coords + axis * offset, None, cv2.INTER_LINEAR
        ) - cv2.remap(lab, coords - axis * offset, None, cv2.INTER_LINEAR)

    residual = difference(2) - difference(6) / 3
    if reference is not None:
        references, owners = reference
        expected = np.zeros_like(residual)
        for view, source in enumerate(references):
            lab = cv2.GaussianBlur(
                cv2.cvtColor(source.astype("f4") / 255, cv2.COLOR_RGB2LAB), (0, 0), 1
            )
            response = difference(2) - difference(6) / 3
            expected[owners == view] = response[owners == view]
        residual -= expected
    if support is not None:
        band &= support
    luma = np.abs(residual[:, :, 0])
    chroma = np.linalg.norm(residual[:, :, 1:], axis=2)
    report = {}
    overlay = image.copy()
    for name, polygon in regions.items():
        roi = np.zeros((h, w), "u1")
        cv2.fillPoly(roi, [np.rint(np.array(polygon) * [w, h]).astype("i4")], 1)
        active = (roi > 0) & band
        candidates = active & ((luma > 5) | (chroma > 4))
        count, components, stats, _ = cv2.connectedComponentsWithStats(
            candidates.astype("u1"), 8
        )
        keep = [i for i in range(1, count) if max(stats[i, 2:4]) >= min_length]
        overlay[np.isin(components, keep)] = [255, 0, 100]
        report[name] = {
            "sample_pixels": int(active.sum()),
            "coherent_steps": len(keep),
            "max_L_star": float(luma[active].max(initial=0)),
            "max_ab": float(chroma[active].max(initial=0)),
        }
    return report, overlay


def continuity(project, spec, root):
    """Audit supplied shaded proofs or the projected albedo in the exact guide camera."""
    import cv2
    from PIL import Image
    from .workspace import local
    from .skin_transfer import lookup

    with np.load(root / "surface.npz") as f:
        geo = dict(f)
    images = {
        k: np.asarray(Image.open(local(project, path)).convert("RGB"))
        for k, path in spec.get("check_images", {}).items()
    }
    size = (
        next(iter(images.values())).shape[0] if images else spec.get("guide_size", 1024)
    )
    idx, bc, depth = raster(
        geo, spec.get("yaw_offset", 0), np.asarray(spec["center"]), spec["width"], size
    )
    hit = idx >= 0
    uv = np.einsum("ij,ijk->ik", bc[hit], geo["uv"][idx[hit]])
    uv[:, 1] = 1 - uv[:, 1]

    def render(path):
        tex = np.asarray(Image.open(path).convert("RGB"))
        im = np.full((size * size, 3), 128, "u1")
        im[hit] = lookup(tex, uv)
        return im.reshape(size, size, 3)

    if not images:
        images["current"] = render(root / "albedo.png")
    if any(im.shape != (size, size, 3) for im in images.values()):
        raise ValueError(
            "Check images must share the front guide camera and dimensions"
        )
    boundary = (
        render(local(project, spec["seam_mask"]))[:, :, 0] / 255
        if "seam_mask" in spec
        else None
    )
    results = {}
    for name, im in images.items():
        results[name] = {}
        for kind, mask in (
            [("whole_region", None), ("old_boundary", boundary)]
            if boundary is not None
            else [("whole_region", None)]
        ):
            data, overlay = seam_check(im, spec["regions"], mask)
            results[name][kind] = data
            Image.fromarray(overlay).save(root / f"continuity-{name}-{kind}.png")
    record = {
        "tests": results,
        "thresholds": {"L_star": 5, "ab": 4, "minimum_coherent_extent_px": 6},
        "current_pass": all(
            v["coherent_steps"] == 0
            for part in results["current"].values()
            for v in part.values()
        ),
    }
    # A shadow edge, vermilion edge, or crease already visible in the pigment donor is
    # not an introduced UV seam. Keep all unfiltered shaded detections above for review.
    if "front" in spec["views"]:
        intrinsic = render(root / "albedo.png")
        tri = geo["triangles"][idx[hit]]
        points = np.einsum("ij,ijk->ik", bc[hit], geo["xyz"][tri])
        n = unit(np.einsum("ij,ijk->ik", bc[hit], geo["normals"][tri]))
        pigments = []
        scores = []
        for name in spec["views"]:
            frame = axes(ANGLES[name] + spec.get("yaw_offset", 0))
            pos = (points - spec["center"]) @ frame.T / spec["width"]
            xy = pos[:, :2] + 0.5
            donor = np.array(Image.open(root / name / "aligned.png").convert("RGB"))
            # Match the front-camera footprint before taking material derivatives.
            donor = cv2.GaussianBlur(donor, (0, 0), max(0.5, len(donor) / size * 0.48))
            flat = np.full((size * size, 3), 128, "u1")
            flat[hit] = np.clip(
                samples(donor, xy) * spec.get("diffuse_gain", [1, 1, 1]), 0, 255
            )
            pigments.append(flat.reshape(size, size, 3))
            view_depth = np.load(root / name / "depth.npy")
            coord = np.clip((xy * len(view_depth)).astype("i4"), 0, len(view_depth) - 1)
            dz = abs(
                (3 - pos[:, 2]) * spec["width"] - view_depth[coord[:, 1], coord[:, 0]]
            )
            scores.append(np.where(dz < 0.005 * spec["width"], n @ frame[2], -1))
        owners = np.full(size * size, -1)
        owners[hit] = np.argmax(scores, axis=0)
        pigment = (pigments, owners.reshape(size, size))
        depth = np.where(
            hit.reshape(size, size), depth.reshape(size, size), 10 * spec["width"]
        ).astype("f4")
        kernel = np.ones((13, 13), "u1")
        span = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel)
        # Retain continuous skin around the jaw, excluding the depth jump onto the neck.
        visibility = span < spec["width"] * 0.08
        # Compare each patch against its most face-on visible capture, independently of the atlas blend.
        data, overlay = seam_check(
            intrinsic, spec["regions"], reference=pigment, support=visibility
        )
        record["introduced_material_steps"] = data
        record["current_pass"] = all(
            v["sample_pixels"] and not v["coherent_steps"] for v in data.values()
        )
        Image.fromarray(overlay).save(root / "material-seams.png")
    if "previous" in images and "target_samples" in spec:
        target = np.asarray(
            Image.open(root / "front/hair-reference.png")
            .convert("RGB")
            .resize((size, size), Image.Resampling.LANCZOS)
        )
        medians = {}
        for key, img in dict(images, concept=target).items():
            points = []
            for x, y in spec["target_samples"]:
                i, j = round(size * y), round(size * x)
                points.append(np.median(img[i - 6 : i + 7, j - 6 : j + 7], axis=(0, 1)))
            medians[key] = np.median(points, axis=0).tolist()
        record["matched_skin_median_sRGB"] = medians
    if "repeat" in images:
        record["repeat_max_channel_error"] = int(
            np.abs(images["repeat"].astype(int) - images["current"]).max()
        )
    (root / "continuity.json").write_text(json.dumps(record, indent=2))
    return record


def requests(project, spec, root):
    """Prepare bounded, camera-specific edits for the host's image-generation tool."""
    from .workspace import local

    views = spec["views"]
    if not 1 <= len(views) <= 4 or not set(views) <= ANGLES.keys():
        raise ValueError("Use one to four named guide views")
    import hashlib

    # Mesh guides stay local. Generation accepts only original acquisition inputs.
    # Only hash-pinned original art in the project's turnaround is eligible.
    approved = {}
    originals = {}
    for name, relative in spec["concepts"].items():
        source = local(project, relative).resolve(strict=True)
        if not source.is_relative_to(Path(project).resolve() / "turnaround"):
            raise ValueError("Generation inputs must come from the original turnaround")
        if source.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            raise ValueError("Expected an original turnaround image")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        receipt = source.parent / "provenance.json"
        if not receipt.is_file():
            raise ValueError("Missing original turnaround acquisition receipt")
        provenance = json.loads(receipt.read_text(encoding="utf-8-sig")).get(
            source.stem, {}
        )
        if provenance.get("sha256") != digest:
            raise ValueError("Generation requires a verified original concept digest")
        approved[name] = digest
        originals[name] = source
    result = []
    for name, output in views.items():
        key = next(
            (k for k in (name, name.split("-")[0], "front") if k in originals), None
        )
        if key is None:
            raise ValueError("Missing original concept for view")
        ref = originals[key]
        prompt = (
            f"Use the supplied original {name} turnaround as the camera and identity reference. "
            "Preserve silhouette, margins, and framing. Produce evenly lit diffuse skin, "
            "shaved facial and brow skin, fine pores and naturally stippled scalp. "
            + spec.get("appearance_brief", "")
        )
        dest = local(project, output)
        if dest in originals.values() or dest.is_relative_to(
            Path(project).resolve() / "turnaround"
        ):
            raise ValueError("Generated images require a separate destination")
        result.append(
            {
                "view": name,
                "references": [str(ref)],
                "original_sha256": approved[key],
                "prompt": prompt,
                "output": str(dest),
                "status": "saved" if dest.is_file() else "needs image",
            }
        )
    manifest = {"maximum_images": 4, "requests": result}
    (root / "generation-requests.json").write_text(json.dumps(manifest, indent=2))
    return manifest
